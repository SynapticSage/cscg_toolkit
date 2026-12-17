"""
Read MNIST digits with a moving fovea and a CHMM.

A 5x5 fovea starts at the centre of the image and takes random moves (3 pixels: right, down,
left, up; never straight back) over a 7x7 grid. Each patch is one of 16 symbols. After n patches
the "read" action is taken and the next symbol is the digit, so classifying is predicting the
next symbol and EM can be trained on it like the gradient learners.

Learners (same objective, log P(patches, digit | moves), and the same stream of walks)
    em, softmax, sqrt      transitions from chmm_jax.pytorch_bridge.TorchCHMM
    softmax_digit, sqrt_digit   the same models trained on log P(digit | patches, moves) instead,
                           which EM cannot do
Controls (same walks, trained to classify)
    dense                  one hidden layer on the symbols and moves, in order
    dense_pos              the same, but told the position of every patch
Reference, filled in by counting instead of learned
    handbuilt              a CHMM whose states are (symbol, position, digit). It can also choose its
                           own moves: the one expected to leave it least uncertain about the digit.

Usage
    python run_fovea.py train sqrt --seed 0 --lr 0.1
    python run_fovea.py train em --seed 0
    python run_fovea.py plot       # results/fovea.png, scores.json
    python run_fovea.py animate    # results/fovea.gif, fovea_last_frame.png (--patches 96: longer)

Learning rates are chosen on 5,000 held-out training images with seed 0.
"""

import argparse
import glob
import json
import os
import sys
import time

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "jax"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import tracking
from chmm_jax.pytorch_bridge import TorchCHMM

ABOUT = ("mnist-fovea", "Reading MNIST digits through a small moving window (fovea). A 5x5 patch, reduced to one of 16 symbols, "
         "moves in 3-pixel steps over a 7x7 grid from the centre. Does a CHMM (hidden Markov model with actions) gather "
         "evidence about the digit, and how does it compare with networks given the same patches?")
STUDY = ("random-start", "CHMMs trained from random transitions by EM, softmax and sqrt (sphere) gradient descent, against dense "
         "networks given the same walks. Walks of 1 to 32 random moves; the digit is the last symbol of each walk.")

PATCH, STRIDE, FIRST, GRID = 5, 3, 3, 7   # patches start at pixels 3, 6, ..., 21
PATCH_SYMBOLS, DIGITS = 16, 10
SYMBOLS = PATCH_SYMBOLS + DIGITS
MOVES = torch.tensor([[0, 1], [1, 0], [0, -1], [-1, 0]])
READ, ACTIONS = 4, 5
MAX_PATCHES = 32
CLONES = 64                               # per symbol; the hand-built reference needs 49 * 10
SEEDS = (0, 1, 2)


# ---------------------------------------------------------------- data

def patches(images):
    """[N, 28, 28] uint8 -> [N, 49, 25] in [0, 1]."""
    x = images[:, FIRST:FIRST + STRIDE * (GRID - 1) + PATCH, FIRST:FIRST + STRIDE * (GRID - 1) + PATCH].float() / 255
    return x.unfold(1, PATCH, STRIDE).unfold(2, PATCH, STRIDE).reshape(len(images), GRID * GRID, PATCH * PATCH)


def fit_codebook(x, seed=0):
    """k-means with code 0 reserved for the blank patch (about half of all patches)."""
    g = torch.Generator().manual_seed(seed)
    ink = x.reshape(-1, PATCH * PATCH)
    ink = ink[ink.sum(1) > 0]
    ink = ink[torch.randperm(len(ink), generator=g)[:100_000]]
    codes = ink[:PATCH_SYMBOLS - 1].clone()
    for _ in range(30):
        near = torch.cdist(ink, codes).argmin(1)
        codes = torch.stack([ink[near == k].mean(0) if (near == k).any() else codes[k] for k in range(len(codes))])
    return torch.cat([torch.zeros(1, PATCH * PATCH), codes])


def load():
    """Symbol grids [N, 49] and digits for train (55,000), val (5,000) and test (10,000)."""
    root = os.path.join(HERE, "..", "mnist", "data")
    tr, te = (datasets.MNIST(root, train=t, download=True) for t in (True, False))
    x, xt = patches(tr.data), patches(te.data)
    codes = fit_codebook(x[:55_000])
    grid, grid_test = (torch.cat([torch.cdist(b, codes).argmin(-1) for b in p.split(5000)]) for p in (x, xt))
    return {"train": (grid[:55_000], tr.targets[:55_000]), "val": (grid[55_000:], tr.targets[55_000:]),
            "test": (grid_test, te.targets)}, codes


def walk(grid, n, g):
    """Random walks of n patches. Returns symbols [B, n], moves [B, n-1], positions [B, n]."""
    B = len(grid)
    rc = torch.full((B, 2), GRID // 2)
    last = torch.full((B,), -1)
    pos, moves = [rc[:, 0] * GRID + rc[:, 1]], []
    for _ in range(n - 1):
        to = rc[:, None] + MOVES
        ok = ((to >= 0) & (to < GRID)).all(-1) & ((torch.arange(4) != (last[:, None] + 2) % 4) | (last[:, None] < 0))
        last = torch.where(ok, torch.rand(B, 4, generator=g), -1.0).argmax(1)
        rc = to[torch.arange(B), last]
        moves.append(last)
        pos.append(rc[:, 0] * GRID + rc[:, 1])
    pos = torch.stack(pos, 1)
    return grid.gather(1, pos), torch.stack(moves, 1) if moves else torch.zeros(B, 0, dtype=torch.long), pos


def batches(split, size, g):
    """One pass: every image once, each batch with its own random walk length."""
    grid, digit = split
    for idx in torch.randperm(len(grid), generator=g).split(size):
        n = int(torch.randint(1, MAX_PATCHES + 1, (1,), generator=g))
        yield *walk(grid[idx], n, g), digit[idx]


# ---------------------------------------------------------------- CHMM
# TorchCHMM supplies the parameters. Its batched inference keeps one gradient the size of T per
# sequence (gigabytes here), so the forward pass is written out over the batch instead.

def blocks(T, symbols):
    """T [A, S*C, S*C] as a table of clone blocks [A*S*S, dest clone, source clone]."""
    A, C = T.shape[0], T.shape[1] // symbols
    return T.view(A, symbols, C, symbols, C).permute(0, 1, 3, 2, 4).reshape(A * symbols * symbols, C, C)


def forward(T, Pi, obs, acts, symbols):
    """Log-likelihood [B] and filtered clone beliefs [B, n, C]."""
    C = T.shape[1] // symbols
    steps = blocks(T, symbols)[(acts * symbols + obs[:, 1:]) * symbols + obs[:, :-1]]
    belief = Pi.view(symbols, C)[obs[:, 0]]
    beliefs, ll = [], 0
    for t in range(obs.shape[1]):
        if t:
            belief = torch.bmm(steps[:, t - 1], belief[:, :, None])[:, :, 0]
        z = belief.sum(1, keepdim=True)
        belief, ll = belief / z, ll + z[:, 0].log()
        beliefs.append(belief)
    return ll, torch.stack(beliefs, 1)


def with_digit(obs, moves, digit):
    """Append the read action and the digit symbol."""
    read = moves.new_full((len(obs), 1), READ)
    return torch.cat([obs, PATCH_SYMBOLS + digit[:, None]], 1), torch.cat([moves, read], 1)


def digit_probs(T, Pi, obs, moves):
    """P(digit | first n patches) for every n: [B, n, 10]."""
    _, belief = forward(T, Pi, obs, moves, SYMBOLS)
    C = belief.shape[-1]
    read = T[READ].view(SYMBOLS, C, SYMBOLS, C)[PATCH_SYMBOLS:].sum(1)   # [digit, source symbol, source clone]
    p = torch.einsum("dbnc,bnc->bnd", read[:, obs], belief)
    return p / p.sum(-1, keepdim=True)


def em_step(T, Pi, stream, pseudocount, symbols):
    """Expected transition counts are T * dLL/dT, so autograd is the E-step."""
    T, Pi = T.clone().requires_grad_(), Pi.clone().requires_grad_()
    for obs, acts in stream:
        forward(T, Pi, obs, acts, symbols)[0].sum().backward()
    with torch.no_grad():
        counts, first = T * T.grad + pseudocount, Pi * Pi.grad + pseudocount
        return counts / counts.sum(1, keepdim=True), first / first.sum()


# ---------------------------------------------------------------- controls and reference

def dense_input(obs, moves, pos, told_position):
    """One-hot symbols and moves in walk order, or one-hot symbols placed at their positions."""
    B, n = obs.shape
    if told_position:
        x = torch.zeros(B, GRID * GRID, PATCH_SYMBOLS)
        x[torch.arange(B)[:, None], pos, obs] = 1
    else:
        x = torch.zeros(B, MAX_PATCHES, PATCH_SYMBOLS + 4)
        x[:, :n, :PATCH_SYMBOLS] = F.one_hot(obs, PATCH_SYMBOLS).float()
        x[:, 1:n, PATCH_SYMBOLS:] = F.one_hot(moves, 4).float()
    return x.flatten(1)


def handbuilt_table(train):
    """P(symbol | position, digit) [49, 10, 16] by counting. With it the CHMM's transitions are
    T[move, (s', p + move, d), (s, p, d)] = P(s' | p + move, d)."""
    grid, digit = train
    counts = torch.ones(GRID * GRID, DIGITS, PATCH_SYMBOLS)
    where = torch.arange(GRID * GRID).expand_as(grid)
    counts.index_put_((where, digit[:, None].expand_as(grid), grid), torch.tensor(1.0), accumulate=True)
    return counts / counts.sum(-1, keepdim=True)


def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


def foveate(table, grid, chosen, once, g, n=MAX_PATCHES):
    """Run the hand-built CHMM on images [B, 49]. Returns P(digit) [B, n, 10] and positions [B, n].

    chosen  pick the move with the largest expected drop in digit entropy, else random moves
    once    ignore a patch seen before. A plain CHMM (once=False) counts it as fresh evidence,
            because its next symbol depends only on the current state.
    """
    B, b = len(grid), torch.arange(len(grid))
    rc, last = torch.full((B, 2), GRID // 2), torch.full((B,), -1)
    seen = torch.zeros(B, GRID * GRID, dtype=torch.bool)
    belief, probs, positions = torch.zeros(B, DIGITS), [], []
    for _ in range(n):
        pos = rc[:, 0] * GRID + rc[:, 1]
        counts = ~(seen[b, pos] & once)
        belief = (belief + table[pos, :, grid[b, pos]].log() * counts[:, None]).log_softmax(-1)
        seen[b, pos] = True
        probs.append(belief.exp())
        positions.append(pos)

        value = torch.rand(B, 4, generator=g)
        if chosen:
            to = (rc[:, None] + MOVES).clamp(0, GRID - 1)
            to = to[..., 0] * GRID + to[..., 1]
            joint = belief.exp()[:, None, :, None] * table[to]          # [B, move, digit, next symbol]
            symbol = joint.sum(2)
            after = (symbol * entropy((joint / symbol[:, :, None]).transpose(2, 3))).sum(-1)
            gain = (entropy(belief.exp())[:, None] - after) * ~(seen.gather(1, to) & once)
            value = gain + 1e-4 * value                                 # random tie-break
        to = rc[:, None] + MOVES
        ok = ((to >= 0) & (to < GRID)).all(-1) & ((torch.arange(4) != (last[:, None] + 2) % 4) | (last[:, None] < 0))
        last = torch.where(ok, value, -1.0).argmax(1)
        rc = to[b, last]
    return torch.stack(probs, 1), torch.stack(positions, 1)


# ---------------------------------------------------------------- training

def accuracy(predict, split, seed):
    """Accuracy after n = 1..32 patches. predict(obs, moves, pos) -> [B, n, 10]."""
    g = torch.Generator().manual_seed(seed)
    hits = torch.zeros(MAX_PATCHES)
    for grid, digit in zip(split[0].split(1000), split[1].split(1000)):
        p = predict(*walk(grid, MAX_PATCHES, g))
        if not torch.isfinite(p).all():
            raise FloatingPointError("non-finite digit probabilities")
        hits += (p.argmax(-1) == digit[:, None]).sum(0)
    return (hits / len(split[0])).numpy()


def result_path(method, seed, lr=None, clones=CLONES):
    size = "" if clones == CLONES else f"_clones{clones}"
    return os.path.join(OUT, f"{method}{size}{'' if lr is None else f'_lr{lr}'}_{seed}.npz")


def best_lr(method):
    files = glob.glob(os.path.join(OUT, f"{method}_lr*_0.npz"))
    if not files:
        raise FileNotFoundError(f"no seed-0 runs for {method}")
    return max((float(d["val"][-1].mean()), float(d["lr"])) for d in map(np.load, files))[1]


def train(args):
    torch.manual_seed(args.seed)
    data, _ = load()
    g = torch.Generator().manual_seed(args.seed)
    lr = None if args.method == "em" else args.lr or best_lr(args.method)
    tag, t0, val, used = f"{args.method} lr={lr} seed={args.seed}", time.time(), [], []
    dense = args.method.startswith("dense")

    if dense:
        told = args.method == "dense_pos"
        size = GRID * GRID * PATCH_SYMBOLS if told else MAX_PATCHES * (PATCH_SYMBOLS + 4)
        m = torch.nn.Sequential(torch.nn.Linear(size, 256), torch.nn.ReLU(), torch.nn.Linear(256, DIGITS))

        def predict(o, a, p):
            return torch.stack([m(dense_input(o[:, :n], a[:, :n - 1], p[:, :n], told)).softmax(-1) for n in range(1, MAX_PATCHES + 1)], 1)
    else:
        m = TorchCHMM(SYMBOLS * args.clones, ACTIONS, n_observations=SYMBOLS, seed=args.seed,
                      parameterization="softmax" if args.method.startswith("softmax") else "sqrt").to(args.device)
        T, Pi = m.transition_matrix().detach(), m.Pi_x.detach()

        def predict(o, a, p):
            return digit_probs(T, Pi, o.to(args.device), a.to(args.device)).cpu()

    if args.method != "em":
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.passes * -(-55_000 // args.batch))

    for i in range(1, args.passes + 1):
        stream = ([x.to(args.device) for x in b] for b in batches(data["train"], args.batch, g))
        if args.method == "em":
            T, Pi = em_step(T, Pi, (with_digit(o, a, d) for o, a, _, d in stream), 2e-3, SYMBOLS)
        else:
            for o, a, p, d in stream:
                opt.zero_grad()
                if dense:
                    loss = F.cross_entropy(m(dense_input(o, a, p, told)), d)
                elif args.method.endswith("_digit"):
                    p_digit = digit_probs(m.transition_matrix(), m.Pi_x, o, a)[:, -1]
                    loss = -p_digit.gather(1, d[:, None]).log().mean()
                else:
                    loss = -forward(m.transition_matrix(), m.Pi_x, *with_digit(o, a, d), SYMBOLS)[0].mean() / (o.shape[1] + 1)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{tag}: non-finite loss in pass {i}")
                loss.backward()
                opt.step()
                sched.step()
            if not dense:
                T, Pi = m.transition_matrix().detach(), m.Pi_x.detach()
        if i % args.eval_every == 0 or i == args.passes:
            with torch.no_grad():
                val.append(accuracy(predict, data["val"], 9001))
            used.append(i)
            mlflow.log_metrics({"val_accuracy_8": float(val[-1][7]), "val_accuracy_32": float(val[-1][31])}, step=i)
            print(f"{tag} pass={i} val acc n=8 {val[-1][7]:.3f} n=32 {val[-1][31]:.3f} [{time.time() - t0:.0f}s]", flush=True)

    with torch.no_grad():
        test = accuracy(predict, data["test"], 9002)
    os.makedirs(OUT, exist_ok=True)
    extra = {} if dense else {"T": T.cpu().numpy().astype(np.float16), "Pi": Pi.cpu().numpy()}
    np.savez_compressed(result_path(args.method, args.seed, lr, args.clones), val=np.array(val), passes=np.array(used), test=test,
                        lr=lr or np.nan, seconds=time.time() - t0, **extra)
    mlflow.log_param("lr_used", lr)
    mlflow.log_metric("test_accuracy_32", float(test[31]))
    tracking.curve("test_accuracy_by_patch", test)
    print(f"{tag} SAVED test n=32 {test[31]:.3f} [{time.time() - t0:.0f}s]", flush=True)


LOOK = {"em": ("EM", "#257de0"), "softmax": ("softmax", "#f47230"), "sqrt": ("sqrt", "#00b894")}
INK, MUTE, GRID_INK, GOOD, BAD = "#191919", "#666666", "#e4e4e4", "#0a7d33", "#d03b3b"


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID_INK, "axes.labelcolor": MUTE, "text.color": INK, "xtick.color": MUTE,
                         "ytick.color": MUTE, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False})
    return plt


@torch.no_grad()
def plot():
    plt = pyplot()
    data, _ = load()
    grid, digit = data["test"]
    table = handbuilt_table(data["train"])
    n = np.arange(1, MAX_PATCHES + 1)
    scores = {"after_32_patches": {}, "bits_per_patch": {}, "chosen_moves": {}}
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), layout="constrained", width_ratios=[1.25, .9, 1.1])

    # Accuracy against patches seen
    def curve(a, y, label, color, ls="-", nudge=0):
        a.plot(n, 100 * y, color=color, lw=2.2, ls=ls)
        a.annotate(f"{label} {100 * y[-1]:.0f}", (MAX_PATCHES, 100 * y[-1]), (6, nudge), textcoords="offset points", va="center")

    for m, (label, color) in ({"dense_pos": ("dense, told positions", INK), "dense": ("dense, told moves", MUTE)} | LOOK).items():
        runs = [np.load(result_path(m, s, None if m == "em" else best_lr(m)))["test"] for s in SEEDS]
        scores["after_32_patches"][m] = [float(v[-1]) for v in runs]
        curve(ax[0], np.mean(runs, 0), label, color, nudge={"sqrt": 4, "softmax": -4}.get(m, 0))
    walks = accuracy(lambda o, a, p: foveate_fixed(table, o, p), data["test"], 9002)
    scores["after_32_patches"]["handbuilt"] = float(walks[-1])
    curve(ax[0], walks, "hand-built CHMM", INK, ":")
    ax[0].set(xlabel="patches seen (random moves)", ylabel="test accuracy (%)", ylim=(0, 100))
    ax[0].set_title("Reading the digit")

    # How well each CHMM predicts the patches themselves
    obs, moves, pos = walk(grid[:2000], MAX_PATCHES, torch.Generator().manual_seed(9002))
    logp = table.log()[pos, :, obs].sum(1).logsumexp(-1) - np.log(DIGITS)
    scores["bits_per_patch"]["handbuilt"] = float(-logp.mean() / MAX_PATCHES / np.log(2))
    where = (table.mean(1))[pos, obs]
    scores["bits_per_patch"]["position_only"] = float(-where.log2().mean())
    for m in LOOK:
        scores["bits_per_patch"][m] = []
        for s in SEEDS:
            d = np.load(result_path(m, s, None if m == "em" else best_lr(m)))
            T = torch.tensor(d["T"].astype(np.float32))
            ll, _ = forward(T / T.sum(1, keepdim=True), torch.tensor(d["Pi"]), obs, moves, SYMBOLS)
            scores["bits_per_patch"][m].append(float(-ll.mean() / MAX_PATCHES / np.log(2)))
    for x, (m, (label, color)) in enumerate(LOOK.items()):
        v = scores["bits_per_patch"][m]
        ax[1].scatter(x + np.array([-.14, 0, .14]), v, s=75, color=color, edgecolor="white", lw=1.5, zorder=3)
        ax[1].annotate(f"{np.mean(v):.2f}", (x, max(v)), (0, 9), textcoords="offset points", ha="center")
    for key, label in (("handbuilt", "hand-built CHMM"), ("position_only", "knows only the position")):
        y = scores["bits_per_patch"][key]
        ax[1].axhline(y, color=INK, lw=1.2, ls=":")
        ax[1].text(2.5, y + .02, f"{label}: {y:.2f}", ha="right", va="bottom")
    ax[1].set_xticks(range(3), [v[0] for v in LOOK.values()])
    ax[1].set(xlim=(-.5, 2.5), ylabel="bits per patch (lower is better)")
    ax[1].set_title("Predicting the next patch")

    # Choosing where to look
    for once, ls in ((False, ":"), (True, "-")):
        for chosen, color in ((False, MUTE), (True, "#7a3ff2")):
            g = torch.Generator().manual_seed(9002)
            p, _ = foveate(table, grid, chosen, once, g)
            y = (p.argmax(-1) == digit[:, None]).float().mean(0).numpy()
            name = f"{'chosen' if chosen else 'random'}{', each place counted once' if once else ''}"
            scores["chosen_moves"][name] = y.tolist()
            ax[2].plot(n, 100 * y, color=color, lw=2.2, ls=ls, label=f"{name}: {100 * y[15]:.0f} at 16, {100 * y[-1]:.0f} at 32")
    ax[2].set(xlabel="patches seen", ylabel="test accuracy (%)", ylim=(0, 100))
    ax[2].set_title("Hand-built CHMM: random or chosen moves")
    ax[2].legend(frameon=False, loc="lower right")
    for a in ax:
        a.grid(axis="y", color=GRID_INK, lw=.8)
    ax[0].set_xlim(1, 47)
    ax[0].set_xticks([1, 8, 16, 24, 32])
    with open(os.path.join(OUT, "scores.json"), "w") as f:
        json.dump(scores, f, indent=2)
    fig.savefig(os.path.join(OUT, "fovea.png"), dpi=140)
    tracking.attach(tracking.study(*ABOUT, *STUDY), os.path.join(OUT, "fovea.png"), os.path.join(OUT, "scores.json"))
    print(json.dumps({k: v for k, v in scores.items() if k != "chosen_moves"}, indent=1))


def foveate_fixed(table, obs, pos):
    """Plain hand-built CHMM along a given walk."""
    return table.log()[pos, :, obs].cumsum(1).softmax(-1)


@torch.no_grad()
def animate(patches):
    """The first test image of each digit, read by the hand-built model with random and chosen moves.
    Each place counts once, which a plain CHMM cannot do (see foveate)."""
    data, _ = load()
    grid, digit = data["test"]
    pick = first_of_each(digit)
    table = handbuilt_table(data["train"])
    runs = [foveate(table, grid[pick], chosen, True, torch.Generator().manual_seed(0), n=patches) for chosen in (False, True)]
    draw_walks(runs, ("random moves", "chosen moves"), pick, "Hand-built (not learned) model, each place counted once.",
               "fovea" if patches == MAX_PATCHES else f"fovea_{patches}", 2.5 * patches / MAX_PATCHES)


def first_of_each(digit):
    """Index of the first test image of each digit."""
    return torch.stack([(digit == d).nonzero()[0, 0] for d in range(DIGITS)])


def draw_walks(runs, names, pick, caption, file, fps):
    """Animate two rows of walks over test images `pick`. runs: (P(digit) [10, n, 10], positions [10, n])."""
    plt = pyplot()
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    images = datasets.MNIST(os.path.join(HERE, "..", "mnist", "data"), train=False).data[pick].numpy() / 255
    patches = runs[0][1].shape[1]
    fig, ax = plt.subplots(2, DIGITS, figsize=(17, 4.6), layout="constrained")
    title = fig.suptitle("", x=.01, ha="left", fontsize=14)
    art = []
    for row, name in enumerate(names):
        for k in range(DIGITS):
            a = ax[row, k]
            a.set_xticks([]), a.set_yticks([])
            for side in a.spines.values():
                side.set_visible(False)
            art.append((a.imshow(np.zeros((28, 28, 3)), vmin=0, vmax=1), a.plot([], [], color="#ffb000", lw=1.4, alpha=.8)[0],
                        a.add_patch(Rectangle((0, 0), PATCH, PATCH, fill=False, ec="#ffb000", lw=2.2)), a.set_title("", fontsize=11)))
        ax[row, 0].set_ylabel(name, color=INK)

    def draw(t):
        title.set_text(f"{caption} Patch {t + 1} of {patches}. "
                       "Bright: seen so far. Above each image: best guess and confidence")
        for i, (im, path, box, text) in enumerate(art):
            (p, pos), k = runs[i // DIGITS], i % DIGITS
            top, left = FIRST + STRIDE * (pos[k, :t + 1] // GRID).numpy(), FIRST + STRIDE * (pos[k, :t + 1] % GRID).numpy()
            seen = np.full((28, 28), .28)
            for y, x in zip(top, left):
                seen[y:y + PATCH, x:x + PATCH] = 1
            im.set_data(np.repeat((.12 + .88 * images[k]) [:, :, None] * seen[:, :, None], 3, 2))
            path.set_data(left + PATCH // 2, top + PATCH // 2)
            box.set_xy((left[-1] - .5, top[-1] - .5))
            guess = int(p[k, t].argmax())
            text.set_text(f"{guess}  {100 * p[k, t, guess]:.0f}%")
            text.set_color(GOOD if guess == k else BAD)

    frames = list(range(patches)) + [patches - 1] * 6
    FuncAnimation(fig, draw, frames=frames).save(os.path.join(OUT, f"{file}.gif"), writer=PillowWriter(fps=fps), dpi=80)
    fig.savefig(os.path.join(OUT, f"{file}_last_frame.png"), dpi=110)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("method", choices=["em", "softmax", "sqrt", "softmax_digit", "sqrt_digit", "dense", "dense_pos"])
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--lr", type=float, default=None)
    t.add_argument("--clones", type=int, default=CLONES, help="clones per symbol")
    t.add_argument("--device", default="cpu", help="mps is ~3x faster than one core for the CHMMs")
    t.add_argument("--passes", type=int, default=10, help="passes over the 55,000 training images")
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--eval-every", type=int, default=1)
    t.add_argument("--note", default="", help="why this run exists, kept in MLflow")
    sub.add_parser("plot")
    sub.add_parser("animate").add_argument("--patches", type=int, default=MAX_PATCHES)
    args = ap.parse_args()
    if args.cmd == "train":
        with tracking.run(tracking.study(*ABOUT, *STUDY), f"{args.method} seed {args.seed}", args.note, vars(args), [__file__]):
            train(args)
    elif args.cmd == "animate":
        animate(args.patches)
    else:
        plot()


if __name__ == "__main__":
    main()
