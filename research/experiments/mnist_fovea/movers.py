"""
Can better eye movements read a digit in fewer patches?

A frozen reader turns the patches seen so far into P(digit). A mover picks the next of four moves.

Readers, by what they know at each step
    chmm          a CHMM fine-tuned by finetune.py: its own belief and digit readout
    gru           a recurrent network given the same symbols and moves, which builds its own memory
    dense         a dense network given a map of every symbol seen at each position (perfect memory)
    Dense control nets with no memory of their own ("sensation" and "perception"):
    patch         the raw 25 pixels of the current patch
    belief        the CHMM's belief, which already includes the patch's symbol
    patch_belief  both
Movers    random
          greedy   the move with the largest expected drop in digit entropy, one step ahead. Needs a
                   reader that predicts the next patch, so chmm only.
          learned  a small dense network on what the reader knows, trained by actor-critic. Its reward is the
                   rise in P(true digit) at each step, discounted, so earlier is better.
All movers obey the same rule: stay on the 7x7 grid and never go straight back.

Usage
    python movers.py greedy              # the CHMM with greedy moves
    python movers.py learn gru           # train the reader on random walks, freeze it, train its mover
    python movers.py animate gru         # results/mover_gru.gif, random against learned moves
    python movers.py plot                # results/movers.png, movers_scores.json
"""

import argparse
import glob
import json
import os
import time

import mlflow
import numpy as np
import torch
import torch.nn.functional as nnf

import run_fovea as F
import tracking

STUDY = ("movers", "Can learned eye movements read a digit in fewer patches, and what must the mover know? Each reader is trained on "
         "random walks and frozen, then a small dense network learns to move for it by actor-critic (reward: rise in the "
         "probability of the true digit, discounted 0.95 per patch).")
DISCOUNT = 0.95
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)


class CHMMReader:
    """Filtered belief over the hidden states. Only clones of the symbol just seen can be active."""

    net = None

    def __init__(self, T, R, Pi):
        self.T, self.R, self.Pi, self.size = T, R.view(F.DIGITS, F.PATCH_SYMBOLS, -1), Pi.view(F.PATCH_SYMBOLS, -1), len(Pi)
        self.blocks = F.blocks(T, F.PATCH_SYMBOLS)

    def reset(self, pos, symbol, patch):
        self._see(self.Pi[symbol], symbol)

    def observe(self, move, pos, symbol, patch):
        step = self.blocks[(move * F.PATCH_SYMBOLS + symbol) * F.PATCH_SYMBOLS + self.symbol]
        self._see(torch.bmm(step, self.belief[:, :, None])[:, :, 0], symbol)

    def _see(self, clones, symbol):
        self.belief, self.symbol = clones / clones.sum(1, keepdim=True), symbol

    def digit(self):
        p = torch.einsum("dbc,bc->bd", self.R[:, self.symbol], self.belief)
        return p / p.sum(1, keepdim=True)

    def full(self):
        """Belief over all states [B, N]."""
        x = self.belief.new_zeros(len(self.symbol), F.PATCH_SYMBOLS, self.belief.shape[1])
        x[torch.arange(len(x), device=x.device), self.symbol] = self.belief
        return x.flatten(1)

    def features(self):
        return self.full().sqrt()

    def gain(self):
        """Expected drop in digit entropy for each move [B, 4]."""
        ahead = (self.T @ self.full().T).permute(2, 0, 1).reshape(len(self.symbol), 4, F.PATCH_SYMBOLS, -1)
        joint = torch.einsum("bmsc,dsc->bmsd", ahead, self.R)
        after = (ahead.sum(-1) * F.entropy(joint / joint.sum(-1, keepdim=True).clamp_min(1e-30))).sum(-1)
        return F.entropy(self.digit())[:, None] - after


class DenseReader:
    """A map of the symbols seen at each position [B, 49 * 16]."""

    def __init__(self):
        self.size = F.GRID ** 2 * F.PATCH_SYMBOLS
        self.net = dense_net(self.size)

    def reset(self, pos, symbol, patch):
        self.seen = torch.zeros(len(symbol), self.size, device=symbol.device)
        self.observe(None, pos, symbol, patch)

    def observe(self, move, pos, symbol, patch):
        self.seen = self.seen.clone()
        self.seen[torch.arange(len(pos), device=pos.device), pos * F.PATCH_SYMBOLS + symbol] = 1

    def digit(self):
        return self.net(self.seen).softmax(1)

    def features(self):
        return self.seen


class ControlReader:
    """Dense net on the current patch's pixels, the CHMM's belief, or both. No memory of its own."""

    def __init__(self, chmm, patch):
        self.chmm, self.use_patch = chmm, patch
        self.size = (chmm.size if chmm else 0) + (F.PATCH ** 2 if patch else 0)
        self.net = dense_net(self.size)

    def reset(self, pos, symbol, patch):
        self.patch = patch
        if self.chmm:
            self.chmm.reset(pos, symbol, patch)

    def observe(self, move, pos, symbol, patch):
        self.patch = patch
        if self.chmm:
            self.chmm.observe(move, pos, symbol, patch)

    def features(self):
        return torch.cat(([self.chmm.features()] if self.chmm else []) + ([self.patch] if self.use_patch else []), 1)

    def digit(self):
        return self.net(self.features()).softmax(1)


class GRUReader:
    """Recurrent memory over the symbols seen and the moves taken."""

    def __init__(self, hidden=256):
        self.size = hidden
        self.net = torch.nn.ModuleDict({"cell": torch.nn.GRUCell(F.PATCH_SYMBOLS + 4, hidden), "head": torch.nn.Linear(hidden, F.DIGITS)})

    def reset(self, pos, symbol, patch):
        self.state = torch.zeros(len(symbol), self.size, device=symbol.device)
        self._step(torch.zeros(len(symbol), 4, device=symbol.device), symbol)

    def observe(self, move, pos, symbol, patch):
        self._step(nnf.one_hot(move, 4).float(), symbol)

    def _step(self, move, symbol):
        self.state = self.net["cell"](torch.cat([nnf.one_hot(symbol, F.PATCH_SYMBOLS).float(), move], 1), self.state)

    def digit(self):
        return self.net["head"](self.state).softmax(1)

    def features(self):
        return self.state


def dense_net(size):
    return torch.nn.Sequential(torch.nn.Linear(size, 256), torch.nn.ReLU(), torch.nn.Linear(256, F.DIGITS))


READERS = ("chmm", "gru", "dense", "patch", "belief", "patch_belief")


def make_reader(name, model, device):
    """The reader with an untrained net (the CHMM itself comes trained)."""
    if name == "dense":
        reader = DenseReader()
    elif name == "gru":
        reader = GRUReader()
    elif name == "chmm":
        return load_chmm(model, device)
    else:
        reader = ControlReader(load_chmm(model, device) if "belief" in name else None, "patch" in name)
    reader.net.to(device)
    return reader


class Mover(torch.nn.Module):
    """Move logits and a value estimate from the reader's state and its P(digit)."""

    def __init__(self, size):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(size + F.DIGITS, 256), torch.nn.ReLU(), torch.nn.Linear(256, 5))

    def forward(self, reader, p):
        out = self.net(torch.cat([reader.features(), p], 1))
        return out[:, :4], out[:, 4]


def look(reader, grid, choose, n, g, pixels=None, grad=False):
    """Read images for n patches. choose(reader, p, ok, noise) -> move [B].

    grid [B, 49] symbols, pixels [B, 49, 25] (only the patch readers need them). grad: train the reader.
    Returns P(digit) [B, n, 10] and positions [B, n]."""
    dev, B = grid.device, len(grid)
    rows, steps = torch.arange(B, device=dev), F.MOVES.to(dev)
    rc = torch.full((B, 2), F.GRID // 2, device=dev)
    last = torch.full((B,), -1, device=dev)
    probs, positions = [], []
    for t in range(n):
        pos = rc[:, 0] * F.GRID + rc[:, 1]
        patch = None if pixels is None else pixels[rows, pos]
        with torch.set_grad_enabled(grad):
            reader.observe(last, pos, grid[rows, pos], patch) if t else reader.reset(pos, grid[rows, pos], patch)
            probs.append(reader.digit())
        positions.append(pos)
        if t == n - 1:
            break
        to = rc[:, None] + steps
        ok = ((to >= 0) & (to < F.GRID)).all(-1) & ((torch.arange(4, device=dev) != (last[:, None] + 2) % 4) | (last[:, None] < 0))
        last = choose(reader, probs[-1], ok, torch.rand(B, 4, generator=g).to(dev))
        rc = to[rows, last]
    return torch.stack(probs, 1), torch.stack(positions, 1)


def random_move(reader, p, ok, noise):
    return torch.where(ok, noise, -1.0).argmax(1)


def greedy_move(reader, p, ok, noise):
    return torch.where(ok, reader.gain() + 1e-4 * noise, -1.0).argmax(1)


def learned_move(mover):
    """Samples from the mover's distribution (Gumbel trick), as in training."""
    def choose(reader, p, ok, noise):
        logits, _ = mover(reader, p)
        return torch.where(ok, logits - (-noise.clamp(1e-9, 1 - 1e-7).log()).log(), -1e9).argmax(1)
    return choose


def episode_loss(reader, mover, grid, digit, n, g, pixels=None):
    """Actor-critic loss over one batch of walks."""
    logp, values, entropies = [], [], []

    def choose(reader, p, ok, noise):
        logits, value = mover(reader, p)
        logits = logits.masked_fill(~ok, -1e9).log_softmax(1)
        move = (logits.detach() - (-noise.clamp(1e-9, 1 - 1e-7).log()).log()).argmax(1)
        logp.append(logits.gather(1, move[:, None])[:, 0])
        values.append(value)
        entropies.append(F.entropy(logits.exp()))
        return move

    probs, _ = look(reader, grid, choose, n, g, pixels)
    right = probs[torch.arange(len(grid), device=grid.device), :, digit]
    returns, tail = [], 0
    for r in (right[:, 1:] - right[:, :-1]).flip(1).unbind(1):
        tail = r + DISCOUNT * tail
        returns.insert(0, tail)
    returns, values = torch.stack(returns, 1), torch.stack(values, 1)
    edge = returns - values.detach()
    edge = edge / edge.std().clamp_min(1e-6)
    return -(torch.stack(logp, 1) * edge).mean() + nnf.mse_loss(values, returns) - 0.01 * torch.stack(entropies, 1).mean()


@torch.no_grad()
def score(reader, choose, split, seed, device):
    """Accuracy and mean new places by patch, and (patches, accuracy) when stopping at each confidence."""
    g, n = torch.Generator().manual_seed(seed), F.MAX_PATCHES
    P, Pos = [], []
    for grid, pixels in zip(split[0].split(500), split[2].split(500)):
        p, pos = look(reader, grid.to(device), choose, n, g, pixels.to(device))
        if not torch.isfinite(p).all():
            raise FloatingPointError("non-finite digit probabilities")
        P.append(p.cpu()), Pos.append(pos.cpu())
    P, Pos = torch.cat(P), torch.cat(Pos)
    hit = (P.argmax(-1) == split[1][:, None]).float()
    places = torch.stack([torch.zeros(len(Pos), F.GRID ** 2).scatter_(1, Pos[:, :k], 1.0).sum(1).mean() for k in range(1, n + 1)])
    stops = []
    for c in THRESHOLDS:
        sure = P.max(-1).values >= c
        at = torch.where(sure.any(1), sure.float().argmax(1), n - 1)
        stops.append((at.float().mean().item() + 1, hit.gather(1, at[:, None]).mean().item()))
    return {"accuracy": hit.mean(0).numpy(), "places": places.numpy(), "stops": np.array(stops)}


def load_chmm(name, device):
    d = np.load(os.path.join(F.OUT, f"finetune_{name}.npz"))
    T, R, Pi = (torch.tensor(d[k].astype(np.float32)) for k in ("T", "R", "Pi"))
    return CHMMReader((T / T.sum(1, keepdim=True)).to(device), (R / R.sum(0)).to(device), (Pi / Pi.sum()).to(device))


def load_data():
    """run_fovea's splits, each with the raw patches added: (symbols, digits, pixels)."""
    data, _ = F.load()
    root = os.path.join(F.HERE, "..", "mnist", "data")
    train, test = (F.patches(F.datasets.MNIST(root, train=t).data) for t in (True, False))
    return {"train": (*data["train"], train[:55_000]), "val": (*data["val"], train[55_000:]), "test": (*data["test"], test)}


def train_map_reader(reader, data, device):
    """The dense_pos control of run_fovea.py with its selected learning rate: one readout per walk."""
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(reader.net.parameters(), lr=F.best_lr("dense_pos"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10 * 215)
    for _ in range(10):
        for o, a, p, d in F.batches(data["train"][:2], 256, g):
            opt.zero_grad()
            nnf.cross_entropy(reader.net(F.dense_input(o, a, p, True).to(device)), d.to(device)).backward()
            opt.step()
            sched.step()


def train_reader(reader, data, device, lr, passes, seed):
    """Random walks of 32 patches, scored on the digit after every patch."""
    g, t0 = torch.Generator().manual_seed(seed), time.time()
    opt = torch.optim.Adam(reader.net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, passes * -(-55_000 // 256))
    val = tuple(x[:2000] for x in data["val"])
    for i in range(1, passes + 1):
        for idx in torch.randperm(55_000, generator=g).split(256):
            grid, digit, pixels = (x[idx].to(device) for x in data["train"])
            p, _ = look(reader, grid, random_move, F.MAX_PATCHES, g, pixels, grad=True)
            loss = -p[torch.arange(len(idx), device=device), :, digit].clamp_min(1e-12).log().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite reader loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.net.parameters(), 1.0)
            opt.step()
            sched.step()
        a = score(reader, random_move, val, 9001, device)["accuracy"]
        mlflow.log_metrics({"reader_val_accuracy_8": float(a[7]), "reader_val_accuracy_32": float(a[31])}, step=i)
        print(f"reader pass={i} val acc n=8 {a[7]:.3f} n=32 {a[31]:.3f} [{time.time() - t0:.0f}s]", flush=True)


def save(reader, mover, seed, result):
    path = os.path.join(F.OUT, f"movers_{reader}_{mover}_{seed}.npz")
    np.savez_compressed(path, **result)
    a = result["accuracy"]
    mlflow.log_metrics({f"test_accuracy_{mover}_{n}": float(a[n - 1]) for n in (4, 8, 16, 32)})
    tracking.curve(f"test_accuracy_{mover}_by_patch", a)
    mlflow.log_artifact(path)
    print(f"{reader} {mover} seed={seed} SAVED test n=4 {a[3]:.3f} n=8 {a[7]:.3f} n=16 {a[15]:.3f} n=32 {a[31]:.3f}", flush=True)


def learn(args, data):
    torch.manual_seed(args.seed)
    reader = make_reader(args.reader, args.model, args.device)
    if args.reader == "dense":
        train_map_reader(reader, data, args.device)
    elif reader.net is not None:
        train_reader(reader, data, args.device, args.reader_lr, args.reader_passes, args.seed)
    if reader.net is not None:
        reader.net.requires_grad_(False)
    save(args.reader, "random", args.seed, score(reader, random_move, data["test"], 9002, args.device))
    g, t0 = torch.Generator().manual_seed(args.seed), time.time()
    mover = Mover(reader.size).to(args.device)
    opt = torch.optim.Adam(mover.parameters(), lr=args.lr)
    val = tuple(x[:2000] for x in data["val"])
    for i in range(1, args.passes + 1):
        for idx in torch.randperm(55_000, generator=g).split(512):
            grid, digit, pixels = (x[idx].to(args.device) for x in data["train"])
            loss = episode_loss(reader, mover, grid, digit, F.MAX_PATCHES, g, pixels)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite mover loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
        a = score(reader, learned_move(mover), val, 9001, args.device)["accuracy"]
        mlflow.log_metrics({"val_accuracy_8": float(a[7]), "val_accuracy_16": float(a[15]), "val_accuracy_32": float(a[31])}, step=i)
        print(f"{args.reader} learned seed={args.seed} pass={i} val acc n=8 {a[7]:.3f} n=16 {a[15]:.3f} n=32 {a[31]:.3f} [{time.time() - t0:.0f}s]", flush=True)
    weights = os.path.join(F.OUT, f"mover_{args.reader}_{args.seed}.pt")
    torch.save({"mover": mover.state_dict(), "net": reader.net.state_dict() if reader.net is not None else None, "model": args.model}, weights)
    mlflow.log_artifact(weights)
    save(args.reader, "learned", args.seed, score(reader, learned_move(mover), data["test"], 9002, args.device))


CAPTIONS = {
    "chmm": "Fine-tuned CHMM, not told positions.",
    "gru": "GRU given symbols and moves, not told positions.",
    "dense": "Dense reader, told each patch's position.",
    "patch": "Dense net on the current patch's pixels only.",
    "belief": "Dense net on the CHMM's belief only.",
    "patch_belief": "Dense net on the current patch's pixels and the CHMM's belief.",
}


@torch.no_grad()
def animate(name, device):
    """A reader on the first test image of each digit, with random and learned moves."""
    data = load_data()
    grid, digit, pixels = data["test"]
    pick = F.first_of_each(digit)
    saved = torch.load(os.path.join(F.OUT, f"mover_{name}_0.pt"), map_location=device)
    reader = make_reader(name, saved["model"], device)
    if reader.net is not None:
        reader.net.load_state_dict(saved["net"])
    mover = Mover(reader.size).to(device)
    mover.load_state_dict(saved["mover"])
    runs = []
    for choose in (random_move, learned_move(mover)):
        p, pos = look(reader, grid[pick].to(device), choose, F.MAX_PATCHES, torch.Generator().manual_seed(0), pixels[pick].to(device))
        runs.append((p.cpu(), pos.cpu()))
    F.draw_walks(runs, ("random moves", "learned moves"), pick, CAPTIONS[name], f"mover_{name}", 2)
    tracking.attach(tracking.study(*F.ABOUT, *STUDY), *(os.path.join(F.OUT, f"mover_{name}{x}") for x in (".gif", "_last_frame.png")))


# Told position or perfect memory: ink. Own memory: green. CHMM-based: blues. No memory: gray.
LOOK = {"dense": ("map of all patches", "#191919"), "gru": ("GRU", "#00a37a"), "patch_belief": ("patch + CHMM belief", "#7a3ff2"),
        "belief": ("CHMM belief", "#257de0"), "chmm": ("CHMM's own readout", "#f47230"), "patch": ("patch only", "#8a8a8a")}


def results(reader, mover):
    """Mean over seeds of each saved array, and the number of seeds."""
    files = sorted(glob.glob(os.path.join(F.OUT, f"movers_{reader}_{mover}_[0-9].npz")))
    if not files:
        raise FileNotFoundError(f"no runs for {reader} with {mover} moves")
    runs = [np.load(f) for f in files]
    return {k: np.mean([x[k] for x in runs], 0) for k in ("accuracy", "places", "stops")} | {"seeds": len(runs)}


def spread(ys, gap):
    """Nudge label heights at least `gap` apart, keeping their order and staying near their lines."""
    order, out = np.argsort(ys), np.array(ys, float)
    for _ in range(200):
        for a, b in zip(order, order[1:]):
            short = gap - (out[b] - out[a])
            if short > 1e-6:
                out[a], out[b] = out[a] - short / 2, out[b] + short / 2
    return out


def plot():
    plt = F.pyplot()
    learned, rand = ({k: results(k, m) for k in LOOK} for m in ("learned", "random"))
    greedy = results("chmm", "greedy")
    n = np.arange(1, F.MAX_PATCHES + 1)
    fig, ax = plt.subplots(1, 3, figsize=(19, 6), layout="constrained", width_ratios=[1.35, 1.1, 1])

    heights = spread([100 * v["accuracy"][-1] for v in learned.values()], 4.5)
    for (name, (label, color)), h in zip(LOOK.items(), heights):
        y = 100 * learned[name]["accuracy"]
        ax[0].plot(n, y, color=color, lw=2.2)
        ax[0].annotate(f"{label} {y[-1]:.0f}", (F.MAX_PATCHES, h), (7, 0), textcoords="offset points", va="center")
    ax[0].set(xlabel="patches seen", ylabel="test accuracy (%)", ylim=(0, 100), xlim=(1, 52))
    ax[0].set_xticks([1, 8, 16, 24, 32])
    ax[0].set_title("Reading the digit with learned moves")

    names = list(LOOK)[::-1]
    for row, name in enumerate(names):
        color = LOOK[name][1]
        lo, hi = 100 * rand[name]["accuracy"][7], 100 * learned[name]["accuracy"][7]
        ax[1].plot([lo, hi], [row, row], color=color, lw=2)
        ax[1].scatter(lo, row, s=75, facecolor="white", edgecolor=color, lw=2, zorder=3, label="random moves" if row == 0 else None)
        ax[1].scatter(hi, row, s=75, color=color, edgecolor="white", zorder=3, label="learned moves" if row == 0 else None)
        ax[1].annotate(f"{lo:.0f} to {hi:.0f}", (max(lo, hi), row), (10, 0), textcoords="offset points", va="center")
    ax[1].scatter(100 * greedy["accuracy"][7], names.index("chmm"), marker="D", s=60, color=LOOK["chmm"][1], edgecolor="white", zorder=4,
                  label=f"greedy moves (CHMM only): {100 * greedy['accuracy'][7]:.0f}")
    ax[1].set_yticks(range(len(names)), [LOOK[k][0] for k in names])
    ax[1].set(xlim=(0, 110), ylim=(-.6, len(names) - .2), xlabel="test accuracy after 8 patches (%)")
    ax[1].set_title("What learning to move adds, at 8 patches")
    ax[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(-.1, -.11), ncols=3, fontsize=10, columnspacing=1)

    for name, (label, color) in LOOK.items():
        x, y = learned[name]["stops"].T
        ax[2].plot(x, 100 * y, color=color, lw=2, marker="o", ms=5, label=label)
    ax[2].set(xlabel="average patches used", ylabel="test accuracy (%)", xlim=(0, 33), ylim=(0, 100))
    ax[2].set_title("Stopping once confident")
    ax[2].text(1, 3, "Each dot: stop at 50% ... 99.9% confidence.\nColours as on the left.", color=F.MUTE, va="bottom", fontsize=10)
    for a in ax:
        a.grid(axis="x" if a is ax[1] else "y", color=F.GRID_INK, lw=.8)

    png, scores = os.path.join(F.OUT, "movers.png"), os.path.join(F.OUT, "movers_scores.json")
    fig.savefig(png, dpi=140)
    table = {f"{k}_{m}": {"seeds": v["seeds"], "places_at_32": float(v["places"][31]), **{f"accuracy_{i}": float(v["accuracy"][i - 1]) for i in (4, 8, 16, 32)}}
             for m, group in (("random", rand), ("learned", learned), ("greedy", {"chmm": greedy})) for k, v in group.items()}
    with open(scores, "w") as f:
        json.dump(table, f, indent=2)
    tracking.attach(tracking.study(*F.ABOUT, *STUDY), png, scores)
    for k, v in table.items():
        print(f"{k:24s}", " ".join(f"{x}={y:.3f}" if isinstance(y, float) else f"{x}={y}" for x, y in v.items()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("greedy")
    l = sub.add_parser("learn")
    l.add_argument("reader", choices=READERS)
    l.add_argument("--seed", type=int, default=0)
    l.add_argument("--passes", type=int, default=10, help="passes for the mover")
    l.add_argument("--lr", type=float, default=1e-3)
    l.add_argument("--reader-passes", type=int, default=10)
    l.add_argument("--reader-lr", type=float, default=1e-3)
    for x in (t, l):
        x.add_argument("--model", default="em_handbuilt", help="CHMM saved by finetune.py")
        x.add_argument("--note", default="", help="why this run exists, kept in MLflow")
    a = sub.add_parser("animate")
    a.add_argument("reader", choices=READERS)
    for x in (t, l, a):
        x.add_argument("--device", default="mps")
    sub.add_parser("plot")
    args = ap.parse_args()
    if args.cmd == "plot":
        return plot()
    if args.device == "mps":
        torch.mps.set_per_process_memory_fraction(0.45)                     # fail instead of swapping
    if args.cmd == "animate":
        return animate(args.reader, args.device)
    name = "chmm greedy" if args.cmd == "greedy" else f"{args.reader} seed {args.seed}"
    data = load_data()
    with tracking.run(tracking.study(*F.ABOUT, *STUDY), name, args.note, vars(args) | {"discount": DISCOUNT}, [__file__, F.__file__]):
        if args.cmd == "greedy":
            save("chmm", "greedy", 0, score(load_chmm(args.model, args.device), greedy_move, data["test"], 9002, args.device))
        else:
            learn(args, data)


if __name__ == "__main__":
    main()
