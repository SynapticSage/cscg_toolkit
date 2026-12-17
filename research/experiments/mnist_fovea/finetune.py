"""
Does a CHMM that already reads digits keep doing so when it is trained?

run_fovea.py trains CHMMs from random transitions and they forget the digit. Here the same three
learners (em, softmax, sqrt), with the same objective and walks, start from a hand-built CHMM whose
states are (symbol, position, digit), or from random transitions at the same size.

    accuracy holds after training    finding the solution from a random start is the problem
    accuracy falls while the model predicts the walks better    the objective gives the digit up

Same model as run_fovea.py, stored compactly: nothing follows a digit, so each digit is one state,
and the read action is its own table R = P(digit | state).

Usage
    python finetune.py train sqrt handbuilt --lr 0.001
"""

import argparse
import os
import time

import mlflow
import numpy as np
import torch

import run_fovea as F
import tracking
from chmm_jax.pytorch_bridge import _SimplexParams

STUDY = ("fine-tune", "Do CHMMs that already read digits keep doing so when trained? Each learner starts from a hand-built CHMM "
         "(states = symbol, position, digit; trimmed to 256 per symbol, 5% random leak) or from random transitions at the same "
         "size. If accuracy holds, the earlier failures came from the random start and size, not from the objective.")
CLONES = 256     # per symbol; keeps 95% of the hand-built model's use, all of it would need 490
LEAK = 0.05
LONG = 96        # also test on walks this long: 32 random moves see only 66% of the ink, 96 see 93%
CHUNK = 64       # sequences per forward pass, to bound memory


def handbuilt(table, clones, leak, places):
    """(T, R, Pi) of the hand-built CHMM with each symbol's most used (position, digit) pairs.

    table    P(symbol | position, digit) from run_fovea.handbuilt_table
    places   how often a walk visits each position
    leak     share of random transitions mixed in. The learners scale updates by the current value,
             so from exact zeros they could not forget the digit even if the objective favoured it.
    """
    P, D, S, G = len(table), F.DIGITS, F.PATCH_SYMBOLS, F.GRID
    emit = table.reshape(P * D, S)                                          # row = position * D + digit
    keep = (emit * places.repeat_interleave(D)[:, None]).topk(clones, 0).indices
    slot = torch.full((P * D, S), -1).scatter_(0, keep, torch.arange(clones)[:, None].expand(-1, S))
    place, digit = keep.T.flatten() // D, keep.T.flatten() % D              # of every state
    source = torch.arange(S * clones)

    T = torch.zeros(len(F.MOVES), S * clones, S * clones)
    for a, step in enumerate(F.MOVES):
        to = torch.stack([place // G, place % G], 1) + step
        inside = ((to >= 0) & (to < G)).all(1)
        row = (to[:, 0] * G + to[:, 1]) * D + digit
        for s in range(S):
            ok = inside.clone()
            ok[inside] = slot[row[inside], s] >= 0
            T[a, s * clones + slot[row[ok], s], source[ok]] = emit[row[ok], s]
    R = torch.zeros(D, S * clones)
    R[digit, source] = 1
    Pi = emit[keep.T.flatten(), source // clones] * (place == P // 2)

    def mix(p):
        total = p.sum(-2, keepdim=True)                                     # 0: walks off the grid
        p = torch.where(total > 0, p / total.clamp_min(1e-12), 1 / p.shape[-2])
        return p.mul_(1 - leak).add_(random_like(p), alpha=leak)
    return mix(T), mix(R), mix(Pi[:, None])[:, 0]


def random_like(p):
    r = torch.rand(p.shape, generator=torch.Generator().manual_seed(0))
    return r.div_(r.sum(-2, keepdim=True))


class Params(_SimplexParams, torch.nn.Module):
    """The toolkit's free parameters for T and Pi, plus the same for R."""

    def __init__(self, T, R, Pi, parameterization):
        super().__init__()
        self._init_params(T, Pi, parameterization)
        self.read = torch.nn.Parameter(self._to_free(R))

    def probs(self):
        return self.transition_matrix(), self._to_probs(self.read), self.Pi_x


def log_joint(T, R, Pi, obs, moves, digit):
    """log P(patches, digit | moves) [B]."""
    ll, belief = F.forward(T, Pi, obs, moves, F.PATCH_SYMBOLS)
    C = belief.shape[-1]
    read = R.view(F.DIGITS, F.PATCH_SYMBOLS, C)[digit, obs[:, -1]]
    return ll + (read * belief[:, -1]).sum(1).log()


def gradients(probs, obs, moves, digit):
    """Summed log-likelihood and its gradient in (T, R, Pi), a chunk at a time."""
    leaf, total = [p.detach().requires_grad_() for p in probs], 0.0
    for o, a, d in zip(obs.split(CHUNK), moves.split(CHUNK), digit.split(CHUNK)):
        ll = log_joint(*leaf, o, a, d).sum()
        ll.backward()
        total += ll.item()
    if not np.isfinite(total):
        raise FloatingPointError("non-finite log-likelihood")
    # A one-patch walk has no moves, so T gets no gradient from it.
    return total, [torch.zeros_like(p) if p.grad is None else p.grad for p in leaf]


@torch.no_grad()
def evaluate(probs, split, seed, device, length=F.MAX_PATCHES):
    """Accuracy after n = 1..length patches, and bits per patch of the walks."""
    T, R, Pi = probs
    g, hits, ll = torch.Generator().manual_seed(seed), torch.zeros(length), 0.0
    size = 8000 // length
    for grid, digit in zip(split[0].split(size), split[1].split(size)):
        obs, moves, _ = F.walk(grid, length, g)
        obs, moves = obs.to(device), moves.to(device)
        l, belief = F.forward(T, Pi, obs, moves, F.PATCH_SYMBOLS)
        read = R.view(F.DIGITS, F.PATCH_SYMBOLS, -1)[:, obs]                # [digit, B, n, C]
        p = torch.einsum("dbnc,bnc->bnd", read, belief).cpu()
        if not torch.isfinite(p).all():
            raise FloatingPointError("non-finite digit probabilities")
        hits += (p.argmax(-1) == digit[:, None]).sum(0)
        ll += l.sum().item()
    n = len(split[0])
    return (hits / n).numpy(), -ll / (n * length) / np.log(2)


def start_from(start, data, device, clones=CLONES):
    if start == "handbuilt":
        _, _, pos = F.walk(torch.zeros(20_000, F.GRID ** 2, dtype=torch.long), F.MAX_PATCHES, torch.Generator().manual_seed(0))
        probs = handbuilt(F.handbuilt_table(data["train"]), clones, LEAK, torch.bincount(pos.flatten(), minlength=F.GRID ** 2).float())
    else:
        N = F.PATCH_SYMBOLS * clones
        probs = random_like(torch.empty(4, N, N)), random_like(torch.empty(F.DIGITS, N)), random_like(torch.empty(N, 1))[:, 0]
    return [p.to(device) for p in probs]


def update(m, opt, batch):
    """One gradient step."""
    live = m.probs()
    _, grads = gradients(live, *batch)
    opt.zero_grad()
    torch.autograd.backward(live, [-g / (len(batch[0]) * (batch[0].shape[1] + 1)) for g in grads])
    opt.step()


def path(method, start):
    return os.path.join(F.OUT, f"finetune_{method}_{start}.npz")


def train(args):
    if args.device == "mps":
        torch.mps.set_per_process_memory_fraction(args.memory)              # fail instead of swapping
    data, _ = F.load()
    g, t0 = torch.Generator().manual_seed(0), time.time()
    probs, log = start_from(args.start, data, args.device), []
    tag = f"{args.method} {args.start} lr={args.lr}"
    val = tuple(x[:2000] for x in data["val"])

    def report(i):
        acc, bits = evaluate(probs, val, 9001, args.device)
        log.append((i, acc[31], bits))
        # Steps are hundredths of a pass, as MLflow steps are whole numbers.
        mlflow.log_metrics({"val_accuracy_32": float(acc[31]), "val_bits_per_patch": float(bits)}, step=round(100 * i))
        print(f"{tag} pass={i:g} val acc n=32 {acc[31]:.3f} bits/patch {bits:.3f} [{time.time() - t0:.0f}s]", flush=True)

    report(0)
    if args.method != "em":
        m = Params(*probs, args.method).to(args.device)
        opt = torch.optim.Adam(m.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.passes * -(-55_000 // 256))
    for i in range(1, args.passes + 1):
        counts = None
        for k, (o, a, _, d) in enumerate(F.batches(data["train"], 256, g), 1):
            batch = [x.to(args.device) for x in (o, a, d)]
            if args.method == "em":
                _, grads = gradients(probs, *batch)
                counts = grads if counts is None else [c.add_(x) for c, x in zip(counts, grads)]
            else:
                update(m, opt, batch)
                sched.step()
                if i == 1 and k in (20, 70):                                # the fast early changes
                    probs = [p.detach() for p in m.probs()]
                    report(k * 256 / 55_000)
        if args.method == "em":                                             # counts are p * dLL/dp
            smooth = 2e-3 * (F.CLONES / CLONES) ** 2                        # same share of a column as before
            probs = [(p * c + smooth) for p, c in zip(probs, counts)]
            probs = [p / p.sum(-2 if p.dim() > 1 else 0, keepdim=True) for p in probs]
        else:
            probs = [p.detach() for p in m.probs()]
        report(i)
    test, bits = evaluate(probs, data["test"], 9002, args.device)
    longer, _ = evaluate(probs, data["test"], 9002, args.device, LONG)
    np.savez_compressed(path(args.method, args.start), log=np.array(log), test=test, test_bits=bits, test_long=longer,
                        lr=args.lr or np.nan, **{k: p.cpu().numpy().astype(np.float16) for k, p in zip(("T", "R", "Pi"), probs)})
    mlflow.log_metrics({"test_accuracy_32": float(test[31]), f"test_accuracy_{LONG}": float(longer[-1]), "test_bits_per_patch": float(bits)})
    tracking.curve("test_accuracy_by_patch", longer)
    print(f"{tag} SAVED test n=32 {test[31]:.3f} n={LONG} {longer[-1]:.3f} bits/patch {bits:.3f} [{time.time() - t0:.0f}s]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("method", choices=["em", "softmax", "sqrt"])
    t.add_argument("start", choices=["handbuilt", "random"])
    t.add_argument("--lr", type=float, default=None)
    t.add_argument("--passes", type=int, default=5)
    t.add_argument("--device", default="mps")
    t.add_argument("--memory", type=float, default=0.4, help="share of GPU memory allowed on mps")
    t.add_argument("--note", default="", help="why this run exists, kept in MLflow")
    args = ap.parse_args()
    if args.method != "em" and args.lr is None:
        ap.error("softmax and sqrt need --lr")
    with tracking.run(tracking.study(*F.ABOUT, *STUDY), f"{args.method} from {args.start}", args.note,
                      vars(args) | {"clones": CLONES, "leak": LEAK}, [__file__, F.__file__]):
        train(args)


if __name__ == "__main__":
    main()
