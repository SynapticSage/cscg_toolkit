"""
Accuracy against parameter count, for walks of random moves.

    python param_budget.py prune                # fine-tuned CHMM, keeping its most used transitions
    python param_budget.py small dense 16       # dense net or GRU with that many hidden units
    python param_budget.py small gru 32
    python param_budget.py plot                 # results/budget.png (needs cost.py and movers.py plot)

Pruning keeps the K entries of (T, R, Pi) with the largest expected use on 15,000 training images,
with no retraining. Pruned entries share a 0.1% floor, so no walk becomes impossible. K counts
values only: storing a sparse table also needs the index of each entry.
"""

import argparse
import glob
import json
import os

import mlflow
import numpy as np
import torch

import finetune as Q
import movers as M
import run_fovea as F
import tracking

STUDY = ("parameter-budget", "Can a CHMM match dense nets or GRUs at equal or fewer parameters? Readers only, random moves, 32 patches.")
BUDGETS = (20_000, 50_000, 100_000, 200_000, 400_000, 1_000_000, 3_000_000, 10_000_000)
FLOOR = 1e-3


def prune(probs, use, k):
    """Keep the k most used entries over all tables; renormalise each column."""
    cut = torch.cat([u.flatten() for u in use]).topk(k).values[-1]
    out = []
    for p, u in zip(probs, use):
        dim = -2 if p.dim() > 1 else 0
        kept = p * (u >= cut)
        total = kept.sum(dim, keepdim=True)
        kept = torch.where(total > 0, kept / total.clamp_min(1e-30), 1 / p.shape[dim])
        out.append(kept.mul_(1 - FLOOR).add_(FLOOR / p.shape[dim]))
    return out


def run_prune(args, data):
    full = M.load_chmm(args.model, "cpu")
    probs = full.T, full.R.flatten(1), full.Pi.flatten()
    Q.CHUNK = 250
    obs, moves, _ = F.walk(data["train"][0][:15_000], F.MAX_PATCHES, torch.Generator().manual_seed(0))
    _, grads = Q.gradients(probs, obs, moves, data["train"][1][:15_000])
    use = [p * g for p, g in zip(probs, grads)]                             # expected counts
    del grads
    rows = []
    for k in (*BUDGETS, None):
        reader = full if k is None else M.CHMMReader(*prune(probs, use, k))
        a = M.score(reader, M.random_move, data["test"], 9002, "cpu")["accuracy"]
        k = k or sum(p.numel() for p in probs)
        rows.append((k, a[7], a[31]))
        mlflow.log_metrics({"test_accuracy_8": float(a[7]), "test_accuracy_32": float(a[31])}, step=k)
        print(f"chmm pruned parameters={k} test n=8 {a[7]:.3f} n=32 {a[31]:.3f}", flush=True)
    np.savez(os.path.join(F.OUT, "budget_chmm.npz"), rows=np.array(rows))


def run_small(args, data):
    torch.manual_seed(0)
    if args.kind == "gru":
        reader = M.GRUReader(args.hidden)
        M.train_reader(reader, data, "cpu", 3e-3, 30, 0)
    else:
        reader = M.DenseReader()
        reader.net = torch.nn.Sequential(torch.nn.Linear(reader.size, args.hidden), torch.nn.ReLU(), torch.nn.Linear(args.hidden, F.DIGITS))
        M.train_map_reader(reader, data, "cpu")
    k = sum(p.numel() for p in reader.net.parameters())
    a = M.score(reader, M.random_move, data["test"], 9002, "cpu")["accuracy"]
    mlflow.log_metrics({"parameters": k, "test_accuracy_8": float(a[7]), "test_accuracy_32": float(a[31])})
    np.savez(os.path.join(F.OUT, f"budget_{args.kind}_{args.hidden}.npz"), rows=np.array([(k, a[7], a[31])]))
    print(f"{args.kind} hidden={args.hidden} parameters={k} test n=8 {a[7]:.3f} n=32 {a[31]:.3f}", flush=True)


def plot():
    plt = F.pyplot()
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.8), layout="constrained")
    with open(os.path.join(F.OUT, "costs.json")) as f:
        costs = json.load(f)
    with open(os.path.join(F.OUT, "movers_scores.json")) as f:
        scores = json.load(f)
    with open(os.path.join(F.OUT, "scores.json")) as f:
        handbuilt = json.load(f)["after_32_patches"]["handbuilt"]

    for kind, label, offset in (("dense", "dense, told positions", (8, 8)), ("gru", "GRU", (10, -4)), ("chmm", "trained CHMM, pruned", (-20, -20))):
        rows = np.concatenate([np.load(f)["rows"] for f in glob.glob(os.path.join(F.OUT, f"budget_{kind}*.npz"))])
        if kind != "chmm":
            rows = np.concatenate([rows, [(costs[kind]["reader_parameters"], 0, scores[f"{kind}_random"]["accuracy_32"])]])
        rows = rows[rows[:, 0].argsort()]
        color = M.LOOK[kind][1]
        ax[0].plot(rows[:, 0], 100 * rows[:, 2], color=color, lw=2.2, marker="o", ms=6)
        ax[0].annotate(label, (rows[-1, 0], 100 * rows[-1, 2]), offset, textcoords="offset points", ha="right" if kind == "chmm" else "left", va="center")
    size = F.GRID ** 2 * F.DIGITS * F.PATCH_SYMBOLS
    ax[0].scatter(size, 100 * handbuilt, marker="*", s=230, color=M.LOOK["chmm"][1], edgecolor="white", zorder=4)
    ax[0].annotate("hand-built CHMM, stored compactly", (size, 100 * handbuilt), (4e4, 77), va="center",
                   arrowprops={"arrowstyle": "-", "color": F.MUTE, "lw": .8, "shrinkB": 8})
    ax[0].set_xscale("log")
    ax[0].set(xlabel="reader parameters", ylabel="test accuracy after 32 random moves (%)", ylim=(40, 100), xlim=(1e3, 1.5e8))
    ax[0].set_title("Accuracy for a given size")

    names = list(M.LOOK)[::-1]
    for row, name in enumerate(names):
        dev = lambda part, owner=name: min(costs[owner][f"{d}_{part}_minutes"] for d in ("cpu", "mps"))
        parts = [("CHMM", dev("reader", "chmm") if name == "chmm" or "belief" in name else 0, M.LOOK["chmm"][1]),
                 ("reader", 0 if name == "chmm" else dev("reader"), "#257de0"), ("mover", dev("mover"), "#b9c4d0")]
        left = 0
        for label, minutes, color in parts:
            ax[1].barh(row, minutes, left=left, color=color, edgecolor="white", lw=1.5, height=.6, label=label if row == 0 else None)
            left += minutes
        ax[1].text(left + .5, row, f"{left:.0f} min, {100 * scores[f'{name}_learned']['accuracy_32']:.0f}% accurate", va="center")
    ax[1].set_yticks(range(len(names)), [M.LOOK[k][0] for k in names])
    ax[1].set(xlabel="minutes to train on this laptop, faster of CPU and GPU", xlim=(0, 58))
    ax[1].set_title("Training time, and accuracy with learned moves")
    ax[1].legend(frameon=False, loc="lower right")
    for a, axis in zip(ax, "yx"):
        a.grid(axis=axis, color=F.GRID_INK, lw=.8)
        a.set_axisbelow(True)
    png = os.path.join(F.OUT, "budget.png")
    fig.savefig(png, dpi=140)
    tracking.attach(tracking.study(*F.ABOUT, *STUDY), png)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prune")
    p.add_argument("--model", default="em_handbuilt")
    s = sub.add_parser("small")
    s.add_argument("kind", choices=["dense", "gru"])
    s.add_argument("hidden", type=int)
    sub.add_parser("plot")
    args = ap.parse_args()
    if args.cmd == "plot":
        return plot()
    data = M.load_data()
    name = "chmm pruned" if args.cmd == "prune" else f"{args.kind} {args.hidden} hidden"
    with tracking.run(tracking.study(*F.ABOUT, *STUDY), name, "", vars(args), [__file__, M.__file__]):
        (run_prune if args.cmd == "prune" else run_small)(args, data)


if __name__ == "__main__":
    main()
