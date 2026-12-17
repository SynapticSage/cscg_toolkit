"""
EM vs softmax vs sqrt on small aliased tasks whose true state graph is known.

Tasks
    ego_room  4x5 room x 4 headings = 80 poses, 9 symbols; the 24 interior poses look
              identical. Actions: turn left, turn right, step forward. (The small room of
              Lazaro-Gredilla et al. 2026, Sec. 4.)
    cue_maze_D  home -> cue L or R (random) -> D identical corridor steps -> arm matching the
              cue -> home. No actions. The model must count and remember the cue. D = 2, 4, 6, 8.

Methods
    em        JAX Baum-Welch
    softmax   PyTorch bridge, Adam on T = softmax(logits)
    sqrt      PyTorch bridge, Adam on T = u^2/||u||^2 (the bridge default)

Usage
    python run_tasks.py train ego_room sqrt --seed 0 --lr 0.3
    python run_tasks.py train ego_room sqrt --seed 1           # reuses seed 0's best lr
    python run_tasks.py plot

Learning rates are chosen on a validation walk with training seed 0; scores use a test walk.
"""

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter
from functools import partial

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "jax"))

SEEDS, VAL_SEED, TEST_SEED = (0, 1, 2), 9001, 9002


class EgoRoom:
    clones, n_actions, n_symbols = 32, 3, 9
    H, W = 4, 5

    def __init__(self):
        self.states = [(r, c, h) for r in range(self.H) for c in range(self.W) for h in range(4)]

    def symbol(self, s):
        r, c, _ = s
        v = 0 if r == 0 else 2 if r == self.H - 1 else 1
        h = 0 if c == 0 else 2 if c == self.W - 1 else 1
        return [0, 1, 2, 3, 8, 4, 5, 6, 7][3 * v + h]  # corners and walls 0-7, interior 8

    def next(self, s, a):
        r, c, h = s
        if a == 0:
            return [(r, c, (h - 1) % 4)]
        if a == 1:
            return [(r, c, (h + 1) % 4)]
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][h]
        nr, nc = r + dr, c + dc
        return [(nr, nc, h) if 0 <= nr < self.H and 0 <= nc < self.W else s]


class CueMaze:
    clones, n_actions, n_symbols = 24, 1, 6

    def __init__(self, delay):
        self.delay = delay
        self.states = ([("home", 0, 0)] + [("cue", k, 0) for k in (0, 1)]
                       + [("hall", k, i) for k in (0, 1) for i in range(self.delay)] + [("arm", k, 0) for k in (0, 1)])

    def symbol(self, s):
        kind, k, _ = s
        return {"home": 5, "cue": k, "hall": 2, "arm": 3 + k}[kind]

    def next(self, s, a):
        kind, k, i = s
        if kind == "home":
            return [("cue", 0, 0), ("cue", 1, 0)]
        if kind == "cue":
            return [("hall", k, 0)]
        if kind == "hall":
            return [("hall", k, i + 1)] if i + 1 < self.delay else [("arm", k, 0)]
        return [("home", 0, 0)]


DELAYS = (2, 4, 6, 8)
TASKS = {"ego_room": EgoRoom} | {f"cue_maze_{d}": partial(CueMaze, d) for d in DELAYS}


def make_walk(task, length, seed):
    """Random actions, uniform choice among allowed successors. Returns obs, actions, state ids."""
    rng = np.random.default_rng(seed)
    idx = {s: i for i, s in enumerate(task.states)}
    s = task.states[rng.integers(len(task.states))]
    states, acts = [s], rng.integers(0, task.n_actions, length - 1)
    for a in acts:
        options = task.next(s, a)
        s = options[rng.integers(len(options))]
        states.append(s)
    return np.array([task.symbol(s) for s in states]), acts, np.array([idx[s] for s in states])


def heldout_nll(T, emits, obs, acts):
    """Bits per observation under T[a, dest, source]; emits[s] is the symbol of state s."""
    belief = np.full(len(emits), 1 / len(emits))
    bits = 0.0
    for t, o in enumerate(obs):
        if t:
            belief = T[acts[t - 1]] @ belief
        belief = belief * (emits == o)
        z = belief.sum()
        bits -= np.log2(z)
        belief /= z
    return bits / len(obs)


def true_floor(task, walk):
    """The same score for the true model."""
    idx = {s: i for i, s in enumerate(task.states)}
    T = np.zeros((task.n_actions, len(idx), len(idx)))
    for s, i in idx.items():
        for a in range(task.n_actions):
            for n in task.next(s, a):
                T[a, idx[n], i] = 1 / len(task.next(s, a))
    return heldout_nll(T, np.array([task.symbol(s) for s in task.states]), *walk[:2])


def result_path(task, method, seed, lr=None):
    return os.path.join(OUT, f"{task}_{method}{'' if lr is None else f'_lr{lr}'}_{seed}.npz")


def best_lr(task, method):
    """Rate with the lowest validation NLL among seed-0 runs."""
    files = glob.glob(os.path.join(OUT, f"{task}_{method}_lr*_0.npz"))
    if not files:
        raise FileNotFoundError(f"no seed-0 learning-rate runs for {task} {method}")
    return min((float(d["val_nll"]), float(d["lr"])) for d in map(np.load, files))[1]


def train(args):
    import jax.numpy as jnp
    import torch
    from chmm_jax.core import _em_step, init_chmm
    from chmm_jax.pytorch_bridge import TorchCHMM

    task = TASKS[args.task]()
    n = task.n_symbols * task.clones
    emits = np.repeat(np.arange(task.n_symbols), task.clones)
    obs, acts, _ = make_walk(task, args.length, args.seed)
    val, test = make_walk(task, 5000, VAL_SEED), make_walk(task, 5000, TEST_SEED)
    lr = None if args.method == "em" else args.lr or best_lr(args.task, args.method)
    tag, curve, t0 = f"{args.task} {args.method} lr={lr} seed={args.seed}", [], time.time()

    def log(seen, T):
        curve.append((seen, heldout_nll(np.asarray(T, dtype=np.float64), emits, *test[:2])))
        if not np.isfinite(curve[-1][1]):
            raise FloatingPointError(f"{tag}: non-finite held-out NLL")
        print(f"{tag} seen={seen} nll={curve[-1][1]:.5f} [{time.time() - t0:.0f}s]", flush=True)

    if args.method == "em":
        chmm = init_chmm(jnp.full(task.n_symbols, task.clones, dtype=jnp.int32), n_observations=task.n_symbols,
                         n_actions=task.n_actions, pseudocount=2e-3, seed=args.seed)
        o, a = jnp.array(obs, dtype=jnp.int32), jnp.array(acts, dtype=jnp.int32)
        for i in range(1, args.iters + 1):
            chmm = _em_step(chmm, o, a)
            if i <= 10 or i % 10 == 0:
                log(i * args.length, chmm.T)
        T = np.array(chmm.T)
    else:
        L, B = 32, 64
        m = TorchCHMM(n, task.n_actions, n_observations=task.n_symbols, seed=args.seed, parameterization=args.method)
        # Only T is trained: chunks start mid-walk, so the uniform start distribution is right.
        opt = torch.optim.Adam([m.T_sqrt if args.method == "sqrt" else m.log_T_logits], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates)
        rng = np.random.default_rng(args.seed)
        for step in range(1, args.updates + 1):
            at = rng.integers(0, len(obs) - L, B)[:, None] + np.arange(L)
            opt.zero_grad()
            loss = -m.forward_batch(torch.from_numpy(obs[at]), torch.from_numpy(acts[at[:, :-1]]))[0].mean() / L
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{tag}: non-finite loss at update {step}")
            loss.backward()
            opt.step()
            sched.step()
            if step <= 10 or step % 20 == 0:
                log(step * B * L, m.transition_matrix().detach().numpy())
        T = m.transition_matrix().detach().numpy()

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(result_path(args.task, args.method, args.seed, lr), T=T, curve=np.array(curve), lr=lr or np.nan,
                        val_nll=heldout_nll(T.astype(np.float64), emits, *val[:2]), seconds=time.time() - t0)
    print(f"{tag} SAVED [{time.time() - t0:.0f}s]", flush=True)


def score(task, T, walk):
    """Label each clone by the true state it most often decodes to, then check its successors."""
    import jax.numpy as jnp
    from chmm_jax.message_passing import viterbi

    obs, acts, true = walk
    n = T.shape[1]
    states, _ = viterbi(jnp.array(T), jnp.full(n, 1 / n), jnp.full(task.n_symbols, task.clones), jnp.array(obs), jnp.array(acts))
    states = np.array(states)
    votes = {}
    for s, x in zip(states.tolist(), true.tolist()):
        votes.setdefault(s, Counter())[x] += 1
    label = {s: task.states[v.most_common(1)[0][0]] for s, v in votes.items()}
    edges = [(s, a, int(T[a, :, s].argmax())) for s in label for a in range(task.n_actions)]
    ok = [j in label and label[j] in task.next(label[s], a) for s, a, j in edges]
    return {"recovered": float(np.mean(ok)), "exact": all(ok),
            "label_purity": sum(v.most_common(1)[0][1] for v in votes.values()) / len(states),
            "active_clones": len(label), "states_found": len(set(label.values())), "true_states": len(task.states)}, label, edges, ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    look = {"em": ("JAX EM", "#257de0"), "softmax": ("PyTorch softmax", "#f47230"), "sqrt": ("PyTorch sqrt", "#00b894")}
    ink, mute, grid, bad = "#191919", "#666666", "#e4e4e4", "#d03b3b"
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": grid, "axes.labelcolor": mute, "text.color": ink, "xtick.color": mute,
                         "ytick.color": mute, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False})

    scores, curves, maps = {}, {}, {}
    for name, cls in TASKS.items():
        task = cls()
        test = make_walk(task, 5000, TEST_SEED)
        floor = true_floor(task, test)
        scores[name] = {"true_model_bits": floor}
        for m in look:
            lr = None if m == "em" else best_lr(name, m)
            scores[name][m] = []
            for seed in SEEDS:
                d = np.load(result_path(name, m, seed, lr))
                metrics, *learned = score(task, d["T"], test)
                metrics.update(excess_bits=float(d["curve"][-1, 1] - floor), lr=lr, seconds=float(d["seconds"]))
                scores[name][m].append(metrics)
                curves[name, m, seed] = d["curve"] - [0, floor]
                maps[name, m, seed] = learned
                print(name, m, seed, metrics)
    with open(os.path.join(OUT, "scores.json"), "w") as f:
        json.dump(scores, f, indent=2)

    def draw_curves(ax, name):
        # A run can beat the true model by luck on a finite walk, so clip: a log axis would drop it.
        for m, (label_, col) in look.items():
            for seed in SEEDS:
                c = curves[name, m, seed]
                ax.plot(c[:, 0], np.maximum(c[:, 1], 1e-4), color=col, lw=2, alpha=.85, label=label_ if seed == 0 else None)
        ax.set(xscale="log", yscale="log", xlabel="training observations processed", ylabel="bits per observation above the true model")
        ax.grid(color=grid, lw=.8)

    # Egocentric room
    task = TASKS["ego_room"]()
    fig = plt.figure(figsize=(16, 10), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.35])
    ax, graphs = top.subplots(1, 4, width_ratios=[2.2, 1, 1, 1]), bottom.subplots(1, 3)
    draw_curves(ax[0], "ego_room")
    ax[0].set_title("Held-out error during training (clipped at 0.0001)")
    ax[0].legend(frameon=False)
    panels = (("excess_bits", 1, "Final held-out error\n(excess bits, log scale)", "{:.2g}"), ("label_purity", 100, "Steps decoded to\nthe right place (%)", "{:.1f}"),
              ("active_clones", 1, f"Clones in use\n({len(task.states)} is ideal)", "{:.0f}"))
    for a, (key, k, title, fmt) in zip(ax[1:], panels):
        for x, (m, (_, col)) in enumerate(look.items()):
            v = [row[key] * k for row in scores["ego_room"][m]]
            a.scatter(x + np.array([-.14, 0, .14]), v, s=75, color=col, edgecolor="white", lw=1.5, zorder=3)
            a.annotate(fmt.format(np.mean(v)), (x, max(v)), (0, 9), textcoords="offset points", ha="center")
        a.set_xticks(range(3), ["EM", "softmax", "sqrt"])
        a.set_xlim(-.5, 2.5)
        a.set_title(title)
        a.grid(axis="y", color=grid, lw=.8)
        a.margins(y=.18)
    ax[1].set_yscale("log")
    for g, (m, (label_, _)) in zip(graphs, look.items()):
        label, edges, ok = maps["ego_room", m, 0]
        G = nx.Graph()
        G.add_nodes_from(label)
        G.add_edges_from((s, j) for s, _, j in edges if j in label and j != s)
        wrong = {frozenset((s, j)) for (s, _, j), k in zip(edges, ok) if not k}
        pos = nx.kamada_kawai_layout(G)
        nx.draw_networkx_edges(G, pos, [e for e in G.edges if frozenset(e) not in wrong], ax=g, edge_color="#a8a8a8", width=1.2)
        nx.draw_networkx_edges(G, pos, [e for e in G.edges if frozenset(e) in wrong], ax=g, edge_color=bad, width=1.8, style="dashed")
        nx.draw_networkx_nodes(G, pos, ax=g, node_size=150, node_color="#e9f2fd", edgecolors="#257de0")
        nx.draw_networkx_labels(G, pos, {s: s // task.clones for s in G}, ax=g, font_size=8, font_color=ink)
        g.set_title(f"{label_}: {len(ok) - sum(ok)} of {len(ok)} moves wrong")
        g.axis("off")
    bottom.suptitle("Learned map, training walk 0. Nodes are clones, numbered by symbol (8 = interior). Dashed red: the most likely move goes to the wrong place",
                    x=.01, ha="left", fontsize=12, color=mute)
    fig.suptitle("Egocentric room: 4 x 5 cells x 4 headings = 80 places, 9 symbols (dots: 3 training walks; numbers: means)", x=.01, ha="left", fontsize=15)
    fig.savefig(os.path.join(OUT, "ego_room.png"), dpi=130)

    # Cue maze
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 5.2), layout="constrained")
    for x, (m, (label_, col)) in enumerate(look.items()):
        # A lap is delay + 3 observations, and the true model pays 1 bit per lap (which cue comes up).
        lap_bits = np.array([[row["excess_bits"] * (d + 3) for row in scores[f"cue_maze_{d}"][m]] for d in DELAYS])
        at = np.arange(len(DELAYS))[:, None] + (x - 1) * .27 + np.array([-.075, 0, .075])
        left.scatter(at, lap_bits, s=70, color=col, edgecolor="white", lw=1.5, zorder=3, label=label_)
    left.axhline(0, color=mute, lw=1, ls=":")
    left.axhline(1, color=mute, lw=1, ls=":")
    left.text(-.45, 1.08, "cue forgotten: the arm is a coin flip", color=mute)
    left.text(len(DELAYS) - .55, .08, "cue remembered", color=mute, ha="right")
    left.set_xticks(range(len(DELAYS)), DELAYS)
    left.set(xlim=(-.5, len(DELAYS) - .5), ylim=(-.2, 3.3), xlabel="identical corridor steps between cue and arm", ylabel="extra bits per lap")
    left.set_title("How long can each learner carry the cue?")
    left.legend(frameon=False, loc="upper left")
    draw_curves(right, "cue_maze_4")
    right.set_title("Learning curves, 4-step corridor (clipped at 0.0001)")
    fig.suptitle("Cue maze: remember a cue through a corridor of identical steps (3 training walks each)", x=.01, ha="left", fontsize=14)
    fig.savefig(os.path.join(OUT, "cue_maze.png"), dpi=140)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("task", choices=TASKS)
    t.add_argument("method", choices=["em", "softmax", "sqrt"])
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--lr", type=float, default=None)
    t.add_argument("--length", type=int, default=20000)
    t.add_argument("--iters", type=int, default=300, help="EM iterations")
    t.add_argument("--updates", type=int, default=800, help="gradient updates")
    sub.add_parser("plot")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else plot()


if __name__ == "__main__":
    main()
