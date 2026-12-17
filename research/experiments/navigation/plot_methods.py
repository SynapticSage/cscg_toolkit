"""
Score and plot the models saved by train_methods.py.

Writes to methods/:
    decoder_fix.png        README baseline: one trained model, old vs fixed Viterbi
    method_comparison.png  learning curves and map quality, EM vs softmax vs sqrt
    learned_graphs.png     the map each method learned (layout from the graph alone)
    scores.json            every number shown

decoder_fix.png also needs methods/em_readme_old_states.npy: the README model's
training walk decoded by viterbi() as it was before its backtrace was fixed.
"""

import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from compare_parameterizations import N_ACTIONS, N_OBS, ROOM, generate_random_walk, next_cell
from evaluate import compute_disambiguation_score
from train_methods import OUT, TEST_SEED

import jax.numpy as jnp
from chmm_jax.message_passing import viterbi

METHODS = {"em": ("JAX EM", "#257de0"),
           "softmax": ("PyTorch softmax", "#f47230"),
           "sqrt": ("PyTorch sqrt", "#00b894")}
SEEDS = (0, 1, 2)
INK, MUTE, GRID, BAD = "#191919", "#666666", "#e4e4e4", "#d03b3b"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "text.color": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False})


def decode(T, obs, acts):
    n = T.shape[1]
    states, _ = viterbi(jnp.array(T), jnp.full(n, 1 / n), jnp.full(N_OBS, n // N_OBS), jnp.array(obs), jnp.array(acts))
    return np.array(states)


def score(T, walk):
    """Map quality of T, with clones labeled by the cell they most often decode to."""
    obs, acts, coords = walk
    states = decode(T, obs, acts)
    votes = {}
    for s, c in zip(states.tolist(), map(tuple, coords.tolist())):
        votes.setdefault(s, Counter())[c] += 1
    label = {s: v.most_common(1)[0][0] for s, v in votes.items()}
    edges = [(s, a, int(T[a, :, s].argmax())) for s in label for a in range(N_ACTIONS)]
    ok = [j in label and label[j] == next_cell(*label[s], a) for s, a, j in edges]
    used = Counter(zip(states[:-1].tolist(), acts.tolist()))
    disamb, detail = compute_disambiguation_score(states, coords, ROOM)
    metrics = {"recovered": float(np.mean(ok)),
               "recovered_usage_weighted": sum(used[(s, a)] for (s, a, _), k in zip(edges, ok) if k) / sum(used.values()),
               "one_clone_per_cell": disamb,
               "label_purity": sum(v.most_common(1)[0][1] for v in votes.values()) / len(states),
               "active_clones": len(label)}
    return metrics, label, edges, ok, detail


def room_map(ax, cell_states, title):
    n = np.array([[len(cell_states[(r, c)]) for c in range(ROOM.shape[1])] for r in range(ROOM.shape[0])])
    im = ax.pcolormesh(n[::-1], cmap=BLUES, vmin=1, vmax=6, edgecolors="white", linewidth=2)
    for (r, c), v in np.ndenumerate(n):
        ax.text(c + .5, ROOM.shape[0] - r - .5, v, ha="center", va="center", color="white" if v >= 4 else INK)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")
    return im


def plot_decoder_fix():
    d = np.load(os.path.join(OUT, "em_readme.npz"))
    walk = generate_random_walk(ROOM, int(d["train_length"]), seed=int(d["seed"]))
    new = score(d["T"], walk)
    old_states = np.load(os.path.join(OUT, "em_readme_old_states.npy"))
    old_score, old_detail = compute_disambiguation_score(old_states, walk[2], ROOM)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained")
    for a, name, s, det in ((ax[0], "Old decoder", old_score, old_detail), (ax[1], "Fixed decoder", new[0]["one_clone_per_cell"], new[4])):
        im = room_map(a, det["cell_states"], f"{name}: {det['n_unique']} of 48 ({s:.1%})")
    fig.colorbar(im, ax=ax, shrink=.7, label="clones decoded in this cell").outline.set_visible(False)
    fig.suptitle("Cells with exactly one clone of their own. Same trained EM model, two decoders (280 clones, 10,000 steps)", x=.01, ha="left", fontsize=14)
    fig.savefig(os.path.join(OUT, "decoder_fix.png"), dpi=150)
    out = {"em_old_decoder_one_clone_per_cell": old_score}
    for m in METHODS:
        d = np.load(os.path.join(OUT, f"{m}_readme.npz"))
        out[m] = score(d["T"], walk)[0] | {"heldout_nll_bits": float(d["curve"][-1, 1]), "train_seconds": float(d["train_seconds"])}
    return out


def plot_comparison(runs):
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.6), layout="constrained", width_ratios=[2.2, 1, 1, 1])
    for m, (name, col) in METHODS.items():
        for s in SEEDS:
            c = runs[m][s]["curve"]
            ax[0].plot(c[1:, 0], c[1:, 1], color=col, lw=2, alpha=.85, label=name if s == 0 else None)
    ax[0].set(xscale="log", yscale="log", xlabel="training observations processed", ylabel="bits per observation")
    ax[0].set_title("Held-out prediction error (lower is better)")
    ax[0].grid(color=GRID, lw=.8)
    ax[0].legend(frameon=False, labelcolor=INK)
    panels = (("recovered", "Transitions recovered (%)", 100), ("one_clone_per_cell", "Cells with one clone\nof their own (%)", 100),
              ("active_clones", "Clones in use\n(48 is ideal)", 1))
    for a, (key, title, k) in zip(ax[1:], panels):
        for x, (m, (name, col)) in enumerate(METHODS.items()):
            v = [runs[m][s]["metrics"][key] * k for s in SEEDS]
            a.scatter(x + np.array([-.14, 0, .14]), v, s=75, color=col, edgecolor="white", lw=1.5, zorder=3)
            a.annotate(f"{np.mean(v):.1f}", (x, max(v)), (0, 9), textcoords="offset points", ha="center")
        a.set_xticks(range(3), ["EM", "softmax", "sqrt"])
        a.set_xlim(-.5, 2.5)
        a.set_title(title)
        a.grid(axis="y", color=GRID, lw=.8)
        a.margins(y=.18)
    fig.suptitle("Three learners, same 3 training walks, same held-out walk (dots: walks; numbers: means)", x=.01, ha="left", fontsize=14)
    fig.savefig(os.path.join(OUT, "method_comparison.png"), dpi=150)


def plot_graphs(runs, seed=0):
    fig, ax = plt.subplots(1, 3, figsize=(16, 6), layout="constrained")
    for a, (m, (name, _)) in zip(ax, METHODS.items()):
        r = runs[m][seed]
        G = nx.Graph()
        G.add_nodes_from(r["label"])
        wrong = set()
        for (s, _, j), ok in zip(r["edges"], r["ok"]):
            if j in r["label"] and j != s:
                G.add_edge(s, j)
                if not ok:
                    wrong.add(frozenset((s, j)))
        pos = nx.kamada_kawai_layout(G)
        good = [e for e in G.edges if frozenset(e) not in wrong]
        nx.draw_networkx_edges(G, pos, good, ax=a, edge_color="#a8a8a8", width=1.3)
        nx.draw_networkx_edges(G, pos, [e for e in G.edges if frozenset(e) in wrong], ax=a, edge_color=BAD, width=1.8, style="dashed")
        nx.draw_networkx_nodes(G, pos, ax=a, node_size=210, node_color="#e9f2fd", edgecolors="#257de0")
        nx.draw_networkx_labels(G, pos, {s: s // (r["T"].shape[1] // N_OBS) for s in G}, ax=a, font_size=9, font_color=INK)
        a.set_title(f"{name}: {len(G)} clones, {len(r['ok']) - sum(r['ok'])} of {len(r['ok'])} transitions wrong")
        a.axis("off")
    fig.legend(handles=[Line2D([], [], color="#a8a8a8", label="most likely transition, correct"),
                        Line2D([], [], color=BAD, ls="--", label="most likely transition, wrong cell")],
               loc="outside lower left", ncols=2, frameon=False)
    fig.suptitle(f"The map each learner built (training walk {seed}). Nodes are clones, numbered by observation; the true room is a 6 x 8 grid",
                 x=.01, ha="left", fontsize=14)
    fig.savefig(os.path.join(OUT, "learned_graphs.png"), dpi=150)


def main():
    test = generate_random_walk(ROOM, 5000, seed=TEST_SEED)
    runs = {}
    for m in METHODS:
        runs[m] = []
        for s in SEEDS:
            d = np.load(os.path.join(OUT, f"{m}_{s}.npz"))
            metrics, label, edges, ok, _ = score(d["T"], test)
            metrics["heldout_nll_bits"] = float(d["curve"][-1, 1])
            metrics["train_seconds"] = float(d["train_seconds"])
            runs[m].append({"T": d["T"], "curve": d["curve"], "metrics": metrics, "label": label, "edges": edges, "ok": ok})
            print(m, s, {k: round(v, 4) for k, v in metrics.items()})
    plot_comparison(runs)
    plot_graphs(runs)
    out = {"matched": {m: [r["metrics"] for r in rs] for m, rs in runs.items()}, "readme_baseline": plot_decoder_fix()}
    print("readme", out["readme_baseline"])
    with open(os.path.join(OUT, "scores.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
