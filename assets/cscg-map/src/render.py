"""Render the CSCG teaser frames from snapshots.npz (made by train.py).

Left: the room (ground truth, never shown to the model) with the agent walking, and the
observation/action stream that is the model's only input. Right: the clone graph morphing from
an untrained tangle to the learned map, then lighting the clone the model decodes at each step.

usage: python render.py snapshots.npz frames_dir
"""
import sys, os
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle, FancyBboxPatch

SNAP, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = ["Avenir Next", "DejaVu Sans"]

FPS = 20
BG, INK, MUTED, ACCENT = "#fbfaf7", "#1f2430", "#7a7f8c", "#425BB5"
PALETTE = np.array(["#2a9d8f", "#e76f51", "#e9c46a", "#5b6fd0"])  # one colour per observation
ARROW = {0: "\u2190", 1: "\u2192", 2: "\u2191", 3: "\u2193"}

d = np.load(SNAP)
room, a, x, rc, states = d["room"], d["a"], d["x"], d["rc"], d["states"]
H, W = room.shape
USE = [0, 3, 4, 5, 6, 7, 9]  # snapshots shown: EM 1, 8, 16, 32, 64, 128, then Viterbi-refined
snaps = [dict(kind=str(d[f"kind{i}"]), it=int(d[f"it{i}"]), v=d[f"v{i}"], A=d[f"A{i}"],
              obs=d[f"obs{i}"], cell=d[f"cell{i}"]) for i in USE]
N_ALL = 280  # total clones (4 observations x 70)


def edges_of(s, k=4, thresh=0.02):
    """Each clone's strongest k outgoing transitions (self-loops dropped), as clone-id pairs."""
    A = s["A"].copy()
    np.fill_diagonal(A, 0)
    E = set()
    for i in range(len(A)):
        for j in np.argsort(A[i])[::-1][:k]:
            if A[i, j] > thresh:
                E.add(tuple(sorted((s["v"][i], s["v"][j]))))
    return sorted(E)


def align(P, Q):
    """Similarity transform (rotation/reflection, scale, shift) mapping point set P onto Q."""
    mp, mq = P.mean(0), Q.mean(0)
    P0, Q0 = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(P0.T @ Q0)
    R = U @ Vt
    scale = S.sum() / (P0 ** 2).sum()
    return lambda X: (X - mp) @ R * scale + mq


for s in snaps:
    s["E"] = edges_of(s)

# Layouts: final graph first, aligned to the room's grid (orientation only, for easy comparison);
# each earlier snapshot is laid out starting from the next one's positions, then aligned to it,
# so nodes travel coherently toward where they end up.
rng = np.random.default_rng(0)
for k in range(len(snaps) - 1, -1, -1):
    s = snaps[k]
    G = nx.Graph()
    G.add_nodes_from(s["v"].tolist())
    G.add_edges_from(s["E"])
    if k == len(snaps) - 1:
        pos = nx.kamada_kawai_layout(G)
        ids = s["v"]
        P = np.array([pos[i] for i in ids])
        Q = np.stack([s["cell"] % W, -(s["cell"] // W)], 1).astype(float)
        f = align(P, Q)
    else:
        nxt = snaps[k + 1]["pos"]
        init = {i: (nxt[i] if i in nxt else rng.normal([W / 2 - 0.5, -H / 2 + 0.5], [W / 3, H / 3]))
                for i in s["v"].tolist()}
        pos = nx.kamada_kawai_layout(G, pos=init) if G.number_of_edges() else init
        ids = [i for i in s["v"].tolist() if i in nxt]
        f = align(np.array([pos[i] for i in ids]), np.array([nxt[i] for i in ids]))
    s["pos"] = {i: f(np.asarray(pos[i])[None])[0] for i in s["v"].tolist()}
    s["colour"] = {i: o for i, o in zip(s["v"].tolist(), s["obs"].tolist())}

# Graph axis limits: fixed, from the final map plus margin, so the camera never moves.
fin = np.array(list(snaps[-1]["pos"].values()))
lo, hi = fin.min(0) - 1.2, fin.max(0) + 1.2

# ---------------------------------------------------------------- timeline
T_INTRO, T_MORPH, T_HOLD, T_FINAL = 3.2, 1.0, 0.35, 5.0
steps_per_sec = 6.0
n_trans = len(snaps) - 1
total = T_INTRO + n_trans * (T_MORPH + T_HOLD) + T_FINAL
n_frames = int(round(total * FPS))
START = 200  # walk index the teaser starts at (any point of the trained-on stream)

CAPTIONS = [
    (0.0, "An agent wanders a room. Each step it sees one of just four colours,\n"
          "and every colour appears in many different places."),
    (T_INTRO, "From that stream of colours and moves alone, the clone graph\n"
              "learns which \u201cred\u201d is which: it splits each colour into place-specific clones."),
    (T_INTRO + n_trans * (T_MORPH + T_HOLD), "The learned graph is the map of the room,\n"
                                             "and the model always knows where the agent is on it."),
]


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def graph_state(t):
    """(k, s): between snapshot k and k+1 at fraction s (0..1)."""
    if t < T_INTRO:
        return 0, 0.0
    u = t - T_INTRO
    k = int(u // (T_MORPH + T_HOLD))
    if k >= n_trans:
        return n_trans, 0.0
    r = u - k * (T_MORPH + T_HOLD)
    return k, smooth(r / T_MORPH)


def node_size(n):  # ~280 nodes -> small, ~57 -> larger
    return float(np.interp(n, [57, 280], [110, 14]))


fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
for fi in range(n_frames):
    t = fi / FPS
    fig.clf()
    fig.set_facecolor(BG)
    step = START + int(t * steps_per_sec)
    k, s = graph_state(t)
    final = k == n_trans

    # caption
    cap = [c for c in CAPTIONS if c[0] <= t][-1]
    alpha_cap = smooth((t - cap[0]) / 0.4) if cap[0] > 0 else 1.0
    fig.text(0.05, 0.955, cap[1], ha="left", va="top", fontsize=18, color=INK, alpha=alpha_cap,
             linespacing=1.35)

    # room
    ax = fig.add_axes([0.05, 0.31, 0.36, 0.48])
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5); ax.axis("off")
    for r in range(H):
        for c in range(W):
            ax.add_patch(Rectangle((c - 0.46, r - 0.46), 0.92, 0.92, color=PALETTE[room[r, c]], lw=0))
    trail = rc[max(step - 8, 0):step + 1]
    for j, (r, c) in enumerate(trail[:-1]):
        ax.add_patch(Rectangle((c - 0.46, r - 0.46), 0.92, 0.92, fill=False,
                               ec="white", lw=2.0, alpha=0.15 + 0.6 * j / len(trail)))
    r, c = rc[step]
    ax.add_patch(Rectangle((c - 0.46, r - 0.46), 0.92, 0.92, fill=False, ec=INK, lw=3.5))
    ax.plot(c, r, "o", ms=13, color=INK, mec="white", mew=2)
    fig.text(0.05, 0.285, "the room \u2014 never shown to the model", fontsize=14, color=MUTED)

    # observation stream
    ax2 = fig.add_axes([0.05, 0.07, 0.36, 0.13])
    n_show = 7
    span = n_show * 1.45 + 0.3
    half = span * (0.13 * 720) / (0.36 * 1280) / 2  # equal aspect: squares stay square
    ax2.set_xlim(-0.6, span - 0.6); ax2.set_ylim(-half, half); ax2.axis("off")
    hist = list(range(max(step - n_show + 1, 0), step + 1))
    for j, tt in enumerate(hist):
        xx = j * 1.45
        al = 0.25 + 0.75 * (j + 1) / len(hist)
        ax2.add_patch(FancyBboxPatch((xx - 0.42, -0.42), 0.84, 0.84,
                                     boxstyle="round,pad=0,rounding_size=0.12",
                                     color=PALETTE[x[tt]], lw=0, alpha=al))
        if j < len(hist) - 1:
            ax2.text(xx + 0.725, 0, ARROW[a[tt]], ha="center", va="center", fontsize=17,
                     color=INK, alpha=al, family="DejaVu Sans")
    fig.text(0.05, 0.215, "all the model receives: colour, move, colour, move, \u2026",
             fontsize=14, color=MUTED)

    # graph
    ax3 = fig.add_axes([0.47, 0.08, 0.50, 0.72])
    ax3.set_xlim(lo[0], hi[0]); ax3.set_ylim(lo[1], hi[1]); ax3.set_aspect("equal"); ax3.axis("off")
    A_, B_ = snaps[k], snaps[min(k + 1, n_trans)]
    ids = sorted(set(A_["pos"]) | set(B_["pos"]))
    P, alpha, col = {}, {}, {}
    for i in ids:
        ina, inb = i in A_["pos"], i in B_["pos"]
        pa = A_["pos"][i] if ina else B_["pos"][i]
        pb = B_["pos"][i] if inb else pa
        P[i] = (1 - s) * pa + s * pb
        alpha[i] = (1.0 if ina else 0.0) * (1 - s) + (1.0 if inb else 0.0) * s
        col[i] = (A_["colour"] if ina else B_["colour"])[i]
    pairs = ((A_, 1.0),) if B_ is A_ else ((A_, 1 - s), (B_, s))
    for snap, w in pairs:
        if w <= 0.01:
            continue
        segs = [(P[i], P[j]) for i, j in snap["E"]]
        lw = 0.5 if len(snap["v"]) > 150 else 1.4
        ax3.add_collection(LineCollection(segs, colors=INK, linewidths=lw,
                                          alpha=w * (0.22 if len(snap["v"]) > 150 else 0.6)))
    sz = (1 - s) * node_size(len(A_["v"])) + s * node_size(len(B_["v"]))
    xy = np.array([P[i] for i in ids])
    ax3.scatter(xy[:, 0], xy[:, 1], s=sz, c=PALETTE[[col[i] for i in ids]],
                alpha=np.clip([alpha[i] for i in ids], 0, 1), edgecolors="white", linewidths=0.6,
                zorder=3)
    if final:
        here = states[step]
        if here in P:
            fa = smooth((t - CAPTIONS[2][0]) / 0.5)
            ax3.scatter(*P[here], s=330, facecolors="none", edgecolors=INK, linewidths=3,
                        zorder=4, alpha=fa)
            ax3.scatter(*P[here], s=sz * 1.4, c=PALETTE[col[here]], edgecolors=INK,
                        linewidths=1.5, zorder=5, alpha=fa)
    n_now = int(round((1 - s) * len(A_["v"]) + s * len(B_["v"])))
    label = ("before training" if t < T_INTRO else
             "refined" if final else f"learning\u2026  pass {B_['it'] if s > 0.5 else A_['it']}")
    fig.text(0.47, 0.035, f"the clone graph it learns  \u00b7  {label}  \u00b7  {n_now} clones in use",
             fontsize=14, color=MUTED)

    fig.savefig(f"{OUT}/f{fi:04d}.png", facecolor=BG)
    if fi % 50 == 0:
        print(f"frame {fi}/{n_frames}", flush=True)
print("frames:", n_frames, "seconds:", round(total, 2))
