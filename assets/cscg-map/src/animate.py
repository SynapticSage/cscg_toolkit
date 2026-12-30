"""Draw the cscg-map teaser from the snapshots compute.py saved. No training happens here.

Re-render:
  PYTHONDONTWRITEBYTECODE=1 uv run --python 3.12 --with numpy --with matplotlib --with networkx --with scipy \
      animate.py <states.npz> <master.mp4> [--frame <seconds> <out.png>]

Acts: (1) the walk and the stream of colours and moves the model receives, untrained graph;
(2) the walk keeps going while the graph morphs through the saved EM snapshots;
(3) the trained graph decodes a new walk it never saw; hold.

What is drawn from the model: nodes = clones the snapshot model's Viterbi decoding uses on the
training walk; links = its learned transition counts above EDGE_MIN; ring = its decoded clone for
the step on screen. What is display only: the layout (Kamada-Kawai on the links alone, warm-started
and Procrustes-aligned snapshot to snapshot, then one whole-picture rotation/mirror chosen from the
final snapshot so it faces like the room), and the interpolation of positions between snapshots.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap

# ---- look ---------------------------------------------------------------------------------------
BG, INK, MUTED, LINK = "#FAF8F4", "#1F2430", "#7A7F8C", "#9AA0AB"
OBS_COL = ["#E76F51", "#2A9D8F", "#E9B949", "#6C63C7"]        # one colour per observation, fixed
ARROW = {0: "\u2190", 1: "\u2192", 2: "\u2191", 3: "\u2193"}  # left right up down
plt.rcParams.update({"font.family": ["Avenir Next", "DejaVu Sans"], "font.size": 14,
                     "figure.facecolor": BG, "savefig.facecolor": BG})

# ---- timing (seconds) ---------------------------------------------------------------------------
FPS = 30
STEP_S = 0.2                  # one walk step every 0.2 s (5 steps / s)
T_INTRO, T_TRAIN, T_USE, T_HOLD = 2.4, 11.0, 5.0, 2.0
T_END = T_INTRO + T_TRAIN + T_USE + T_HOLD
EDGE_MIN = 8.0                # a link is drawn where the expected transition count (both ways) >= this
SKIP_ITS = {2, 256}           # snapshots left out: each looks the same as the one before it

D = np.load(sys.argv[1])
ROOM, X, A, RC = D["room"], D["x"], D["a"], D["rc"]
X_NEW, A_NEW, RC_NEW, S_NEW = D["x_new"], D["a_new"], D["rc_new"], D["s_new"]
ITS, STATES, CNT, NCL = D["it"], D["states"], D["C"], int(D["n_clones"][0])
STOP_IT = int(D["stop_it"])
idx = [k for k in range(len(ITS)) if int(ITS[k]) not in SKIP_ITS]
H, W = ROOM.shape


# ---- graphs and layouts -------------------------------------------------------------------------
def graph_of(k):
    nodes = np.unique(STATES[k])
    Wm = CNT[k][np.ix_(nodes, nodes)]
    Wm = Wm + Wm.T
    np.fill_diagonal(Wm, 0)
    ii, jj = np.nonzero(np.triu(Wm >= EDGE_MIN, 1))
    return nodes, [(int(nodes[i]), int(nodes[j])) for i, j in zip(ii, jj)]


def kk_layout(nodes, edges, init):
    g = nx.Graph()
    g.add_nodes_from(int(n) for n in nodes)
    g.add_edges_from(edges)
    sp = dict(nx.all_pairs_shortest_path_length(g))
    cap = 1 + max((d for row in sp.values() for d in row.values()), default=0)
    dist = {u: {v: sp[u].get(v, cap) for v in g} for u in g}
    return nx.kamada_kawai_layout(g, dist=dist, pos=init)


def procrustes(P, Q):
    """Rotation/reflection R and shift that best map Q onto P (both n x 2)."""
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((Q - mq).T @ (P - mp))
    return U @ Vt, mq, mp


rng = np.random.default_rng(0)
graphs = [graph_of(k) for k in idx]
layouts, prev_linked = [], {}
for gi, (nodes, edges) in enumerate(graphs):
    prev = layouts[-1] if layouts else {}
    nbrs = {int(n): [] for n in nodes}
    for u, v in edges:
        nbrs[u].append(v)
        nbrs[v].append(u)
    init = {}
    for n in nodes:                                  # warm start from the previous snapshot
        n = int(n)
        if n in prev:
            init[n] = prev[n]
        else:
            placed = [prev[m] for m in nbrs[n] if m in prev]
            base = np.mean(placed, 0) if placed else rng.uniform(-1, 1, 2)
            init[n] = base + rng.normal(0, 0.05, 2)
    linked = [int(n) for n in nodes if nbrs[int(n)]]
    if not prev:                                     # untrained: lay the whole cloud out once
        pos = kk_layout(nodes, edges, init)
    else:                                            # unlinked clones stay where they were
        pos = dict(init)
        if len(linked) >= 3:
            moved = kk_layout(linked, edges, {n: init[n] for n in linked})
            shared = [n for n in linked if n in prev and prev_linked.get(n)]
            if len(shared) >= 3:                     # keep it from spinning between snapshots
                R, mq, mp = procrustes(np.array([prev[n] for n in shared]), np.array([moved[n] for n in shared]))
                moved = {n: (p - mq) @ R + mp for n, p in moved.items()}
            pos.update(moved)
    prev_linked = {int(n): bool(nbrs[int(n)]) for n in nodes}
    layouts.append({n: np.asarray(p, float) for n, p in pos.items()})
    print(f"layout {gi + 1}/{len(graphs)}: iter {ITS[idx[gi]]}, {len(nodes)} nodes, {len(edges)} links", flush=True)

# Each final clone's place: the cell the training walk is in most often when decoded to it.
final_states = STATES[idx[-1]]
place = {}
for n in np.unique(final_states):
    cells, counts = np.unique(D["rc_full"][final_states == n], axis=0, return_counts=True)
    place[int(n)] = tuple(cells[counts.argmax()])

# One whole-picture turn (rotation or mirror), chosen from the final snapshot, applied to all.
fin = layouts[-1]
P = np.array([[place[n][1] - (W - 1) / 2, (H - 1) / 2 - place[n][0]] for n in fin])
R_glob, mq, _ = procrustes(P, np.array([fin[n] for n in fin]))
GX, GY = 1.30, 1.00          # half-extents of the box each snapshot is scaled to fill
for L in layouts:
    pts = (np.array(list(L.values())) - mq) @ R_glob
    pts -= (pts.max(0) + pts.min(0)) / 2
    half = np.abs(pts).max(0)
    pts *= min(GX / max(half[0], 1e-9), GY / max(half[1], 1e-9))
    for n, p in zip(list(L), pts):
        L[n] = p

# Held-out walk: right place = the decoded clone's place is where the walker really is.
right = np.array([place.get(int(s)) == tuple(rc) for s, rc in zip(S_NEW, RC_NEW)])
unknown = int(sum(int(s) not in place for s in S_NEW))
print(f"new walk: right place on {right.sum()} of {len(right)} steps ({unknown} steps on a clone not in the graph)")


# ---- figure -------------------------------------------------------------------------------------
fig = plt.figure(figsize=(8, 4.48), dpi=150)
ax_room = fig.add_axes([0.035, 0.30, 0.37, 0.44])
ax_strip = fig.add_axes([0.035, 0.05, 0.37, 0.12])
ax_g = fig.add_axes([0.43, 0.02, 0.555, 0.74])
for ax in (ax_room, ax_strip, ax_g):
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_anchor("NW")
ax_g.set_anchor("N")
fig.text(0.037, 0.765, "the room \u00b7 hidden from the model", color=MUTED, fontsize=12, va="bottom")
fig.text(0.037, 0.185, "all the model receives", color=MUTED, fontsize=12, va="bottom")


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def snap_at(t):
    """(i, u): between layouts[i] and layouts[i+1], u in [0, 1]."""
    if t < T_INTRO:
        return 0, 0.0
    if t >= T_INTRO + T_TRAIN:
        return len(layouts) - 1, 0.0
    seg = T_TRAIN / (len(layouts) - 1)
    f = (t - T_INTRO) / seg
    i = min(int(f), len(layouts) - 2)
    return i, ease((f - i - 0.3) / 0.7)              # hold 30% of each segment, morph the rest


def node_state(i, u):
    """Positions and alphas of every node at (i, u)."""
    a, b = layouts[i], layouts[min(i + 1, len(layouts) - 1)]
    pos, alpha = {}, {}
    for n in set(a) | set(b):
        if n in a and n in b:
            pos[n], alpha[n] = (1 - u) * a[n] + u * b[n], 1.0
        elif n in a:
            pos[n], alpha[n] = a[n], 1 - u
        else:
            pos[n], alpha[n] = b[n], u
    return pos, alpha


def edge_segments(i, u, pos):
    ea = set(graphs[i][1])
    eb = set(graphs[min(i + 1, len(graphs) - 1)][1])
    segs, alph = [], []
    for e in ea | eb:
        w = 1.0 if (e in ea and e in eb) else (1 - u if e in ea else u)
        if w > 0.02:
            segs.append([pos[e[0]], pos[e[1]]])
            alph.append(w)
    return segs, alph


def walk_at(t):
    """Which walk, step index and within-step fraction are on screen at time t."""
    if t < T_INTRO + T_TRAIN:
        f = t / STEP_S
        return "train", int(f), f - int(f)
    f = min((t - T_INTRO - T_TRAIN) / STEP_S, T_USE / STEP_S)
    return "new", int(f), f - int(f)


def draw_room(rcs, s, frac):
    ax_room.clear()
    ax_room.axis("off")
    ax_room.imshow(ROOM, cmap=ListedColormap(OBS_COL), vmin=0, vmax=3, interpolation="nearest")
    for r in range(H + 1):
        ax_room.axhline(r - 0.5, color=BG, lw=2.2)
    for c in range(W + 1):
        ax_room.axvline(c - 0.5, color=BG, lw=2.2)
    p0, p1 = rcs[max(s - 1, 0)], rcs[s]
    e = ease(frac / 0.6)
    r, c = (1 - e) * p0 + e * p1
    ax_room.scatter([c], [r], s=190, color=INK, edgecolor="white", linewidth=2.2, zorder=5)
    ax_room.set_xlim(-0.6, W - 0.4)
    ax_room.set_ylim(H - 0.4, -0.6)


def draw_strip(xs, acts, s, frac):
    ax_strip.clear()
    ax_strip.axis("off")
    N = 8
    shift = ease(frac / 0.6)          # the newest square slides in as the walker arrives
    for j in range(N + 1):
        t = s - N + j                 # step shown in slot j (slot N, step s, is arriving)
        if t < 0 or t >= len(xs):
            continue
        xpos = j - shift
        if j == N and shift < 0.05:
            continue
        al = 1.0 if j < N else shift
        if xpos < -0.4:
            al *= max(0.0, 1 + (xpos + 0.4) / 0.6)
        ax_strip.add_patch(plt.Rectangle((xpos * 1.0 - 0.32, -0.32), 0.64, 0.64, color=OBS_COL[xs[t]], alpha=al, lw=0))
        if j < N:
            ax_strip.text(xpos + 0.5, 0, ARROW[int(acts[t])], ha="center", va="center", fontsize=13,
                          color=INK, alpha=al, family="DejaVu Sans")
    ax_strip.set_xlim(-0.36, N + 0.1)
    ax_strip.set_ylim(-0.5, 0.5)
    ax_strip.set_aspect("equal")


def draw_graph(pos, alpha, segs, salpha, ring_xy, dim, label):
    ax_g.clear()
    ax_g.axis("off")
    ax_g.set_xlim(-GX - 0.12, GX + 0.12)
    ax_g.set_ylim(-GY - 0.12, GY + 0.34)
    ax_g.set_aspect("equal")
    if segs:
        cols = [(*matplotlib.colors.to_rgb(LINK), 0.75 * a * dim) for a in salpha]
        ax_g.add_collection(LineCollection(segs, colors=cols, linewidths=1.3, zorder=1))
    ns = list(pos)
    n_vis = sum(alpha.values())
    size = float(np.interp(n_vis, [48, 280], [120, 26]))
    rgba = [(*matplotlib.colors.to_rgb(OBS_COL[n // NCL]), alpha[n] * dim) for n in ns]
    xy = np.array([pos[n] for n in ns])
    ax_g.scatter(xy[:, 0], xy[:, 1], s=size, c=rgba, edgecolors="none", zorder=2)
    if ring_xy is not None:
        ax_g.scatter([ring_xy[0]], [ring_xy[1]], s=size * 3.2 + 60, facecolors="none", edgecolors=INK,
                     linewidths=2.2, zorder=3)
    ax_g.text(-GX - 0.1, GY + 0.33, label, color=MUTED, fontsize=12, va="top")


cap_main = fig.text(0.035, 0.93, "", fontsize=18, color=INK, va="center", weight=600)
cap_sub = fig.text(0.035, 0.855, "", fontsize=12.5, color=MUTED, va="center")

CAPTIONS = [
    ("All the model gets: a colour, a move, a colour, a move\u2026",
     "48 places in the room, but only 4 colours: it cannot tell where it is by looking"),
    ("From that stream alone, the clones fold into a map",
     "ring: the clone the model, as trained so far, decodes for this step"),
    ("On a walk it never saw, each place has its own node",
     None),
]
n_new_right = int(right.sum())
USE_SUB = (f"ring follows the walker: right place on {n_new_right} of {len(right)} steps "
           f"\u00b7 one run, one seed")


def draw(fi):
    t = fi / FPS
    walk, s, frac = walk_at(t)
    i, u = snap_at(t)
    pos, alpha = node_state(i, u)
    segs, salpha = edge_segments(i, u, pos)
    k = idx[i] if u < 0.5 else idx[min(i + 1, len(idx) - 1)]   # snapshot whose reading is shown
    if walk == "train":
        rcs, xs, acts = RC, X, A
        s_cur, s_prev = STATES[k][s], STATES[k][max(s - 1, 0)]
    else:
        rcs, xs, acts = RC_NEW, X_NEW, A_NEW
        s_cur, s_prev = S_NEW[s], S_NEW[max(s - 1, 0)]
    g = ease(frac / 0.35)
    p_cur = pos.get(int(s_cur))
    p_prev = pos.get(int(s_prev), p_cur)
    ring = None if p_cur is None else (1 - g) * p_prev + g * p_cur
    dim = 0.55 + 0.45 * ease((t - T_INTRO) / 0.6)
    act = 0 if t < T_INTRO else (1 if t < T_INTRO + T_TRAIN else 2)
    if act == 2:
        label = f"trained \u00b7 EM stopped at iteration {STOP_IT} \u00b7 {len(layouts[-1])} clones in use"
    else:
        label = f"EM iteration {ITS[k]} \u00b7 {sum(1 for a in alpha.values() if a > 0.5)} clones in use"
    draw_room(rcs, s, frac)
    draw_strip(xs, acts, s, frac)
    draw_graph(pos, alpha, segs, salpha, ring, dim, label)
    cap_main.set_text(CAPTIONS[act][0])
    cap_sub.set_text(CAPTIONS[act][1] if act < 2 else USE_SUB)


n_frames = int(round(T_END * FPS))
if len(sys.argv) > 3 and sys.argv[3] == "--frame":
    draw(int(float(sys.argv[4]) * FPS))
    fig.savefig(sys.argv[5])
else:
    anim = FuncAnimation(fig, draw, frames=n_frames)
    anim.save(sys.argv[2], writer=FFMpegWriter(fps=FPS, codec="libx264",
                                               extra_args=["-crf", "12", "-pix_fmt", "yuv420p"]))
    print("wrote", sys.argv[2], n_frames, "frames")
