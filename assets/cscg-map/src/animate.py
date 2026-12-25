"""Draw the cscg-map clip from the states compute.py saved. No training happens here.

Re-render: PYTHONDONTWRITEBYTECODE=1 uv run --python 3.12 --with matplotlib --with numpy \
             python animate.py <states.json> <master.mp4>
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation, FFMpegWriter

d = json.load(open(sys.argv[1]))
ROOM = np.array(d["room"]); H, W = ROOM.shape
CLONES = 30                                   # clones per colour (compute.py); clone id // 30 = its colour
FPS = 30
T1, T2, T3, HOLD = 3.5, 9.0, 4.5, 2.0         # acts: the stream, training, a new walk; final hold
N1, N2, N3, NH = (int(FPS * t) for t in (T1, T2, T3, HOLD))

BG, INK, MUTED, EDGE = "#f7f5f0", "#26262b", "#77736b", "#bdb7ab"
COL = ["#3d6b8c", "#e0b13f", "#cf6a4c", "#5e9e7e"]   # the room's four colours, used for clones too
ARROW = "←→↑↓"                                         # actions 0..3 in chmm_actions.datagen
plt.rcParams.update({"font.family": ["Avenir Next", "DejaVu Sans"], "font.size": 14,
                     "figure.facecolor": BG, "savefig.facecolor": BG})

# ---- graph layouts: one global rotation/reflection so the final graph faces the way the room does
# (a whole-picture turn chosen from the end state; it changes no node's links), then each snapshot
# is centred and scaled to fill the panel.
snaps = d["snaps"]
fin = snaps[-1]
P = np.array([fin["pos"][str(n)] for n in fin["nodes"]])
Q = np.array([[d["clone_cell"][str(n)][1], -d["clone_cell"][str(n)][0]] for n in fin["nodes"]], float)
U, _, Vt = np.linalg.svd((P - P.mean(0)).T @ (Q - Q.mean(0)))
R = U @ Vt                                    # reflection allowed: a mirror image is the same graph
BOX = np.array([[0, -(H - 1)], [W - 1, 0]], float)   # the graph panel uses the same frame as the room
def fit(pos):
    X = np.array(list(pos.values())) @ R
    lo, hi = np.percentile(X, 2, 0), np.percentile(X, 98, 0)
    X = (X - lo) / np.maximum(hi - lo, 1e-9) * (BOX[1] - BOX[0]) + BOX[0]
    return {int(k): x for k, x in zip(pos, X)}
layouts = [fit(s["pos"]) for s in snaps]
edges = [s["edges"] for s in snaps]

fig = plt.figure(figsize=(8, 4.48), dpi=150)       # 1200 x 672 px
ax_room = fig.add_axes([0.035, 0.17, 0.43, 0.62])
ax_graph = fig.add_axes([0.535, 0.17, 0.43, 0.62])
ax_txt = fig.add_axes([0, 0, 1, 1]); ax_txt.set_axis_off()

def frame_axes(ax):
    ax.clear(); ax.set_axis_off()
    ax.set_xlim(-0.7, W - 0.3); ax.set_ylim(-(H - 0.3), 0.7); ax.set_aspect("equal")

def draw_room(ax, agent=None, trail=(), alpha=1.0):
    for r in range(H):
        for c in range(W):
            ax.add_patch(Rectangle((c - 0.5, -r - 0.5), 1, 1, fc=COL[ROOM[r, c]], ec=BG, lw=2, alpha=alpha))
    if len(trail) > 1:
        t = np.array([[c, -r] for r, c in trail])
        ax.plot(t[:, 0], t[:, 1], c=INK, lw=2, alpha=0.45, solid_capstyle="round")
    if agent is not None:
        ax.scatter([agent[1]], [-agent[0]], s=170, c=INK, ec="white", lw=2, zorder=5)

def draw_graph(ax, i0, i1, t, hl=None, trail=(), alpha=1.0):
    """Snapshot i0 blending into i1 (t in 0..1): node positions interpolated, links cross-faded."""
    A, B = layouts[i0], layouts[i1]
    t = t * t * (3 - 2 * t)
    for E, lay, w in ((edges[i0], A, 1 - t), (edges[i1], B, t)):
        if w > 0.01:
            pos = {n: (A.get(n, B.get(n)) * (1 - t) + B.get(n, A.get(n)) * t) for n in lay}
            segs = [[pos[i], pos[j]] for i, j in E]
            ax.add_collection(LineCollection(segs, colors=EDGE, lw=0.8, alpha=w * alpha, zorder=1))
    nodes = sorted(set(A) | set(B))
    xy = np.array([A.get(n, B.get(n)) * (1 - t) + B.get(n, A.get(n)) * t for n in nodes])
    a = np.array([(1 - t) * (n in A) + t * (n in B) for n in nodes]) * alpha
    rgba = matplotlib.colors.to_rgba_array([COL[n // CLONES] for n in nodes])
    rgba[:, 3] = a
    ax.scatter(xy[:, 0], xy[:, 1], s=46, c=rgba, ec="none", zorder=2)
    here = dict(zip(nodes, xy))                   # where each clone is drawn in this frame
    if len(trail) > 1:
        tr = np.array([here[n] for n in trail if n in here])
        ax.plot(tr[:, 0], tr[:, 1], c=INK, lw=2, alpha=0.45, zorder=3)
    if hl is not None and hl in here:
        ax.scatter([here[hl][0]], [here[hl][1]], s=170, c=INK, ec="white", lw=2, zorder=5)

def caption(main, left, right, foot=None, foot_right=None):
    ax_txt.clear(); ax_txt.set_axis_off(); ax_txt.set_xlim(0, 1); ax_txt.set_ylim(0, 1)
    ax_txt.text(0.035, 0.915, main, fontsize=17, color=INK, weight="demibold", va="center")
    ax_txt.text(0.035, 0.815, left, fontsize=12, color=MUTED, va="center")
    ax_txt.text(0.535, 0.815, right, fontsize=12, color=MUTED, va="center")
    if foot:
        ax_txt.text(0.035, 0.05, foot, fontsize=10.5, color=MUTED, va="center")
    if foot_right:
        ax_txt.text(0.535, 0.095, foot_right, fontsize=10.5, color=MUTED, va="center", linespacing=1.5)

def token_strip(k):
    """The last few (colour, move) pairs the model receives, newest on the right."""
    xs, acts, n = d["train_x"], d["train_a"], 9
    for j, s in enumerate(range(max(0, k - n + 1), k + 1)):
        x0 = 0.035 + j * 0.047
        ax_txt.add_patch(Rectangle((x0, 0.075), 0.022, 0.04, fc=COL[xs[s]], ec="none", transform=ax_txt.transAxes))
        if s < k:
            ax_txt.text(x0 + 0.034, 0.095, ARROW[acts[s]], fontsize=13, color=INK, ha="center", va="center")

summ = d["summary"]
test_rc, test_states = d["test_rc"], d["test_states"]
STEP1, STEP3 = 5.0, 6.0                       # walk speed in steps per second, acts 1 and 3

def draw(f):
    frame_axes(ax_room); frame_axes(ax_graph)
    if f < N1:                                # act 1: the stream
        k = int(f / FPS * STEP1)
        rc = d["train_rc"]
        draw_room(ax_room, agent=rc[k], trail=rc[max(0, k - 6):k + 1])
        draw_graph(ax_graph, 0, 0, 0.0, alpha=0.35)
        caption("All the model gets: a colour, then a move, again and again",
                "the room (never shown to the model)", f"clone graph, untrained: {len(snaps[0]['nodes'])} clones")
        token_strip(k)
    elif f < N1 + N2:                         # act 2: training, snapshot by snapshot
        u = (f - N1) / N2 * (len(snaps) - 1)
        i0 = min(int(u), len(snaps) - 2); t = u - i0
        s = snaps[i0 + 1] if t > 0.5 else snaps[i0]
        # The walk goes on; the dot is the clone this snapshot's model decodes for the agent's current step.
        k = int(f / FPS * STEP1)
        rc, ws = d["train_rc"], s["walk_states"]
        draw_room(ax_room, agent=rc[k], trail=rc[max(0, k - 6):k + 1])
        draw_graph(ax_graph, i0, i0 + 1, t, hl=ws[k], trail=ws[max(0, k - 6):k + 1])
        caption("Learning: clones split by context and link into a map",
                "the room (never shown to the model)",
                f"EM iteration {s['iter']}  ·  {len(s['nodes'])} clones in use",
                foot_right="dot: the clone it decodes now, as trained so far\n"
                           "10,000 steps; in-between frames interpolated")
        token_strip(k)
    else:                                     # act 3 + hold: a new walk, decoded
        k = min(int((f - N1 - N2) / FPS * STEP3), int(T3 * STEP3), len(test_states) - 1)
        draw_room(ax_room, agent=test_rc[k], trail=test_rc[max(0, k - 6):k + 1])
        draw_graph(ax_graph, len(snaps) - 1, len(snaps) - 1, 1.0,
                   hl=test_states[k], trail=test_states[max(0, k - 6):k + 1])
        caption("A new walk: it tracks where it is from colours and moves alone",
                "where the agent really is", "the clone it decodes",
                foot=f"Real run: {summ['clones_final']} clones for {summ['cells']} places "
                     f"({summ['cells_with_2plus_clones']} places got two); 200 EM iterations")

anim = FuncAnimation(fig, draw, frames=N1 + N2 + N3 + NH)
anim.save(sys.argv[2], writer=FFMpegWriter(fps=FPS, codec="libx264",
          extra_args=["-crf", "12", "-pix_fmt", "yuv420p"]))
print("wrote", sys.argv[2])
