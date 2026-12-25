"""Train a CSCG on a random walk through an aliased room; save graph snapshots during learning.

Uses cscg_toolkit's python/chmm_actions.py (copied, unmodified, into the scratch dir given by CSCG_SRC).
Output: snapshots.npz with the room, the walk, and per-checkpoint clone graphs.
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.environ.get("CSCG_SRC", "."))
from chmm_actions import CHMM, datagen_structured_obs_room

OUT = sys.argv[1] if len(sys.argv) > 1 else "snapshots.npz"
LENGTH = int(os.environ.get("LENGTH", 20000))
CLONES = int(os.environ.get("CLONES", 70))
CHECKPOINTS = [1, 2, 4, 8, 16, 32, 64, 128, 256]  # cumulative EM iterations

# The rectangular room from the toolkit's intro notebook: 6x8 cells, only 4 colours.
room = np.array([
    [1, 2, 3, 0, 3, 1, 1, 1],
    [1, 1, 3, 2, 3, 2, 3, 1],
    [1, 1, 2, 0, 1, 2, 1, 0],
    [0, 2, 1, 1, 3, 0, 0, 2],
    [3, 3, 1, 0, 1, 0, 3, 0],
    [2, 1, 2, 3, 3, 3, 2, 0],
])
a, x, rc = datagen_structured_obs_room(room, length=LENGTH)
n_clones = np.ones(room.max() + 1, dtype=np.int64) * CLONES
chmm = CHMM(n_clones=n_clones, pseudocount=2e-3, x=x, a=a, seed=42)


def snapshot(chmm):
    """Clone graph as the toolkit's plot_graph builds it: decoded states, action-summed counts."""
    states = chmm.decode(x, a)[1]
    v = np.unique(states)
    A = chmm.C[:, v][:, :, v].sum(0)
    A = A / np.maximum(A.sum(1, keepdims=True), 1e-12)
    obs = np.arange(len(n_clones)).repeat(n_clones)[v]
    # Ground truth used only for colouring/checking: the cell each clone is decoded at most often.
    cell = np.array([np.bincount(rc[states == s, 0] * room.shape[1] + rc[states == s, 1],
                                 minlength=room.size).argmax() for s in v])
    return v, A, obs, cell, states


snaps, bps, done = [], [], 0
t0 = time.time()
for target in CHECKPOINTS:
    conv = chmm.learn_em_T(x, a, n_iter=target - done, term_early=False)
    done = target
    bps.append(conv[-1])
    snaps.append(("em", done) + snapshot(chmm)[:4])
    print(f"EM {done:4d}  bps={conv[-1]:.4f}  nodes={len(snaps[-1][2])}  t={time.time()-t0:.0f}s", flush=True)

chmm.pseudocount = 0.0
conv = chmm.learn_viterbi_T(x, a, n_iter=100)
bps.append(conv[-1])
v, A, obs, cell, states = snapshot(chmm)
snaps.append(("viterbi", done) + (v, A, obs, cell))
print(f"Viterbi  bps={conv[-1]:.4f}  nodes={len(v)}  t={time.time()-t0:.0f}s", flush=True)

# How map-like is the final graph? Fraction of cells covered by exactly one clone.
per_cell = np.bincount(cell, minlength=room.size)
print("cells with exactly one clone:", (per_cell == 1).sum(), "/", room.size)

save = dict(room=room, a=a, x=x, rc=rc, bps=np.array(bps), n=len(snaps), states=states)
for i, (kind, it, v, A, obs, cell) in enumerate(snaps):
    save[f"kind{i}"] = kind; save[f"it{i}"] = it
    save[f"v{i}"] = v; save[f"A{i}"] = A; save[f"obs{i}"] = obs; save[f"cell{i}"] = cell
np.savez_compressed(OUT, **save)
