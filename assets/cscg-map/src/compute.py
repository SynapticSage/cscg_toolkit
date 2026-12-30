"""Train a clone graph (CSCG) on one random walk and save the snapshots the clip draws.

Re-run:
  PYTHONDONTWRITEBYTECODE=1 uv run --python 3.12 --with numpy --with numba --with scipy --with tqdm \
      compute.py <dir holding chmm_actions.py> <out states.npz>

chmm_actions.py is the Python reference from vicariousinc/naturecomm_cscg (MIT, (c) 2021 Vicarious),
kept git-ignored at cscg_toolkit/python/. It is imported unchanged; copy it anywhere and pass the folder.

What is real here: every snapshot is the model's own transition counts and its own Viterbi
decoding of the walk, after that many EM iterations. Nothing is tuned towards the answer:
the room, walk length, clone count and pseudocount are the paper's / intro.py's settings,
training stops by the package's own rule (log-likelihood stops improving), and one seed is used.
"""
import sys

import numba as nb
import numpy as np

sys.path.insert(0, sys.argv[1])
from chmm_actions import CHMM, datagen_structured_obs_room  # noqa: E402

OUT = sys.argv[2]
# George et al. 2021, Fig. 2: a 6 x 8 room with only 4 distinct colours (severe aliasing).
ROOM = np.array([
    [1, 2, 3, 0, 3, 1, 1, 1],
    [1, 1, 3, 2, 3, 2, 3, 1],
    [1, 1, 2, 0, 1, 2, 1, 0],
    [0, 2, 1, 1, 3, 0, 0, 2],
    [3, 3, 1, 0, 1, 0, 3, 0],
    [2, 1, 2, 3, 3, 3, 2, 0],
])
WALK_LEN, CLONES, PSEUDO, MAX_ITER = 10_000, 70, 2e-3, 1000
SNAP_AT = [0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 22, 26, 32, 40, 52, 64, 96, 128, 192, 256, 384, 512]
SHOW_STEPS = 120      # decoded states kept for the start of the walk (what the clip plays)


@nb.njit
def seed_numba(s):
    np.random.seed(s)  # numba keeps its own generator; backtrace's tie-break draws from it


def decode(chmm, x, a):
    seed_numba(0)
    return chmm.decode(x, a)[1]


a, x, rc = datagen_structured_obs_room(ROOM, length=WALK_LEN, seed=42)
a_new, x_new, rc_new = datagen_structured_obs_room(ROOM, length=400, seed=7)  # never trained on
chmm = CHMM(n_clones=np.full(4, CLONES, dtype=np.int64), pseudocount=PSEUDO, x=x, a=a, seed=42)

snaps = []
def snapshot(it):
    s = decode(chmm, x, a)
    snaps.append(dict(it=it, bps=float(chmm.bps(x, a).mean()), C=chmm.C.sum(0).astype(np.float32), states=s))
    print(f"iter {it:4d}: {len(np.unique(s))} clones in use, {snaps[-1]['bps']:.4f} bits/step", flush=True)

snapshot(0)
conv, stop_it = [], MAX_ITER
for it in range(1, MAX_ITER + 1):
    conv += chmm.learn_em_T(x, a, n_iter=1, term_early=False)
    if it in SNAP_AT:
        snapshot(it)
    if len(conv) > 1 and conv[-1] >= conv[-2]:   # the package's own early-stop rule (learn_em_T)
        stop_it = it
        break
if snaps[-1]["it"] != stop_it:
    snapshot(stop_it)
print(f"EM stopped at iteration {stop_it} (likelihood stopped improving)")

s_new = decode(chmm, x_new, a_new)
np.savez_compressed(
    OUT, room=ROOM, x=x[:SHOW_STEPS], a=a[:SHOW_STEPS], rc=rc[:SHOW_STEPS],
    rc_full=rc, x_new=x_new, a_new=a_new, rc_new=rc_new, s_new=s_new,
    it=np.array([d["it"] for d in snaps]), bps=np.array([d["bps"] for d in snaps]),
    C=np.stack([d["C"] for d in snaps]), states=np.stack([d["states"] for d in snaps]),
    n_clones=chmm.n_clones, stop_it=stop_it, conv=np.array(conv),
)
print("saved", OUT)
