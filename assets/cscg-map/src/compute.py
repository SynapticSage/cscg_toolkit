"""Train a CSCG on a random walk in an aliased room and save the states the clip draws.

Re-run: PYTHONDONTWRITEBYTECODE=1 uv run --python 3.12 --with numpy --with numba --with scipy \
          --with tqdm --with networkx python compute.py <chmm_actions.py dir> <out.json>
Uses the toolkit's numba reference (python/chmm_actions.py), unchanged.
"""
import json, sys
import numpy as np, numba as nb, networkx as nx

sys.path.insert(0, sys.argv[1])
from chmm_actions import CHMM, datagen_structured_obs_room

@nb.njit
def _seed_numba(s):          # numba keeps its own generator (used for tie-breaking in decode)
    np.random.seed(s)

# The rectangular room from python/intro.ipynb: 48 cells, only 4 colours, so each colour repeats 10-16 times.
ROOM = np.array([[1, 2, 3, 0, 3, 1, 1, 1], [1, 1, 3, 2, 3, 2, 3, 1], [1, 1, 2, 0, 1, 2, 1, 0],
                 [0, 2, 1, 1, 3, 0, 0, 2], [3, 3, 1, 0, 1, 0, 3, 0], [2, 1, 2, 3, 3, 3, 2, 0]])
STEPS, CLONES, ITERS = 10_000, 30, 200
SNAPS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40, 50, 65, 80, 100, 130, 160, 200]
WALK = 120      # training steps the clip shows the agent walking; each snapshot saves its decoding of them
MIN_EDGE = 3    # display choice: an edge is drawn when the decoded path takes it >= 3 times

a, x, rc = datagen_structured_obs_room(ROOM, length=STEPS, seed=42)
_seed_numba(0)
model = CHMM(n_clones=np.full(4, CLONES, np.int64), pseudocount=2e-3, x=x, a=a, seed=42)

def graph_of(states):
    """Graph of the clones the decoded path uses, linked by the moves between them."""
    pairs, counts = np.unique(np.stack([states[:-1], states[1:]], 1), axis=0, return_counts=True)
    g = nx.Graph()
    g.add_nodes_from(np.unique(states).tolist())
    g.add_edges_from((int(i), int(j)) for (i, j), c in zip(pairs, counts) if c >= MIN_EDGE and i != j)
    return g

def align(pos, ref):
    """Rotate, scale and shift pos onto ref (shared nodes), so the drawing does not spin between snapshots."""
    common = [n for n in pos if n in ref]
    P = np.array([pos[n] for n in common]); Q = np.array([ref[n] for n in common])
    pm, qm = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pm).T @ (Q - qm))
    R = U @ Vt
    s = S.sum() / ((P - pm) ** 2).sum()
    return {n: ((np.array(p) - pm) @ R * s + qm).tolist() for n, p in pos.items()}

rng = np.random.default_rng(0)
snaps, prev, done, bps = [], None, 0, []
for it in SNAPS:
    if it > done:
        bps += model.learn_em_T(x, a, n_iter=it - done, term_early=False)
        done = it
    states = model.decode(x, a)[1]
    g = graph_of(states)
    # Layout from the graph alone (Kamada-Kawai), warm-started from the previous snapshot's drawing.
    init = {}
    for n in g.nodes:
        if prev and n in prev:
            init[n] = prev[n]
        else:
            nb_ = [prev[m] for m in g.neighbors(n) if prev and m in prev]
            init[n] = ((np.mean(nb_, 0) if nb_ else 0) + rng.normal(0, 0.05 if nb_ else 0.3, 2)).tolist()
    pos = {n: p.tolist() for n, p in nx.kamada_kawai_layout(g, pos=init).items()}
    pos = align(pos, prev) if prev else pos
    prev = pos
    snaps.append({"iter": it, "nodes": sorted(g.nodes), "pos": {str(k): v for k, v in pos.items()},
                  "edges": [list(e) for e in g.edges],
                  "walk_states": states[:WALK].tolist(), "bps": float(bps[-1]) if bps else None})
    print(f"iter {it:4d}: {g.number_of_nodes():3d} clones in use, {g.number_of_edges():4d} links")

# How the final clones line up with the room (ground truth, used for the report and caption only).
final = model.decode(x, a)[1]
cells_per_clone = {int(s): len({tuple(p) for p in rc[final == s]}) for s in np.unique(final)}
clones_per_cell = {}
for s, (r, c) in zip(final, rc):
    clones_per_cell.setdefault((int(r), int(c)), set()).add(int(s))
clone_cell = {int(s): [int(v) for v in np.bincount(rc[final == s][:, 0] * 8 + rc[final == s][:, 1]).argmax().__divmod__(8)]
              for s in np.unique(final)}

# Use: a fresh walk the model never trained on, decoded from its colours and moves alone.
ta, tx, trc = datagen_structured_obs_room(ROOM, length=40, seed=7)
tstates = model.decode(tx, ta)[1]
hits = sum(clone_cell.get(int(s)) == [int(r), int(c)] for s, (r, c) in zip(tstates, trc))
summary = {"clones_final": len(cells_per_clone), "cells": 48,
           "clones_covering_2plus_cells": sum(v > 1 for v in cells_per_clone.values()),
           "cells_with_2plus_clones": sum(len(v) > 1 for v in clones_per_cell.values()),
           "test_steps": len(tstates), "test_steps_on_right_cell": int(hits), "final_bps": float(bps[-1])}
print(summary)
json.dump({"room": ROOM.tolist(), "train_x": x[:WALK].tolist(), "train_a": a[:WALK].tolist(), "train_rc": rc[:WALK].tolist(),
           "snaps": snaps, "test_x": tx.tolist(), "test_a": ta.tolist(), "test_rc": trc.tolist(),
           "test_states": tstates.tolist(), "clone_cell": {str(k): v for k, v in clone_cell.items()}, "summary": summary}, open(sys.argv[2], "w"))
