"""
Softmax vs square-root (sphere) coordinates for gradient-trained CSCGs.

Small reproduction of Lázaro-Gredilla, Miconi, Zheng, Sun & George (2026),
"Latent Credit Assignment: Gradient Descent on the Sphere Learns Plannable
Cognitive Maps under Strong Aliasing", Sec. 4, on this repo's aliased room
(George et al. 2021, 6x8 cells, 4 observations).

Both arms train only T, with Adam on random chunks of one training walk, and
differ only in TorchCHMM(parameterization=...). Learning rate is chosen per
arm by held-out NLL on a validation walk, then every seed is scored.

Metric ("transitions recovered", paper Sec. 4): label every clone used on a
held-out walk with the cell it most often decodes to (Viterbi). A (clone,
action) pair is recovered when the clone's most likely successor is labeled
with the true next cell. A seed is "exact" when every pair is recovered.

Usage:
    python compare_parameterizations.py [--seeds 5] [--updates 1500]
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "jax"))

import jax.numpy as jnp
from chmm_jax.core import forward_backward
from chmm_jax.message_passing import viterbi
from chmm_jax.pytorch_bridge import TorchCHMM

from datasets.navigation import generate_random_walk, ROOM_GEORGE_6x8

ROOM = ROOM_GEORGE_6x8
N_OBS, N_ACTIONS = 4, 4


def next_cell(r, c, a):
    """True dynamics of generate_random_walk: 0=left 1=right 2=up 3=down; walls block."""
    H, W = ROOM.shape
    if a == 0 and c > 0: c -= 1
    elif a == 1 and c < W - 1: c += 1
    elif a == 2 and r > 0: r -= 1
    elif a == 3 and r < H - 1: r += 1
    return r, c


def train(param, lr, seed, args, walk, on_update=None):
    obs, acts, _ = walk
    torch.manual_seed(seed)
    m = TorchCHMM(n_states=N_OBS * args.clones, n_actions=N_ACTIONS,
                  n_observations=N_OBS, seed=seed, parameterization=param)
    # Only T is trained: chunks start mid-walk, so the uniform Pi_x is right.
    p = m.T_sqrt if param == "sqrt" else m.log_T_logits
    opt = torch.optim.Adam([p], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates)
    rng = np.random.default_rng(seed)
    L, B = args.chunk, args.batch
    for step in range(args.updates):
        starts = rng.integers(0, len(obs) - L, B)
        o = torch.from_numpy(np.stack([obs[s:s + L] for s in starts])).long()
        a = torch.from_numpy(np.stack([acts[s:s + L - 1] for s in starts])).long()
        opt.zero_grad()
        loss = -m.forward_batch(o, a)[0].mean() / L
        loss.backward()
        opt.step()
        sched.step()
        if not np.isfinite(loss.item()):
            raise FloatingPointError(f"{param} lr={lr} seed={seed}: non-finite loss")
        if on_update:
            on_update(step + 1, m)
    return m


def evaluate(m, walk):
    obs, acts, coords = walk
    T = jnp.array(m.transition_matrix().detach().numpy())
    chmm = m.chmm._replace(T=T)
    o, a = jnp.array(obs), jnp.array(acts)
    ll, _ = forward_backward(chmm, o, a)
    nll_bits = float(-ll / len(obs) / np.log(2))

    states, _ = viterbi(T, chmm.Pi_x, chmm.n_clones, o, a)
    states = np.array(states)
    votes = {}
    for s, (r, c) in zip(states, coords):
        votes.setdefault(int(s), Counter())[(int(r), int(c))] += 1
    label = {s: cnt.most_common(1)[0][0] for s, cnt in votes.items()}

    Tn = np.array(T)  # [a, dest, source]
    hits = total = miss_unlabeled = 0
    mass = 0.0
    for s, cell in label.items():
        for act in range(N_ACTIONS):
            col, true_next = Tn[act, :, s], next_cell(*cell, act)
            j = int(col.argmax())
            # A successor clone never decoded on the held-out walk has no label.
            if j not in label:
                miss_unlabeled += 1
            hits += label.get(j) == true_next
            mass += sum(col[k] for k, c in label.items() if c == true_next)
            total += 1
    return {"nll_bits": nll_bits, "recovered": hits / total, "exact": hits == total,
            "miss_unlabeled_successor": miss_unlabeled / total,
            "miss_wrong_cell": (total - hits - miss_unlabeled) / total,
            "successor_mass_on_true_cell": float(mass / total),
            "active_clones": len(label)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--clones", type=int, default=20, help="clones per observation")
    ap.add_argument("--length", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3])
    ap.add_argument("--lr", type=float, default=None, help="skip the sweep and use this rate")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--params", nargs="+", default=["softmax", "sqrt"], choices=["softmax", "sqrt"])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "parameterization_results.json"))
    args = ap.parse_args()

    val_walk = generate_random_walk(ROOM, length=5000, seed=9001)
    test_walk = generate_random_walk(ROOM, length=5000, seed=9002)
    results = {"args": vars(args), "lr_sweep": {}, "runs": {}}

    for param in args.params:
        # 1) pick the learning rate on held-out NLL, training walk of seed 0
        sweep = {}
        for lr in ([] if args.lr else args.lrs):
            t0 = time.time()
            m = train(param, lr, 0, args, generate_random_walk(ROOM, args.length, seed=0))
            sweep[lr] = evaluate(m, val_walk)["nll_bits"]
            print(f"[sweep] {param:7s} lr={lr:<5} val NLL={sweep[lr]:.4f} bits/obs ({time.time()-t0:.0f}s)", flush=True)
        best_lr = args.lr or min(sweep, key=sweep.get)
        results["lr_sweep"][param] = {"nll_by_lr": sweep, "chosen_lr": best_lr}

        # 2) score every seed at that rate (independent training walk per seed)
        runs = []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            m = train(param, best_lr, seed, args, generate_random_walk(ROOM, args.length, seed=seed))
            r = evaluate(m, test_walk)
            runs.append(r)
            print(f"[run]   {param:7s} seed={seed} recovered={r['recovered']:.3f} "
                  f"(miss: unlabeled {r['miss_unlabeled_successor']:.3f}, wrong {r['miss_wrong_cell']:.3f}) "
                  f"mass={r['successor_mass_on_true_cell']:.3f} exact={r['exact']} "
                  f"NLL={r['nll_bits']:.4f} active={r['active_clones']}", flush=True)
        results["runs"][param] = runs

    print("\nparameterization  lr      recovered(mean)  exact  test NLL (bits/obs, median)")
    for param, runs in results["runs"].items():
        rec = np.mean([r["recovered"] for r in runs])
        ex = sum(r["exact"] for r in runs)
        nll = np.median([r["nll_bits"] for r in runs])
        print(f"{param:16s}  {results['lr_sweep'][param]['chosen_lr']:<6}  {rec:15.1%}  {ex}/{len(runs)}    {nll:.4f}")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
