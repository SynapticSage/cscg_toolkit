"""
Train one model for the EM vs softmax vs sqrt navigation comparison.

    em       JAX Baum-Welch (chmm_jax.core._em_step)
    softmax  PyTorch bridge, Adam on T = softmax(logits)
    sqrt     PyTorch bridge, Adam on T = u^2/||u||^2 (Lazaro-Gredilla et al. 2026)

Each run saves T and its held-out learning curve to methods/<name>.npz.
plot_methods.py scores and plots them.

Usage:
    python train_methods.py em --seed 0                 # matched setting (80 clones, 20k steps)
    python train_methods.py em --seed 42 --clones 70 --length 10000 --iters 500 --name em_readme
"""

import argparse
import os
import time
from types import SimpleNamespace

import numpy as np

from compare_parameterizations import N_ACTIONS, N_OBS, ROOM, generate_random_walk, train

import jax.numpy as jnp
from chmm_jax.core import _em_step, init_chmm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "methods")
LR = {"softmax": 0.3, "sqrt": 0.1}  # chosen on validation NLL, see parameterization_results.json
TEST_SEED = 9002


def heldout_nll(T, obs, acts):
    """Bits per observation under T[a, dest, source], by the normalized forward filter."""
    K = T.shape[1] // N_OBS
    belief, bits = np.full(K, 1 / K), np.log2(N_OBS)
    for t in range(1, len(obs)):
        i, j = obs[t - 1] * K, obs[t] * K
        belief = T[acts[t - 1], j:j + K, i:i + K] @ belief
        z = belief.sum()
        bits -= np.log2(z)
        belief = belief / z
    return bits / len(obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["em", "softmax", "sqrt"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--clones", type=int, default=20, help="clones per observation")
    ap.add_argument("--length", type=int, default=20000)
    ap.add_argument("--iters", type=int, default=300, help="EM iterations")
    ap.add_argument("--updates", type=int, default=800, help="gradient updates")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"{args.method}_{args.seed}"

    walk = generate_random_walk(ROOM, args.length, seed=args.seed)
    test = generate_random_walk(ROOM, 5000, seed=TEST_SEED)
    curve, t0 = [], time.time()  # rows: observations processed, held-out bits/obs

    def log(seen, T):
        curve.append((seen, heldout_nll(np.asarray(T, dtype=np.float64), *test[:2])))
        print(f"{name} seen={seen} nll={curve[-1][1]:.5f} [{time.time() - t0:.0f}s]", flush=True)

    if args.method == "em":
        chmm = init_chmm(jnp.full(N_OBS, args.clones, dtype=jnp.int32), n_observations=N_OBS,
                         n_actions=N_ACTIONS, pseudocount=2e-3, seed=args.seed)
        o, a = jnp.array(walk[0]), jnp.array(walk[1])
        log(0, chmm.T)
        for i in range(1, args.iters + 1):
            chmm = _em_step(chmm, o, a)
            if i <= 10 or i % 10 == 0:
                log(i * args.length, chmm.T)
        T = np.array(chmm.T)
    else:
        cfg = SimpleNamespace(clones=args.clones, updates=args.updates, chunk=32, batch=64)

        def on_update(step, m):
            if step <= 10 or step % 20 == 0:
                log(step * cfg.chunk * cfg.batch, m.transition_matrix().detach().numpy())

        m = train(args.method, LR[args.method], args.seed, cfg, walk, on_update)
        T = m.transition_matrix().detach().numpy()

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), T=T, curve=np.array(curve),
                        train_seconds=time.time() - t0, train_length=args.length, seed=args.seed)
    print(f"{name} SAVED in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
