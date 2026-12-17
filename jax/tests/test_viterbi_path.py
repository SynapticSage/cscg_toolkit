"""Viterbi must return the path it scores, checked against brute-force enumeration."""

import itertools

import jax.numpy as jnp
import numpy as np
import pytest

from chmm_jax import init_chmm
from chmm_jax.message_passing import viterbi


def _path_log_prob(T, Pi_x, states, actions):
    """Log-probability of one path under T[a, dest, source]."""
    lp = np.log(Pi_x[states[0]])
    for t, a in enumerate(actions):
        lp += np.log(T[a, states[t + 1], states[t]])
    return lp


@pytest.mark.parametrize("n_clones", [[3, 3, 3], [4, 2, 1], [1, 2, 4]])
@pytest.mark.parametrize("seed", range(4))
def test_viterbi_path_is_the_brute_force_best(n_clones, seed):
    rng = np.random.default_rng(seed)
    chmm = init_chmm(jnp.array(n_clones), n_observations=3, n_actions=2, seed=seed)
    obs, acts = rng.integers(0, 3, 6), rng.integers(0, 2, 5)
    T, Pi_x = np.array(chmm.T, dtype=np.float64), np.array(chmm.Pi_x, dtype=np.float64)

    start = np.concatenate([[0], np.cumsum(n_clones)])
    paths = itertools.product(*[range(start[o], start[o + 1]) for o in obs])
    best = max(_path_log_prob(T, Pi_x, p, acts) for p in paths)

    states, log_prob = viterbi(chmm.T, chmm.Pi_x, chmm.n_clones, jnp.array(obs), jnp.array(acts))
    states = np.array(states)

    assert all(start[o] <= s < start[o + 1] for o, s in zip(obs, states))
    assert float(log_prob) == pytest.approx(best, abs=1e-4)
    assert _path_log_prob(T, Pi_x, states, acts) == pytest.approx(best, abs=1e-4)
