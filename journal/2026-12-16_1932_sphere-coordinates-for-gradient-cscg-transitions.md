# Sphere (square-root) coordinates for gradient-trained CSCG transitions

**Vocabulary.** *CSCG/CHMM*: clone-structured cognitive graph / clone HMM; each observation owns several hidden "clone" states. *T*: transition tensor `T[a, dest, source]`; each source column sums to 1. *Aliasing*: many places emit the same observation. *Latent credit*: the model, not a label, decides which clone a transition belongs to, in proportion to its current probability. *Bridge*: `jax/chmm_jax/pytorch_bridge.py`, the PyTorch wrapper that trains T by gradient descent through the JAX forward–backward pass.

## What the run set out to do

The user flagged Lázaro-Gredilla, Miconi, Zheng, Sun & George (2026), "Latent Credit Assignment: Gradient Descent on the Sphere Learns Plannable Cognitive Maps under Strong Aliasing" (Astera Institute, [thestacks.org](https://thestacks.org/publications/gradient-descent-on-the-sphere-learns-cognitive-maps-under-strong-aliasing-01m88e4b9eg2g6mvyj5n4b22vr)), and asked to (1) visualize softmax vs the paper's parameterization and (2) implement it here, with credit.

**The paper's claim, in one line.** With `T = softmax(z)`, a gradient step changes `log p_k` by about `p_k (r_k − C)` under latent credit, so a small but correct transition hardly moves. With `p_k = u_k² / ‖u‖²` and `‖u‖ = 2`, a plain gradient step is a natural-gradient step and changes `log p_k` by `r_k − C`, with no factor of `p_k`. On the paper's aliased rooms this takes gradient CSCG learning from about 30% to 100% of transitions recovered.

**Why it matters here.** The bridge used `softmax(log_T_logits, dim=-2)` everywhere. That is the configuration the paper shows failing under aliasing.

## What changed

| File | Change | Why |
|---|---|---|
| `jax/chmm_jax/pytorch_bridge.py` | New mixin `_TransitionParams` with `_init_T`, `_set_T`, `transition_matrix()`. `TorchCHMM`, `TorchCHMMFromPretrained` and `TorchCHMMSensory` take `parameterization="softmax"` (default) or `"sqrt"`. All 11 `torch.softmax(self.log_T_logits, dim=-2)` call sites now call `self.transition_matrix()`. | One map from free parameters to T, instead of 11 copies that would each need a branch. Softmax stays the default, so existing experiments and tests are unchanged. |
| same | In sqrt mode, `transition_matrix()` rescales `u` back to `‖u‖ = 2` under `no_grad`, and skips the rescale when `u` is already on the sphere. | p ignores `‖u‖`, so rescaling before each use is the same as the paper's rescale after each step, and it can't be forgotten in a training loop. The skip matters: an in-place write would break a backward pass through an earlier forward (tested). |
| same | `_sqrt_coords` adds a `1e-10` floor before the square root. | `∂L/∂u_k ∝ u_k`, so an exact zero could never move. This mirrors the softmax path's `log(T + 1e-10)`. |
| `jax/tests/test_sqrt_parameterization.py` (new, 7 tests) | Checks that both modes give the same T and likelihood at init; that **one SGD step matches the paper's flow equation (Eq. 5) for each scheme**; that T stays valid on the sphere under Adam and the loss drops; two forwards then one backward; `update_from_chmm`, `FromPretrained` and `Sensory`; and that an unknown parameterization raises `ValueError`. | The flow-equation test is the substantive one: it would fail if sqrt mode were wired to anything but the natural-gradient geometry. |
| `research/experiments/navigation/compare_parameterizations.py` (new) | Softmax vs sqrt on `ROOM_GEORGE_6x8` (48 cells, 4 observations), Adam on random chunks, learning rate picked per arm by held-out NLL. Metric is the paper's "transitions recovered" (clones labeled by Viterbi on a held-out walk). | A small local reproduction of the paper's Sec. 4 through our own bridge. |
| `docs/sqrt_coordinates_visual.html` | A visual explainer: geometry plus equations for both schemes, a live revival simulation, and the paper's results. | Requested visual. Also saved as a private claude.ai artifact. |
| `jax/chmm_jax/message_passing.py`, `jax/tests/test_viterbi_path.py` | Fixed two decoding bugs in `viterbi()`; brute-force test. | Clone labels, and so the recovery metric, depend on it. See Results. |
| `README.md` | A "Methods Used in This Toolkit" reference, and a note in the bridge's maturity row. | Credit. Our code is independent of the authors' released ZIP, which was not downloaded. |

### Core lines (`_TransitionParams.transition_matrix`)

```python
u = self.T_sqrt                                   # free parameters, one vector per source column
with torch.no_grad():                             # put u back on ||u|| = 2 (fixes the step size)
    norm = u.norm(dim=-2, keepdim=True)
    if not torch.allclose(norm, torch.full_like(norm, 2.0)):
        u.mul_(2.0 / norm)
u2 = u * u
return u2 / u2.sum(dim=-2, keepdim=True)          # p_k = u_k^2 / ||u||^2
```

## Results

Room `ROOM_GEORGE_6x8`, 20 clones per observation, 800 Adam updates, 3 training walks per arm, one shared 5,000-step test walk. Data: `research/experiments/navigation/parameterization_results.json`.

| Arm | lr (chosen on validation NLL) | Recovered, per seed | Exact | Median test NLL (bits/obs) | Successor mass on true cell |
|---|---|---|---|---|---|
| softmax | 0.3 | 98.7%, 99.1%, 99.5% | 0/3 | 0.0197 | 0.980-0.990 |
| sqrt | 0.1 | 100%, 100%, 99.5% | 2/3 | 0.0011 | 0.946-0.963 |

- Same direction as the paper, much smaller gap: softmax does not collapse on this easier room. The clear difference is NLL (about 18x). Three seeds, one room, no EM arm.
- Softmax at lr 1.0 (one seed) was worse (NLL 0.063), so 0.3 is not a grid-edge artifact.
- Successor mass, which counts rarely used pairs equally, favours softmax. Not investigated.
- The JSON was rescored from saved matrices after the decoder fix below. NLL and lr selection do not use the decoder.

## LOUD: `viterbi()` was returning wrong paths

The first scoring had softmax ahead (98% vs 92%). The cause was `viterbi()` in `jax/chmm_jax/message_passing.py`, not the models. It reported the right best log-probability (-636) but returned a path scoring -116,720.

1. The backtrace sliced `T[source, dest]`, while T is `T[a, dest, source]`. Every decoded path was affected.
2. T was not padded, so `dynamic_slice` clamped at the boundary with uneven clone counts (the bug d775e36 fixed in forward/backward).

Both are fixed. `jax/tests/test_viterbi_path.py` compares the path with brute-force enumeration: 12/12 cases failed before, all pass now. Older tests only checked shapes, finiteness and wrapper agreement.

**Consequence:** earlier results that used JAX Viterbi are suspect and need re-measuring. That includes the README's "16.7% disambiguation", and `train_em.py`'s Viterbi refinement, which trained on these paths.

## Current state

- Tests: 70/70 pass in `jax/tests` (51 existing + 7 sqrt + 12 Viterbi). Run with `.venv/bin/python -m pytest -q tests` from `jax/`.
- Nothing committed. The user's uncommitted edit to `research/experiments/navigation/evaluate.py` was not touched.

## Corrections to the mental model

- **Earlier claim, now narrowed.** In conversation I said the bridge's `log(T + 1e-10)` init leaves entries at logits around −23. That is only true after loading an EM-trained model (`update_from_chmm`, `TorchCHMMFromPretrained`). A fresh `init_chmm` gives dense random columns (entries around 1/n_states). The latent-credit stall still applies, because training must drive most entries toward zero and then grow the correct ones.
- **Bridge speed.** One training update (64 chunks × 32 steps, 80 states) takes about 0.45 s. The JAX `vjp` inside `JAXFunctionBatch` is rebuilt per call and not jitted. This bounds any gradient-CSCG experiment run through the bridge.
- **`Pi_x` is unconstrained.** It is a raw `nn.Parameter` with no simplex constraint, so an optimizer can push it negative. The comparison script freezes it. This predates this run.

## Next / open risks

1. Re-measure the EM navigation baseline with the fixed decoder, then correct the README's 16.7%.
2. Jit the bridge's forward+vjp, or write a pure-torch filter for CSCG-only experiments, then rerun the comparison at paper scale (2,000 updates, 5 seeds, larger rooms).
3. Port the paper's entropic consolidation phase (penalty `λ·H(mean belief)`, 1,000 updates at 1/10 the learning rate) to collapse redundant clones. This may improve the strict one-state-per-cell disambiguation score in `evaluate.py`.
4. Decide whether `"sqrt"` should become the default. The cost is that `log_T_logits` disappears in sqrt mode, so code that reads it directly (for example `jax/test_softmax_fix.py`) only works in softmax mode.
5. Consider giving `Pi_x` the same sqrt treatment.
