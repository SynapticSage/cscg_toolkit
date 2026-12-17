# Sqrt by default, and EM vs softmax vs sqrt on old and new tasks

**Glossary.** CHMM: the toolkit's hidden Markov model, where each symbol owns several hidden states ("clones"). T: transition table, `T[action, dest, source]`. EM: the JAX Baum-Welch learner. softmax / sqrt: two ways to write T for gradient descent in the PyTorch bridge; sqrt is from Lázaro-Gredilla, Miconi, Zheng, Sun & George (2026), "Latent Credit Assignment". Aliasing: different places that emit the same symbol.

## What changes your mental model

1. **EM had already solved navigation.** The README's 16.7% disambiguation was a Viterbi backtrace bug. Retraining the same setup (280 clones, 10,000 steps, 500 iterations, seed 42) gives 16.7% with the old decoder and 100% with the fixed one. One seed.
2. **sqrt is now the default** in `TorchCHMM`, `TorchCHMMFromPretrained`, `TorchCHMMSensory` and the three MNIST hybrids. Pass `parameterization="softmax"` for the old behaviour.
3. **The NaNs in the hard MNIST models came from `Pi_x`, not T.** The initial distribution was a raw parameter, so Adam pushed entries below zero. It now uses the same parameterization as T.
4. **The "hard" MNIST models never train their encoder.** Quantization cuts the gradient (`conv1.weight.grad is None`), so they classify from random features. The docstring in `chmm_hybrid_models.py` says the classification loss trains the encoder; it does not.
5. **The Soft MNIST model cannot work as written.** Its likelihood term rewards predictable symbols and the encoder collapses to one symbol for every patch. No learner fixes that.

## Results (means of 3 walks or seeds)

| Task | EM | softmax | sqrt |
|---|---|---|---|
| 6x8 room, 80 clones, transitions correct | 97.0% | 99.1% | 99.8% |
| Egocentric room, steps decoded to the right place | 80% | 81% | 99% |
| Cue maze, 4 / 6 / 8 steps, runs solved of 3 | 3 / 0 / 0 | 1 / 0 / 0 | 3 / 1 / 0 |
| MNIST Spatial, original lr 0.001 (March: 32%) | n/a | 39% | 79% |
| MNIST Spatial, CHMM lr tuned | n/a | 72% | 79% |
| MNIST Sensory, original lr (March: 33%) | n/a | 37% | 78% |
| MNIST Soft (March: 9.8%) | n/a | 10% | 10% |

- Most of the MNIST jump is step size: 0.001 is too small for softmax. The method itself is worth about 7 points. MNIST rates were compared on test accuracy.
- sqrt spends more clones: 250 for 80 places in the egocentric room, and 179 for 48 cells in the README setting, where EM uses 48. The paper's consolidation phase targets this and is not implemented.
- Soft with the likelihood term off reached 39-42% after 2 epochs (one seed, scratch script, not kept). With weight 0.001 and normalized emissions it stayed at 11%.
- March logged zero training loss for Soft, meaning every batch was skipped. I could not reproduce that on commit 36df2a6 (first 100 batches) or on HEAD.

## What changed

| File | Change |
|---|---|
| `jax/chmm_jax/pytorch_bridge.py` | `_SimplexParams` handles T and Pi_x; sqrt default; batched hard and soft paths go through `jax.jit` |
| `jax/chmm_jax/message_passing.py` | One masked index replaces a per-timestep slicing loop in `forward` and `backward` |
| `jax/chmm_jax/batching.py` | Block size is a concrete int, which jit needs |
| `research/experiments/mnist/run_comparison.py` | Counts and prints batches skipped for a non-finite loss (they were silent); optional `chmm_lr` |
| `research/experiments/{navigation,aliasing_tasks,mnist}` | New runners and plots: `train_methods.py`, `plot_methods.py`, `run_tasks.py`, `compare_parameterizations.py`, `plot_parameterizations.py` |

The speedups were not requested. They were made because JAX re-traced the model on every update and the experiments would have taken hours. One navigation run went from about 10-19 minutes to 47 s, under varying load. Outputs and gradients match the old code to about 2e-6.

## State

Full suite: 73 passed. Nothing committed. `*.png` and `docs/` are gitignored, so the plots will not be committed as things stand.

## Breaks and open bugs

- `model.Pi_x` is now read-only; the trainable parameter is `Pi_sqrt` (or `log_Pi_logits`). `log_T_logits` exists only with softmax. The two saved MNIST checkpoints (11.35%, chance level) no longer load in either mode.
- **Not fixed:** with uneven clone counts, the gradient of T is NaN in both the single and batched bridge paths. Present before this work. Only `TorchCHMMFromPretrained` can reach it.
- **Not fixed:** `jax/test_softmax_fix.py` and `jax/examples/pytorch_hybrid.py` crash, and also crash on the last commit.
- **Not fixed:** `viterbi_refinement` in `train_em.py` writes counts as `[a, source, dest]`; T is `[a, dest, source]`.

## Correction to the 19:32 entry

It said `train_em.py`'s Viterbi refinement trained on bad paths. No script calls that function, so no saved result was affected.
