# Learned eye movements, a GRU rival, and what a CHMM costs

Follows `2026-12-16_2355_fovea-mnist-chmm-forgets-the-digit.md`: a 5x5-pixel window (fovea) moves over
an MNIST digit in 3-pixel steps, each patch becomes one of 16 symbols, and a model names the digit.

**CHMM**: hidden Markov model with actions; several hidden states ("clones") share each symbol.
**Belief**: its probability over hidden states. **Reader**: turns what was seen into digit probabilities.
**Mover**: picks the next of four moves. **Hand-built CHMM**: states are (symbol, position, digit),
filled in by counting. **Pass**: one sweep over 55,000 training images.

## Bottom line

1. **Learned movement works.** It at least halves the patches needed, for every reader with a memory.
2. **The CHMM loses** to a GRU that gets the same symbols and moves: 85% against 96%.
3. **The limit is what the belief holds**, not its readout or the raw pixels.
4. **As a free transition table a CHMM is impractical here.** Stored compactly it is not: see section 3.

## 1. Fine-tuning: the start matters (`finetune.py`)

256 clones per symbol, one run each, test accuracy after 32 random moves. The hand-built start, trimmed
to this size with 5% random transitions mixed in, reads 62% (validation).

| start | learner | accuracy |
|---|---|---|
| hand-built | EM / softmax / sqrt | 72 / 71 / 64% |
| random | sqrt | 30% |

So the training objective does not push the digit out; a random start does not find that solution.
sqrt and softmax step sizes came from a 15-update trial: do not rank them on this.

## 2. Movers (`movers.py`)

Each reader is trained on random walks and frozen. A small dense network then learns to move for it by
actor-critic, rewarded for raising P(true digit). Test accuracy:

| reader | random, 8 / 32 patches | learned, 8 / 32 | seeds |
|---|---|---|---|
| dense net, map of every patch by position | 74 / 92% | 87 / 96% | 3 |
| GRU, symbols and moves only | 73 / 90% | 85 / 96% | 3 |
| CHMM (EM fine-tuned), own readout | 69 / 72% | 82 / 85% | 1 |
| dense net on CHMM belief | 70 / 73% | 82 / 85% | 1 |
| dense net on patch pixels + CHMM belief | 70 / 73% | 81 / 85% | 1 |
| dense net on patch pixels | 21 / 21% | 26 / 25% | 3 |

- Greedy one-step information gain on the CHMM, no training: 77 / 80%.
- "Sensation" (pixels) adds nothing to "perception" (belief) beyond the first few patches.
- The CHMM mover sees 15 different places in 32 patches, against 23 to 25 for the GRU and dense
  movers: it revisits more.
- The GRU needed 30 passes at learning rate 0.003. With 10 at 0.001 it read only 64% with random moves.

## 3. Size and cost (`param_budget.py`, `cost.py`)

Random moves, 32 patches, one run each except the full-size nets:

- The trained CHMM can be pruned from 67 million values to 100,000 with almost no loss (72.1 to 71.5%).
- A dense net with 3,190 parameters (78%) still beats it, as does a GRU with 17,000 (82%).
- The hand-built CHMM stored compactly (16 symbols x 49 positions x 10 digits = 7,840 values) reads 80%.
  That is near a GRU about twice its size, but below a dense net of 6,370 (87%). The grid layout is
  wired into it, and the dense net is handed positions and a perfect record: neither is free.

| | training, faster of CPU and GPU | reading one image (32 patches) | FLOPs per patch |
|---|---|---|---|
| dense, map | 1 min | 0.06 ms | 0.8 M |
| GRU | 10 min | 0.09 ms | 0.6 M |
| CHMM, own readout | 28 min | 0.5 ms | 2.2 M (greedy: 130 M) |

FLOPs count matrix products as implemented, and leave out updating the CHMM's table. Times come from a
few updates per model on an idle laptop, multiplied up. Reading is timed in batches of 500.

## 4. Experiment tracking (new convention)

`research/tracking.py` wraps MLflow: experiment, then study (notes, plots, GIFs), then run (settings,
curves, code, files). Stored in `mlflow.db` and `mlruns/`, both gitignored, telemetry off. All runs in this
folder are tracked; earlier fovea runs were imported and are tagged `imported`. Browse from the root:
`MLFLOW_DISABLE_TELEMETRY=true .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`

## State and next steps

- `main` has the sphere-coordinate default and the Viterbi fix. The fovea work is on
  `sphere-default-and-fovea`. The GRU, control nets, budget and cost scripts, MLflow wiring and this
  entry are newer than its last push.
- 9 tests in `test_run_fovea.py` pass. Not imported to MLflow: navigation, aliasing, older MNIST runs.
- Proposed next: a factored CHMM that stores P(symbol | position, digit, style) and shares its movement
  rules. 7,840 values per style. Compare with the GRU and dense net at equal size.
