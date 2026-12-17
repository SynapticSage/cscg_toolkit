# Reading MNIST with a moving fovea: learned CHMMs forget the digit

**CHMM**: a hidden Markov model with actions, where several hidden states ("clones") share each
observed symbol. **sqrt / softmax**: two ways to parameterize its transition table T for gradient
descent (sqrt is the toolkit default, from Lazaro-Gredilla et al. 2026). **EM**: the classical
counting update. **Pass**: one sweep over the 55,000 training images.

## What this run set out to do

Test the idea of treating a digit as a room: a small fovea moves over the image, the CHMM infers
what it is looking at, and the digit is read from its belief. Includes controls without a CHMM, and
an animation of the fovea.

## Setup

- 5x5-pixel fovea, 3-pixel moves on a 7x7 grid, starting at the centre. Random moves, never straight back.
- Each patch becomes one of 16 symbols (k-means, one code reserved for blank).
- After n patches (n random, 1 to 32) a "read" action makes the digit the next symbol. Classifying
  is therefore next-symbol prediction, and EM, softmax and sqrt share one objective.
- Learned CHMMs: 64 clones per symbol. Gradient learners ran 10 passes, EM 40. Learning rates were
  picked on 5,000 held-out training images with seed 0.

## Results (10,000 test images, 32 random moves, mean of 3 seeds unless noted)

| Model | Accuracy |
|---|---|
| dense network, told each patch's position | 92% |
| hand-built CHMM, states = (symbol, position, digit), filled by counting | 80% |
| dense network, told only the moves | 66% |
| CHMM, sqrt | 30% |
| CHMM, softmax | 27% |
| CHMM, EM | 21% (validation accuracy still rising slowly at pass 40) |

1. **The learned CHMMs lose to both controls.**
2. **They forget.** sqrt and softmax peak at 49% after 2 patches, then fall to about 30% and 27%.
   EM falls from 43% after 1 patch. Every other model improves with more patches.
3. **They predict patches better than the hand-built model** (1.89 bits per patch for sqrt, 2.44
   hand-built), so training worked on its own objective. Likely reading, not tested: neighbouring
   patches overlap, so states are best spent on the local stroke, and the digit is one symbol in up to 33.
4. **Training on the digit alone** (`*_digit`, impossible for EM) helps softmax, 38%, but not sqrt,
   29%. One seed each, learning rates 0.03 to 0.3, best at the lowest rate tried.
5. **Size is a real limit.** sqrt reaches 26 / 29 / 30% with 32 / 64 / 128 clones per symbol (seed 0,
   10 passes). The hand-built model needs 490 (49 positions x 10 digits) for its 80%. Trimmed to its
   most used states it reads only 25 / 33 / 48 / 62% with 64 / 128 / 192 / 256 clones (2,000 validation
   images), so the learned models were NOT far below what a trimmed hand-built model of their size can do.

## Choosing where to look (hand-built model only)

The model picks the move with the largest expected drop in its uncertainty about the digit.

| | after 16 patches | after 32 |
|---|---|---|
| plain CHMM, random / chosen moves | 74 / 81% | 81 / 83% |
| each place counted once, random / chosen | 75 / 86% | 84 / 90% |

A plain CHMM counts a revisited patch as new evidence, because its next symbol depends only on the
current state. "Counted once" adds a memory of visited places, so it is **no longer a plain CHMM**.
The animation uses this version. The model is overconfident (97.5% mean confidence at 90% accuracy).

## Files (`research/experiments/mnist_fovea/`)

- `run_fovea.py`: `train <method>`, `plot`, `animate`.
- `test_run_fovea.py`: 5 tests. Likelihood, gradients and the EM step match the toolkit; the
  hand-built shortcut matches a full transition table run through the CHMM; walks and readout are correct.
- `results/`: `fovea.png`, `fovea.gif`, `scores.json`, one npz per run.

The forward pass is rewritten over the batch because `TorchCHMM`'s keeps one T-sized gradient per
sequence, which is gigabytes at this size. No library code changed. `--device mps` (Mac GPU) is about
3x faster than one CPU core.

## State and next steps

- Nothing committed. The npz files hold transition tables and total several hundred MB: do not commit
  them as is. `*.png` is gitignored, the GIF is not.
- Not built: a dense readout of the CHMM belief, and move choice with a learned CHMM.
- Next worth trying: make the digit persist. Either give the model separate digit and position
  factors, or start from the hand-built structure and fine-tune it.
