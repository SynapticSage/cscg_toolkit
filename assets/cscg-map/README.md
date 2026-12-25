# Teaser: the clone graph learns the map of the room

`cscg-map-teaser.gif` (19 s, 800×448) is the animation in the main README's overview.

- **What it shows:** an agent walks a 6×8 room that uses only four colours, and
  the model sees only the stream of colours and moves, never the room.
  1. The input: the agent walks; beside it, the untrained graph of 120 clones.
  2. Training: the agent keeps walking while the graph untangles into one laid
     out like the room. A dot marks the clone the model, as trained so far,
     decodes for the agent's current step: early on it jumps around the tangle;
     later its trail follows the agent's.
  3. Use: on a new walk the model never trained on, the decoded clone moves in
     step with the agent.
- **What is real:** every graph is a real training snapshot (23 snapshots
  between EM iterations 0 and 200), and every dot is the model's real Viterbi
  decoding at that snapshot. Graphs are laid out from their links alone
  (Kamada–Kawai); the only fit to the room is one whole-picture rotation or
  mirror, which changes no link. Frames between snapshots are interpolated.
- **What it does not claim:**
  - EM does not learn step by step as the agent walks: each iteration passes
    over the whole 10,000-step walk. The walk shown is the start of that
    training walk.
  - The final graph uses 52 clones for 48 cells: 4 cells got two clones. On the
    new 40-step walk, all 40 steps decode to the right cell (the clip shows 27).

## Re-make

```bash
src/make.sh <folder with chmm_actions.py> <scratch dir> <output dir>   # about 1 min; needs uv and ffmpeg
```

`compute.py` trains with `chmm_actions.py`, the legacy Python implementation
from the paper's code ([vicariousinc/naturecomm_cscg](https://github.com/vicariousinc/naturecomm_cscg),
MIT), unchanged. Its folder, `python/`, is git-ignored here, so point `make.sh`
at your copy. `animate.py` draws the clip from the saved states and does no
training. Every random source is seeded, so a re-run gives the same frames.
