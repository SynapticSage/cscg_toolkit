# Animation: the clone graph learns the map of the room

`cscg-map.gif` (20.4 s, 800×448, 12 fps, 5.1 MB) is the animation in the main
README's overview. `cscg-map.webm` (1200×672, 0.7 MB) is the same clip at full
size, for web pages; GitHub READMEs show GIFs but not `<video>`.

- **What it shows:** an agent walks a 6×8 room tiled with only four colours
  (George et al. 2021, Fig. 2), and the model sees only the stream of colours
  and moves, never the room.
  1. *What it gets* (0–2.4 s): the walk, the strip of colours and moves the
     model receives, and the untrained model: a disc of the 279 clones its
     decoding uses (of 280, 70 per colour), with no links.
  2. *Learning* (2.4–13.4 s): the walk keeps going while the graph passes
     through 19 of the 21 saved EM snapshots (iterations 0 to 306). Clones
     die out (279 → 48), links appear by iteration 10, a tangle forms, then a rough
     grid with doubled nodes (iterations 32–128), then a clean grid. A ring
     marks the clone the model, as trained so far, decodes for the step on
     screen.
  3. *Use* (13.4–18.4 s): on a new walk the model never trained on (seed 7),
     the ring moves in step with the agent: the right place on 400 of 400
     steps.
- **What is real:** the settings are the paper's and `intro.py`'s (10,000-step
  walk, seed 42, 70 clones per colour, pseudocount 2e-3), and EM stops by the
  package's own rule (log-likelihood stops improving), which fired at iteration
  306, with 48 clones for 48 cells. Nodes are the clones the snapshot model's
  Viterbi decoding uses; links are its learned transition counts above a
  threshold; the ring is its decoding. One run, one seed.
- **What is display only:** the layout (Kamada–Kawai on the links alone,
  warm-started and aligned snapshot to snapshot, then one whole-picture
  rotation or mirror so it faces like the room) and the positions between
  snapshots, which are interpolated.
- **What it does not claim:**
  - EM does not learn step by step as the agent walks: each iteration passes
    over the whole 10,000-step walk. The walk shown is the start of it.
  - The ring is an offline decoding (Viterbi over the whole walk), so its
    reading at a step also uses later steps; it is not a live, causal estimate.

## Re-make

```bash
src/make.sh <folder with chmm_actions.py> <scratch dir> <output dir>   # about 1.5 min; needs uv and ffmpeg
```

`compute.py` trains with `chmm_actions.py`, the legacy Python implementation
from the paper's code ([vicariousinc/naturecomm_cscg](https://github.com/vicariousinc/naturecomm_cscg),
MIT), unchanged, and saves the snapshots. Its folder, `python/`, is git-ignored
here, so point `make.sh` at your copy. `animate.py` draws the clip from the saved
snapshots and does no training (`animate.py <states.npz> - --frame <s> <out.png>`
saves one frame, for quick checks). Every random source is seeded, so a re-run
gives the same graphs and decodings; text weight can differ with the installed
fonts and matplotlib version.
