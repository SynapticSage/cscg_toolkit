# Teaser: the clone graph learns the map of the room

`cscg-map-teaser.gif` (16.3 s, 800×450) is the animation at the top of the main README.

- **What it shows:** an agent walks a 6×8 room that uses only four colours. The
  model sees only the stream of colours and moves, never the room. Its 280
  untrained clones untangle into a graph laid out like the room, and the clone
  it decodes moves in step with the agent.
- **What is real:** every graph is a real training snapshot (EM at 1, 2, 4 … 256
  iterations, then Viterbi refinement), laid out with Kamada–Kawai. The only fit
  to the room is one rotation, reflection and scale, so the two can be compared.
  Frames between snapshots are interpolated.
- **What it does not claim:** the run is short (20,000 steps, 256 EM iterations),
  so the final graph uses 57 clones for 48 cells: 9 cells have two clones.

## Re-make

```bash
src/make.sh <path to cscg_toolkit> <scratch dir> <output dir>   # about 2 min; needs uv, ffmpeg, ImageMagick
```

`make.sh` trains with `python/chmm_actions.py`, the legacy Python implementation
from the paper's code ([vicariousinc/naturecomm_cscg](https://github.com/vicariousinc/naturecomm_cscg),
MIT). That folder is git-ignored here, so put a copy of `chmm_actions.py` in
`python/` first. Training is seeded (seed 42), so a re-run gives the same walk and graph.
