#!/usr/bin/env bash
# Re-make the CSCG teaser GIF. Needs uv and ffmpeg. About 1 min.
# usage: src/make.sh /path/to/folder/with/chmm_actions.py /path/to/scratch_dir /path/to/outputs
set -euo pipefail
SRC=$1; WORK=$2; OUT=$3; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK" "$OUT"
cp "$SRC/chmm_actions.py" "$WORK/"                  # copy; the source folder is never touched
export PYTHONDONTWRITEBYTECODE=1
uv run -q --python 3.12 --with numpy --with numba --with scipy --with tqdm --with networkx \
  python "$HERE/compute.py" "$WORK" "$WORK/states.json"
uv run -q --python 3.12 --with matplotlib --with numpy \
  python "$HERE/animate.py" "$WORK/states.json" "$WORK/master.mp4"
# Two-pass palette GIF: 800 px wide, 12 fps.
ffmpeg -hide_banner -loglevel error -y -i "$WORK/master.mp4" \
  -vf "scale='min(800,iw)':-2:flags=lanczos,fps=12,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 "$OUT/cscg-map-teaser.gif"
[ -s "$OUT/cscg-map-teaser.gif" ] || { echo "make.sh: no GIF written" >&2; exit 1; }
echo "wrote $OUT/cscg-map-teaser.gif"
