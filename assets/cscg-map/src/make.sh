#!/usr/bin/env bash
# Re-make the CSCG map animation (GIF and webm). Needs uv and ffmpeg. About 2.5 min.
# usage: src/make.sh /path/to/folder/with/chmm_actions.py /path/to/scratch_dir /path/to/outputs
set -euo pipefail
SRC=$1; WORK=$2; OUT=$3; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK" "$OUT"
cp "$SRC/chmm_actions.py" "$WORK/"                  # copy; the source folder is never touched
export PYTHONDONTWRITEBYTECODE=1
uv run -q --python 3.12 --with numpy --with numba --with scipy --with tqdm \
  python "$HERE/compute.py" "$WORK" "$WORK/states.npz"
uv run -q --python 3.12 --with numpy --with matplotlib --with networkx --with scipy \
  python "$HERE/animate.py" "$WORK/states.npz" "$WORK/master.mp4"
# webm: VP9, at most 1200 px wide.
ffmpeg -hide_banner -loglevel error -y -i "$WORK/master.mp4" -an \
  -vf "scale='min(1200,iw)':-2:flags=lanczos" -c:v libvpx-vp9 -crf 42 -b:v 0 -row-mt 1 "$OUT/cscg-map.webm"
# GIF: two-pass palette, 800 px wide, 12 fps.
ffmpeg -hide_banner -loglevel error -y -i "$WORK/master.mp4" \
  -vf "scale='min(800,iw)':-2:flags=lanczos,fps=12,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 "$OUT/cscg-map.gif"
for f in cscg-map.webm cscg-map.gif; do
  [ -s "$OUT/$f" ] || { echo "make.sh: no $f written" >&2; exit 1; }
done
echo "wrote $OUT/cscg-map.webm $OUT/cscg-map.gif"
