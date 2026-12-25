#!/usr/bin/env bash
# Re-make the CSCG teaser. Needs uv and ffmpeg (with libx264 + libvpx-vp9). ~2 min total.
# usage: src/make.sh /path/to/cscg_toolkit /path/to/scratch_dir /path/to/outputs
set -euo pipefail
REPO=$1; WORK=$2; OUT=$3; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK" "$OUT"
cp "$REPO/python/chmm_actions.py" "$WORK/"          # copy; the repo itself is never touched
PY="uv run -q --python 3.12 --with numpy --with scipy"
CSCG_SRC="$WORK" $PY --with numba --with tqdm python "$HERE/train.py" "$WORK/snapshots.npz"
rm -rf "$WORK/frames"
$PY --with networkx --with matplotlib python "$HERE/render.py" "$WORK/snapshots.npz" "$WORK/frames"
ffmpeg -v error -y -framerate 20 -i "$WORK/frames/f%04d.png" \
  -vf "fps=15,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  -loop 0 "$OUT/cscg-map-teaser.gif"
ffmpeg -v error -y -framerate 20 -i "$WORK/frames/f%04d.png" -c:v libx264 -pix_fmt yuv420p -crf 22 -preset slow -movflags +faststart "$OUT/cscg-map-teaser.mp4"
ffmpeg -v error -y -framerate 20 -i "$WORK/frames/f%04d.png" -c:v libvpx-vp9 -pix_fmt yuv420p -crf 34 -b:v 0 -row-mt 1 "$OUT/cscg-map-teaser.webm"
magick "$WORK/frames/$(ls "$WORK/frames" | tail -7 | head -1)" -quality 85 "$OUT/cscg-map-teaser-poster.jpg"
