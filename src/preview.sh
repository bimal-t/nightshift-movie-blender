#!/bin/zsh
# preview.sh [shots...] : cheap FXRender preview of built shots (1434x600, the farm minimum height; 16 samples, every STEP-th frame),
# downloaded to renders/preview/s<N>/ and tiled into renders/preview/sheet_s<N>.png. Nothing renders locally.
#   STEP=12 src/preview.sh 2 5 8
set -e
cd "$(dirname "$0")/.."
FXR=${FXR:-$HOME/fxrender/fxr-macos-aarch64/fxr}
PY=.venv/bin/python
STEP=${STEP:-12}
typeset -A LEN; LEN=(1 96 2 96 3 72 4 96 5 96 6 96 7 120 8 72 9 96 10 120 11 72 12 96 13 120 14 96 15 96)
if (( $# )); then shots=($@); else shots=(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15); fi
typeset -A JOB
for s in $shots; do
  [[ -f build/shot$s.blend ]] || { echo "build/shot$s.blend missing"; continue }
  JOB[$s]=$($FXR render build/shot$s.blend --frame-start 1 --frame-end ${LEN[$s]} --frame-step $STEP \
            --resolution-x 1434 --resolution-y 600 --samples 16 --output-format png --blender 5.3 --quiet)
  echo "shot $s -> ${JOB[$s]}"
done
for s in ${(k)JOB}; do
  d=renders/preview/s$s; rm -rf $d; mkdir -p $d
  $FXR jobs wait ${JOB[$s]} --interval 20 --download $d --kind converted --name-template "s${s}_{frame:04}.{ext}" 2>&1 | tail -1
  $PY src/sheet.py renders/preview/sheet_s$s.png $d/*.png && echo "sheet renders/preview/sheet_s$s.png"
done
