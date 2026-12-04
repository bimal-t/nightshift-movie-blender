#!/bin/zsh
# lookdev.sh : build the cat, render 8 look-dev stills on FXRender (never locally), download them, tile a contact sheet.
#
#   src/lookdev.sh            build + render + download + sheet  -> lookdev/cat_sheet.png
#   src/lookdev.sh peek       build + quick point-splat shape check (no rendering) -> lookdev/peek_cat.png
#
# Needs: Blender 5.3 (BLENDER=...), fxr 1.1+ logged in (FXR=...), .venv with requirements.txt.
set -e
cd "$(dirname "$0")/.."
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
FXR=${FXR:-$HOME/fxrender/fxr-macos-aarch64/fxr}
PY=.venv/bin/python
DENS=${DENS:-1.0}

$B -b --factory-startup -P src/cat.py -- $DENS 2>&1 | grep -E "Error|Traceback|OK|SAVED"
if [[ ${1:-} == peek ]]; then
  $B -b --factory-startup build/cat.blend -P src/peek.py -- lookdev/peek_cat.png 900 2>&1 | grep -E "Error|WROTE"
  exit 0
fi
$B -b --factory-startup -P src/lookdev.py 2>&1 | grep -E "Error|Traceback|SAVED"
$B -b --factory-startup build/lookdev_cat.blend -P src/check_blend.py 2>&1 | grep -A5 CHECK
job=$($FXR render build/lookdev_cat.blend --frame-start 1 --frame-end 8 --resolution-x 1600 --resolution-y 1200 \
      --samples 128 --output-format png --blender 5.3 --quiet)
echo "FXRender job $job"
rm -rf lookdev/farm.new && mkdir -p lookdev/farm.new
$FXR jobs wait $job --interval 20 --download lookdev/farm.new --kind converted --name-template "cat_{frame:02}.{ext}"
[[ -d lookdev/farm ]] && mv lookdev/farm lookdev/farm.old.$(date +%H%M%S)
mv lookdev/farm.new lookdev/farm
$PY src/sheet.py lookdev/cat_sheet.png lookdev/farm/cat_*.png
echo "wrote lookdev/cat_sheet.png"
