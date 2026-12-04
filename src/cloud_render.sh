#!/bin/zsh
# Night Shift: build the shots on this Mac, render them on FXRender, download, finish, encode.
# Nothing is rendered locally.
#
#   src/cloud_render.sh build     build the cat + build/shot1..15.blend and check they are self-contained
#   src/cloud_render.sh plan      upload + estimate, print the cost, submit nothing
#   src/cloud_render.sh submit    submit the jobs in fxr-batch.toml (safe to re-run: never submits a shot twice)
#   src/cloud_render.sh status    where each shot stands
#   src/cloud_render.sh fetch     wait for the jobs, download EXRs to renders/final, check every frame is there
#   src/cloud_render.sh finish    grade + QC the frames, make the soundtrack if there is one, encode output/Night_Shift.mp4
#   src/cloud_render.sh all       build + submit + fetch + finish
#
# Needs fxr 1.1+ with `fxr login` done once. Override the binary with FXR=/path/to/fxr, Blender with BLENDER=...
# YES=1   submit even when the estimate is more than your remaining render time
# RETRY=1 resubmit shots that ended failed or cancelled
set -euo pipefail
cd "$(dirname $0)/.."

FXR=${FXR:-$(command -v fxr || echo ~/fxrender/fxr-macos-aarch64/fxr)}
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
MANIFEST=fxr-batch.toml
FRAMES=renders/final
PY=.venv/bin/python
SHOTS=(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
typeset -A LEN; LEN=(1 96 2 96 3 72 4 96 5 96 6 96 7 120 8 72 9 96 10 120 11 72 12 96 13 120 14 96 15 96)     # keep in step with src/film.py

need_fxr() {
  [[ -x $FXR ]] || { echo "fxr not found: set FXR=/path/to/fxr"; exit 1 }
  $FXR batch --help >/dev/null 2>&1 || { echo "this fxr has no 'batch' command: need fxr 1.1 or newer"; exit 1 }
}
in_manifest() { grep -q "^name *= *\"$1\"" $MANIFEST }

submit_args=()
[[ ${YES:-0} == 1 ]] && submit_args+=(--yes)
[[ ${RETRY:-0} == 1 ]] && submit_args+=(--retry-failed)

case ${1:-} in
  build)
    [[ -x $B ]] || { echo "Blender not found at $B: set BLENDER=/path/to/Blender"; exit 1 }
    mkdir -p build
    echo "== cat (full fur)"
    $B -b --factory-startup -P src/cat.py 2>&1 | grep -E "OK|SAVED|rror|Trace|File"
    [[ -f build/cat.blend ]] || { echo "cat build failed"; exit 1 }
    for s in $SHOTS; do
      echo "== shot $s"
      $B -b --factory-startup -P src/film.py -- $s 2>&1 | grep -E "SAVED|built|rror|Trace|File|line "
      [[ -f build/shot$s.blend ]] || { echo "shot $s build failed"; exit 1 }
      $B -b --factory-startup build/shot$s.blend --python-exit-code 1 -P src/check_blend.py 2>&1 | grep -E "CHECK|^   " || { echo "shot $s is not self-contained"; exit 1 }
    done
    ls -lh build/shot*.blend
    ;;
  plan)
    need_fxr
    $FXR whoami
    $FXR batch submit $MANIFEST --dry-run
    ;;
  submit)
    need_fxr
    $FXR whoami
    for s in $SHOTS; do
      in_manifest $s || continue
      [[ -f build/shot$s.blend ]] || { echo "build/shot$s.blend is missing: run src/cloud_render.sh build"; exit 1 }
    done
    $FXR batch submit $MANIFEST $submit_args
    ;;
  status)
    need_fxr
    $FXR batch status $MANIFEST
    ;;
  fetch)
    need_fxr
    mkdir -p $FRAMES
    $FXR batch wait $MANIFEST --interval 30 --download $FRAMES
    bad=0
    for s in $SHOTS; do
      in_manifest $s || continue
      n=$(ls $FRAMES/s${s}_*.exr 2>/dev/null | wc -l | tr -d ' ')
      if [[ $n -ne ${LEN[$s]} ]]; then echo "shot $s: $n of ${LEN[$s]} frames"; bad=1; fi
    done
    [[ $bad == 0 ]] || { echo "some shots are incomplete: check 'status', then RETRY=1 $0 submit"; exit 1 }
    echo "all frames present in $FRAMES"
    ;;
  finish)
    [[ -x $PY ]] || { echo "no .venv: python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt"; exit 1 }
    $PY src/final.py $FRAMES renders/graded
    $PY src/qc.py
    if [[ -f audio/score.py && -d audio/samples ]]; then
      (cd audio && ../$PY score.py)
    fi
    mkdir -p output
    vf=(-vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -c:v libx264 -preset veryslow -crf 13 -tune grain
        -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -movflags +faststart)
    if [[ -f audio/mix.wav ]]; then
      ffmpeg -y -loglevel error -framerate 24 -i renders/graded/f_%04d.png -i audio/mix.wav $vf -c:a aac -b:a 320k -shortest output/Night_Shift.mp4
    else
      echo "no audio/mix.wav: encoding picture only"
      ffmpeg -y -loglevel error -framerate 24 -i renders/graded/f_%04d.png $vf output/Night_Shift.mp4
    fi
    echo "wrote output/Night_Shift.mp4 ($(ffprobe -v error -show_entries format=duration -of csv=p=0 output/Night_Shift.mp4) s)"
    ;;
  all)
    $0 build && $0 submit && $0 fetch && $0 finish
    ;;
  *)
    sed -n '2,15p' $0 | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
