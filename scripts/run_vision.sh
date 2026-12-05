#!/usr/bin/env bash
set -euo pipefail
: "${GAME_EXE:=Casualties Unknown/CasualtiesUnknown.exe}"
: "${GAME_WINDOW:=^CasualtiesUnknown$}"
game_root="$(realpath private/game)"
game_exe="$(realpath "$game_root/$GAME_EXE")"
[[ "$game_exe" == "$game_root/"* && -f "$game_exe" ]]
mkdir -p runs/vision
wine_log="$(realpath runs/vision)/wine.log"
cleanup() {
  timeout 10 wineserver -k || true
  kill "$xvfb_pid" 2>/dev/null || true
}
export DISPLAY=:99 WINEARCH=win64 WINEPREFIX="$(realpath private)/wine"
export LIBGL_ALWAYS_SOFTWARE=1 MESA_LOADER_DRIVER_OVERRIDE=llvmpipe
export LP_NUM_THREADS=2 WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml="
Xvfb "$DISPLAY" -screen 0 1024x768x24 -nolisten tcp > runs/vision/xvfb.log 2>&1 &
xvfb_pid=$!
trap cleanup EXIT
for attempt in {1..30}; do
  if xdpyinfo >/dev/null 2>&1; then break; fi
  sleep 1
done
xdpyinfo >/dev/null
file "$game_exe" > runs/vision/executable.txt
(cd "$(dirname "$game_exe")" && wine "$game_exe" -screen-fullscreen 1 -screen-width 1024 -screen-height 768) > "$wine_log" 2>&1 &
windows="$(timeout 150 xdotool search --sync --onlyvisible --name "$GAME_WINDOW")"
window="${windows%%$'\n'*}"
xdotool windowmove "$window" 0 0 windowfocus --sync "$window"
ffmpeg -nostdin -hide_banner -loglevel error -f x11grab -video_size 1024x768 -i "$DISPLAY" -frames:v 1 -update 1 runs/vision/launch.png
if [[ "${1:-}" == "calibrate" ]]; then
  sleep 18
  ffmpeg -nostdin -hide_banner -loglevel error -f x11grab -video_size 1024x768 -i "$DISPLAY" -frames:v 1 -update 1 runs/vision/settled.png
  exit 0
fi
: "${MODEL:=cnn}" "${TRAIN_STEPS:=1024}" "${TRAIN_SECONDS:=300}" "${RECORD_SECONDS:=300}"
profile=private/profile/vision.json
cli=(.venv/bin/python -m cuneural.cli)
"${cli[@]}" preflight --config "$profile" --out runs/vision --model "$MODEL"
resume=()
if [[ -f runs/resume/latest.zip ]]; then resume=(--checkpoint runs/resume/latest.zip); fi
"${cli[@]}" train --config "$profile" --out runs/vision --model "$MODEL" --steps "$TRAIN_STEPS" --seconds "$TRAIN_SECONDS" --save-every 128 "${resume[@]}"
"${cli[@]}" record --config "$profile" --out runs/vision --model "$MODEL" --checkpoint runs/vision/latest.zip --seconds "$RECORD_SECONDS"
timeout 10 wineserver -k || true
ffmpeg -nostdin -hide_banner -loglevel error -i runs/vision/capture.avi -c:v libx264 -preset fast -pix_fmt yuv420p runs/vision/play.mp4
.venv/bin/python scripts/verify_replay.py runs/vision "$RECORD_SECONDS"
ffmpeg -nostdin -hide_banner -loglevel error -i runs/vision/play.mp4 -vf 'setpts=0.1*PTS' -r 15 -pix_fmt yuv420p runs/vision/timelapse.mp4
rm runs/vision/capture.avi
.venv/bin/python scripts/event_clips.py runs/vision
