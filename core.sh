#!/usr/bin/env bash
# For horizontal, constant-rate, SDR BT.709 clips with square pixels and no rotation.
set -euo pipefail
src="${1:?input.mp4}"
out="${2:?output.mp4}"
strength="${3:-82}"
motion="${4:-0}"
grade="${5:-0}"
display=()
if [[ "${6:-}" == display ]]; then display=(display); fi
if [[ -e "$out" ]]; then
  echo "$out already exists" >&2
  exit 2
fi
tmp=$(mktemp -d)
# Write next to the target, then rename only after every stage succeeds.
partial="$(dirname "$out")/.$(basename "$out").$$.partial.mp4"
trap 'rm -f "$tmp/clarity" "$tmp/motion" "$tmp/grade" "$tmp/ref" "$partial"; rmdir "$tmp"' EXIT
cc -O3 -std=c11 -Wall -Wextra -Werror "$(dirname "$0")/clarity.c" -o "$tmp/clarity" -lm
probe() {
  ffprobe -v error -select_streams V:0 -show_entries "stream=$1" -of csv=p=0 "$src"
}
w=$(probe width)
h=$(probe height)
fps=$(probe avg_frame_rate)
# Raw frames lose their timestamps. Restore the video start relative to the earliest stream.
offset=$(ffprobe -v error -show_entries stream=start_time -of csv=p=0 "$src" |
  LC_ALL=C awk -v v="$(probe start_time)" 'BEGIN { m = v } $1 != "N/A" && $1 < m { m = $1 }
    END { printf "%.6f", (v == "N/A" ? 0 : v - m) }')
size=1920x1080
vf=setsar=1
if [[ "${6:-}" == reference ]]; then
  if [[ "$w" != 848 || "$h" != 480 ]]; then
    echo "reference requires 848x480" >&2
    exit 2
  fi
  if [[ ! -f "${CF_MODEL:-}" ]]; then
    echo "reference needs CF_MODEL, a file made by train-reference.sh" >&2
    exit 2
  fi
  size=1696x960
  vf='scale=1920:1088:flags=lanczos,crop=1920:1080,eq=contrast=1.055:brightness=0.009:saturation=1.045,setsar=1'
fi
if [[ "$motion" != 0 ]]; then
  cc -O3 -std=c11 -Wall -Wextra -Werror "$(dirname "$0")/motion.c" -o "$tmp/motion" -lm
fi
if [[ "$grade" != 0 ]]; then
  if [[ "$grade" != dusk || "$w" != 848 || "$h" != 480 ]]; then
    echo "dusk requires 848x480" >&2
    exit 2
  fi
  cc -O3 -std=c11 -Wall -Wextra -Werror "$(dirname "$0")/grade848.c" -o "$tmp/grade" -lm
fi
motion_stage() {
  if [[ "$motion" == 0 ]]; then cat; else "$tmp/motion" "$w" "$h" "$motion" "${CF_WINDOW:-7}"; fi
}
grade_stage() {
  if [[ "$grade" == 0 ]]; then cat; else "$tmp/grade" 0.9; fi
}
if [[ "$size" == 1696x960 ]]; then
  cc -O3 -std=c11 -Wall -Wextra -Werror "$(dirname "$0")/reference.c" -lm -o "$tmp/ref"
fi
upscale_stage() {
  if [[ "$size" == 1696x960 ]]; then
    [[ $(wc -c < "$CF_MODEL") -eq 3600 ]] || return 3
    cat "$CF_MODEL" - | "$tmp/ref" apply "$w" "$h" "${CF_DETAIL:-1}" clean
  else
    "$tmp/clarity" "$w" "$h" 1920 1080 "$strength" ${display[@]+"${display[@]}"}
  fi
}
ffmpeg -nostdin -v error -noautorotate -i "$src" -map 0:V:0 -pix_fmt yuv420p -f rawvideo - |
  motion_stage | grade_stage |
  upscale_stage |
  ffmpeg -n -v error -itsoffset "$offset" -f rawvideo -s "$size" -pix_fmt yuv420p -framerate "$fps" \
    -i - -i "$src" \
    -map 0:v -map '1:a:0?' -vf "$vf" -c:v libx264 -preset fast -crf "${CF_CRF:-14}" \
    -color_primaries bt709 -colorspace bt709 -color_trc bt709 -c:a copy -movflags +faststart "$partial"
# ln fails if another run created the target meanwhile; mv -n would report success.
# Disks without hard links (exFAT) fall back to mv -n, then check that it moved.
if ! ln "$partial" "$out" 2>/dev/null; then
  if [[ -e "$out" ]]; then
    echo "$out already exists" >&2
    exit 2
  fi
  mv -n "$partial" "$out"
  if [[ -e "$partial" ]]; then
    echo "could not move output to $out" >&2
    exit 2
  fi
fi
