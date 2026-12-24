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
tmp=$(mktemp -d)
trap 'rm -f "$tmp/clarity" "$tmp/motion" "$tmp/grade" "$tmp/ref"; rmdir "$tmp"' EXIT
cc -O3 -std=c11 -Wall -Wextra -Werror "$(dirname "$0")/clarity.c" -o "$tmp/clarity" -lm
probe() {
  ffprobe -v error -select_streams V:0 -show_entries "stream=$1" -of csv=p=0 "$src"
}
w=$(probe width)
h=$(probe height)
fps=$(probe avg_frame_rate)
size=1920x1080
vf=setsar=1
if [[ "${6:-}" == reference ]]; then
  if [[ "$w" != 848 || "$h" != 480 ]]; then
    echo "reference requires 848x480" >&2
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
    model="${CF_MODEL:-$(dirname "$0")/models/detail.bin}"
    [[ $(wc -c < "$model") -eq 3600 ]] || return 3
    cat "$model" - | "$tmp/ref" apply "$w" "$h" "${CF_DETAIL:-1}" clean
  else
    "$tmp/clarity" "$w" "$h" 1920 1080 "$strength" ${display[@]+"${display[@]}"}
  fi
}
ffmpeg -nostdin -v error -noautorotate -i "$src" -map 0:V:0 -pix_fmt yuv420p -f rawvideo - |
  motion_stage | grade_stage |
  upscale_stage |
  ffmpeg -n -v error -f rawvideo -s "$size" -pix_fmt yuv420p -framerate "$fps" -i - -i "$src" \
    -map 0:v -map '1:a:0?' -vf "$vf" -c:v libx264 -preset fast -crf "${CF_CRF:-14}" \
    -color_primaries bt709 -colorspace bt709 -color_trc bt709 -c:a copy -movflags +faststart "$out"
