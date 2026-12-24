#!/usr/bin/env bash
# Input: one or more clean images. Each is scaled and center-cropped to 640x384.
set -euo pipefail
dest="${1:?output.bin image.png ...}"
shift
[[ "$#" -gt 0 && ! -e "$dest" ]] || { echo "Provide images and a fresh output path" >&2; exit 2; }
tmp=$(mktemp -d)
trap 'rm -f "$tmp/ref" "$tmp/hr" "$tmp/lr" "$tmp/model"; rmdir "$tmp"' EXIT
cc -std=c11 -O3 -Wall -Wextra -Werror "$(dirname "$0")/reference.c" -lm -o "$tmp/ref"
pairs() {
  for file in "$@"; do
    ffmpeg -nostdin -v error -i "$file" -vf 'scale=640:384:force_original_aspect_ratio=increase:out_color_matrix=bt709,crop=640:384,format=yuv444p,extractplanes=y' -frames:v 1 -pix_fmt gray -f rawvideo -y "$tmp/hr"
    for blur in 0.7 1.25 1.75; do
      ffmpeg -nostdin -v error -f rawvideo -s 640x384 -pix_fmt gray -i "$tmp/hr" -vf "gblur=sigma=$blur:steps=3,scale=320:192:flags=area" -f rawvideo -y "$tmp/lr"
      cat "$tmp/lr" "$tmp/hr"
    done
  done
}
pairs "$@" | "$tmp/ref" train 320 192 > "$tmp/model"
cp -n "$tmp/model" "$dest"
