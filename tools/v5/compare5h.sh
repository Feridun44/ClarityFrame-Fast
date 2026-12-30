set -eu
ffmpeg -v error -n -i "$1" -i "$2" -filter_complex '[0:v][1:v]hstack[v]' -map '[v]' -map '0:a?' -c:a copy -c:v libx264 -threads 4 -crf 13 -preset veryfast -movflags +faststart V5G-V5H.mp4
ffmpeg -v error -n -i V5G-V5H.mp4 -vf 'trim=start_frame=285:end_frame=321,setpts=5*(PTS-STARTPTS),split[a][b];[a]crop=720:920:180:940[l];[b]crop=720:920:1260:940[r];[l][r]hstack,fps=30' -an -c:v libx264 -crf 13 -preset veryfast 310-V5G-V5H.mp4
