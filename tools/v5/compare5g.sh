set -eu
ffmpeg -v error -n -i "$1" -i "$2" -filter_complex '[0:v][1:v]hstack[v]' -map '[v]' -map '0:a?' -c:a copy -c:v libx264 -threads 4 -crf 13 -preset veryfast -movflags +faststart V5F-V5G.mp4
ffmpeg -v error -n -i V5F-V5G.mp4 -vf 'trim=start_frame=114:end_frame=201,setpts=3*(PTS-STARTPTS),split[a][b];[a]crop=720:920:180:980[l];[b]crop=720:920:1260:980[r];[l][r]hstack,fps=30' -an -c:v libx264 -crf 13 -preset veryfast Tren-V5F-V5G.mp4
