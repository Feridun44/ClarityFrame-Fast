set -eu
for f in Sahil Koy Alp; do
ffmpeg -v error -n -i "${f}H.mp4" -i "${f}I.mp4" -filter_complex '[0:v][1:v]hstack[v]' -map '[v]' -map '0:a?' -c:a copy -c:v libx264 -threads 4 -crf 13 -preset veryfast -movflags +faststart "$f-V5H-V5I.mp4"
done
ffmpeg -v error -n -i Alp-V5H-V5I.mp4 -vf 'trim=start_frame=285:end_frame=321,setpts=5*(PTS-STARTPTS),split[a][b];[a]crop=720:920:180:940[l];[b]crop=720:920:1260:940[r];[l][r]hstack,fps=30' -an -c:v libx264 -crf 13 -preset veryfast 310-V5H-V5I.mp4
