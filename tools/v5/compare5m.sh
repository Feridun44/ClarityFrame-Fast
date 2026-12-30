set -e
for f in Test City Road; do
ffmpeg -v error -n -i ${f}L.mp4 -i ${f}M.mp4 -filter_complex '[0:v][1:v]hstack[v]' -map '[v]' -map '0:a?' -c:a copy -c:v libx264 -threads 3 -crf 13 -preset veryfast -movflags +faststart "$f-V5L-V5M.mp4"
done
