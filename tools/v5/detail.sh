set -e
ffmpeg -v error -n -i City-V5L-V5M.mp4 -i Road-V5L-V5M.mp4 -i Test-V5L-V5M.mp4 -filter_complex "
[0:v]trim=start_frame=46:end_frame=76,setpts=PTS-STARTPTS,split[a][b];[a]crop=480:320:560:1060[l];[b]crop=480:320:1640:1060[r];[l][r]hstack,scale=1440:480[x];
[1:v]trim=start_frame=69:end_frame=99,setpts=PTS-STARTPTS,split[c][d];[c]crop=800:160:140:1410[m];[d]crop=800:160:1220:1410[n];[m][n]hstack,scale=1440:144,pad=1440:480:0:168[y];
[2:v]trim=start_frame=49:end_frame=79,setpts=PTS-STARTPTS,split[e][f];[e]crop=720:480:180:1000[p];[f]crop=720:480:1260:1000[q];[p][q]hstack[z];
[x][y][z]concat=n=3:v=1:a=0,setpts=5*PTS,fps=30[out]" -map '[out]' -an -c:v libx264 -threads 4 -crf 12 -preset veryfast Detail-V5L-V5M.mp4
