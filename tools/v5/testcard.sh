set -e
font=${FONT:?Set FONT to DejaVuSans-Bold.ttf}
ffmpeg -v error -n -f lavfi -i color=0x122139:s=1080x1920:r=30:d=4 -vf "drawtext=fontfile=$font:text='METRO 47':fontsize=94:x=260+180*sin(2.8*t):y=550:fontcolor=white,drawtext=fontfile=$font:text='90816253':fontsize=78:x=300+210*sin(3.6*t):y=850:fontcolor=0xf8c457,drawtext=fontfile=$font:text='BLOK 603':fontsize=54:x=365+290*sin(2.7*t):y=1140:fontcolor=white,drawtext=fontfile=$font:text='57290418':fontsize=38:x=400+300*sin(2*t):y=1370:fontcolor=white" -c:v libx264 -preset veryfast -crf 9 TestRef.mp4
ffmpeg -v error -n -i TestRef.mp4 -vf 'avgblur=sizeX=11:sizeY=3,scale=360:640:flags=area' -c:v libx264 -crf 23 TestLow.mp4
