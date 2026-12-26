#!/bin/bash
# mux.sh id name
D=/mnt/project-files/reels/how-it-was-built-27dec
ffmpeg -v error -y -i /tmp/w/v/$1_s.mp4 -i /tmp/w/a/$1.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -ar 48000 -movflags +faststart /tmp/w/o/$2.mp4 && cp /tmp/w/o/$2.mp4 $D/
echo $2 $(ffprobe -v error -show_entries stream=codec_name,width,height,pix_fmt,duration,bit_rate -of csv=p=0 /tmp/w/o/$2.mp4 | tr '\n' ' ') $(ffmpeg -i /tmp/w/o/$2.mp4 -af ebur128=peak=true -vn -f null - 2>&1 | grep -E "^ +(I|Peak):" | tr -d '\n')
