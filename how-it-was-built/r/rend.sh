#!/bin/bash
# rend.sh id : full silent video ../v/id_s.mp4
cd /tmp/w/r; rm -f ../v/$1_[0-9].mp4
for k in 0 1 2 3; do node ren.js $1 $(python3 -c "print($k/4)") $(python3 -c "print(($k+1)/4)") ../v/$1_$k.mp4 & done; wait
for k in 0 1 2 3; do echo "file '$1_$k.mp4'"; done > ../v/$1.txt; ffmpeg -v error -y -f concat -i ../v/$1.txt -c copy ../v/$1_s.mp4; echo DONE $1 $(ffprobe -v error -show_entries format=duration -of csv=p=0 ../v/$1_s.mp4)
