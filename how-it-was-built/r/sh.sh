#!/bin/bash
# sh.sh id t1,t2,... : contact sheet /tmp/w/o/id.jpg
cd /tmp/w/r; mkdir -p /tmp/w/o; rm -f /tmp/w/o/$1_*.jpg; node shot.js $1 $2; n=$(ls /tmp/w/o/$1_*.jpg|wc -l); c=${3:-5}; ffmpeg -v error -y -framerate 1 -i /tmp/w/o/$1_%02d.jpg -vf "scale=400:-1,tile=${c}x$(( (n+c-1)/c ))" -frames:v 1 /tmp/w/o/$1.jpg
