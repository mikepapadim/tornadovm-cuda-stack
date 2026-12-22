#!/usr/bin/env bash
# Films the live page and makes everything in docs/: GIFs, videos, poster and social card.
#   tools/media.sh            films and encodes     tools/media.sh encode    encodes the last recording again
# Needs a running page (tools/up.sh 8080), Node 22+, google-chrome, ImageMagick and ffmpeg (or FFMPEG=...).
set -euo pipefail
cd "$(dirname "$0")/.."
port=${PORT:-8080} r=recordings
ff() { "${FFMPEG:-$([ -x work/tools/ffmpeg ] && echo work/tools/ffmpeg || echo ffmpeg)}" -hide_banner -loglevel error -y "$@"; }
if [ "${1:-}" != encode ]; then
  for film in ink galaxy map; do rm -rf "$r/$film"; node tools/record.mjs $film $r/$film "$port"; done
fi
mkdir -p docs
gif() { # film, width, frames a second, colours, name
  ff -framerate 30 -i "$r/$1/%05d.jpg" -vf "fps=$3,scale=$2:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=$4:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" -loop 0 "docs/$5.gif"
}
gif ink 640 12 96 ink &
gif galaxy 720 12 128 galaxy &
gif map 720 10 64 stack &
x264=(-c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p -movflags +faststart -r 30)
for film in ink galaxy map; do ff -framerate 30 -i "$r/$film/%05d.jpg" "${x264[@]}" "$r/$film.mp4" & done
wait
printf "file '%s.mp4'\n" ink galaxy map > $r/list.txt
ff -f concat -safe 0 -i $r/list.txt -c copy -movflags +faststart docs/stack.mp4 &
# Square for phones: the whole picture in the middle, the words above and below.
ff -f concat -safe 0 -i $r/list.txt -vf "scale=1080:-2:flags=lanczos,pad=1080:1080:0:(oh-ih)/2:black" "${x264[@]}" docs/stack-square.mp4 &
wait
last=$(ls $r/map/*.jpg | tail -100 | head -1)
convert "$last" docs/poster.png
convert "$last" -resize 1280x -gravity center -background black -extent 1280x640 docs/social-card.png
ls -la docs | awk 'NR>3 {printf "%7.2f MB  %s\n", $5 / 1e6, $9}'
