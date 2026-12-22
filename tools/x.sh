#!/usr/bin/env bash
# One short clip of all three scenes for social media, from the films that tools/media.sh made: recordings/x/x.mp4 and two GIFs.
set -euo pipefail
cd "$(dirname "$0")/../recordings"; mkdir -p x
ff() { "${FFMPEG:-$([ -x ../work/tools/ffmpeg ] && echo ../work/tools/ffmpeg || echo ffmpeg)}" -hide_banner -loglevel error -y "$@"; }
map=${MAP:-0:2.45}   # the part of the stack film before the code opens
n=fps=30,format=yuv420p,settb=1/30
ff -i ink.mp4 -i galaxy.mp4 -i map.mp4 -filter_complex "
[0:v]trim=0:5.4,setpts=(PTS-STARTPTS)/1.15,$n[a];
[1:v]trim=2.2:8,setpts=(PTS-STARTPTS)/1.45,$n[b];
[2:v]trim=$map,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=1.5,$n[c];
[a][b]xfade=transition=fade:duration=0.3:offset=4.3[ab];[ab][c]xfade=transition=fade:duration=0.3:offset=7.9[o]" \
  -map "[o]" -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -movflags +faststart x/x.mp4
gif() { ff -i x/x.mp4 -vf "fps=$2,scale=$1:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=$3:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" "x/$4.gif"; }
gif 640 12 96 x & gif 520 10 64 x-small & wait
ls -la x
