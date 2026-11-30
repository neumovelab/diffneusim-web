#!/bin/bash
# Encode the page's video loops and posters from the paper video's clean render plates (no burned-in text).
#
#   tools/encode_media.sh PLATES_DIR
#
# PLATES_DIR holds the plates as <name>.mkv or <name>.mov (1920x1080, 50 fps). Every loop is H.264 (High, yuv420p, bt709),
# 25 fps (every second frame, so motion stays even), muted, with faststart; each gets a JPEG poster of its first frame.
# Wide loops also get a 960x540 phone variant (<name>_sm.mp4).
set -euo pipefail
P="$1"
OUT="$(cd "$(dirname "$0")/.." && pwd)/media"
X264=(-c:v libx264 -preset slow -profile:v high -pix_fmt yuv420p -color_primaries bt709 -color_trc bt709 -colorspace bt709
      -g 50 -movflags +faststart -an)

src() { if [ -f "$P/$1.mkv" ]; then echo "$P/$1.mkv"; else echo "$P/$1.mov"; fi; }

# loop OUTNAME PLATE START DUR WIDTH CRF [SM]
loop() {
  local out="$OUT/$1" in; in="$(src "$2")"
  mkdir -p "$(dirname "$out")"
  local h=$(( $5 * 9 / 16 ))
  ffmpeg -v error -y -ss "$3" -t "$4" -i "$in" -vf "fps=25,scale=$5:$h:flags=lanczos" "${X264[@]}" -crf "$6" "$out.mp4"
  ffmpeg -v error -y -i "$out.mp4" -frames:v 1 -q:v 4 "$out.jpg"
  if [ "${7:-}" = sm ]; then
    ffmpeg -v error -y -ss "$3" -t "$4" -i "$in" -vf "fps=25,scale=960:540:flags=lanczos" "${X264[@]}" -crf "$(( $6 + 1 ))" "${out}_sm.mp4"
  fi
  printf '%-28s %6s KB\n' "$1.mp4" "$(( $(stat -f %z "$out.mp4") / 1024 ))"
}

loop body/body                   v7_fbmacro      0.0 11.0 1280 23
loop speed/worlds                v7_crowd        0.0 13.0 1600 27 sm
# oneclip starts at 6.0 s, once the two jump-in-place policies have left the frame (a cut at a keyframe, so the shipped
# files are a stream copy of the earlier 0-12.4 s encode)
loop imitation/oneclip           v7_oneclip      6.0  6.4 1600 23 sm
loop imitation/generalist        v7_gen          0.0 12.6 1600 23 sm
loop imitation/specialists       v7_spec2        0.0 10.6 1600 23 sm
loop predictive/speeds           v7_sweep        0.0  9.3 1600 23 sm
loop predictive/walk             v7_walk         0.0  5.6 1280 23
loop predictive/run              v7_run          0.0  4.0 1280 23
loop tendons/walk                v7_tendon_walk  0.0  7.6 1280 23
loop tendons/sprint              v7_sprint       0.0  7.4 1280 23
loop tendons/jump                web_jump2       0.0  3.0 1280 23    # Fig. 5c's run 2 of each arm, through apex and landing
loop transfer/ghost              v7_sim2sim2     0.0  7.0 1600 23 sm
loop g1/g1                       v7_g1mj         0.0 11.46 1280 23
