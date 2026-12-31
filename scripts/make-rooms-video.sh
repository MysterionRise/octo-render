#!/usr/bin/env bash
# Film a walk through all seven painted rooms, in one take, with octo-app:
#
#   renders/rooms/painted-rooms.mp4   1280x720, 30 fps, about 54 seconds
#   renders/rooms/painted-rooms.gif   the lounge in eight painters' styles, looping
#
#   scripts/make-rooms-video.sh [FULL_SIZE.mp4]
#
# With FULL_SIZE.mp4, the film is also saved there at 1920x1080.
#
# The rooms have to be exported and painted first, because they are not in the
# repository: see tools/painted-room/README.md. Needs a GPU, and ffmpeg with
# libx264. Takes about two minutes on an M1 Max.
set -euo pipefail

full=${1:-}
if [[ -n "$full" && "$full" != /* ]]; then full="$PWD/$full"; fi
cd "$(dirname "$0")/.."

fail() {
    echo "make-rooms-video: $*" >&2
    exit 1
}

command -v ffmpeg >/dev/null || fail "ffmpeg is required (with libx264)"
for room in glasshouse lounge printshop rooftop quay station abbey; do
    [[ -d "rooms/$room/styles" ]] || fail "rooms/$room is not painted yet"
done

# On the number keys, and so in "style:N" below, in this order.
styles=monet,turner,cubist,cubist-bold,matisse,modigliani,starry,arles

# Points on the floor in Blender's metres, and clicks in pixels of the picture.
route=(
    # Glasshouse: a snowy morning. Out by the door in front.
    wait:0.8 click:1135,985
    # Lounge: once across the room, through all eight styles.
    -2.35,-1.77 style:2 -1.66,-1.11 style:3 -0.83,-0.51 style:4
    -0.11,0.17 style:5 0.27,0.93 style:6 0.58,1.82 style:7 1.46,2.38 style:8
    click:1482,600
    # Print shop: night. Up the ladder.
    style:4 click:1331,475
    # Rooftop: rain. Down the fire escape.
    style:5 click:1150,660 click:1295,809
    # Harbour quay: dusk.
    style:8 click:1275,922
    # Station: the fog lifts.
    style:2 click:640,500 wait:0.5 style:8 light click:760,560 click:404,375
    # The quay again: a rainy night. Onto the fishing boat.
    style:7 light light click:571,464
    # Drowned abbey: from the morning light to candlelight.
    style:5 click:1130,790 style:7 light light click:840,740 wait:3
)

work=target/rooms-video
mkdir -p "$work" renders/rooms
cargo build --release -p octo-app
target/release/octo-app --room rooms/glasshouse --relight --styles "$styles" \
    --at -0.17,-1.93 --route "${route[*]}" --film - |
    ffmpeg -v error -y -f rawvideo -pix_fmt rgba -s 1920x1080 -r 30 -i - \
        -c:v libx264 -preset veryfast -crf 14 -pix_fmt yuv420p "$work/take.mp4"

seconds=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$work/take.mp4")
fades="fade=in:0:9,fade=out:st=$(awk "BEGIN { print $seconds - 0.9 }"):d=0.9"
encode=(-c:v libx264 -preset slow -pix_fmt yuv420p -movflags +faststart)
ffmpeg -v error -y -i "$work/take.mp4" -vf "$fades,scale=1280:720:flags=lanczos" \
    "${encode[@]}" -crf 27 renders/rooms/painted-rooms.mp4
if [[ -n "$full" ]]; then
    ffmpeg -v error -y -i "$work/take.mp4" -vf "$fades" "${encode[@]}" -crf 21 "$full"
fi

# From when the figure is in the lounge until it leaves.
gif="crop=1360:1060:280:10,fps=15,scale=800:-1:flags=lanczos,split[a][b]"
gif+=";[a]palettegen=max_colors=200:stats_mode=diff[p]"
gif+=";[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
ffmpeg -v error -y -ss 4.35 -t 5.9 -i "$work/take.mp4" -vf "$gif" -loop 0 \
    renders/rooms/painted-rooms.gif

ls -lh renders/rooms/painted-rooms.*
