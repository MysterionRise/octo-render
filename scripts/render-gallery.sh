#!/usr/bin/env bash
# Regenerate every image under renders/ with the CPU software renderer.
#
# Each image comes from exactly one command below; the README gallery points
# here, so a render that cannot be reproduced from this file should not be
# committed. Run from anywhere:
#
#   scripts/render-gallery.sh
set -euo pipefail
cd "$(dirname "$0")/.."

cargo build --release --bin app
app=target/release/app

render() {
    echo "+ app $*"
    "$app" "$@" >/dev/null
}

# Remove the images this script owns, so nothing stale survives a rerun.
rm -f renders/*.png renders/debug/*/*.png

# Teapot, one tile per shading mode. Same camera, light and material, so the
# tiles differ only by mode.
render --shader wireframe --width 768 --height 768 --output renders/wireframe-teapot.png
render --shader flat --width 768 --height 768 --output renders/flat-teapot.png
render --shader gouraud --width 768 --height 768 --output renders/gouraud-teapot.png
render --shader normal-debug --width 768 --height 768 --output renders/normals-teapot.png
render --shader shadow --width 768 --height 768 \
    --output renders/shadow-teapot.png --debug-dir renders/debug/teapot-shadow
render --shader shadow --shadow-filter pcf --shadow-size 1024 --width 768 --height 768 \
    --output renders/shadow-pcf-teapot.png --debug-dir renders/debug/teapot-shadow-pcf
render --shader ssao --shadow-filter pcf --shadow-size 1024 --width 768 --height 768 \
    --output renders/ssao-teapot.png --debug-dir renders/debug/teapot-ssao

# Hero: 4:3 frame, PCF shadows and a Blinn-Phong highlight.
render --shader shadow --shadow-filter pcf --shadow-size 2048 \
    --specular 0.35 --shininess 48 --width 1024 --height 768 \
    --output renders/hero.png --debug-dir renders/debug/hero

# Near-plane clipping: the camera sits inside the body wall, so the near
# plane cuts the wall open and the inside of the teapot shows.
render --shader normal-debug --camera 0,0.4,0.7 --width 768 --height 768 \
    --output renders/frustum-clipped-teapot.png

# Textures.
render --model resources/textured-quad.obj --shader texture \
    --texture resources/checker.ppm --width 768 --height 768 \
    --output renders/textured-quad.png
render --model resources/textured-quad.obj --shader normal-map \
    --texture resources/checker.ppm --normal-map resources/bumps-normal.png \
    --texture-filter linear --light 1,1,0.6 --specular 0.4 --shininess 32 \
    --width 768 --height 768 --output renders/normal-map-quad.png

# Minification: a 2048-texel checker drawn about 220 px wide. Bilinear
# sampling aliases into moire; the mipmap filter picks a coarser level.
render --model resources/textured-quad.obj --shader texture \
    --texture resources/checker-fine.png --texture-filter linear --light 0,0,1 \
    --width 384 --height 384 --output renders/texture-linear-minified.png
render --model resources/textured-quad.obj --shader texture \
    --texture resources/checker-fine.png --texture-filter mipmap --light 0,0,1 \
    --width 384 --height 384 --output renders/texture-mipmap-minified.png

# OBJ + MTL material (Kd tint, Ka, Ks, Ns and map_Kd from material-quad.mtl).
render --model resources/material-quad.obj --shader texture --light 0,0,1 \
    --width 768 --height 768 --output renders/material-quad.png
render --model resources/material-quad.obj --shader texture --light 0,0,1 \
    --blend alpha --alpha 0.45 --width 768 --height 768 \
    --output renders/blend-alpha-quad.png

echo "gallery written to renders/"
