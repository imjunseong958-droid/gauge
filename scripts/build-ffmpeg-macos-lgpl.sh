#!/usr/bin/env bash
# Build a shared LGPL version 3 FFmpeg for macOS packaging, using only macOS's own
# frameworks (VideoToolbox, AudioToolbox) and audited non-GPL Homebrew codec libraries.
#
# Installed into the prefix given as $1, with bin/{ffmpeg,ffprobe}, lib/libav*.dylib,
# lib/pkgconfig, and LICENSE.txt (COPYING.LGPLv3). Reuses an existing prefix when its
# marker matches the requested FFmpeg commit and script.
#
#   scripts/build-ffmpeg-macos-lgpl.sh path/to/prefix
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 path/to/prefix" >&2; exit 2; }
prefix="$1"
commit="${FFMPEG_COMMIT:-2a571b606854520cf89804d8030c8b328e621689}"
script_hash="$(shasum -a 256 "$0" | awk '{print $1}')"
marker="$prefix/.gauge-ffmpeg-lgpl-stamp"
want_stamp="$commit:$script_hash:$(uname -m):$prefix"

if [ -x "$prefix/bin/ffmpeg" ] && [ -f "$marker" ] && [ "$(cat "$marker")" = "$want_stamp" ]; then
    echo "Using cached LGPL FFmpeg at $prefix ($commit)"
    exit 0
fi

for tool in pkg-config curl make clang brew; do
    command -v "$tool" > /dev/null || { echo "$tool is needed" >&2; exit 1; }
done

# Scope compiler and pkg-config search paths strictly to our audited BSD/LGPL Homebrew
# codec formulae so FFmpeg cannot opportunistically link unrelated GPL runner packages.
brew_formulas=(dav1d kvazaar lame libvpx openh264 opus svt-av1)
pkg_paths=""
extra_cflags=""
extra_ldflags=""
for formula in "${brew_formulas[@]}"; do
    formula_prefix="$(brew --prefix "$formula")"
    [ -d "$formula_prefix" ] || { echo "Homebrew formula $formula is not installed" >&2; exit 1; }
    pkg_paths="${pkg_paths:+$pkg_paths:}$formula_prefix/lib/pkgconfig"
    extra_cflags="${extra_cflags:+$extra_cflags }-I$formula_prefix/include"
    extra_ldflags="${extra_ldflags:+$extra_ldflags }-L$formula_prefix/lib"
done
export PKG_CONFIG_PATH="$pkg_paths"

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT

tarball="$work/ffmpeg-$commit.tar.gz"
curl -fsSL --retry 8 --retry-all-errors --retry-delay 15 -o "$tarball" \
    "https://github.com/FFmpeg/FFmpeg/archive/$commit.tar.gz"
tar -xzf "$tarball" -C "$work"
src="$work/FFmpeg-$commit"

rm -rf "$prefix"
mkdir -p "$prefix"

configure_args=(
    "--prefix=$prefix"
    --enable-shared
    --disable-static
    --enable-pthreads
    --enable-version3
    --disable-gpl
    --disable-nonfree
    --disable-debug
    --disable-doc
    --disable-ffplay
    --disable-libxcb
    --disable-xlib
    --disable-sdl2
    --disable-lzma
    --disable-vulkan
    --disable-opencl
    --enable-videotoolbox
    --enable-audiotoolbox
    --enable-libdav1d
    --enable-libmp3lame
    --enable-libopus
    --enable-libvpx
    --enable-libopenh264
    --enable-libkvazaar
    --enable-libsvtav1
    "--extra-cflags=$extra_cflags"
    "--extra-ldflags=$extra_ldflags"
)
if [ "$(uname -m)" = "arm64" ]; then
    configure_args+=(--enable-neon)
fi

(
    cd "$src"
    ./configure "${configure_args[@]}"
    make -j"$(sysctl -n hw.ncpu)"
    make install
)

cp "$src/COPYING.LGPLv3" "$prefix/LICENSE.txt"
mkdir -p "$prefix/share/doc/ffmpeg"
cp "$src/COPYING.LGPLv3" "$prefix/share/doc/ffmpeg/COPYING.LGPLv3"
cp "$src/COPYING.GPLv3" "$prefix/share/doc/ffmpeg/COPYING.GPLv3"

buildconf="$("$prefix/bin/ffmpeg" -hide_banner -buildconf)"
if grep -q -- --enable-nonfree <<< "$buildconf"; then
    echo "Built FFmpeg is nonfree" >&2
    exit 1
fi
if grep -q -- --enable-gpl <<< "$buildconf"; then
    echo "Built FFmpeg has --enable-gpl, expected LGPL only" >&2
    exit 1
fi
if ! grep -q -- --enable-version3 <<< "$buildconf"; then
    echo "Built FFmpeg is missing --enable-version3" >&2
    exit 1
fi

printf '%s\n' "$want_stamp" > "$marker"
echo "Built LGPLv3 FFmpeg $commit into $prefix"
