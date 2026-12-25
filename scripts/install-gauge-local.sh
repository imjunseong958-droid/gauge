#!/usr/bin/env bash
# Install GAUGE's headless 4D engine binaries (`gauge`, `gauged`, `gauge-bridge`,
# `gauge-mcp`) to `~/.local/bin` (or `$GAUGE_LOCAL_BIN`).
# The native GPUI desktop studio lives in the standalone `imjunseong958-droid/grain`
# repository and discovers these binaries on `PATH` or `~/.gauge/bin/`.
# System libraries (FFmpeg) come from the host package manager.
set -euo pipefail

gauge_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$gauge_root"
dest="${GAUGE_LOCAL_BIN:-$HOME/.local/bin}"
mkdir -p "$dest"

mode="${1:-all}"

build_engine() {
    cargo build --release \
        -p gauge-cli --bin gauge \
        -p gauged --bin gauged \
        -p gauge-bridge --bin gauge-bridge \
        -p gauge-mcp --bin gauge-mcp
}

# Copy a file over whatever is at the destination, including an older
# install's symlink into the checkout (which cp would write through).
place() {
    rm -f "$2"
    cp -fL "$1" "$2"
    chmod 755 "$2"
}

install_engine() {
    for binary in gauge gauged gauge-bridge gauge-mcp; do
        place "$gauge_root/target/release/$binary" "$dest/$binary"
    done
}

case "$mode" in
    all|cli|engine)
        build_engine
        install_engine
        ;;
    *)
        echo "usage: $0 [all|engine|cli]" >&2
        exit 2
        ;;
esac

echo "installed GAUGE engine binaries to $dest:"
ls -la "$dest/gauge" "$dest/gauged" "$dest/gauge-bridge" "$dest/gauge-mcp"
