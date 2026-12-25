#!/usr/bin/env bash
# Install Gauge's command-line tools (gauge, gauged, gauge-mcp) to ~/.local/bin,
# and the editor: on macOS as an app, ~/Applications/GAUGE.app,
# which carries gauged beside it; elsewhere as ~/.local/bin/gauge-editor, with
# its fonts' licences in ~/.local/lib/gauge. The editor is one Rust binary
# (apps/gauge-editor, drawn with GPUI), so the install does not refer back to
# this checkout, and cleaning or moving it is safe.
# System libraries (FFmpeg) still come from their package manager.
# Everything is built optimized: the editor's live preview and its exports
# draw frames in gauge-bridge, which it links, and it draws every frame of its
# motion.
set -euo pipefail

gauge_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$gauge_root"
dest="${GAUGE_LOCAL_BIN:-$HOME/.local/bin}"
lib_dir="${GAUGE_LOCAL_LIB:-$(dirname "$dest")/lib/gauge}"
apps_dir="${GAUGE_LOCAL_APPS:-$HOME/Applications}"
mkdir -p "$dest"

mode="${1:-all}"

build_cli() {
    cargo build --release \
        -p gauge-cli --bin gauge \
        -p gauged --bin gauged \
        -p gauge-mcp --bin gauge-mcp
}

build_editor() {
    cargo build --release -p gauge-editor --bin gauge-editor
}

build_all() {
    cargo build --release \
        -p gauge-editor --bin gauge-editor \
        -p gauge-cli --bin gauge \
        -p gauged --bin gauged \
        -p gauge-mcp --bin gauge-mcp
}

# Copy a file over whatever is at the destination, including an older
# install's symlink into the checkout (which cp would write through).
place() {
    rm -f "$2"
    cp -fL "$1" "$2"
    chmod 755 "$2"
}

install_cli() {
    for binary in gauge gauged gauge-mcp; do
        place "$gauge_root/target/release/$binary" "$dest/$binary"
    done
}

# The editor as an app, for Finder, the Dock and Spotlight, and its only
# install on macOS (gauge opens it too): a fresh bundle in place of an older
# install's (never copied over it), with gauged beside its executable, where
# the editor looks first (an app opened from Finder has no shell PATH). It is
# signed again, ad hoc, as macOS refuses to run code whose signature no longer
# matches.
install_editor_macos() {
    local app="$apps_dir/GAUGE.app"
    local gauged="$dest/gauged"
    [ -x "$gauged" ] || gauged="$gauge_root/target/release/gauged"
    mkdir -p "$apps_dir"
    "$gauge_root/scripts/bundle-gauge-macos.sh" "$gauge_root/target/release/gauge-editor" "$app"
    if [ -x "$gauged" ]; then
        place "$gauged" "$app/Contents/MacOS/gauged"
    else
        echo "warning: gauged is not built; the app looks for gauged on its PATH (run '$0 all')" >&2
    fi
    codesign --force --deep --sign - "$app" 2>/dev/null
    # What an older install left in ~/.local: gauge would open a stale editor
    # there before the app.
    rm -f "$dest/gauge-editor"
}

install_editor() {
    case "$(uname -s)" in
        Darwin) install_editor_macos ;;
        *)
            place "$gauge_root/target/release/gauge-editor" "$dest/gauge-editor"
            mkdir -p "$lib_dir/fonts"
            cp -f "$gauge_root"/apps/gauge-editor/assets/fonts/*-LICENSE.txt "$lib_dir/fonts/"
            ;;
    esac
}

case "$mode" in
    all)
        build_all
        install_cli
        install_editor
        ;;
    cli)
        build_cli
        install_cli
        ;;
    editor)
        build_editor
        install_editor
        ;;
    *)
        echo "usage: $0 [all|cli|editor]" >&2
        exit 2
        ;;
esac

echo "installed to $dest:"
ls -la "$dest/gauge" "$dest/gauged" "$dest/gauge-mcp"
if [ "$(uname -s)" = Darwin ] && [ -d "$apps_dir/GAUGE.app" ]; then
    echo "editor: $apps_dir/GAUGE.app"
elif [ -e "$dest/gauge-editor" ]; then
    echo "editor: $dest/gauge-editor"
fi
