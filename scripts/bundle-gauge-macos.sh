#!/usr/bin/env bash
# Lays out GAUGE.app around a built gauge-editor, as macOS wants an application to
# be: the editor in Contents/MacOS, apps/gauge-editor/packaging/macos/Info.plist with this
# version in it (which names the editor, its icon, and gauge:// links, so Launch Services
# sends those to it), the icon in Contents/Resources, and the fonts' licences beside it.
# The editor itself is the one Rust binary cargo builds; nothing else goes in here.
#
# package-gauge-macos.sh makes the app it packs with it, and install-gauge-local.sh the one
# it installs in ~/Applications.
#
#   scripts/bundle-gauge-macos.sh path/to/gauge-editor "path/to/GAUGE.app"
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: $0 path/to/gauge-editor path/to/GAUGE.app" >&2; exit 2; }
root="$(cd "$(dirname "$0")/.." && pwd)"
editor="$1"
app="$2"
[ -x "$editor" ] || { echo "No editor at $editor: cargo build --release -p gauge-editor --bin gauge-editor" >&2; exit 1; }
version="$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' "$root/Cargo.toml")"

rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources/fonts"
cp -fL "$editor" "$app/Contents/MacOS/gauge-editor"
chmod 755 "$app/Contents/MacOS/gauge-editor"
sed "s/@VERSION@/$version/g" "$root/apps/gauge-editor/packaging/macos/Info.plist" > "$app/Contents/Info.plist"
plutil -lint "$app/Contents/Info.plist" > /dev/null
# The icon Finder and the Dock show, named by CFBundleIconFile (tools/gauge-icon makes it).
cp "$root/apps/gauge-editor/assets/icon/gauge.icns" "$app/Contents/Resources/"
cp "$root"/apps/gauge-editor/assets/fonts/*-LICENSE.txt "$app/Contents/Resources/fonts/"
