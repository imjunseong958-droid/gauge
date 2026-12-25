#!/usr/bin/env bash
# GAUGE for macOS as an app that runs on its own: the editor (gauge-editor, one
# Rust binary drawn with GPUI and Metal), gauged, gauge, gauge-mcp, ffmpeg and ffprobe, with
# FFmpeg and every Homebrew library they need copied into the bundle, zipped as
# target/package-macos/<name>.zip with its sha256.
#
# Runs on a Mac with the Command Line Tools, Rust, and a shared LGPL version 3 build of
# FFmpeg in FFMPEG_DIR (scripts/build-ffmpeg-macos-lgpl.sh), as CI's macOS job builds it.
# FFmpeg is dynamically linked under LGPLv3 (no GPL): target/package-macos/bundled-formulae.txt
# names each non-GPL Homebrew formula whose files went in, for scripts/collect-gauge-macos-sources.sh
# to fetch the source of alongside FFmpeg itself.
#
# The app is signed ad hoc, not with a Developer ID: macOS asks before it first opens
# (right-click > Open, or System Settings > Privacy & Security > Open Anyway).
#
#   scripts/package-gauge-macos.sh [--skip-run]
set -euo pipefail

skip_run=false
[ "${1:-}" = "--skip-run" ] && skip_run=true

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
: "${FFMPEG_DIR:?a shared LGPLv3 build of FFmpeg (scripts/build-ffmpeg-macos-lgpl.sh)}"
ffmpeg_dir="$FFMPEG_DIR"
ffmpeg_prefix="$(cd "$ffmpeg_dir" && pwd -P)"
version="$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' Cargo.toml)"
arch="$(uname -m)"
name="Industrial-Gauge-$version-macos-$arch"
out="$root/target/package-macos"
app="$out/GAUGE.app"
macos="$app/Contents/MacOS"
frameworks="$app/Contents/Frameworks"
brew_prefix="$(brew --prefix)"
commit="$(git rev-parse HEAD)"

# What the app says about its licence and its source has to hold.
buildconf="$("$ffmpeg_prefix/bin/ffmpeg" -hide_banner -buildconf)"
if grep -q -- --enable-nonfree <<< "$buildconf"; then
    echo "This FFmpeg build is nonfree, and may not be given to anyone" >&2
    exit 1
fi
if grep -q -- --enable-gpl <<< "$buildconf"; then
    echo "This FFmpeg build is GPL, which conflicts with PolyForm-Noncommercial-1.0.0; use scripts/build-ffmpeg-macos-lgpl.sh" >&2
    exit 1
fi
if ! grep -q -- --enable-version3 <<< "$buildconf"; then
    echo "THIRD-PARTY.txt and SOURCE.txt describe an LGPL version 3 build of FFmpeg, and this is not one" >&2
    exit 1
fi

rm -rf "$out"
mkdir -p "$out"

# Optimized, as the editor draws frames in gauge-bridge, which it links. Build all four
# binaries in one Cargo invocation so shared engine/media crates compile once.
cargo build --release \
    -p gauge-editor --bin gauge-editor \
    -p gauged --bin gauged \
    -p gauge-cli --bin gauge \
    -p gauge-mcp --bin gauge-mcp
scripts/bundle-gauge-macos.sh target/release/gauge-editor "$app"
mkdir -p "$frameworks"

# The editor looks beside itself for gauged and gauge-mcp, and gauged for ffmpeg and ffprobe.
tools=(gauged gauge gauge-mcp)
for tool in "${tools[@]}"; do
    cp -fL "target/release/$tool" "$macos/$tool"
    chmod 755 "$macos/$tool"
done
for tool in ffmpeg ffprobe; do
    cp -fL "$ffmpeg_prefix/bin/$tool" "$macos/$tool"
    chmod 755 "$macos/$tool"
done

# Every library from Homebrew that one of these loads, and one of those, copied into
# Frameworks and named there by @rpath, which each executable finds through its rpath,
# @executable_path/../Frameworks. Each copy is followed from where it came from, since
# Homebrew names a library's own dependencies by Homebrew's paths, or by @loader_path or
# @rpath relative to it. What is not Homebrew's is macOS's own.
copies=()
origins=()
for executable in gauge-editor "${tools[@]}"; do
    copies+=("$macos/$executable")
    origins+=("$root/target/release/$executable")
done
for tool in ffmpeg ffprobe; do
    copies+=("$macos/$tool")
    origins+=("$ffmpeg_prefix/bin/$tool")
done
while [ "${#copies[@]}" -gt 0 ]; do
    copy="${copies[0]}"
    origin="$(cd "$(dirname "${origins[0]}")" && pwd -P)/$(basename "${origins[0]}")"
    copies=("${copies[@]:1}")
    origins=("${origins[@]:1}")
    own="$(otool -D "$copy" 2>/dev/null | tail -n +2)"
    while IFS= read -r ref; do
        library="$(basename "$ref")"
        source=""
        case "$ref" in
            /System/*|/usr/lib/*) continue ;;
            "$ffmpeg_dir"/*|"$ffmpeg_prefix"/*|"$brew_prefix"/*|/opt/homebrew/*|/usr/local/*) source="$ref" ;;
            @loader_path/*) source="$(dirname "$origin")/${ref#@loader_path/}" ;;
            @rpath/*)
                for dir in "$(dirname "$origin")" "$ffmpeg_prefix/lib" "$brew_prefix/lib"; do
                    if [ -e "$dir/${ref#@rpath/}" ]; then source="$dir/${ref#@rpath/}"; break; fi
                done
                ;;
            *) continue ;;
        esac
        [ -n "$source" ] && [ -e "$source" ] || { echo "$(basename "$copy") loads $ref, which is nowhere" >&2; exit 1; }
        if [ ! -e "$frameworks/$library" ]; then
            cp -fL "$source" "$frameworks/$library"
            chmod 755 "$frameworks/$library"
            install_name_tool -id "@rpath/$library" "$frameworks/$library"
            copies+=("$frameworks/$library")
            origins+=("$source")
        fi
        [ "$ref" = "@rpath/$library" ] || install_name_tool -change "$ref" "@rpath/$library" "$copy"
    done < <(otool -L "$copy" | tail -n +2 | awk '{print $1}' | grep -vxF "${own:-//}")
done
for executable in gauge-editor "${tools[@]}" ffmpeg ffprobe; do
    install_name_tool -add_rpath @executable_path/../Frameworks "$macos/$executable"
done

# Homebrew's libraries keep rpaths into the Cellar. For an @rpath reference dyld tries the rpaths of the library and of whatever loaded
# it, so each of these could find a library outside the app before the app's own,
# on a Mac that has one there. Only rpaths that lead inside the app stay.
while IFS= read -r -d '' file; do
    file -b "$file" | grep -q 'Mach-O' || continue
    dir="$(dirname "$file")"
    otool -l "$file" | awk '/cmd LC_RPATH/ {getline; getline; print $2}' | while IFS= read -r rpath; do
        case "$rpath" in
            @loader_path*) leads_to="$dir${rpath#@loader_path}" ;;
            @executable_path*) leads_to="$macos${rpath#@executable_path}" ;;
            *) leads_to="$rpath" ;;
        esac
        leads_to="$(python3 -c 'import os, sys; print(os.path.normpath(sys.argv[1]))' "$leads_to")"
        case "$leads_to/" in
            "$app"/*) ;;
            *) install_name_tool -delete_rpath "$rpath" "$file" ;;
        esac
    done
done < <(find "$app" -type f -print0)

# What still points outside the bundle would fail on a Mac without Homebrew.
outside=""
while IFS= read -r -d '' file; do
    if file -b "$file" | grep -q 'Mach-O'; then
        # A library's own id (otool -D) is not a reference to load.
        own="$(otool -D "$file" 2>/dev/null | tail -n +2)"
        refs="$(otool -L "$file" | tail -n +2 | awk '{print $1}' | grep -vxF "${own:-//}" |
            grep -E "^($ffmpeg_dir|$ffmpeg_prefix|$brew_prefix|/usr/local|/opt/homebrew)/" || true)"
        [ -n "$refs" ] && outside+="$file:"$'\n'"$refs"$'\n'
    fi
done < <(find "$app" -type f -print0)
if [ -n "$outside" ]; then
    printf 'These still load libraries from outside the app:\n%s' "$outside" >&2
    exit 1
fi

# Which Homebrew formulae the bundle carries files of, with their versions and
# licences, for the source archive and THIRD-PARTY.txt: resolving each original from the
# build tree finds its formula.
formulae="$out/bundled-formulae.txt"
: > "$formulae.all"
# Walk the dependency tree of the originals (not the rewritten copies).
seen="$out/.seen"
: > "$seen"
queue=("target/release/gauge-editor" "target/release/gauged" "target/release/gauge"
    "target/release/gauge-mcp" "$ffmpeg_prefix/bin/ffmpeg" "$ffmpeg_prefix/bin/ffprobe")
while [ "${#queue[@]}" -gt 0 ]; do
    current="${queue[0]}"
    queue=("${queue[@]:1}")
    [ -e "$current" ] || continue
    real="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$current")"
    grep -qxF "$real" "$seen" && continue
    echo "$real" >> "$seen"
    case "$real" in
        "$brew_prefix"/Cellar/*)
            echo "${real#"$brew_prefix"/Cellar/}" | cut -d/ -f1-2 >> "$formulae.all"
            ;;
    esac
    while IFS= read -r ref; do
        case "$ref" in
            @rpath/*)
                # FFmpeg's or Homebrew's own, beside the library or in its lib folder.
                for dir in "$(dirname "$real")" "$ffmpeg_prefix/lib" "$brew_prefix/lib"; do
                    if [ -e "$dir/${ref#@rpath/}" ]; then
                        queue+=("$dir/${ref#@rpath/}")
                        break
                    fi
                done
                ;;
            @loader_path/*) queue+=("$(dirname "$real")/${ref#@loader_path/}") ;;
            "$ffmpeg_dir"/*|"$ffmpeg_prefix"/*|"$brew_prefix"/*|/opt/homebrew/*|/usr/local/*) queue+=("$ref") ;;
        esac
    done < <(otool -L "$real" 2>/dev/null | tail -n +2 | awk '{print $1}')
done
sort -u "$formulae.all" | tr '/' ' ' > "$formulae"
rm -f "$formulae.all" "$seen"
if [ -z "$(find "$frameworks" -maxdepth 1 -name 'libavutil.*.dylib' -print -quit)" ]; then
    echo "No FFmpeg libavutil dylib was bundled into $frameworks" >&2
    exit 1
fi

# The terms, and where the source is.
cp LICENSE "$app/Contents/Resources/LICENSE.txt"
cp -R licenses "$app/Contents/Resources/licenses"
# The fonts' licences are in Resources/fonts already (bundle-gauge-macos.sh).
lgpl="$ffmpeg_prefix/LICENSE.txt"
[ -f "$lgpl" ] || lgpl="$ffmpeg_prefix/share/doc/ffmpeg/COPYING.LGPLv3"
if [ ! -f "$lgpl" ] || ! grep -q 'GNU LESSER GENERAL PUBLIC LICENSE' "$lgpl"; then
    echo "No LGPL text at $lgpl" >&2
    exit 1
fi
cp "$lgpl" "$app/Contents/Resources/COPYING-LGPLv3.txt"
# LGPLv3 is a supplement to GPLv3; LGPLv3 §4(b) requires distributing both license texts.
cp licenses/COPYING-GPLv3.txt "$app/Contents/Resources/COPYING-GPLv3.txt"
printf '%s\n' "$buildconf" > "$app/Contents/Resources/FFmpeg-BUILD.txt"
{
    cat apps/gauge-editor/packaging/macos/THIRD-PARTY.txt
    echo
    echo "Every Homebrew formula with files in this app, its version, and its licence:"
    while read -r formula formula_version; do
        [ -n "$formula" ] || continue
        license="$(brew info --json=v2 "$formula" | python3 -c '
import json, re, sys
f = json.load(sys.stdin)["formulae"][0]
lic = f.get("license")
def leaves(x):
    if isinstance(x, str): return [x]
    if isinstance(x, list): return [s for item in x for s in leaves(item)]
    if isinstance(x, dict): return [s for v in x.values() for s in leaves(v)]
    return []
strs = leaves(lic)
bad = [s for s in strs if re.search(r"(?<![A-Za-z])GPL", s, re.IGNORECASE)]
if bad:
    name = f["name"]
    sys.stderr.write(f"Bundled Homebrew formula {name} carries GPL licence {bad!r}\n")
    sys.exit(1)
print(lic if isinstance(lic, str) else (json.dumps(lic) if lic else "see its source"))
')"
        printf '  %s %s: %s\n' "$formula" "$formula_version" "$license"
    done < "$formulae"
} > "$app/Contents/Resources/THIRD-PARTY.txt"
cat > "$app/Contents/Resources/SOURCE.txt" <<EOF
GAUGE $version for macOS ($arch), from commit $commit.
Its source: https://github.com/imjunseong958-droid/gauge

GAUGE's own code is under the PolyForm Noncommercial License 1.0.0 (LICENSE.txt;
noncommercial use only). This app dynamically links a GNU Lesser General Public License
version 3 build of FFmpeg (COPYING-LGPLv3.txt, incorporating COPYING-GPLv3.txt by reference).
You may replace the shared FFmpeg libraries in Contents/Frameworks/ with compatible modified
versions per LGPLv3 section 4(d)(1).

The corresponding source is $name-source.tar, published beside this app wherever you got it.
It holds Gauge and its Rust crates (GPUI, which draws the editor, among them), FFmpeg and
the script that built it, and the source of each non-GPL Homebrew formula whose libraries
are in Contents/Frameworks/.

Which licence covers which part is in THIRD-PARTY.txt.
EOF

# The oldest macOS the app runs on, so an older one says so rather than the app failing
# to start. It is 26 because the editor, FFmpeg and the Homebrew libraries the app
# carries come bottled for the runner's macOS 26; going lower would take an older
# runner or building those libraries from source, which is not worth it. Only the package says it: an
# editor built on a developer's older Mac still opens there. The runner's Homebrew bottles
# its libraries for the runner's own macOS, so a newer runner needs a newer macOS, and
# check-gauge-macos.sh then fails rather than let the app need more than it says.
minimum_macos="26.0"
plutil -replace LSMinimumSystemVersion -string "$minimum_macos" "$app/Contents/Info.plist"

# Signed again inside out, ad hoc: macOS refuses code whose signature no longer
# matches what install_name_tool changed.
codesign --force --deep --sign - "$app"
codesign --verify --deep --strict "$app"

# With nothing of Homebrew's on PATH it has to find all it needs inside itself, and
# load nothing from outside, which dyld says.
$skip_run || scripts/check-gauge-macos.sh "$app"

(cd "$out" && ditto -c -k --sequesterRsrc --keepParent "GAUGE.app" "$name.zip")
(cd "$out" && shasum -a 256 "$name.zip" > "$name.zip.sha256")
echo "$out/$name.zip"
