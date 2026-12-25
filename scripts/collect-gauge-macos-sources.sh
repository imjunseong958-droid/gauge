#!/usr/bin/env bash
# The corresponding source of what scripts/package-gauge-macos.sh packs, as one tar to
# publish beside the app: the app dynamically links an LGPL version 3 build of FFmpeg,
# so FFmpeg and its libraries are offered with their complete source. Gauge at this commit
# with its Rust crates, FFmpeg at FFMPEG_COMMIT (built by scripts/build-ffmpeg-macos-lgpl.sh),
# and the source of each non-GPL Homebrew formula the app has files of
# (target/package-macos/bundled-formulae.txt), as Homebrew fetches it to build that
# formula, with the formula itself, which says how it was built.
#
# Runs on the Mac that made the app, after it.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
commit_ffmpeg="${FFMPEG_COMMIT:-2a571b606854520cf89804d8030c8b328e621689}"
version="$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' "$root/Cargo.toml")"
arch="$(uname -m)"
name="Industrial-Gauge-$version-macos-$arch-source"
formulae="$root/target/package-macos/bundled-formulae.txt"
out="$root/target/package-macos-source"
stage="$out/$name"
[ -f "$formulae" ] || { echo "no $formulae: run scripts/package-gauge-macos.sh first" >&2; exit 1; }
rm -rf "$out"
mkdir -p "$stage/homebrew"

# Gauge, and every crate its unified Cargo.lock names (the runtime, CLI, and GPUI editor).
git -C "$root" archive --format=tar --prefix=gauge/ HEAD | tar -x -C "$stage"
(cd "$stage/gauge" && cargo vendor --locked --versioned-dirs vendor > cargo-vendor-config.toml)

# FFmpeg itself (built as LGPLv3 shared by gauge/scripts/build-ffmpeg-macos-lgpl.sh).
curl -fsSL --retry 8 --retry-all-errors --retry-delay 15 -o "$stage/ffmpeg-$commit_ffmpeg.tar.gz" \
    "https://github.com/FFmpeg/FFmpeg/archive/$commit_ffmpeg.tar.gz"

# Each formula's source as Homebrew fetches it, and the formula, which is how it was
# built. A formula's installed version is the one the app carries.
while read -r formula formula_version; do
    [ -n "$formula" ] || continue
    installed="$(brew list --versions "$formula" | awk '{print $2}')"
    if [ "${installed%_*}" != "${formula_version%_*}" ]; then
        echo "$formula is installed at $installed, but the app carries $formula_version" >&2
        exit 1
    fi
    # Most sources come from GitHub's release downloads, which have answered 504 for an
    # hour at a time: try for several minutes before giving up.
    for attempt in 1 2 3 4 5; do
        brew fetch --build-from-source --force --quiet "$formula" && break
        [ "$attempt" = 5 ] && exit 1
        echo "fetching $formula failed; trying again in a minute" >&2
        sleep 60
    done
    cached="$(brew --cache --build-from-source "$formula")"
    mkdir -p "$stage/homebrew/$formula-$formula_version"
    if [ -d "$cached" ]; then
        # A formula built from a Git checkout (x264) is cached as that checkout.
        tar -C "$(dirname "$cached")" -cf "$stage/homebrew/$formula-$formula_version/$(basename "$cached").tar" "$(basename "$cached")"
    else
        cp "$cached" "$stage/homebrew/$formula-$formula_version/"
    fi
    rb="$stage/homebrew/$formula-$formula_version/$formula.rb"
    # homebrew-core files a formula under its first letter, but one named lib* under lib/.
    case "$formula" in
        lib*) shelf=lib ;;
        *) shelf="${formula:0:1}" ;;
    esac
    brew cat "$formula" > "$rb" 2>/dev/null ||
        curl -fsSL --retry 5 -o "$rb" "https://raw.githubusercontent.com/Homebrew/homebrew-core/HEAD/Formula/$shelf/$formula.rb"
done < "$formulae"
cp "$formulae" "$stage/homebrew/bundled-formulae.txt"

cat > "$stage/README.txt" <<NOTE
The corresponding source of GAUGE $version for macOS ($arch).

gauge/      Gauge at commit $(git -C "$root" rev-parse HEAD) (PolyForm-Noncommercial-1.0.0),
           with its Rust crates in gauge/vendor (cargo build --offline after merging
           cargo-vendor-config.toml into .cargo/config.toml).
ffmpeg-$commit_ffmpeg.tar.gz
           FFmpeg (LGPL-3.0-or-later), built by gauge/scripts/build-ffmpeg-macos-lgpl.sh.
homebrew/  For each non-GPL Homebrew formula the app has files of: its source archive,
           as Homebrew fetches it to build it, and the formula (.rb) that builds it.
NOTE

tar -C "$out" -cf "$out/$name.tar" "$name"
(cd "$out" && shasum -a 256 "$name.tar" > "$name.tar.sha256")
rm -rf "$stage"
echo "$out/$name.tar"
