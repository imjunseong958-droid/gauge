#!/usr/bin/env bash
# The corresponding source of what scripts/package-gauge-windows.ps1 packs, as one tar to
# publish beside the package: the package dynamically links an LGPL version 3 build of
# FFmpeg, so FFmpeg and each library built into it are offered with their complete source.
# Also holds Gauge at this commit with its Rust crates (GPUI, which draws the editor, among
# them), and the scripts that built FFmpeg.
#
# Runs on Linux with git, cargo, curl and docker. What to collect is pinned in
# .github/workflows/package.yml, with the build the package is made from.
#
# collect-gauge-linux-sources.sh runs it for the Linux package, with GAUGE_SOURCE_PLATFORM
# linux-x64 and, in GAUGE_EXTRA_SOURCES, a folder of what else that package's source holds.
set -euo pipefail

: "${FFMPEG_BUILDS_TAG:?the FFmpeg-Builds release the package uses}"
: "${FFMPEG_BUILDS_COMMIT:?the commit of FFmpeg-Builds that made it}"
: "${FFMPEG_COMMIT:?the commit of FFmpeg it was built from}"

root="$(cd "$(dirname "$0")/.." && pwd)"
version="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$root/Cargo.toml" | head -n 1)"
platform="${GAUGE_SOURCE_PLATFORM:-windows-x64}"
case "$platform" in
    windows-x64) system=Windows; variant=win64; packer=package-gauge-windows.ps1; out="$root/target/package-source" ;;
    linux-x64) system=Linux; variant=linux64; packer=package-gauge-linux.sh; out="$root/target/package-linux-source" ;;
    *) echo "GAUGE_SOURCE_PLATFORM is windows-x64 or linux-x64, not $platform" >&2; exit 1 ;;
esac
name="Industrial-Gauge-$version-$platform-source"
stage="$out/$name"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
rm -rf "$out"
mkdir -p "$stage/ffmpeg-libraries"

# Gauge, and every crate its unified Cargo.lock names (the runtime, CLI, and GPUI editor).
git -C "$root" archive --format=tar --prefix=gauge/ HEAD | tar -x -C "$stage"
(cd "$stage/gauge" && cargo vendor --locked --versioned-dirs vendor > cargo-vendor-config.toml)

# FFmpeg itself.
curl -fsSL -o "$stage/ffmpeg-$FFMPEG_COMMIT.tar.gz" "https://github.com/FFmpeg/FFmpeg/archive/$FFMPEG_COMMIT.tar.gz"

# The scripts that built it, and through them each library at the commit they pin.
git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$FFMPEG_BUILDS_TAG" \
    https://github.com/BtbN/FFmpeg-Builds.git "$work/builds"
built="$(git -C "$work/builds" rev-parse HEAD)"
if [ "$built" != "$FFMPEG_BUILDS_COMMIT" ]; then
    echo "$FFMPEG_BUILDS_TAG is at $built, not $FFMPEG_BUILDS_COMMIT" >&2
    exit 1
fi
git -C "$work/builds" archive --format=tar --prefix=FFmpeg-Builds/ HEAD | tar -x -C "$stage"
# Out of GITHUB_REPOSITORY its download.sh would name a tools image of this repository.
(cd "$work/builds" && env -u GITHUB_REPOSITORY ./download.sh)
# The files, not the links to them download.sh leaves beside them.
find "$work/builds/.cache/downloads" -type f -name '*.tar.xz' -exec cp {} "$stage/ffmpeg-libraries/" \;

# What else this package's source holds, such as the Ubuntu packages the Linux one carries.
extra=""
if [ -n "${GAUGE_EXTRA_SOURCES:-}" ]; then
    cp -R "$GAUGE_EXTRA_SOURCES"/. "$stage/"
    extra="$(cd "$GAUGE_EXTRA_SOURCES" && for item in *; do
        printf '%-20sThe source of each Ubuntu package with a library in the package, as\n%-20sapt-get source gives it; bundled-packages.txt names them.\n' "$item/" ""; done)"
fi

cat > "$stage/README.txt" <<TEXT
The corresponding source of GAUGE $version for $system.

gauge/               Gauge at commit $(git -C "$root" rev-parse HEAD) (PolyForm-Noncommercial-1.0.0),
                    with the crates of its Cargo.lock in vendor/. To build from them, add the
                    contents of cargo-vendor-config.toml to .cargo/config.toml.
                    scripts/$packer builds the package.
ffmpeg-$FFMPEG_COMMIT.tar.gz
                    FFmpeg (LGPL-3.0-or-later), as built into the package.
FFmpeg-Builds/      The scripts that built it ($FFMPEG_BUILDS_TAG of
                    https://github.com/BtbN/FFmpeg-Builds), for $variant-lgpl-shared-9.0.
ffmpeg-libraries/   Each library those scripts build, at the commit they pin.
$extra
TEXT

tar -C "$out" -cf "$out/$name.tar" "$name"
rm -rf "$stage"
(cd "$out" && sha256sum "$name.tar" > "$name.tar.sha256")
du -h "$out/$name.tar"
