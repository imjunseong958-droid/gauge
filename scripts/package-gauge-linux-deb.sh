#!/usr/bin/env bash
# The Linux package as a .deb, for Debian 13, Ubuntu 24.04 and what comes from them, made
# from the folder scripts/package-gauge-linux.sh packs: the same files as the tar.xz, in
# /opt/gauge, which apt installs for every user and removes again.
#
# A folder registers nothing of itself; a .deb does. It puts the desktop entry
# (apps/gauge-editor/packaging/linux/gauge.desktop) in /usr/share/applications, so
# Gauge is among the applications and opens gauge:// project links, its icon in the hicolor
# theme, and gauge-editor, gauge, gauged and gauge-mcp on PATH, as links into /opt/gauge/bin:
# each finds the rest beside the file it really is. ffmpeg and ffprobe stay off PATH, where
# the distribution's own may be.
#
# Its Depends are what the folder takes from the system (system-libraries.txt), as the
# packages of this machine that provide each library a binary names, with the versions
# their symbols ask for: dpkg-shlibdeps reads them out of the binaries. So apt brings what
# a bare system lacks, and refuses a system whose C library is too old rather than leave
# the editor not to start. What the editor opens as it starts rather than names, which
# dpkg-shlibdeps cannot see, is added to them: the Vulkan loader and a Vulkan driver
# (Mesa's, unless the system has another), which it draws with, and the Wayland client
# library, which it uses on a Wayland desktop.
#
# Runs on the Ubuntu machine that made the folder, with dpkg-dev. It has no maintainer
# scripts: the desktop's own triggers read the entry and the icons.
# scripts/check-gauge-linux-deb.sh installs it.
#
#   scripts/package-gauge-linux-deb.sh path/to/Industrial-Gauge-<version>-linux-x64 [out.deb]
set -euo pipefail

[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: $0 path/to/the/packed/folder [out.deb]" >&2; exit 2; }
root="$(cd "$(dirname "$0")/.." && pwd)"
stage="$(cd "$1" && pwd -P)"
deb="${2:-$stage.deb}"
packaging="$root/apps/gauge-editor/packaging/linux"
version="$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' "$root/Cargo.toml")"
prefix=/opt/gauge
. "$root/scripts/gauge-linux-desktop.sh"

for tool in dpkg-deb dpkg-shlibdeps; do
    command -v "$tool" > /dev/null || { echo "$tool is needed (apt install dpkg-dev)" >&2; exit 1; }
done
[ -x "$stage/bin/gauge-editor" ] || { echo "No bin/gauge-editor in $stage" >&2; exit 1; }
[ -x "$stage/install-desktop-entry.sh" ] || { echo "No install-desktop-entry.sh in $stage" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
tree="$work/tree"
mkdir -p "$tree/DEBIAN" "$tree/opt" "$tree/usr/bin" "$tree/usr/share/applications" "$tree/usr/share/doc/gauge"

# The folder as it is, but for what is a folder's alone: the script that registers it for
# one user, the icons that script installs, and a README that says to unpack it anywhere.
cp -a "$stage" "$tree$prefix"
rm -rf "$tree$prefix/install-desktop-entry.sh" "$tree$prefix/icons" "$tree$prefix/README.txt"
cat > "$tree$prefix/README.txt" <<EOF
GAUGE $version for Linux, as its .deb installs it.

It is among your applications, opens gauge:// project links, and has gauge-editor, gauge,
gauged and gauge-mcp on PATH. This folder carries its own FFmpeg; what it takes from the
system (system-libraries.txt) the package's Depends name.

  sudo apt remove gauge

takes all of it away. Your projects and settings are yours and stay.
EOF

for tool in gauge-editor gauge gauged gauge-mcp; do
    [ -x "$tree$prefix/bin/$tool" ] || { echo "No bin/$tool in $stage" >&2; exit 1; }
    ln -s "$prefix/bin/$tool" "$tree/usr/bin/$tool"
done

# The entry is the one install-desktop-entry.sh writes for a user, but for where the editor
# is: the two may not drift apart.
install -m 644 "$packaging/gauge.desktop" "$tree/usr/share/applications/gauge.desktop"
HOME="$work/home" XDG_DATA_HOME="$work/home/data" XDG_CONFIG_HOME="$work/home/config" \
    "$stage/install-desktop-entry.sh" > /dev/null
if ! diff <(grep -v -e '^Exec=' -e '^TryExec=' "$work/home/data/applications/gauge.desktop") \
    <(grep -v -e '^Exec=' -e '^TryExec=' "$packaging/gauge.desktop") >&2; then
    echo "gauge.desktop and the entry install-desktop-entry.sh writes differ in more than where the editor is" >&2
    exit 1
fi
gauge_check_entry "$tree/usr/share/applications/gauge.desktop" "$prefix/bin/gauge-editor"
for size in $gauge_icon_sizes; do
    install -D -m 644 "$stage/icons/gauge-$size.png" \
        "$tree/usr/share/icons/hicolor/${size}x${size}/apps/gauge.png"
done

cat > "$tree/usr/share/doc/gauge/copyright" <<EOF
GAUGE $version
Source: https://github.com/imjunseong958-droid/gauge

GAUGE's own code is under the PolyForm Noncommercial License 1.0.0
($prefix/LICENSE.txt; noncommercial use only). This package dynamically links a GNU
Lesser General Public License version 3 build of FFmpeg ($prefix/COPYING-LGPLv3.txt,
incorporating $prefix/COPYING-GPLv3.txt by reference; on Debian also
/usr/share/common-licenses/LGPL-3 and /usr/share/common-licenses/GPL-3). You may replace
the shared FFmpeg libraries in $prefix/lib with compatible modified versions per LGPLv3
section 4(d)(1). Its programs are compiled with Rust crates under their own terms, among
them GPUI (Apache-2.0), which draws the editor, and it may carry libraries from Ubuntu
under their own terms.

$prefix/THIRD-PARTY.txt says which licence covers which part, and
$prefix/SOURCE.txt where the complete source is.
EOF

# Readable by everyone, writable by root alone, whatever the build machine's umask was.
chmod -R u+rwX,go+rX,go-w "$tree"

# What provides each library a binary names and the package does not carry. The folder has
# a DEBIAN beside it so that dpkg-shlibdeps knows where the package's root is, and with it
# what \$ORIGIN in each RPATH means: what lib/ carries is then the package's own, and asks
# for no other.
mkdir "$work/debian"
: > "$work/debian/control"
binaries=()
while IFS= read -r -d '' file; do
    head -c 4 "$file" | grep -q 'ELF' && binaries+=("${file#"$work"/}")
done < <(find "$tree$prefix" -type f -print0)
if ! shlibs="$(cd "$work" && dpkg-shlibdeps -O "${binaries[@]}" 2> "$work/shlibdeps.log")"; then
    grep -v 'warning:' "$work/shlibdeps.log" >&2
    echo "dpkg-shlibdeps could not say what the package depends on" >&2
    exit 1
fi
# FFmpeg's libavcodec, as BtbN builds it, has glibc's resolver built in, which names
# private symbols of glibc (__resolv_context_get, __res_iclose and others). For those
# dpkg-shlibdeps allows this machine's glibc alone (libc6 >> 2.39, << 2.40), which would
# refuse every other system. Only the oldest glibc it asks for is kept: the package is
# installed and run on a newer one, Debian 13's, before it is published (package.yml), and
# again as published (verify-release.yml).
depends="$(sed -e 's/^shlibs:Depends=//' -e 's/, /\n/g' <<< "$shlibs" | grep -Ev '^libc6 \((<<|>>) ' | paste -sd ',' | sed 's/,/, /g')"
grep -q 'libc6 (>= ' <<< "$depends" || { echo "dpkg-shlibdeps named no C library: $shlibs" >&2; exit 1; }

# hicolor-icon-theme has the theme's index, without which no desktop looks in its folders.
# The Vulkan loader, a driver and the Wayland client library are opened, not named: see above.
cat > "$tree/DEBIAN/control" <<EOF
Package: gauge
Version: ${version//-/\~}
Architecture: amd64
Maintainer: GAUGE <imjunseong958-droid@users.noreply.github.com>
Installed-Size: $(du -sk --exclude=DEBIAN "$tree" | cut -f1)
Depends: $depends, libvulkan1, mesa-vulkan-drivers | vulkan-icd, libwayland-client0, hicolor-icon-theme
Section: video
Priority: optional
Homepage: https://github.com/imjunseong958-droid/gauge
Description: Video editor, with an agent editing beside you
 GAUGE is a native video editor whose project is a text document. An
 agent edits it beside you, through proposals you take or refuse, and people
 share it through Git.
 .
 This package carries a dynamically linked LGPL version 3 build of FFmpeg, in $prefix, and
 takes the C library, X11 or Wayland, xkbcommon, a Vulkan driver and ALSA from
 the system. It adds Gauge to the applications, opens gauge:// project links in
 it, and puts gauge-editor, gauge, gauged and gauge-mcp on PATH.
EOF
(cd "$tree" && find . -type f ! -path './DEBIAN/*' -printf '%P\0' | LC_ALL=C sort -z | xargs -0 md5sum > DEBIAN/md5sums)

rm -f "$deb"
dpkg-deb --root-owner-group -Zxz --build "$tree" "$deb" > /dev/null
(cd "$(dirname "$deb")" && sha256sum "$(basename "$deb")" > "$(basename "$deb").sha256")
echo "Depends: $depends, libvulkan1, mesa-vulkan-drivers | vulkan-icd, libwayland-client0, hicolor-icon-theme" >&2
echo "$deb"
