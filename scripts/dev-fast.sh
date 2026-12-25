#!/usr/bin/env bash
# Fast local Cargo wrapper for day-to-day Rust iteration on Gauge.
#
# Automatically selects the fastest installed linker on Linux (wild > mold > lld)
# without forcing `.cargo/config.toml` flags on machines that lack them, and
# supports opt-in Cranelift codegen (`--cranelift`, nightly) and debuginfo
# omission (`--no-debug`) for faster local compile/link loops.
#
# Examples:
#   scripts/dev-fast.sh build -p gauge-cli --bin gauge -p gauged --bin gauged
#   scripts/dev-fast.sh --no-debug test -p gauge-lang
#   scripts/dev-fast.sh --cranelift build -p gauge-bridge
set -euo pipefail

use_cranelift=false
no_debug=false

while [ $# -gt 0 ]; do
    case "$1" in
        --cranelift)
            use_cranelift=true
            shift
            ;;
        --no-debug)
            no_debug=true
            shift
            ;;
        -h|--help)
            sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --)
            shift
            break
            ;;
        *)
            break
            ;;
    esac
done

if [ $# -eq 0 ]; then
    echo "usage: $0 [--cranelift] [--no-debug] <cargo-args...>" >&2
    exit 2
fi

extra_rustflags=""
if [ "$(uname -s)" = "Linux" ]; then
    if command -v wild >/dev/null 2>&1; then
        extra_rustflags="-C link-arg=--ld-path=wild"
    elif command -v mold >/dev/null 2>&1; then
        extra_rustflags="-C link-arg=-fuse-ld=mold"
    elif command -v ld.lld >/dev/null 2>&1; then
        extra_rustflags="-C link-arg=-fuse-ld=lld"
    fi
fi

if [ "$no_debug" = true ]; then
    export CARGO_PROFILE_DEV_DEBUG=0
fi

if [ -n "$extra_rustflags" ]; then
    export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }$extra_rustflags"
fi

if [ "$use_cranelift" = true ]; then
    if ! rustup toolchain list | grep -q '^nightly'; then
        echo "error: --cranelift requires a nightly toolchain with rustc-codegen-cranelift-preview." >&2
        echo "install once with:" >&2
        echo "  rustup toolchain install nightly --profile minimal --component rustc-codegen-cranelift-preview" >&2
        exit 1
    fi
    exec cargo +nightly -Z codegen-backend \
        --config 'profile.dev.codegen-backend="cranelift"' "$@"
fi

exec cargo "$@"
