#!/bin/sh
# Keep --print strict: only this package's literal release may select a compiler.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cd "$dir"

check() {
    want=$1
    cat > Cargo.toml
    if got=$(sh "$root/scripts/check-msrv.sh" --print); then
        if [ "$want" = ERROR ] || [ "$got" != "$want" ]; then
            printf 'expected %s, got %s\n' "$want" "$got" >&2
            exit 1
        fi
    elif [ "$want" != ERROR ]; then
        printf 'expected %s, but --print failed\n' "$want" >&2
        exit 1
    fi
}
check 1.75.0 <<'TOML'
[package]
rust-version = "1.75"
[package.metadata]
rust-version = "1.55"
TOML
check 1.81.1 <<'TOML'
[package]
rust-version = '1.81.1' # patch release
TOML
check ERROR <<'TOML'
[package]
name = "noesis"
[dependencies.other]
rust-version = "1.60"
TOML
check ERROR <<'TOML'
[package]
rust-version = "stable"
TOML
check ERROR <<'TOML'
[package]
rust-version = "1.75"
rust-version = "1.76"
TOML
check ERROR <<'TOML'
[package]
rust-version = 1.75
TOML
check ERROR <<'TOML'
[package]
rust-version = "1.075"
TOML
printf '%s\n' 'MSRV manifest cases passed'
