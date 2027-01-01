#!/bin/sh
# Run from the source checkout in the pinned Ubuntu 24.04 build userspace.
set -eu
[ "$#" = 2 ] || { echo "usage: $0 TAG OUTDIR" >&2; exit 2; }
tag=$1
case "$tag" in
    ''|v|*[!A-Za-z0-9._-]*) echo "invalid release tag: $tag" >&2; exit 2 ;;
    v*) ;;
    *) echo "expected a v-prefixed release tag" >&2; exit 2 ;;
esac
mkdir -p "$2"
out=$(cd "$2" && pwd)
target=x86_64-unknown-linux-gnu
name="noesis-$tag-$target"
cargo build --release --locked --offline --target "$target" --bin noesis
bin="${CARGO_TARGET_DIR:-target}/$target/release/noesis"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' INT TERM HUP
mkdir -p "$tmp/$name/skills/noesis"
install -m 755 "$bin" "$tmp/$name/noesis"
cp README.md LICENSE-MIT LICENSE-APACHE "$tmp/$name/"
cp skills/noesis/SKILL.md "$tmp/$name/skills/noesis/"
tar -C "$tmp" -czf "$out/$name.tar.gz" "$name"
