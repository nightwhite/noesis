#!/bin/sh
# Run from the repository root. CI provisions the toolchain; do not install it here.
set -eu

case "${1:-}" in
    --print|--check) [ "$#" -eq 1 ] || exit 2 ;;
    *) echo 'usage: sh scripts/check-msrv.sh --print | --check' >&2; exit 2 ;;
esac

floor=$(python3 - <<'PY'
import re
import sys
import tomllib
try:
    with open("Cargo.toml", "rb") as manifest:
        version = tomllib.load(manifest)["package"]["rust-version"]
    component = r"(?:0|[1-9][0-9]*)"
    if not isinstance(version, str) or not re.fullmatch(
        rf"{component}\.{component}(?:\.{component})?", version
    ):
        raise ValueError("expected a numeric major.minor or major.minor.patch release")
except (KeyError, TypeError, OSError, ValueError) as err:
    sys.exit(f"invalid Cargo.toml [package].rust-version: {err}")
print(version if version.count(".") == 2 else version + ".0")
PY
)
if [ "$1" = --print ]; then
    printf '%s\n' "$floor"
    exit 0
fi

# Fail if not installed and pin Cargo's actual compiler, even if the caller set RUSTC.
export RUSTUP_AUTO_INSTALL=0
RUSTC=$(rustup which --toolchain "$floor" rustc)
export RUSTC
# Empty values disable wrappers configured via Cargo config as well as the environment.
export RUSTC_WRAPPER= RUSTC_WORKSPACE_WRAPPER=
rustc +"$floor" -Vv
cargo +"$floor" -V
CARGO_TARGET_DIR=$(mktemp -d)
export CARGO_TARGET_DIR
trap 'rm -rf "$CARGO_TARGET_DIR"' EXIT
trap 'exit 1' HUP INT TERM
cargo +"$floor" check --locked --all-targets
cargo +"$floor" build --locked --bin noesis
"$CARGO_TARGET_DIR/debug/noesis" --help
git diff --exit-code HEAD -- Cargo.lock
