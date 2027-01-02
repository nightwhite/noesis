#!/bin/sh
# Run at the repository root, on the build host only. Nothing here is needed
# on a machine that installs the release archive.
set -eu
die() { printf '%s\n' "$*" >&2; exit 1; }
[ -f Cargo.toml ] && [ -f Cargo.lock ] || die "Expected root Cargo.toml and Cargo.lock"

# Cargo validates TOML and SemVer. The default ID is from the root manifest;
# the named ID is resolved from the lockfile. Even --locked pkgid alone can
# succeed for a stale lockfile, so compare both *full* IDs, not just exit codes.
root=$(cargo pkgid --locked --offline --manifest-path Cargo.toml)
locked=$(cargo pkgid --locked --offline --manifest-path Cargo.toml -p noesis)
[ "$root" = "$locked" ] || die "Noesis Cargo.toml/Cargo.lock package mismatch: $root != $locked"
# Cargo abbreviates name@version to version when the source URL implies the name.
case "$root" in path+file://*'#'*) ;; *) die "Unexpected Cargo root package ID: $root" ;; esac
spec=${root##*#}
version=${spec##*@}

# Require an explicit version; Cargo otherwise supplies 0.0.0. Only accept
# the project's canonical single-line declaration, not a key from another
# table, an inherited value, or text nested inside a multiline TOML string.
LC_ALL=C awk -v version="$version" '
    { sub(/^[[:space:]]+/, "") }
    /^#/ { next }
    /"""|\047\047\047/ { exit 1 }
    /^\[/ { pkg = ($0 ~ /^\[package\][[:space:]]*(#.*)?$/); next }
    pkg && /^version[[:space:]]*=/ {
        sub(/^version[[:space:]]*=[[:space:]]*/, "")
        sub(/[[:space:]]*(#.*)?$/, "")
        if ($0 == "\"" version "\"" || $0 == "\047" version "\047") found = 1
    }
    END { if (!found) exit 1 }
' Cargo.toml || die "Expected explicit single-line [package] version = \"$version\" in Cargo.toml"
printf '%s\n' "$version"
