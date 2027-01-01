#!/bin/sh
# Tiny real Cargo crate: configuration and environment must not replace rustc.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
floor=$(cd "$root" && sh scripts/check-msrv.sh --print)
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cd "$dir"
mkdir src .cargo
cat > Cargo.toml <<TOML
[package]
name = "noesis"
version = "0.0.0"
edition = "2021"
rust-version = "$floor"
TOML
cat > src/main.rs <<'RS'
fn main() {
    assert_eq!(std::env::args().nth(1).as_deref(), Some("--help"));
}
RS
cargo +"$floor" generate-lockfile --offline
git init -q
git add Cargo.toml Cargo.lock src/main.rs
git -c user.name=fixture -c user.email=fixture@example.invalid -c commit.gpgsign=false commit -qm fixture

# Cargo uses wrappers in configuration if the corresponding environment
# variables are absent. This executable must never be reached by --check.
cat > reject-wrapper <<'SH'
#!/bin/sh
echo 'ERROR: ambient rustc wrapper invoked' >&2
exit 87
SH
chmod +x reject-wrapper

for key in rustc-wrapper rustc-workspace-wrapper; do
    printf '[build]\n%s = "%s/reject-wrapper"\n' "$key" "$dir" > .cargo/config.toml
    RUSTC="$dir/reject-wrapper" \
        RUSTC_WRAPPER="$dir/reject-wrapper" \
        RUSTC_WORKSPACE_WRAPPER="$dir/reject-wrapper" \
        sh "$root/scripts/check-msrv.sh" --check
done
printf '%s\n' 'MSRV compiler selection cases passed'
