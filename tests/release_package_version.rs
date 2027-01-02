//! Check the installed CLI, not a version string inferred from the archive name.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::process::Command;

#[test]
fn installed_version_matches_source_before_other_package_checks() {
    // A private mirror containing a shell stand-in makes the version gate
    // observable without replacing any of the production ELF/JIT checks:
    // only a good banner should get as far as the next ('skills') command.
    let fixture = r#"
set -eu
root=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/mirror"
cp scripts/install.sh "$tmp/mirror/"
cat > "$tmp/noesis" <<'STUB'
#!/bin/sh
case $1 in
    --help)
        printf '%s\n' "$BANNER" >&2
        # The installer's private staging probe passes. Exercise the separate
        # check of the *installed* CLI with an apparently valid banner.
        case $0 in */bin/noesis) exit "${HELP_EXIT:-0}" ;; esac
        ;;
    skills) echo reached-next-package-check >&2; exit 23 ;;
    *) exit 24 ;;
esac
STUB

probe() {
    tag=$1 expected=$2 pr=$3 expect=$4
    archive=noesis-$tag-x86_64-unknown-linux-gnu.tar.gz
    (cd "$tmp" && tar czf "mirror/$archive" noesis)
    (cd "$tmp/mirror" && sha256sum "$archive" install.sh > SHA256SUMS.txt)
    status=0
    NOESIS_PR_SMOKE="$pr" sh "$root/scripts/smoke-linux-release.sh" \
        "$tmp/mirror" "$tag" "$expected" > "$tmp/log" 2>&1 || status=$?
    if [ "$expect" = next ]; then
        test "$status" -eq 23 && grep -qxF reached-next-package-check "$tmp/log" || {
            cat "$tmp/log"; exit 1;
        }
    elif [ "$status" -eq 0 ] || grep -qxF reached-next-package-check "$tmp/log" ||
         ! grep -qF "$expect" "$tmp/log"; then
        cat "$tmp/log"; exit 1
    fi
}
banner='Noesis (Νόησις) v1.2.0 — Post-Human General Systems Compiler & Runtime'
BANNER=$banner
export BANNER
probe v0.0.0-smoke 1.2.0 true next
probe v1.2.0 1.2.0 false next
probe v1.2.1 1.2.0 false 'release tag'
probe v0.0.0-smoke 1.2.0 false 'release tag'
probe v1.2.1 1.2.0 true 'release tag'
probe v0.0.0-smoke '' true 'expected source version'
BANNER='Noesis (Νόησις) v1.2.00 — Post-Human General Systems Compiler & Runtime'
probe v0.0.0-smoke 1.2.0 true 'installed CLI version mismatch'
BANNER='Noesis (Νόησις) v1.2.0 — not the Noesis CLI banner'
probe v0.0.0-smoke 1.2.0 true 'installed CLI version mismatch'
BANNER="unrelated first line
$banner"
probe v0.0.0-smoke 1.2.0 true 'installed CLI version mismatch'
BANNER=$banner
HELP_EXIT=6
export HELP_EXIT
probe v1.2.0 1.2.0 false 'installed CLI --help failed'
"#;
    let out = Command::new("sh")
        .args(["-c", fixture])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
