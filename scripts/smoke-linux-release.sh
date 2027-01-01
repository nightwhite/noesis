#!/bin/sh
# Run against a read-only *release mirror* in an empty x86-64 GNU/Linux
# userspace. No source tree, compiler, or network needed.
set -eu
export LC_ALL=C
[ "$#" = 2 ] || { echo "usage: $0 MIRROR_DIR TAG" >&2; exit 2; }
mirror=$(cd "$1" && pwd)
tag=$2
archive="noesis-$tag-x86_64-unknown-linux-gnu.tar.gz"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' INT TERM HUP
export HOME="$tmp/home"
mkdir -p "$HOME" "$tmp/work"

printf 'image=%s machine=%s libc=%s\n' "${NOESIS_SMOKE_IMAGE:-local host}" "$(uname -m)" "$(getconf GNU_LIBC_VERSION)"
cat /etc/os-release
ldd --version | head -n 1
[ "$(uname -m)" = x86_64 ]

# A full release manifest may also list the four archives not mounted here.
cd "$mirror"
awk -v archive="$archive" '
    $2 == archive { archives++; print }
    $2 == "install.sh" { installers++; print }
    END { if (archives != 1 || installers != 1) exit 1 }
' SHA256SUMS.txt > "$tmp/selected-sums"
sha256sum --check --strict "$tmp/selected-sums"
cat "$tmp/selected-sums"
cd "$tmp/work"
NOESIS_BASE_URL="file://$mirror" sh "$mirror/install.sh" \
    --version "$tag" --verify-checksum --prefix "$HOME/prefix"
bin="$HOME/prefix/bin/noesis"
# Separately exercise startup: the historical installer ignored loader errors.
"$bin" --help >/dev/null
"$bin" skills --format compact > compact.txt
grep -q 'Noesis !N2' compact.txt
"$bin" skills --format json > skills.json
grep -q '"skill_md"' skills.json

# Only imports (.gnu.version_r), not symbol definitions. Compare numeric
# components (also 2.2.5); reject opaque GLIBC requirements rather than guess.
readelf --version-info --wide "$bin" > "$tmp/versions"
awk '
    function cmp(a, b,    x,y,n,m,i) {
        n=split(a,x,"[.]"); m=split(b,y,"[.]")
        for (i=1; i<=n || i<=m; i++) {
            if ((x[i]+0) != (y[i]+0)) return ((x[i]+0) > (y[i]+0)) ? 1 : -1
        }
        return 0
    }
    /^Version .*section / { needs = ($0 ~ /^Version needs section /); next }
    needs && /Name: GLIBC/ {
        for (i=1; i<NF; i++) if ($i == "Name:") {
            name=$(i+1)
            if (name !~ /^GLIBC_[0-9]+([.][0-9]+)+$/) {
                print "unknown glibc requirement:", name > "/dev/stderr"; bad=1; next
            }
            v=substr(name,7); if (!max || cmp(v,max)>0) max=v
        }
    }
    END {
        if (!max) { print "missing glibc version needs" > "/dev/stderr"; exit 1 }
        print "required GLIBC_" max " (ceiling GLIBC_2.39)"
        if (bad || cmp(max,"2.39")>0) exit 1
    }
' "$tmp/versions"
printf '!N3\nfn main() -> i64 { ret 7 }\n' > hello.noe
"$bin" check hello.noe
"$bin" run --jit hello.noe --fn main > result.txt
cat result.txt
IFS= read -r first < result.txt
[ "$first" = 7 ] || { echo "unexpected JIT result: $first (expected 7)" >&2; exit 1; }
printf 'check status=0; jit status=0; first result=%s\n' "$first"
