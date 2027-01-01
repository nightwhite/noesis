#!/usr/bin/env bash
# Real Linux/clang executable upgrade test. Never modify the working checkout.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
t=$(mktemp -d)
trap 'rm -rf -- "$t"' EXIT
mkdir "$t/src" "$t/tmp"
git ls-files -co --exclude-standard -z | tar -cf - --null -T - | tar -xf - -C "$t/src"
export TMPDIR="$t/tmp" CARGO_TARGET_DIR="$t/target"
cd "$t/src"
fixture=tests/fixtures/m13_artifact_cache/probe.noe
cp "$fixture" "$t/probe.noe"
cp src/rt_c/libnoesis_rt.c "$t/original.c"
for variant in A B; do
    marker=17
    if [[ $variant == B ]]; then marker=29; fi
    { cat "$t/original.c"; printf '\nint64_t noesis_m13_runtime_marker(void) { return %d; }\n' "$marker"; } > src/rt_c/libnoesis_rt.c
    cargo build --locked --bin noesis
    cp "$CARGO_TARGET_DIR/debug/noesis" "$t/$variant"
done
cmp "$fixture" "$t/probe.noe"
failed=0
probe() {
    local variant=$1 label=$2 expected=$3 code=$4 input=$5; shift 5
    local report rc=0 status
    report=$("$t/$variant" build "$input" --backend llvm --crate-type bin --cache-dir "$t/cache" \
        --emit-ll "$t/$label.ll" -o "$t/$label.bin" "$@")
    "$t/$label.bin" || rc=$?
    status=$(sed -n 's/.*cache=\([a-z]*\),.*/\1/p' <<< "$report")
    printf '%s: %s/%s (expected %s/%s)\n' "$label" "$status" "$rc" "$expected" "$code"
    if [[ $status != "$expected" || $rc != "$code" ]]; then failed=1; fi
}
probe A A1 miss 17 "$fixture"
probe A A2 hit  17 "$fixture"
# module.noeb is produced by the actual cache's encode_noeb_v2 call.
mapfile -t capsules < <(find "$t/cache" -name module.noeb)
[[ ${#capsules[@]} -eq 1 ]]
cp "${capsules[0]}" "$t/probe.noeb"
probe B B1 miss 29 "$fixture"
probe B B2 hit  29 "$fixture"
probe B Bfresh off 29 "$fixture" --no-cache
probe B Bbinary hit 29 "$t/probe.noeb"
for name in A2 B1 B2 Bfresh Bbinary; do cmp "$t/A1.ll" "$t/$name.ll"; done
if cmp -s "$t/A1.bin" "$t/Bfresh.bin"; then echo 'A = fresh B; invalid control' >&2; exit 1; fi
exit "$failed"
