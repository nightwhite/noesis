# Paired evidence v1

This is an additive experimental baseline for three workloads, not a rewrite of the
historical leaderboard or a language-wide performance claim. The common protocol
and independent JSONL replay tool also cover compilation evidence. The runtime
corpus and source origin, exact inputs/goldens, bounds, ABI and timing policies are
committed in `v1/runtime_corpus.json`. Runtime registration is deliberately a
separate, host-specific file: an unregistered host, missing compiler or changed
tool/source digest must fail, not create a publishable score.

## Reproduce

Run from a clean checkout on Linux x86-64, with Python >=3.11, rustc, Cargo,
Clang 19 and host GNU linker. Build the pinned baseline Noesis revision
`f355b280d8d1e2618ce0884a8791224009fdbb82` from source in a separate checkout:
`cargo build --locked --release --bin noesis`. Do not use a debug compiler, a
different revision or a release package with unverifiable provenance.

Choose the actual CPU affinity and create a fresh host registration **before**
looking at timings. Do not overwrite an earlier registration. On a different
host, use a separate branch/run with a new registration. No generated timing
files belong in the source tree.

```sh
python3 -m unittest discover -s bench/evidence/tests -v
NOESIS=/absolute/path/to/pinned/release/noesis
CPU=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
python3 -m bench.evidence.preregister_runtime --noesis "$NOESIS" --cpu "$CPU" --out bench/evidence/v1/runtime.json
git add bench/evidence/v1/runtime.json
git commit -m 'bench: preregister runtime baseline on this host'
python3 -m bench.evidence.runtime --manifest bench/evidence/v1/runtime.json --mode smoke --noesis "$NOESIS" --out /tmp/noesis-runtime-smoke
python3 -m bench.evidence.replay --manifest bench/evidence/v1/runtime.json --raw /tmp/noesis-runtime-smoke/samples.jsonl --out /tmp/noesis-runtime-smoke/replayed.json
```

A successful smoke checks all three real full-size workloads (18 observations,
including 6 warmups). It is **never** headline eligible. The separate
`evidence-runtime-smoke.yml` read-only PR job builds the source-pinned compiler,
records a throwaway committed registration on the CI host and retains the raw
JSONL, logs, manifest and registration Git bundle as artifacts; it does not push
that registration or publish a speed result.

Only a dedicated stable machine with a pinned register and isolated benchmark
slot should run `--mode full` (3 warmup + 30 measured pairs per case). Keep all
records and logs, including failures, and independently replay with the exact
manifest. Compare only homogeneous class/mode on that machine. The initial v1
full-run baseline remains **pending** until eligible raw evidence is obtained
and independently reproduced. Tail resolution is limited to 30 paired samples;
the p99 is the maximum. Failed members invalidate their case and class/mode;
the raw data is retained.

## Boundaries

Ring and greedy compression use the same algorithms and layouts, verified with
full output bytes. Compiler setup is excluded; a shared driver calls each
verified native library once in a fresh process with equal initialized buffers.
The compiler tuning is **not identical**: Noesis requests preferred 512-bit
vectors, Rust uses its native cost model. Report this as same-algorithm/layout,
not isolated language effect. CSV is a separate whole-file optimized comparison
(spawn/read/scan/write/close/exit, warm input pages, no fsync); its quote parity
delimiter tape is not a general RFC CSV parser. Equal per-case geometric
aggregation does not pool CSV and in-memory cases.

The trusted host driver supplies aligned nonoverlapping initialized slices and
checks buffer canaries. Unsafe Rust is restricted to creating typed views at this
C boundary. Native Noesis uses the checked CLI LLVM build without cache or bypass.
The runner records driver-lifetime peak RSS and logical file bytes, not isolated
kernel-period memory or physical device I/O. No paid/external model trials or
historical results are modified.
