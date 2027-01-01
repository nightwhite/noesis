# Compile-to-verified-executable evidence (M13-3b)

This measures the direct Noesis LLVM CLI and direct rustc on three small Linux
x86-64 integer programs. It does **not** measure Cargo, self-host IR emission,
runtime throughput, all programs or language-wide speed. There is no full
performance result. A 10× target is not a result or a merge threshold.

The host-independent checked-in corpus is [v1/compile.json](v1/compile.json).
It pins source generator and per-file hashes, each edit and exit/streams, argv
templates, 120-second cumulative member wall budget and 2-GiB per-process address
space. It is deliberately **not** an eligible host registration. A run with it
exits nonzero and retains the entire failed cohort, without generating scores.

| Case | Registered edit | Base → edited exit |
| --- | --- | --- |
| sum10 | accumulator initial value 0 → 1 | 55 → 56 |
| scale | imported helper multiplier 2 → 3; main untouched | 14 → 21 |
| chain8 | deepest of seven imported helpers adds 2 instead of 1 | 232 → 248 |

All exits intentionally have empty stdout and stderr. The invalid copy returns a
bool from the same i64 function. Each side first builds and executes a base,
removes the output, preserves the source path and cache, installs the invalid
copy and must reject it with a type diagnostic and no artifact. Positive base
and edited copies also have separate untimed behavior preflights. An invalid
control blocks the entire run; its log is retained in controls.json.

| Mode | Before measured driver | Primary endpoint |
| --- | --- | --- |
| clean | base, empty build cache | driver spawn through linked file + exit |
| warm_noop | verified base, unchanged source, retained private cache | same |
| cold_edit | base source, empty cache, edit registered file only | same start through executed behavior assertion |
| warm_edit | verified base, retained cache, same edit | same start through executed behavior assertion |

All sides get a new private root per case/mode/phase/pair. No disk page-cache
flush. Priming is excluded from the latency but included in the per-member
budget. The measured executable path is emptied before every driver invocation,
including no-ops; an existing or stale output cannot stand in for a build.
Both clocks are recorded for successful runs, and only a verified fresh native
ELF executable or dynamic PIE with the expected observable behavior can score.
Probe, build and program argv/exits/streams, source and artifact digests, cache
file counts and the Noesis cache report are preserved. Rust incremental files
being present does not prove an individual query cache hit. Noesis prefers
512-bit vectors; rustc uses its native cost model and links the Rust runtime.
Host profile records the actual rustc driver behind any launcher, all loader-resolved
implementation libraries (including dynamic LLVM when present), linker, target and
linked standard library fingerprints. Missing or changed implementation identity
blocks the registered run. The common reducer independently checks both compile
clock values and their ordering; edit latency must equal verified-artifact time
and clean/no-op latency must equal driver time. Its compile-only dispatch preserves
the shared protocol bytes. The inherited runtime corpus's replay code hash changes
accordingly; previous runtime smoke refers to its own prior reducer digest. No claim
is made about compiler process-tree peak RSS or physical I/O: both are marked
unmeasured.

## Preregister, smoke, independently replay

Python 3.11+, Linux x86-64, Git, source-pinned release Noesis, native rustc,
Clang and a GNU-compatible linker are required. Run from a clean evidence
checkout on a host with the full toolchain installed. Use real absolute paths
and a new build/output/registration path each time. The common reference builder
checks clean source, builds the baseline with Cargo release/locked/offline,
records the actual compiler and produces a verifiable receipt. A debug binary,
ad hoc binary hash, different toolchain or unwritten registration is not enough.

~~~sh
set -eu
BASE=f355b280d8d1e2618ce0884a8791224009fdbb82
E=$(mktemp -d)
git worktree add --detach "$E/base" "$BASE"
python3 -m bench.evidence.build_reference --source "$E/base" --out "$E/reference"
NOESIS="$E/reference/target/release/noesis"
RUSTC="$(command -v rustc)"
CPU="$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')"
M=bench/evidence/v1/compile-host.json
python3 -m bench.evidence.compile_registration --receipt "$E/reference/receipt.json" \
  --noesis "$NOESIS" --rustc "$RUSTC" --cpu "$CPU" --kind smoke --out "$M"
git add "$M"
git commit -m 'bench: preregister compile smoke host'
python3 -m bench.evidence.compile_runner --manifest "$M" --mode smoke \
  --noesis "$NOESIS" --rustc "$RUSTC" --out "$E/run"
python3 -m bench.evidence.replay --manifest "$M" --raw "$E/run/samples.jsonl" \
  --out "$E/independent-summary.json"
python3 -m unittest discover -s bench/evidence/tests -v
~~~

If the runner fails, still replay and keep the manifest, reference receipt,
controls, provenance, raw records and both summaries. Never replace a failed
member. 3 cases × 4 modes × (1 warmup + 2 measured pairs) × 2 sides =
72 smoke observations, 48 measured. Smoke is never headline eligible.
Register full runs separately with --kind full --isolated-host only on a
dedicated stable host outside CI. Full uses three warmups and thirty measured
pairs per case/mode, seed 106. These 792 observations are not pooled across
scenarios, targets, hosts or tracks. No performance claim until independent
replay, rerun and review of actual full evidence.
