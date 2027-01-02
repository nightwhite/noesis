# SIMD receipt preflight (#141)

This stdlib-only reader checks a frozen registration against a supplied journal.
It does not run a benchmark, execute a binary, or decide whether a performance
budget passed. Run from the repository root with Python 3.11+:

```sh
python3 -m bench.evidence.simd_preflight --plan plan.json --plan-sha256 "$PIN" --raw receipts.jsonl
python3 -m unittest bench.evidence.tests.test_simd_preflight
```

Obtain `PIN` (SHA-256 of the **original file bytes**) from an independent,
pre-measurement registration, not from the receipt or a plan submitted alongside
it. Exit 0 with `structurally_consistent_only` means all records matched that
plan. The success summary identifies the exact plan and journal bytes by SHA-256.
Invalid inputs exit nonzero with a diagnostic and no success report.
The tests' `registration()`, `control_receipts()` and `recorded()` are executable
examples using **invented** source/fixture identities and counts, not evidence.

## Registration (one UTF-8 JSON object)

Fields are required; extra/duplicate keys are not accepted. All asset digests
below are lower-case SHA-256 hex. Source revisions are full lower-case Git SHAs.

* `schema: "simd-plan-v1"`; `sessions`: two distinct alphanumeric/underscore/hyphen
  IDs; `order_seed`, `input_seed`: nonnegative integer seeds.
* `provenance`: `driver`, `fixtures`, `oracle`, `profile`, `build`, `commands`,
  `reload`: digests of the fixed ABI driver, input corpus, independent oracle,
  machine/OS profile, release toolchain/flag manifest, replay commands, and
  first-call/reload procedure. Archive these actual files separately.
* `variants`: five roles, each with `revision` and separate `dot` and `q8`
  digests of the actual kernel ELF files. No dot digest may be used as a Q8
  digest in any role. Historical controls are pinned:
  `reference=f355b28`, `first_guard=4cba722`, `memo=d800539` and
  `safe=42710cd` (exact SHAs in the reader). PR #128's tested integrated head
  `42710cd` and its eventual merge `b75bcda` have the same Git tree. A source
  tree is **not** an ELF digest; hash each actual build. `candidate` is pinned
  by this registration. Same-kernel, byte-identical roles are listed together
  in `artifact_aliases`, not counted as independent binaries.
* `cells`: exactly `dot-{0,4,67}` and `q8-{1,8,64,2048}x{15,16,64,256}` (rows
  × width). Each has `input` (one fixed public-call input digest), `expected`
  (digest of the independently expected complete **one-call output**, scalar
  for dot, row-vector for Q8), and `calls: {"first": N, "steady": M}` (positive
  integer invocations per arm). Freeze unambiguous input/output serialization
  in the fixture/oracle manifest. The same input and result apply to each call.
  If `N>1`, each invocation in the first-call group must be first after a **fresh
  load**; the separate reload procedure must exclude build, load, setup, oracle
  and startup from the wall timer.
* `schedule`: 7,600 objects in frozen execution order, each like
  `{"id":"s1/steady/q8-8x16/current/7","first":"right"}`. ID parts are session,
  phase, cell, comparison, decimal block index 0–19 (no leading zero).
  For every session/phase/cell/comparison, record all 20 IDs once, with exactly
  10 left-first and 10 right-first. Across both sessions that is 40 paired
  blocks per comparison, not 40 independent hosts or 7,600 independent binaries.
  Generate and freeze the randomized interleaving **before** measurement. The
  reader checks exact journal order and balance; a seed and a balanced schedule
  do not establish how the schedule was chosen or prove random assignment.

| Comparison | Left | Right |
|---|---|---|
| before_guard | reference | first_guard |
| after_memo | reference | memo |
| historical | reference | candidate |
| current | safe | candidate |
| aa | safe | safe (same artifact, separate observation) |

## Receipt journal (UTF-8 JSON Lines)

The header is `{"schema":"simd-raw-v1","plan_sha256":"…","provenance":{…},"controls":{…}}`.
`provenance` repeats the recorded asset digests for exact comparison.
`controls` contains `safe` and `candidate`, each with `dot` and `q8` records.
Each record gives the corresponding `artifact`, an archived `log_sha256`, and
the boolean `native_vector_witness` (dot) or `native_output` (Q8). Its `guests`
maps each of `Haswell`, `Haswell,-xsave`, and `qemu64` to
`{"no_library":true,"scalar_output":true}`. All claimed outcomes must be exactly
JSON true. These are correctness receipts, not timing records. Never run the
known-unsafe historical reference on feature-ineligible machines.

One line per registered pair follows, with no blank/extra lines. Example
**shape** (two observations required; abbreviated here):

```json
{"id":"s1/steady/q8-8x16/current/7","observations":[{"id":"s1/steady/q8-8x16/current/7","side":"right","role":"candidate","revision":"…","artifact":"…","input":"…","output":"…","validated_elements":32,"unit":"wall_ns","elapsed":144,"calls":4,"rows":32},{"id":"s1/steady/q8-8x16/current/7","side":"left","role":"safe","revision":"…","artifact":"…","input":"…","output":"…","validated_elements":32,"unit":"wall_ns","elapsed":80,"calls":4,"rows":32}]}
```

`elapsed` is positive integer total wall nanoseconds for the stated number of
public calls. `rows` is **total** Q8 rows across all calls, null for dot.
`output` attests the full one-call result expected on every repetition;
`validated_elements` counts every checked element across **all** calls
(`calls × rows/call` for Q8, `calls` for dot even at length zero). A file
producer must validate every observed output, not just repeat the golden hash.
The reader cannot independently verify that from these declarations.

Add `--show-pair s1/steady/q8-8x16/current/7` to display that pair's exact
signed **right minus left** differences as rational strings, even when the
right side ran first. In the example: (144−80)/4 = 16 ns/call and
(144−80)/32 = 2 ns/row. It is not an aggregate, confidence interval or
performance verdict. For dot the per-row difference is null.

## Explicit non-claims

Hashes and control booleans are declarations, not authenticated execution or
independent checks of elapsed time, every output byte, guest traces, physical
host eligibility, build provenance, randomization, first-load isolation, or
A/A precision. Even unequal elapsed values from identical A/A binaries can
pass **structural** checks. Review and reproduce the archived artifacts,
control logs, trace/oracle data and raw samples independently. This tool does
not grant a budget, classify a regression, verify the four-kernel safety
suite, or satisfy #141's timing, statistical or independent-replay gates.
