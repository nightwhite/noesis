# Noesis-Bench: 10-Task × 5-LLM Systems Benchmark Leaderboard

> **Scientific Integrity & Evaluation Mode Disclosure**
> - **Evaluation Mode**: `offline-deterministic-simulation`
> - **Host-Measured Metrics (100% REAL on this machine)**: Static `0 unsafe` verification, eliminated runtime bounds checks (`verify_sys_module`), `MaskEngine` stateful BPE token replay acceptance, `--diag json v2` 1-turn self-healing repair rates across all 50 structured defect cases (10 tasks × 5 LLM profiles), `cl100k`-calibrated BPE token counts, and native Direct LLVM 18 IR (`-O3 -march=native`) / Tier-1 JIT runtime throughput vs. `rustc -O3 -C target-cpu=native`.
> - **Live 5-LLM Remote API Status**: Not executed in offline deterministic mode (zero fabricated API telemetry). Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, and/or `DASHSCOPE_API_KEY` and run with `--live` to record live remote zero-shot trials.

## Host Environment

| Property | Measured Value |
| :--- | :--- |
| **Suite Version** | `0.5.0-m5` |
| **Host CPU** | `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz` (4 logical cores) |
| **OS / Arch** | `linux` / `x86_64` |
| **Rust Compiler** | `rustc 1.100.0 (0ef1bc386 2026-11-09)` |
| **LLVM Backend Driver** | `Ubuntu clang version 18.1.3 (1ubuntu1)` |
| **Build Profile** | `release` (`RUSTFLAGS="-C target-cpu=native"`, quick=false) |

## Headline Summary

| Metric | Measured Result |
| :--- | :--- |
| **Numerical / Structural Parity vs. Rust** | **10 / 10 (100% Exact)** |
| **Geometric-Mean Speedup vs. Safe Rust** | **1.87x** (Median: **1.34x**) |
| **Static Memory Safety (`unsafe` Blocks)** | **0 `unsafe`** (0 runtime bounds checks across all 10 tasks) |
| **Statically Eliminated Bounds Checks** | **310** proven loads/stores/`q8_ld` |
| **`MaskEngine` Stateful BPE Acceptance** | **100.00%** across all 10 tasks |
| **`--diag json v2` 1-Turn Self-Healing** | **50 / 50 (100.0%)** across 5 LLM defect profiles |

## 1. Native Runtime Throughput vs. Safe Rust (`-O3 -C target-cpu=native`)

| # | Task | Domain | Workload | Noesis (µs) | Rust (µs) | Noesis Throughput | Rust Throughput | Speedup | Parity |
| :-: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :-: |
| 1 | `json_parser` | Parsing / SIMD | 4.00 MiB nested JSON (642437 tokens) | 1486.4 | 5071.9 | 2690.9 MB/s | 788.6 MB/s | **3.41x** | PASS |
| 2 | `swisstable` | Hash Tables / KV | 262144 slots (50% load), 524288 mixed lookups | 4836.5 | 5812.5 | 108.4 Mops/s | 90.2 Mops/s | **1.20x** | PASS |
| 3 | `quicksort` | Sorting / Algorithms | 131072 uniform random u64 keys | 1865.4 | 1975.2 | 70.3 Mops/s | 66.4 Mops/s | **1.06x** | PASS |
| 4 | `lz4_compress` | Compression / Streams | 1.00 MiB telemetry (13.16x compression) | 857.5 | 1010.6 | 1166.2 MB/s | 989.6 MB/s | **1.18x** | PASS |
| 5 | `hnsw_rerank` | AI / Vector Search | 4096 × 256 @Q8 dot products | 76.0 | 694.9 | 13789.3 Mops/s | 1509.0 Mops/s | **9.14x** | PASS |
| 6 | `btree_lookup` | Databases / Indexing | 65536 sorted keys, 131072 lookups | 3221.1 | 3681.4 | 40.7 Mops/s | 35.6 Mops/s | **1.14x** | PASS |
| 7 | `ringbuffer` | Concurrency / Queues | 1048576 msgs (cap=1024, burst=64) | 1073.5 | 1139.2 | 976.8 Mops/s | 920.4 Mops/s | **1.06x** | PASS |
| 8 | `ray_sphere` | 3D Graphics / SIMD | 1048576 rays (274901 sphere hits) | 1145.1 | 1703.8 | 915.7 Mops/s | 615.4 Mops/s | **1.49x** | PASS |
| 9 | `csv_scanner` | Data Engineering / SIMD | 4.00 MiB RFC 4180 CSV (64528 rows) | 1107.1 | 2998.0 | 3613.0 MB/s | 1334.2 MB/s | **2.71x** | PASS |
| 10 | `dex_reflex` | Robotics / Control | 2048 episodes × 48×22 joint commands (2162688 cmds) | 895.2 | 2079.9 | 2415.9 Mops/s | 1039.8 Mops/s | **2.32x** | PASS |

## 2. Static Safety, `MaskEngine` Constrained Decoding & `cl100k` BPE Token Cost

| # | Task | `unsafe` | 0-BC Proved | `MaskEngine` BPE Accepted | Noesis Code Toks | Rust Code Toks | SLOC (N / R) | LLVM Compile (ms) |
| :-: | :--- | :-: | ---: | ---: | ---: | ---: | :-: | ---: |
| 1 | `json_parser` | 0 | 6 | 3212/3212 (100.0%) | 2564 | 246 | 276 / 25 | 148.7 |
| 2 | `swisstable` | 0 | 101 | 7893/7893 (100.0%) | 7250 | 412 | 697 / 45 | 169.6 |
| 3 | `quicksort` | 0 | 146 | 11339/11339 (100.0%) | 8436 | 26 | 844 / 3 | 437.5 |
| 4 | `lz4_compress` | 0 | 19 | 1682/1682 (100.0%) | 1680 | 759 | 168 / 57 | 177.5 |
| 5 | `hnsw_rerank` | 0 | 3 | 244/244 (100.0%) | 243 | 223 | 24 / 26 | 90.6 |
| 6 | `btree_lookup` | 0 | 15 | 1079/1079 (100.0%) | 1076 | 85 | 111 / 9 | 113.5 |
| 7 | `ringbuffer` | 0 | 4 | 397/397 (100.0%) | 396 | 293 | 44 / 33 | 112.8 |
| 8 | `ray_sphere` | 0 | 7 | 576/576 (100.0%) | 574 | 412 | 57 / 44 | 105.0 |
| 9 | `csv_scanner` | 0 | 4 | 1131/1131 (100.0%) | 1130 | 223 | 120 / 23 | 119.7 |
| 10 | `dex_reflex` | 0 | 5 | 654/654 (100.0%) | 653 | 817 | 48 / 42 | 108.1 |

## 3. 5-LLM Evaluation Matrix (`--diag json v2` 1-Turn Self-Healing & Live API Harness)

| LLM Family | Default Model | Evaluated Defect Profile | Cases | Caught | Witnesses | Patches | 1-Turn Repaired | Mask-Valid | Live API Env |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **GPT** | `gpt-4.1` | E3001 Missing Slice/Cursor Guard | 10 | 10 | 10 | 10 | **10 / 10 (100%)** | 10 / 10 | `OPENAI_API_KEY` (unset) |
| **Claude** | `claude-sonnet-4-20250514` | E3001 Missing Pow2/2D/Window Guard | 10 | 10 | 10 | 10 | **10 / 10 (100%)** | 10 / 10 | `ANTHROPIC_API_KEY` (unset) |
| **Gemini** | `gemini-2.5-pro` | E3005 Unproven Callee Contract | 10 | 10 | 10 | 10 | **10 / 10 (100%)** | 10 / 10 | `GEMINI_API_KEY` (unset) |
| **DeepSeek** | `deepseek-chat` | E3004/E3002 Mutability & Alias Violation | 10 | 10 | 0 | 10 | **10 / 10 (100%)** | 10 / 10 | `DEEPSEEK_API_KEY` (unset) |
| **Qwen** | `qwen-coder-plus` | E3001/E3006 Q8/Reduce/Own-Leak Defect | 10 | 10 | 7 | 10 | **10 / 10 (100%)** | 10 / 10 | `DASHSCOPE_API_KEY` (unset) |

## Methodology & Fairness Notes

- **`json_parser`** (JSON Structural Tape Scanner): Flagship `examples/sys/json_parser.noe` (64-byte SIMD bitmask + lagging-cursor tail) vs. idiomatic Safe Rust byte state machine. Parity: _exact tape parity on all 642437 structural offsets_.
- **`swisstable`** (SWAR8 SwissTable Batch Lookup): From-scratch zero-`unsafe` `examples/sys/swisstable.noe` vs. Rust `std::collections::HashMap` with identical `FibHasher` (note: `std` `HashMap` uses `unsafe` internally via `hashbrown`). Parity: _exact lookup parity (262064/524288 hits matched)_.
- **`quicksort`** (In-Place Hybrid Quicksort (u64)): From-scratch zero-`unsafe` `examples/sys/quicksort.noe` vs. Rust `slice::sort_unstable` (note: `core::slice::sort` delegates to `unsafe` intrinsics internally). Parity: _bit-exact sorted parity on all 131072 u64 elements_.
- **`lz4_compress`** (LZ4-Style Hash-Table Block Compressor): Bit-for-bit identical greedy LZ4-style hash-table algorithm on both sides; verified lossless via round-trip decompression. Parity: _byte-exact stream parity (79697 B) & 100% lossless round-trip decode_.
- **`hnsw_rerank`** (@Q8 Vector-DB / HNSW Batch Reranker): Flagship `q8_batch_rerank` from `examples/sys/systems_kernels.noe` (2D affine 0-BC proof + auto-vectorized AVX-512 FMA) vs. idiomatic Safe Rust nested loop. Parity: _all 4096 scores match (max_abs_err=8.58e-6)_.
- **`btree_lookup`** (Branchless Sorted B-Tree Batch Lookup): Flagship 4-way lockstep MLP `branchless_lower_bound_batch` from `examples/sys/systems_kernels.noe` vs. idiomatic Rust `slice::partition_point`. Parity: _exact lower-bound sum parity (4292646921)_.
- **`ringbuffer`** (SPSC Power-of-Two RingBuffer Batch): Identical burst SPSC power-of-two ring protocol with wraparound cursors; Noesis eliminates all ring-index bounds checks via `guard_pow2`. Parity: _exact FIFO & checksum parity (0x2b50fb1599460e09)_.
- **`ray_sphere`** (3D SoA Ray-Sphere Batch Intersection): First-class Noesis `schema` + `soa_ro<Ray>` columnar SIMD layout vs. idiomatic Safe Rust AoS `struct RayAoS` slice. Parity: _exact hit count (274901) & distance parity (max_abs_err=0.00e0)_.
- **`csv_scanner`** (RFC 4180 CSV Quote-Aware Scanner): 64-byte SIMD prefix-XOR RFC 4180 quote parity bitmask scanner in Noesis vs. idiomatic Safe Rust byte state machine. Parity: _exact tape parity (64528 rows, 387167 delimiters)_.
- **`dex_reflex`** (Unitree DEX5-S @Q8 Reflex Controller): Wraps exact `@Q8` cell from `examples/dex_pen_spin.noe`; verified across Direct LLVM 18 IR, Tier-1 `JitModule`, `NirInterp` (`!N1`), and idiomatic Safe Rust. Parity: _4-way parity LLVM/JIT/NirInterp/Rust (max_err=9.82e-8 rad, JIT=63µs)_.

## Reproducing This Leaderboard

```bash
# Full native host benchmark & regenerate LEADERBOARD.md + results.json
RUSTFLAGS="-C target-cpu=native" cargo run --release --example noesis_bench -- --write-leaderboard

# Quick smoke benchmark (~seconds)
cargo run --release --example noesis_bench -- --quick

# Optional live 5-LLM zero-shot API evaluation (requires one or more API keys)
OPENAI_API_KEY=... ANTHROPIC_API_KEY=... GEMINI_API_KEY=... DEEPSEEK_API_KEY=... DASHSCOPE_API_KEY=... \
  RUSTFLAGS="-C target-cpu=native" cargo run --release --example noesis_bench -- --live --write-leaderboard
```
