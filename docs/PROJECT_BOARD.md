# Noesis (`Νόησις`) Master Project Board, Gap Analysis & `v1.0` Execution Plan

> [README](../README.md) | [简体中文](../README.zh-CN.md) | [Language Spec](SPEC.md) | [Roadmap (v0.1 → v1.0)](ROADMAP.md)
>
> **Live GitHub Control Plane**:
> [GitHub Project v2 Board (#5)](https://github.com/users/nightwhite/projects/5) ·
> [All Milestones (#1–#8)](https://github.com/nightwhite/noesis/milestones) ·
> [All 36 Tracked Issues](https://github.com/nightwhite/noesis/issues?q=is%3Aissue) ·
> [Pull Requests](https://github.com/nightwhite/noesis/pulls) ·
> [Done](https://github.com/nightwhite/noesis/issues?q=is%3Aissue+label%3A%22status%3Adone%22) ·
> [P0 Blockers](https://github.com/nightwhite/noesis/issues?q=is%3Aissue+is%3Aopen+label%3A%22priority%3Ap0%22)

This document mirrors the live [GitHub Project v2 Board (#5)](https://github.com/users/nightwhite/projects/5) for [`nightwhite/noesis`](https://github.com/nightwhite/noesis), tracking **8 Milestones (`#1`–`#8`)**, **5 Roadmap Epics (`#8`–`#12`)**, and **31 granular multi-worktree PR issues (`#1`–`#7` Done, `#20`–`#43` Planned)**—a total of **36 live GitHub Issues** organized with custom Project fields (`Status`, `Phase`, `Wave`, `Track`, `Priority`, `Size`).

---

## 1. Quantitative Gap Analysis: Current `v0.3.0` vs. Rust-Grade `v1.0`

**Bottom Line**: At `v0.3.0` (`16,175` total LOC across compiler, tests, and flagship `.noe` kernels; `48/48` tests passing; `0` external Cargo dependencies), Noesis is **~24% (`23.8%` weighted)** of the way to a Rust-grade, globally competitive `v1.0` systems language—and **`7 / 31` (`22.6%`)** of granular PR deliverables are merged. Crucially, the hardest **existential risk** has already been retired: we have proved experimentally that zero-`unsafe`, AI-native syntax can statically eliminate **275** inner-loop bounds checks and outperform `rustc -O3 -C target-cpu=native` across **7 distinct systems domains (`1.06x–9.84x`)**.

| # | Engineering Pillar | Weight | Current (`v0.3.0`) | Weighted Score | Already Proven in `main` | Still Missing for `v1.0` | Target Issues |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **1** | **Core Language & Type System** | 15% | **45%** | 6.75% | `!N1`/`!N2` dialects, scalars, `ro`/`mut` slices, `schema`, `soa_ro`/`soa_mut`, `col_ro`/`col_mut`, zero-unwind `res<T, E>`, `arena`, `split_mut`, `break_loop`/`continue_loop` | Single unified `NIR` (absorbing `!N1`), multi-file modules, monomorphized generics `<T>`, general payload `enum`/`match`, validated UTF-8 `str`, move-only `own<T>`, explicit `vec<T, Lanes>` | [#20](https://github.com/nightwhite/noesis/issues/20), [#21](https://github.com/nightwhite/noesis/issues/21), [#22](https://github.com/nightwhite/noesis/issues/22) |
| **2** | **Formal Prover & Soundness** | 15% | **40%** | 6.00% | 3,074 LOC prover (`src/sys/prover.rs`), `0` `unsafe`, linear alias exclusion, 275 eliminated bounds checks (`guard_pow2`, backward step, lookahead, conservation of span) | General Octagon/Presburger solver (replacing pattern-specific rules), cross-function `requires`/`ensures` contracts, `own<T>` exact-once consumption, differential soundness fuzzer + SMT (Z3) oracle | [#22](https://github.com/nightwhite/noesis/issues/22), [#27](https://github.com/nightwhite/noesis/issues/27), [#40](https://github.com/nightwhite/noesis/issues/40) |
| **3** | **Mid-End & Native Backends** | 20% | **20%** | 4.00% | C11-to-Clang `-O3 -march=native` backend with `__restrict__`, `cmov`, narrow-SIMD strip-mining beating `rustc -O3` on 7/7 workloads | Unified `NIR` + `.noeb` v2 codec, E-Graph equality-saturation superoptimizer, Tier-1 sub-ms Cranelift JIT (`< 2 ms`), Tier-2 direct LLVM IR backend + native linker (`x86_64`/`aarch64`/`wasm32`/`no_std`) removing Clang | [#20](https://github.com/nightwhite/noesis/issues/20), [#23](https://github.com/nightwhite/noesis/issues/23), [#24](https://github.com/nightwhite/noesis/issues/24), [#25](https://github.com/nightwhite/noesis/issues/25) |
| **4** | **Concurrency, Async & Runtime** | 15% | **5%** | 0.75% | Single-threaded library kernels (`par_for`/`par_reduce` emit SIMD hints only) | Work-stealing multi-core scheduler (Chase-Lev), compile-time data-race-free capture verifier, `atomic<T>`, OS PAL, zero-copy `io_uring`/`kqueue` async I/O + Arena coroutines | [#31](https://github.com/nightwhite/noesis/issues/31), [#32](https://github.com/nightwhite/noesis/issues/32), [#35](https://github.com/nightwhite/noesis/issues/35) |
| **5** | **Standard Library (`core` & `std`)** | 10% | **10%** | 1.00% | Prototype zero-`unsafe` kernels in `examples/sys/` (JSON, SwissTable, Quicksort, Binary Search, `@Q8` Rerank, Telemetry) | Generic `no_std` `noesis::core` (`arena_vec`, `swisstable`, `btree`, `sort`, `json_tape`, `lz4`, `blake3`, `utf8`, `q8_tensor`) & `noesis::std` (`net`, `fs`, `http`, `time`, `log`) | [#33](https://github.com/nightwhite/noesis/issues/33), [#34](https://github.com/nightwhite/noesis/issues/34), [#35](https://github.com/nightwhite/noesis/issues/35) |
| **6** | **AI-Native Toolchain & 5-LLM Proof** | 10% | **30%** | 3.00% | Static GBNF grammar (`noesis mask`), LLM prompt card, structured JSON diagnostics (`--diag json`) | Stateful register+type-aware `noesis-mask v2`, solver counterexample witnesses, AutoDiff + CMA-ES `noesis tune`, official `noesis-mcp` + agent `SKILL.md`, public 10-task × 5-LLM `Noesis-Bench` leaderboard | [#26](https://github.com/nightwhite/noesis/issues/26)–[#30](https://github.com/nightwhite/noesis/issues/30) |
| **7** | **Ecosystem, Packages & Polyglot FFI** | 10% | **15%** | 1.50% | `noesis ffi` (C header + Safe Rust wrapper), basic `noesis lens` text summary | BLAKE3 content-addressed module graph (`noesis.lock`), 1-command `noesis bind` (Rust Crate / Python Wheel / Node N-API / WASM), enterprise `noesis lens v2` audit certificates + pseudocode decompiler, production dogfooding | [#36](https://github.com/nightwhite/noesis/issues/36)–[#39](https://github.com/nightwhite/noesis/issues/39) |
| **8** | **Self-Hosting, Spec Freeze & Launch** | 5% | **15%** | 0.75% | Clean zero-dep Rust bootstrap compiler (`48/48` tests, 0 warnings), `SPEC.md`/`ROADMAP.md` | Stage-1 & Stage-2 self-hosting (`sha256(Stage-1) == sha256(Stage-2)`), frozen `v1.0` Spec + `.noeb` ABI conformance suite, signed cross-platform releases, docs/benchmark site & RFC governance | [#40](https://github.com/nightwhite/noesis/issues/40)–[#43](https://github.com/nightwhite/noesis/issues/43) |
| — | **Total Weighted Readiness** | **100%** | — | **23.8%** | **Existential performance & safety thesis proven** | **24 granular PRs remaining across `M4`–`M8` (`19 P0` + `5 P1`)** | **#20–#43** |

---

## 2. Milestone Overview (`M1` → `M8`) & Critical Path

```mermaid
flowchart LR
    M1["M1: v0.1 ✅<br/>Reflex Capsule"] --> M2["M2: v0.2 ✅<br/>Systems Core"]
    M2 --> M3["M3: v0.3 ✅<br/>Data & Memory (7/7 PRs)"]
    M3 --> M4W1["M4 Wave 1 🎯<br/>#20 NIR · #21 Generics · #22 Prover"]
    M4W1 --> M4W2["M4 Wave 2<br/>#23 E-Graph · #24 JIT · #25 LLVM"]
    M4W2 --> M5["M5: v0.5<br/>#26-#30 AI Toolchain & 5-LLM Bench"]
    M4W2 --> M6["M6: v0.7<br/>#31-#35 Parallel, io_uring & Stdlib"]
    M5 --> M7["M7: v0.9<br/>#36-#39 Packages & Polyglot Bind"]
    M6 --> M7
    M7 --> M8["M8: v1.0<br/>#40-#43 Fuzz, Self-Host & Launch"]
```

| # | Milestone | Target | Status | PR Progress | Core Exit Gate |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **#1** | [M1: v0.1 — Reflex Capsule Prototype](https://github.com/nightwhite/noesis/milestone/1) | `v0.1` | ✅ **Closed** | Shipped (`564ccf0`) | 227B `.noeb` pen-spinning capsule (-37.8% vs Python), 100% 256-drop numerical parity |
| **#2** | [M2: v0.2 — Post-Human Systems Core](https://github.com/nightwhite/noesis/milestone/2) | `v0.2` | ✅ **Closed** | Shipped (`c112199`) | `!N2` dialect beating `rustc -O3` across 4 systems domains (`1.14x–9.84x`), 0 `unsafe` |
| **#3** | [M3: v0.3 — Data, Memory & Zero-Unsafe Systems](https://github.com/nightwhite/noesis/milestone/3) | `v0.3` | ✅ **Closed** | **7 / 7** (`32f1947`) | `schema`/`soa`/`res`/`arena`/`split_mut` + JSON (`3.61x`), SwissTable (`1.22x–3.12x`), Quicksort (`1.06x–1.11x`) |
| **#4** | [M4: v0.4 — True Native LLVM/Cranelift Backend](https://github.com/nightwhite/noesis/milestone/4) | `v0.4` | 🎯 **Next Up** | **0 / 6** (+ Epic `#8`) | Unified `NIR`, modules/generics/enums, Presburger contracts, `< 2 ms` Cranelift JIT, Clang-free direct LLVM IR backend |
| **#5** | [M5: v0.5 — AI-Native Toolchain & 5-LLM Benchmark](https://github.com/nightwhite/noesis/milestone/5) | `v0.5` | 📋 **Open** | **0 / 5** (+ Epic `#9`) | Type-aware `noesis-mask v2`, witness diagnostics, `noesis tune`, `noesis-mcp`, public 5-LLM `Noesis-Bench` (`> 95%` pass@1) |
| **#6** | [M6: v0.7 — Concurrency, Async I/O & Stdlib](https://github.com/nightwhite/noesis/milestone/6) | `v0.7` | 📋 **Open** | **0 / 5** (+ Epic `#10`) | Work-stealing `par_for`, zero-copy `io_uring`/`kqueue` coroutines, `noesis::core`/`std`, HTTP+Vector-KV server beating `tokio`/`axum` |
| **#7** | [M7: v0.9 — Content-Addressed Packages & Polyglot FFI](https://github.com/nightwhite/noesis/milestone/7) | `v0.9` | 📋 **Open** | **0 / 4** (+ Epic `#11`) | BLAKE3 `noesis.lock`, 1-command `noesis bind` (Rust/Python/Node/C/WASM), enterprise `noesis lens v2`, live prod dogfooding |
| **#8** | [M8: v1.0 — Compiler Self-Hosting & Global Launch](https://github.com/nightwhite/noesis/milestone/8) | `v1.0` | 📋 **Open** | **0 / 4** (+ Epic `#12`) | Differential fuzzer + Z3 check, deterministic Stage-2 self-hosting (`noesisc`), frozen `v1.0` ABI & global launch |

---

## 3. GitHub Project `#5` Taxonomy (Custom Fields)

Every issue on [Project #5](https://github.com/users/nightwhite/projects/5) is tagged across 6 structured fields to support Kanban, Milestone, Track, and Swarm Wave views:

- **`Status`**: `Todo` · `In Progress` · `Done`
- **`Phase`**: `M3: v0.3` · `M4: v0.4` · `M5: v0.5` · `M6: v0.7` · `M7: v0.9` · `M8: v1.0`
- **`Wave`**: `Wave 1` · `Wave 2` · `Epic`
- **`Track`**: `Frontend` · `Prover` · `Compiler` · `Runtime` · `Stdlib` · `AI-Toolchain` · `Benchmark` · `Ecosystem`
- **`Priority`**: `P0 - Blocker` · `P1 - High` · `P2 - Polish`
- **`Size`**: `S (1-2d)` · `M (3-5d)` · `L (1-2w)` · `XL (2-4w)`

---

## 4. Complete 36-Issue Execution Plan (Synced with [Project #5](https://github.com/users/nightwhite/projects/5))

### ✅ M3 (`v0.3`) — Completed via 2-Wave Multi-Worktree Swarm (7/7 PRs Merged, 0 Merge Conflicts)

| Issue | PR | Wave | Track | Size | Status | Delivered Artifact & Benchmark Highlight |
| :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| [#1](https://github.com/nightwhite/noesis/issues/1) | [#13](https://github.com/nightwhite/noesis/pull/13) | Wave 1 | `Ecosystem` | `S` | ✅ `Done` | Codified `docs/ROADMAP.md`, `docs/PROJECT_BOARD.md` & bilingual README links |
| [#2](https://github.com/nightwhite/noesis/issues/2) | [#15](https://github.com/nightwhite/noesis/pull/15) | Wave 1 | `Prover` | `L` | ✅ `Done` | Linear `arena`/`arena_alloc`, `split_mut`, `guard_pow2`, `break_loop`/`continue_loop`, extended bounds prover (12 tests) |
| [#3](https://github.com/nightwhite/noesis/issues/3) | [#14](https://github.com/nightwhite/noesis/pull/14) | Wave 1 | `AI-Toolchain` | `M` | ✅ `Done` | `noesis mask` GBNF constrained-decoding grammar + `noesis check --diag json` machine diagnostics (11 tests) |
| [#4](https://github.com/nightwhite/noesis/issues/4) | [#17](https://github.com/nightwhite/noesis/pull/17) | Wave 2 | `Frontend` | `L` | ✅ `Done` | `schema`, `soa_ro`/`soa_mut`, per-column linear `col_ro`/`col_mut`, zero-unwind `res<T, E>` + Safe Rust `Result<T, E>` FFI (8 tests) |
| [#5](https://github.com/nightwhite/noesis/issues/5) | [#16](https://github.com/nightwhite/noesis/pull/16) | Wave 2 | `Benchmark` | `M` | ✅ `Done` | Zero-`unsafe` JSON structural tape parser (`2.65–3.32 GB/s`, **3.31x–3.61x** vs Safe Rust) |
| [#6](https://github.com/nightwhite/noesis/issues/6) | [#18](https://github.com/nightwhite/noesis/pull/18) | Wave 2 | `Benchmark` | `M` | ✅ `Done` | Zero-`unsafe` SWAR8 SwissTable (`101` BCs eliminated; **3.12x** vs Rust SipHash `HashMap`, **1.22x** vs Fair `hashbrown`) |
| [#7](https://github.com/nightwhite/noesis/issues/7) | [#19](https://github.com/nightwhite/noesis/pull/19) | Wave 2 | `Benchmark` | `M` | ✅ `Done` | Zero-`unsafe` Hybrid Quicksort (`146` BCs eliminated; **1.06x–1.11x** vs Rust `slice::sort_unstable` across all distributions) |

### 🎯 M4 (`v0.4`) — Unified NIR, Generics, Presburger Contracts & True Native Backends (Epic [#8](https://github.com/nightwhite/noesis/issues/8))

| Issue | Wave | Track | Priority | Size | Dependencies | Title & Concrete Deliverable |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| [#20](https://github.com/nightwhite/noesis/issues/20) | **Wave 1** | `Compiler` | `P0` | `L` | M3 | `[M4/PR-1]` Unified `NIR` (`src/nir/`) & `.noeb` v2 Binary Isomorphism (Absorbing `!N1` + inline `@Q8` cells) |
| [#21](https://github.com/nightwhite/noesis/issues/21) | **Wave 1** | `Frontend` | `P0` | `L` | M3 | `[M4/PR-2]` Multi-File Modules (`use`), Monomorphized Generics (`<T>`), Tagged `enum`/`match` & UTF-8 `str` |
| [#22](https://github.com/nightwhite/noesis/issues/22) | **Wave 1** | `Prover` | `P0` | `XL` | M3 | `[M4/PR-3]` Presburger/Octagon Linear Bounds Solver, `own<T>` Linear Ownership & Cross-Function `requires`/`ensures` Contracts |
| [#23](https://github.com/nightwhite/noesis/issues/23) | **Wave 2** | `Compiler` | `P1` | `L` | `#20` | `[M4/PR-4]` E-Graph Equality-Saturation Mid-End Superoptimizer & Auto-SoA Lowering over `NIR` |
| [#24](https://github.com/nightwhite/noesis/issues/24) | **Wave 2** | `Compiler` | `P0` | `XL` | `#20`–`#22` | `[M4/PR-5]` Tier-1 Sub-Millisecond Cranelift JIT Backend (`noesis run --jit`, `< 2 ms` compile latency) |
| [#25](https://github.com/nightwhite/noesis/issues/25) | **Wave 2** | `Compiler` | `P0` | `XL` | `#20`–`#23` | `[M4/PR-6]` Tier-2 Direct LLVM IR Backend & Multi-Target Native Linker (`x86_64`, `aarch64`, `wasm32-simd128`, `no_std`) |

### 📋 M5 (`v0.5`) — AI-Native Toolchain, Differentiable Tuning & 5-LLM Public Proof (Epic [#9](https://github.com/nightwhite/noesis/issues/9))

| Issue | Wave | Track | Priority | Size | Dependencies | Title & Concrete Deliverable |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| [#26](https://github.com/nightwhite/noesis/issues/26) | **Wave 1** | `AI-Toolchain` | `P0` | `L` | `#21` | `[M5/PR-1]` Type- & Register-Aware Stateful Token Constrained Decoder (`noesis-mask v2`) |
| [#27](https://github.com/nightwhite/noesis/issues/27) | **Wave 1** | `Prover` | `P0` | `M` | `#22` | `[M5/PR-2]` Counterexample-Witness Diagnostics (`--diag json v2`) for 1-Turn LLM Self-Healing |
| [#28](https://github.com/nightwhite/noesis/issues/28) | **Wave 1** | `AI-Toolchain` | `P1` | `L` | `#20`, `#24` | `[M5/PR-3]` Hybrid Differentiable Optimizer (`noesis tune`: Forward-Mode AutoDiff + CMA-ES) |
| [#29](https://github.com/nightwhite/noesis/issues/29) | **Wave 2** | `AI-Toolchain` | `P0` | `M` | `#24`, `#26`–`#28` | `[M5/PR-4]` Official `noesis-mcp` Server & Universal Coding Agent `SKILL.md` |
| [#30](https://github.com/nightwhite/noesis/issues/30) | **Wave 2** | `Benchmark` | `P0` | `L` | `#25`, `#27`, `#29` | `[M5/PR-5]` Public `Noesis-Bench` 10-Task × 5-LLM Zero-Shot Blind Evaluation Suite vs. Rust |

### 📋 M6 (`v0.7`) — Multi-Core Parallelism, Completion-Ring Async I/O & Core/Stdlib (Epic [#10](https://github.com/nightwhite/noesis/issues/10))

| Issue | Wave | Track | Priority | Size | Dependencies | Title & Concrete Deliverable |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| [#31](https://github.com/nightwhite/noesis/issues/31) | **Wave 1** | `Runtime` | `P0` | `XL` | `#22`, `#25` | `[M6/PR-1]` Data-Race-Free Work-Stealing Parallel Runtime (`par_for`, `par_reduce`, `par_join`) & `atomic<T>` |
| [#32](https://github.com/nightwhite/noesis/issues/32) | **Wave 1** | `Runtime` | `P0` | `XL` | `#22`, `#25` | `[M6/PR-2]` OS Platform Layer & Zero-Copy Completion-Ring Async I/O (`io_uring` / `kqueue`) + Arena Coroutines |
| [#33](https://github.com/nightwhite/noesis/issues/33) | **Wave 2** | `Stdlib` | `P0` | `L` | `#21`, `#25`, `#31` | `[M6/PR-3]` `noesis::core` (`no_std`: `arena_vec`, `swisstable`, `btree`, `sort`, `json_tape`, `lz4`, `blake3`, `utf8`, `q8_tensor`) |
| [#34](https://github.com/nightwhite/noesis/issues/34) | **Wave 2** | `Stdlib` | `P0` | `L` | `#32`, `#33` | `[M6/PR-4]` `noesis::std` Network, File & Protocol Standard Library (TCP/UDP, HTTP/1.1, Buffered FS, Clocks) |
| [#35](https://github.com/nightwhite/noesis/issues/35) | **Wave 2** | `Benchmark` | `P1` | `L` | `#31`–`#34` | `[M6/PR-5]` Flagship Server Showcase: Multi-Core Noesis HTTP/Vector-KV Service vs. Rust `tokio` + `axum` |

### 📋 M7 (`v0.9`) — Content-Addressed Packages, Polyglot `noesis bind` & Enterprise Trust (Epic [#11](https://github.com/nightwhite/noesis/issues/11))

| Issue | Wave | Track | Priority | Size | Dependencies | Title & Concrete Deliverable |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| [#36](https://github.com/nightwhite/noesis/issues/36) | **Wave 1** | `Ecosystem` | `P0` | `L` | `#20`, `#33` | `[M7/PR-1]` BLAKE3 Content-Addressed Module Graph & Deterministic Package Manager (`noesis.lock`) |
| [#37](https://github.com/nightwhite/noesis/issues/37) | **Wave 1** | `Ecosystem` | `P0` | `L` | `#25`, `#33` | `[M7/PR-2]` `noesis bind` Polyglot Zero-Copy Packager (Safe Rust Crate, Python Wheel, Node N-API, C, WASM) |
| [#38](https://github.com/nightwhite/noesis/issues/38) | **Wave 1** | `AI-Toolchain` | `P0` | `M` | `#22`, `#27` | `[M7/PR-3]` Enterprise `noesis lens v2`: Formal Audit Certificate & Human Pseudocode Decompiler |
| [#39](https://github.com/nightwhite/noesis/issues/39) | **Wave 1** | `Ecosystem` | `P1` | `M` | `#37`, `#38` | `[M7/PR-4]` Production Dogfooding: Embed Noesis Hot-Path Kernel in Live Rust/Python Project |

### 📋 M8 (`v1.0`) — Soundness Fuzzing, Stage-2 Self-Hosting, ABI Freeze & Global Launch (Epic [#12](https://github.com/nightwhite/noesis/issues/12))

| Issue | Wave | Track | Priority | Size | Dependencies | Title & Concrete Deliverable |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| [#40](https://github.com/nightwhite/noesis/issues/40) | **Wave 1** | `Prover` | `P0` | `L` | `#22`, `#24`, `#25` | `[M8/PR-1]` Differential Soundness Fuzzer & SMT (Z3) Equivalence Checker for Prover & Backends |
| [#41](https://github.com/nightwhite/noesis/issues/41) | **Wave 1** | `Compiler` | `P0` | `XL` | `#25`, `#33`, `#36` | `[M8/PR-2]` Stage-1 & Stage-2 Compiler Self-Hosting Bootstrap (`noesisc` in Noesis; `sha256` identity) |
| [#42](https://github.com/nightwhite/noesis/issues/42) | **Wave 2** | `Ecosystem` | `P0` | `M` | `#40`, `#41` | `[M8/PR-3]` `Noesis v1.0` Specification, `.noeb` Binary ABI Freeze & Conformance Test Suite |
| [#43](https://github.com/nightwhite/noesis/issues/43) | **Wave 2** | `Ecosystem` | `P1` | `M` | `#30`, `#35`, `#42` | `[M8/PR-4]` Global `v1.0` Launch Kit: Interactive Docs/Benchmark Site, Signed Release Binaries & RFC Governance |

---

## 5. Multi-Worktree Swarm Execution Protocol

1. **Wave-Gated Parallel Worktrees**: Every Wave launches 2–4 non-overlapping `git worktree` checkouts (`feat/m<X>-pr<Y>`) with strict file-ownership boundaries and isolated `CARGO_TARGET_DIR=$PWD/target` directories—preventing merge conflicts and build lock contention.
2. **Pre-PR Verification Gate**: Every PR must pass `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, and relevant native performance/soundness gates before merging.
3. **Live GitHub Project `#5` State Machine**: When a PR is opened, its Issue transitions to `In Progress`; when squash-merged (`Closes #<N>`), its Issue closes automatically, labels transition to `status:done`, Project `#5` status updates to `Done`, the worktree is pruned, and the Milestone closes once all constituent PRs ship.
