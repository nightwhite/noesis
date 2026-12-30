# Noesis Live Project Board & Milestone Tracker

> [README](../README.md) | [简体中文](../README.zh-CN.md) | [Language Spec](SPEC.md) | [Roadmap (v0.1 → v1.0)](ROADMAP.md)
>
> **Live GitHub Links**:
> [GitHub Project v2 Board (#5)](https://github.com/users/nightwhite/projects/5) ·
> [All Milestones](https://github.com/nightwhite/noesis/milestones) ·
> [Issues](https://github.com/nightwhite/noesis/issues) ·
> [Pull Requests](https://github.com/nightwhite/noesis/pulls) ·
> [Done](https://github.com/nightwhite/noesis/issues?q=is%3Aissue+label%3A%22status%3Adone%22) ·
> [Todo](https://github.com/nightwhite/noesis/issues?q=is%3Aissue+label%3A%22status%3Atodo%22)

This board mirrors the live [GitHub Project v2 Board (#5)](https://github.com/users/nightwhite/projects/5) tracking Milestones `#1`–`#8` and Issues `#1`–`#12` in [`nightwhite/noesis`](https://github.com/nightwhite/noesis).

---

## 1. Milestone Progress (`M1` → `M8`)

| # | Milestone | Version | Status | Scope Summary | Tracked Issues |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **#1** | [M1: v0.1 — Reflex Capsule Prototype](https://github.com/nightwhite/noesis/milestone/1) | `v0.1` | ✅ **Closed** | Prefix Polish SSA (`!N1`), inline `@Q8` Reflex Cells, 227B `.noeb` binary capsule, fuel-metered HL telemetry VM | Shipped (`564ccf0`) |
| **#2** | [M2: v0.2 — Post-Human Systems Core](https://github.com/nightwhite/noesis/milestone/2) | `v0.2` | ✅ **Closed** | `!N2` general systems dialect, linear `ro`/`mut` alias verifier, 5 symbolic bounds theorems, Clang AVX-512 backend beating `rustc -O3` (`1.14x–9.84x`) | Shipped (`c112199`) |
| **#3** | [M3: v0.3 — Data, Memory & Zero-Unsafe Systems](https://github.com/nightwhite/noesis/milestone/3) | `v0.3` | ✅ **Closed** | `schema`/`soa<Schema>`, zero-unwind `res<T, E>`, linear `arena` & `split_mut`, Presburger prover, GBNF mask + JSON diagnostics, and 3 flagship systems benchmarks beating Rust | [#1](https://github.com/nightwhite/noesis/issues/1)–[#7](https://github.com/nightwhite/noesis/issues/7) (7/7 PRs merged) |
| **#4** | [M4: v0.4 — True Native LLVM/Cranelift Backend](https://github.com/nightwhite/noesis/milestone/4) | `v0.4` | 🎯 **Next Up** | Unified `NIR` (absorbing `!N1`), E-Graph superoptimizer, Cranelift sub-ms JIT, direct LLVM IR backend (zero external Clang dependency) | [#8](https://github.com/nightwhite/noesis/issues/8) |
| **#5** | [M5: v0.5 — AI-Native Toolchain & 5-LLM Benchmark](https://github.com/nightwhite/noesis/milestone/5) | `v0.5` | 📋 **Open** | Token-level `noesis-mask`, AutoDiff + CMA-ES `noesis tune`, `noesis-mcp`, public `Noesis-Bench` across GPT/Claude/Gemini/DeepSeek/Qwen | [#9](https://github.com/nightwhite/noesis/issues/9) |
| **#6** | [M6: v0.7 — Concurrency, Async I/O & Stdlib](https://github.com/nightwhite/noesis/milestone/6) | `v0.7` | 📋 **Open** | Data-race-free work-stealing `par_for`/`par_reduce`, arena coroutines over `io_uring`/`kqueue`, `noesis::core` & `noesis::std` | [#10](https://github.com/nightwhite/noesis/issues/10) |
| **#7** | [M7: v0.9 — Content-Addressed Packages & Polyglot FFI](https://github.com/nightwhite/noesis/milestone/7) | `v0.9` | 📋 **Open** | BLAKE3 semantic-hash module graph, `noesis bind` (Safe Rust Crate, Python Wheel, Node N-API, WASM), interactive `noesis lens` | [#11](https://github.com/nightwhite/noesis/issues/11) |
| **#8** | [M8: v1.0 — Compiler Self-Hosting & Global Launch](https://github.com/nightwhite/noesis/milestone/8) | `v1.0` | 📋 **Open** | Stage-2 self-hosted `noesisc` written in Noesis, frozen `v1.0` language & `.noeb` ABI specification, public global launch | [#12](https://github.com/nightwhite/noesis/issues/12) |

---

## 2. Live Kanban Board (Synced with [Project #5](https://github.com/users/nightwhite/projects/5))

### Done — `M3 (v0.3)` Completed via 2-Wave Multi-Worktree Swarm (7/7 PRs Merged, 0 Merge Conflicts)

| Issue | PR | Wave | Area Labels | Status | Delivered Artifact & Benchmark Highlight |
| :---: | :---: | :---: | :--- | :---: | :--- |
| [#1](https://github.com/nightwhite/noesis/issues/1) | [#13](https://github.com/nightwhite/noesis/pull/13) | Wave 1 | `area:docs` | ✅ `Done` | Codified `docs/ROADMAP.md`, `docs/PROJECT_BOARD.md` & bilingual README links |
| [#2](https://github.com/nightwhite/noesis/issues/2) | [#15](https://github.com/nightwhite/noesis/pull/15) | Wave 1 | `area:memory`, `area:prover`, `area:codegen` | ✅ `Done` | Linear `arena` / `arena_alloc`, `split_mut`, `guard_pow2`, `break_loop`/`continue_loop`, Presburger bounds prover (`tests/memory_prover.rs`, 12 tests) |
| [#3](https://github.com/nightwhite/noesis/issues/3) | [#14](https://github.com/nightwhite/noesis/pull/14) | Wave 1 | `area:ai-toolchain` | ✅ `Done` | `noesis mask` GBNF constrained-decoding grammar + `noesis check --diag json` machine counterexample diagnostics (`tests/ai_toolchain.rs`, 11 tests) |
| [#4](https://github.com/nightwhite/noesis/issues/4) | [#17](https://github.com/nightwhite/noesis/pull/17) | Wave 2 | `area:frontend`, `area:memory`, `area:codegen` | ✅ `Done` | `schema`, `soa_ro`/`soa_mut`, per-column linear `col_ro`/`col_mut`, zero-unwind `res<T, E>` + `try_ret` + Safe Rust `Result<T, E>` FFI (`tests/schema_soa_res.rs`, 8 tests) |
| [#5](https://github.com/nightwhite/noesis/issues/5) | [#16](https://github.com/nightwhite/noesis/pull/16) | Wave 2 | `area:bench` | ✅ `Done` | Zero-`unsafe` zero-copy JSON structural parser (`2.65–3.32 GB/s`, **3.31x–3.61x** vs Safe Rust, 100% tape parity) |
| [#6](https://github.com/nightwhite/noesis/issues/6) | [#18](https://github.com/nightwhite/noesis/pull/18) | Wave 2 | `area:bench` | ✅ `Done` | Zero-`unsafe` SWAR8 SwissTable (`101` bounds checks eliminated; lookup **3.12x** vs Rust SipHash `HashMap`, **1.22x** vs Fair identical-hash `hashbrown`) |
| [#7](https://github.com/nightwhite/noesis/issues/7) | [#19](https://github.com/nightwhite/noesis/pull/19) | Wave 2 | `area:bench` | ✅ `Done` | Zero-`unsafe` in-place Hybrid Quicksort + Sorting Networks (`146` bounds checks eliminated; **1.06x–1.11x** vs Rust `slice::sort_unstable` across all distributions) |

### Todo — Upcoming Milestones (`M4` → `M8`)

| Issue | Milestone | Area Labels | Status | Epic Title |
| :---: | :---: | :--- | :---: | :--- |
| [#8](https://github.com/nightwhite/noesis/issues/8) | [M4](https://github.com/nightwhite/noesis/milestone/4) | `epic`, `area:codegen` | 📋 `Todo` | `[M4 Epic]` Unified NIR, E-Graph Superoptimizer, Cranelift JIT & Direct LLVM IR Backend |
| [#9](https://github.com/nightwhite/noesis/issues/9) | [M5](https://github.com/nightwhite/noesis/milestone/5) | `epic`, `area:bench`, `area:ai-toolchain` | 📋 `Todo` | `[M5 Epic]` Noesis-Bench 5-LLM Zero-Shot Leaderboard, AutoDiff `noesis tune` & `noesis-mcp` |
| [#10](https://github.com/nightwhite/noesis/issues/10) | [M6](https://github.com/nightwhite/noesis/milestone/6) | `epic`, `area:memory`, `area:codegen` | 📋 `Todo` | `[M6 Epic]` Data-Race-Free Parallel Runtime, Arena Async Coroutines (`io_uring`/`kqueue`) & Core/Stdlib |
| [#11](https://github.com/nightwhite/noesis/issues/11) | [M7](https://github.com/nightwhite/noesis/milestone/7) | `epic`, `area:codegen` | 📋 `Todo` | `[M7 Epic]` BLAKE3 Content-Addressed Module Graph & `noesis bind` Polyglot Packager |
| [#12](https://github.com/nightwhite/noesis/issues/12) | [M8](https://github.com/nightwhite/noesis/milestone/8) | `epic`, `area:frontend`, `area:prover`, `area:codegen` | 📋 `Todo` | `[M8 Epic]` Stage-2 Compiler Self-Hosting, `v1.0` ABI Freeze & Global Launch |

---

## 3. Multi-Worktree Swarm Execution Workflow

1. **Isolated Git Worktree per Issue**: Every worker runs in its own `git worktree` checkout on a dedicated `feat/*` branch with strict file ownership and an isolated `CARGO_TARGET_DIR`, ensuring zero merge conflicts across parallel PR waves.
2. **Pre-PR Gate**: Every PR passes `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, and head-to-head native benchmarks before review.
3. **PR Merge & Live Project v2 Sync**: Coordinator reviews and squash-merges each PR (`Closes #<N>`), transitions Issue labels to `status:done`, updates [GitHub Project #5](https://github.com/users/nightwhite/projects/5), prunes the worktree, and closes the milestone once all constituent issues ship.
