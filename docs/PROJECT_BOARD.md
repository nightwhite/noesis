# Noesis Live Project Board & Milestone Tracker

> [README](../README.md) | [简体中文](../README.zh-CN.md) | [Language Spec v0.2](SPEC.md) | [Roadmap (v0.1 → v1.0)](ROADMAP.md)
>
> **Live GitHub Links**:
> [All Milestones](https://github.com/nightwhite/noesis/milestones) ·
> [Open Issues](https://github.com/nightwhite/noesis/issues) ·
> [Open PRs](https://github.com/nightwhite/noesis/pulls) ·
> [Todo](https://github.com/nightwhite/noesis/issues?q=is%3Aissue+label%3A%22status%3Atodo%22) ·
> [In Progress](https://github.com/nightwhite/noesis/issues?q=is%3Aissue+label%3A%22status%3Ain-progress%22) ·
> [In Review](https://github.com/nightwhite/noesis/issues?q=is%3Aissue+label%3A%22status%3Ain-review%22) ·
> [Done](https://github.com/nightwhite/noesis/issues?q=is%3Aissue+label%3A%22status%3Adone%22)

This board tracks the live execution of the [Noesis v1.0 Endgame Roadmap](ROADMAP.md) across GitHub Milestones `#1`–`#8` and Issues `#1`–`#12` in [`nightwhite/noesis`](https://github.com/nightwhite/noesis).

---

## 1. Milestone Progress (`M1` → `M8`)

| # | Milestone | Version | Status | Scope Summary | Tracked Issues |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **#1** | [M1: v0.1 — Reflex Capsule Prototype](https://github.com/nightwhite/noesis/milestone/1) | `v0.1` | ✅ **Closed** | Prefix Polish SSA (`!N1`), inline `@Q8` Reflex Cells, 227B `.noeb` binary capsule, fuel-metered HL telemetry VM | Shipped (`564ccf0`) |
| **#2** | [M2: v0.2 — Post-Human Systems Core](https://github.com/nightwhite/noesis/milestone/2) | `v0.2` | ✅ **Closed** | `!N2` general systems dialect, linear `ro`/`mut` alias verifier, 5 symbolic bounds theorems, Clang AVX-512 backend beating `rustc -O3` (`1.14x–9.84x`) | Shipped (`c112199`) |
| **#3** | [M3: v0.3 — Data, Memory & Zero-Unsafe Systems](https://github.com/nightwhite/noesis/milestone/3) | `v0.3` | 🎯 **Open (Active)** | `schema`/`soa<Schema>`, `enum`/`res<T, E>`, linear `arena` & `split_mut`, extended Presburger prover, GBNF mask & JSON diagnostics, 3 flagship benchmarks | [#1](https://github.com/nightwhite/noesis/issues/1)–[#7](https://github.com/nightwhite/noesis/issues/7) |
| **#4** | [M4: v0.4 — True Native LLVM/Cranelift Backend](https://github.com/nightwhite/noesis/milestone/4) | `v0.4` | 📋 **Open** | Unified `NIR` (absorbing `!N1`), E-Graph superoptimizer, Cranelift sub-ms JIT, direct LLVM IR backend (zero external Clang dependency) | [#8](https://github.com/nightwhite/noesis/issues/8) |
| **#5** | [M5: v0.5 — AI-Native Toolchain & 5-LLM Benchmark](https://github.com/nightwhite/noesis/milestone/5) | `v0.5` | 📋 **Open** | Token-level `noesis-mask`, AutoDiff + CMA-ES `noesis tune`, `noesis-mcp`, public `Noesis-Bench` across GPT/Claude/Gemini/DeepSeek/Qwen | [#9](https://github.com/nightwhite/noesis/issues/9) |
| **#6** | [M6: v0.7 — Concurrency, Async I/O & Stdlib](https://github.com/nightwhite/noesis/milestone/6) | `v0.7` | 📋 **Open** | Data-race-free work-stealing `par_for`/`par_reduce`, arena coroutines over `io_uring`/`kqueue`, `noesis::core` & `noesis::std` | [#10](https://github.com/nightwhite/noesis/issues/10) |
| **#7** | [M7: v0.9 — Content-Addressed Packages & Polyglot FFI](https://github.com/nightwhite/noesis/milestone/7) | `v0.9` | 📋 **Open** | BLAKE3 semantic-hash module graph, `noesis bind` (Safe Rust Crate, Python Wheel, Node N-API, WASM), interactive `noesis lens` | [#11](https://github.com/nightwhite/noesis/issues/11) |
| **#8** | [M8: v1.0 — Compiler Self-Hosting & Global Launch](https://github.com/nightwhite/noesis/milestone/8) | `v1.0` | 📋 **Open** | Stage-2 self-hosted `noesisc` written in Noesis, frozen `v1.0` language & `.noeb` ABI specification, public global launch | [#12](https://github.com/nightwhite/noesis/issues/12) |

---

## 2. Live Kanban Board

### Active Wave 1 — In Progress (`M3` Parallel Swarm Worktrees)

These three non-overlapping tracks run concurrently in isolated `git worktree` checkouts with strict file ownership so Wave 1 merges cleanly with zero conflicts:

| Issue | Milestone | Branch | Area Labels | Status | Summary |
| :---: | :---: | :--- | :--- | :---: | :--- |
| [#1](https://github.com/nightwhite/noesis/issues/1) | [M3](https://github.com/nightwhite/noesis/milestone/3) | `feat/roadmap-board` | `area:docs` | 🚧 `status:in-progress` → 👀 `status:in-review` | `[M3/PR-1]` Codify v1.0 Endgame Roadmap (`docs/ROADMAP.md`), Live Project Board (`docs/PROJECT_BOARD.md`), and bilingual README navigation |
| [#2](https://github.com/nightwhite/noesis/issues/2) | [M3](https://github.com/nightwhite/noesis/milestone/3) | `feat/memory-prover` | `area:prover`, `area:memory`, `area:codegen` | 🚧 `status:in-progress` | `[M3/PR-2]` Linear `arena` regions, disjoint slice partitioning (`split_mut`), and extended symbolic bounds prover |
| [#3](https://github.com/nightwhite/noesis/issues/3) | [M3](https://github.com/nightwhite/noesis/milestone/3) | `feat/ai-diag-mask` | `area:ai-toolchain` | 🚧 `status:in-progress` | `[M3/PR-3]` AI-Native toolchain: GBNF constrained-decoding mask (`noesis mask`) & structured JSON counterexample diagnostics (`noesis check --diag json`) |

### Queued Wave 2 — Todo (`M3` Composite Data & Flagship Benchmarks)

Branches from `main` once Wave 1 merges and passes CI:

| Issue | Milestone | Area Labels | Status | Summary |
| :---: | :---: | :--- | :---: | :--- |
| [#4](https://github.com/nightwhite/noesis/issues/4) | [M3](https://github.com/nightwhite/noesis/milestone/3) | `area:frontend`, `area:memory`, `area:codegen` | 📋 `status:todo` | `[M3/PR-4]` Composite data layouts: `schema`, native `soa<Schema>`, `enum`, and zero-unwind `res<T, E>` |
| [#5](https://github.com/nightwhite/noesis/issues/5) | [M3](https://github.com/nightwhite/noesis/milestone/3) | `area:bench` | 📋 `status:todo` | `[M3/PR-5]` Flagship Benchmark 1: Zero-`unsafe` Zero-Copy JSON Structural Parser vs. Safe Rust |
| [#6](https://github.com/nightwhite/noesis/issues/6) | [M3](https://github.com/nightwhite/noesis/milestone/3) | `area:bench` | 📋 `status:todo` | `[M3/PR-6]` Flagship Benchmark 2: Zero-`unsafe` Open-Addressing SwissTable Hash Table vs. Rust `HashMap` |
| [#7](https://github.com/nightwhite/noesis/issues/7) | [M3](https://github.com/nightwhite/noesis/milestone/3) | `area:bench` | 📋 `status:todo` | `[M3/PR-7]` Flagship Benchmark 3: Zero-`unsafe` In-Place Quicksort / Hybrid Sort vs. Rust `sort_unstable` |

### Backlog Epics — Todo (`M4` → `M8`)

| Issue | Milestone | Area Labels | Status | Epic Title |
| :---: | :---: | :--- | :---: | :--- |
| [#8](https://github.com/nightwhite/noesis/issues/8) | [M4](https://github.com/nightwhite/noesis/milestone/4) | `epic`, `area:codegen` | 📋 `status:todo` | `[M4 Epic]` Unified NIR, E-Graph Superoptimizer, Cranelift JIT & Direct LLVM IR Backend |
| [#9](https://github.com/nightwhite/noesis/issues/9) | [M5](https://github.com/nightwhite/noesis/milestone/5) | `epic`, `area:bench`, `area:ai-toolchain` | 📋 `status:todo` | `[M5 Epic]` Noesis-Bench 5-LLM Zero-Shot Leaderboard, AutoDiff `noesis tune` & `noesis-mcp` |
| [#10](https://github.com/nightwhite/noesis/issues/10) | [M6](https://github.com/nightwhite/noesis/milestone/6) | `epic`, `area:memory`, `area:codegen` | 📋 `status:todo` | `[M6 Epic]` Data-Race-Free Parallel Runtime, Arena Async Coroutines (`io_uring`/`kqueue`) & Core/Stdlib |
| [#11](https://github.com/nightwhite/noesis/issues/11) | [M7](https://github.com/nightwhite/noesis/milestone/7) | `epic`, `area:codegen` | 📋 `status:todo` | `[M7 Epic]` BLAKE3 Content-Addressed Module Graph & `noesis bind` Polyglot Packager |
| [#12](https://github.com/nightwhite/noesis/issues/12) | [M8](https://github.com/nightwhite/noesis/milestone/8) | `epic`, `area:frontend`, `area:prover`, `area:codegen` | 📋 `status:todo` | `[M8 Epic]` Stage-2 Compiler Self-Hosting, `v1.0` ABI Freeze & Global Launch |

---

## 3. Execution Graph & Multi-Worktree Swarm Workflow

```mermaid
flowchart LR
    subgraph Wave1["M3 Wave 1 (Parallel Worktrees)"]
        I1["#1 feat/roadmap-board"]
        I2["#2 feat/memory-prover"]
        I3["#3 feat/ai-diag-mask"]
    end

    Main1(("main + CI"))

    subgraph Wave2["M3 Wave 2 (Composite Data & Flagship Benchmarks)"]
        I4["#4 schema / soa / enum / res"]
        I5["#5 JSON Parser Bench"]
        I6["#6 SwissTable Bench"]
        I7["#7 Quicksort Bench"]
    end

    Epics["M4 (#8) -> M5 (#9) -> M6 (#10) -> M7 (#11) -> M8 (#12)"]

    I1 --> Main1
    I2 --> Main1
    I3 --> Main1
    Main1 --> I4
    I4 --> I5
    I4 --> I6
    I4 --> I7
    I5 --> Epics
    I6 --> Epics
    I7 --> Epics
```

### How Swarm PRs & Automated Issue Status Transitions Work

1. **Isolated Git Worktree per Issue**: Each worker operates in its own `git worktree` checkout on a dedicated `feat/*` branch with strict file-ownership boundaries so concurrent Wave PRs never collide.
2. **Pre-PR Verification Gate**: Before pushing, every implementation worktree passes `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` in an isolated target directory.
3. **Pull Request & `Closes #N` Automation**:
   - Every PR targets `main` and includes `Closes #<N>` in its PR description.
   - Upon opening the PR, the author transitions Issue `#N`'s GitHub label from `status:in-progress` to `status:in-review`.
   - Workers never self-merge; the Coordinator reviews CI checks, merges to `main`, and GitHub automatically closes Issue `#N` via `Closes #<N>` while the status label moves to `status:done`.
4. **Milestone Rollup**: Closing all issues in a milestone completes the milestone gate and unlocks the next wave (`M3` Wave 1 → `M3` Wave 2 → `M4`–`M8`).
