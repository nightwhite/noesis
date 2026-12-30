# Noesis (`Νόησις`) v1.0 Endgame Architecture Blueprint & Full-Lifecycle Roadmap

> [README](../README.md) | [简体中文](../README.zh-CN.md) | [Language Spec v0.2](SPEC.md) | [Live Project Board](PROJECT_BOARD.md)
>
> **Endgame North Star**:
> Build the first **Post-Human General Systems Programming Language** in history to reach **Rust-grade industrial maturity and global recognition**—shedding human visual-legibility baggage completely, aligning 100% with Transformer self-attention (model-agnostic, zero-shot fluent), eliminating `unsafe` and runtime bounds checks at the language level, and emitting native machine code that systematically outperforms idiomatic safe Rust.

---

## 1. The Three Constitutional Design Premises

Every language feature, compiler optimization, and ecosystem decision on the path to `v1.0` is arbitrated strictly in this priority order:

1. **First Premise — Is AI Naturally Great at It? (*Transformer-Native First*)**
   - Reject invented single-letter ciphers; rely 100% on universal single-token systems primitives at the core of every mainstream LLM's pretraining distribution.
   - **Zero syntactic sugar, zero implicit rules**: no operator-precedence ambiguity, no lifetime-elision puzzles, no implicit coercions (`Deref`/`From`), and no macro-hygiene traps. Every line is a self-contained, explicitly typed SSA equation or structured combinator—targeting **> 95%** zero-shot first-compile pass rate across any off-the-shelf LLM while cutting token consumption by **60%–75%**.
2. **Second Premise — Does It Generalize Across All Systems Domains? (*Universal Systems Generality*)**
   - Never build a single-vertical toy DSL. Language primitives must be orthogonal and Turing-complete across bare-metal `no_std` MCUs and OS kernels/drivers, database storage engines, network protocol stacks, compilers, cryptography, high-frequency trading, vector search engines, and real-time embodied-AI control—all under one unified core.
3. **Third Premise — When Still Ambiguous, Follow Rust Semantics Minus Human Cognitive Tax (*Rust Semantics Minus Human Tax*)**
   - Stand on a decade of industrially proven Rust semantics (immutable by default, exclusive mutable aliasing, zero-GC deterministic lifetimes, algebraic data types, zero-cost monomorphized generics, and value-based error handling), while replacing compromises made for human working memory ($7 \pm 2$ limit)—runtime bounds checks, `AoS` object layouts, and complex borrow/lifetime annotation syntax—with **compile-time mathematical proofs + native columnar `SoA` + linear memory regions**.

---

## 2. Noesis `v1.0` Endgame Architecture (Ten Core Subsystems)

```mermaid
flowchart TD
    LLM["Any LLM (GPT / Claude / Gemini / DeepSeek / Qwen)"]
    Mask["noesis-mask (Token-Level Syntax & Type Constrained Decoding Mask)"]
    Src[".noe Universal Systems Source / .noeb Content-Addressed Binary Capsule"]

    subgraph Frontend["1. Frontend & Formal Safety Verification Engine (Zero-Unsafe Verifier)"]
        Parser["Single-Pass O(N) Zero-Sugar Parser + Monomorphized Generics"]
        Region["Linear Memory Regions & Capability Checker (Arena + own/ro/mut Alias Exclusion)"]
        Prover["Presburger / Polyhedral Symbolic Bounds Prover (100% Static Bounds-Check Elimination)"]
    end

    subgraph Midend["2. Superoptimizing Mid-End (Noesis Superoptimizer IR)"]
        SoA["Automatic Schema Columnarization (AoS -> 64B-Aligned SoA)"]
        EGraph["E-Graph Equality Saturation + Value-Range Narrow-Lane SIMD Strip-Mining"]
        Tuner["noesis-tune (AutoDiff + CMA-ES Inline Weight & Constant Refinement)"]
    end

    subgraph Backend["3. Dual-Mode Native Backend (Zero External C Compiler Dependency)"]
        Cranelift["Dev / High-Frequency Search Mode: Cranelift JIT (Sub-Millisecond In-Memory Machine Code)"]
        LLVM["Production Peak-Perf Mode: Direct LLVM / MLIR Backend (AVX-512 / NEON / WASM / PTX / no_std)"]
    end

    subgraph Outputs["4. Delivery Artifacts & Human Trust Boundary"]
        Bin["Zero-Dependency Native Binary / .a / .so / .wasm / Bare-Metal Firmware"]
        FFI["noesis bind: Zero-Copy Bindings (Safe Rust Crate / C Header / Python Wheel / Node N-API)"]
        Lens["noesis lens: Formal Memory/Bounds/Latency Proof Certificate + Human-Readable Pseudocode"]
    end

    LLM <--> Mask
    LLM --> Src
    Src --> Parser --> Region --> Prover
    Prover --> SoA --> EGraph --> Tuner
    Tuner --> Cranelift
    Tuner --> LLVM
    LLVM --> Bin
    LLVM --> FFI
    Prover --> Lens
```

---

### Subsystem 1: Complete Type System & Native `SoA` Composite Data Layouts

To deliver universal systems modeling power (structs, sum types, generics) while eliminating the cache-miss bottleneck of Rust's `Vec<Struct>` (`AoS`), `v1.0` provides an orthogonal type hierarchy:

| Type Tier | `v1.0` Core Primitives | Evolution Over Rust |
| :--- | :--- | :--- |
| **Machine Scalars & Wide Vectors** | `i8..i128`, `u8..u128`, `usize`, `f16/bf16/f32/f64`, `bool`, native `vec<T, Lanes>` | Vector lanes and associative horizontal reductions are first-class primitives—no platform-specific `std::arch` `unsafe` intrinsics required |
| **Structured `schema` & Native `SoA`** | `schema Packet { ts:u64 price:f32 qty:f32 flags:u32 }`, deriving both scalar records and columnar `soa<Packet>` tables | Humans struggle to maintain parallel arrays; AI invokes `col_ro %tbl price` to obtain 64B cache-line-aligned contiguous columns at zero cost, boosting scan throughput **3x–10x** |
| **Algebraic Sum Types (Tagged Unions)** | `enum Outcome<T, E> { ok(T) err(E) }` + `soa_enum<T>` (separate tag-byte column and payload columns) | Enables SIMD parallel tag filtering for batch state machines and eliminates padding bloat from traditional aligned enums |
| **Zero-Cost Statically Contracted Generics & First-Class Functions** | `fn sort<T:Ord> ...` (100% monomorphization), `interface`/`impl` + explicit `dyn<Interface>`, nested value structs, `[T; N]` fixed arrays, `.rodata` constants, `cfg(...)`, and explicit-capture closures / `fn(...)` pointers | Preserves Rust's full abstraction power (generics, traits, dynamic dispatch, callbacks) without implicit trait-inference or capture-mode ambiguities |
| **Generational Index Handles** | `id<Schema>` (32/64-bit Arena index) replacing raw-pointer linked lists, trees, and graphs | Eliminates Rust borrow-checker friction and `Arc<Mutex>` overhead for graphs/ASTs/doubly-linked lists; halves handle size and enables zero-cost `memcpy` serialization |
| **Inline Quantized Reflex Tensors** | `~id` supporting `@Q8`, `@Q4`, `@F16`, `@SparseLUT` | Preserves the code-and-weights isomorphism pioneered in [`src/ir.rs`](../src/ir.rs) for microsecond-level hot-patching |

---

### Subsystem 2: Zero-GC Memory Management — Hierarchical Linear Arenas & Explicit Slice Capabilities

Inherits Rust's deterministic ownership semantics while eliminating the implicit lifetime-elision syntax that causes most LLM compile failures:

1. **First-Class Linear Memory Regions (`arena`)**:
   - 90% of dynamic allocations (parse trees, request contexts, scratch buffers, graph nodes) live in explicit scoped or passed arenas (`%a:arena`).
   - Allocation compiles to a **single pointer-bump instruction (~0.3 ns)**; releasing an entire million-node object graph is an **$O(1)$ stack-pointer reset**—orders of magnitude faster than recursive `Drop` traversal in Rust.
2. **Explicit Ownership & Borrow Capabilities (`own<T>` / `mut<T>` / `ro<T>`)**:
   - Long-lived heap resources use unique linear move tokens `own<T>` (single-ownership move semantics verified to be consumed exactly once with deterministic release, preventing leaks and double-frees).
   - Borrowing is unified into explicit linear slices `ro<T>` and exclusive `mut<T>`, equipped with a built-in **safe divide-and-conquer partition primitive `split_mut %buf %mid -> (%left, %right)`**—the compiler directly proves that the left and right subslices are physically disjoint (`!noalias`), enabling zero-`unsafe` in-place Quicksort, Mergesort, and parallel tree construction.

---

### Subsystem 3: Formal Zero-`unsafe` Verification Engine, Memory Model & Isolated `trusted` Hardware Boundary

Upgrades the foundational algebraic theorems in [`src/sys/prover.rs`](../src/sys/prover.rs) into a complete **compile-time linear integer programming & relational abstract interpreter (Presburger / Octagon Domain Solver)** backed by a normative formal memory model:

- **Application-Layer Iron Law (`0 unsafe`)**: User-space `.noe` application and library code has **no `unsafe` keyword**; any `ld` or `st` whose `0 <= index < len` proof cannot be discharged at compile time is rejected with a **concrete Counterexample Witness**.
- **Isolated `trusted` Hardware & FFI Boundary**: For OS kernels, device drivers, custom allocators, and C/GPU library bindings (`libc`/`CUDA`), low-level primitives (`extern "C"`, `repr(C)`, `volatile`/MMIO, inline `asm`) are forbidden in normal packages and permitted **only** inside explicitly capability-gated `trusted` PAL modules audited by `noesis lens`.
- **Cross-Function Contracts & Soundness Oracle**: `requires`/`ensures` contracts preserve zero-bounds-check proofs across function boundaries, while a normative `MEMORY_MODEL.md` + Miri-grade UB-checking `NIR` interpreter + differential Z3/AFL fuzzer guarantee prover and backend soundness.
- **Zero Runtime Tax**: Once proven, the backend emits **100% bounds-check-free** native machine code.

---

### Subsystem 4: Zero-Unwind Error Handling & Deterministic Control Flow

- **Dual-Register Value Return `res<T, E>`**: Error codes and payloads return directly in CPU register pairs (`rax, rdx` / `x0, x1`) paired with a single-instruction `try_ret %r` early-exit primitive.
- **Complete Abolition of Exceptions & Panic Unwind Tables (Zero `.eh_frame`)**: Shrinks binary size by **20%–40%**, prevents cold unwind metadata from polluting CPU instruction caches (I-Cache), and satisfies hard-real-time requirements for OS kernels, bare-metal embedded targets, and robotics control loops.

---

### Subsystem 5: Concurrency, Data Parallelism & Cross-Platform Million-IOPS Async Runtime

1. **Compile-Time Data-Race-Free Structured Parallelism (`par_for` / `par_reduce` / `par_join`) & `std::sync`**:
   - Only read-only slices `ro<T>`, scalar values, `atomic<T>` (with explicit memory orderings), and `split_mut`-proven disjoint `mut<T>` partitions may cross parallel scopes atop a lock-free Chase-Lev work-stealing thread pool, complemented by `Mutex<T>`, `RwLock<T>`, lock-free MPMC `Channel<T>`, and TLS.
2. **Arena Coroutine Frames & Cross-Platform Completion-Ring Async I/O (`io_uring` / `kqueue` / `IOCP`)**:
   - Sidesteps Rust's `Pin<Box<dyn Future + Send>>` type labyrinth in favor of explicit bounded state-machine coroutines and native completion rings submitting zero-copy `own<u8>` buffers across Linux (`io_uring`), macOS (`kqueue`), and Windows (`IOCP`), paired with complete OS utilities (`process`, `env`, `path`, `signal`, timers).

---

### Subsystem 6: Standalone Native Compiler Stack (`noesisc` — Cranelift + Direct LLVM + Observability + Self-Hosting)

In `v0.2`–`v0.3`, [`src/sys/codegen.rs`](../src/sys/codegen.rs) proved the native machine-code loop by emitting controlled C11 into host Clang. Toward `v1.0`, `noesisc` evolves into a standalone industrial compiler with **zero external C compiler dependency**:

1. **Unified Intermediate Representation (`NIR` — Noesis IR)**: Textual `.noe` and compact binary `.noeb` maintain a strict lossless bijective isomorphism.
2. **Mid-End Superoptimizer & Query-Based Incremental Engine**:
   - E-Graph Equality Saturation for algebraic simplification, automatic `AoS -> SoA` layout lowering, and portable `vec<T, Lanes>` SIMD lowering;
   - Demand-driven BLAKE3 query compilation caching AST, Presburger proofs, monomorphized `NIR`, and object artifacts for sub-second warm rebuilds.
3. **Dual Native Code Generation Backends, Tier-1 Multi-Arch & Debug Observability**:
   - **Ultra-Fast Backend (Cranelift JIT / AOT)**: Sub-millisecond compilation (`< 2 ms`) tailored for AI agents evaluating thousands of mutations per second.
   - **Peak-Performance Backend (Direct LLVM IR + Linker + LTO/PGO)**: Directly attaches scoped `!noalias`, `nuw`/`nsw`, and `reassoc`/`contract` metadata—shipping Tier-1 targets (`x86_64`/`aarch64` Linux, Apple Silicon macOS, Windows MSVC, `wasm32-simd128`, and bare-metal `riscv64`/`ARM Cortex-M` `no_std`) plus full **DWARF/PDB debug & `perf`/Flamegraph profiling symbols**.
4. **Stage-2 Compiler Self-Hosting**: AI Coding Agents rewrite `noesisc`'s parser, formal prover, and mid-end optimization passes in Noesis itself, passing deterministic `Stage-2` bootstrap verification (`sha256(Stage-1) == sha256(Stage-2)`).

---

### Subsystem 7: Content-Addressed Module System, CLI Suite & Production Standard Library

- **End of Naming Collisions & Dependency Hell**: Functions, schemas, and modules are uniquely addressed by the **BLAKE3 semantic hash** of their canonical AST, backed by a signed content-addressed registry protocol, offline `noesis vendor`, and built-in `noesis test`, `noesis bench`, and `noesis fmt`.
- **Dual-Tier Production Standard Library**:
  - `noesis::core` (zero OS dependency, `no_std`): linear arenas, containers (`arena_vec`, `SoA` tables, SwissTable, B-Tree, RingBuffer), SIMD sort, zero-copy UTF-8/JSON/LZ4/Zstd/regex codecs, constant-time cryptography (`BLAKE3`, `SHA-256`, `Ed25519`, `X25519`, `ChaCha20-Poly1305`), and quantized `@Q8` tensor kernels.
  - `noesis::std` (OS layer): work-stealing scheduler, `std::sync`, completion-driven async TCP/UDP/HTTP/TLS 1.3/HTTPS, buffered FS, CSPRNG, processes, env/path/signals, and clocks.

---

### Subsystem 8: AI-Native Toolchain ("IDE" Built for LLMs)

Humans need `rust-analyzer`; AI agents need **zero-hallucination generation constraints and machine-actionable feedback loops**:

1. **`noesis-mask` (Constrained-Decoding State Machine)**: Computes the exact set of valid next tokens online from the generated prefix (enforcing grammar, register scoping, and type matching simultaneously) for **100% syntactically and type-valid generation** when attached to inference engines.
2. **Machine-Repairable Diagnostics (Counterexample JSON Protocol)**: Replaces prose error messages with minimal structured JSON (error code, source location, algebraic counterexample, and concrete fix template), enabling **100% 1-turn self-healing** across LLMs.
3. **`noesis tune` (Hybrid Discrete-Code + Continuous-Parameter Optimizer)**: Performs built-in forward/reverse automatic differentiation (AutoDiff) and CMA-ES evolutionary refinement on inline `@Q8`/`@Q4` reflex cells and floating-point constants.
4. **`noesis-mcp` & Universal Agent `SKILL.md`**: Ships as a native MCP Server and standard agent skill so Claude Code, Codex, Antigravity, and other Coding Agents can compile, formally prove, tune, and benchmark Noesis kernels in one step.

---

### Subsystem 9: Human Trust & Formal Verification Boundary (`noesis lens`)

- **`noesis lens` Endgame**: Projects any `.noe`/`.noeb` artifact into a **Formal Safety Audit Certificate** (peak memory upper bound, 100% bounds-check elimination proof tree, isolated `trusted` FFI audit summary, zero-UB guarantee) alongside **interactive dataflow graphs and high-level Rust-style pseudocode views**—removing black-box concerns for enterprise production review and compliance.

---

### Subsystem 10: Zero-Copy Polyglot Interop & Drop-In Adoption (`noesis bind`)

- **`noesis bind` Multi-Language Zero-Copy Packager**: Packages any Noesis module in one command as a ready-to-use **Safe Rust Crate**, **C/C++ static library + header**, **zero-copy Python extension Wheel**, **Node.js N-API module**, or **WASM SIMD component**—letting existing multi-million-line codebases replace performance bottlenecks with AI-authored, formally proven Noesis kernels without rewriting the surrounding application.

---

## 3. Phased Evolution Roadmap (`v0.1` → `v1.0` — 100% Rust-Peer 40-PR Master Plan)

Execution progresses milestone by milestone, with each milestone delivering a self-contained, releasable, and formally verifiable checkpoint. See the [Live Project Board](PROJECT_BOARD.md) for all 45 tracked GitHub Issues (`5` Epics + `40` granular multi-worktree PRs).

```mermaid
flowchart LR
    M1["M1: v0.1 ✅"] --> M2["M2: v0.2 ✅"]
    M2 --> M3["M3: v0.3 ✅ (7 PRs)"]
    M3 --> M4["M4: v0.4 🎯 Core Lang & LLVM/JIT (8 PRs)"]
    M4 --> M5["M5: v0.5 AI Toolchain & 5-LLM Bench (5 PRs)"]
    M4 --> M6["M6: v0.7 Concurrency, Trusted FFI & Stdlib (8 PRs)"]
    M5 --> M7["M7: v0.9 Tooling, Packages & Polyglot FFI (6 PRs)"]
    M6 --> M7
    M7 --> M8["M8: v1.0 Memory Model, Self-Hosting & Launch (6 PRs)"]
```

| Milestone | Version | Core Deliverables | Definition of Done (Acceptance Gate) |
| :--- | :---: | :--- | :--- |
| [**M1**](https://github.com/nightwhite/noesis/milestone/1) ✅ | **`v0.1`**<br>*Reflex Capsule* | Bracket-free prefix SSA (`!N1`) + inline `@Q8` reflex cells + `.noeb` binary capsule + deterministic fuel-metered VM | Jiayi Weng's 365B pen-spinning policy compressed to **227B** (-37.8%) and 27 tokens, with 100% numerical parity across 256 rollouts |
| [**M2**](https://github.com/nightwhite/noesis/milestone/2) ✅ | **`v0.2`**<br>*Systems Core* | `!N2` general systems dialect + linear `ro`/`mut` alias verifier + 5 symbolic bounds theorems + Clang native AVX-512/NEON backend | **0 `unsafe`**, **22 inner-loop bounds checks statically eliminated** across 4 systems domains, beating `rustc -O3 -C target-cpu=native` by **1.14x–9.84x** |
| [**M3**](https://github.com/nightwhite/noesis/milestone/3) ✅ | **`v0.3`**<br>*Data & Memory* | `schema`/`soa<Schema>`, zero-unwind `res<T, E>`, linear `arena` & `split_mut`, extended bounds prover, GBNF mask & JSON diagnostics | Zero-`unsafe` Noesis implementations of **Quicksort (`1.06x–1.11x`), SwissTable (`1.22x–3.12x`), and JSON parser (`3.31x–3.61x`)** outperforming safe Rust (`7/7` Swarm PRs merged, `275` bounds checks eliminated) |
| [**M4**](https://github.com/nightwhite/noesis/milestone/4) 🎯 | **`v0.4`**<br>*Full Core & Native Backends* | 1. Unified `NIR` & `.noeb` v2 + modules/generics/enums/UTF-8 `str`<br>2. Nested structs, `[T; N]`, interfaces, `fn` pointers/closures/`dyn<I>`, `.rodata`, `cfg`, `i128`/`f16`/`vec<T, Lanes>`<br>3. Presburger/Octagon solver, `own<T>`, `requires`/`ensures` contracts<br>4. E-Graph superoptimizer, `< 2 ms` Cranelift JIT & direct LLVM IR backend (`8 PRs`) | Zero external Clang dependency; full general-purpose expressiveness; single-module JIT `< 2 ms`; standalone LLVM binaries preserve or surpass all `v0.2`/`v0.3` benchmark leads |
| [**M5**](https://github.com/nightwhite/noesis/milestone/5) | **`v0.5`**<br>*AI-Native Toolchain* | 1. Stateful type/register-aware `noesis-mask v2` & solver counterexample witnesses<br>2. `noesis tune` (AutoDiff + CMA-ES)<br>3. Official `noesis-mcp` + universal `SKILL.md` + **`Noesis-Bench` 5-LLM Leaderboard** (`5 PRs`) | Across GPT / Claude / Gemini / DeepSeek / Qwen with zero fine-tuning, achieve **> 95% first-compile pass rate** (well above Rust on identical tasks) with a reproducible technical report |
| [**M6**](https://github.com/nightwhite/noesis/milestone/6) | **`v0.7`**<br>*Concurrency, FFI & Stdlib* | 1. Work-stealing `par_for`/`par_reduce`/`par_join`, `atomic<T>`, `std::sync` (`Mutex`/`RwLock`/Channel/TLS)<br>2. Isolated `trusted` hardware/FFI boundary (`extern "C"`, `repr(C)`, `volatile`/MMIO, `asm`)<br>3. Cross-platform `io_uring`/`kqueue`/`IOCP` + Arena coroutines + process/env/path/signals<br>4. `noesis::core` (`no_std`) & `noesis::std` (net/fs/HTTP/TLS 1.3/crypto/Zstd/fmt/regex) + server showcase (`8 PRs`) | Full multi-core HTTP + JSON + Vector-KV service written in Noesis outperforms Rust `tokio`/`axum` in QPS & P99 latency; Linux/macOS/Windows OS parity |
| [**M7**](https://github.com/nightwhite/noesis/milestone/7) | **`v0.9`**<br>*Tooling, Packages & FFI* | 1. BLAKE3 content-addressed packages, query-based incremental compiler, signed registry & offline `noesis vendor`<br>2. DWARF/PDB debug & `perf`/Flamegraph symbols + `noesis test`/`bench`/`fmt`<br>3. `noesis bind` (Safe Rust Crate / Python Wheel / Node N-API / C / WASM) + enterprise `noesis lens v2` + production dogfooding (`6 PRs`) | External production Rust / Python projects embed Noesis-compiled hot kernels in one command with full profiler/debugger visibility and formal audit certificates |
| [**M8**](https://github.com/nightwhite/noesis/milestone/8) | **`v1.0`**<br>*Memory Model, Self-Hosting & Launch* | 1. Normative `MEMORY_MODEL.md` & Miri-grade UB-checking `NIR` interpreter<br>2. Differential fuzzer + Z3 SMT soundness oracle<br>3. Stage-1 & Stage-2 compiler self-hosting (`sha256` identity)<br>4. Frozen `v1.0` Spec/ABI, Tier-1 multi-arch/LTO/PGO/bare-metal `no_std` matrix & global launch kit (`6 PRs`) | `noesisc` bootstraps deterministically through Stage-2 with 0 soundness failures across differential fuzzing & Tier-1 targets; industrial maturity ready for global systems launch |

---

## 4. Three-Lever Global Adoption Strategy

Beyond technical superiority, winning Rust-level developer and AI-community mindshare relies on three compounding distribution levers:

1. **Lever 1 — Reproducible Hard-Data Proof (`M3–M5`)**:
   Publish a 100% open-source, one-command **`Noesis vs. Rust` Cross-Model Blind Benchmark** showing that across five frontier LLM families with zero fine-tuning, authoring Noesis instead of Rust **cuts tokens by 60%–75%, lifts first-compile pass rates from ~65% to > 95%, and runs 1.3x–10x faster** on JSON parsing, hash lookup, vector search, and physical control.
2. **Lever 2 — Zero-Friction "Hot-Kernel Parasitism" (`M7`)**:
   Following the adoption path of Rust inside Python (`pydantic-core`, `polars`, `ruff`) and Triton inside PyTorch, `noesis bind` lets teams keep their existing codebases intact while letting AI compile the slowest 5% hot loops into formally proven, zero-`unsafe` Noesis static libraries.
3. **Lever 3 — Default Low-Level Accelerator Skill for Every Coding Agent (`M5–M8`)**:
   Distribute `noesis-mcp` and official `SKILL.md` integrations across mainstream AI coding ecosystems so whenever an agent needs peak performance or ultra-compact deterministic modules, it invokes Noesis automatically. **When AI agents themselves choose Noesis for systems cores, ecosystem growth becomes exponential.**

---

## 5. Locked Architectural Decisions

Guided strictly by the Three Constitutional Premises, the following foundational decisions are locked as hard constraints across all upcoming milestones:

1. **Dialect Unification (`M4` unifies on `!N2` syntax + `NIR` binary bijection)**:
   - *Rationale (Premise 1 + Premise 2)*: Maintaining two disjoint text syntaxes (`!N1` terse single-letter tokens vs. `!N2` universal primitives) weakens zero-shot cross-model generalization. The endgame retains a single universal text syntax (`.noe`) with inline `@Q8`/`@Q4` reflex tables as first-class citizens and `.noeb` as the lossless compact binary representation of the identical `NIR` graph; `!N1` merges into `NIR` in `M4` and retires at `v1.0`.
2. **Strict Milestone Sequencing (`M3` Expressiveness & Memory Regions before `M4` Independent LLVM/Cranelift Backend)**:
   - *Rationale (Premise 2 + Premise 3)*: The `v0.2` Clang backend already delivers `1.14x–9.84x` speedups over `rustc -O3`, so codegen is not the primary bottleneck; the real generality bottleneck is composite data (`schema`/`soa`/`enum`) and `arena`/`split_mut` memory management. Mirroring Rust's evolution (locking core semantics and ownership before replacing backends), delivery strictly follows `M3 -> M4 -> M5 -> ... -> M8`.
3. **Three Universal Flagship Validation Benchmarks (No Single-Vertical Lock-In)**:
   - *Rationale (Premise 1 + Premise 2 + Premise 3)*: `M3–M5` validation targets the three most credible general systems workloads—**(1) Zero-Copy JSON Structural Parser** (vs. `serde_json` / safe Rust), **(2) Open-Addressing SwissTable Hash Table** (vs. Rust `hashbrown` / `HashMap`), and **(3) Zero-`unsafe` In-Place Quicksort & B-Tree Index** (vs. Rust `std`)—all embeddable into any existing Rust, Python, or C++ project via `noesis bind`.
