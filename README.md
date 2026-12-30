# Noesis (`Νόησις`)

> **The Post-Human General Systems Programming Language.**
> *Designed for Transformer attention, not human retinas. Zero-shot native to every LLM. Provably memory- and bounds-safe without `unsafe`. Faster than idiomatic Rust.*
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [Language Spec](docs/SPEC.md) | [Roadmap](docs/ROADMAP.md) | [Project Board](docs/PROJECT_BOARD.md)

[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue)](LICENSE-MIT)
[![Dependencies](https://img.shields.io/badge/cargo%20deps-0%20external-success)](Cargo.toml)
[![Safety](https://img.shields.io/badge/application%20layer-0%20unsafe%20%7C%200%20bounds--checks-orange)](src/sys/prover.rs)

---

## Why Noesis?

Every systems language in history—C, C++, Go, Zig, and Rust—was engineered around a biological constraint: **human working memory ($7 \pm 2$ items)**. To keep code legible to human eyes, languages introduce multi-layered syntactic sugar, object-oriented `AoS` (`Vec<Struct>`) layouts, lifetime elision rules, macro hygiene, and implicit trait coercions.

When **AI Coding Agents** become the primary authors of systems software, those human conveniences invert into liabilities:
1. **Implicit Rules Hurt Zero-Shot LLM Accuracy**: Most LLM compile failures in Rust stem from human ergonomic shortcuts (lifetime elision puzzles, nested borrow interactions, macro expansion) rather than algorithmic logic.
2. **Human Abstractions Leave 2x–10x Hardware Performance on the Table**: Safe Rust inserts runtime slice bounds checks (`panic_bounds_check`), defaults to sequential IEEE-754 float loops that block SIMD FMA vectorization, and encourages pointer-heavy `AoS` layouts. Eliminating these in Rust requires dropping into `unsafe` and hand-writing multi-cursor state machines humans refuse to maintain.

**Noesis** (*Νόησις* — classical Greek for *pure unmediated rational intuition*) is built on three principles:
1. **Model-Agnostic AI Fluency**: Zero arbitrary ciphers; 100% universal single-token CS primitives (`i64`, `u8`, `f32`, `ro<T>`, `mut<T>`, `own<T>`, `soa_ro<S>`, `arena`, `res<T,E>`, `vec<T,L>`, `fma`, `ld`, `st`, `sel`, `reduce_add`, `while_lt`) paired with GBNF constrained decoding (`noesis mask`) and structured JSON counterexample diagnostics (`--diag json`).
2. **Universal Systems Generality**: Multi-file modules, monomorphized generics, nested value structs, fixed arrays `[T; N]`, algebraic `enum`/`match`, `interface`/`impl` & `dyn<Interface>`, explicit-capture closures, linear `arena`/`own<T>`/`split_mut`, native columnar `schema`/`soa<Schema>`, zero-unwind `res<T,E>`, portable SIMD `vec<T, Lanes>`, and inline `@Q8` quantized Reflex Tables.
3. **Rust Semantics Minus Human Cognitive Tax**: Immutable by default, exclusive linear capabilities (`noalias`/`restrict` without lifetime syntax), and **compile-time Octagon/Presburger symbolic bounds proving**—emitting zero runtime bounds checks without an `unsafe` keyword in application code.

---

## Key Capabilities

- **Dual Native Backends — Sub-Millisecond JIT & Direct LLVM 18 IR (Zero C Intermediary)**:
  - **Tier-1 Native `x86_64` JIT (`noesis run --jit`)**: Pure-Rust machine-code emitter compiling `NIR` directly into W^X-protected executable memory in **27–79 µs** for instant AI agent edit-run-verify loops.
  - **Tier-2 Direct LLVM 18 IR & Multi-Target Linker (`noesis build`)**: Emits LLVM 18 opaque-pointer IR directly from optimized `NIR` (`noalias`, `nounwind`, `reassoc contract`, narrow-lane SIMD strip-mining, `<L x T>` vectors) targeting `x86_64` (`bin`/`.so`/`.a`/`.o`), `aarch64`, `wasm32-simd128`, and freestanding `no_std`.
- **Formal Memory & Bounds Verification (`0 unsafe`)**: A `2N × 2N` relational Octagon/Presburger solver proves slice bounds, 2D affine indexing, power-of-two bitmasks, cross-function `requires`/`ensures` contracts, SIMD vector ranges (`idx + Lanes <= len`), and exact-once linear `own<T>` ownership at compile time—rejecting memory leaks, double-frees, use-after-move, aliasing, and unproven memory accesses with concrete counterexample witnesses.
- **Native Columnar `SoA`, Portable SIMD & Extended Numerics**: First-class `schema`/`soa_ro`/`soa_mut` tables, explicit `align(16|32|64)`, `i8..i128` / `u8..u128` / `f16` / `bf16` / `f32` / `f64`, zero-UB bit/saturating/widening intrinsics (`clz`/`ctz`/`bswap`/`bitrev`/`rotl`/`rotr`/`add_sat`/`sub_sat`/`mul_hi`), and portable `vec<T, Lanes>` vectors lowering directly to AVX-512 / AVX2 / NEON / WASM SIMD128.
- **Unified `NIR`, Pure-Rust E-Graph Superoptimizer & `.noeb` v2**: Single canonical typed CFG/SSA IR unifying systems modules and compact reflex capsules, equipped with pure-Rust BLAKE3-256 structural hashing, lossless `.noeb` v2 binary capsules, equality-saturation FMA/bitmask/CSE rewriting, LICM, Auto-SoA analysis, and value-range narrow-lane SIMD strip-mining.
- **Complete Zero-Overhead Systems Frontend**: Multi-file `use` imports with `pub` visibility & cycle detection, monomorphized generics & generic `SoA`, nested value structs, `[T; N]`, exhaustive `enum`/`match`, `interface`/`impl`, `fn` pointers, explicit-capture closures, runtime `dyn<Interface>`, `.rodata` constant tables, `cfg(...)`, and formally verified RFC 3629 UTF-8 `str`.
- **Production `noesis::core` (`no_std`) & `noesis::std` Standard Libraries**:
  - **`noesis::core` (`no_std`, 0 `unsafe`, 0 libc)**: 9 pure-Noesis `!N2` modules (`arena_vec`, `swisstable`, `btree`, `sort`, `json_tape`, `lz4`, `blake3`, `utf8`, `q8_tensor`) compiling cleanly to both host native libraries and freestanding bare-metal ELF `.o` objects.
  - **Multi-Core Work-Stealing & Async Completion-Ring Runtime**: Zero-dependency Chase-Lev work-stealing pool (`par_for`, `par_reduce`, `par_join`, `atomic<u32|u64>` with compile-time `E3007` data-race freedom), native Linux `io_uring` / `epoll` + macOS `kqueue` + Windows `IOCP` completion rings with move-only zero-copy `OwnedBuf` and zero-`Pin` bounded `ArenaExecutor` coroutines.
  - **Complete OS, Networking, Security & Data Stdlib**: `std::sync` (`Mutex`/`RwLock`/lock-free MPMC `Channel`/`Barrier`/`Once`/TLS), `std::net` (TCP/UDP/Unix sockets), `std::fs`, zero-copy `std::http` (HTTP/1.1 keep-alive/chunked server & client), `std::process`/`env`/`path`/`signal`/`timers`, plus `#![forbid(unsafe_code)]` TLS 1.3/HTTPS, OS CSPRNG, constant-time `SHA-256`/`HKDF`/`ChaCha20-Poly1305`/`X25519`/`Ed25519`, streaming `LZ4`/`Gzip`/`Zstd`, zero-alloc UTF-8 formatting, and ReDoS-immune linear-time `Regex`.
  - **Isolated `trusted` Hardware & FFI PAL Boundary**: Preserves `0 unsafe` / `0 trusted` in application code (`E3008` enforced by default) while offering capability-gated `!N2 trusted` modules (`extern "C"`, `repr(C)`, `volatile` MMIO, structured inline `asm`) with BLAKE3 manifest pinning and `noesis lens` audit certificates.
- **AI-Native Single-Binary Toolchain (`noesis skills`, `noesis mcp`, `noesis mask`, `noesis tune`)**:
  - **Zero-Install Agent Integration**: Built-in `noesis skills` emits the universal Coding Agent `SKILL.md` directly from the single binary (plus optional `noesis skills install`), and built-in `noesis mcp` serves a zero-dependency stdio JSON-RPC MCP server (`noesis_check`, `noesis_mask`, `noesis_jit_run`, `noesis_build`, `noesis_tune`, `noesis_lens`, `noesis_skills`).
  - **Stateful Type- & Register-Aware Constrained Decoding (`MaskEngine`)**: Incremental byte/BPE prefix automaton enforcing syntax, defined SSA registers, operand types, capability rules, and linear `own<T>` ownership during LLM token generation.
  - **1-Turn Self-Healing Counterexample Diagnostics (`--diag json`)**: Extracts concrete violating integer witnesses (`witness: {"len(%0)": 0, "%1": 0}`) directly from the Octagon/Presburger solver alongside minimal executable JSON patches (`insert_before_line`, `snippet`).
  - **Hybrid Differentiable Optimizer (`noesis tune`)**: Forward-mode Dual-Number AutoDiff over `NIR` + pure-Rust CMA-ES polishing `@Q8`/`@Q4` Reflex Cell weights and scalar constants in milliseconds.

---

## Native Benchmarks: Noesis vs. Rust (`rustc -O3`)

Reproduce the 7-domain kernel suite, the 10-task [`Noesis-Bench` Leaderboard](bench/leaderboard/LEADERBOARD.md), or the multi-core [`HTTP/Vector-KV Server Showcase`](bench/leaderboard/SERVER_SHOWCASE.md) on your own hardware (both `rustc` and Noesis compiled with `-O3` and `-C target-cpu=native` / `-march=native`):

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example server_showcase
RUSTFLAGS="-C target-cpu=native" cargo run --release --example noesis_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_vs_rust
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_json
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_swisstable
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_sort
```

Measured on Intel Xeon Platinum 8581C (`x86_64`, AVX-512, Linux `io_uring`, Clang 18.1.3 vs `rustc 1.100.0`), **0 `unsafe` blocks in Noesis**:
- **Full-Stack Multi-Core HTTP/1.1 + JSON + SwissTable KV + `@Q8` Vector Server**: **2.06x** geometric-mean QPS speedup vs. idiomatic Safe Rust (**107,162 QPS** vs. 37,537 QPS on mixed workload; **7.41x** lower P99 latency: **126.2 µs** vs. 935.4 µs; **+0 KiB** post-warmup RSS delta across 24,000 sustained requests via per-request Arena reset).
- **10-Task Systems Suite (`Noesis-Bench`)**: **10/10** tasks faster than Safe Rust (**1.87x** geometric mean, **310** inner-loop bounds checks statically proven & eliminated).

| Systems Domain & Workload | Rust (`rustc -O3 -C target-cpu=native`) | Noesis Native (`0 unsafe`, `0 bounds-check`) | Speedup vs. Rust | Key Zero-Unsafe Proof & Mechanism |
| :--- | :---: | :---: | :---: | :--- |
| **1. Financial / Telemetry Tick Filter** (`1,048,576` ticks) | `4,575 µs` (AoS iter)<br>`4,353 µs` (SoA loop) | **`467 µs`** | **9.80x** vs AoS<br>**9.32x** vs SoA | `SoA` linear `restrict` slices + associative `reduce_add` unlocking 16-wide AVX-512 `vfmadd` |
| **2. Raw Delimiter Byte-Stream Scanner** (`16 MiB` buffer) | `5,703 µs` (`2.94 GB/s`) | **`1,028 µs` (`16.31 GB/s`)** | **5.54x** | Value-range `[0, 1]` auto-strip-mining into 64-lane `uint8_t` AVX-512BW accumulators |
| **3. `@Q8` Vector DB Similarity Rerank** (`4,096 × 256` weights) | `730 µs` | **`74 µs`** | **9.84x** | Compile-time **2D Affine Bounds Proof** (`r*C + c < R*C <= len`) |
| **4. Sorted Index Binary Search** (`131,072` queries / `65,536` keys) | `3,774 µs` (`std::slice::partition_point`*) | **`3,313 µs`** | **1.14x** | 4-way lockstep MLP Shar search via **Conservation-of-Span** (*beats `libcore` `unsafe`) |
| **5. Zero-Copy JSON Structural Tape Parser** (`8 MiB`, full escapes) | `10,468 µs` (`0.80 GB/s`)<br>`9,103 µs` (count-only) | **`3,160 µs` (`2.65 GB/s`)**<br>**`2,524 µs` (`3.32 GB/s`)** | **3.31x** (tape)<br>**3.61x** (count) | Branchless quote/escape state machine + lagging-cursor tape proof (`%w <= %i < len`) |
| **6. Open-Addressing SwissTable Hash Lookup** (`524,288` mixed queries) | `11,855 µs` (`22.61 ns/op`, SipHash)<br>`4,631 µs` (`8.83 ns/op`, Fair FibHash*) | **`3,796 µs` (`7.24 ns/op`)** | **3.12x** vs SipHash<br>**1.22x** vs `hashbrown`* | `guard_pow2` bitmask theorem (`101` BCs eliminated) + SWAR8 ctrl-byte scan + 2-stage prefetch |
| **7. In-Place Hybrid Quicksort** (`262,144` `u64` — Random / Pipe / Few-Unique) | `4,206 µs` / `4,622 µs` / `968 µs`<br>(`std::slice::sort_unstable`*) | **`3,978 µs` / `4,176 µs` / `884 µs`** | **1.06x – 1.11x** | Zero-heap `arena_alloc` stack + `146` BCs eliminated + 19/60-CAS branchless sorting nets (*beats `libcore` `unsafe`!) |

---

## Quick Start

```bash
# Build & run the full test suite (zero external Cargo dependencies)
cargo test

# Print the built-in Coding Agent SKILL.md or start the single-binary MCP server
cargo run -- skills
cargo run -- skills --format compact
cargo run -- mcp

# Verify types, linear ownership, contracts & bounds proofs (with witness + 1-turn JSON patch)
cargo run -- check examples/sys/systems_kernels.noe
cargo run -- check examples/sys/systems_kernels.noe --diag json

# Execute immediately via the sub-millisecond Tier-1 x86_64 native JIT
cargo run -- run --jit examples/sys/systems_kernels.noe \
  --fn json_delim_scan --args "[123,34,97,34,58,49,125]"

# Compile natively via direct LLVM 18 IR (zero C intermediary) across multiple targets
cargo run -- build examples/sys/systems_kernels.noe -o /tmp/libkernels.so \
  --emit-ll /tmp/kernels.ll --emit-rs /tmp/kernels_ffi.rs --emit-h /tmp/kernels.h
cargo run -- build examples/sys/systems_kernels.noe --target aarch64 --crate-type obj -o /tmp/kernels_arm64.o
cargo run -- build examples/sys/systems_kernels.noe --target wasm32 --crate-type obj -o /tmp/kernels_wasm.o
cargo run -- build examples/sys/systems_kernels.noe --target no_std --crate-type obj -o /tmp/kernels_nostd.o

# Constrained decoding (GBNF, prompt card, or stateful type/register prefix validation)
cargo run -- mask --format gbnf
cargo run -- mask --check-prefix examples/sys/systems_kernels.noe

# Inspect unified NIR CFG/SSA, pack .noeb v2 capsules & project formal safety audit certificates
cargo run -- nir examples/sys/systems_kernels.noe --hash
cargo run -- pack examples/sys/systems_kernels.noe -o /tmp/kernels.noeb
cargo run -- lens /tmp/kernels.noeb

# Run the Unitree Dex5-S pen-spinning reflex capsule (227B .noeb v1 / 359B .noeb v2)
cargo run -- lens examples/dex_pen_spin.noe
cargo run -- run examples/dex_pen_spin.noe --input "0,0,0.22,0.707,0.707,0.05" --trace
```

---

## What Noesis Code Looks Like

Humans don't maintain 52-register lockstep state machines; LLMs emit them effortlessly without brackets, operator-precedence puzzles, or lifetime annotations. From [`examples/sys/systems_kernels.noe`](examples/sys/systems_kernels.noe):

```text
!N2

// 2D Affine Bounds-Proven @Q8 Vector Reranker (0 inner-loop bounds checks, 0 `unsafe`)
fn q8_batch_rerank %0:ro<f32> %1:ro<u8> %2:mut<f32> %3:usize %4:usize %5:f32 %6:f32 -> void
  %7:usize = len %0
  %8:usize = len %1
  %9:usize = len %2
  guard <= %4 %7
  guard <= %3 %9
  %10:usize = mul_checked %3 %4
  guard <= %10 %8
  for_range %11 0 %3
    %12:usize = mul %11 %4
    %13:f32 = reduce_add 0.0 %4 %14
      %15:usize = add %12 %14
      %16:u8 = ld %1 %15
      %17:f32 = cast f32 %16
      %18:f32 = add %17 %6
      %19:f32 = mul %18 %5
      %20:f32 = ld %0 %14
      %21:f32 = mul %19 %20
      yield %21
    st %2 %11 %13
  end
  ret
end
```

---

## Architecture & Repository Map

- **`stdlib/core/` & `src/core_lib/` — `noesis::core` (`no_std` Pure-Noesis Standard Library)**:
  - 9 zero-`unsafe`, zero-libc `!N2` modules (`arena_vec`, `swisstable`, `btree`, `sort`, `json_tape`, `lz4`, `blake3`, `utf8`, `q8_tensor`) & `CoreModuleLoader`.
- **`src/parallel/`, `src/io_pal/`, `src/sync_os/`, `src/net_std/`, `src/sec_std/` — `noesis::std` Runtime & Standard Library**:
  - [`src/parallel/`](src/parallel/mod.rs) — Chase-Lev work-stealing pool (`par_for`/`par_reduce`/`par_join`), `atomic<u32|u64>`, compile-time `E3007` data-race verifier.
  - [`src/io_pal/`](src/io_pal/mod.rs) — OS PAL, move-only `OwnedBuf`, Linux `io_uring` / `epoll` & macOS `kqueue` completion rings, zero-`Pin` bounded `ArenaExecutor`.
  - [`src/sync_os/`](src/sync_os/mod.rs) — `Mutex`/`RwLock`/`Barrier`/`Once`/MPMC `Channel`/TLS, `ProcessCommand`, POSIX/Windows `NoesisPath`, signals, `TimerWheel`, Windows `IOCP` & MSVC ABI.
  - [`src/net_std/`](src/net_std/mod.rs) — Async TCP/UDP/Unix sockets, zero-copy `fs`, zero-copy HTTP/1.1 parser/server/client, ISO-8601 `time` & structured `log`.
  - [`src/sec_std/`](src/sec_std/mod.rs) — `#![forbid(unsafe_code)]` OS CSPRNG, `SHA-256`/`HKDF`/`ChaCha20-Poly1305`/`X25519`/`Ed25519`, RFC 8446 TLS 1.3 & HTTPS, `LZ4`/`Gzip`/`Zstd`, zero-alloc formatter & linear-time `Regex`.
- **`src/jit/` — Tier-1 Sub-Millisecond Native `x86_64` JIT**:
  - [`x86_64.rs`](src/jit/x86_64.rs), [`lower.rs`](src/jit/lower.rs), [`abi.rs`](src/jit/abi.rs), [`memory.rs`](src/jit/memory.rs), [`runtime.rs`](src/jit/runtime.rs) — Pure-Rust `x86_64` encoder, System V ABI lowering, strict W^X `mmap`/`mprotect` pages, and dynamic invocation harness.
- **`src/nir/` — Unified IR, Binary Codec, E-Graph Superoptimizer & Direct LLVM 18 Backend**:
  - [`ir.rs`](src/nir/ir.rs), [`lower_n1.rs`](src/nir/lower_n1.rs), [`lower_n2.rs`](src/nir/lower_n2.rs) — Canonical typed CFG/SSA `NIR` unifying `!N1` and `!N2`.
  - [`hash.rs`](src/nir/hash.rs) & [`codec.rs`](src/nir/codec.rs) — Pure-Rust BLAKE3-256 structural hashing & lossless `.noeb` v2 (`NOE\x02`) codec.
  - [`interp.rs`](src/nir/interp.rs) — Reference `NIR` evaluator.
  - [`opt/`](src/nir/opt/mod.rs) — Pure-Rust E-Graph equality-saturation superoptimizer, value-range narrow-SIMD planner, DCE/LICM, and Auto-SoA analyzer.
  - [`llvm/`](src/nir/llvm/mod.rs) — Direct `NIR -> LLVM 18 IR` emitter & multi-target native linker (`x86_64`, `aarch64`, `wasm32-simd128`, `no_std`).
- **`src/tune/` — Hybrid Differentiable Optimizer (`noesis tune`)**:
  - [`dual.rs`](src/tune/dual.rs), [`autodiff.rs`](src/tune/autodiff.rs), [`cmaes.rs`](src/tune/cmaes.rs), [`reflex.rs`](src/tune/reflex.rs) — Forward-mode `Dual64` AutoDiff over `NIR`, pure-Rust Hansen CMA-ES, and `@Q8`/`@Q4` quantization-aware tuning.
- **`src/mcp/` & `skills/noesis/` — Single-Binary Coding Agent Integration**:
  - [`protocol.rs`](src/mcp/protocol.rs), [`tools.rs`](src/mcp/tools.rs), [`skills.rs`](src/mcp/skills.rs), [`SKILL.md`](skills/noesis/SKILL.md) — Built-in `noesis skills` & stdio JSON-RPC `noesis mcp` server.
- **`src/sys/frontend/` — General-Purpose Systems Frontend & Isolated `trusted` PAL**:
  - [`modules.rs`](src/sys/frontend/modules.rs), [`generics.rs`](src/sys/frontend/generics.rs), [`enums.rs`](src/sys/frontend/enums.rs), [`utf8.rs`](src/sys/frontend/utf8.rs) — Multi-file `use` modules, monomorphized generics & generic SoA, tagged `enum`/`match`, and RFC 3629 UTF-8 `str`.
  - [`structs.rs`](src/sys/frontend/structs.rs), [`closures.rs`](src/sys/frontend/closures.rs), [`cfg_const.rs`](src/sys/frontend/cfg_const.rs), [`trusted.rs`](src/sys/frontend/trusted.rs) — Nested value structs, `[T; N]`, `interface`/`impl`, `fn` pointers, explicit-capture closures, `dyn<I>`, `.rodata` tables, `cfg(...)`, and capability-gated `!N2 trusted` FFI/MMIO/`asm`.
- **`src/sys/` — Core Compiler, Formal Verifier & AI Toolchain**:
  - [`ast.rs`](src/sys/ast.rs) & [`parser.rs`](src/sys/parser.rs) — Core `!N2` AST & parser (`i8..i128`, `u8..u128`, `f16`/`bf16`/`f32`/`f64`, `ro`/`mut`/`own`/`soa`/`res`/`arena`/`vec<T,L>`, `requires`/`ensures`, `align(N)`).
  - [`prover.rs`](src/sys/prover.rs) & [`octagon.rs`](src/sys/octagon.rs) — `2N × 2N` Octagon/Presburger relational bounds solver, linear capability & `own<T>` ownership checker, cross-function contract verifier, and SIMD bounds prover.
  - [`codegen.rs`](src/sys/codegen.rs) — C11 fallback backend & Safe Rust / C FFI wrapper generator.
  - [`mask.rs`](src/sys/mask.rs), [`mask_engine.rs`](src/sys/mask_engine.rs), [`diag.rs`](src/sys/diag.rs), [`lens.rs`](src/sys/lens.rs) — GBNF & stateful type/register-aware constrained decoding, counterexample-witness 1-turn self-healing diagnostics, and formal audit certificates.
- **`bench/` — `Noesis-Bench` & Multi-Core Server Showcase**:
  - [`bench/noesis_bench/`](bench/noesis_bench/mod.rs) · [`bench/leaderboard/LEADERBOARD.md`](bench/leaderboard/LEADERBOARD.md) · [`bench/leaderboard/SERVER_SHOWCASE.md`](bench/leaderboard/SERVER_SHOWCASE.md)
- **`src/` — Compact Reflex Capsule Runtime**:
  - [`ir.rs`](src/ir.rs), [`parser.rs`](src/parser.rs), [`binary.rs`](src/binary.rs), [`vm.rs`](src/vm.rs), [`lens.rs`](src/lens.rs) — `!N1` prefix SSA IR, `.noeb` v1 codec, and fuel-metered telemetry VM.
- **`docs/` — Specification & Architecture**:
  - [`docs/SPEC.md`](docs/SPEC.md) · [`docs/ROADMAP.md`](docs/ROADMAP.md) · [`docs/PROJECT_BOARD.md`](docs/PROJECT_BOARD.md)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
