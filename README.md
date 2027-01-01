# Noesis (`Νόησις`)

> **The Post-Human General Systems Programming Language.**
> *Designed for Transformer attention, not human retinas. Zero-shot native to every LLM. Provably memory- and bounds-safe without `unsafe`. Faster than idiomatic Rust.*
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [Spec v1.0](docs/SPEC-v1.0.md) | [Memory Model](docs/MEMORY_MODEL.md) | [Launch Paper](docs/LAUNCH_PAPER.md) | [RFC Process](docs/RFC_PROCESS.md)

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

- **Self-Hosting Compiler (`selfhost/noesisc.noe`)**: A complete 5,627-line pure-Noesis (`0 unsafe`, `0 trusted`, 551 statically eliminated bounds checks) compiler achieving bit-exact **Stage-1 == Stage-2 == Stage-3** SHA-256/BLAKE3 fixed-point identity at **2.83 ms** warm self-compilation (**16.7x** faster than `rustc`).
- **Dual Native Backends & 8-Target Tier-1 Cross-Compilation (`noesis build`, `noesis matrix`)**:
  - **Tier-1 Native `x86_64` JIT (`noesis run --jit`)**: Pure-Rust machine-code emitter compiling `NIR` directly into W^X-protected executable memory in **27–79 µs** for instant AI agent edit-run-verify loops.
  - **Tier-2 Direct LLVM 18 IR, ThinLTO/Full LTO & PGO**: Emits LLVM 18 opaque-pointer IR directly from optimized `NIR` (`noalias`, `nounwind`, `reassoc contract`, narrow-lane SIMD strip-mining, `<L x T>` vectors) targeting **8 Tier-1 platforms** (`x86_64-pc-linux-gnu`, `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin` Mach-O, `x86_64-pc-windows-msvc` COFF, `wasm32-simd128`, and bare-metal `no_std` `riscv64-unknown-none-elf` & ARM Cortex-M `thumbv7em-none-eabihf`).
- **Formal Safety, Memory Model & Soundness Verification (`0 unsafe`)**:
  - A `2N × 2N` relational Octagon/Presburger solver proves slice bounds, 2D affine indexing, power-of-two bitmasks, cross-function `requires`/`ensures` contracts, SIMD vector ranges (`idx + Lanes <= len`), and exact-once linear `own<T>` ownership at compile time.
  - Backed by the normative [Memory Model](docs/MEMORY_MODEL.md), a Miri-grade dynamic UB Sanitizer Oracle (`src/ub_oracle`), an independent SMT Octagon oracle + multi-backend differential fuzzer + ASan/UBSan harness (`src/model_fuzz`), and the frozen [`conformance/v1.0/`](conformance/v1.0/manifest.json) suite.
- **Native Columnar `SoA`, Portable SIMD & Extended Numerics**: First-class `schema`/`soa_ro`/`soa_mut` tables, explicit `align(16|32|64)`, `i8..i128` / `u8..u128` / `f16` / `bf16` / `f32` / `f64`, zero-UB bit/saturating/widening intrinsics, and portable `vec<T, Lanes>` lowering directly to AVX-512 / AVX2 / NEON / WASM SIMD128.
- **Production `noesis::core` (`no_std`) & `noesis::std` Standard Libraries**:
  - **`noesis::core` (`no_std`, 0 `unsafe`, 0 libc)**: 9 pure-Noesis `!N2` modules (`arena_vec`, `swisstable`, `btree`, `sort`, `json_tape`, `lz4`, `blake3`, `utf8`, `q8_tensor`) compiling cleanly to host libraries and bare-metal `riscv64`/`thumbv7em` ELF objects.
  - **Multi-Core Work-Stealing & Async Completion-Ring Runtime**: Zero-dependency Chase-Lev work-stealing pool (`par_for`, `par_reduce`, `par_join`, `atomic<u32|u64>` with compile-time `E3007` data-race freedom), Linux `io_uring`/`epoll` + macOS `kqueue` + Windows `IOCP` completion rings, move-only `OwnedBuf`, and zero-`Pin` `ArenaExecutor`.
  - **Complete OS, Networking, Security & Data Stdlib**: `std::sync`, `std::net` (TCP/UDP/Unix), zero-copy `std::fs` & `std::http` (HTTP/1.1 keep-alive/chunked), process/env/path/signal/timers, plus `#![forbid(unsafe_code)]` TLS 1.3/HTTPS, OS CSPRNG, constant-time `SHA-256`/`HKDF`/`ChaCha20-Poly1305`/`X25519`/`Ed25519`, streaming `LZ4`/`Gzip`/`Zstd`, zero-alloc UTF-8 formatting, and ReDoS-immune linear-time `Regex`.
  - **Isolated `trusted` Hardware & FFI PAL Boundary**: Enforces `0 unsafe` / `0 trusted` in application code (`E3008`) while isolating kernel/MMIO/C-ABI interop in capability-gated `!N2 trusted` modules with BLAKE3 manifest pinning.
- **Single-Binary AI-Native & Polyglot Toolchain**:
  - **Zero-Install Agent Integration**: Built-in `noesis skills` emits the universal Coding Agent `SKILL.md` directly from the single binary (plus `noesis skills install`), and `noesis mcp` serves a zero-dependency stdio JSON-RPC MCP server.
  - **1-Command Polyglot Packaging (`noesis bind`)**: Package verified Noesis kernels into zero-copy **Safe Rust crates**, **Python PEP 3118 / `.whl`**, **Node.js N-API `.node`**, **C/C++17** (`pkg-config` + `CMake`), and **WebAssembly SIMD128** modules.
  - **Enterprise Auditability & Observability**: `noesis lens --v2 --sign` generates RFC 8032 Ed25519-signed JSON/HTML audit certificates & Rust-like human pseudocode projections; ELF64 DWARF v5 / Windows PDB / `perf` / Flamegraph SVG symbols; native `noesis test`, `noesis bench`, and BLAKE3-preserving `noesis fmt`; Salsa-style incremental `QueryDb`, signed registry, and air-gapped offline `vendor`.

---

## Native Benchmarks: Noesis vs. Rust (`rustc -O3`) & Python

Reproduce the self-hosting bootstrap, production hybrid dogfooding, 7-domain kernel suite, 10-task [`Noesis-Bench` Leaderboard](bench/leaderboard/LEADERBOARD.md), or multi-core [`HTTP/Vector-KV Server Showcase`](bench/leaderboard/SERVER_SHOWCASE.md) on your own hardware:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example selfhost_bootstrap
RUSTFLAGS="-C target-cpu=native" cargo run --release --example server_showcase
RUSTFLAGS="-C target-cpu=native" cargo run --release --example dogfood_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release --example noesis_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_vs_rust
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_json
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_swisstable
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_sort
```

Measured on Intel Xeon Platinum 8581C (`x86_64`, AVX-512, Linux `io_uring`, Clang 18.1.3 vs `rustc 1.100.0`), **0 `unsafe` blocks in Noesis**:
- **Stage-1 == Stage-2 == Stage-3 Self-Hosting (`selfhost/noesisc.noe`)**: Bit-exact SHA-256 & BLAKE3 fixed-point identity; **2.83 ms** warm self-compile (**16.7x** faster than `rustc`).
- **Full-Stack Multi-Core HTTP/1.1 + JSON + SwissTable KV + `@Q8` Vector Server**: **2.06x** geometric-mean QPS speedup vs. idiomatic Safe Rust (**107,162 QPS** vs. 37,537 QPS mixed; **7.41x** lower P99 latency: **126.2 µs** vs. 935.4 µs; **+0 KiB** post-warmup RSS delta across 24,000 requests).
- **Production Hybrid Drop-In Dogfooding ([`DOGFOOD_REPORT.md`](bench/leaderboard/DOGFOOD_REPORT.md))**: Rust+Noesis (`#![forbid(unsafe_code)]`) achieves **6.55x P50 / 8.21x P99** speedup (**83.5%** CPU saved); Python+Noesis (PEP 3118 zero-copy `.whl`) achieves **282.9x P50 / 138.9x P99** speedup (**99.59%** CPU saved).
- **10-Task Systems Suite (`Noesis-Bench`)**: **10/10** tasks faster than Safe Rust (**1.87x** geometric mean, **310** inner-loop bounds checks statically proven & eliminated, **50/50** 1-turn witness self-healing).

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

### From a release: Linux x86-64

The GNU/Linux x86-64 package gate targets Ubuntu 24.04 LTS (glibc 2.39,
the support floor) and Debian 13 (glibc 2.41). This applies to candidates
built with the new gate, **not v1.2.0**, whose published x64 binary requires
glibc 2.43. Until a gated release is published, build from source on these
distributions. This gate does not cover ARM, musl, Windows or macOS.

Once a gated release is available, select its exact published tag and install
the checksum-verified archive from that same release, then try this in an
empty directory. No checkout, Rust, C compiler or LLVM is needed
for this JIT example.

```sh
TAG=vX.Y.Z # replace with the exact gated release tag (not v1.2.0)
curl -fsSL "https://github.com/nightwhite/noesis/releases/download/${TAG}/install.sh" -o install.sh &&
  sh install.sh --version "$TAG" --verify-checksum
export PATH="$HOME/.noesis/bin:$PATH"
printf '!N3\nfn main() -> i64 { ret 7 }\n' > hello.noe
noesis check hello.noe
noesis run --jit hello.noe --fn main
# First result line: 7
```

### From a source checkout

Clone the repository to use Cargo and the examples below. The LLVM AOT
backend additionally needs a compatible Clang; it is not required for the
binary quick start.

```bash
git clone https://github.com/nightwhite/noesis.git
cd noesis
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
cargo test

# Print the built-in Coding Agent SKILL.md or start the single-binary MCP server
noesis skills
noesis skills install --agent all
noesis mcp

# Verify types, linear ownership, contracts & bounds proofs (with witness + 1-turn JSON patch)
noesis check examples/sys/systems_kernels.noe --diag json

# Execute immediately via the sub-millisecond Tier-1 x86_64 native JIT
noesis run --jit examples/sys/systems_kernels.noe \
  --fn json_delim_scan --args "[123,34,97,34,58,49,125]"

# Cross-compile & verify across all 8 Tier-1 targets (Linux, macOS, Windows, WASM, RISC-V, ARM Cortex-M)
noesis matrix examples/sys/systems_kernels.noe

# Package a zero-copy binding for Rust, Python, Node.js, C/C++, or WASM
noesis bind examples/sys/systems_kernels.noe --lang python -o /tmp/noesis_py_pkg

# Generate an Ed25519-signed formal audit certificate (JSON/HTML) or Rust-like human projection
noesis lens examples/sys/systems_kernels.noe --v2 --format html --sign -o /tmp/audit.html
noesis lens examples/sys/systems_kernels.noe --v2 --format pseudo

# Native parallel tests, statistical microbenchmarks & BLAKE3-preserving formatting
noesis fmt examples/sys/systems_kernels.noe --check
noesis test examples/sys/
noesis bench examples/sys/systems_kernels.noe --backend jit

# Inspect unified NIR CFG/SSA, pack .noeb v2 capsules & run reflex capsules
noesis nir examples/sys/systems_kernels.noe --hash
noesis pack examples/sys/systems_kernels.noe -o /tmp/kernels.noeb
noesis run examples/dex_pen_spin.noe --input "0,0,0.22,0.707,0.707,0.05" --trace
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
