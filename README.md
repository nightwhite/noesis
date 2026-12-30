# Noesis (`Νόησις`)

> **The First Post-Human General Systems Programming Language.**
> *Designed for Transformer attention, not human retinas. Zero-shot native to every LLM. Provably memory- and bounds-safe without `unsafe`. Faster than idiomatic Rust.*
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [Language Spec](docs/SPEC.md) | [Roadmap (v0.1 → v1.0)](docs/ROADMAP.md) | [Live Project Board](docs/PROJECT_BOARD.md) | [GitHub Project (#5)](https://github.com/users/nightwhite/projects/5)

[![Progress](https://img.shields.io/badge/v1.0%20Rust--Peer%20Plan-13%2F40%20PRs%20(33.9%25)-blue)](docs/PROJECT_BOARD.md)
[![Tests](https://img.shields.io/badge/tests-163%20passed%20%7C%200%20failed-brightgreen)](tests/)
[![Dependencies](https://img.shields.io/badge/cargo%20deps-0%20external-success)](Cargo.toml)
[![Safety](https://img.shields.io/badge/application%20layer-0%20unsafe%20%7C%200%20bounds--checks-orange)](src/sys/prover.rs)

---

## Current Status (`v0.4-dev` — M1–M3 Shipped, M4 Wave 1 & Wave 2 Merged)

Noesis is being developed in public via multi-worktree Swarm PRs against a **100% Rust-peer 40-PR / 45-Issue `v1.0` master plan** tracked on [GitHub Project #5](https://github.com/users/nightwhite/projects/5) (`163/163` tests green, `59,819` LOC, `0` external Cargo dependencies, `0` clippy warnings):

- **✅ Unified `NIR` & Lossless `.noeb` v2 (`src/nir/`)**: Absorbs both `!N1` reflex capsules and `!N2` general systems modules into a single typed SSA/CFG intermediate representation with pure-Rust **BLAKE3-256** structural hashing (18 official vectors), compact `.noeb` v2 (`NOE\x02`) capsules (`359 B` pen-spinning policy; `-75%` to `-80.6%` vs `.noe` source), and 256-drop bit-exact `NirInterp`.
- **✅ Full General-Purpose Systems Frontend (`src/sys/frontend/`)**: Multi-file `use` modules with `pub` visibility & cycle detection, compile-time monomorphized generics (`<T:Ord|Eq|Num|Int|Float>`) & generic `SoA` schemas, arbitrarily nested value `struct`s, fixed arrays `[T; N]`, tagged `enum` + exhaustive `match`, `interface`/`impl` & static trait bounds, first-class `fn` pointers, explicit-capture closures, runtime `dyn<Interface>` dispatch, `.rodata` constant tables, `cfg(...)` conditional compilation, and 0-`unsafe` RFC 3629 UTF-8 `str`.
- **✅ Formal Zero-`unsafe` Prover & Linear Ownership (`src/sys/prover.rs`, `src/sys/octagon.rs`)**: Full `2N × 2N` relational **Octagon/Presburger** solver with counterexample witnesses, linear `ro<T>` / `mut<T>` / `split_mut` / `arena` / move-only `own<T>` (compile-time rejection of leaks, double-free, use-after-move, and aliasing), cross-function `requires`/`ensures` contracts, and overflow-safe SIMD vector bounds proofs (`idx + Lanes <= len`).
- **✅ Extended Numerics, Alignment & Explicit Portable SIMD (`src/sys/`)**: Full `i8..i128`, `u8..u128`, `usize`, `f16`/`bf16`/`f32`/`f64`, `bool`; zero-UB bit/saturating/widening intrinsics (`clz`/`ctz`/`bswap`/`bitrev`/`rotl`/`rotr`/`add_sat`/`sub_sat`/`mul_hi`); explicit `align(16|32|64)`; and first-class portable `vec<T, Lanes>` (`2..64` lanes) lowering cleanly to AVX-512/AVX2/NEON.
- **✅ Pure-Rust E-Graph Superoptimizer (`src/nir/opt/`)**: Equality saturation with congruence closure, cost-guided FMA fusion, bitmask/shift strength reduction, CSE/DCE, loop-invariant code motion (LICM), Auto-SoA bandwidth analysis, and value-range narrow-lane SIMD strip-mining planner (`u8` 64-wide AVX-512).
- **✅ AI-Native Toolchain (`src/sys/mask.rs`, `src/sys/diag.rs`)**: `noesis mask` GBNF constrained-decoding grammar + compact LLM prompt card, plus `noesis check --diag json` structured machine diagnostics (`E3001`–`E3006`).
- **🎯 Next Up (`M4 Wave 3`)**: Tier-1 sub-millisecond in-memory Native JIT (`#24`) & Tier-2 direct LLVM IR backend + multi-target linker (`#25`), closing `v0.4` with zero external C compiler dependency.

---

## Manifesto: Why Build a Systems Language Humans Don't Read?

Every systems language in history—C, C++, Go, Zig, and Rust—was engineered around a biological constraint: **human working memory ($7 \pm 2$ items)**. To keep code legible to human eyes, languages introduce multi-layered syntactic sugar, object-oriented `AoS` (`Vec<Struct>`) layouts, lifetime elision rules, macro hygiene, and implicit trait coercions.

When **AI Coding Agents** become the primary authors of systems software, those human conveniences invert into liabilities:
1. **Implicit Rules Hurt Zero-Shot LLM Accuracy**: Most LLM compile failures in Rust stem from human ergonomic shortcuts (lifetime elision puzzles, nested borrow interactions, macro expansion) rather than algorithmic logic.
2. **Human Abstractions Leave 2x–10x Hardware Performance on the Table**: Safe Rust inserts runtime slice bounds checks (`panic_bounds_check`), defaults to sequential IEEE-754 float loops that block SIMD FMA vectorization, and encourages pointer-heavy `AoS` layouts. Eliminating these in Rust requires dropping into `unsafe` and hand-writing multi-cursor state machines humans refuse to maintain.

**Noesis** (*Νόησις* — classical Greek for *pure unmediated rational intuition*) follows **Three Constitutional Premises**:
1. **Is AI naturally great at it?** Zero arbitrary ciphers; 100% universal single-token CS primitives (`i64`, `u8`, `f32`, `ro<T>`, `mut<T>`, `own<T>`, `soa_ro<S>`, `arena`, `res<T,E>`, `vec<T,L>`, `fma`, `ld`, `st`, `sel`, `reduce_add`, `while_lt`) + `noesis mask` GBNF constrained decoding & `--diag json` counterexample diagnostics.
2. **Does it generalize across all systems domains?** Multi-file modules, monomorphized generics, nested value structs, `[T; N]`, algebraic `enum`/`match`, `interface`/`dyn`, closures, `arena` + `own<T>` + `split_mut`, columnar `schema`/`soa<Schema>`, zero-unwind `res<T,E>`, portable SIMD, and inline `@Q8` quantized Reflex Tables.
3. **When in doubt, stand on Rust's shoulders—then remove the human tax**: Explicit immutability by default, exclusive linear capabilities (`noalias`/`restrict` without lifetime syntax), and **100% compile-time Octagon/Presburger symbolic bounds proving** (zero runtime bounds checks, zero `unsafe` in application code).

---

## Live 7-Domain Benchmark: Noesis Native AOT vs. Rust (`rustc -O3`)

Reproduce every benchmark on your own hardware (both `rustc` and Noesis compiled with `-O3` and `-C target-cpu=native` / `-march=native`):

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_vs_rust
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_json
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_swisstable
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_sort
```

Measured on Intel Xeon Platinum 8581C (`x86_64`, AVX-512, Clang 18.1.3 vs `rustc 1.100.0`), **0 `unsafe` blocks in Noesis**, **275 inner-loop bounds checks statically proven & eliminated across the 7 benchmark suites** (309+ across all verified suites):

| Systems Domain & Workload | Rust (`rustc -O3 -C target-cpu=native`) | Noesis `!N2` Native (`0 unsafe`, `0 bounds-check`) | Speedup vs. Rust | Key Zero-Unsafe Proof & Mechanism |
| :--- | :---: | :---: | :---: | :--- |
| **1. Financial / Telemetry Tick Filter** (`1,048,576` ticks) | `4,575 µs` (AoS iter)<br>`4,353 µs` (SoA loop) | **`467 µs`** | **9.80x** vs AoS<br>**9.32x** vs SoA | `SoA` linear `restrict` slices + associative `reduce_add` unlocking 16-wide AVX-512 `vfmadd` |
| **2. Raw Delimiter Byte-Stream Scanner** (`16 MiB` buffer) | `5,703 µs` (`2.94 GB/s`) | **`1,028 µs` (`16.31 GB/s`)** | **5.54x** | Value-range `[0, 1]` auto-strip-mining into 64-lane `uint8_t` AVX-512BW accumulators |
| **3. `@Q8` Vector DB Similarity Rerank** (`4,096 × 256` weights) | `730 µs` | **`74 µs`** | **9.84x** | Compile-time **2D Affine Bounds Proof** (`r*C + c < R*C <= len`) |
| **4. Sorted Index Binary Search** (`131,072` queries / `65,536` keys) | `3,774 µs` (`std::slice::partition_point`*) | **`3,313 µs`** | **1.14x** | 4-way lockstep MLP Shar search via **Conservation-of-Span** (*beats `libcore` `unsafe`) |
| **5. Zero-Copy JSON Structural Tape Parser** (`8 MiB`, full escapes) | `10,468 µs` (`0.80 GB/s`)<br>`9,103 µs` (count-only) | **`3,160 µs` (`2.65 GB/s`)**<br>**`2,524 µs` (`3.32 GB/s`)** | **3.31x** (tape)<br>**3.61x** (count) | Branchless quote/escape state machine + lagging-cursor tape proof (`%w <= %i < len`) |
| **6. Open-Addressing SwissTable Hash Lookup** (`524,288` mixed queries) | `11,855 µs` (`22.61 ns/op`, SipHash)<br>`4,631 µs` (`8.83 ns/op`, Fair FibHash*) | **`3,796 µs` (`7.24 ns/op`)** | **3.12x** vs SipHash<br>**1.22x** vs `hashbrown`* | `guard_pow2` bitmask theorem (`101` BCs eliminated) + SWAR8 ctrl-byte scan + 2-stage prefetch |
| **7. In-Place Hybrid Quicksort** (`262,144` `u64` — Random / Pipe / Few-Unique) | `4,206 µs` / `4,622 µs` / `968 µs`<br>(`std::slice::sort_unstable`*) | **`3,978 µs` / `4,176 µs` / `884 µs`** | **1.06x – 1.11x** | Zero-heap `arena_alloc` stack + `146` BCs eliminated + 19/60-CAS branchless sorting nets (*beats `libcore` `unsafe`!) |

---

## Quick Start & CLI Workflow

```bash
# Run the full 163-test suite (zero external Cargo dependencies!)
cargo test

# 1. Verify types, linear ownership, contracts & static bounds proofs (human or LLM JSON diagnostics)
cargo run -- check examples/sys/systems_kernels.noe
cargo run -- check examples/sys/systems_kernels.noe --diag json

# 2. Emit LLM constrained-decoding GBNF grammar or compact prompt card
cargo run -- mask --format gbnf
cargo run -- mask --format prompt

# 3. Inspect unified NIR CFG/SSA & deterministic BLAKE3-256 structural hash
cargo run -- nir examples/sys/systems_kernels.noe --hash

# 4. Pack/unpack lossless .noeb v2 capsules (both !N1 reflex and !N2 systems modules)
cargo run -- pack examples/sys/systems_kernels.noe -o /tmp/kernels.noeb
cargo run -- lens /tmp/kernels.noeb

# 5. Compile to native AVX-512/NEON .so + auto-generate Safe Rust FFI & C headers
cargo run -- build examples/sys/systems_kernels.noe \
  -o /tmp/libkernels.so \
  --emit-rs /tmp/kernels_ffi.rs \
  --emit-h  /tmp/kernels.h

# 6. Run the 227B/359B Unitree Dex5-S pen-spinning reflex capsule
cargo run -- lens examples/dex_pen_spin.noe
cargo run -- run examples/dex_pen_spin.noe --input "0,0,0.22,0.707,0.707,0.05" --trace
```

---

## What Noesis `!N2` Systems Code Looks Like

Humans don't maintain 52-register lockstep state machines; LLMs emit them effortlessly without a single bracket or lifetime annotation. From [`examples/sys/systems_kernels.noe`](examples/sys/systems_kernels.noe):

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

## Architecture & Repository Map (`59,819` LOC, `0` External Crates)

- **Unified IR, Binary Codec & Superoptimizer (`src/nir/`)**:
  - [`src/nir/ir.rs`](src/nir/ir.rs), [`lower_n1.rs`](src/nir/lower_n1.rs), [`lower_n2.rs`](src/nir/lower_n2.rs) — Canonical typed CFG/SSA `NIR` absorbing both `!N1` and `!N2`.
  - [`src/nir/hash.rs`](src/nir/hash.rs) & [`src/nir/codec.rs`](src/nir/codec.rs) — Pure-Rust BLAKE3-256 structural hashing & lossless `.noeb` v2 (`NOE\x02`) codec.
  - [`src/nir/interp.rs`](src/nir/interp.rs) — Reference `NIR` evaluator (256-drop bit-exact parity on `dex_pen_spin.noe`).
  - [`src/nir/opt/`](src/nir/opt/mod.rs) — Pure-Rust E-Graph equality-saturation superoptimizer (`egraph.rs`, `rules.rs`), value-range & narrow-lane SIMD strip-mining planner (`range.rs`), DCE/LICM/guard-hoisting (`pass.rs`), and Auto-SoA analyzer (`soa.rs`).
- **General-Purpose Frontend Pipeline (`src/sys/frontend/`)**:
  - [`modules.rs`](src/sys/frontend/modules.rs), [`generics.rs`](src/sys/frontend/generics.rs), [`enums.rs`](src/sys/frontend/enums.rs), [`utf8.rs`](src/sys/frontend/utf8.rs) — Multi-file `use` modules, monomorphized generics & generic SoA, tagged `enum`/`match`, and 0-`unsafe` RFC 3629 UTF-8 `str`.
  - [`structs.rs`](src/sys/frontend/structs.rs), [`closures.rs`](src/sys/frontend/closures.rs), [`cfg_const.rs`](src/sys/frontend/cfg_const.rs) — Nested value structs, `[T; N]`, `interface`/`impl`, `fn` pointers, explicit-capture closures, `dyn<I>`, `.rodata` tables, and `cfg(...)`.
- **Core Systems Compiler & Formal Verifier (`src/sys/`)**:
  - [`ast.rs`](src/sys/ast.rs) & [`parser.rs`](src/sys/parser.rs) — `!N2` AST & parser (`i8..i128`, `u8..u128`, `f16`/`bf16`/`f32`/`f64`, `ro`/`mut`/`own`/`soa`/`res`/`arena`/`vec<T,L>`, `requires`/`ensures`, `align(N)`).
  - [`prover.rs`](src/sys/prover.rs) & [`octagon.rs`](src/sys/octagon.rs) — `2N × 2N` Octagon/Presburger relational bounds solver, linear capability & `own<T>` ownership checker, cross-function contract verifier, and SIMD bounds prover.
  - [`codegen.rs`](src/sys/codegen.rs) — Native AOT compiler driver (`-O3 -march=native`), narrow-SIMD strip-miner, portable vector lowering, and Safe Rust / C FFI generator.
  - [`mask.rs`](src/sys/mask.rs), [`diag.rs`](src/sys/diag.rs), [`lens.rs`](src/sys/lens.rs) — GBNF constrained decoding, structured JSON diagnostics, and formal audit certificates.
- **Compact Reflex Capsule Legacy Runtime (`src/`)**:
  - [`ir.rs`](src/ir.rs), [`parser.rs`](src/parser.rs), [`binary.rs`](src/binary.rs), [`vm.rs`](src/vm.rs), [`lens.rs`](src/lens.rs) — `!N1` prefix SSA IR, `.noeb` v1 codec, and fuel-metered telemetry VM.
- **Docs & Live Planning (`docs/`)**:
  - [`docs/SPEC.md`](docs/SPEC.md) · [`docs/ROADMAP.md`](docs/ROADMAP.md) · [`docs/PROJECT_BOARD.md`](docs/PROJECT_BOARD.md) · [GitHub Project #5](https://github.com/users/nightwhite/projects/5).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
