# Noesis (`Νόησις`)

> **The First Post-Human General Systems Programming Language.**
> *Designed for Transformer attention, not human retinas. Zero-shot native to every LLM. Provably memory- and bounds-safe without `unsafe`. Faster than idiomatic Rust.*
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [Language Spec](docs/SPEC.md) | [Roadmap (v0.1 → v1.0)](docs/ROADMAP.md) | [Project Board (#5)](https://github.com/users/nightwhite/projects/5)

---

## Manifesto: Why Build a Systems Language Humans Don't Read?

Every systems language in history—C, C++, Go, Zig, and Rust—was engineered around a biological constraint: **human working memory ($7 \pm 2$ items)**. To keep code legible to human eyes, languages introduce multi-layered syntactic sugar, object-oriented `AoS` (`Vec<Struct>`) layouts, lifetime elision rules, macro hygiene, and implicit trait coercions.

When **AI Coding Agents** become the primary authors of systems software, those human conveniences invert into liabilities:
1. **Implicit Rules Hurt Zero-Shot LLM Accuracy**: 80% of LLM compile failures in Rust stem from human ergonomic shortcuts (lifetime elision puzzles, nested borrow interactions, macro expansion) rather than algorithmic logic.
2. **Human Abstractions Leave 2x–10x Hardware Performance on the Table**: Safe Rust inserts runtime slice bounds checks (`panic_bounds_check`), defaults to sequential IEEE-754 float loops that block SIMD FMA vectorization, and encourages pointer-heavy `AoS` layouts. Eliminating these in Rust requires dropping into `unsafe` and hand-writing ugly multi-cursor state machines humans refuse to maintain.

**Noesis** (*Νόησις* — classical Greek for *pure unmediated rational intuition*) follows **Three Constitutional Premises**:
1. **Is AI naturally great at it?** Zero arbitrary ciphers; 100% universal single-token CS primitives (`i64`, `u8`, `f32`, `ro<T>`, `mut<T>`, `soa_ro<S>`, `arena`, `res<T,E>`, `fma`, `ld`, `st`, `sel`, `reduce_add`, `while_lt`) + `noesis mask` GBNF constrained decoding & `--diag json` counterexample diagnostics.
2. **Does it generalize across all systems domains?** Turing-complete general control flow, linear `arena` bump regions, `split_mut` disjoint slices, native columnar `schema`/`soa<Schema>`, zero-unwind `res<T,E>`, and inline `@Q8` quantized Reflex Tables.
3. **When in doubt, stand on Rust's shoulders—then remove the human tax**: Explicit immutability by default, exclusive linear capability slices & columns (`noalias`/`restrict` without lifetime syntax), and **100% compile-time Presburger symbolic bounds proving** (zero runtime bounds checks, zero `unsafe` keyword).

---

## Live 7-Domain Benchmark: Noesis `v0.3` (`!N2` Native AOT) vs. Rust (`rustc -O3`)

Reproduce every benchmark on your own hardware (both `rustc` and `noesisc` compiled with `-O3` and `-C target-cpu=native` / `-march=native`):

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_vs_rust
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_json
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_swisstable
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_sort
```

Measured on Intel Xeon Platinum 8581C (`x86_64`, AVX-512, Clang 18.1.3 vs `rustc 1.100.0`), **0 `unsafe` blocks in Noesis**, **275 inner-loop bounds checks statically proven & eliminated across the 7 benchmark suites**:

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

### Drop-In Zero-Copy Interop (`C` / `Rust` / `Python` / `Node`)

Compile any `.noe` systems module into a zero-dependency native shared library (`.so`) alongside **auto-generated Safe Rust FFI wrappers** and C headers, plus a formal proof certificate via `noesis lens`:

```bash
# 1. Verify types, linear slice aliasing, and static bounds proofs
cargo run -- check examples/sys/systems_kernels.noe

# 2. Render the Human Formal Safety & Bounds-Elimination Certificate
cargo run -- lens examples/sys/systems_kernels.noe

# 3. Compile to native AVX-512/NEON .so + generate Safe Rust & C headers
cargo run -- build examples/sys/systems_kernels.noe \
  -o /tmp/libkernels.so \
  --emit-rs /tmp/kernels_ffi.rs \
  --emit-h  /tmp/kernels.h
```

---

## Compact Reflex Capsule Dialect (`!N1` — Sub-250-Byte Edge & Robotics Policies)

Noesis also includes the ultra-compact **`!N1` Reflex Capsule Dialect** (`.noe` ↔ `.noeb` binary AST isomorphism) for **Heuristic Learning** and bare-metal robotics reflexes—expressing Jiayi Weng's [365-byte Unitree Dex5-S 22-DoF pen-spinning policy](https://trinkle23897.github.io/beating-neural-nets/) in **27 prefix SSA logic tokens** and a **227-byte `.noeb` binary capsule** (**-37.8%** smaller than Python `365b.py`, statically proven to halt in exactly 492 VM instructions):

```bash
cargo run -- lens examples/dex_pen_spin.noe
cargo run -- pack examples/dex_pen_spin.noe -o /tmp/dex_pen_spin.noeb
cargo run -- run /tmp/dex_pen_spin.noeb --input "0,0,0.22,0.707,0.707,0.05" --trace
```

---

## Architecture & Repository Map

- [`src/sys/ast.rs`](src/sys/ast.rs) — `!N2` General-Purpose Systems AST (`i8..i64`, `u8..u64`, `usize`, `f32`, `f64`, `bool`, linear `ro<T>` / `mut<T>` capability slices).
- [`src/sys/parser.rs`](src/sys/parser.rs) — Zero-sugar, single-pass `!N2` SSA & structured control-flow parser.
- [`src/sys/prover.rs`](src/sys/prover.rs) — Compile-time Linear Alias Verifier & Symbolic Bounds Prover (Transitive Inequalities, 2D Checked-Multiply Affine Theorem, Divide-and-Conquer Midpoint Theorem, Multi-Cursor Conservation-of-Span Inductive Invariants).
- [`src/sys/codegen.rs`](src/sys/codegen.rs) — Native AOT machine-code compiler driver (`Clang/GCC -O3 -march=native`), Value-Range SIMD Strip-Miner, branchless `cmov` selector, and Safe Rust / C FFI emitter.
- [`src/sys/lens.rs`](src/sys/lens.rs) & [`src/lens.rs`](src/lens.rs) — Human Formal Proof & Mathematical Audit Lenses.
- [`src/ir.rs`](src/ir.rs), [`src/binary.rs`](src/binary.rs), [`src/vm.rs`](src/vm.rs) — `!N1` prefix SSA IR, `.noeb` binary capsule codec, and fuel-metered Heuristic Learning telemetry VM.
- [`examples/bench_vs_rust.rs`](examples/bench_vs_rust.rs) — Reproducible 4-domain head-to-head native benchmark against `rustc -O3`.
- [`docs/SPEC.md`](docs/SPEC.md) — Formal Noesis v0.2 Language Specification.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Noesis v1.0 Endgame Architecture Blueprint & Phased Roadmap (`v0.1` → `v1.0`).
- [`docs/PROJECT_BOARD.md`](docs/PROJECT_BOARD.md) — Live GitHub Milestone & Swarm Kanban Project Board.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
