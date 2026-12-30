# Noesis (`Νόησις`)

> **An AI-native, zero-human-readability programming language unifying prefix SSA control topology and inline quantized parameter cells for Agentic Heuristic Learning.**
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [Language Specification v0.1](docs/SPEC.md)

---

## Why Abandon Human Readability?

For seventy years, every mainstream programming language—from Fortran and C to Python and Rust—was shaped around a single biological bottleneck: **human visual parsing and working memory**. Multi-character English keywords, balanced parentheses, indentation rules, identifier naming conventions, and strict separation between "source code" and "model weights" exist purely as a **Human Cognitive Tax**.

When frontier Coding Agents perform **Heuristic Learning (HL)**—directly searching discrete program space by writing policies, executing trajectories, observing telemetry, and mutating code without runtime neural networks—human-centric languages become actively hostile:

1. **Token Inflation**: 60%–80% of LLM tokens in Python/C++ are spent on syntactic scaffolding rather than semantic operations, wasting context window and search throughput.
2. **Syntactic Fragility Under Mutation**: Context-sensitive punctuation (mismatched brackets, string escaping, indentation) causes trivial parse failures during rapid evolutionary edits.
3. **The Code–Weight Schism**: When an agent needs to inline compact continuous parameters alongside discrete logic (such as Jiayi Weng's [365-byte Unitree Dex5-S pen-spinning controller](https://trinkle23897.github.io/beating-neural-nets/) or Miles Cranmer's 154-byte MNIST classifier), it is forced into fragile hacks like packing weights into UTF-8 string literals via `((ord(c)+26)%226-127)*.014` and approximating `atan2` via `((x+1j*y)**1e-6).imag` just to save `import math`.
4. **Opaque Runtime Feedback**: Human runtimes emit prose stacktraces instead of structured per-register activation distributions, branch entropy, and behavioral equivalence digests.

**Noesis** (*Νόησις* — classical Greek for *pure unmediated rational intuition beyond sensory/natural language*) removes the human from the authoring loop entirely.

---

## Side-by-Side: Python Golf vs. Native Noesis

### Task: 22-DoF Dexterous Robot Hand Mid-Air Pen Catching & Spinning

In Python (`365b.py`, **365 bytes**, ~145 BPE tokens, hacked multibyte UTF-8 weight string + complex exponentiation `atan2` workaround):

```python
play=lambda e:([],[[((ord(c)+26)%226-127)*.014 for c in'Æ«x¤sUɡų|Ŧ®kbLYrZ2S<ûS>9:.=^QU78nŬng%UJYC<7/827;4KtŤ`_dEţ4);X-1F3+IPCVA@ÇżƀŻ|gwų|šbjw[bL^ 55PG7V,"D?=`HbŲ~`Ű£ƁŸbfFgeq}ŧpO=ÛE?[?8K.5IL@K<%4$ý%EÔá/c]";AI8ɡŬqŹuq¢ŰR0viX?![ìfohq#Èä'[int((((e[3]+1j*e[4])**1e-6).imag*-15278875-139.94*e[2]+18.299+i)%48/6)::8]]for i in range(48)])
```

In **Noesis** ([`examples/dex_pen_spin.noe`](examples/dex_pen_spin.noe) — **323 bytes pure 7-bit ASCII**, **27 logic tokens**, **227 bytes compiled `.noeb` binary capsule**, zero brackets, statically proven termination in 492 VM instructions):

```text
!N1 6
~0:8x22:0.014:-127|;Ffe$h+R&bP2rY!Myh~mWj{%`Y$U~=Oh}|wWllx3nL0d}U{^>^eWXf&lE`gWh*6G1W4L@zUV4EOPd;~xkcqy9R(OF)oK<SGgil$he_vxYJh6j<jeIj}KT>*fU6zq*SG|i_W<OPra*J<fZEtT(c}H-8bzyqBmvvfSTZ>sew{uugWKn)gTakQGVz8fCWej7yI{>SUQ&MwPUtn6RW^jCbic(e?QmAzt
= + * -15.278875 A r4 r3 + * -139.94 r2 18.299
@ G 48 L ~0 F / M + r6 i0 48 6
```

| Metric | Python (`365b.py`) | Noesis Text (`.noe`) | Noesis Binary Capsule (`.noeb`) |
| :--- | :---: | :---: | :---: |
| **Artifact Size** | 365 B (multibyte UTF-8) | **323 B** (7-bit ASCII) | **227 B** (**-37.8%**) |
| **Logic BPE Tokens** | ~145 tokens | **27 tokens** (**5.4x denser**) | Binary AST isomorphism |
| **Syntax Brackets / Escapes** | `()`, `[]`, `:`, `'...'` escape hazards | **0** (fixed-arity Polish SSA) | **0** |
| **Static Termination Proof** | Undecidable | **Proven (exact bound: 492 fuel)** | **Proven (exact bound: 492 fuel)** |
| **Weight Hot-Patching** | Fragile string re-encoding | **`Module::patch_cell(0, ...)` (<1 µs)** | **Direct byte-slice patch (<1 µs)** |

---

## Five Architectural Pillars

1. **Bracket-Free Fixed-Arity Prefix SSA (`.noe`)**: Every operator has a known static arity in Łukasiewicz prefix notation (`+`, `*`, `A`=`atan2`, `M`=`euclid_mod`, `F`=`floor`, `L`=`lookup`, `W`=`matvec`, `G`=`generate`). Zero parentheses, zero precedence tables, linear $O(N)$ single-pass parsing, and 1-token-per-AST-node alignment with LLM BPE vocabularies.
2. **First-Class Code–Weight Unification (`~<id>` Reflex Cells)**: Inline `@Q8` quantized matrices (`~0:8x22:0.014:-127|<base85>`) treat continuous learned parameters ("reflex caches") and discrete algorithms as unified citizens of a single artifact. Agents can mutate logic while freezing weights, or hot-patch weights in microseconds while preserving a cryptographic `topology_digest`.
3. **Total Deterministic Arithmetic & Fuel Sandboxing**: Division by zero (`0.0`), negative square roots (`0.0`), overflow exponentials, and IEEE-754 `-0.0`/`NaN` are canonically sanitized into a total algebra. Random candidate mutations generated during Heuristic Learning **never panic, segfault, poison NaNs, or loop infinitely**.
4. **Native Heuristic Learning Telemetry (`--trace`)**: Every VM execution emits structured JSON telemetry with `fuel_used`, `topology_digest`, `behavioral_digest` (O(1) behavioral deduplication across mutations), per-register `[min, max, mean, l2]` statistics, and per-cell row activation histograms.
5. **Human Audit Lens (`noesis lens`), Never Human Source**: Humans never write `.noe`. When humans audit safety, resource bounds, or mathematical invariants, `noesis lens` projects any `.noe` or `.noeb` capsule into a formal verification & decompiled dataflow certificate.

---

## Quick Start

Requires Rust 1.75+ (zero external crate dependencies; compiles in ~1 second).

```bash
# 1. Run parity & safety verification suite (256 randomized 3D pen drops vs 365b.py)
cargo test

# 2. Project an AI-native .noe capsule through the Human Audit Lens
cargo run -- lens examples/dex_pen_spin.noe

# 3. Compile .noe ASCII glyph stream into an ultra-dense 227-byte .noeb binary capsule
cargo run -- pack examples/dex_pen_spin.noe -o /tmp/dex_pen_spin.noeb

# 4. Execute the binary capsule with Heuristic Learning JSON telemetry
cargo run -- run /tmp/dex_pen_spin.noeb --input "0,0,0.22,0.707,0.707,0.05" --trace
```

### Example `noesis lens` Output

```text
========================================================================
  NOESIS (Νόησις) — HUMAN AUDIT & FORMAL PROJECTION CERTIFICATE
========================================================================
  Input Arity          : 6 scalars (r0..r5)
  Topology Digest      : 0xfeaf060964349179
  Static Termination   : PROVEN (unbounded loops & recursion unrepresentable)
  Worst-Case Fuel Bound: 492 VM instructions
  Logic Token Count    : 27 prefix SSA tokens
  Artifact Footprint   : 323 bytes (.noe ASCII) | 227 bytes (.noeb binary capsule)
  Inline Reflex Weights: 176 quantized params (176 B raw vs 704 B FP32, 4.0x compression)

[Reflex Cache Cells (@Q8 Inline Parameter Matrices)]
  ~0 : shape=8x22 (176 params), dequant=(q -127.0000) * 0.014000, active_range=[-1.7780, +1.3720]

[Projected Mathematical Dataflow (Decompiled SSA)]
  r6 := ((-15.278875 * atan2(r4, r3)) + ((-139.94 * r2) + 18.299))
  OUT := seq(0..48, Cell[~0].row(floor((euclid_mod((r6 + i0), 48) / 6))))
========================================================================
```

---

## Repository Layout

- [`src/ir.rs`](src/ir.rs) — Core prefix SSA AST, `@Q8` `ReflexCell`, static fuel bound analyzer, behavioral & topology FNV-1a digests.
- [`src/parser.rs`](src/parser.rs) — Single-pass $O(N)$ bracket-free `.noe` parser & canonical emitter.
- [`src/binary.rs`](src/binary.rs) — Bit-exact `.noeb` (`NOE\x01`) binary capsule encoder/decoder with fixed-point decimal constant compression.
- [`src/vm.rs`](src/vm.rs) — Deterministic, total-arithmetic, fuel-metered `NoesisVm` + JSON `ExecTrace` telemetry.
- [`src/lens.rs`](src/lens.rs) — Human formal verification & mathematical projection lens.
- [`src/base85.rs`](src/base85.rs) — Zero-dependency RFC-1924 Base85 codec for inline quantized tensors.
- [`examples/`](examples/) — Reference AI-native capsules (`dex_pen_spin.noe`, `dex_pen_spin_thick.noe`, `reflex_classifier.noe`).
- [`docs/SPEC.md`](docs/SPEC.md) — Formal Noesis v0.1 Language & Binary Capsule Specification.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
