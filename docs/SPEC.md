# Noesis (`Νόησις`) Language Specification — v0.2

## 1. Constitutional Design Premises

Noesis is a **Post-Human General Systems Programming Language** governed by three ordered design premises:

1. **Zero-Shot AI Fluency First**: Every token, type, and structural combinator must align natively with Transformer self-attention and universal CS pretraining priors across all LLM families (zero arbitrary single-letter ciphers, zero implicit coercions, zero lifetime-elision puzzles, zero macro expansion).
2. **Maximum Cross-Domain Generality**: Support full Turing-complete systems programming (parsers, database indexes, compression, network data-planes, numerical kernels, and embedded robotics controllers) rather than a single narrow vertical.
3. **Rust-Inspired Soundness Without the Human Syntax Tax**: When trade-offs remain ambiguous, adopt Rust's battle-tested semantics—immutability by default (`%k:T = ...` vs explicit stack `var`/`set`), exclusive mutable slice aliasing (`mut<T>` vs `ro<T>`), and zero-GC deterministic execution—while replacing runtime `panic_bounds_check` and `unsafe` escape hatches with **compile-time symbolic bounds proofs**.

---

## 2. Two Unified Dialects

| Dialect | Header | Target Workload | Compilation Target |
| :--- | :---: | :--- | :--- |
| **General Systems (`!N2`)** | `!N2` | High-performance general systems, parsers, DB indexes, vector kernels, FFI libraries | Native `x86_64` (AVX-512/AVX2) & `aarch64` (NEON) `.so`/`.a` machine code + auto-generated Safe Rust & C headers |
| **Reflex Capsule (`!N1`)** | `!N1 <arity>` | Ultra-compact sub-250-byte edge/robotics controllers & Heuristic Learning loops | Lossless `.noeb` (`NOE\x01`) binary capsule + deterministic fuel-metered `NoesisVm` with JSON telemetry |

---

## 3. `!N2` General Systems Dialect Specification

### 3.1 Type System

- **Scalars**: `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `usize`, `f32`, `f64`, `bool`
- **Linear Capability Slices**:
  - `ro<T>`: Immutable borrowed view (`const T* __restrict ptr, size_t len`).
  - `mut<T>`: Exclusive mutable linear view (`T* __restrict ptr, size_t len`). The Linear Alias Verifier forbids passing any `mut<T>` register twice or aliasing it with `ro<T>` across calls.
- **Static `@Q8` Reflex Tables**: `~<id>:<rows>x<cols>:<scale>:<bias>|<base85>` emitted into 64-byte cache-line-aligned `.rodata`.

### 3.2 Grammar

```ebnf
SysModule  ::= "!N2" CellDef* Function+
Function   ::= "fn" IDENT Param* "->" RetType Stmt* "end"
Param      ::= "%" UINT ":" ("ro<" Scalar ">" | "mut<" Scalar ">" | Scalar)
RetType    ::= Scalar | "void"

Stmt       ::= "guard" "<=" Operand Operand
             | "%" UINT ":" Scalar "=" Rhs
             | "var" "%" UINT ":" Scalar "=" Operand
             | "set" "%" UINT "=" Operand
             | "st" "%" UINT Operand Operand
             | "prefetch" "%" UINT Operand
             | ("for_range" | "par_for") "%" UINT Operand Operand Stmt* "end"
             | "while_lt" Operand Operand Stmt* "end"
             | "if_cond" Operand Stmt* ("else_br" Stmt*)? "end"
             | "ret" Operand?

Rhs        ::= "const" Operand
             | "len" "%" UINT
             | "mul_checked" Operand Operand
             | BinOp Operand Operand
             | "fma" Operand Operand Operand
             | "clamp" Operand Operand Operand
             | UnaryOp Operand
             | CmpOp Operand Operand
             | "sel" Operand Operand Operand
             | "cast" Scalar Operand
             | "ld" "%" UINT Operand
             | "q8_ld" "~" UINT Operand Operand
             | "call" IDENT Operand*
             | ("reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor")
               Operand Operand "%" UINT PureStmt* "yield" Operand
```

- `BinOp`: `add`, `sub`, `mul`, `div` (total: returns `0` when divisor is `0`), `rem`, `min`, `max`, `and`, `or`, `xor`, `shl`, `shr` (masked by bit-width), `atan2`.
- `UnaryOp`: `neg`, `abs`, `not`, `sqrt` (clamped $\ge 0$), `sin`, `cos`, `tanh`, `exp`, `floor`, `popcnt`.
- `CmpOp`: `eq`, `ne`, `lt`, `le`, `gt`, `ge`.
- `sel cond t f`: Guaranteed branchless selection (`__builtin_unpredictable` -> hardware `cmov` in scalar loops, `vblendm` in SIMD loops), distinct from predicted control-flow `if_cond`.

### 3.3 Compile-Time Symbolic Bounds Prover (Zero `unsafe`, Zero Runtime Bounds Checks)

Every `ld %slice idx`, `st %mut_slice idx val`, and `q8_ld ~cell row col` MUST be mathematically proven in-bounds prior to code generation; unproven accesses are rejected at compile time.

The prover combines five sound deduction theorems:
1. **Transitive Inequality Graph**: Tracks `A <= B` and `A < B` across `len`, `min`, `rem % C`, `and & mask`, `guard <=`, `if_cond`, `for_range`, `par_for`, and `reduce_*`.
2. **2D Overflow-Checked Affine Matrix Theorem**: Given `%total = mul_checked %R %C` (`__builtin_mul_overflow` entry guard), `total <= len(%slice)`, `0 <= r < R`, and `0 <= c < C`, proves `r * C + c <= (R - 1)*C + (C - 1) = R*C - 1 < total <= len(%slice)`.
3. **Inductive Fixed-Point Monotonic `var` Invariants**: Preserves `var <= U` across `while_lt` iterations whenever a fixed-point pass proves every `set var = next` inside the loop satisfies `next <= var`.
4. **Divide-and-Conquer Midpoint Theorem**: Whenever `lo < hi` and `half = (hi - lo) >> k` ($k \ge 1$) or `(hi - lo) / c` ($c \ge 2$), proves `lo + half < hi`.
5. **Multi-Cursor Conservation-of-Span Theorem**: For $K \ge 1$ lockstep cursors `base_1..base_K` initialized to `0` sharing `1 <= size <= U` inside `while_lt 1 %size` where `half = size >> 1`, `next_base_k = sel(_, base_k + half, base_k)`, and `next_size = size - half`, proves `base_k + size <= U` and `size >= 1` inductively—discharging both `base_k + half < U` inside the loop and `base_k < U` after loop exit.

### 3.4 Mid-End Optimizations

- **Static Value-Range SIMD Strip-Mining**: When `reduce_add` accumulates into a 32/64-bit integer and static range inference proves `0 <= yield <= 1` (or `0 <= yield <= 255`), the backend automatically tiles the loop into 64-lane `uint8_t` (252 blocks = 16,128 elements per flush) or 32-lane `uint16_t` aligned vector accumulators.
- **Scoped Associative Float Vectorization**: `reduce_*` over `f32`/`f64` enables scoped `#pragma clang fp reassociate(on) contract(fast)` without polluting strict IEEE-754 semantics outside reductions.

---

## 4. `!N1` Compact Reflex Capsule Dialect & `.noeb` Binary Encoding

For sub-kilobyte edge policies and inner-loop Heuristic Learning mutations:
- Header `!N1 <in_arity>`, inline cells `~<id>:<rows>x<cols>:<scale>:<bias>|<base85>`, sequential bindings `= <prefix_expr>`, output `@ <prefix_expr>`.
- Every `!N1` module has a statically proven finite instruction upper bound `Module::static_fuel_bound()` and bit-exact lossless `.noeb` (`NOE\x01`) binary encoding.
