# Noesis (`Νόησις`) v1.0 Normative Language, Verification & Binary ABI Specification

**Status:** Frozen Normative Standard (`v1.0`, Edition `2026`)
**Binary Container:** `.noeb` v2 (`NOE\x02`, BLAKE3-256 content-addressed)
**Conformance Suite:** [`conformance/v1.0/`](../conformance/v1.0/manifest.json)
**Edition Identifier:** `edition = "2026"` (backward-compatible alias: `edition = "N2"`)

---

## 1. Scope, Constitutional Premises & Conformance

### 1.1 Normative Terminology (RFC 2119)

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **MAY**, and **OPTIONAL** in this specification are to be interpreted as described in RFC 2119.

### 1.2 Constitutional Design Premises

Noesis (`Νόησις`) is a post-human general systems programming language governed by three strictly ordered premises:

1. **Zero-Shot AI Fluency First**: Every token, type, capability, and structural combinator MUST align with universal computer-science pretraining priors and Transformer self-attention. Noesis has **zero operator-precedence tables**, **zero implicit numeric coercions**, **zero lifetime-elision puzzles**, **zero macro expansion**, and **one operation per line** in `!N2` (or bracket-free prefix Polish SSA in `!N1`).
2. **Maximum Cross-Domain Generality**: Noesis targets general systems software (parsers, columnar databases, codecs, cryptographic primitives, vector/SIMD kernels, network data-planes, embedded controllers, and OS/hardware Platform Abstraction Layers) with deterministic native performance competitive with or faster than idiomatic Rust/C++.
3. **Proof-Carrying Soundness Without `unsafe` Tax**: Application `.noe` modules have **zero `unsafe` keyword**, **zero runtime bounds checks**, **zero garbage collector**, and **zero undefined behavior (UB)**. Every slice/vector/table memory access, linear ownership lifecycle, interprocedural contract, and parallel loop partition MUST be mathematically discharged at compile time.

### 1.3 Unified Architecture & Conformance Profiles

Both surface dialects lower into a single canonical typed SSA/CFG Intermediate Representation (**`NIR`**), which serves as the sole input to the `.noeb` v2 binary codec, formal audit renderer (`noesis lens`), mid-end optimizer (E-Graph + range/SoA passes), deterministic reference interpreter (`NirInterp`), Tier-1 pure-Rust native JIT (`JitModule`), and Tier-2 direct LLVM IR AOT compiler (`compile_nir_llvm`).

| Conformance Profile | Surface Header | Required Guarantees |
| :--- | :--- | :--- |
| **Core Systems (`!N2`)** | `!N2` | Zero `unsafe`, zero UB, Octagon/Presburger 0-BC bounds proof, linear alias & `own<T>` proof, `NIR` + `.noeb` v2 + C/Rust/Python/Node/WASM FFI ABI |
| **Extended Systems Frontend (`!N2`)** | `!N2` | Multi-file `use`/`pub`, `cfg`, `const`/`const_table`/`const_bytes`, value `struct`, `[T; N]`, `enum`/`match`, monomorphized generics `<T:Bound>`, `interface`/`impl`/`dyn<I>`, explicit-capture `closure`, `fn_ref`/`call_fn`, validated UTF-8 `str` |
| **Parallel & Atomic (`!N2`)** | `!N2` | `atomic<u32>`/`atomic<u64>`, `par_for`, `par_reduce`, `par_join`, explicit `relaxed`/`acq_rel`/`seq_cst` orderings, compile-time data-race freedom (`E3007`) |
| **Reflex Capsule (`!N1`)** | `!N1 <arity>` | Statically terminating prefix Polish SSA, total sanitized `f64` arithmetic, inline `@Q8`/`@Q4` Reflex Cells, lossless `.noeb` v1 (`NOE\x01`) & `.noeb` v2 (`NOE\x02`), exact `static_fuel_bound()` |
| **Trusted Hardware/FFI PAL** | `!N2 trusted [...]` | Explicit capability-gated `[ffi, mmio, asm]` modules, `repr(C)` layout engine, `extern "C"`, `volatile_ld`/`volatile_st`, structured `asm`; forbidden in application code (`E3008`) and gated by BLAKE3-pinned manifest policy |

---

## 2. Lexical Structure & Normative Grammar (EBNF)

### 2.1 Source Encoding & Lexical Tokens

- All `.noe` source files MUST be valid UTF-8. Invalid UTF-8 MUST be rejected prior to parsing.
- Single-line comments begin with `//` and extend to the end of the line (`\n`). Comments MUST NOT appear inside string literals; they are semantically ignored and MUST NOT affect the canonical `NIR` BLAKE3-256 hash.
- Blank lines (whitespace-only) are ignored.
- Identifiers match `[a-zA-Z_][a-zA-Z0-9_]*`.
- SSA register tokens in Core `!N2` match `%[0-9]+` (e.g., `%0`, `%42`). Extended frontend lowering additionally permits symbolic register names `%[a-zA-Z_][a-zA-Z0-9_]*` (e.g., `%acc`, `%idx`) and canonicalizes them to dense numeric registers `%0..%K` prior to core verification.
- Numeric literals:
  - Decimal integer: `"-"? [0-9]+` (signed up to `i128::MIN..=i128::MAX`, unsigned up to `0..=u128::MAX`).
  - Hexadecimal integer: `("0x" | "0X") [0-9a-fA-F]+` (unsigned up to `u128::MAX`, exact bit-pattern).
  - Decimal float: `"-"? [0-9]+ ("." [0-9]+)? ([eE] ("+" | "-")? [0-9]+)?` (MUST be finite; `NaN` and `Inf` literals are forbidden at parse time).
  - Boolean literals: `"true"` | `"false"`.
- RFC-1924 Base85 alphabet (85 printable 7-bit ASCII characters, zero quotes/whitespace/backslashes):
  ```
  0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~
  ```
  Payload length modulo 5 MUST NOT equal `1`. Full 4-byte big-endian chunks encode to 5 Base85 digits; trailing `r ∈ {1, 2, 3}` bytes zero-padded on the right encode to `r + 1` digits (decoded by right-padding missing digits with max digit `~` = 84).

### 2.2 `!N1` Reflex Capsule Grammar (Normative EBNF)

```ebnf
N1Module      ::= "!N1" UINT N1CellDef* N1Binding* N1Output
N1CellDef     ::= "~" UINT ":" UINT "x" UINT ":" FLOAT ":" FLOAT "|" BASE85
N1Binding     ::= "=" N1Expr
N1Output      ::= "@" N1Expr

N1Expr        ::= FLOAT                               (* finite f64 scalar constant *)
                | "r" UINT                            (* SSA reg 0 <= idx < in_arity + prior_bindings *)
                | "i" UINT                            (* active loop induction var 0 <= depth < loop_depth *)
                | N1UnaryOp N1Expr
                | N1BinaryOp N1Expr N1Expr
                | "K" N1Expr N1Expr N1Expr            (* clamp(x, lo, hi) *)
                | "?" N1Expr N1Expr N1Expr            (* lazy select: cond > 0.0 ? t : f *)
                | "L" "~" UINT N1Expr                 (* dequantize row from ReflexCell -> Vec *)
                | "W" "~" UINT N1Expr                 (* quantized matrix-vector product -> Vec *)
                | "V" UINT N1Expr+                    (* fixed vector constructor; 1 <= len <= 4096 *)
                | "G" UINT N1Expr                     (* bounded generator; count >= 1, max nesting depth 8 *)

N1UnaryOp     ::= "N" | "B" | "Q" | "T" | "S" | "C" | "E" | "F" | "R" | "Z"
N1BinaryOp    ::= "+" | "-" | "*" | "/" | "M" | "P" | "A" | ">" | "<" | "D" | "X"
```

Static `!N1` well-formedness invariants:
1. Reflex cell dimensions MUST satisfy `rows >= 1`, `cols >= 1`, unique `id`, and decoded Base85 payload length MUST equal `rows * cols`.
2. Every `r<k>` MUST satisfy `k < in_arity + prior_binding_count`.
3. Every `i<d>` MUST satisfy `d < active_loop_depth` where `active_loop_depth <= 8`.
4. No trailing tokens MAY follow the `@` output expression.
5. Because `!N1` forbids unbounded loops and recursion, every valid `!N1` module MUST terminate within `Module::static_fuel_bound()` steps.

### 2.3 `!N2` Core Systems Dialect Grammar (Normative EBNF)

```ebnf
N2Module      ::= "!N2" NL (CellDef | SchemaDef)* Function+
CellDef       ::= "~" UINT ":" UINT "x" UINT ":" DEC_NUM ":" DEC_NUM "|" BASE85 NL
SchemaDef     ::= "schema" AlignSpec? IDENT NL SchemaField+ "end" NL
SchemaField   ::= IDENT ":" ScalarType NL
AlignSpec     ::= "align(" ("16" | "32" | "64") ")"

Function      ::= "fn" IDENT Param* "->" RetType NL ContractStmt* Stmt* "end" NL
Param         ::= Reg ":" ParamType
ParamType     ::= SliceType | OwnType | SoaType | ResType | ScalarType | "arena"
RetType       ::= ScalarType | ResType | OwnType | "void"
ValueType     ::= ScalarType | VecType | ResType

ScalarType    ::= "i8" | "i16" | "i32" | "i64" | "i128"
                | "u8" | "u16" | "u32" | "u64" | "u128" | "usize"
                | "f16" | "bf16" | "f32" | "f64" | "bool"
SimdScalar    ::= "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "f32" | "f64"
SimdLanes     ::= "2" | "4" | "8" | "16" | "32" | "64"
VecType       ::= "vec<" SimdScalar "," SimdLanes ">"
SliceType     ::= "ro<" ScalarType ">" | "mut<" ScalarType ">"
OwnType       ::= "own<" ScalarType ">"
SoaType       ::= "soa_ro<" IDENT ">" | "soa_mut<" IDENT ">"
ResType       ::= "res<" ScalarType "," ScalarType ">"

ContractStmt  ::= "requires" (ContractCmp ContractExpr ContractExpr | "pow2" ContractExpr) NL
                | "ensures"  (ContractCmp ContractRetExpr ContractExpr | "pow2" ContractRetExpr) NL
ContractCmp   ::= "<=" | "<" | ">=" | ">" | "=="
ContractExpr  ::= Reg | UINT | "len(" Reg ")"
ContractRetExpr ::= "ret" | "len(ret)"

Stmt          ::= "guard" "<=" Operand Operand NL
                | "guard_pow2" Operand NL
                | "arena_alloc" AlignSpec? Reg ":mut<" ScalarType ">" Reg Operand NL
                | "own_alloc" AlignSpec? Reg ":" OwnType Operand NL
                | "own_ro" Reg ":ro<" ScalarType ">" Reg NL
                | "own_mut" Reg ":mut<" ScalarType ">" Reg NL
                | "own_move" Reg ":" OwnType Reg NL
                | "own_free" Reg NL
                | "split_mut" Reg Operand "->" Reg Reg NL
                | "col_ro" Reg ":ro<" ScalarType ">" Reg IDENT NL
                | "col_mut" Reg ":mut<" ScalarType ">" Reg IDENT NL
                | "try_ret" Reg ":" ScalarType Reg NL
                | CallRhs NL
                | "var" Reg ":" ValueType "=" Operand NL
                | "set" Reg "=" Operand NL
                | "st" Reg Operand Operand NL
                | "v_store" Reg Operand Reg NL
                | "prefetch" Reg Operand NL
                | ("for_range" | "par_for") Reg Operand Operand NL Stmt* "end" NL
                | "while_lt" Operand Operand NL Stmt* "end" NL
                | "if_cond" Operand NL Stmt* ("else_br" NL Stmt*)? "end" NL
                | ("break_loop" | "continue_loop") NL
                | "ret" Operand? NL
                | BindStmt

PureStmt      ::= ColRoStmt | OwnRoStmt | VarStmt | SetStmt | PrefetchStmt
                | PureForStmt | PureWhileStmt | PureIfStmt | BindStmt

BindStmt      ::= Reg ":" ValueType "=" Rhs NL
                | Reg ":" OwnType "=" CallRhs NL
                | Reg ":" ScalarType "=" ReduceOp Operand Operand Reg NL PureStmt* "yield" Operand NL

ReduceOp      ::= "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"

Rhs           ::= BinOp Operand Operand
                | UnaryOp Operand
                | CmpOp Operand Operand
                | SimdRhs
                | "len" Reg
                | "ld" Reg Operand
                | "q8_ld" "~" UINT Operand Operand
                | "ok" Operand | "err" Operand
                | "is_ok" Reg | "unwrap_ok" Reg | "unwrap_err" Reg
                | "const" Operand
                | "mul_checked" Operand Operand
                | "fma" Operand Operand Operand
                | "clamp" Operand Operand Operand
                | "sel" Operand Operand Operand
                | "cast" ScalarType Operand
                | CallRhs

SimdRhs       ::= "v_splat" SimdScalar SimdLanes Operand
                | "v_load" Reg Operand
                | SimdBinOp Reg Reg
                | "v_fma" Reg Reg Reg
                | SimdCmpOp Reg Reg
                | "v_select" Reg Reg Reg
                | SimdRedOp Reg
                | "v_extract" Reg UINT
                | "v_shuffle" Reg Reg UINT ("," UINT)+

CallRhs       ::= "call" IDENT Operand*
BinOp         ::= "add" | "sub" | "mul" | "div" | "rem" | "min" | "max"
                | "and" | "or" | "xor" | "shl" | "shr" | "atan2"
                | "rotl" | "rotr" | "add_sat" | "sub_sat" | "mul_hi"
UnaryOp       ::= "neg" | "abs" | "not" | "sqrt" | "sin" | "cos" | "tanh"
                | "exp" | "floor" | "popcnt" | "clz" | "ctz" | "bswap" | "bitrev"
CmpOp         ::= "eq" | "ne" | "lt" | "le" | "gt" | "ge"
SimdBinOp     ::= "v_add" | "v_sub" | "v_mul" | "v_div" | "v_min" | "v_max"
                | "v_and" | "v_or" | "v_xor"
SimdCmpOp     ::= "v_cmp_lt" | "v_cmp_le" | "v_cmp_eq" | "v_cmp_gt"
SimdRedOp     ::= "v_hadd" | "v_hmax" | "v_hmin"
Operand       ::= Reg | NUM_LIT | BOOL_LIT
Reg           ::= "%" UINT
```

### 2.4 `!N2` Extended Frontend, Parallel & Trusted PAL Grammar Summary

The extended frontend desugars strictly at compile time into Core `!N2` (with zero runtime boxing, zero dynamic dispatch overhead beyond closed-world value tags, and zero `unsafe`):

```ebnf
(* Modules & Conditional Compilation *)
UseDecl       ::= "pub"? "use" ModPath IDENT ("as" IDENT)? NL    (* glob `*` FORBIDDEN *)
ModPath       ::= IDENT ("::" IDENT)*
CfgBlock      ::= "cfg" CfgPred NL ItemOrStmt* ("cfg_else" NL ItemOrStmt*)? "end" NL
CfgPred       ::= ("os"|"target_os"|"arch"|"target_arch"|"feature") "=" IDENT
                | "not" ("(" CfgPred ")" | CfgPred)
                | ("all"|"any") "(" CfgPred ("," CfgPred)* ")"

(* Compile-Time Constants & Static Tables *)
ConstDecl     ::= "pub"? "const" IDENT ":" ScalarType "=" Literal NL
ConstTable    ::= "pub"? "const_table" IDENT ":" ScalarType "=" "[" Literal ("," Literal)* "]" NL
ConstBytes    ::= "pub"? "const_bytes" IDENT "=" STRING_LIT NL
(* Operations: `const_len NAME` -> usize, `const_ld NAME <idx>` -> T *)

(* Value Structs, Fixed Arrays, Tagged Enums, Generics, Interfaces, Closures, FnPtrs, UTF-8 str *)
StructDecl    ::= "pub"? "struct" IDENT GenParams? NL (IDENT ":" ExtType NL)+ "end" NL
EnumDecl      ::= "pub"? "enum" IDENT NL (IDENT ("(" ExtType ("," ExtType)* ")")? NL)+ "end" NL
InterfaceDecl ::= "pub"? "interface" IDENT NL ("fn" IDENT Param* "->" ExtType NL)+ "end" NL
ImplDecl      ::= "impl" IDENT "for" IDENT NL Function+ "end" NL
GenParams     ::= "<" IDENT (":" Bound ("+" Bound)*)? ("," IDENT (":" Bound ("+" Bound)*)?)* ">"
Bound         ::= "Any" | "Eq" | "Ord" | "Num" | "Int" | "Float" | IDENT
ArrayType     ::= "[" ExtType ";" UINT "]"
FnPtrType     ::= "fn(" (ExtType ("," ExtType)*)? ")" "->" ExtType
DynType       ::= "dyn<" IDENT ">"
ClosureStmt   ::= Reg "=" "closure(" (IDENT ":" Reg ("," IDENT ":" Reg)*)? ")"
                  "(" Param* ")" "->" ExtType NL Stmt* "end" NL
MatchStmt     ::= "match" Reg IDENT NL ("case" IDENT ("(" Reg ("," Reg)* ")")? NL Stmt*)+ "end" NL

(* Extended Operations *)
(* Structs/Arrays : struct_make, field_get, field_set, arr_make, arr_get, arr_set, zero_val *)
(* Enums/UTF-8    : enum_make, str_validate, str_len, str_byte, str_is_ascii *)
(* Polymorphism   : make_dyn, call_dyn, call_closure, fn_ref, call_fn *)

(* Parallel & Atomic Extension *)
(* Types  : atomic<u32>, atomic<u64> *)
(* Ops    : par_reduce, par_join (... || ... end), atomic_load, atomic_store, *)
(*          atomic_fetch_{add,sub,and,or,xor}, atomic_cas                     *)
(* Orders : relaxed | acq_rel | seq_cst                                       *)

(* Isolated Trusted Hardware & FFI PAL (`!N2 trusted [...]` ONLY; E3008 elsewhere) *)
TrustedHdr    ::= "!N2 trusted" "[" TrustedCap ("," TrustedCap)* "]" STRING_LIT? NL
TrustedCap    ::= "ffi" | "mmio" | "asm"
ReprCStruct   ::= "repr(C)" "struct" IDENT NL (IDENT ":" TrustedType NL)+ "end" NL
ExternDecl    ::= "extern" "\"C\"" "fn" IDENT (Reg ":" TrustedType)* "->" TrustedType NL
(* Ops: extern_call, cb_call, fn_ptr, volatile_ld, volatile_st, asm *)
```

### 2.5 Constrained-Decoding Guarantees (`GBNF` & `MaskEngine` v2)

Noesis provides two normative constrained-decoding layers guaranteeing zero syntax or semantic hallucinations during LLM token generation:

1. **Static GBNF Grammar (`emit_n2_gbnf()`)**: Single-rule-per-line GBNF compatible with `llama.cpp`, `vLLM`, and `SGLang`, covering 100% of Core `!N2` syntax (`!N2` header, cells, schemas, contracts, statements, SIMD, results, ownership).
2. **Stateful Semantic Token Mask Engine (`MaskEngine` / `noesis-mask v2`)**: Accepts arbitrary UTF-8 byte slices (single bytes, BPE subwords, full tokens, or whole lines) and enforces live semantic invariants BEFORE emitting each token:
   - Maintains active `MaskPhase` (`NeedHeader`, `TopLevel`, `InSchema`, `InFunctionHeaderContracts`, `InFunctionBody`), declared cells/schemas/functions, and lexical scope stack.
   - Tracks per-register metadata `RegInfo { ty, mutable, moved_or_freed, scope_depth }`.
   - Rejects at the offending byte/token: undefined `%reg`, SSA re-assignment, `set` on immutable SSA, `st`/`v_store`/`split_mut` on `ro<T>`, binary/unary/cmp/SIMD/Result/call type or arity mismatches, `own<T>` use-after-move & double-free, unknown schema fields/cells, `try_ret` error-type mismatches, and impure statements inside `reduce_*`.
   - MUST support O(1)/cheap `Clone` & `MaskState` rollback for beam search and token-vocabulary logit filtering (`filter_vocab`).

---

## 3. Complete Type System & Memory Layout Specification

### 3.1 Machine Scalar Types

Every Noesis scalar type has a fully defined bit width, memory layout, C11/Rust ABI mapping, and LLVM IR representation:

| Noesis Type | Kind | Bits | Size / Align (64-bit) | Size / Align (wasm32) | C11 Type | Rust Type | LLVM SSA / Mem | C-ABI Ext Attr |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| `bool` | Boolean | 1 (8 mem) | 1 / 1 | 1 / 1 | `bool` | `bool` | `i1` / `i8` | `zeroext` |
| `i8` | Signed Int | 8 | 1 / 1 | 1 / 1 | `int8_t` | `i8` | `i8` / `i8` | `signext` |
| `i16` | Signed Int | 16 | 2 / 2 | 2 / 2 | `int16_t` | `i16` | `i16` / `i16` | `signext` |
| `i32` | Signed Int | 32 | 4 / 4 | 4 / 4 | `int32_t` | `i32` | `i32` / `i32` | *(none)* |
| `i64` | Signed Int | 64 | 8 / 8 | 8 / 8 | `int64_t` | `i64` | `i64` / `i64` | *(none)* |
| `i128` | Signed Int | 128 | 16 / 16 | 16 / 16 | `__int128` | `i128` | `i128` / `i128` | *(none)* |
| `u8` | Unsigned Int | 8 | 1 / 1 | 1 / 1 | `uint8_t` | `u8` | `i8` / `i8` | `zeroext` |
| `u16` | Unsigned Int | 16 | 2 / 2 | 2 / 2 | `uint16_t` | `u16` | `i16` / `i16` | `zeroext` |
| `u32` | Unsigned Int | 32 | 4 / 4 | 4 / 4 | `uint32_t` | `u32` | `i32` / `i32` | *(none)* |
| `u64` | Unsigned Int | 64 | 8 / 8 | 8 / 8 | `uint64_t` | `u64` | `i64` / `i64` | *(none)* |
| `u128` | Unsigned Int | 128 | 16 / 16 | 16 / 16 | `unsigned __int128` | `u128` | `i128` / `i128` | *(none)* |
| `usize` | Pointer-sized | 64 / 32 | 8 / 8 | 4 / 4 | `size_t` | `usize` | `i64` or `i32` | *(none)* |
| `f16` | IEEE binary16 | 16 | 2 / 2 | 2 / 2 | `uint16_t` | `u16` | `i16` / `i16` | `zeroext` |
| `bf16` | BFloat16 | 16 | 2 / 2 | 2 / 2 | `uint16_t` | `u16` | `i16` / `i16` | `zeroext` |
| `f32` | IEEE binary32 | 32 | 4 / 4 | 4 / 4 | `float` | `f32` | `float` / `float` | *(none)* |
| `f64` | IEEE binary64 | 64 | 8 / 8 | 8 / 8 | `double` | `f64` | `double` / `double` | *(none)* |

**Soft-Float (`f16` / `bf16`) Normative Semantics**:
- `f16` (1 sign, 5 exponent bias-15, 10 significand) and `bf16` (1 sign, 8 exponent bias-127, 7 significand) are stored in memory and passed across C/Rust FFI as raw little-endian `uint16_t` / `u16` bit patterns.
- Arithmetic on `f16`/`bf16` promotes operands losslessly to `f32`, evaluates the IEEE-754 `f32` operation, and rounds back using exact **round-to-nearest-even (RNE)** (`f32_to_f16_bits` / `f32_to_bf16_bits`), preserving quiet NaNs (setting quiet bit `0x0200` for `f16`, `0x0040` for `bf16`), signed infinities, signed zero, and IEEE-754 subnormals (`f16`).

### 3.2 Portable SIMD Vectors (`vec<T, L>`)

- **Allowed Element Types (`T`)**: `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `f32`, `f64` (`bool`, `usize`, `i128`, `u128`, `f16`, `bf16` MUST be rejected as SIMD lane types).
- **Allowed Lane Counts (`L`)**: `L ∈ {2, 4, 8, 16, 32, 64}`.
- **LLVM Representation**: `<L x T_ssa>`.
- **Comparison Mask Element Type**: `v_cmp_{lt,le,eq,gt}` over `vec<T, L>` yields `vec<M, L>` where `M` is the same-width signed integer type: `i8` for `i8`/`u8`, `i16` for `i16`/`u16`, `i32` for `i32`/`u32`/`f32`, `i64` for `i64`/`u64`/`f64`. True lanes hold all-ones (`-1`), false lanes hold `0`.
- **Bounds Proof**: Every `v_load %slice idx` and `v_store %mut_slice idx %vec` MUST statically prove `idx + L <= len(%slice)` (and `idx + L` non-overflowing).

### 3.3 Linear Capability Types & Regions

| Capability Type | Ownership / Aliasing | Backing Layout | Key Operations |
| :--- | :--- | :--- | :--- |
| `ro<T>` | Shared immutable borrow; `noalias readonly` vs any `mut<T>` | `(const T *ptr, size_t len)` | `len`, `ld`, `v_load`, `prefetch` |
| `mut<T>` | Exclusive mutable linear view; `noalias` (`__restrict`) | `(T *ptr, size_t len)` | `len`, `ld`, `st`, `v_load`, `v_store`, `split_mut` |
| `own<T>` | Linear move-only heap buffer; exact-once consumption | `struct { T *ptr; size_t len; }` | `own_alloc [align(N)]`, `own_ro`, `own_mut`, `own_move`, `own_free` |
| `arena` | Linear bump-allocation scratch region with local offset cursor | `(uint8_t *ptr, size_t len)` | `arena_alloc [align(N)] %dst:mut<T> %a <count>` |
| `soa_ro<S>` | Shared immutable columnar Struct-of-Arrays table | `(const F0 *c0, ..., const Fk *ck, size_t len)` | `len`, `col_ro %dst:ro<T> %tbl <field>` |
| `soa_mut<S>` | Exclusive mutable columnar Struct-of-Arrays table | `(F0 *c0, ..., Fk *ck, size_t len)` | `len`, `col_ro`, `col_mut %dst:mut<T> %tbl <field>` |

Normative rules:
- **Explicit Alignment (`align(N)`)**: Allowed values for `schema align(N)`, `arena_alloc align(N)`, and `own_alloc align(N)` are strictly `N ∈ {16, 32, 64}`. Any other alignment MUST be rejected.
- **`own_alloc`**: Zero-initializes all `count` elements. If `count == 0` or allocation fails, returns `{ ptr: NULL, len: 0 }` (zero UB; bounds prover requires `idx < len`, making dereference of `len == 0` unprovable). Every live `own<T>` MUST be consumed exactly once on every control-flow path via `own_free`, `own_move`, passing by value to a callee, or `ret`.
- **`arena_alloc`**: Advances the function-local byte cursor to the next multiple of `max(align_of(T), align.unwrap_or(align_of(T)))`, checks `aligned_offset + count * sizeof(T) <= arena_len` without overflow, and yields a disjoint `mut<T>` of length `count` (or empty `(NULL, 0)` on exhaustion, guarding `len == 0`).
- **`split_mut %src mid -> %left %right`**: Consumes `%src` (`mut<T>`), clamping `m = min(mid, len(%src))`, and produces two provably disjoint `mut<T>` views: `%left = (ptr, m)` and `%right = (ptr + m, len(%src) - m)`. Using `%src` after `split_mut` is forbidden.
- **`col_ro` / `col_mut`**: Projecting column `field` from `soa_ro<S>` / `soa_mut<S>` preserves `len(%col) == len(%tbl)` with zero runtime cost. Projecting the same mutable column twice simultaneously is rejected as an aliasing violation (`E3002`).

### 3.4 Schemas, Structs, `repr(C)`, Arrays, Enums, Results, Interfaces & Closures

- **`schema [align(N)] Name ... end`**: Declares a columnar SoA table layout whose columns are contiguous scalar arrays of identical logical length `len`. Mid-end SoA analysis (`analyze_and_prune_soa`) tracks per-column access and prunes dead `col_ro` projections.
- **Value `struct` & `[T; N]`**: Arbitrary acyclic nesting of scalars, `struct`s, `[T; N]` arrays, and `enum`s. Cyclic/recursive value types MUST be rejected at compile time. Lowered to zero-allocation scalar/enum SSA registers (`MAX_FLATTENED_SLOTS = 2048`). Constant `arr_get`/`arr_set` indices `>= N` are compile-time errors; dynamic `usize` indices lower to bounds-safe branchless `sel` chains.
- **`repr(C)` Struct Layout (Trusted PAL)**: Available exclusively in `!N2 trusted [ffi]` modules. Layout follows exact System V C-ABI rules for target `AbiTarget` (`x86_64` or `aarch64`, pointer size/align = `8`/`8`):
  - Initial `offset = 0`, `max_align = 1`.
  - For each field `f` with `(f_size, f_align)`: `field_offset = align_up(offset, f_align)`, `offset = field_offset + f_size`, `max_align = max(max_align, f_align)`.
  - Total `struct_size = align_up(offset, max_align)` (empty struct has `size = 0, align = 1`).
  - Backends emit C11 `_Static_assert(sizeof(...))` and `_Static_assert(offsetof(...))` checks for every field.
- **Tagged `enum` & Exhaustive `match`**: Scalarized to a `u8` tag (`0..variants-1`) plus type-pooled scalar payload registers shared across mutually-exclusive variants. Every `match` MUST cover every declared variant with zero duplicates (non-exhaustive or duplicate arms are compile-time errors).
- **Zero-Unwind Result (`res<T, E>`)**: Value struct `{ bool is_ok; T ok; E err; }`. Constructors `ok <v>`, `err <e>`; inspectors `is_ok`, `unwrap_ok`, `unwrap_err`; early-return propagation `try_ret %dst:T %r` (requires enclosing function to return `res<_, E>` with identical error type `E`).
- **Validated UTF-8 `str`**: Zero-cost refinement of `ro<u8>`. `str_validate %bytes -> res<usize, u32>` validates RFC 3629 UTF-8 with 0 `unsafe` and 0 runtime bounds checks, returning `ok len` or `err code` where: `1 = INVALID_LEAD`, `2 = OVERLONG`, `3 = TRUNCATED`, `4 = BAD_CONT`, `5 = SURROGATE`, `6 = OUT_OF_RANGE`.
- **`interface` / `impl` / `dyn<I>`**: Static interface bounds (`fn f<T:Scorer>`) monomorphize with zero runtime overhead (`__impl__<I>__<T>__<method>`). Dynamic dispatch (`dyn<I>`, `make_dyn`, `call_dyn`) lowers to a closed-world value struct `__dyn__<I>` (`__tag:u8` + typed implementor slots) with zero heap allocation.
- **Explicit-Capture Closures & First-Class Function Pointers**:
  - `closure(alias:%outer, ...) (%p:T) -> R ... end`: Implicit capture of any outer register NOT listed in the capture list MUST be rejected. Captured registers are snapshotted by value at closure creation time (subsequent `set` mutations to outer `var`s do NOT mutate the snapshot).
  - `fn(Args...) -> Ret` (`fn_ref`, `call_fn`): Defunctionalized into deterministic `u32` function tags and exhaustive direct-call dispatch tables; signature/arity/return mismatches are rejected at compile time.

### 3.5 Inline Quantized Reflex Tables (`@Q8` & `@Q4`)

- **`@Q8` (`ReflexCell`)**:
  - Syntax: `~<id>:<rows>x<cols>:<scale>:<bias>|<base85>` (emitted into 64-byte cache-line-aligned `.rodata`).
  - Affine dequantization law for unsigned quantized byte `q ∈ {0..255}`:
    $$w(q) = (q + \text{bias}) \times \text{scale}$$
  - In `!N2`, `q8_ld ~id row col` returns `f32` (`(float)((double)q + bias) * scale`) and requires static proof `row < rows` and `col < cols`.
  - In `!N1`, `L ~id row_expr` wraps `floor(row_expr) rem_euclid rows` and returns `Vec<f64>`; `W ~id vec_expr` computes quantized matrix-vector product.
  - Signed `i8` tables map losslessly via `q_u8 = q_i8 + 128`, `bias_u8 = bias_i8 - 128.0`.
  - Hot-patching weights preserves `Module::topology_digest()`.
- **`@Q4` (`Q4ReflexCell`)**:
  - 4-bit nibble-packed quantized matrix (`q4 ∈ {0..15}`), storing two elements per byte: even index `2k` in low nibble (`byte & 0x0F`), odd index `2k + 1` in high nibble (`(byte >> 4) & 0x0F`).
  - Packed byte count is $\lceil (\text{rows} \times \text{cols}) / 2 \rceil$ (halving payload footprint vs `@Q8`).
  - Dequantization obeys the identical affine law $w(q_4) = (q_4 + \text{bias}) \times \text{scale}$.
  - Losslessly unpacks via `Q4ReflexCell::to_q8_cell()` into a runtime `ReflexCell` storing exact `0..=15` codes with identical `(scale, bias)` for bit-exact execution on `NirInterp`, `JitModule`, and LLVM.

### 3.6 Isolated `trusted` Capability Boundary (`E3008` Iron Law)

1. **Application Iron Law**: Standard `!N2` modules MUST NOT contain `extern "C"`, `extern_call`, `repr(C)`, `volatile_ld`, `volatile_st`, `asm`, `ptr<T>`, `const_ptr<T>`, `cb<...>`, `cb_call`, or `fn_ptr`. Any occurrence outside comments/identifiers MUST be rejected with **`E3008`**.
2. **Default-Deny Policy**: `TrustedPolicy::default()` MUST be `TrustedPolicy::ForbidAll`, rejecting even `!N2 trusted [...]` modules with **`E3008`** unless explicitly authorized.
3. **Manifest Pinning (`TrustedPolicy::AllowManifest`)**: Each permitted trusted PAL module MUST match: (a) exact `module_name`, (b) exact 64-hex **BLAKE3-256** digest of the source file, and (c) declared capability set $\subseteq$ manifest `allowed_capabilities` $\subseteq \{\text{ffi}, \text{mmio}, \text{asm}\}$. Any undeclared capability use (e.g., `volatile_ld` without `mmio`), misaligned constant MMIO offset, or 1-byte source modification MUST fail with **`E3008`**.

---

## 4. Complete Opcode Semantics Table (Zero Undefined Behavior)

Every Noesis `!N2` and `NIR` instruction has **100% total, deterministic semantics with zero UB**. Implementations MUST conform to the exact corner-case behavior specified below.

### 4.1 Integer & Float Binary Operations (`!N2` & `NIR`)

| Opcode (`!N2` / `NIR`) | Valid Types | Integer Semantics (Exact Zero-UB Rule) | Float Semantics (`f32`/`f64`, soft `f16`/`bf16` via `f32` RNE) |
| :--- | :--- | :--- | :--- |
| `add` / `Add` | Numeric | Two's-complement **wrapping** addition (`a.wrapping_add(b)`). For `usize` `add base K` (`K >= 1`), LLVM tracks wraparound-safe overflow bit for bounds comparisons. | IEEE-754 `fadd` (`reassoc contract` inside float `reduce_*` only). |
| `sub` / `Sub` | Numeric | Two's-complement **wrapping** subtraction (`a.wrapping_sub(b)`). | IEEE-754 `fsub`. |
| `mul` / `Mul` | Numeric | Two's-complement **wrapping** multiplication (`a.wrapping_mul(b)`). | IEEE-754 `fmul`. |
| `div` / `Div` | Numeric | **Total zero-safe & overflow-safe division**: if `b == 0` -> **`0`**; if signed and `a == T::MIN && b == -1` -> **`T::MIN`**; else truncating `sdiv`/`udiv`. | IEEE-754 `fdiv` (`!N2`); in `!N1` (`total_arith`), `b == 0.0` -> `0.0` + `sanitize_f64`. |
| `rem` / `Rem` | Numeric | **Total zero-safe & overflow-safe remainder**: if `b == 0` -> **`0`**; if signed and `a == T::MIN && b == -1` -> **`0`**; else `srem`/`urem`. | IEEE-754 `frem` (`!N2`); in `!N1` (`total_arith`), `b == 0.0` -> `0.0`. |
| `euclid_mod` / `EuclidMod` | `!N1` `f64` | *(N/A)* | `m = abs(b)`; if `m == 0.0` -> `0.0`, else `r = a.rem_euclid(m)` (if `r >= m` -> `0.0`), sanitized. |
| `pow` / `Pow` | `!N1` `f64` | *(N/A)* | `if total_arith && a < 0.0 && fract(b) != 0.0 { 0.0 } else { pow(a, b) }`, sanitized. |
| `min` / `Min` | Numeric | Exact signed (`smin`) or unsigned (`umin`) minimum. | `fcmp olt a, b ? a : b` (returns `b` if either operand is NaN). |
| `max` / `Max` | Numeric | Exact signed (`smax`) or unsigned (`umax`) maximum. | `fcmp ogt a, b ? a : b` (returns `b` if either operand is NaN). |
| `and` / `And` | Int, `bool` | Bitwise AND (`a & b`) / logical AND on `bool`. | *(Compile-time error)* |
| `or` / `Or` | Int, `bool` | Bitwise OR (`a \| b`) / logical OR on `bool`. | *(Compile-time error)* |
| `xor` / `Xor` | Int, `bool` | Bitwise XOR (`a ^ b`) / logical XOR on `bool`. | *(Compile-time error)* |
| `shl` / `Shl` | Int | **Zero-UB masked shift-left**: `a << (b & (W - 1))` where `W = bit_width(T)`. | *(Compile-time error)* |
| `shr` / `Shr` | Int | **Zero-UB masked shift-right**: arithmetic (`ashr`) for signed, logical (`lshr`) for unsigned, shift count `b & (W - 1)`. | *(Compile-time error)* |
| `rotl` / `Rotl` | Int | **Zero-UB bitwise rotate-left**: `@llvm.fshl(a, a, b)` (shift modulo `W`). | *(Compile-time error)* |
| `rotr` / `Rotr` | Int | **Zero-UB bitwise rotate-right**: `@llvm.fshr(a, a, b)` (shift modulo `W`). | *(Compile-time error)* |
| `add_sat` / `AddSat` | Int | **Saturating addition**: clamps to `[T::MIN, T::MAX]` (`@llvm.sadd.sat` / `@llvm.uadd.sat`). | *(Compile-time error)* |
| `sub_sat` / `SubSat` | Int | **Saturating subtraction**: clamps to `[T::MIN, T::MAX]` (`@llvm.ssub.sat` / `@llvm.usub.sat`). | *(Compile-time error)* |
| `mul_hi` / `MulHi` | Int | High `W` bits of exact `2W`-bit signed/unsigned product `((2W)a * (2W)b) >> W`. | *(Compile-time error)* |
| `atan2` / `Atan2` | Float | *(Compile-time error)* | Four-quadrant IEEE `atan2(a, b)`. |
| `dot` / `Dot` | `!N1` `Vec` | *(N/A)* | Inner product `sum(a[i] * b[i])`, sanitized. |
| `vec_index` / `VecIndex` | `!N1` `Vec, f64` | *(N/A)* | Total wrapped lookup `xs[floor(idx) rem_euclid len]` (`0.0` if empty). |
| `gt_f64`, `lt_f64` | `!N1` `f64`/`Vec` | *(N/A)* | `1.0` if `a > b` (`a < b`), else `0.0` (broadcasts over `Vec`). |

### 4.2 Unary Operations (`!N2` & `NIR`)

| Opcode (`!N2` / `NIR`) | Valid Types | Exact Zero-UB Semantics |
| :--- | :--- | :--- |
| `neg` / `Neg` | Signed Int, Float | Integers: wrapping `0 - x` (`neg(T::MIN) == T::MIN`). Floats: IEEE `fneg` (flips sign bit). |
| `abs` / `Abs` | Numeric | Signed int: `@llvm.abs(x, i1 false)` (wrapping: **`abs(T::MIN) == T::MIN`**, zero poison!). Unsigned: identity. Float: `@llvm.fabs`. |
| `not` / `Not` | Int, `bool` | `bool`: logical `!x` (`xor i1 x, true`). Int: bitwise `~x` (`xor x, -1`). |
| `sqrt` / `Sqrt` | Float | **Domain-clamped total sqrt**: `sqrt(x > 0.0 ? x : 0.0)`. Negative inputs and NaN return `+0.0` (never NaN). |
| `sin`, `cos`, `tanh`, `floor` | Float | Standard IEEE-754 libm/LLVM intrinsic (`f16`/`bf16` via `f32` RNE). |
| `exp` / `Exp` | Float | `!N2`: IEEE `exp(x)`. `!N1` (`total_arith`): `exp(clamp(x, -80.0, 80.0))` + `sanitize_f64`. |
| `popcnt` / `Popcnt` | Int -> Int | Number of set bits (`@llvm.ctpop`), zero-extended or truncated to destination integer width. |
| `clz` / `Clz` | Int -> Int | Count leading zeros (`@llvm.ctlz(x, i1 false)`): **`clz(0) == W`** (zero UB!). |
| `ctz` / `Ctz` | Int -> Int | Count trailing zeros (`@llvm.cttz(x, i1 false)`): **`ctz(0) == W`** (zero UB!). |
| `bswap` / `Bswap` | Int -> same Int | Byte-order reversal (`@llvm.bswap`; identity for 8-bit integers). |
| `bitrev` / `Bitrev` | Int -> same Int | Bit-order reversal (`@llvm.bitreverse`). |
| `argmax`, `sum` | `!N1` `Vec -> f64` | `argmax`: lowest index of strict maximum (`0.0` if empty). `sum`: sanitized element sum. |

### 4.3 Comparisons, Ternary, Cast, Memory, SIMD, Result, Capabilities & Control Flow

- **Comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge` -> `bool`)**:
  - Integers: signed (`slt`/`sle`/`sgt`/`sge`) vs unsigned (`ult`/`ule`/`ugt`/`uge`), equality (`eq`/`ne`).
  - Floats: ordered IEEE-754 comparisons (`oeq`, `olt`, `ole`, `ogt`, `oge`) and unordered not-equal (`une`, so `NaN != NaN` is `true` and `NaN == NaN` is `false`).
  - `bool`: `false < true`.
- **`fma a b c`**: Floats use `@llvm.fmuladd` (or `fmul reassoc contract` + `fadd reassoc contract` inside associative float `reduce_*`); integers compute wrapping `a * b + c`; `f16`/`bf16` compute in `f32` then RNE-round.
- **`clamp x lo hi`**: In `!N2`: `x < lo ? lo : (x > hi ? hi : x)`. In `!N1`: normalizes bounds `(min(lo, hi), max(lo, hi))` and sanitizes.
- **`sel cond t f`**: Eager branchless selection (`cmov` / `vblendm`). Both `t` and `f` are evaluated; `cond` MUST be `bool`. (In `!N1`, `? cond t f` is lazy and tests `cond > 0.0`.)
- **`cast DstTy src`**: Explicit conversion only. `int -> int` uses `trunc`/`sext`/`zext`; `bool -> int` uses `zext`; `int/float -> bool` tests `!= 0` / `fcmp une 0.0`; `f32 <-> f64` uses `fpext`/`fptrunc`; `f16`/`bf16` always convert via `f32` with exact RNE.
- **`mul_checked a b` (`usize`)**: Computes `a * b` with overflow detection; if unsigned multiplication overflows `usize::MAX`, triggers early safe return (returning zero/void) so downstream 2D affine proofs (`r * C + c < R * C <= len`) remain sound without overflow.
- **`guard <= lhs rhs` / `guard_pow2 op`**: Single entry/control branch outside hot loops. If violated, immediately returns safe zero (`0`/`false`/`0.0`/`err(0)`/`void`). When taken, grants `lhs <= rhs` (or `op >= 1 && (op & (op - 1)) == 0`) to the Octagon prover.
- **Portable SIMD Ops (`vec<T, L>`)**:
  - `v_splat T L val`: Broadcasts scalar `val` across all `L` lanes.
  - `v_load %slice idx` / `v_store %mut_slice idx %vec`: Proven-in-bounds (`idx + L <= len`) contiguous vector memory access (alignment = `align_of(T)`).
  - `v_add`, `v_sub`, `v_mul`, `v_and`, `v_or`, `v_xor`, `v_min`, `v_max`: Lane-wise operations with identical wrapping/float semantics to scalar ops.
  - `v_div`: Float lane-wise `fdiv`; integer lane-wise **zero-safe & `MIN/-1`-safe** division matching scalar `div`.
  - `v_fma a b c`: Lane-wise FMA (`@llvm.fmuladd` on floats, wrapping `a * b + c` on ints).
  - `v_cmp_{lt,le,eq,gt}`: Produces signed mask vector (`-1` true, `0` false).
  - `v_select %mask %a %b`: Selects lane from `%a` where mask lane `!= 0`, else from `%b`.
  - `v_hadd`, `v_hmax`, `v_hmin`: Horizontal lane reduction to scalar `T`.
  - `v_extract %v lane`: Compile-time checked `0 <= lane < L`; returns scalar `T`.
  - `v_shuffle %a %b i0,i1,...`: Compile-time checked `len == L` and every index `0 <= ik < 2 * L`.
- **Associative Reductions (`reduce_add`, `reduce_max`, `reduce_min`, `reduce_xor`)**:
  - Body restricted to `PureStmt` (no stores, no `break_loop`/`continue_loop`).
  - Float reductions enable **scoped** `reassoc contract` fast-math strictly inside the reduction loop without affecting IEEE-754 strictness outside.
  - Integer `reduce_add` with statically inferred narrow yield bounds (`0 <= yield <= 1` or `0 <= yield <= 255`) MAY strip-mine into 64-lane `u8` (252 blocks = 16,128 elements/flush) or 32-lane `u16` SIMD accumulators.
- **`!N1` Total Arithmetic Sanitization (`sanitize_f64`)**:
  - `NaN -> +0.0`, `+Inf -> +1e150`, `-Inf -> -1e150`, `-0.0 -> +0.0`.
- **`!N1` Exact Static Fuel Cost (`Expr::static_fuel_cost`)**:
  - `Const` / `Reg` / `LoopVar`: `1`; `Unary`: `1 + cost(a)`; `Binary`: `1 + cost(a) + cost(b)`; `Clamp`: `1 + cost(x) + cost(lo) + cost(hi)`; `Select`: `1 + cost(c) + max(cost(t), cost(f))`; `Lookup`: `2 + cost(idx)`; `MatVec`: `4 + cost(vec)`; `VecPack`: `1 + sum(cost(e_i))`; `Generate(count, body)`: `1 + count * cost(body)`.

---

## 5. Formal Verification Contract & Structured Diagnostics (`--diag json v2`)

### 5.1 `2N × 2N` Relational $\mathbb{Z}$-Octagon & Presburger Bounds Prover

Every `ld`, `st`, `v_load`, `v_store`, and `q8_ld` MUST be discharged statically at compile time. Unproven accesses MUST be rejected (zero runtime bounds checks are emitted).

**Mathematical Domain**:
- Implements Miné's (2006) $2N \times 2N$ Difference-Bound Matrix (DBM) Octagon domain over $\mathbb{Z}$ with tight integer closure (Bagnara-Hill-Zaffanella 2008) and overflow-safe `i128` arithmetic (`Bound::MAX_FINITE = i128::MAX / 4`).
- Each tracked variable $v_i \in \{\%r, \text{len}(\%r)\}$ maps to positive node $2i$ ($+v_i$) and negative node $2i + 1$ ($-v_i$), with bar involution $\bar{k} = k \oplus 1$.
- Matrix entry $M[a, b] = c$ encodes $v'_b - v'_a \le c$:
  - $v_i - v_j \le c$ via $M[2j, 2i] = M[2i+1, 2j+1] = c$
  - $v_i + v_j \le c$ via $M[2i+1, 2j] = M[2j+1, 2i] = c$
  - $-v_i - v_j \le c$ via $M[2i, 2j+1] = M[2j, 2i+1] = c$
  - $v_i \le u$ via $M[2i+1, 2i] = 2u$; $v_i \ge l$ via $M[2i, 2i+1] = -2l$.
- Supports incremental $O(N^2)$ propagation, full Floyd-Warshall strong closure, lattice `join` at `if_cond` merges, `widen` at loop headers, unsatisfiability (`is_unsat`), and **backtrack-free concrete counterexample witness extraction** (`CounterexampleWitness`) when any obligation fails.

**Normative Proof Theorems (MUST be supported by every v1.0 conformant verifier)**:
1. **Octagon Relational & Offset Chains**: Proves `idx + K <= len`, sliding windows, backward steps, `min`/`rem`/`and` bounds, and transitive inequality chains across `guard <=`, `if_cond`, `for_range`, `par_for`, and `reduce_*`.
2. **2D Overflow-Checked & Strided Affine Matrix Theorem**: Given `%total = mul_checked %R %C`, `total <= len(%s)`, `0 <= r < R`, `0 <= c < C`, proves `r * C + c < total <= len(%s)` (and generalized `a*i + b*j + c < len`).
3. **Power-of-2 Bitmask Bounds Theorem**: Given `guard_pow2 %cap` (or `requires pow2 %cap`), `%mask = sub %cap 1`, `%idx = and %k %mask`, proves `0 <= %idx < %cap`.
4. **Inductive Monotonic `var` Invariants**: Preserves `var <= U` across `while_lt` loops when fixed-point analysis proves every `set var = next` satisfies `next <= var`.
5. **Divide-and-Conquer Midpoint Theorem**: Given `lo < hi` and `half = (hi - lo) >> k` ($k \ge 1$) or `(hi - lo) / c` ($c \ge 2$), proves `lo + half < hi`.
6. **Multi-Cursor Conservation-of-Span Theorem**: For $K \ge 1$ lockstep cursors initialized to `0` sharing `1 <= size <= U` inside `while_lt 1 %size` with `half = size >> 1`, `next_base_k = sel(_, base_k + half, base_k)`, `next_size = size - half`, inductively proves `base_k + size <= U`, discharging both `base_k + half < U` in-loop and `base_k < U` post-loop.
7. **Portable SIMD Stride Theorem**: Given `%nv = div %len L` and `for_range %k 0 %nv`, `%idx = mul %k L`, proves `idx + L <= len` for `v_load`/`v_store`.
8. **Static `@Q8` Dimension Theorem**: Proves `row < cell.rows` and `col < cell.cols` for every `q8_ld ~id row col`.

### 5.2 Interprocedural Hoare Contracts (`requires` / `ensures`)

- Functions MAY declare leading `requires` preconditions and `ensures` postconditions over formal `:usize` parameters `%r`, integer constants `uint`, slice/SoA/`own` lengths `len(%r)`, return scalar `ret`, and owned return length `len(ret)` with predicates `<=`, `<`, `>=`, `>`, `==`, and `pow2`.
- **Callee Verification**: Callee assumes all `requires` clauses at entry and MUST prove all `ensures` clauses at every `ret` (and guard early-exit).
- **Caller Verification**: Every `call` site MUST statically discharge every `requires` clause of the callee (substituting actual arguments); failure produces `E3005` with concrete witness and patch. Upon successful call, caller assumes callee's `ensures` clauses.

### 5.3 Complete Normative Diagnostic Error Code Taxonomy

| Code | Phase | Violation Category | Concrete `witness` | 1-Turn `patch` |
| :--- | :--- | :--- | :---: | :---: |
| `E0001` | `io` | Source file I/O failure or invalid UTF-8 | No | No |
| `E1001` | `parse` | Syntax / lexical / grammar error (`!N2` or `!N1`) | No | No |
| `E2001` | `typecheck` | Type mismatch, arity mismatch, or invalid function/op signature | No | No |
| `E2002` | `typecheck` | Undefined SSA register, slice, function, schema field, or reflex cell | No | No |
| `E3001` | `prover` | **Unproven static memory bounds** (`ld`, `st`, `v_load`, `v_store`, `q8_ld`) | **Yes** | **Yes** |
| `E3002` | `prover` | **Linear mutable slice / SoA aliasing violation** (passing aliased `mut<T>`/`soa_mut<S>`) | No | **Yes** |
| `E3003` | `prover` | **SSA single-assignment or immutability violation** (re-binding SSA reg or `set` on non-`var`) | No | Optional |
| `E3004` | `prover` | **Read-only slice mutation violation** (`st`/`v_store`/`split_mut` on `ro<T>`) | No | **Yes** |
| `E3005` | `prover` | **Function `requires`/`ensures` contract violation** | **Yes** | **Yes** |
| `E3006` | `prover` | **Linear `own<T>` ownership violation** (use-after-move, leak, double-free, branch divergence, dangling borrow) | No | **Yes** |
| `E3007` | `parallel` | **Compile-time data-race freedom violation** (`par_for`, `par_reduce`, `par_join` overlapping/non-injective writes) | No | No |
| `E3008` | `trusted` | **Trusted capability boundary ("Iron Law") violation** (hardware/FFI primitive in normal `!N2`, `ForbidAll`, manifest/BLAKE3 mismatch, or undeclared capability) | No | No |
| `E4001` | `decode`/`build` | Binary `.noeb` decode/integrity error or native build/toolchain failure | No | No |

### 5.4 Structured JSON v2 Diagnostics, Witness & 1-Turn Self-Healing Patch Contract

`noesis check --diag json` (API: `check_source_report(path, src).to_json()`) MUST emit a single-line RFC 8259 JSON object matching this exact schema:

```json
{
  "ok": false,
  "dialect": "!N2",
  "path": "example.noe",
  "functions_verified": 0,
  "eliminated_bounds_checks": 0,
  "diagnostics": [
    {
      "code": "E3001",
      "severity": "error",
      "phase": "prover",
      "func": "oob_read",
      "line": 3,
      "message": "...",
      "hint": "...",
      "fix_template": "...",
      "witness": { "%1": 0, "len(%0)": 0 },
      "patch": {
        "insert_before_line": 3,
        "replace_line": null,
        "snippet": "  ...",
        "description": "..."
      }
    }
  ]
}
```

**1-Turn Self-Healing Patch Contract**:
- `witness` (when non-null) MUST be a deterministic `BTreeMap<String, i128>` integer assignment satisfying all active path assumptions while strictly violating the failed obligation.
- `patch` (when non-null) specifies either an insertion before 1-based line `insert_before_line` (`replace_line: null`) or an in-place replacement of 1-based line `replace_line` (`Some(line_no)`).
- Applying `apply_diagnostic_patch(src, &diag.patch)` for single-obligation `E3001`/`E3005` failures MUST produce a syntactically valid `!N2` module that resolves the reported obligation in 1 turn.

---

## 6. Frozen `.noeb` v2 Binary Container Specification (`NOE\x02`)

The `.noeb` v2 format is **FROZEN** in Noesis v1.0. Any bit-level change to existing tags, opcodes, or canonical ordering requires bumping the magic header to `NOE\x03`.

### 6.1 Top-Level Container Layout & Integrity Verification

```
Offset   Length    Field               Description
------------------------------------------------------------------------------
0        4 bytes   magic               ASCII/binary exact bytes: 4E 4F 45 02 ("NOE\x02")
4        32 bytes  blake3_hash         Standard BLAKE3-256 digest of payload[36..]
36       N bytes   canonical_payload   Deterministic canonical LEB128 NIR payload
```

Minimum valid container length is **36 bytes**. Decoders MUST execute the following verification pipeline in strict order:
1. Reject if `bytes.len() < 36` or `&bytes[0..4] != b"NOE\x02"`.
2. Compute `blake3_256(&bytes[36..])` BEFORE parsing any payload byte; reject immediately on mismatch (tamper resistance).
3. Decode `canonical_payload` strictly; reject any truncated varint/slice, unknown tag/opcode, non-finite float, invalid alignment, reserved flag bit, or trailing byte (`remaining != 0`).
4. Run `NirModule::validate()` (SSA value bounds, block target bounds, schema/cell existence, well-typed operands).
5. Re-encode `encode_canonical_payload(&decoded)` and verify `blake3_256(&reencoded) == embedded_hash`. Any non-canonical encoding (e.g., overlong LEB128, non-canonical string order, explicit `dst` where implicit sequential `dst` applies) MUST be rejected.

### 6.2 Canonical Payload Section Order

The canonical payload `[36..]` consists of 5 contiguous sections with zero padding:

1. **Dialect & Entry Metadata**:
   - `dialect: u8` (`0x00 = ReflexN1`, `0x01 = SystemsN2`)
   - `entry_flag: u8` (`0x00 = None`; `0x01` followed by `uleb128_u32` function index)
2. **Canonical Deduplicated UTF-8 String Table**:
   - `count: uleb128_u32`, followed by `count` entries of `(byte_len: uleb128_u32, utf8_bytes)`.
   - Strings MUST be interned strictly in first-seen deterministic order: (a) each schema's `name` then its field `name`s, (b) each function's `name`, `ret_type` schema refs, `params` schema refs, `value_types` schema refs, `slots` schema refs, and instruction `ColRo`/`ColMut` field names and `Call` callees in block/instruction order.
3. **Columnar `NirSchema` Table**:
   - `count: uleb128_u32`, per schema: `name_str_idx: uleb128_u32`, `align: u8` (`0` = none, or `16`/`32`/`64`), `field_count: uleb128_u32`, per field: `(name_str_idx: uleb128_u32, scalar_tag: u8)`.
4. **Inline `@Q8` `ReflexCell` Table**:
   - `count: uleb128_u32`, per cell: `id: uleb128_u32` (`<= u16::MAX`), `rows: uleb128_u32` (`1..=u16::MAX`), `cols: uleb128_u32` (`1..=u16::MAX`), `scale: compact_f64`, `bias: compact_f64`, raw `rows * cols` weight bytes.
5. **Typed CFG/SSA Function Table**:
   - `count: uleb128_u32`, per function:
     - `name_str_idx: uleb128_u32`
     - `flags: u8`: bit `0x01` = `FLAG_TOTAL_ARITH`, bit `0x02` = `FLAG_CANONICAL_PARAMS` (when params are densely `ValueId(0..k)` matching `value_types[0..k]`). Bits `0xFC` are reserved and MUST be `0`.
     - `ret_type: NirType`
     - `param_count: uleb128_u32`; if `FLAG_CANONICAL_PARAMS == 0`, followed by `param_count` pairs of `(value_id: uleb128_u32, ty: NirType)`.
     - `value_types`: `val_count: uleb128_u32`, followed by `val_count` `NirType`s.
     - `slots`: `slot_count: uleb128_u32`, followed by `slot_count` `NirType`s (implicitly assigned `SlotId(0..slot_count)`).
     - `loop_hints`: `hint_count: uleb128_u32`, per hint: `header: uleb128_u32`, `latch: uleb128_u32`, `exit: uleb128_u32`, `kind_tag: u8` (`0=ForRange{parallel:false}`, `1=ForRange{parallel:true}`, `2=WhileLt`, `3=Reduce(reduce_kind:u8, acc_scalar:u8)`, `4=ReflexGenerate(count:uleb128_u32)`).
     - `blocks`: `block_count: uleb128_u32` (with `next_val` initialized to `params.len()`), per block: `inst_count: uleb128_u32`, `inst_count` encoded instructions, `terminator`.

### 6.3 Frozen Primitive, Type, Operand & Opcode Wire Tables

**Primitive Encodings**:
- `uleb128_u32` / `uleb128_u64`: Standard unsigned LEB128 (7 bits/byte, MSB `0x80` continuation; overflow bits MUST be rejected).
- `sleb128_i64`: ZigZag encoding `((v << 1) ^ (v >> 63)) as u64` encoded as `uleb128_u64`.
- `compact_f32`: `0x00` = `+0.0f32`; `0x01 <i8>` = exact `i8` value (bit-exact `to_bits()`); `0x02 <4B LE IEEE-754>` (must be finite).
- `compact_f64`: `0xC0..=0xFF` = integer `0..=63` (bit-exact); `0x01 <i8>` = exact `i8`; `0x02 <i16 LE> <exp:u8>` = `m / 10^exp` (`exp ∈ 0..=9`, bit-exact); `0x03 <i32 LE> <exp:u8>` = `m / 10^exp` (`exp ∈ 0..=9`, bit-exact); `0x04 <8B LE IEEE-754>` (must be finite).

**Scalar Type Tags (`0x00..=0x0F`)**:
`0x00=i8`, `0x01=i16`, `0x02=i32`, `0x03=i64`, `0x04=u8`, `0x05=u16`, `0x06=u32`, `0x07=u64`, `0x08=usize`, `0x09=f32`, `0x0A=f64`, `0x0B=bool`, `0x0C=i128`, `0x0D=u128`, `0x0E=f16`, `0x0F=bf16`.

**`NirType` Tags**:
- `0x00..=0x0F`: `Scalar(s)`
- `0x10..=0x1F`: `RoSlice(s)` (`tag & 0x0F`)
- `0x20..=0x2F`: `MutSlice(s)` (`tag & 0x0F`)
- `0x40..=0x4F`: `Own(s)` (`tag & 0x0F`)
- `0x30 <str_idx>`: `SoaRo`, `0x31 <str_idx>`: `SoaMut`, `0x32 <ok:u8> <err:u8>`: `Res`, `0x33`: `Arena`, `0x34`: `Void`, `0x35`: `ReflexVec`, `0x36`: `ReflexSeq`, `0x37`: `ReflexBuf`, `0x38`: `ReflexDyn`, `0x39 <elem:u8> <lanes:uleb128>`: `Vec`.

**`NirOperand` Tags**:
- `0x80..=0xFF`: Inline `Value(ValueId(tag & 0x7F))` (1 byte for `%v0..%v127`)
- `0x40..=0x7F`: Inline `Const(F64(tag & 0x3F))` (1 byte for `0.0..=63.0`)
- `0x20..=0x3F`: Inline `Const(Usize(tag & 0x1F))` (1 byte for `0..=31`)
- `0x00 <uleb128>`: `Value`, `0x01 <i8>`: `I8`, `0x02 <sleb>`: `I16`, `0x03 <sleb>`: `I32`, `0x04 <sleb>`: `I64`, `0x05 <u8>`: `U8`, `0x06 <uleb>`: `U16`, `0x07 <uleb>`: `U32`, `0x08 <uleb>`: `U64`, `0x09 <uleb>`: `Usize`, `0x0A <cf32>`: `F32`, `0x0B <cf64>`: `F64`, `0x0C`: `Bool(false)`, `0x0D`: `Bool(true)`, `0x0E <16B LE>`: `I128`, `0x0F <16B LE>`: `U128`, `0x10 <2B LE>`: `F16`, `0x11 <2B LE>`: `BF16`.

**Instruction Opcodes (`base = raw & 0x7F`, bit `0x80 = OP_IMPLICIT_DST` elides `dst` when `dst == next_val`)**:

| Base Opcode | Instruction | Base Opcode | Instruction |
| :---: | :--- | :---: | :--- |
| `0x01` | `Copy` | `0x1E` | `CellMatVec` |
| `0x02` | `SlotLoad` | `0x1F` | `VecPack` |
| `0x03` | `SlotStore` *(no 0x80)* | `0x20` | `SeqBufNew` *(no 0x80)* |
| `0x04` | `Len` | `0x21` | `SeqBufPush` *(no 0x80)* |
| `0x05` | `MulChecked` | `0x22` | `SeqBufFinish` |
| `0x07` | `Fma` | `0x23` | `Requires` *(no 0x80)* |
| `0x08` | `Clamp` | `0x24` | `Ensures` *(no 0x80)* |
| `0x0B` | `Select` | `0x25` / `0x2B` | `OwnAlloc` (unaligned / `align:u8`) |
| `0x0C` | `Cast` | `0x26` / `0x27` | `OwnRo` / `OwnMut` |
| `0x0D` / `0x0E` | `SliceLoad` / `SliceStore` *(no 0x80)* | `0x28` / `0x29` | `OwnMove` / `OwnFree` *(no 0x80)* |
| `0x0F` | `Prefetch` *(no 0x80)* | `0x2C` | `VSplat` |
| `0x10` / `0x11` | `GuardLe` / `GuardPow2` *(no 0x80)* | `0x2D` / `0x2E` | `VLoad` / `VStore` *(no 0x80)* |
| `0x12` / `0x2A` | `ArenaAlloc` (unaligned / `align:u8`) | `0x2F` | `VBinOp` (`SimdBinOp` `0..=8`) |
| `0x13` | `SplitMut` (`0x80` elides `left,right`) | `0x30` | `VFma` |
| `0x14` / `0x15` | `ColRo` / `ColMut` | `0x31` | `VCmp` (`SimdCmpOp` `0..=3`) |
| `0x16` / `0x17` | `ResOk` / `ResErr` | `0x32` | `VSelect` |
| `0x18`..`0x1A` | `ResIsOk`, `ResUnwrapOk`, `ResUnwrapErr` | `0x33` | `VReduce` (`SimdReduceOp` `0..=2`) |
| `0x1B` | `Call` | `0x34` | `VExtract` |
| `0x1C` / `0x1D` | `Q8Load` / `CellLookup` | `0x35` | `VShuffle` |
| `0x40`..`0x57` | `BinOp` (`Add`..`MulHi`, 24 ops) | `0x60`..`0x6F` | `UnaryOp` (`Neg`..`Bitrev`, 16 ops) |
| `0x70`..`0x75` | `Cmp` (`Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`) | | |

**Terminator Tags**: `0x00 = Jump(bb)`, `0x01 = CondBranch(cond, then_bb, else_bb)`, `0x02 = Return(None)`, `0x03 = Return(Some(op))`, `0x04 = Unreachable`.

### 6.4 Backward & Forward Compatibility

- **`.noeb` v1 (`NOE\x01`) Backward Compatibility**: `load_nir_bytes` MUST continue decoding legacy `NOE\x01` `!N1` capsules and lowering them seamlessly into `NirModule`.
- **v1.x Forward Stability**: No existing `.noeb` v2 tag, opcode, or canonical encoding rule MAY change across `v1.x`. Unknown tags, reserved flag bits, or non-canonical payloads MUST fail decoding cleanly with `NoebV2Error`.

---

## 7. Frozen Polyglot FFI ABI Specification

### 7.1 Symbol Naming & Target Data Layouts

- Exported C-ABI symbol name for function `<fn>` is `<prefix>_<fn>` (default `prefix = "noesis"` -> `noesis_<fn>`), or `<fn>` when `prefix` is empty.
- Frozen LLVM target triples and `datalayout` strings:
  - **`x86_64-pc-linux-gnu`** & **`x86_64-unknown-none-elf`**: `e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128`
  - **`aarch64-unknown-linux-gnu`**: `e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128`
  - **`wasm32-unknown-unknown`** (`+simd128`): `e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-n32:64-S128-ni:1:10:20`

### 7.2 C11 / C++17 ABI (`noesis bind --lang c`)

- **Slice Fat-Pointer Expansion**: Every slice/arena parameter expands inline into two C parameters `(ptr, len)` with `noalias`:
  - `ro<T>` -> `const <c_type(T)> *arg_ptr, size_t arg_len`
  - `mut<T>` -> `<c_type(T)> *arg_ptr, size_t arg_len`
  - `arena` -> `uint8_t *arg_ptr, size_t arg_len`
- **Linear Owned Buffer (`own<T>`)**:
  ```c
  typedef struct { <c_type(T)> *ptr; size_t len; } noesis_own_<T>;
  ```
  - `x86_64`: coerced `{ ptr, i64 }` (returned in `RAX:RDX`, passed in two GP registers).
  - `aarch64`: coerced `[2 x i64]` (`X0:X1`).
  - `wasm32`: indirect `sret({ ptr, i32 })` / `byval({ ptr, i32 })`.
- **Zero-Unwind Result (`res<T, E>`)**:
  ```c
  typedef struct { bool is_ok; <c_type(T)> ok; <c_type(E)> err; } noesis_res_<T>_<E>;
  ```
  Exact in-memory layout on target:
  - `off_is_ok = 0` (`1` byte)
  - `off_ok = align_up(1, align(T))`
  - `off_err = align_up(off_ok + size(T), align(E))`
  - `end = off_err + size(E)`, `align = max(1, align(T), align(E))`, `size = align_up(end, align)`.

  Exact calling-convention classification (`classify_res_abi`):
  - **`x86_64`**: If `size > 16` -> `sret`/`byval`; else if `end <= 8` -> packed scalar `i(end*8)`; else (`size <= 16 && end > 8`) -> two-register pair `{ i64, hi_ty }` where `hi_ty` is `float`/`double` for `f32`/`f64` err or `i8`/`i16`/`i32`/`i64` for integral `end - 8`.
  - **`aarch64`**: If `size > 16` -> hidden `sret` / indirect `ptr readonly` (no `byval`); else if `size <= 8` -> `DirectInt` (`ret: i(end*8)`, `param: i64`); else -> `[2 x i64]`.
  - **`wasm32`**: Always `sret` / `byval`.
- **Columnar SoA (`soa_ro<S>` / `soa_mut<S>`)**:
  - Raw C ABI flattens columns in declaration order followed by shared row count: `(const F0 *arg_f0_ptr, ..., const Fk *arg_fk_ptr, size_t arg_len)` (non-`const` for `soa_mut`).
  - Generated C11 header additionally provides typed structs `<pkg>_<schema>_soa_ro_t` / `<pkg>_<schema>_soa_mut_t` and `static inline <sym>_soa(...)` wrappers.

### 7.3 Safe Rust ABI (`noesis bind --lang rust`)

- Emits zero-dependency publishable crate (`Cargo.toml`, `build.rs`, `native/lib<pkg>.a`, `native/lib<pkg>.so`, `src/lib.rs`) with **zero `unsafe` in the public API**.
- Maps `ro<T>` -> `&[T]`, `mut<T>` -> `&mut [T]`, `arena` -> `&mut [u8]`, `res<T, E>` -> `Result<T, E>` (via `#[repr(C)] struct NoesisRes<T, E>` matching C11 layout bit-for-bit), `own<T>` -> RAII `Owned<T>` (`Deref<Target=[T]>`, `DerefMut`, `Drop`), `soa_ro<S>`/`soa_mut<S>` -> `<Schema>SoaView` / `<Schema>SoaMutView` validating equal column lengths (`SoaLengthMismatch`).
- Exposes `pub const MODULE_BLAKE3_HEX: &str` and `pub const PACKAGE_VERSION: &str`.

### 7.4 Python PEP 3118 & PEP 427 ABI (`noesis bind --lang python`)

- Zero-copy buffer acquisition via PEP 3118 `PyObject_GetBuffer` (`PyBUF_SIMPLE` / `PyBUF_WRITABLE`), accepting `memoryview`, `bytes`, `bytearray`, `array.array`, and NumPy `ndarray` directly without copying.
- Native CPython C extension (`src/_<pkg>_py.c`) releases the GIL (`Py_BEGIN_ALLOW_THREADS`) across pure Noesis kernel calls; `<pkg>/__init__.py` provides zero-copy `ctypes` + `PyObject_GetBuffer` fallback; ships PEP 484 `.pyi` stubs, PEP 561 `py.typed`, and deterministic PEP 427 `.whl` archive with SHA-256 base64url-nopad `RECORD` entries.

### 7.5 Node.js N-API v8 ABI (`noesis bind --lang node`)

- Zero-copy TypedArray & Node `Buffer` extraction via `napi_get_typedarray_info` / `napi_get_buffer_info` in `src/addon.c`, compiled against `lib/lib<pkg>.a` via `binding.gyp`, accompanied by `index.js`, `package.json`, and strict TypeScript `index.d.ts` (`NoesisResult<T, E>` and typed SoA interfaces).

### 7.6 WebAssembly `wasm32-simd128` ABI (`noesis bind --lang wasm`)

- Compiles `NIR` directly to `wasm32-unknown-unknown` with `+simd128` (`TargetSpec::wasm32_simd128()`, 32-bit `usize`), linking standalone `\0asm` modules when `wasm-ld`/`rust-lld` is available.
- Emits ESM `index.mjs` + `index.d.ts` + `package.json` (`"type": "module"`) providing zero-copy `WebAssembly.Memory` TypedArray views, 16-byte SIMD-aligned linear-memory staging, SoA view marshaling, and `res<T, E>` `sret` decoding.

---

## 8. Edition Stability Policy, SemVer & Governance

### 8.1 `v1.0` & `edition = "2026"` Guarantees

Noesis `v1.0` establishes long-term stability governed by Semantic Versioning 2.0.0 and Editions:
- **Manifest Edition**: `noesis.toml` accepts `edition = "2026"` (canonical v1.0 edition) and `edition = "N2"` (compatible alias).
- **Backward Compatibility Promise (`v1.x`)**:
  1. Every valid `v1.0` `.noe` program in `conformance/v1.0/positive/` MUST continue to parse, verify, and execute with bit-identical semantics across all `v1.x` releases.
  2. Every frozen `.noeb` v2 (`NOE\x02`) artifact MUST decode and verify with identical BLAKE3-256 structural hashes across all `v1.x` releases.
  3. All C11, Safe Rust, Python PEP 3118, Node N-API, and WASM-SIMD128 ABI layouts and symbol conventions MUST remain binary-compatible across all `v1.x` releases.
  4. The Octagon/Presburger verifier MAY become strictly stronger across `v1.x` minor releases (proving additional programs), and MUST NOT reject previously proven `v1.0` programs unless required to close a documented soundness vulnerability via RFC.

### 8.2 Deprecation Lifecycle & RFC-Gated Evolution

1. **Additive Changes (`v1.y.0`)**: New opcodes, intrinsics, verifier theorems, or standard library modules require an approved RFC and corresponding positive/negative fixtures added to `conformance/v1.y/`.
2. **Deprecation Lifecycle**: Any surface syntax or standard library deprecation MUST:
   - Emit structured non-fatal deprecation diagnostics for at least **2 minor releases** (or 12 months, whichever is longer),
   - Ship an automated migration path (`noesis fix`), and
   - Remove deprecated forms ONLY at a new Edition boundary (e.g., `edition = "2029"`), while retaining `edition = "2026"` compilation support.
3. **Breaking ABI / Wire Format Changes**: Any incompatible change to `.noeb` v2 wire tags or C/Rust ABI layouts requires an RFC, a major version bump (`v2.0`), and a new container magic (`NOE\x03`).
4. **Normative Release Gate**: Every Noesis compiler release MUST pass 100% of `conformance/v1.0/` (`cargo test --test conformance_v1`), proving zero regressions in grammar, type soundness, proof completeness, zero-UB execution parity across interpreter/JIT/LLVM, `.noeb` v2 determinism, and C11/Rust ABI layout parity.
