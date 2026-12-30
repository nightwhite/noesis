# Noesis (`Νόησις`) Language Specification — v0.1

## 1. Design Philosophy

**Noesis** is an execution and synthesis language engineered exclusively for artificial intelligence agents operating in **Heuristic Learning (HL)** and discrete program-search loops.

Human programming languages optimize for human reading comprehension (`readability`), paying heavy penalties in token entropy, syntactic fragility, and code–parameter separation. Noesis optimizes for four machine-centric objectives:

1. **Minimal Kolmogorov & Token Description Length**: Maximize semantic work per LLM BPE token in `.noe` text representation, and minimize byte size in `.noeb` binary capsule representation.
2. **Syntactic Totality & Linear Parsing**: Eliminate brackets, precedence hierarchies, indentation sensitivity, and string-escaping hazards via fixed-arity Łukasiewicz (prefix Polish) SSA streams.
3. **Homoiconic Code–Weight Unification**: Represent quantized lookup tables, linear projections, and trajectory caches (`ReflexCell`) inline alongside discrete control flow, enabling orthogonal mutation of topology vs. parameters.
4. **Total Determinism & Introspective Telemetry**: Guarantee finite execution (`Static Fuel Bound`), NaN-free total arithmetic across platforms, and structured activation/entropy telemetry on every run.

---

## 2. Dual Canonical Representations

Every Noesis v1 module has two 1-to-1 lossless isomorphic encodings:

| Encoding | Extension | Magic | Primary Consumer |
| :--- | :--- | :--- | :--- |
| **Glyph Stream** | `.noe` | `!N1 <in_arity>` | LLM Coding Agents (context-window synthesis & surgical AST mutation) |
| **Binary Capsule** | `.noeb` | `NOE\x01` (`4E 4F 45 01`) | Edge robotics controllers, high-frequency simulation loops, reflex caches |

Round-trip conversion (`decode_binary(encode_binary(M)) == M` and `parse_noe(emit_noe(M)) == M`) is **bit-exact** (`f64::to_bits()`).

---

## 3. `.noe` Grammar (Bracket-Free Prefix SSA)

```ebnf
Module     ::= "!N1" UINT CellDef* Binding* Output
CellDef    ::= "~" UINT ":" UINT "x" UINT ":" FLOAT ":" FLOAT "|" BASE85
Binding    ::= "=" Expr
Output     ::= "@" Expr

Expr       ::= FLOAT
             | "r" UINT                 (* SSA register reference *)
             | "i" ("0".."7")           (* Enclosing generator induction index *)
             | UnaryOp Expr
             | BinaryOp Expr Expr
             | "K" Expr Expr Expr       (* clamp(x, lo, hi) *)
             | "?" Expr Expr Expr       (* select(cond > 0 ? t : f) *)
             | "L" "~" UINT Expr        (* ReflexCell row lookup & dequantization *)
             | "W" "~" UINT Expr        (* ReflexCell quantized matrix-vector product *)
             | "V" UINT Expr+           (* Fixed-arity vector pack of N scalars *)
             | "G" UINT Expr            (* Statically bounded generator loop 0..N-1 *)
```

Lines beginning with `//` (outside Base85 payloads; `/` is excluded from the RFC-1924 Base85 alphabet) are ignored as optional comments and stripped in canonical emission.

---

## 4. Type System & Value Domain

The runtime value domain consists of three finite, NaN-free ranks:

- `Scalar`: IEEE-754 `f64` sanitized to finite values (`NaN -> +0.0`, `-0.0 -> +0.0`, `±Inf -> ±1e150`).
- `Vec`: Contiguous 1D `f64` array (`[f64; N]`).
- `Seq`: Contiguous 2D trajectory (`[[f64; C]; R]`).

### Register Allocation (`r0 .. rK`)

- Registers `r0 .. r{in_arity - 1}` are bound to the module's input scalar slice.
- The $j$-th `=` statement ($j \ge 0$) binds register `r{in_arity + j}`.
- Register references are strictly topological (`rM` may only reference $M < \text{current\_reg}$), enforcing acyclic SSA dominance by construction.

---

## 5. Inline `@Q8` Reflex Cells (`~<id>`)

A Reflex Cell `~<id>:<rows>x<cols>:<scale>:<bias>|<base85>` embeds a `rows × cols` matrix of unsigned 8-bit integers $q_{r,c} \in [0, 255]$, encoded in canonical RFC-1924 Base85 (4 bytes $\to$ 5 printable ASCII characters; zero quotes, backslashes, or whitespace).

Dequantization semantics for entry $(r, c)$:

$$w_{r,c} = (q_{r,c} + \text{bias}) \times \text{scale}$$

- **`L ~id idx` (Row Lookup)**: Computes $r = \lfloor \text{idx} \rfloor \bmod \text{rows}$ (Euclidean non-negative modulo) and returns `[w_{r,0}, ..., w_{r,cols-1}]`.
- **`W ~id vec` (Quantized MatVec)**: Computes $y_r = \sum_{c=0}^{\text{cols}-1} w_{r,c} \cdot x_c$ for $r \in [0, \text{rows}-1]$.

---

## 6. Opcode Reference & Total Arithmetic Semantics

### Unary Operators (Arity 1)

| Glyph | Binary Tag | Name | Semantics (`Scalar` & elementwise `Vec`, except reductions) |
| :---: | :---: | :--- | :--- |
| `N` | `0x10` | `Neg` | $-x$ |
| `B` | `0x11` | `Abs` | $\|x\|$ |
| `Q` | `0x12` | `Sqrt` | $\sqrt{\max(0, x)}$ (total over $\mathbb{R}$) |
| `T` | `0x13` | `Tanh` | $\tanh(x)$ |
| `S` | `0x14` | `Sin` | $\sin(x)$ |
| `C` | `0x15` | `Cos` | $\cos(x)$ |
| `E` | `0x16` | `Exp` | $\exp(\operatorname{clamp}(x, -80, 80))$ |
| `F` | `0x17` | `Floor` | $\lfloor x \rfloor$ |
| `R` | `0x18` | `ArgMax` | $\arg\max_k x_k$ (`Vec -> Scalar`) |
| `Z` | `0x19` | `Sum` | $\sum_k x_k$ (`Vec -> Scalar`) |

### Binary Operators (Arity 2)

| Glyph | Binary Tag | Name | Semantics |
| :---: | :---: | :--- | :--- |
| `+` | `0x20` | `Add` | $a + b$ (supports `Scalar`/`Vec` broadcasting) |
| `-` | `0x21` | `Sub` | $a - b$ |
| `*` | `0x22` | `Mul` | $a \cdot b$ |
| `/` | `0x23` | `Div` | $a / b$ if $b \ne 0$, else $0$ |
| `M` | `0x24` | `Mod` | Euclidean floor-modulo in $[0, \|b\|)$, $0$ if $b = 0$ |
| `P` | `0x25` | `Pow` | $a^b$ ($0$ if $a < 0$ and $b \notin \mathbb{Z}$) |
| `A` | `0x26` | `Atan2` | $\operatorname{atan2}(a, b) \in [-\pi, \pi]$ |
| `>` | `0x27` | `Gt` | $1$ if $a > b$ else $0$ |
| `<` | `0x28` | `Lt` | $1$ if $a < b$ else $0$ |
| `D` | `0x29` | `Dot` | $\sum_k a_k b_k$ (`Vec × Vec -> Scalar`) |
| `X` | `0x2A` | `Index` | $a_{\lfloor b \rfloor \bmod \|a\|}$ (`Vec × Scalar -> Scalar`) |

### Structural & Control Combinators

- `K x lo hi` (`0x30`): Total clamp between $\min(\text{lo}, \text{hi})$ and $\max(\text{lo}, \text{hi})$.
- `? c t f` (`0x31`): Evaluates `t` if $c > 0$, else evaluates `f`.
- `V N e_0 ... e_{N-1}` (`0x34`): Constructs a `Vec` of length $N$.
- `G N body` (`0x35`): Evaluates `body` for induction variable $i_d \in \{0, 1, \dots, N-1\}$ ($d$ = enclosing generator depth). Yields `Vec` if `body : Scalar`, or `Seq` if `body : Vec`.

---

## 7. Static Termination Proof & Fuel Model

Because Noesis omits general recursion and unbounded `while` loops—providing only statically bounded `G N` generators and acyclic SSA bindings—every syntactically valid Noesis module is **provably terminating**.

The compiler computes the exact worst-case instruction count `Module::static_fuel_bound()` prior to execution:

- Constants, registers, and loop variables cost `1` fuel.
- Operators cost `1 + sum(child_costs)` (`?` takes `1 + cost(c) + max(cost(t), cost(f))`).
- `L` costs `2 + cost(idx)`; `W` costs `4 + cost(vec)`.
- `G N body` costs `1 + N * cost(body)`.

---

## 8. `.noeb` Binary Capsule Format (`NOE\x01`)

- Bytes `0..4`: `4E 4F 45 01` (`NOE\x01`)
- `in_arity`: LEB-style `var_u16` (1 byte for $<128$, 2 bytes up to $32767$)
- `cell_count`: `var_u16`
- `cells[cell_count]`:
  - `id`, `rows`, `cols` (`var_u16` each)
  - `scale`, `bias` (compact lossless float encoding)
  - `weights`: `rows * cols` raw `u8` bytes
- `binding_count`: `var_u16`
- `bindings[binding_count]`: prefix bytecode stream
- `output`: prefix bytecode stream

Compact lossless float tags (verified against `f64::to_bits()` prior to emission):
- `0xC0..=0xFF`: inline integer `0..=63` (1 byte total)
- `0x80..=0xBF`: inline SSA register `r0..r63` (1 byte total)
- `0x01 <i8>`: exact signed integer `-128..=127` (2 bytes)
- `0x02 <i16 LE> <u8 exp>`: exact decimal fixed-point $m \cdot 10^{-e}$ (4 bytes)
- `0x03 <i32 LE> <u8 exp>`: exact decimal fixed-point $m \cdot 10^{-e}$ (6 bytes)
- `0x04 <f64 LE>`: raw IEEE-754 `f64` fallback (9 bytes)
