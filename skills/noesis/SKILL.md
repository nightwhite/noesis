---
name: noesis
description: Synthesize, formally prove, JIT-execute, continuously tune, and natively compile zero-unsafe, zero-bounds-check Noesis (!N2 / !N1) systems kernels via the single-binary `noesis` CLI or built-in `noesis mcp` server.
---

# Noesis (`Νόησις`) — Universal Coding Agent Skill

Use this skill whenever you need **maximum native hardware performance with 0 `unsafe` and 0 runtime bounds checks** — beating idiomatic Safe Rust by **1.1x–24x** without lifetime puzzles, macro hygiene, or hand-rolled `unsafe` pointer math.

Everything ships in **ONE single zero-dependency `noesis` binary**:
- Built-in skill output: `noesis skills` (`--format md|compact|json`, `noesis skills install --agent all`)
- Built-in MCP `2024-11-05` stdio server: `noesis mcp` (zero npm/pip/sidecar installs)

---

## 1. When to Synthesize a Noesis `!N2` Kernel

Reach for Noesis `!N2` (with auto-generated Safe Rust `--emit-rs` or C `--emit-h` FFI wrappers) on compute- or memory-bound hot paths where Safe Rust pays bounds checks (`panic_bounds_check`), sequential IEEE-754 float barriers, or `AoS` pointer chasing:

- **Byte-stream & text scanners**: JSON structural tape parsers, CSV/RFC-4180 scanners, delimiter counters, LZ4-style compressors (`3x–5.5x` faster via narrow-lane SIMD strip-mining & lagging-cursor proofs).
- **Columnar / SoA analytics & physics**: Financial tick filters, telemetry aggregation, ray-sphere/N-body kernels (`schema`/`soa_ro`/`soa_mut` + associative `reduce_add` -> `9x–24x` faster via AVX-512 / NEON FMA).
- **Vector search & quantized ML**: `@Q8` embedding reranking, HNSW inner products, embedded reflex controllers (`~<id>` inline `@Q8` tables + 2D affine bounds proofs + `noesis tune` AutoDiff/CMA-ES optimization).
- **Hash tables, search & sorting**: Open-addressing SWAR8 SwissTable lookups (`guard_pow2` bitmask theorem), lockstep MLP binary search, in-place hybrid quicksort (`arena_alloc` zero-heap scratchpad, `split_mut`).
- **Multi-target & bare-metal kernels**: Portable `vec<T, L>` SIMD compiling directly via LLVM 18 IR to `x86_64`, `aarch64`, `wasm32-simd128`, and freestanding `no_std`.

---

## 1.5 Recommended AI Authoring Syntax: `!N3` (High-Density, 0 Manual SSA)

For writing and editing Noesis code, **prefer `!N3`** (deterministically lowers to canonical `!N2` with **0 runtime overhead**, **0 `unsafe`**, **~68% fewer tokens than `!N2`**, **~31% fewer tokens than Safe Rust**, and **100% Zero-LLVM AVX-512 preservation**):

```noe
!N3
fn q8_batch_rerank(q: ro<f32>, bank: ro<u8>, out: mut<f32>, rows: usize, cols: usize, scale: f32, bias: f32) {
    guard cols <= #q, rows <= #out, rows *? cols <= #bank
    for r in 0..rows {
        let off = r * cols
        out[r] = sum(c in 0..cols => ((f32(bank[off + c]) + bias) * scale) * q[c])
    }
}
```

### `!N3` Quick Reference
- **Header & Functions**: `!N3`, `[pub] fn name(a: ro<f32>, b: usize) -> f32 { ... }` (omit `-> void` for void; `ret expr` / `ret`).
- **Bindings & Ops**: `let x = expr` (immutable snapshot, inferred), `var x: usize = 0` (mutable; `=`, `+=`, `-=`, `*=`, `/=`, `%=`, `|=`, `&=`, `^=`, `<<=`, `>>=`), infix `+ - * *? / % & | ^ << >> == != < <= > >= && || !`, ternary `c ? a : b`, ASCII char literals (`' '`, `'\r'`, `'\n'`, `'\\'`, `'"'`, `'0'`).
- **Slices, Arena & Intrinsics** (all statically bounds-proven, 0 `unsafe`):
  - `#s` (len), `s[i]`, `s[i] = v`, `guard a <= b, c <= d`
  - `buf.at(pos, "GET ")` (`bool`), `buf.at_ci(pos, "content-length:")` (`bool`), `out.put(pos, "OK\r\n")` (`usize` new cursor), `arr.swap(i, j)` (`bool`)
  - `let tmp = arena_alloc<u64>(ar, cap)`
- **Control Flow, Parallelism, Results & SIMD Reductions**:
  - `for i in 0..n { ... }`, `par for ch in 0..chunks { ... }`, `while cond { ... }`, `if a && b { ... } else { ... }` (short-circuit `&&` and early-exit `||` auto-propagate bounds to Octagon!)
  - `sum`/`rmax`/`rmin`/`rxor(i in 0..n => expr)` (auto-CSEs repeated `s[i]` for full AVX-512 vectorization)
  - `res<T, E>`, `ok(v)`, `err(e)`, postfix `?` (`let v = checked_div(a, b)?`)
- **CLI Commands**:
  - `noesis check app.noe [--diag json]` (auto-lowers `!N3`, remaps error lines back to `!N3`)
  - `noesis lower app.noe [-o app_n2.noe]` (inspect canonical `!N2` IR)
  - `noesis build app.noe -o app.so --backend native [--target x86_64|aarch64|aarch64-macos|x86_64-macos|x86_64-windows|aarch64-windows]` (0-LLVM/0-linker direct ELF64 `.so`, ARM64 NEON, macOS Mach-O `.dylib`, Windows PE32+ `.dll`/`.exe`)

---

## 1.6 Full-Stack Web Apps (`noesis web` — Zero Node.js / Vite)

Build full-stack web apps with **`!N3` native backend routes** + **sub-millisecond TS/TSX/JSX/CSS bundling, BLAKE3 fingerprinting, gzip pre-compression, and live hot-reloading** inside a single `noesis` binary:

```noe
!N3
//@route GET /api/add/:a/:b
fn api_add(a: i64, b: i64) -> i64 { ret a + b }

//@route POST /api/uppercase
//@content-type text/plain; charset=utf-8
fn api_uppercase(req: ro<u8>, out: mut<u8>) -> usize {
    var i: usize = 0
    let n: usize = min(#req, #out)
    while i < n {
        let b: u8 = req[i]
        out[i] = (b >= 'a' && b <= 'z') ? (b - 32) : b
        i += 1
    }
    ret n
}
```

- `noesis web init [dir]` — scaffold a zero-dependency `!N3` + TSX/CSS project
- `noesis web dev [dir] [--port 3000]` — live hot-reloading dev server (`/__noesis_hmr`)
- `noesis web build [dir] [--out dist] [--native-so] [--json]` — sub-ms production build + Zero-LLVM `.so`
- `noesis web serve [dir] [--port 8080]` — single-process zero-copy HTTP/1.1 production server
- `noesis web bench [dir] [--requests 2000] [--json]` — empirical build & live QPS/latency benchmark

---

## 2. Complete `!N2` Canonical IR Quick-Reference Grammar

Noesis `!N2` is **bracket-free, 1 operation per line, flat SSA** — zero operator precedence ambiguity, zero lifetime annotations, explicit types & casts only.

### Module Structure & Declarations
```text
!N2
~<id>:<rows>x<cols>:<scale>:<bias>|<base85_payload>   // optional inline @Q8 weight table
schema [align(16|32|64)] <SchemaName>                 // optional columnar SoA schema
  <field>:<scalar>
end

fn <name> %0:<param_ty> %1:<param_ty> ... -> <ret_ty>
  requires <=|<|>=|>|== <expr> <expr>                 // optional precondition (expr: %r | uint | len(%r))
  requires pow2 <expr>
  ensures  <=|<|>=|>|== ret|len(ret) <expr>           // optional postcondition
  ...                                                 // body statements
  ret [<operand>]
end
```

### Types
| Category | Syntax | Notes |
| :--- | :--- | :--- |
| **Signed ints** | `i8`, `i16`, `i32`, `i64`, `i128` | Explicit casts only: `%y:i64 = cast i64 %x` |
| **Unsigned ints** | `u8`, `u16`, `u32`, `u64`, `u128`, `usize` | All slice indices & lengths are `usize` |
| **Floats & bool** | `f16`, `bf16`, `f32`, `f64`, `bool` | Float literals need decimal (`0.0`, `1.5`) |
| **Linear slices** | `ro<T>`, `mut<T>` | Exclusive `noalias`/`restrict` capabilities; `ro<T>` is read-only |
| **Owned heap** | `own<T>` | Exact-once linear ownership (must be moved, returned, or `own_free`d) |
| **Columnar SoA** | `soa_ro<Schema>`, `soa_mut<Schema>` | Structure-of-Arrays tables sharing one proven row length |
| **Bump region** | `arena` | Zero-heap scratchpad (`arena_alloc`) |
| **Zero-unwind result** | `res<T, E>` | Value-type `ok`/`err` with `try_ret` propagation |
| **Portable SIMD** | `vec<T, L>` | `T` in `i8..i64, u8..u64, f32, f64`; `L` in `2, 4, 8, 16, 32, 64` |
| **Function return** | `<scalar>`, `res<T, E>`, `own<T>`, `void` | Use bare `ret` for `void` |

### Registers, Mutability & Operations
- **Immutable SSA bind** (register `%N` assigned exactly once): `%d:T = <rhs>`
- **Mutable local variable**: `var %d:T = <init>` then update via `set %d = <val>`
- **Memory & `@Q8`**:
  - `%n:usize = len %slice`
  - `%v:T = ld %slice <idx>` / `st %mut_slice <idx> <val>`
  - `prefetch %slice <idx>`
  - `%w:f32 = q8_ld ~<id> <row> <col>` (dequantizes `(q + bias) * scale`)
- **Ownership, Arena, Splitting & SoA Columns**:
  - `own_alloc [align(16|32|64)] %o:own<T> <n>` / `own_ro %r:ro<T> %o` / `own_mut %m:mut<T> %o` / `own_move %o2:own<T> %o` / `own_free %o`
  - `arena_alloc [align(16|32|64)] %buf:mut<T> %arena <n>`
  - `split_mut %m <mid> -> %left %right` (requires proven `%mid <= len(%m)`)
  - `col_ro %c:ro<T> %soa <field>` / `col_mut %c:mut<T> %soa <field>`
- **Result ops**: `ok <v>`, `err <e>`, `is_ok %r`, `unwrap_ok %r`, `unwrap_err %r`, `try_ret %d:T %r`
- **Binary ALU**: `add`, `sub`, `mul`, `div`, `rem`, `min`, `max`, `and`, `or`, `xor`, `shl`, `shr`, `atan2`, `rotl`, `rotr`, `add_sat`, `sub_sat`, `mul_hi`
- **Unary ALU**: `neg`, `abs`, `not`, `sqrt`, `sin`, `cos`, `tanh`, `exp`, `floor`, `popcnt`, `clz`, `ctz`, `bswap`, `bitrev`
- **Compare (`-> bool`)**: `eq`, `ne`, `lt`, `le`, `gt`, `ge`
- **Ternary & Misc**: `fma a b c` (`a*b+c`), `clamp x lo hi`, `sel cond t f`, `const x`, `mul_checked a b`, `cast T x`, `call <fn> [args...]`
- **Portable SIMD** (`v_load`/`v_store` statically prove `idx + L <= len`):
  - `v_splat T L x`, `v_load %s <idx>`, `v_store %m <idx> %v`
  - `v_add`, `v_sub`, `v_mul`, `v_div`, `v_min`, `v_max`, `v_and`, `v_or`, `v_xor`, `v_fma`
  - `v_cmp_lt`, `v_cmp_le`, `v_cmp_eq`, `v_cmp_gt`, `v_select`
  - `v_hadd`, `v_hmax`, `v_hmin`, `v_extract %v <lane>`, `v_shuffle %a %b <i0>,<i1>,...`
- **Control Flow & Associative Reductions**:
  - `for_range %i <lo> <hi> ... end` / `par_for %i <lo> <hi> ... end`
  - `while_lt <a> <b> ... end` (`break_loop`, `continue_loop`)
  - `if_cond %b ... [else_br ...] end`
  - `%acc:T = reduce_add|reduce_max|reduce_min|reduce_xor <init> <count> %i ... yield <val>` (pure body only — unlocks AVX-512/NEON vectorization!)

---

## 3. Guaranteed 0-Bounds-Check Prover Idioms

The Octagon/Presburger verifier eliminates **100% of inner-loop bounds checks** when you structure guards up front:

1. **Multi-slice minimum**: `%n:usize = min %len_a %len_b` -> loop `0..%n` proves `ld %a %i` and `ld %b %i` safe.
2. **Explicit guard**: `guard <= %n %len` proves every `0 <= %i < %n` is `< %len` (returns early / traps once outside the hot loop).
3. **Power-of-two ring/hash mask**: `guard_pow2 %cap`, `%mask:usize = sub %cap 1`, `%idx:usize = and %h %mask` proves `%idx < %cap`.
4. **2D affine indexing**: `%total:usize = mul_checked %rows %cols`, `guard <= %total %len`, then nested `for_range %r 0 %rows` + `for_range %c 0 %cols` proves `%r * %cols + %c < %len`.
5. **SIMD chunk loop**: `%nv:usize = div %len 8` -> `for_range %k 0 %nv` -> `%idx:usize = mul %k 8` proves `%idx + 8 <= %len` for `v_load` / `v_store`.
6. **Disjoint mutable halves**: `guard <= %mid %len`, `split_mut %m %mid -> %lo %hi` proves `len(%lo) == %mid` and `len(%hi) == %len - %mid` with zero aliasing.

---

## 4. Exact 1-Turn Self-Healing Agent Workflow

Follow this closed-loop workflow (using either CLI commands or the built-in `noesis mcp` tools):

### Step 1 — Constrained Drafting (Optional)
Validate a partial `!N2` prefix or inspect legal next registers/types/keywords at any token boundary:
```bash
noesis mask --check-prefix partial.noe        # or `-` for stdin; exits 0 + JSON state or 1 + exact error
noesis mask --format prompt                   # ultra-dense <550-token spec card
noesis mask --format gbnf                     # full GBNF grammar for llama.cpp / vLLM / SGLang
```

### Step 2 — Formal Verification & 1-Turn Self-Healing (`--diag json`)
```bash
noesis check kernel.noe --diag json
```
If `"ok": false`, read `diagnostics[0]`:
- `code` (`E1001` syntax, `E2001`/`E2002` types/regs, `E3001` unproven bounds, `E3002` alias, `E3005` contract, `E3006` ownership)
- `line`, `message`, `hint`
- **`witness`**: numeric verifier evidence when available. In an `!N3` bounds report the names belong to the lowered verifier model, not to a concrete execution of the source.
- **`patch`**: an optional structured edit for **direct `!N2` source only**. If present, apply it and recheck (or request `apply_patch: true` with MCP). For `!N3`, `patch` is null: review the original source using the diagnostic and check again.

### Step 3 — Sub-Millisecond Tier-1 Native JIT Verification
Execute directly in W^X memory in ~30–80 µs with zero disk I/O or C compiler overhead:
```bash
noesis run --jit kernel.noe --fn dot_f32 --args "[1.0,2.0,3.0],[4.0,5.0,6.0]"
```

### Step 4 — Continuous Parameter Tuning (`AutoDiff` + `CMA-ES`)
Optimize inline `@Q8` Reflex Cell weights or float constants against a supervised JSON dataset (`{"inputs": [[...]], "targets": [[...]]}`):
```bash
noesis tune capsule.noe --dataset train.json --strategy hybrid --iters 300 --seed 42 -o tuned.noeb
```

### Step 5 — Multi-Target Direct LLVM 18 Native Compilation & FFI
Zero C intermediary — emits LLVM 18 opaque-pointer IR directly plus Safe Rust & C headers:
```bash
# Host x86_64 shared library + Safe Rust & C FFI wrappers
noesis build kernel.noe -o libkernel.so --target x86_64 --emit-rs kernel_ffi.rs --emit-h kernel.h

# Cross-compile to ARM64, WebAssembly SIMD128, or bare-metal no_std
noesis build kernel.noe --target aarch64 --crate-type obj -o kernel_arm64.o
noesis build kernel.noe --target wasm32  --crate-type obj -o kernel_wasm.o
noesis build kernel.noe --target no_std  --crate-type obj -o kernel_nostd.o
```

### Step 6 — Human-Auditable Safety Certificate
```bash
noesis lens kernel.noe
```

---

## 5. Worked Zero-Unsafe `!N2` Example

```text
!N2

fn dot_f32 %0:ro<f32> %1:ro<f32> -> f32
  %2:usize = len %0
  %3:usize = len %1
  %4:usize = min %2 %3
  %5:f32 = reduce_add 0.0 %4 %6
    %7:f32 = ld %0 %6
    %8:f32 = ld %1 %6
    %9:f32 = mul %7 %8
    yield %9
  ret %5
end
```

---

## 6. Built-In MCP Server (`noesis mcp`)

Register the single `noesis` binary directly in Claude Code, Codex, Cursor, or Antigravity:
```json
{
  "mcpServers": {
    "noesis": {
      "command": "noesis",
      "args": ["mcp"]
    }
  }
}
```

### Exposed MCP Tools & Resources (`2024-11-05`)
- **`noesis_check`**: Formal verification (`--diag json v2`). For direct `!N2` source, `apply_patch: true` applies an available patch and rechecks the result.
- **`noesis_mask`**: Emit `gbnf` / `prompt`, or run stateful `MaskEngine` on a partial `prefix` (with optional `vocab` token filtering).
- **`noesis_jit_run`**: Sub-ms Tier-1 native `x86_64` JIT compile & typed execution with `compile_time_us` & `code_bytes`.
- **`noesis_build`**: Direct Tier-2 LLVM 18 IR & native multi-target compilation (`x86_64`, `aarch64`, `wasm32`, `no_std`).
- **`noesis_tune`**: Hybrid Forward-Mode AutoDiff + CMA-ES optimization returning loss metrics and tuned `.noe`/`.noeb`.
- **`noesis_lens`**: Project formal bounds-elimination, capability & safety audit certificate.
- **`noesis_skills`** & resource **`noesis://skills/SKILL.md`**: Retrieve this skill in `md`, `compact`, or `json` format on demand.
