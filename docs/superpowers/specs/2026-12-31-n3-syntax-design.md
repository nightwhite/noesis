# Noesis `!N3` High-Density AI Surface Syntax — Design Specification

**Date:** 2026-12-31  
**Issue:** `nightwhite/noesis#88` (`[M9/PR-2]`)  
**Status:** Approved (backed by 12-scenario × 3-language empirical blind benchmark on `gemini-4-hydrogen-high`)

---

## 1. Intent & Why

Writing canonical `!N2` directly forces AI agents to manually number every SSA register (`%0..%400`), flatten compound expressions into 3-address lines, and renumber hundreds of registers when editing the middle of a function. In our 12-scenario blind benchmark on `gemini-4-hydrogen-high`:

- `!N2` required **14,383 tokens / 1,889 lines / 202 s** (11/12 Pass@1; **5,632 tokens** on the 3 maintenance tasks).
- Safe Rust required **6,622 tokens / 919 lines / 103 s** (12/12 Pass@1).
- `!N3` required **4,544 tokens / 601 lines / 105 s** (**12/12 Pass@1**, **-68.4% tokens vs `!N2`**, **-80.8% tokens on maintenance**, **-31.4% tokens vs Safe Rust**, and **0% AVX-512 performance regression** — `20.7 us` vs Rust `577 us` on 1 MiB JSON scan).

`!N3` solves AI authoring speed and token cost by serving as the **default AI-facing high-density surface syntax**, while compiling deterministically with zero runtime overhead into canonical `!N2` IR — preserving 100% of Noesis's `0 unsafe` Octagon formal bounds proving and Zero-LLVM native `x86_64`/AVX-512 codegen.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Zero manual SSA numbering:** Free short identifiers, nested infix expressions, local type inference, compound assignments (`+=`, `-=`, `*=`, `/=`, `%=`, `|=`, `&=`, `^=`, `<<=`, `>>=`), and implicit literal type adaptation.
2. **100% deterministic lowering to canonical `!N2`:** Pure Rust, zero external Cargo dependencies (`src/sys/frontend/n3.rs`), preserving `0 unsafe`, `0 trusted`, and full Octagon bounds proving.
3. **Zero AVX-512 performance regression:** `sum/rmax/rmin/rxor(i in 0..n => expr)` lowers directly to `!N2` `reduce_*` with automatic reduce-body slice-load CSE and literal-cast folding so Zero-LLVM `opt_regalloc::classify_reduce_loop` hits AVX-512 100% of the time.
4. **Prover-friendly control-flow lowering (discovered via 12-scenario stress test):**
   - Short-circuit `if a && b { ... }` lowers to nested `if_cond` so Octagon gains every conjunction fact simultaneously.
   - Early-exit `if a || b { break/ret/continue }` splits into sequential `if_cond` guards so Octagon learns every negated disjunct fact after the guard.
   - `let x = mut_var` emits a snapshot copy instead of aliasing the mutable `var` register.
5. **High-density zero-cost built-in slice/byte intrinsics:**
   - ASCII char literals (`' '`, `'\r'`, `'\n'`, `'\t'`, `'\"'`, `'\\'`, `'0'`, `'9'`, etc.).
   - `buf.at(pos, "GET ")` — compile-time guarded exact ASCII match (`bool`).
   - `buf.at_ci(pos, "content-length:")` — compile-time guarded ASCII case-insensitive match (`bool`).
   - `out.put(pos, "HTTP/1.1 200 OK\r\n")` — compile-time guarded byte-string write returning new cursor (`usize`, unchanged if OOB).
   - `arr.swap(i, j)` — compile-time guarded in-place slice element swap (closes the last token gap vs Rust on sorting/partitioning).
6. **Full systems feature parity:** `guard`, `*?` (`mul_checked`), `#s` (`len`), `s[i]`, `s[i] = v`, `arena_alloc<T>(ar, n)`, `par for`, `res<T, E>` / `ok(...)` / `err(...)` / postfix `?` (`try_ret`), multi-function modules & `use` imports.
7. **Full CLI & AI toolchain wiring:**
   - Auto-detect `!N3` in `noesis check`, `noesis build` (`--backend native|llvm|c`), `noesis run --jit`, `noesis nir`, `noesis lens`, `noesis test`, `noesis bench`, and MCP tools.
   - Add `noesis lower <file.noe> [-o <out.noe>]`.
   - Maintain a `line_map` (`!N2` line -> `!N3` source line) so error diagnostics report exact `!N3` line numbers.
   - Update `noesis skills` to teach `!N3` as the primary AI authoring language with `!N2` as the canonical IR.

### Non-Goals
- Replacing or deprecating `!N2` (all existing `!N2` files, `selfhost/noesisc/`, and `selfhost/native_x64/` remain 100% untouched and backward compatible).
- Adding external Cargo dependencies.
- Implementing `!N3` inside `selfhost/native_x64/` in this milestone (handled in host frontend before passing canonical `!N2` to `selfhost/native_x64/`).

### Anti-Goals
- S-expression / cryptic single-letter sigil compression (`!N3-ultra`), which empirically increased BPE token counts and caused `gemini-4-hydrogen-high` to abandon SIMD reductions (`134x` slower).
- Any runtime bounds-check insertion or `unsafe` escape hatch.

---

## 3. Approaches Considered

1. **Approach A (`!N3` High-Density Infix Sweet-Spot — SELECTED):** Rust/ML-familiar infix syntax without manual `%N` numbering, plus compile-time byte/slice intrinsics (`at`, `at_ci`, `put`, `swap`), short-circuit `&&`, early-exit `||`, and reduce-body CSE. Won 12/12 Pass@1 with lowest token count (4,544 vs 14,383 `!N2` and 6,622 Rust) and full `20.7 us` AVX-512 throughput.
2. **Approach B (`!N3-ultra` Prefix S-Expression — REJECTED):** Higher BPE token count (516 vs 513 on Round 1; 1,420 vs 1,230 on Round 2) and caused the model to avoid SIMD reductions (`2,533 us` vs `18.9 us`).
3. **Approach C (Stay on `!N2` with macros — REJECTED):** Still requires manual SSA numbering and explodes to 4,821 tokens on incremental edits (`S10`).

---

## 4. Architecture & Module Boundaries

- **New module:** `src/sys/frontend/n3.rs` — self-contained zero-dependency lexer, recursive-descent parser with precedence climbing, local type inferrer, and canonical `!N2` emitter with 1:1 `line_map`.
- **Frontend integration:** `src/sys/frontend/mod.rs` — export `n3` APIs and auto-lower `!N3` inputs (including multi-file `use` modules via `modules::resolve_modules_with_cfg`).
- **CLI integration:** `src/main.rs` — transparent `!N3` detection across `check`, `build`, `run`, `nir`, `lens`, `test`, `bench`; new `lower` subcommand; line-number remapping on diagnostics.
- **MCP & Skills integration:** `src/mcp/skills.rs` and `src/mcp/tools.rs` — teach `!N3` first in `SKILL.md` and accept `!N3` transparently in MCP tools.
- **Verification suite:** `tests/n3_frontend.rs` — full TDD unit + end-to-end tests covering all 12 real-world scenarios (`S1`–`S12`), `arr.swap`, error line remapping, multi-file `!N3` modules, CLI `noesis lower` / `noesis check` / `noesis build --backend native`, and AVX-512 Zero-LLVM execution parity.

---

## 5. Global Constraints

- **Zero external Cargo dependencies** (`Cargo.toml` unchanged).
- **5-target clean build** (`RUSTFLAGS="-D warnings"` on Linux x86_64/aarch64, macOS x86_64/aarch64, Windows x86_64 MSVC).
- **Zero regressions** across all existing test suites (`zero_llvm_native`, `jit_backend`, `jit_x86_64`, `selfhost_bootstrap`, `launch_kit`, etc.).
- **Documentation hygiene:** Do not put internal roadmap/PR-count progress into `README.md` or `README.zh-CN.md`.
