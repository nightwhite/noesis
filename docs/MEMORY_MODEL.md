# Noesis (`Νόησις`) Formal Memory Model, Atomic Semantics & Undefined Behavior Specification

**Status**: Normative Specification (`v1.0` Freeze)  
**Scope**: Unified Noesis Intermediate Representation (`NIR`), `!N2` General Systems Dialect, `!N1` Reflex Capsule Dialect, Parallel/Atomic Extensions (`E3007`), and the Isolated `!N2 trusted` Platform Abstraction Layer (`E3008`).  
**Reference Implementation**: Miri-Grade Dynamic UB-Sanitizer Oracle ([`src/ub_oracle/`](../src/ub_oracle/mod.rs)), Compile-Time Prover ([`src/sys/prover.rs`](../src/sys/prover.rs)), Parallel Verifier ([`src/parallel/verify.rs`](../src/parallel/verify.rs)), and Direct LLVM 18 Backend ([`src/nir/llvm/emit.rs`](../src/nir/llvm/emit.rs)).

---

## Table of Contents

1. [Design Principles & Constitutional Guarantees](#1-design-principles--constitutional-guarantees)
2. [The Noesis Abstract Machine State](#2-the-noesis-abstract-machine-state)
3. [Byte-Level Initialization, Representation & Padding Semantics](#3-byte-level-initialization-representation--padding-semantics)
4. [Strict Provenance & Capability Model](#4-strict-provenance--capability-model)
5. [Linear Capability Aliasing Law & Borrow Stack Semantics](#5-linear-capability-aliasing-law--borrow-stack-semantics)
6. [Exact-Once `own<T>` Linear Lifecycle](#6-exact-once-ownt-linear-lifecycle)
7. [Arena Sub-Region Allocation, `split_mut` Disjointness & Alignment Invariants](#7-arena-sub-region-allocation-split_mut-disjointness--alignment-invariants)
8. [Explicit Atomic Memory Orderings & Vector-Clock Data-Race Freedom (`E3007`)](#8-explicit-atomic-memory-orderings--vector-clock-data-race-freedom-e3007)
9. [Deterministic Total Arithmetic, Bitwise, Floating-Point & SIMD Semantics](#9-deterministic-total-arithmetic-bitwise-floating-point--simd-semantics)
10. [Exhaustive Undefined Behavior Catalogue & Zero-UB Soundness Theorem](#10-exhaustive-undefined-behavior-catalogue--zero-ub-soundness-theorem)
11. [The Isolated `!N2 trusted` PAL Boundary (`E3008`)](#11-the-isolated-n2-trusted-pal-boundary-e3008)
12. [Correspondence Between Static Prover (`E3001`–`E3008`), UB Oracle, and Native Backends](#12-correspondence-between-static-prover-e3001e3008-ub-oracle-and-native-backends)

---

## 1. Design Principles & Constitutional Guarantees

Noesis is governed by a strict **Zero-UB Safe Dialect Contract**:

1. **Zero `unsafe` in Application Code**: Standard `!N2` and `!N1` modules contain no raw pointers, no integer-to-pointer casts, no unverified type punning, and no `unsafe` escape hatches. Hardware/FFI primitives are strictly confined to manifest-audited `!N2 trusted [ffi|mmio|asm]` PAL modules (`E3008`).
2. **Proof-Carrying Memory Safety Without Runtime Bounds Checks**: Every slice access (`ld`, `st`, `v_load`, `v_store`) and `@Q8` table access (`q8_ld`) is mathematically proven in-bounds at compile time (`E3001`). Eliminating runtime bounds checks is sound **if and only if** the static prover's symbolic invariants imply the Abstract Machine's byte-range validity preconditions on every dynamic execution.
3. **Rust-Caliber Aliasing Without Lifetime Syntax**: Noesis achieves LLVM `noalias` / `readonly` optimization power without lifetime parameters (`'a`) by combining **linear capability types** (`ro<T>`, `mut<T>`, `own<T>`, `soa_ro<S>`, `soa_mut<S>`, `arena`), **lexically scoped borrow/split stacks**, and **strict provenance**.
4. **Total, Deterministic Scalar & SIMD Semantics**: Arithmetic overflow, division/remainder by zero, signed `INT_MIN / -1`, overshifts, `clz(0)`/`ctz(0)`, and negative `sqrt` are **total, deterministic operations** — never Undefined Behavior.
5. **Executable Formal Semantics**: Every rule in this specification is executable and dynamically enforced byte-for-byte by the Miri-grade `NIR` UB-Sanitizer Oracle (`noesis::ub_oracle::UbOracle`). Any discrepancy between a backend (Tier-1 `x86_64` JIT, Tier-2 Direct LLVM 18, or C11 codegen) and the Abstract Machine defined herein is a compiler bug.

---

## 2. The Noesis Abstract Machine State

A running Noesis program executes on the **Noesis Abstract Machine** whose global state is a 5-tuple:

$$\mathcal{M} = (\mathcal{H}, \mathcal{P}, \mathcal{B}, \mathcal{V}, \mathcal{A})$$

where:

| Component | Formal Domain | Role |
| :--- | :--- | :--- |
| **Heap & Allocation Store $\mathcal{H}$** | $\text{AllocId} \rightharpoonup \text{Allocation}$ | Tracks every live and freed memory object (caller slices, arenas, SoA columns, `own<T>` heap buffers, `@Q8` `.rodata` tables) with byte-level shadow state. |
| **Provenance Table $\mathcal{P}$** | $\text{TagId} \rightharpoonup \text{TagRecord}$ | Maps every unforgeable capability provenance token to its `(alloc_id, base, len, required_align, perm)` record and parent/child lineage. |
| **Borrow & Split Stack $\mathcal{B}$** | $\text{AllocId} \to \text{Stack}(\text{TagId})$ | Stacked-Borrows-inspired per-allocation stack enforcing read-only sharing, exclusive mutable aliasing, and `split_mut` parent suspension. |
| **Vector-Clock Concurrency State $\mathcal{V}$** | $(\text{ThreadId} \to \text{VC},\; \text{AllocId} \times \mathbb{N} \to \text{ByteRaceMeta},\; \text{VC}_{\text{SC}})$ | Tracks per-thread vector clocks, per-byte last-write/read epochs, and the global `seq_cst` synchronization clock. |
| **Atomic Cell Store $\mathcal{A}$** | $\text{AtomicId} \rightharpoonup \text{AtomicLocation}$ | Models `atomic<u32>` and `atomic<u64>` cells with modification order, release-sequence clocks, and `relaxed`/`acq_rel`/`seq_cst` synchronization. |

### 2.1 Allocation Structure

Each allocation $a \in \text{dom}(\mathcal{H})$ is a record:

$$\mathcal{H}(a) = \langle \text{id} = a,\; \text{kind},\; \text{base\_addr} \in \mathbb{N}_{>0},\; \text{align} \in \{2^k\},\; \text{live} \in \mathbb{B},\; \text{must\_be\_freed} \in \mathbb{B},\; \text{bytes} : [0..\text{size}) \to \text{InitState} \rangle$$

- **Allocation Kind**: $\text{kind} \in \{\text{CallerRo}, \text{CallerMut}, \text{CallerArena}, \text{CallerSoa}, \text{OwnedHeap}, \text{ReflexRodata}\}$.
- **Disjoint Virtual Address Space**: Distinct live allocations $a_1 \neq a_2$ occupy strictly disjoint synthetic virtual address intervals:
  $$[\text{base\_addr}(a_1),\; \text{base\_addr}(a_1) + \text{size}(a_1)) \cap [\text{base\_addr}(a_2),\; \text{base\_addr}(a_2) + \text{size}(a_2)) = \emptyset$$
- **Monotonic Allocation Identifiers**: `AllocId`s are strictly monotonic and **never recycled** after `own_free`. Freed allocations remain tombstoned in $\mathcal{H}$ with `live = false` so every subsequent access or double-free deterministically detects `UseAfterFree` or `DoubleFree`.

### 2.2 Frame & Local State

Each active function invocation frame $F_d$ at call depth $d \in \mathbb{N}$ holds:
- An immutable SSA value map $\rho : \text{ValueId} \rightharpoonup \text{RtVal}$ (strictly single-assignment within a basic block activation).
- Mutable typed local stack slots $\sigma : \text{SlotId} \rightharpoonup \text{RtVal}$ (uninitialized until first `SlotStore`; reading an unwritten slot is `UninitializedRead`).
- Frame-local arena bump cursors $\kappa : \text{ValueId} \rightharpoonup \mathbb{N}$ (each `arena` parameter starts at cursor `0`).
- Frame-local wraparound-safe overflow flags (`noovf_flags`) for `usize` constant-offset additions (`add %base K`).
- An active structured loop-scope stack $\Lambda$ synchronized with `NirFunction::loop_hints`.

---

## 3. Byte-Level Initialization, Representation & Padding Semantics

### 3.1 The Shadow Byte Lattice

Every byte in every allocation carries an exact shadow initialization state:

$$\text{InitState} ::= \texttt{Uninit} \mid \texttt{Init}(b) \quad (b \in \{0, \dots, 255\})$$

Ordered by the flat information lattice $\texttt{Uninit} \sqsubseteq \texttt{Init}(b)$.

**Axiom 3.1 (No Uninitialized Byte Observation)**:
Reading any scalar `T` (via `ld`) or vector `vec<T, L>` (via `v_load`) whose byte footprint $[o, o + w)$ contains even a single byte with state `Uninit` is immediate **Undefined Behavior (`UbKind::UninitializedRead`)**.

**Axiom 3.2 (Initialization on Write)**:
A valid `st` or `v_store` covering $[o, o + w)$ transitions every byte $k \in [o, o + w)$ to `Init(b_k)` using little-endian two's-complement / IEEE-754 representation.

### 3.2 Canonical Type Layouts & Validity Invariants

All in-memory scalar layouts match System V AMD64 / AArch64 C-ABI (little-endian):

| Noesis Type | Byte Size | Natural Align | Bit-Level Validity Invariant |
| :--- | :---: | :---: | :--- |
| `i8`, `u8` | 1 | 1 | Any `Init(b)` ($b \in [0, 255]$) |
| `bool` | 1 | 1 | **Strictly `Init(0x00)` (`false`) or `Init(0x01)` (`true`)**; any other byte $b \notin \{0, 1\}$ triggers **`UbKind::InvalidBool`** |
| `i16`, `u16` | 2 | 2 | Any 2 `Init` bytes (two's complement LE) |
| `f16` | 2 | 2 | Any 2 `Init` bytes (IEEE-754 binary16 bit pattern) |
| `bf16` | 2 | 2 | Any 2 `Init` bytes (BFloat16 upper 16 bits of IEEE-754 binary32) |
| `i32`, `u32`, `f32` | 4 | 4 | Any 4 `Init` bytes |
| `i64`, `u64`, `usize`, `f64` | 8 | 8 | Any 8 `Init` bytes (`usize` is 64-bit on `x86_64`/`aarch64`, 32-bit on `wasm32`) |
| `i128`, `u128` | 16 | 16 | Any 16 `Init` bytes |
| `vec<T, L>` | $L \cdot \text{sizeof}(T)$ | $\text{alignof}(T)$ (load/store) | $L$ contiguous valid `Init` elements of type `T`; $L \in \{2, 4, 8, 16, 32, 64\}$ |
| `res<T, E>` | `align_up(off_err + sizeof(E), max(alignof(T), alignof(E)))` | `max(alignof(T), alignof(E))` | `#[repr(C)] { is_ok: bool, ok: T, err: E }`; padding bytes between fields are `Uninit` and never observed |

### 3.3 Fresh Allocation Initialization & Padding Rules

1. **Arena Allocations (`arena_alloc`)**:
   - Freshly carved arena sub-slices **always start completely `InitState::Uninit`**. Neither the Tier-1 JIT, Tier-2 LLVM IR, nor C11 backend zeroes bump-allocated arena regions.
   - Any alignment gap bytes skipped between the previous arena cursor and `align_up(base + cursor, eff_align)` remain strictly `Uninit` and unreachable by any minted slice provenance.
   - When a callee finishes executing with a sub-arena slice, its temporary scratch suffix is revoked and scrubbed back to `Uninit` upon return.
2. **Heap Allocations (`own_alloc`)**:
   - **Normative Abstract Machine Contract (Strict Mode)**: Fresh `own_alloc` bytes begin as `InitState::Uninit` in the Abstract Machine specification and in `UbOracle`'s default strict audit mode; programs MUST write elements before reading them so that correctness never silently depends on zero-fill.
   - **Defense-in-Depth Native Hardening**: Native backends (`codegen.rs`, `jit/runtime.rs`, `nir/llvm/emit.rs`) allocate `own<T>` via `calloc` / `@__noesis_alloc_aligned_zeroed` as a security hardening belt-and-suspenders layer (preventing cross-allocation information disclosure in production binaries). `UbOracle` exposes `UbOracleConfig::zero_init_own_alloc = true` to match the hardened runtime mode when explicitly auditing zero-fill code.
3. **Caller-Supplied Buffers & Padding**:
   - Safe Rust/C callers passing `&[T]` / `&mut [T]` provide initialized elements (`Init(b)`).
   - `repr(C)` struct padding (inside `!N2 trusted [ffi]`) and `res<T, E>` inter-field padding bytes are `Uninit`; reading padding bytes across FFI is UB.

---

## 4. Strict Provenance & Capability Model

Noesis adopts a **Strict Provenance** model: memory addresses are **never** bare integers. Every slice, SoA table, arena, and owned buffer at runtime is paired with an unforgeable provenance tag:

$$\text{ProvenanceTag} = \langle \text{tag\_id} : \text{TagId},\; \text{alloc\_id} : \text{AllocId},\; \text{base} : \mathbb{N},\; \text{len} : \mathbb{N},\; \text{required\_align} : \mathbb{N},\; \text{perm} : \text{Perm} \rangle$$

where permissions range over the 5-state permission alphabet:

$$\text{Perm} ::= \texttt{ReadOnly} \mid \texttt{ReadWrite} \mid \texttt{Owned} \mid \texttt{Freed} \mid \texttt{SplitParent}$$

### 4.1 Provenance Axioms

- **Axiom 4.1 (Unforgeability)**: Safe `!N2` contains no integer-to-pointer (`inttoptr`) operation. Every valid `TagId` originates exclusively from (a) a caller capability argument, (b) `own_alloc`, (c) `arena_alloc`, or (d) a monotonic derivation (`split_mut`, `own_ro`, `own_mut`, `own_move`, `col_ro`, `col_mut`, or call-boundary reborrow).
- **Axiom 4.2 (Spatial Monotonicity)**: Whenever child tag $t'$ is derived from parent tag $t$:
  $$\text{alloc\_id}(t') = \text{alloc\_id}(t) \;\land\; [\text{base}(t'),\; \text{base}(t') + \text{len}(t')) \subseteq [\text{base}(t),\; \text{base}(t) + \text{len}(t))$$
  No operation may ever widen a capability beyond its parent's byte bounds.
- **Axiom 4.3 (Permission Monotonicity)**: A `ReadOnly` tag can NEVER derive a `ReadWrite`, `Owned`, or `SplitParent` tag. Attempting `st`, `v_store`, `split_mut`, or `col_mut` on a `ReadOnly` capability is immediate **`UbKind::ReadOnlyWrite`**.
- **Axiom 4.4 (Strict Bounds Checking)**: An access of width $w > 0$ bytes at element index $i$ on tag $t$ with element byte size $s$ is spatially in-bounds iff:
  $$i \cdot s \text{ does not overflow } \mathbb{N}_{64} \;\land\; i \cdot s + w \le \text{len}(t)$$
  For scalar `ld`/`st`, $w = s$; for SIMD `v_load`/`v_store` of `vec<T, L>`, $w = L \cdot s$ (equivalently $i + L \le \text{elem\_len}(t)$ without overflow). Any violation is immediate **`UbKind::OutOfBounds`**.
- **Axiom 4.5 (Non-Faulting Prefetch)**: `prefetch %slice %idx` is a pure architectural cache hint that omits LLVM `inbounds` and performs no memory load or store. It requires `%slice` to carry a live, non-revoked provenance tag (detecting `UseAfterFree` / `AliasingViolation`), while permitting arbitrary index lookahead past `len(%slice)` with zero UB.

---

## 5. Linear Capability Aliasing Law & Borrow Stack Semantics

To guarantee memory safety and sound compiler optimizations without human lifetime annotations, Noesis governs all memory capabilities by a **Stacked-Borrows-inspired Borrow & Split Discipline**.

### 5.1 Active Borrow Stack Rules

Every allocation $a \in \text{dom}(\mathcal{H})$ maintains a stack/tree of active provenance tags. Each `TagRecord` carries `revoked: bool`, `parent: Option<TagId>`, `children: Vec<TagId>`, `frame_depth`, and `loop_depth`:

1. **Shared Immutable Reads (`ro<T>`, `own_ro`, `col_ro`)**:
   - Multiple `ReadOnly` tags over overlapping byte ranges of the same live allocation MAY coexist simultaneously.
   - Deriving `own_ro` from a live `own<T>` (or `col_ro` from a `soa_mut<S>` column) pops and **revokes** any active `ReadWrite` (`own_mut` / `col_mut`) borrow on that same allocation/column while leaving prior `ReadOnly` tags intact.
2. **Exclusive Mutable Access (`mut<T>`, `own_mut`, `col_mut`)**:
   - Deriving `own_mut` from a live `own<T>` (or `col_mut` from a `soa_mut<S>` column) pops and **revokes ALL** previously active sibling borrows (`ReadOnly` and `ReadWrite`) on that allocation/column before pushing the new exclusive `ReadWrite` tag.
   - Accessing any byte through a revoked tag is immediate **`UbKind::AliasingViolation`**.
3. **Columnar SoA Independence (`soa_ro<S>`, `soa_mut<S>`)**:
   - Each column field $f \in \text{fields}(S)$ of a Struct-of-Arrays table occupies an independent `AllocId`.
   - Consequently, `col_mut %tbl field_a` and `col_mut %tbl field_b` (for $a \neq b$) are disjoint allocations and MAY be mutated simultaneously without aliasing, while conflicting `col_mut`+`col_mut` or `col_mut`+`col_ro` on the *same* field $f$ conflict on the same `AllocId` borrow stack (`E3002` / `UbKind::AliasingViolation`).
4. **Call-Boundary Disjointness (`noalias` Precondition)**:
   - At every function call `call callee(a_0, ..., a_{k-1})`, let $\text{Caps}(a_i)$ be the set of `(alloc_id, [base, base + len), is_writable)` ranges reachable from argument $a_i$.
   - For every pair $i \neq j$ and every $(id_1, R_1, w_1) \in \text{Caps}(a_i)$, $(id_2, R_2, w_2) \in \text{Caps}(a_j)$:
     $$(id_1 = id_2 \;\land\; R_1 \cap R_2 \neq \emptyset \;\land\; (w_1 \lor w_2)) \implies \textbf{UB }(\texttt{UbKind::AliasingViolation})$$
   - For each valid capability argument, the Abstract Machine pushes a fresh callee reborrow tag at `frame_depth + 1`. Upon callee return, all tags at `frame_depth + 1` are popped, restoring the caller's tags cleanly.

### 5.2 Theorem: Soundness of LLVM `noalias` and `readonly` Without Lifetime Syntax

**Theorem 5.1 (Soundness of `noalias` Emission)**.  
*Let `f` be any `!N2` function verified by the static prover (`E3002`, `E3004`, `E3006`). Emitting LLVM IR parameter attributes:*
- *`ptr noalias readonly` for every `ro<T>` slice pointer and every `soa_ro<S>` column pointer,*
- *`ptr noalias` for every `mut<T>` slice pointer, every `soa_mut<S>` column pointer, and every `arena` pointer,*
- *`ptr noalias sret(...)` for indirect `res<T, E>` / `own<T>` return buffers,*

*is 100% sound under LLVM 18's `noalias` and `readonly` operational semantics, despite the complete absence of lifetime syntax in `!N2`.*

**Proof Sketch**.
1. **Entry Disjointness**: By the FFI / caller contract (enforced across all internal calls by `E3002` and dynamically verified by `UbOracle::check_call_noalias`), no writable parameter (`mut<T>`, `soa_mut<S>`, `arena`) overlaps any other parameter's byte range on entry to `f`.
2. **No Escape / No Global Mutable Aliasing**: Safe `!N2` has no global mutable variables, no pointer-storing slices (slices hold only scalar `T` values, never references), and no reference-returning functions (functions return values `T`, `vec<T, L>`, `res<T, E>`, or freshly owned heap handles `own<T>`). Thus no borrowed slice can outlive the call frame of `f` or escape into another argument's memory!
3. **Intraprocedural Disjointness**: Within `f`, every derived mutable slice comes from either:
   - `split_mut`, which suspends the parent (`SplitParent`) and partitions its byte range into two strictly disjoint intervals $[0, m) \cap [m, n) = \emptyset$;
   - `arena_alloc`, which monotonically advances the frame-local bump cursor so every allocation occupies a strictly disjoint suffix $[a_k, b_k)$ where $b_k \le a_{k+1}$;
   - `col_mut`, where distinct fields occupy distinct column buffers; or
   - `own_mut`, which operates on a freshly allocated disjoint heap `AllocId` and revokes any sibling borrows.
4. **Immutability Preservation**: `E3004` forbids every write (`st`, `v_store`, `col_mut`, `split_mut`) through any tag descended from `ro<T>` or `soa_ro<S>`, and entry disjointness guarantees no `mut<T>` / `soa_mut<S>` parameter aliases it during `f`'s dynamic extent. Hence no byte reachable from a `ro<T>` / `soa_ro<S>` parameter is modified during `f`, validating LLVM `readonly` and `noalias` simultaneously. $\blacksquare$

---

## 6. Exact-Once `own<T>` Linear Lifecycle

Heap-allocated buffers `own<T>` obey strict **linear (exact-once) resource semantics** (`E3006`).

### 6.1 Linear State Machine

Every `own<T>` allocation transitions strictly through the following states:

$$\texttt{Unallocated} \xrightarrow{\texttt{own\_alloc}} \texttt{Owned (Live)} \begin{cases} \xrightarrow{\texttt{own\_ro / own\_mut}} \texttt{Borrowed} \xrightarrow{\text{scope/revoke}} \texttt{Owned (Live)} \\ \xrightarrow{\texttt{own\_move}} \texttt{Moved (Source Dead,\; Dest Live)} \\ \xrightarrow{\texttt{call callee(\%own)}} \texttt{Transferred to Callee} \\ \xrightarrow{\texttt{ret \%own}} \texttt{Returned to Caller} \\ \xrightarrow{\texttt{own\_free}} \texttt{Freed (Tombstoned)} \end{cases}$$

### 6.2 Linearity Axioms

- **Axiom 6.1 (Use-After-Free / Use-After-Move)**: Any operation (`ld`, `st`, `v_load`, `v_store`, `own_ro`, `own_mut`, `own_move`, `len`, `call`) referencing an `own<T>` handle (or any `own_ro`/`own_mut`/`split_mut` slice derived from it) after `own_free` or `own_move` is immediate **`UbKind::UseAfterFree`**.
- **Axiom 6.2 (Double-Free Prohibition)**: Executing `own_free %o` when `%o` has already been freed or moved is immediate **`UbKind::DoubleFree`**.
- **Axiom 6.3 (Zero-Leak Conservation)**: Upon normal or early-guard exit from the root function, every `OwnedHeap` allocation created during execution MUST either be freed (`live == false`) or explicitly returned as the function's `own<T>` return value. If `allocs_live_at_exit > 0` for unreturned `own<T>` allocations, the Abstract Machine reports **`UbKind::MemoryLeak`**.
- **Axiom 6.4 (Borrow Revocation on Move/Free)**: Executing `own_move` or `own_free` immediately revokes all outstanding `own_ro` / `own_mut` borrows (and any `split_mut` descendants thereof) rooted at that owner.
- **Axiom 6.5 (Early-Exit Guard Cleanup)**: When a runtime `guard <=`, `guard_pow2`, `mul_checked`, or `arena_alloc` OOM triggers an early default return, all currently live frame-local `own<T>` allocations are deterministically freed prior to return (`emit_cleanup_live_owns` in `src/nir/llvm/emit.rs`), maintaining `allocs_live_at_exit == 0` on every control path.

---

## 7. Arena Sub-Region Allocation, `split_mut` Disjointness & Alignment Invariants

### 7.1 `arena` Bump Allocation Semantics

An `arena` capability models a linear scratch region `(alloc_id, base, byte_len)` paired with a frame-local monotonic byte cursor `cursor` initialized to `0`.

Given `arena_alloc [align(N)] %dst:mut<T> %arena count`:
1. Effective alignment is $A = N$ if `align(N)` is specified ($N \in \{16, 32, 64\}$), else the default cache-line alignment $A = 64$.
2. If `count == 0`, alignment padding is `0`, `aoff = cursor`, `aend = cursor`, and `%dst` is a valid zero-length `mut<T>` slice.
3. Otherwise (`count > 0`):
   - Compute absolute current address $\text{addr} = \text{base\_addr}(a) + \text{base}(\text{arena}) + \text{cursor}$.
   - Compute minimal alignment padding $\text{pad} = (A - (\text{addr} \bmod A)) \bmod A$.
   - Compute `aoff = cursor + pad`, `bytes = count * sizeof(T)`, `aend = aoff + bytes` using **overflow-checked** unsigned arithmetic.
   - If any arithmetic overflows OR `aend > byte_len`: the arena allocation fails safely and triggers an immediate **safe default return** (zero / void / default `err(0)`), never returning an out-of-bounds or overlapping pointer!
   - Otherwise: advance `cursor := aend`, leave all `bytes` in `[aoff, aend)` marked **`InitState::Uninit`**, and mint a fresh `ReadWrite` tag with `base = arena.base + aoff`, `len = bytes`, `required_align = A`.
4. **Sub-Arena Call Partitioning**: When passing `%arena` to a callee, the callee receives a sub-arena capability spanning `[arena.base + cursor, arena.base + byte_len)` with its own fresh local cursor `0`. All callee allocations are therefore strictly disjoint from every prior caller allocation. Upon callee return, callee scratch tags are revoked and their bytes reset to `Uninit`.

### 7.2 `split_mut` Disjoint Partitioning & Scope Restoration

Given `split_mut %src mid -> %left %right` on a live `mut<T>` tag $t$ covering element length $n = \text{len}(t) / \text{sizeof}(T)$:
1. If $t$ is `ReadOnly` $\implies$ **`UbKind::ReadOnlyWrite`**.
2. If $t$ is `Freed` $\implies$ **`UbKind::UseAfterFree`**.
3. If $t$ is revoked or already `SplitParent` $\implies$ **`UbKind::AliasingViolation`**.
4. Compute clamped midpoint $m = \min(\text{mid}, n)$ (total, zero-UB clamping matching `codegen.rs` & `nir/llvm/emit.rs`).
5. Transition $t.\text{perm} := \texttt{SplitParent}$ (suspending parent `%src`).
6. Mint two strictly disjoint child `ReadWrite` tags:
   - $t_L$: `base = t.base`, `len = m * sizeof(T)`
   - $t_R$: `base = t.base + m * sizeof(T)`, `len = (n - m) * sizeof(T)`
7. **Parent Suspension Invariant**: Any load, store, `split_mut`, or call passing `%src` while $t.\text{perm} = \texttt{SplitParent}$ is immediate **`UbKind::AliasingViolation`**.
8. **Lexical Scope Restoration**: When a structured loop body (`for_range` / `while_lt`) iterates or exits, or when a callee frame returns, all child tags created strictly inside that inner scope are popped/revoked and their outer parent tag transitions cleanly from `SplitParent` back to `ReadWrite`.

### 7.3 Alignment Invariants

- **Natural Scalar Alignment**: Every scalar `ld`/`st` of type `T` at byte offset $o$ requires:
  $$(\text{base\_addr}(a) + \text{base}(t) + o) \equiv 0 \pmod{\text{alignof}(T)}$$
- **SIMD Vector Load/Store Alignment**: `v_load`/`v_store` of `vec<T, L>` uses **element alignment** $\text{alignof}(T)$ (matching `memcpy` / LLVM `load <L x T>, ptr, align alignof(T)`), unless the slice carries an explicit `align(16|32|64)` contract.
- **Explicit Cache-Line / SIMD Alignment (`align(16|32|64)`)**: Any slice, `schema align(N)`, `arena_alloc align(N)`, or `own_alloc align(N)` with explicit alignment requirement $N \in \{16, 32, 64\}$ requires:
  $$(\text{base\_addr}(a) + \text{base}(t)) \equiv 0 \pmod{N}$$
  whenever $\text{len}(t) > 0$. Violating either natural or explicit alignment is immediate **`UbKind::MisalignedAccess`**.

---

## 8. Explicit Atomic Memory Orderings & Vector-Clock Data-Race Freedom (`E3007`)

Noesis provides structured concurrency (`par_for`, `par_reduce`, `par_join`) and explicit-ordering atomic cells (`atomic<u32>`, `atomic<u64>`) verified statically by [`src/parallel/verify.rs`](../src/parallel/verify.rs) (`E3007`) and lowered via [`src/parallel/atomic.rs`](../src/parallel/atomic.rs).

### 8.1 Three-Tier Memory Ordering Specification

Noesis exposes three canonical memory orderings (`MemOrder`), mapping cleanly and unambiguously onto the C11/C++20/Rust/LLVM memory model:

| Noesis `MemOrder` | Atomic Load | Atomic Store | Atomic RMW (`fetch_*`, CAS Success) | CAS Failure | Inter-Thread Synchronization |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`relaxed`** | `Relaxed` | `Relaxed` | `Relaxed` | `Relaxed` | Atomicity & per-location coherence only; **creates NO happens-before edges** |
| **`acq_rel`** | `Acquire` | `Release` | `AcqRel` | `Acquire` | Release stores/RMWs **synchronize-with** Acquire loads/RMWs observing the stored value (or its release sequence) |
| **`seq_cst`** | `SeqCst` | `SeqCst` | `SeqCst` | `SeqCst` | All `acq_rel` guarantees PLUS participation in a single global total order $S$ across all `seq_cst` operations |

### 8.2 Formal Happens-Before Relation ($\xrightarrow{hb}$)

Let $\mathcal{E}$ be the set of all memory and synchronization events executed across threads $t \in \text{ThreadId}$:

1. **Sequenced-Before ($\xrightarrow{sb}$)**: Within a single thread $t$, program order defines a strict total order $e_1 \xrightarrow{sb} e_2$.
2. **Fork / Join Synchronization ($\xrightarrow{fj}$)**:
   - Forking parallel workers (`par_for`, `par_reduce`, `par_join`) establishes $e_{\text{fork}} \xrightarrow{fj} e_{\text{entry}}(t_i)$ for every worker thread $t_i$.
   - Joining parallel workers establishes $e_{\text{exit}}(t_i) \xrightarrow{fj} e_{\text{join}}$ for every worker thread $t_i$.
3. **Modification Order ($\xrightarrow{mo}$)**: Every atomic location $\ell \in \mathcal{A}$ has a strict total coherence order $\xrightarrow{mo_\ell}$ over all atomic writes/RMWs to $\ell$, consistent with reads-from ($\xrightarrow{rf}$) and $\xrightarrow{hb}$ (CoRR, CoWR, CoRW, CoWW coherence axioms).
4. **Release Sequence & Synchronizes-With ($\xrightarrow{sw}$)**:
   - A **release sequence** headed by a release-ordered write/RMW $w$ (order $\in \{\texttt{acq\_rel}, \texttt{seq\_cst}\}$) on atomic $\ell$ is the maximal contiguous subsequence of $\xrightarrow{mo_\ell}$ starting at $w$ consisting solely of atomic RMW operations (even `relaxed` RMWs preserve the release head, matching C++20/Rust!).
   - An acquire-ordered load or RMW $r$ (order $\in \{\texttt{acq\_rel}, \texttt{seq\_cst}\}$) that reads-from any write $w'$ in the release sequence headed by $w$ establishes a **synchronizes-with edge**: $w \xrightarrow{sw} r$.
5. **Sequential Consistency Total Order ($S$)**: All `seq_cst` operations across all atomic locations form a single strict total order $S$ consistent with $\xrightarrow{hb}$ and every $\xrightarrow{mo_\ell}$.
6. **Happens-Before ($\xrightarrow{hb}$)**:
   $$\xrightarrow{hb} \;=\; (\xrightarrow{sb} \cup \xrightarrow{fj} \cup \xrightarrow{sw})^+$$

### 8.3 Vector-Clock Operational Semantics & Data-Race Definition

In the Abstract Machine and Miri-grade `UbOracle`, happens-before is tracked exactly via **Vector Clocks** $C : \text{ThreadId} \to \mathbb{N}$:
- Ordering: $C_1 \sqsubseteq C_2 \iff \forall t,\; C_1[t] \le C_2[t]$.
- Join: $(C_1 \sqcup C_2)[t] = \max(C_1[t], C_2[t])$.
- Thread $t$ owns clock $C_t$, ticking $C_t[t] \leftarrow C_t[t] + 1$ on every synchronization/access step.
- Each byte $b$ of every shared allocation tracks its last non-atomic writer epoch $(t_w, c_w)$ and active non-atomic reader epochs $R_b = \{(t_r, c_r)\}$:
  - **Non-atomic Read** by thread $t$:
    $$\text{If } \exists (t_w, c_w) : t_w \neq t \land C_t[t_w] < c_w \implies \textbf{UB }(\texttt{UbKind::DataRace})$$
  - **Non-atomic Write** by thread $t$:
    $$\text{If } \big(\exists (t_w, c_w) : t_w \neq t \land C_t[t_w] < c_w\big) \lor \big(\exists (t_r, c_r) \in R_b : t_r \neq t \land C_t[t_r] < c_r\big) \implies \textbf{UB }(\texttt{UbKind::DataRace})$$
- **Atomic Release/Acquire Transitions**:
  - `atomic_store(ell, v, AcqRel)`: tick $C_t$; publish `ell.release_clock = Some(C_t)`.
  - `atomic_store(ell, v, Relaxed)`: tick $C_t$; clear `ell.release_clock = None` (non-RMW store breaks prior release sequence).
  - `atomic_load(ell, AcqRel)`: tick $C_t$; if `ell.release_clock == Some(R)`, join $C_t \leftarrow C_t \sqcup R$.
  - `atomic_load(ell, Relaxed)`: tick $C_t$; **no clock join**.
  - `atomic_rmw(ell, op, v, order)`: tick $C_t$; on Acquire/SeqCst join `ell.release_clock`; on Release/SeqCst set `ell.release_clock = Some(C_t)` (on Relaxed RMW, preserve existing `ell.release_clock` per C++20 release-sequence rule!).
  - `SeqCst` ops additionally synchronize with the global total-order clock $\text{VC}_{\text{SC}}$ ($C_t \leftarrow C_t \sqcup \text{VC}_{\text{SC}};\; \text{VC}_{\text{SC}} \leftarrow \text{VC}_{\text{SC}} \sqcup C_t$).

### 8.4 Theorem: Static Data-Race Freedom (`E3007`)

**Theorem 8.1 (DRF-SC for Verified Parallel `!N2`)**.  
*Every parallel `!N2` module accepted by [`verify_parallel_module`](../src/parallel/verify.rs) (`E3007`) is guaranteed Data-Race Free across all thread interleavings.*

**Proof Sketch**.
Inside `par_for`: writes to any `mut<T>` require a statically proven injective function of the loop induction variable `%i` with no overlapping neighbor reads/writes across iterations; outer `var` writes and unpartitioned `mut<T>` calls are rejected (`E3007`). Inside `par_join`: every `mut<T>` accessed in arm $A$ must be provenance-disjoint (via distinct parameters or `split_mut` sibling branches) from every `mut<T>` or `ro<T>` accessed in arm $B$. Inside `par_reduce`: no outer `mut<T>` may be written. Shared state across threads is restricted to immutable `ro<T>` (R/R never conflicts) or `atomic<u32>`/`atomic<u64>` (atomic accesses are race-free by definition). Therefore no two threads can ever issue conflicting unordered non-atomic accesses to the same byte. $\blacksquare$

---

## 9. Deterministic Total Arithmetic, Bitwise, Floating-Point & SIMD Semantics

Unlike C/C++ (where signed integer overflow, shift-by-width, division-by-zero, and `clz(0)` are UB), **every arithmetic, bitwise, comparison, cast, and math operation in Noesis is total and UB-free**:

### 9.1 Integer & Bitwise Total Semantics (`i8..i128`, `u8..u128`, `usize`)

| Operation | Normative Semantics | UB? |
| :--- | :--- | :---: |
| `add`, `sub`, `mul`, `neg` | Two's-complement modular wrapping arithmetic ($\bmod 2^W$); LLVM IR omits `nsw`/`nuw` | **Never** |
| `div a b` | If `b == 0` $\to$ `0`; if signed and `a == T::MIN && b == -1` $\to$ `T::MIN`; else truncated quotient | **Never** |
| `rem a b` | If `b == 0` $\to$ `0`; if signed and `a == T::MIN && b == -1` $\to$ `0`; else truncated remainder | **Never** |
| `shl a b`, `shr a b` | Shift count masked by `(W - 1)`: `a << (b & (W - 1))`; `shr` is arithmetic (`ashr`) for signed, logical (`lshr`) for unsigned | **Never** |
| `rotl a b`, `rotr a b` | Bitwise circular rotation modulo bit-width $W$ (`@llvm.fshl` / `@llvm.fshr`) | **Never** |
| `add_sat`, `sub_sat` | Signed/unsigned saturating addition and subtraction clamped to `[T::MIN, T::MAX]` | **Never** |
| `mul_hi a b` | Exact upper $W$ bits of full $2W$-bit signed/unsigned product | **Never** |
| `abs a` | `a.wrapping_abs()` (`abs(T::MIN) == T::MIN`, emitted as `@llvm.abs(a, i1 false)`) | **Never** |
| `clz a`, `ctz a` | Count leading/trailing zeros on source width $W$; **`clz(0) == W` and `ctz(0) == W`** (`i1 false` poison flag disabled!) | **Never** |
| `popcnt`, `bswap`, `bitrev` | Exact total population count, byte swap, and bit reversal | **Never** |
| `mul_checked a b` | Unsigned overflow-checked `usize` multiply; triggers safe default return on overflow | **Never** |
| `add %base K` (`usize`, $K \ge 1$) | Carries wraparound-safe `noovf` guard flag (`result >= base`) checked by `guard <=` and `<`/`<=`/`>`/`>=` | **Never** |

### 9.2 Floating-Point Semantics (`f16`, `bf16`, `f32`, `f64`)

- `f32` and `f64` follow IEEE-754-2008 binary32 / binary64 semantics.
- `f16` (IEEE-754 binary16) and `bf16` (BFloat16) promote to `f32`, perform the IEEE-754 operation, and round-to-nearest-even back to exact 16-bit bit patterns (`f32_to_f16_bits` / `f32_to_bf16_bits`).
- `sqrt x` clamps negative inputs to `0.0` before square root (`sqrt(max(x, 0.0))`), avoiding domain NaNs on negative zero/epsilon values.
- `min`/`max`/`clamp` use deterministic ordered compare-and-select (`a < b ? a : b`, `a > b ? a : b`).
- **Scoped Fast-Math**: LLVM `reassoc contract` flags are emitted **exclusively** inside explicit associative `reduce_*` loops (`NirLoopKind::Reduce`), never leaking into surrounding IEEE-754 code.
- **Float-to-Int `cast`**: In the Abstract Machine and UB Oracle, out-of-range / NaN float-to-integer casts saturate deterministically (matching Rust `as` saturating conversion semantics).

### 9.3 Portable Fixed-Width SIMD (`vec<T, L>`)

- Supported lane widths: $L \in \{2, 4, 8, 16, 32, 64\}$ over lane types $T \in \{\texttt{i8}, \texttt{i16}, \texttt{i32}, \texttt{i64}, \texttt{u8}, \texttt{u16}, \texttt{u32}, \texttt{u64}, \texttt{f32}, \texttt{f64}\}$.
- `v_div` applies lane-wise total division (`0` on divide-by-zero; `T::MIN` on signed `T::MIN / -1`), matching scalar `div`.
- `v_cmp_*` yields a signed integer mask vector of matching element bit-width (`-1` = all-1s per true lane, `0` per false lane).
- `v_select` chooses lane-wise `mask[k] != 0 ? on_true[k] : on_false[k]`.
- `v_load` / `v_store` require `index + L <= len` (else `UbKind::OutOfBounds`).
- `v_extract` requires `lane < L` and `v_shuffle` requires `indices.len() == L` with every `indices[k] < 2 * L` (statically checked by the prover; dynamically caught as `UbKind::OutOfBounds` on corrupted NIR).

### 9.4 `!N1` Reflex Capsule Total Semantics

In `!N1` capsules (`NirFunction::total_arith == true`):
- Every floating-point result passes through `sanitize_f64` (mapping `NaN`, `+inf`, `-inf` to `0.0`).
- `div`/`rem` by `0.0` yields `0.0`; `sqrt(x)` computes `max(x, 0.0).sqrt()`; `exp(x)` clamps `x` to `[-80.0, 80.0]`; `pow(a, b)` yields `0.0` for negative base with fractional exponent; `L` and `X` wrap indices via Euclidean modulo `rem_euclid`.
- Every `!N1` capsule has a statically proven finite fuel upper bound (`Module::static_fuel_bound()`), guaranteeing termination and **zero UB**.

---

## 10. Exhaustive Undefined Behavior Catalogue & Zero-UB Soundness Theorem

### 10.1 Exhaustive Enumeration of All Undefined Behavior Classes

A Noesis execution has **Undefined Behavior** if and only if it raises one of the following ten exact `UbKind` events in the Abstract Machine:

| # | `UbKind` | Trigger Condition in Abstract Machine | Static Prevention in Safe `!N2` |
| :-: | :--- | :--- | :--- |
| 1 | `OutOfBounds` | `ld`/`st` with `idx >= len`, `v_load`/`v_store` with `idx + L > len`, `q8_ld` with `row >= rows \|\| col >= cols`, or `v_extract`/`v_shuffle` lane OOB | Discharged by Octagon/Presburger Bounds Prover (`E3001`) + runtime `guard <=`/`guard_pow2`/`mul_checked` |
| 2 | `UninitializedRead` | Reading any byte with `InitState::Uninit` (e.g. unwritten `arena_alloc` / `own_alloc` byte or unwritten local slot) | Explicit initialization discipline; verified dynamically by `UbOracle` |
| 3 | `UseAfterFree` | Accessing, borrowing, moving, or querying an `own<T>` (or its derived borrow) after `own_free` or `own_move` | Linear `own<T>` ownership verifier (`E3006`) |
| 4 | `DoubleFree` | Executing `own_free` on an already-freed or already-moved `own<T>` | Linear `own<T>` ownership verifier (`E3006`) |
| 5 | `MemoryLeak` | Exiting root execution with any non-returned `own<T>` allocation still live (`allocs_live_at_exit > 0`) | Linear exact-once consumption + early-exit cleanup (`E3006`) |
| 6 | `AliasingViolation` | Overlapping capabilities where at least one is writable (aliased call arguments, revoked borrow access, or accessing a suspended `SplitParent` after `split_mut`) | Linear capability alias verifier (`E3002`) + scoped `split_mut` consumption |
| 7 | `ReadOnlyWrite` | Writing (`st`, `v_store`) or mutably projecting (`split_mut`, `col_mut`) through a `ReadOnly` provenance tag (`ro<T>`, `soa_ro<S>`, `.rodata`) | Immutability verifier (`E3004`) |
| 8 | `MisalignedAccess` | Accessing an address violating natural scalar alignment `alignof(T)` or explicit `align(16\|32\|64)` requirement | Allocator alignment guarantees (`arena_alloc`, `own_alloc`, `schema align(N)`) + FFI preconditions |
| 9 | `InvalidBool` | Loading a `bool` element whose underlying memory byte is neither `0x00` nor `0x01` | Safe `!N2` stores only `0x00`/`0x01`; FFI callers must pass valid `bool` slices |
| 10 | `DataRace` | Two concurrent non-atomic accesses to the same byte (at least one write) unordered by happens-before $\xrightarrow{hb}$ | Parallel Data-Race Freedom Verifier (`E3007`) |

> **Normative Completeness Clause**: No behavior outside Table 10.1 is Undefined Behavior in Noesis. Any behavior not listed above is deterministically defined by Sections 2–9.

### 10.2 Soundness Theorem (Zero-UB Safe `!N2`)

**Theorem 10.1 (Zero-UB Execution of Verified Safe `!N2`)**.  
*Let $M$ be any safe `!N2` module (i.e., passing `enforce_app_iron_law` with 0 `trusted` sites, `verify_sys_module` with 0 `E3001`–`E3006` errors, and `verify_parallel_module` with 0 `E3007` errors). For any call to a function $f \in M$ supplied with well-formed caller capabilities (valid non-aliasing ranges, initialized input bytes, valid `bool` bytes, and aligned buffers matching $f$'s parameter types and schemas) where all freshly `arena_alloc`/`own_alloc` bytes are written before read, every dynamic execution of $f$ on the Noesis Abstract Machine produces **strictly zero UB events** ($\texttt{ub\_events} = \emptyset$) and **zero leaked heap allocations** ($\texttt{allocs\_live\_at\_exit} = 0$).*

---

## 11. The Isolated `!N2 trusted` PAL Boundary (`E3008`)

Because real systems software (OS kernels, device drivers, custom allocators, GPU/C library interop) occasionally requires direct hardware or foreign-C interaction, Noesis isolates all potentially UB-capable operations behind an explicit, auditable **Platform Abstraction Layer (`!N2 trusted [...]`)** enforced by [`src/sys/frontend/trusted.rs`](../src/sys/frontend/trusted.rs) with diagnostic code **`E3008`**.

### 11.1 The 0-`trusted` Iron Law

- Under the default compiler policy (`TrustedPolicy::ForbidAll`), **zero** `!N2 trusted` modules are permitted in application crates.
- Any occurrence of hardware/FFI syntax (`extern "C"`, `extern_call`, `repr(C)`, `volatile_ld`, `volatile_st`, `asm`, `ptr<T>`, `const_ptr<T>`, `cb<...>`, `cb_call`, `fn_ptr`, `ptr_ld`, `ptr_st`, `ptr_field_get`, `ptr_field_set`) in a normal `!N2` module is immediately rejected with `E3008`.
- Compiling a `!N2 trusted [cap1, cap2]` module in a workspace requires explicit manifest authorization (`TrustedManifestPolicy`) pinning:
  1. The exact module name,
  2. The exact **BLAKE3-256 cryptographic digest** of the source file, and
  3. The minimal subset of granted capabilities $\subseteq \{\texttt{ffi}, \texttt{mmio}, \texttt{asm}\}$.

### 11.2 Exact UB Boundaries Inside `!N2 trusted`

Each granted capability exposes a narrowly scoped set of **Proof Obligations** that the human/AI PAL auditor MUST discharge:

1. **Capability `[ffi]`** (`extern "C"`, `extern_call`, `repr(C)`, `ptr<T>`, `const_ptr<T>`, `cb<...>`, `cb_call`, `fn_ptr`):
   - **ABI Layout Obligation**: Foreign C definitions MUST match the compiler-verified `repr(C)` layout (`_Static_assert` verified for `x86_64` and `aarch64`).
   - **Pointer Validity & Provenance Obligation**: Raw `ptr<T>` / `const_ptr<T>` dereferences MUST target live, aligned, in-bounds, initialized memory without violating caller `noalias` invariants on any safe `!N2` slice currently in scope.
   - **Foreign Callee Obligation**: External C functions invoked via `extern_call` or `cb_call` MUST NOT unwind across the `nounwind` C-ABI boundary, MUST respect `ro<T>` immutability, MUST initialize every byte of any buffer later returned as initialized to safe `!N2`, and MUST NOT write invalid non-`{0, 1}` bytes into `bool` storage.
2. **Capability `[mmio]`** (`volatile_ld`, `volatile_st`):
   - Lowers to C11 `*(volatile T *)` / LLVM `load volatile` / `store volatile` so `-O3` cannot elide, coalesce, or reorder register I/O.
   - **Hardware Mapping Obligation**: The target address + constant byte offset MUST map to a valid, properly aligned memory-mapped device register of exact width `T` (`u8`/`u16`/`u32`/`u64`/`i32`/`i64`), and MUST NOT alias normal RAM buffers managed by safe `!N2` capabilities.
3. **Capability `[asm]`** (structured inline `asm`):
   - Lowers to GCC/Clang extended `__asm__ volatile(...)` with compiler-checked operand indices, constraints, and clobber lists.
   - **Register & Memory Clobber Obligation**: Every modified CPU register, condition flag, and memory side effect MUST be accurately declared in the operand/clobber list, and the assembly block MUST preserve ABI callee-saved registers, stack alignment, and the Abstract Machine's provenance/aliasing invariants before returning control.

> **Soundness Containment Invariant**: If every audited `!N2 trusted` PAL module discharges the three obligations above at its FFI boundary, then the whole-program Zero-UB Soundness Theorem (Theorem 10.1) composes soundly across the entire application.

---

## 12. Correspondence Between Static Prover (`E3001`–`E3008`), UB Oracle, and Native Backends

| Verification Layer | Mechanism | What It Proves / Catches |
| :--- | :--- | :--- |
| **Static Prover** (`src/sys/prover.rs`) | Relational $\mathbb{Z}$-Octagon abstract domain, 2D affine proofs, Hoare contracts, linear capability & `own<T>` checker | Compile-time rejection of `E3001`–`E3006` for **all** inputs (0 runtime overhead) |
| **Parallel Verifier** (`src/parallel/verify.rs`) | Injective `par_for` index analysis, `par_join` split-tree disjointness, atomic ordering type-checking | Compile-time rejection of `E3007` data races for **all** thread schedules |
| **Trusted Boundary Gate** (`src/sys/frontend/trusted.rs`) | Iron Law scanner + BLAKE3-256 manifest allowlist + capability scoping | Compile-time confinement of all FFI/MMIO/ASM UB surface (`E3008`) |
| **Miri-Grade UB-Sanitizer Oracle** (`src/ub_oracle/`) | Direct `NIR` execution with per-byte `InitState`, `ProvenanceTag`, Stacked-Borrows borrow/split stack, alignment checks, and Vector-Clock race detection | Independent dynamic ground-truth verification of **all 10 `UbKind` classes** on real inputs and adversarial unverified `NIR` |
| **Native Backends** (`src/jit/`, `src/nir/llvm/`, `src/sys/codegen.rs`) | Tier-1 pure-Rust `x86_64` JIT, Tier-2 Direct LLVM 18 IR (`noalias`, `readonly`, `nounwind`, 0-BC), C11 codegen | Bit-exact numerical refinement of the Abstract Machine semantics |
