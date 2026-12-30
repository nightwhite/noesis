# Noesis (`Νόησις`) RFC Governance, Edition Stability & Security Policy

This document defines how substantial changes to the Noesis language, formal verifier, unified `NIR` / `.noeb` binary format, standard libraries (`noesis::core`, `noesis::std`), AI toolchain (`noesis skills`, `noesis mcp`, `noesis mask`, `--diag json`), and package ecosystem are proposed, evaluated, stabilized, and maintained from **`v1.0`** onward.

---

## 1. Constitutional Design Principles (Mandatory RFC Gate)

Every Noesis RFC is evaluated against the project's three ordered constitutional premises:

1. **Zero-Shot AI Fluency First**: Every syntactic or semantic addition must remain unambiguous to Transformer models across all frontier LLM families (no implicit coercions, no operator-precedence puzzles, no hidden lifetime elision, no macro hygiene pitfalls, and full compatibility with incremental `MaskEngine` constrained decoding and `--diag json v2` counterexample witnesses).
2. **Maximum Cross-Domain Systems Generality**: Features should compose cleanly across general systems domains (parsers, databases, compression, network servers, vector/ML engines, cryptography, and bare-metal `no_std` robotics) rather than introducing narrow domain-specific hacks.
3. **Provable Memory & Bounds Safety Without Human Syntax Tax**: Application code maintains **0 `unsafe`**, **0 `trusted`**, and **0 runtime bounds checks** via sound compile-time static proof obligations. Any escape hatch touching raw hardware, MMIO, `extern "C"`, or inline assembly must remain isolated behind explicit capability-gated `!N2 trusted` modules with BLAKE3 manifest pinning and `noesis lens v2` audit visibility.

---

## 2. When an RFC Is Required

An RFC is **required** for any "substantial" change, including:

- Adding, removing, or changing `!N2` syntax, keywords, primitive types, or control-flow constructs.
- Modifying the formal Memory Model, linear capability rules (`ro<T>`, `mut<T>`, `own<T>`, `split_mut`, `arena`), or Octagon/Presburger soundness guarantees.
- Adding new `NIR` opcodes or modifying the frozen `.noeb` v2 (`NOE\x02`) wire format, BLAKE3 structural hash definition, or C/Rust/Python FFI ABI.
- Stabilizing new top-level modules or public APIs in `noesis::core` (`no_std`) or `noesis::std`.
- Changing the `--diag json` schema, MCP tool contracts (`noesis mcp`), or `noesis.lock` content-addressed registry protocol.
- Proposing a new **Noesis Edition** or deprecation schedule.

An RFC is **not** required for:

- Bug fixes, compiler performance optimizations, or E-Graph rewrite rules that preserve exact semantics.
- Strictly weakening false rejections in the Octagon/Presburger prover (accepting strictly more provably-safe programs without changing syntax or weakening soundness).
- Diagnostic message improvements, counterexample quality refinements, documentation, benchmarks, or test additions.

---

## 3. Governance & Team Structure

Noesis follows a transparent, team-based stewardship model modeled after Rust and Zig governance:

| Team | Scope & Stewardship | Decision Authority |
| :--- | :--- | :--- |
| **Core Team** | Overall constitutional direction, Edition releases, cross-team conflict resolution, trademark & release signing keys | Final tie-breaker, Edition ratification, Team charter updates |
| **Language & Prover Team (`T-lang-prover`)** | `!N2` grammar, type system, Octagon/Presburger solver, formal memory model, `E3001`–`E3008` soundness, SMT/differential fuzzing | RFC approval for language syntax, typing, ownership, and prover rules |
| **Compiler & Backends Team (`T-compiler`)** | Unified `NIR`, `.noeb` v2 codec, E-Graph superoptimizer, Tier-1 JIT, Tier-2 LLVM IR backend, LTO/PGO, Stage-2 `noesisc` self-hosting | RFC approval for IR/ABI, optimization passes, and Tier-1/2/3 target support |
| **Runtime & Stdlib Team (`T-libs`)** | `noesis::core` (`no_std`), `noesis::std` (`io_uring`/`kqueue`/`IOCP`, Chase-Lev pool, `std::sync`, HTTP/TLS 1.3/crypto), isolated `trusted` PAL | RFC approval for standard library APIs, runtime concurrency, and PAL boundaries |
| **AI-Toolchain & Ecosystem Team (`T-ai-eco`)** | `noesis skills`, `noesis mcp`, `MaskEngine`, `--diag json v2`, `noesis tune`, `noesis bind`, `noesis lens v2`, `noesis.lock` & registry | RFC approval for agent protocols, polyglot FFI packagers, and package tooling |
| **Security Response Team (`T-security`)** | Private vulnerability triage, embargo coordination, CVE publication, emergency soundness/crypto patches | Expedited security advisories and patch releases |

### Maintainer Responsibilities & Conflict of Interest

- Reviewers must disclose affiliations when an RFC affects a proprietary runtime, LLM provider, or commercial integration.
- No single reviewer may unilaterally merge a language, ABI, or soundness RFC; every RFC requires consensus from the owning team plus an explicit **Soundness & AI-Fluency Sign-Off**.

---

## 4. RFC Lifecycle & Review Stages

Every RFC progresses through six explicit, publicly tracked stages:

### Stage 0 — Pre-RFC Exploration
Open a GitHub Discussion (category `Pre-RFC`) or Issue summarizing the problem, motivating workloads, and rough sketch. Gather early feedback before drafting formal grammar or proof rules.

### Stage 1 — Draft RFC Pull Request
Fork `nightwhite/noesis`, copy the `RFC-0000` template (Section 7) to `docs/rfcs/0000-short-kebab-title.md`, and open a Pull Request titled `RFC: <Concise Title>`. A shepherd from the owning team is assigned within **7 days**.

### Stage 2 — Technical Review, Soundness & AI-Fluency Audit
The owning team and community review the proposal against four mandatory checklists:
1. **Formal Soundness Check**: Does the proposal preserve `0 unsafe` / `0 runtime bounds-check` guarantees and avoid undefined behavior under the Noesis Memory Model?
2. **AI-Fluency & Constrained Decoding Check**: Can `MaskEngine` enforce the syntax incrementally in $O(1)$–$O(\text{scope})$ state, and can `--diag json v2` emit a concrete counterexample witness and 1-turn repair patch?
3. **Self-Hosting Check**: Can `selfhost/noesisc.noe` implement the feature cleanly while preserving deterministic Stage-1 == Stage-2 == Stage-3 cryptographic fixed-point compilation?
4. **Zero-Dependency Check**: Does the implementation maintain **0 external Cargo dependencies** for the core compiler and single binary?

### Stage 3 — Final Comment Period (FCP)
Once unresolved concerns are addressed, a team member initiates an **FCP** via a public summary comment proposing one of:
- **FCP Merge** (accept RFC),
- **FCP Close** (reject RFC with recorded rationale), or
- **FCP Postpone** (defer to a future milestone/Edition).

**FCP Requirements**:
- **Duration**: **10 calendar days** from the time supermajority team sign-off is reached.
- **Sign-Off Threshold**: At least **two-thirds (2/3)** of active owning-team members check off, with **zero** unaddressed blocking objections (`concern` blocks).
- Anyone in the community may raise a novel technical concern during the 10-day window, which pauses the timer until the owning team explicitly resolves it.

### Stage 4 — Active & Tracking Issue
Upon FCP Merge:
1. The RFC file is assigned its sequential PR number (`docs/rfcs/NNNN-short-kebab-title.md`).
2. A **Tracking Issue** is opened linking implementation PRs, conformance tests, `MaskEngine` updates, `noesisc` self-hosting support, and `SKILL.md` documentation.
3. Experimental implementations land behind an explicit feature gate or unstable edition flag until conformance criteria are satisfied.

### Stage 5 — Stabilized (or Withdrawn / Superseded)
Stabilization requires a **Stabilization Report** on the Tracking Issue demonstrating:
- Passing conformance tests and differential fuzzing / SMT verification (zero soundness regressions).
- Updated `docs/SPEC.md` and embedded `skills/noesis/SKILL.md`.
- Zero regressions across `Noesis-Bench` and `selfhost_bootstrap`.
- A brief 7-day Stabilization FCP by the owning team.

---

## 5. Edition Stability & Backwards-Compatibility Commitment

Beginning with **`Noesis v1.0`** (**Edition `2026`**), Noesis provides an explicit stability guarantee designed for multi-decade production infrastructure and autonomous AI-maintained codebases:

### 5.1 Semantic Versioning (`SemVer 2.0.0`)
- **Patch Releases (`1.x.Y`)**: Soundness fixes, security patches, performance improvements, and bug fixes only. Zero breaking changes.
- **Minor Releases (`1.X.0`)**: Backwards-compatible language, stdlib, prover, optimizer, and toolchain additions. All valid `Noesis 2026` code continues to compile and verify without modification.
- **Major / Edition Boundaries**: Opt-in language idioms or cleanup happen via **Editions** (targeted every **3 years**, e.g. `2026`, `2029`), never by silently breaking existing source files.

### 5.2 Frozen `v1.0` Contracts
1. **Source Compatibility**: Every `!N2` module declaring Edition `2026` (the default at `v1.0`) compiles on every future `1.x` compiler release.
2. **`.noeb` v2 (`NOE\x02`) Binary & Structural Hash Freeze**: Existing `.noeb` v2 opcodes, wire layout, and canonical BLAKE3-256 structural hashing are frozen for `v1.x`. Extensions allocate strictly new tag ranges with explicit version negotiation.
3. **Cross-Edition Interoperability**: Because modules link via canonical `NIR` and BLAKE3 semantic hashes (`noesis.lock`), a crate compiled under Edition `2029` seamlessly imports and verifies contracts from a crate written in Edition `2026`.
4. **Mechanical Edition Migration**: Every Edition bump ships with deterministic automated migration tooling (`noesis fmt` / `noesis check --diag json`) so AI agents and humans upgrade in one verified pass.
5. **C / Rust / Python FFI ABI Stability**: Calling conventions for `ro<T>` (`ptr, len`), `mut<T>` (`ptr, len`), `soa_ro<S>`, and `res<T, E>` exported by `noesis build` and `noesis bind` remain ABI-stable across `1.x`.

### 5.3 Exceptions Permitted Within `1.x`
To preserve mathematical soundness, the following are explicitly permitted in minor/patch releases (with clear release-note callouts and automated diagnostics):
- **Soundness Bug Fixes**: Rejecting code that was erroneously accepted due to a prover, alias-checker, data-race (`E3007`), or memory-model bug.
- **Type Inference / Ambiguity Closures**: Only when existing behavior caused undefined behavior or non-determinism.
- **New Warnings / Lints**: Non-fatal warnings that do not fail default compilation.

### 5.4 Platform Support Tiers
- **Tier 1 (Guaranteed to Build, Pass Full Conformance & Ship Signed Binaries)**:
  - `x86_64-unknown-linux-gnu`
  - `aarch64-unknown-linux-gnu`
  - `aarch64-apple-darwin`
  - `x86_64-apple-darwin`
  - `x86_64-pc-windows-msvc`
- **Tier 2 (Guaranteed to Build & Cross-Compile in CI)**:
  - `wasm32-unknown-unknown` (`simd128`)
  - Bare-metal `no_std` (`x86_64-unknown-none`, `aarch64-unknown-none`, `riscv64gc-unknown-none-elf`, `thumbv7em-none-eabihf`)
- **Tier 3 (Best-Effort Community Maintained)**: Additional BSD, musl, and specialized embedded targets.

---

## 6. Security Disclosure Policy

Noesis is engineered for high-assurance systems software, cryptography (`noesis::sec_std`), and formal memory safety. Security issues receive highest priority.

### 6.1 In-Scope Vulnerabilities
- **Prover Soundness Escapes**: Any pure `!N2` program (without `!N2 trusted`) that triggers an out-of-bounds memory access, use-after-free, double-free, mutable aliasing UB, or data race after passing `noesis check`.
- **Codegen / JIT / Runtime Safety Violations**: W^X memory protection bypasses in Tier-1 JIT, LLVM IR miscompilations violating Noesis semantics, or `trusted` boundary escapes bypassing `E3008`.
- **Cryptography & Protocol Flaws**: Timing side-channels, nonce reuse, signature forgery, or TLS 1.3 state-machine bugs in `noesis::sec_std` (`SHA-256`, `HKDF`, `ChaCha20-Poly1305`, `X25519`, `Ed25519`, TLS 1.3).
- **Supply-Chain & Verification Bypasses**: `noesis.lock` BLAKE3 integrity bypasses, `noesis lens v2` Ed25519 signature verification flaws, or installer checksum bypasses.

### 6.2 How to Report Privately
**Do NOT open a public GitHub Issue for an unpatched security vulnerability.**

Report privately via either channel:
1. **GitHub Private Vulnerability Reporting** (preferred): `https://github.com/nightwhite/noesis/security/advisories/new`
2. **Encrypted Email**: `security@noesis-lang.org` (include a minimal `.noe` reproducer, `noesis --version`, target triple, and observed behavior).

### 6.3 Response & Coordinated Disclosure SLA
- **Within 48 hours**: Acknowledgement of receipt by `T-security` with an assigned tracking ID.
- **Within 7 days**: Severity classification (CVSS v3.1) and confirmation of reproduction.
- **Fix & Coordinated Release**: Patch development, regression/fuzz test addition, CVE assignment (when applicable), and coordinated publication within **90 days** (or earlier once fixes ship and downstream users have an update window).
- **Credit**: Reporters are credited in the GitHub Security Advisory and release changelog unless anonymity is requested.

---

## 7. Official `RFC-0000` Template

Copy the template below when creating `docs/rfcs/0000-my-feature.md`:

```markdown
- Feature Name: (fill me in with a unique kebab-case identifier, e.g. `linear_slices_v2`)
- Start Date: (fill me in with today's date, YYYY-MM-DD)
- RFC PR: [nightwhite/noesis#0000](https://github.com/nightwhite/noesis/pull/0000)
- Tracking Issue: [nightwhite/noesis#0000](https://github.com/nightwhite/noesis/issues/0000)
- Owning Team: (`T-lang-prover` | `T-compiler` | `T-libs` | `T-ai-eco`)
- Target Edition: (`2026` | `2029` | `Edition-Independent`)

# Summary
[summary]: #summary

One-paragraph explanation of the proposed feature or change.

# Motivation
[motivation]: #motivation

Why are we doing this? What concrete systems workloads or AI-agent workflows does this unlock?
Include measurable pain points (performance, prover expressiveness, token cost, or interoperability).

# Constitutional Premises Impact
[constitutional-premises-impact]: #constitutional-premises-impact

Explicitly evaluate all three premises:
1. **Zero-Shot AI Fluency**: Token efficiency, grammar unambiguity across GPT/Claude/Gemini/DeepSeek/Qwen, and `MaskEngine` incremental decidability.
2. **Systems Generality**: Cross-domain utility and composability.
3. **Provable Safety (`0 unsafe`, `0 bounds-check`)**: Impact on the Octagon/Presburger solver, linear capabilities, and memory model soundness.

# Guide-Level Explanation
[guide-level-explanation]: #guide-level-explanation

Explain the proposal as if writing a section for `skills/noesis/SKILL.md` and the Noesis Book.
Provide complete, compilable `!N2` examples and expected `noesis check` / `noesis lens` behavior.

# Reference-Level Explanation
[reference-level-explanation]: #reference-level-explanation

Detailed technical specification:
- Exact EBNF grammar productions and token rules
- Static typing, ownership/aliasing, and Octagon/Presburger deduction rules
- `NIR` lowering, `.noeb` v2 binary encoding (if any), and LLVM/JIT/C-ABI lowering
- Interaction with `selfhost/noesisc.noe` Stage-1/2/3 bootstrap determinism
- Diagnostic error codes (`E1xxx`–`E4xxx`), counterexample witness format, and 1-turn JSON patch templates

# Drawbacks
[drawbacks]: #drawbacks

Why should we *not* do this? Address implementation complexity, compile-time overhead,
prover solver complexity, or increased grammar surface area.

# Rationale and Alternatives
[rationale-and-alternatives]: #rationale-and-alternatives

- Why is this design the best in the space of possible designs?
- What alternative designs were considered, and why were they rejected?
- What is the impact of not doing this?

# Prior Art
[prior-art]: #prior-art

Discuss prior art in Rust, Zig, C++, Ada/SPARK, F*, LLVM, MLIR, or AI constrained-decoding toolchains.

# Unresolved Questions
[unresolved-questions]: #unresolved-questions

- What parts of the design do you expect to resolve through the RFC process before merging?
- What parts should be resolved during unstable implementation before stabilization?

# Future Possibilities
[future-possibilities]: #future-possibilities

Natural follow-on extensions enabled by this RFC (strictly out of scope for the current proposal).
```
