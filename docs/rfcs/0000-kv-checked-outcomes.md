- Feature Name: `kv-checked-outcomes-v1`
- Start Date: 2027-01-02 (owner local date)
- RFC PR: [nightwhite/noesis#147](https://github.com/nightwhite/noesis/pull/147)
- Tracking Issue: [nightwhite/noesis#145](https://github.com/nightwhite/noesis/issues/145)
- Shepherd and deciding authority under the [sole-maintainer roster and adoption record](https://github.com/nightwhite/noesis/issues/167#issuecomment-8310472404): **@nightwhite**. Owning scopes: `T-libs` (KV/WAL and service contract), `T-compiler` (ABI, lowering, self-host), `T-ai-eco` (bindings, constrained decoding, diagnostics) and `T-lang-prover` (soundness). These are scopes, not additional people or votes.
- Target Edition: Edition-Independent

> **Stage 1 Draft #147, revised for prospective Stage 2 review.** The owner selected additive Option B (2027-01-02 01:50:57 UTC+08:00), not implementation or FCP entry. Governing charter and integration base: [main `181558d2d6a39df1893805d3851a658b1e3aca89`](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/docs/RFC_PROCESS.md#who-decides-when-the-project-has-one-maintainer). The [adopted charter](https://github.com/nightwhite/noesis/issues/167#issuecomment-8310472404) applies prospectively: no old review, vote or elapsed-time credit. The checked API is not implemented, accepted or stable. Planning, decisions and evidence: [#145](https://github.com/nightwhite/noesis/issues/145#issuecomment-8310557726) and [Project #5](https://github.com/users/nightwhite/projects/5); related: [#111](https://github.com/nightwhite/noesis/issues/111), [#119](https://github.com/nightwhite/noesis/pull/119), [#120](https://github.com/nightwhite/noesis/issues/120).

# Summary
[summary]: #summary

Offer per-mutation explicit status rather than changing legacy methods. Externally, a DELETE failure must not become true/removed in old code; a new checked caller must distinguish confirmed rollback, unknown current outcome, previously/now unavailable store, invalid input, unsupported platform, and healthy absence. One operation determines this result at its own commit boundary; no separate status getter, `has()+del()`, second mutation, or hidden fallback. Useful for crash-recoverable workflows, APIs and AI-generated retry logic. No multi-writer or concurrent-handle guarantee, memory model change, new WAL format, or claim about host power loss. Preserve #119's independently scoped transactional and replay fixes; this layer is separately gated.

# Motivation
[motivation]: #motivation

The existing standalone C ABI returns PUT `0/-1` and DELETE `1/0`; N2 and N3 consumers may interpret the DELETE code as truthiness. Negative DELETE codes would be true for a C conditional; callers checking only PUT `== -1` would miss new error codes. Existing invalid handles and the Windows stub also share those legacy result sets. A legacy failure code alone cannot establish definite rollback or healthy absence.

- The [existing C methods](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/src/rt_c/libnoesis_rt.c#L1236-L1298) and [N3 legacy lowering](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/src/sys/frontend/n3_std_raii.rs#L4727-L4774) show this contract. An [existing N2 test server](https://github.com/nightwhite/noesis/blob/c8edcc9/tests/m12_rt_link.rs#L493-L520) ignores PUT and treats all DELETE values other than 1 as missing.
- #111 reproduced a false acknowledged deletion when WAL growth failed. [PR #119](https://github.com/nightwhite/noesis/pull/119) was merged at [`931aa7d6`](https://github.com/nightwhite/noesis/commit/931aa7d6d68a8d50908fd508e4d6d8265355787a). That baseline repairs legacy WAL commit/replay handling without changing the return sets. Its service can fail closed on an unconfirmed mutation, but it cannot implement these differentiated responses from a legacy result.
- For an AI-generated service, the new API aims to support explicitly correct recovery and retry decisions from **one** mutation outcome. Evidence of lower tokens or time to correct solution, if claimed, requires frozen behavior tests; no measured AI speedup is claimed in this RFC.

# Constitutional Premises Impact
[constitutional-premises-impact]: #constitutional-premises-impact

* **AI fluency:** named closed outcomes are shorter and less ambiguous to generate/review than status arithmetic. Explicit variants and full-width decoding reduce silent false-success risk. This is a hypothesis, not measured all-model fluency. Use existing N2 syntax and constrained decoder, test actual generated N2 prefixes, collect real JSON diagnostic origin/parity and actionable repair (never patch a missing error arm to success). Do not assert MaskEngine already constrains N3 or all models.
* **Systems generality:** checked errors compose with services, data tools and embedded FFI callers; no KV-specific language syntax. Use the common status/table across bindings; avoid coupling receipts to a particular network transport.
* **Provable safety:** preserve existing scalar ABI and RAII borrowing, capability rules and verifier. Under [charter §1](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/docs/RFC_PROCESS.md#1-constitutional-design-principles-mandatory-rfc-gate), safe N2/N3 application source remains free of `unsafe` and `trusted`. The safe caller uses an authorized internal binding; isolate the raw C escape hatch in an explicitly capability-gated `!N2 trusted` module, with exact BLAKE3 manifest pinning and `noesis lens v2` audit visibility. The unstable checked-API gate and versioned symbol pair are not trusted-module authorization. No additional raw-pointer/array operations exposed to application source, no new bounds rules or external Cargo/runtime dependencies. The verifier is not proof of filesystem durability. Test invalid handles/leaks and generated IR; existing self-host fixed point is necessary but not evidence checked calls self-host without a representative fixture.

Cross-family zero-shot fluency, token cost and time to a correct result have not been measured. If separately authorized, compare models on frozen tasks with behavioral oracles and count failed attempts. Parser acceptance does not establish constrained-decoder coverage or one-turn repair.

# Guide-Level Explanation
[guide-level-explanation]: #guide-level-explanation

Proposed N3 methods on the existing RAII `KvStore`: `db.put_checked(key, value) -> KvPutOutcome`, `db.del_checked(key) -> KvDeleteOutcome`. The ABI table below lists the variants; two distinct closed enums for the two operations. Resolve the method against the actual opted-in standard-library receiver and the qualified outcome type against its defining module, not a same-spelled user type or method. Allocate private temporary identities against the whole lexical scope (including locals and parameters); no globally reserved spelling. If a short name is ambiguous, require qualification or diagnose the conflict at the source rather than silently capturing a user declaration. Gate-off leaves existing resolution intact. No truthiness, integer coercion, foreign enum tag casting, implicit retry, or weakening existing enum checks. The language permits wildcard match and ignored results today: **do not claim the compiler forces callers to handle every outcome**. The guide and sample name every variant; unknown/future tags take the safe ProtocolError branch. A compile-testable example after implementation (not runnable on main today; exact gate/import mechanics must be reviewed):

```noe
!N3
fn main() -> i64 {
    if env::argc() < 3 { ret 8 }
    let db = kv::open(env::argv(1))
    let result = db.del_checked(env::argv(2))
    ret match result {
        KvDeleteOutcome::Removed => 0,
        KvDeleteOutcome::Absent => 1,
        KvDeleteOutcome::NotCommitted => 2,
        KvDeleteOutcome::OutcomeUnknown => 3,
        KvDeleteOutcome::InvalidArgument => 4,
        KvDeleteOutcome::Unsupported => 5,
        KvDeleteOutcome::Unavailable => 6,
        KvDeleteOutcome::ProtocolError => 7,
    }
}
```

This example reports outcomes only; it does not perform retries or serve the handle. Implement typed wrapping using existing enum/member/match representation, not a new EBNF production, primitive, ABI descriptor or IR opcode. Compare the full signed i64 once; e.g. 256, -256, INT64_MIN/MAX must never alias a small ordinal. Do not cast raw status to u8 or trust foreign enum memory. Evaluate receiver/arguments in existing order **once**, materialize one foreign call, then construct local variant and match. Preserve all existing RAII cleanup/lifetimes and origin info. This matters because N2 enum tags are scalarized u8 and N3 composite return lowering can inline expressions: [N2 lowering](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/src/sys/frontend/enums.rs#L1-L13), [N3 RAII catalog](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/src/sys/frontend/n3_std_raii.rs#L375-L381), [legacy methods](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/src/sys/frontend/n3_std_raii.rs#L4727-L4774).

The N2 result design uses individually existing source forms; the complete combination below currently fails ordinary checking. At the adaptation boundary, receive the signed scalar from one call, compare all seven legal outcomes (six PUT) before constructing an existing-style local enum via `enum_make` and an exhaustive `match`; default ProtocolError, never a direct tag cast. N2 **cannot return enum values** from a canonical function today, so don't expose an unsupported enum-return N2 helper ABI. **Historical illustrative N2 guide / negative control, not normative safe application code.** The ordinary `!N2` fence below deliberately preserves the exact measured source (including its raw extern) and byte identity. It demonstrates proposed decode/match semantics only; adding the missing runtime symbols or making this exact untrusted extern compile would not satisfy the soundness gate. Do not use it as an authoritative accepted application fixture: the [iron-law scanner](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/sys/frontend/trusted.rs#L488-L519) distinguishes ordinary scalar `extern fn` from raw `extern "C"`; the measured parse rejection is not a trust-policy denial. A scalar declaration may remain an import surface only if the actual bound target is the authorized adapter, not a hidden direct raw escape. The actual proposed acceptance fixture is a safe caller of an authorized internal binding, with the raw C escape hatch isolated in the properly authorized trusted adapter defined above. No verified adapter path is claimed. The enum portion is patterned after the existing [N2 enum match fixture](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/conformance/v1.0/positive/n2_08_frontend_struct_enum_dyn.noe#L91-L112):

```noe
!N2
extern fn noesis_kv_del_checked_v1 i64 i64 -> i64

enum KvDeleteOutcome
  Removed
  Absent
  NotCommitted
  OutcomeUnknown
  InvalidArgument
  Unsupported
  Unavailable
  ProtocolError
end

fn report_delete %db:i64 %key:i64 -> i64
  %raw:i64 = call noesis_kv_del_checked_v1 %db %key
  var %out:KvDeleteOutcome = enum_make KvDeleteOutcome::ProtocolError
  %committed:bool = eq %raw 0
  if_cond %committed
    set %out = enum_make KvDeleteOutcome::Removed
  end
  %absent:bool = eq %raw 1
  if_cond %absent
    set %out = enum_make KvDeleteOutcome::Absent
  end
  %rolled_back:bool = eq %raw -1
  if_cond %rolled_back
    set %out = enum_make KvDeleteOutcome::NotCommitted
  end
  %unknown:bool = eq %raw -2
  if_cond %unknown
    set %out = enum_make KvDeleteOutcome::OutcomeUnknown
  end
  %invalid:bool = eq %raw -3
  if_cond %invalid
    set %out = enum_make KvDeleteOutcome::InvalidArgument
  end
  %unsupported:bool = eq %raw -4
  if_cond %unsupported
    set %out = enum_make KvDeleteOutcome::Unsupported
  end
  %unavailable:bool = eq %raw -5
  if_cond %unavailable
    set %out = enum_make KvDeleteOutcome::Unavailable
  end
  match %out KvDeleteOutcome
    case Removed
      ret 0
    case Absent
      ret 1
    case NotCommitted
      ret 2
    case OutcomeUnknown
      ret 3
    case InvalidArgument
      ret 4
    case Unsupported
      ret 5
    case Unavailable
      ret 6
    case ProtocolError
      ret 7
  end
end
```

The returned 0–7 values in this guide are illustrative report codes, **not** ABI tags. Use disposable test WALs. Retain the exact historical guides as measured baseline controls; test the final semantically equivalent authorized N2 caller/adapter and N3 caller through check/lower/lens, native build/link and real result execution before positive guide publication. No grammar/NIR/.noeb/contract-rule changes are proposed. If existing typed lowering cannot provide this without a new language primitive or reserved name, stop for review, not an integer-return substitution disguised as typed safety.

Expected after authorized implementation: `noesis check <fixture>` accepts complete explicit matches in the **safe caller plus authorized trusted adapter**, rejects incompatible integer use and missing named non-wildcard arms; human/JSON/MCP diagnostics point to the original call/match. `noesis lens v2` must accurately expose the actual trusted boundary, capability and pin provenance; no assumed current end-to-end reporting or proof of disk commit. The signed raw result must become a local named outcome before ordinary matching. Build/link/run on a supported standalone target is a distinct acceptance check. The historical raw N2 snippet is not a future positive fixture: only an equivalent authorized adapter plus safe application may serve that purpose. Neither historical guide demonstrates actual checked symbol exports or authorization.

# Reference-Level Explanation
[reference-level-explanation]: #reference-level-explanation

## Public ABI, state and operation semantics

```c
#include <stdint.h>
int64_t noesis_kv_put_checked_v1(int64_t kvh, int64_t key_h, int64_t val_h);
int64_t noesis_kv_del_checked_v1(int64_t kvh, int64_t key_h);
```

One signed 64-bit scalar result, normal target C calling convention, existing borrowed opaque i64 handles, no struct packing/native C enum size dependence, out-parameters, TLS, heap allocation solely for returning status, or ownership transfer. Publish fixed named `NOESIS_KV_CHECKED_*` constants with explicit int64_t values for C and generated bindings; v1's tag set is sealed. A future change uses new versioned symbols. PUT and DELETE both use the same checked table; DELETE absence is not valid for PUT.

| Raw signed i64 | C constant suffix | N3 PUT variant | N3 DELETE variant | Contract |
|---:|---|---|---|---|
| 0 | COMMITTED | Committed | Removed | Complete record, successful sync, no-fail publication. |
| 1 | ABSENT | **invalid raw tag** | Absent | Valid, usable handle/key; key did not exist; no record appended. |
| -1 | NOT_COMMITTED | NotCommitted | NotCommitted | This operation definitely did not commit. The visible logical KV mapping is unchanged, the WAL retains its acknowledged prefix with no committed record from this call, and the handle remains usable. No byte-for-byte heap layout guarantee: preparation can rehash and still fail. |
| -2 | OUTCOME_UNKNOWN | OutcomeUnknown | OutcomeUnknown | Cannot establish whether this operation committed (e.g. bytes submitted + failed sync and rollback cannot be proved). Poison against all later writes. No claim about ambiguous key. |
| -3 | INVALID_ARGUMENT | InvalidArgument | InvalidArgument | No mutation attempted; invalid live store identity/type, key or value handle. A stale handle that has been recycled is not promised detectable beyond existing runtime handle guarantees. |
| -4 | UNSUPPORTED | Unsupported | Unsupported | New symbol present but selected runtime platform lacks WAL implementation (Windows stub); no I/O. |
| -5 | UNAVAILABLE | Unavailable | Unavailable | This operation definitely did not commit (never submitted or verified restored), but the handle was already poisoned or becomes unusable now. Does not establish any earlier ambiguous mutation's result. |
| any other, including 1 for PUT | invalid protocol result | ProtocolError | ProtocolError | Caller cannot trust outcome/runtime version; stop and reconcile, never treat as success, absence, or safe retry. Not a normal tag emitted by conforming v1 runtime. |

Ordering: unsupported target check, validate store handle, reject poisoned store as Unavailable (even absent DELETE), validate key/value handles, prepare memory, commit or recover. Distinguish **pre-append** position/metadata failure from any ambiguous bytes: it may poison but means this call did not write (-5), not -2. If truncate+rollback sync proves prior bytes restored but reposition fails, -5. If rollback cannot prove durable restoration, -2, regardless of memory still looking unchanged. Every rejected later write preserves file extent. These guarantees assume exclusive, serialized use of the **same WAL** on a surviving host: no competing handle/writer, external modification, replacement or deletion. Before serving again, discard the old handle and independently reopen the correct WAL with its previously acknowledged prefix intact. Verify identity and the acknowledged prefix against independent evidence, then reconcile the uncertain operation against recovered state; if identity or prefix cannot be established, remain unavailable. [Open uses `O_CREAT`](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/rt_c/libnoesis_rt.c#L1134-L1147): a nonzero handle can mean a new empty WAL, not recovery. Do not blindly retry even when reopening succeeds. Reads through old ABI may still expose its in-memory snapshot; checked callers and the sample must not serve **any** reads or writes from a poisoned/untrusted handle. Closing the old handle is not evidence of durability or of the interrupted operation's outcome.

A single internal function per mutation owns prepare/append/sync/publish/rollback and returns detailed status. Legacy wrappers project PUT Committed to 0, every other status to -1; DELETE Removed to 1, every other status including healthy Absent to 0. Existing invalid/unsupported returns and call signatures stay unchanged. Fixing false success/incorrect recovery is #111's bug-fix scope, not permission for changing return meanings. Do not rewrite the legacy symbol in-place to return negative DELETE or reinterpret -1 as definite rollback.

## Existing grammar and lowering boundary

No change to the Noesis language grammar, token kinds, operators, implicit coercions, primitive types, NIR opcodes, .noeb v2 changes, memory-model or bounds rules. The only additive source-visible contract is the explicitly gated checked methods and typed results. Existing enum declarations, construction and matching are used; private hygienic lowering decodes the full signed i64 scalar and materializes one effectful call. Existing noalias/linear ownership/borrow semantics remain unchanged. No FFI enum-return struct layout or raw pointer exposed to the caller. Exact namespace/unstable-gate mechanics are a review question (see below); no reserved user identifier.

Preserve target ABI/link diagnostics for unsupported toolchains; no silent native/JIT/LLVM backend substitution. No new durable memory claims from the prover. For invalid enum use/non-exhaustiveness/feature absence, use existing diagnostic categories where applicable; new public diagnostic codes or schema changes require separate RFC review. Verify accurate source path/line and real JSON witness/patch availability on the actual errors; no claimed current repair support or success-by-default patch. Test representative checked-call self-host lowering separately from unchanged compiler fixed-point and deterministic bootstrap; unavailable paths remain unverified.

## Stage 2 feasibility: what must be demonstrated before FCP entry

Read the following against [the charter base](https://github.com/nightwhite/noesis/tree/181558d2d6a39df1893805d3851a658b1e3aca89). It is a design audit of existing language features, not an implementation, a proof that the gates pass, or permission to expand them.

| Gate | Current evidence and narrow feasibility test |
|---|---|
| Soundness and effects | Existing N2 [enum lowering](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/sys/frontend/enums.rs) scalarizes ordinals and disallows enum-return functions. Keep a single signed i64 external call, compare that value at its full width, then build a **local** variant. Verify evaluation count, origin, cleanup and the actual authorized trusted FFI boundary. The existing [PAL fixture](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/conformance/v1.0/positive/n2_09_trusted_pal_boundary.noe#L1-L17) demonstrates a distinct source form (`extern "C"` and `extern_call` inside `!N2 trusted`). Propose least-privilege `!N2 trusted [ffi]` with [`TrustedPolicy::AllowManifest`](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/sys/frontend/trusted.rs#L5634-L5687) checking exact module name, BLAKE3 source digest and permitted capability subset; neither the default deny policy nor blanket `AllowAll` is the required authorized route. [Existing library tests](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/tests/trusted_hardware_ffi.rs#L249-L345) exercise grants and denials, and [library audit renderers](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/tests/trusted_hardware_ffi.rs#L1144-L1260) are not proof that the [normal CLI lens path](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/main.rs#L1760-L1789) reports this checked binding. These references are source evidence, not evidence of a complete checked path. Stage 2 must identify and evidence a viable actual safe-caller-to-`!N2 trusted` adapter route, an explicit permitted capability, exact module/source BLAKE3 manifest pin enforcement, and real lens-v2 audit visibility. Demonstrate an allowed pinned path and negative unauthorized/unpinned route (including missing/wrong source pin or denied capability) with existing mechanisms or identify the precise blocker. Do not invent a capability, bypass the manifest with permissive policy, or waive this requirement for scalar externs. A verifier can check the Noesis adapter, not a disk write or the truth of a foreign status. |
| Constrained decoding | At top level, [MaskEngine](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/sys/mask_engine.rs#L2171-L2185) admits core `~`, `schema`, `fn`; the [exported GBNF](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/sys/mask.rs#L13-L105) does not admit the guide's `extern fn`, `enum`, named registers, `enum_make`, and `match`/`case` surface as a complete module. Core-function success is not guide coverage. Test exact source prefixes and complete input in both representations; a mask for a post-lowering surrogate does not constrain authoring the original guide. |
| Diagnostics and one-turn repair | The present [N3 frontend error mapper](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/sys/diag.rs#L3288-L3319) produces `E1001`, an optional source line and hint, but `witness: None`, no fix template or patch. Do not call a generic hint a counterexample. Design the diagnostic from resolved outcome type, actual missing arm or incompatible use, and original source location, using the existing JSON v2 schema. For the equivalent authorized reporting fixture, remove the agreed `ProtocolError` arm: show the actual uncovered variant and one exact, fail-closed edit restoring that reporting arm; apply it and recheck. Verify CLI and MCP give the same location and correction. Where a safe application policy cannot be inferred, diagnose and say so rather than inventing a success arm. This does not satisfy the repair gate without evidence on the representative case. |
| Self-host and determinism | The raw [modular noesisc driver](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/selfhost/noesisc/driver.noe#L329-L338) expects top-level `fn`; an exact guide beginning with `extern fn` is not a demonstrated input. Exercise the representative call with the actual self-hosted compiler, or show an **existing** semantics-preserving lowering that feeds its accepted subset, retains the exact external declaration/link identity, full signed comparison and exactly-one-call ordering. Compare the same raw outcomes and observed call trace to the guide and retain byte-identical bootstrap stage outputs as a separate regression control. Replacing the extern with an internal function, hand-writing a scalar surrogate, or passing the [ordinary bootstrap](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/tests/selfhost_bootstrap.rs) is not this proof. No such bridge is established by the source inspection. |
| Zero dependencies | The [base Cargo manifest](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/Cargo.toml) declares no external compiler crate dependencies. Use existing frontend state, symbols and diagnostic schema in the proposed route; check the actual dependency graph and single-binary build when implemented. A clean baseline does not establish zero future dependencies. |

**Incremental route to review, not a new language grammar.** Mirror the parser's already-valid N2 source forms in the two restricted decoder representations. A streaming recognizer needs finite phases for declaration/signature, enum body, typed binding, constructor, match/case and block end. Keep a stack of active block frames, scoped symbols for extern signatures, types/variants and register names/types, and a set of seen variants per open match. For the guide the enum has eight variants. Consume each prefix once, tracking partial identifiers; derive legal continuations from the phase plus in-scope symbols, reject wrong types/duplicate variants, and pop scope at `end`. Size state by active scopes, declarations, token text and nesting, not by reparsing historical source. The target is O(1) phase changes through O(scope) lookups/state for the current grammar context; this is a design bound, **not** a measured property of current MaskEngine or vocabulary filtering. GBNF must accept the same complete source forms and reject syntactically invalid neighbors; semantic checks such as variant membership belong to the typed mask/verifier, not to an assertion that plain GBNF is a typechecker. Replay whole-source, token-split prefixes and negative cases on the actual authorized adapter and safe caller before claiming parity; also retain the historical-guide rejection evidence. No language token, opcode, verifier relaxation or new ABI probe follows from this design.

**Evidence boundary.** Record commands, exact revision, fixture, actual stdout/exit or tool limitation, and whether a result is source inspection, ordinary check/lowering, decoder replay, or execution in [the #145 evidence ledger](https://github.com/nightwhite/noesis/issues/145). Probe the exact N2 and N3 guides separately. A scalar numeric-register stand-in can test full-width mapping in isolation (valid tags, ±256, signed extrema, invalid PUT +1); it cannot prove checked-call linkage, enum/match authoring, WAL behavior, diagnostic repair, or self-host parity. Until the authorized trusted adapter, pin/audit and denial controls, full-guide semantics through the permitted boundary, and representative self-host path are evidenced, keep Stage 2 open. Stage 4 performs actual end-to-end tests with the checked runtime, not before an accepted RFC. If either route requires a wider decoder or self-host redesign, stop for owner scope review; do not substitute a weaker gate.

**Measured baseline (Debian 13, exact governing main; no product edits).** The two guide fences above are the exact probes, not examples retrofitted to pass. No checked-call trusted adapter, manifest authorization/denial, or lens-v2 audit probe was run on an actual checked-call route; this is a separate material Stage 2 blocker, in addition to the frontend, decoder, diagnostic and self-host gaps below.

- **Ordinary frontend:** the 64-line N2 guide (1,440 bytes, SHA-256 `1a9650b343416b0c500b283bdf2555055d73cdf9d4e0a51fdfbc169f43dd1b75`) failed `check` and `lens`: `E1001`, unexpected `enum` at line 4, with no witness/patch. `lower` emitted the input unchanged, not verified canonical code. Moving the enum before the extern, including a consistently numeric-register variant, still failed check/lens at the enum on line 2. The [CLI preparation path](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/main.rs#L150-L158) passes non-N3 text through; direct calls to the existing extended frontend also rejected the top-level extern on original, reordered and numeric-register variants. This failure occurs before link resolution. Removing the extern/call and supplying the signed raw value as a parameter let the library frontend scalarize the enum/match into 844 bytes; removing its ProtocolError arm produced `NonExhaustiveMatch` on line 43. This isolates a possible lowering step, **not** the effectful guide, a CLI witness, or a repair patch. No semantics-preserving edit was demonstrated; the exact guide remains illustrative. The 16-line N3 guide failed at the unimplemented `.del_checked` on line 5. Rust 1.82.0 JIT evaluation of **scalar stand-ins** passed 22 cases; these were not executions of the guides.
- **Decoder:** actual MaskEngine replay with 1-, 3- and 11-byte chunks rejected `extern` at line 2, column 1. The emitted GBNF consumed by `@plurnk/gbnf` 1.16.5 rejected the same guide at offset 4 (line 2, column 1, `e`) and accepted both scalar surrogates. This consumer was a probe tool, not a compiler dependency.
- **Self-host:** the actual bootstrapped modular Stage-2 compiler returned `ERR_SYNTAX (-2)`, zero output bytes, on that exact N2 guide; a numeric-register function calling an undeclared external also returned -2/0. [Call resolution](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/selfhost/noesisc/expr_emit.noe#L487-L492) requires a known function, then [emission prefixes its name](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/selfhost/noesisc/expr_emit.noe#L687-L692). Deleting the extern is not a solution. The scalar surrogate (SHA-256 `f9269da1b9db0b3ba9d2712c5f3adc687f075d8493c22225ba6287fdbb24ded0`) produced 2,850 bytes of IR; 26/26 native calls via `dlsym` returned the expected report codes, including PUT +1, ±256 and signed extrema. That surrogate contained **no external mutation or enum**. Compiler IR and object fixed points passed independently. Neither test establishes a semantics-preserving checked-call lowering.
- **Runtime and dependencies:** the four [existing legacy WAL fixture groups](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/tests/m13_wal.rs) passed with GCC 14.2. Of 55 exported `noesis_` text symbols, legacy PUT and DELETE were present; neither checked v1 symbol was. The locked Cargo graph contains only Noesis itself. This is a legacy control, not acceptance of fault differentiation, mixed bindings or future dependencies.

## Availability and migration

* Old source and already-built old caller objects continue using old symbols. An already statically linked executable keeps its old runtime; it must be rebuilt/relinked to obtain fixes, not assumed dynamically upgraded. On supported targets, mixed old and checked callers may share the same serialized handle and recoverable WAL; no separate transaction state. Test legacy returns even in checked-induced poison.
* **Pair gate, before mutation.** Supported generated/static bindings must *explicitly require both versioned symbols*, even from a single-operation caller. For example, the supported final link may root both undefined references with enforcement that fails on an unresolved symbol; demonstrate the actual target's behavior with optimization, dead stripping/section GC and any supported LTO. Two unused declarations or unrooted references do not suffice. A supported dynamic binding must look up both symbols in the intended runtime, keep that runtime live, and decline checked mode before any mutation if either lookup fails. Absence differs from a present pair whose implementation returns -4; neither means healthy DELETE absence. A hand-written raw C caller is responsible for explicitly establishing both symbols (as is a direct N2 caller outside a supported binding); merely declaring both or linking an unused counterpart does not enforce the pair. No new ABI probe symbol, fallback to legacy mutation, or try-a-write discovery. Limit support to demonstrated target/runtime linkage; JIT, native and other backends do not inherit the existing standalone [embedded-runtime link path](https://github.com/nightwhite/noesis/blob/181558d2d6a39df1893805d3851a658b1e3aca89/src/nir/llvm/driver.rs#L152-L169).
* Experimental availability needs an explicit unstable feature gate before stabilization (candidate name `wal-checked-v1`; review CLI/API propagation including JSON/MCP, missing-gate diagnostics, and persisted cache identity). New source in a build without support fails closed with an actionable diagnostic; old source requires no flag. Migration is opt-in. A deterministic guide change is from `db.del(key)` / `db.put(key,value)` to the new typed method and all explicit arms; direct C/N2 use new symbol + full-width decode. Never blindly change old 0/1 truthiness or promise automatic repair to a success case.

## HTTP service behavior

Healthy PUT/DELETE unchanged, with absent DELETE 200 `{"ok":true,"deleted":0}`. Definite NotCommitted: 500 `{"error":"storage_write_failed"}`, retain service only when handle demonstrably usable. OutcomeUnknown: 503 `{"error":"storage_outcome_unknown"}`, stop serving and exit non-success. Unavailable: 503 `{"error":"storage_unavailable"}`, stop, as no current write has committed but handle is unusable. ProtocolError: 503 `{"error":"storage_protocol_error"}`, stop; InvalidArgument from internal handle/argument misuse: 500 `{"error":"storage_invalid_argument"}`, stop (not ordinary 400 without validating request); Unsupported: 503 `{"error":"storage_unsupported"}`, stop. Existing key materialization failure: 503 `storage_resource_failed` and stop, never pass null key as valid absence. GET must not serve after a poison. No automatic retry of unknown or unavailable outcomes, no blind retry by a generic 503 client. Discard the old handle and verify the independent same-WAL/prefix recovery and reconciliation described above before resuming traffic; an interrupted request without acknowledgement is not proof of noncommit. Keep healthy response/contract fixtures.

## Conformance and acceptance

The detailed work queue and ongoing evidence belong in [#145](https://github.com/nightwhite/noesis/issues/145) and [#111](https://github.com/nightwhite/noesis/issues/111). The following are future Stage 4 implementation tests, not evidence of present support. No implementation is authorized by this draft:

1. **Baseline/ABI & runtime**: use the already-merged #119 repair as the legacy control. Only after a final FCP Merge, develop the checked layer separately behind the unstable gate; leave the legacy ABI unchanged. Add `tests/fixtures/m13_wal_checked/abi.c` and fault fixture using child-scoped proven injection, `tests/m13_wal_checked.rs::checked_abi_results`. Before implementation require RED for missing new API or wrong outcomes using baseline fixtures; retain unchanged `tests/m13_wal.rs`. Exercise real PUT/new/overwrite, DELETE existed/absent, failed alloc, short/zero/EINTR write, complete-record sync error + successful rollback, failed rollback truncate/sync, preflight seek/stat/offset mismatch, successful rollback + failed reposition. Assert exact status, live/file/reopen checks, later healthy mutation only for -1, no growth on poison including absent DELETE; definite results must agree on independent reopen, unknown results preserve the intact acknowledged prefix but need not establish the ambiguous key. Include failed pre-append preparation after rehash (logical map unchanged), a real acknowledged prefix through recovery, and missing/replaced WAL negative controls: mere reopen success must not resume service. Then implement common internal checked paths in `src/rt_c/libnoesis_rt.c`; expose two versioned symbols, public declarations and fixed-width constants; keep legacy projections.
2. **Binding and typed outcomes**: add opt-in checked frontend catalog and local variant decode in `src/sys/frontend/n3_std_raii.rs`, existing enum pipeline only as needed, preserving module resolution and origin. Add `tests/m13_wal_checked.rs::checked_outcome_lowering` and `checked_outcome_mixed_abi`: positive N2 and N3 safe-application syntax/check/lower/build and real call through the capability-gated trusted adapter, with exact BLAKE3 source-manifest pin and actual lens-v2 audit evidence; strict negative controls for actual unauthorized raw C escape or unauthorized binding to the adapter, missing or wrong manifest pin, missing or denied capability, all rejected before mutation; each valid raw status, ±256, INT64_MIN/MAX, and PUT +1; unknown full-width values must never alias a valid variant. Assert no coercion, missing named arm diagnostic for non-wildcard match, actionable original path/line across CLI JSON/MCP, exact one foreign mutation even directly in match and with side-effectful expressions, cleanup and no extra records, no gate/name collision in unrelated modules. Compile old N2/N3/C objects once, link unchanged to old and new runtime; prove mixed mutations/poison on same handle, new objects + old runtime fail explicitly before serving, unsupported stub and dynamic detection semantics if claiming dynamic support. Include immutable old source tests and no ABI/hashing format change.
   * Test a PUT-only caller against a runtime that exports checked PUT but not checked DELETE, and a DELETE-only caller against a runtime that exports checked DELETE but not checked PUT. In each case the symbol the caller uses is present, but the unused counterpart is missing: each supported generated/static binding must fail its final link even under optimization and section GC, and any supported dynamic binding must decline checked mode before any mutation.
   * With the gate both off and on, test same-scope locals and parameters whose names match generated temporaries, and user-defined types and methods whose names match the proposed checked types and methods. In both configurations, user names must resolve without capture, and each receiver and argument must be evaluated once in its original order.
3. **Actual HTTP/E2E and evidence**: update `examples/pure_noe_server/main.noe` only in the approved checked-API layer; `tests/m12_pure_noe_e2e.rs::wal_checked_http_status_and_process_kill` must prove healthy CRUD, absent DELETE 200, exact 500 and 503 bodies, continued service only after healthy definite rollback, no subsequent request after unknown/unavailable, fault hit verification, real SIGKILL separate from graceful restart, and independent recovery/reconcile. Build fresh linked runtime (isolate with `--no-cache` and fresh runtime object/provenance); #120 controls cached upgrade acceptance, not a dependency on WAL correctness itself. Run targeted tests, existing runtime/RAII/HTTP tests, full locked tests, fmt/Clippy, declared platform link/smoke, existing conformance plus differential fault/model checks, `MaskEngine` N2 prefix and diagnostic tests, actual selfhost checked-call path + unchanged Stage fixed-point, Noesis-Bench and selfhost_bootstrap regression checks; record environment, RED/GREEN, exact commit and unsupported cases. Do not declare other architectures verified from compilation alone.
4. **Stage 5 only**: publish the stabilization report with conformance, differential/SMT evidence, SPEC and embedded SKILL updates, Noesis-Bench and selfhost_bootstrap regression evidence, ABI docs and migration examples. The separate seven-day stabilization FCP and explicit owner decision below are still required.

## Prospective governance and evidence

1. **Stage 2 review:** two independent non-authors work separately on the *same exact integrated draft head*. Publish reviewer identity, provider/AI status, scope and interests, full SHA, evidence, disagreements, resolutions and limits. The specification/soundness and quality/ABI/AI-fluency reviews must cover all four charter checks, including actual self-host feasibility and dependencies. Earlier source advisories identified the -2/-5 distinction and the decoder/self-host gaps; these are inputs, not sign-offs or review credit on this head. Apply the charter's confidentiality rule to sensitive evidence.
2. **Human decision, then Stage 3:** only after those reviews, sufficient feasibility evidence and resolution of all material concerns may @nightwhite give a separate evidence-linked **Soundness & AI-Fluency Sign-Off** on the exact SHA. To seek acceptance, the owner must explicitly post **FCP Merge** for that SHA with charter revision, review/sign-off links, concern log, actual UTC start and deadline ten calendar days later. This draft does not give either authorization; AI/CI cannot substitute for the owner. A novel material concern pauses the clock until resolved; a material edit requires fresh reviews, sign-off and a new full FCP. On purely editorial edits, both reviewers and owner must confirm the final head. If a second human formally joins, revert to ordinary team procedure, not a solo vote.
3. **Stage 4:** only a final explicit owner Merge on the exact final SHA after ten unpaused calendar days without unresolved material objections can accept this RFC for a tracking issue and gated experimental implementation. Close/Postpone cannot authorize implementation. No draft/green CI, passage of time, or automatic merge is a substitute.
4. **Stage 5:** the exact stabilization revision needs a separate report, a public FCP explicitly proposing stabilization, seven unpaused days and a final recorded owner decision. The charter's public concerns, pause/restart rules and evidence apply. Neither RFC acceptance nor implementation signifies stabilization or authorizes release.

# Drawbacks
[drawbacks]: #drawbacks

Two additional C symbols and per-language bindings, an explicit opt-in mechanism, type-safe full-width conversion, migration/relink and compatibility matrix upkeep add costs; codegen must not duplicate any mutation through composite inlining. Reject any implementation that introduces avoidable allocation, silent fallback or changes old truthiness. Compare overhead against unchanged verified persistence behavior; no claimed throughput or speedup. Prover changes/new bounds logic are not required in this proposal; any discovered need to change those rules is a separate approval decision.

# Rationale and Alternatives
[rationale-and-alternatives]: #rationale-and-alternatives

The owner approved exploration of the additive checked API, Option B. It separates modern explicit outcomes from stable legacy behavior, and preserves old callers while enabling a service to act on a genuine per-mutation result.

| Alternative | Consequence |
| --- | --- |
| Change original PUT/DELETE semantics under the same symbols | Existing caller assumptions break; rejects backwards-compatibility goal. |
| Return a native C enum or struct | Introduces width, layout or calling-convention dependencies unnecessary for this closed tag set. |
| Separate last-error/status getter | State can be stale or race another mutation; callers no longer get a single result. |
| Expose raw i64 only in N3 | Encourages arithmetic and truthiness misuse instead of semantically named variants. |
| Defer differentiated outcomes | Conservative fail-closed behavior remains possible, but clients cannot distinguish a confirmed rejection from unknown outcome; full #111 acceptance remains blocked. |

Choose fixed-width versioned C ABI and explicit N3 enum, with canonical N2 local enum adapter. N2 retains existing grammar and no enum-return ABI. This is a draft design decision subject to owning-team review.

# Prior Art
[prior-art]: #prior-art

[Rust's `Result<T,E>`](https://doc.rust-lang.org/std/result/enum.Result.html) demonstrates named success and error outcomes at the language level. Explicit integer status codes are familiar at C ABI boundaries; they do not imply that integer truthiness is a useful storage-result abstraction. This design borrows the named-domain-result idea without exporting a Rust enum layout, changing Noesis's existing result representation, or relying on external runtime dependencies.

# Unresolved Questions
[unresolved-questions]: #unresolved-questions

Before requesting owner sign-off, settle the gated namespace and support matrix, confirm the narrow existing-language route in the Stage 2 feasibility record, publish both reviews of the exact integrated head and resolve material objections. In particular, lack of an evidenced authorized trusted binding with BLAKE3 manifest enforcement and lens-v2 audit, usable full-guide decoder, actionable diagnostic or representative self-host path is not waived by a scalar surrogate, passing CI, or the absence of proposed syntax changes. If feasibility would need wider grammar, ABI, decoder or self-host work beyond this RFC, leave #145 open, identify the dependency and ask the owner to decide scope. Do not implement that expansion under this draft.

# Future Possibilities
[future-possibilities]: #future-possibilities

Future multi-writer transactions, explicit read outcomes, richer error payloads, or generalizing checked runtime abstractions to other domains may need separate RFCs. Excluded from this proposal: concurrent writers/handles, host power-loss guarantee, new on-disk framing, new runtime service, compiler grammar/ABI format change, Rust-host KV rewrite, and any immediate release or broad backend-support claim.

---

[#111](https://github.com/nightwhite/noesis/issues/111) and [#145](https://github.com/nightwhite/noesis/issues/145) remain open. The checked layer is separate from the [merged legacy-compatible repair](https://github.com/nightwhite/noesis/pull/119). No FCP, merge, release or completion is asserted by this document.
