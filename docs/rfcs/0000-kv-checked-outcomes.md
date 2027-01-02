- Feature Name: `kv-checked-outcomes-v1`
- Start Date: 2027-01-02 (owner local date)
- RFC PR: [nightwhite/noesis#147](https://github.com/nightwhite/noesis/pull/147)
- Tracking Issue: [nightwhite/noesis#145](https://github.com/nightwhite/noesis/issues/145)
- Owning Team: `T-libs` (proposed lead), `T-compiler` (ABI and lowering review); consult `T-ai-eco` and `T-lang-prover`
- Target Edition: Edition-Independent

> **Stage 1 draft for review; not ratified, stable, or implemented.** The owner chose additive Option B at 2027-01-02 01:50:57 (UTC+08:00), preserving the legacy ABI while exploring explicit outcomes. Main planning, decisions and evidence stay in [#145](https://github.com/nightwhite/noesis/issues/145) and [Project #5](https://github.com/users/nightwhite/projects/5). Related: [#111](https://github.com/nightwhite/noesis/issues/111), [#119](https://github.com/nightwhite/noesis/pull/119) (legacy-compatible code-only subset merged at [`931aa7d6`](https://github.com/nightwhite/noesis/commit/931aa7d6d68a8d50908fd508e4d6d8265355787a)), [#120](https://github.com/nightwhite/noesis/issues/120). The [RFC process](../RFC_PROCESS.md) requires an RFC PR; this document is that formal draft artifact, not a second planning source.

# Summary
[summary]: #summary

Offer per-mutation explicit status rather than changing legacy methods. Externally, a DELETE failure must not become true/removed in old code; a new checked caller must distinguish confirmed rollback, unknown current outcome, previously/now unavailable store, invalid input, unsupported platform, and healthy absence. One operation determines this result at its own commit boundary; no separate status getter, `has()+del()`, second mutation, or hidden fallback. Useful for crash-recoverable workflows, APIs and AI-generated retry logic. No multi-writer or concurrent-handle guarantee, memory model change, new WAL format, or claim about host power loss. Preserve #119's independently scoped transactional and replay fixes; this layer is separately gated.

# Motivation
[motivation]: #motivation

The existing standalone C ABI returns PUT `0/-1` and DELETE `1/0`; N2 and N3 consumers may interpret the DELETE code as truthiness. Negative DELETE codes would be true for a C conditional; callers checking only PUT `== -1` would miss new error codes. Existing invalid handles and the Windows stub also share those legacy result sets. A legacy failure code alone cannot establish definite rollback or healthy absence.

- The [existing C methods](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/src/rt_c/libnoesis_rt.c#L1236-L1298) and [N3 legacy lowering](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/src/sys/frontend/n3_std_raii.rs#L4727-L4774) show this contract. An [existing N2 test server](https://github.com/nightwhite/noesis/blob/c8edcc9/tests/m12_rt_link.rs#L493-L520) ignores PUT and treats all DELETE values other than 1 as missing.
- #111 independently reproduced false acknowledged deletion with WAL growth failure; #119's scoped candidate preserved the old result sets and reported 12/12 focused tests at `6976ef7`. That candidate is not merged or current main. Its sample sends a conservative 503 and stops on unconfirmed mutation; no differentiated 500/503 acceptance.
- For an AI-generated service, the new API aims to support explicitly correct recovery and retry decisions from **one** mutation outcome. Evidence of lower tokens or time to correct solution, if claimed, requires frozen behavior tests; no measured AI speedup is claimed in this RFC.

# Constitutional Premises Impact
[constitutional-premises-impact]: #constitutional-premises-impact

* **AI fluency:** named closed outcomes are shorter and less ambiguous to generate/review than status arithmetic. Explicit variants and full-width decoding reduce silent false-success risk. This is a hypothesis, not measured all-model fluency. Use existing N2 syntax and constrained decoder, test actual generated N2 prefixes, collect real JSON diagnostic origin/parity and actionable repair (never patch a missing error arm to success). Do not assert MaskEngine already constrains N3 or all models.
* **Systems generality:** checked errors compose with services, data tools and embedded FFI callers; no KV-specific language syntax. Use the common status/table across bindings; avoid coupling receipts to a particular network transport.
* **Provable safety:** preserve existing scalar ABI and RAII borrowing, capability rules and verifier; runtime remains trusted C boundary. No additional raw-pointer/array operations exposed to application source, no new bounds rules or external Cargo/runtime dependencies. The verifier is not proof of filesystem durability. Test invalid handles/leaks and generated IR; existing self-host fixed point is necessary but not evidence checked calls self-host without a representative fixture.

The named outcome representation and existing enum grammar should be straightforward for GPT, Claude, Gemini, DeepSeek and Qwen to generate, but cross-family token cost and zero-shot behavior have not been measured. A comparative evaluation, if later authorized, uses frozen cases and behavioral outcomes rather than compile-only success. No new grammar surface or `MaskEngine` decoding complexity is assumed; check the actual N2 prefix path, diagnostic and lowering acceptance rather than inferring it from a fixed point.

# Guide-Level Explanation
[guide-level-explanation]: #guide-level-explanation

Proposed N3 methods on the existing RAII `KvStore`: `db.put_checked(key, value) -> KvPutOutcome`, `db.del_checked(key) -> KvDeleteOutcome`. Variant names above; two distinct closed enums for the two operations. Expose names only in the explicitly opted-in checked API context, using collision-safe/hygienic bindings; do not reserve ordinary names or change unrelated user modules. No truthiness, integer coercion, foreign enum tag casting, implicit retry, or weakening existing enum checks. The language permits wildcard match and ignored results today: **do not claim the compiler forces callers to handle every outcome**. The guide and sample name every variant; unknown/future tags take the safe ProtocolError branch. A compile-testable example after implementation (not runnable on main today; exact gate/import mechanics must be reviewed):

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

N2 keeps frozen syntax: declare the exact signed scalar externs, compare all seven legal outcomes (six PUT) before constructing an existing-style local enum via `enum_make` and an exhaustive `match`; default ProtocolError, never a direct tag cast. N2 **cannot return enum values** from a canonical function today, so don't expose an unsupported enum-return N2 helper ABI. Complete proposed N2 module (source guide fixture for an existing valid borrowed handle and key; requires new symbol at link time; **not compiled in this planning pass**). Uses scalar extern + local enum + scalar return, patterned after the existing [N2 enum match fixture](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/conformance/v1.0/positive/n2_08_frontend_struct_enum_dyn.noe#L91-L112):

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

The returned 0–7 values in this guide are illustrative report codes, **not** ABI tags. Use disposable test WALs. Test the exact N2 and N3 example modules through check/lower/lens, native build/link and real result execution before publication. No grammar/NIR/.noeb/contract-rule changes are proposed. If existing typed lowering cannot provide this without a new language primitive or reserved name, stop for review, not an integer-return substitution disguised as typed safety.

Expected after implementation: `noesis check <fixture>` accepts complete explicit matches, rejects incompatible integer use and missing named non-wildcard arms; human/JSON/MCP diagnostics point to the original call/match. `noesis lens` reports the existing trusted extern boundary, not a proof of disk commit. The signed raw result must become a local named outcome before ordinary matching. Build/link/run on a supported standalone target is a distinct acceptance check. These examples are proposed guide fixtures, not validated or available on main today.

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
| -1 | NOT_COMMITTED | NotCommitted | NotCommitted | This operation definitely did not commit; no persistent/memory change, and handle remains usable. E.g. failed preparation or verified rollback plus positioning. |
| -2 | OUTCOME_UNKNOWN | OutcomeUnknown | OutcomeUnknown | Cannot establish whether this operation committed (e.g. bytes submitted + failed sync and rollback cannot be proved). Poison against all later writes. No claim about ambiguous key. |
| -3 | INVALID_ARGUMENT | InvalidArgument | InvalidArgument | No mutation attempted; invalid live store identity/type, key or value handle. A stale handle that has been recycled is not promised detectable beyond existing runtime handle guarantees. |
| -4 | UNSUPPORTED | Unsupported | Unsupported | New symbol present but selected runtime platform lacks WAL implementation (Windows stub); no I/O. |
| -5 | UNAVAILABLE | Unavailable | Unavailable | This operation definitely did not commit (never submitted or verified restored), but the handle was already poisoned or becomes unusable now. Does not establish any earlier ambiguous mutation's result. |
| any other, including 1 for PUT | invalid protocol result | ProtocolError | ProtocolError | Caller cannot trust outcome/runtime version; stop and reconcile, never treat as success, absence, or safe retry. Not a normal tag emitted by conforming v1 runtime. |

Ordering: unsupported target check, validate store handle, reject poisoned store as Unavailable (even absent DELETE), validate key/value handles, prepare memory, commit or recover. Distinguish **pre-append** position/metadata failure from any ambiguous bytes: it may poison but means this call did not write (-5), not -2. If truncate+rollback sync proves prior bytes restored but reposition fails, -5. If rollback cannot prove durable restoration, -2, regardless of memory still looking unchanged. Every rejected later write preserves file extent. Before serving again, discard the old handle, successfully reopen the WAL independently, and reconcile the recovered state. Reads through old ABI may still expose its in-memory snapshot; checked callers and the sample must not serve **any** reads or writes from a poisoned/untrusted handle. Closing the old handle is not evidence of durability or of the interrupted operation's outcome.

A single internal function per mutation owns prepare/append/sync/publish/rollback and returns detailed status. Legacy wrappers project PUT Committed to 0, every other status to -1; DELETE Removed to 1, every other status including healthy Absent to 0. Existing invalid/unsupported returns and call signatures stay unchanged. Fixing false success/incorrect recovery is #111's bug-fix scope, not permission for changing return meanings. Do not rewrite the legacy symbol in-place to return negative DELETE or reinterpret -1 as definite rollback.

## Existing grammar and lowering boundary

No new EBNF productions, token kinds, operators, implicit coercions, primitive types, NIR opcodes, .noeb v2 changes, memory-model or bounds rules. The only additive source-visible contract is the explicitly gated checked methods and typed results. Existing enum declarations, construction and matching are used; private hygienic lowering decodes the full signed i64 scalar and materializes one effectful call. Existing noalias/linear ownership/borrow semantics remain unchanged. No FFI enum-return struct layout or raw pointer exposed to the caller. Exact namespace/unstable-gate mechanics are a review question (see below); no reserved user identifier.

Preserve target ABI/link diagnostics for unsupported toolchains; no silent native/JIT/LLVM backend substitution. No new durable memory claims from the prover. For invalid enum use/non-exhaustiveness/feature absence, use existing diagnostic categories where applicable; new public diagnostic codes or schema changes require separate RFC review. Verify accurate source path/line and real JSON witness/patch availability on the actual errors; no claimed current repair support or success-by-default patch. Test representative checked-call self-host lowering separately from unchanged compiler fixed-point and deterministic bootstrap; unavailable paths remain unverified.

## Availability and migration

* Old source and already-built old caller objects continue using old symbols. An already statically linked executable keeps its old runtime; it must be rebuilt/relinked to obtain fixes, not assumed dynamically upgraded. On supported targets, mixed old and checked callers may share the same serialized handle and recoverable WAL; no separate transaction state. Test legacy returns even in checked-induced poison.
* New mandatory v1 bindings require both symbols in the intended runtime before serving. Static link of new object with old runtime must fail explicitly (unresolved checked symbols); do not silently substitute old symbols. An optional dynamically loaded C binding must resolve both v1 symbols before any checked mutation or decline checked mode. Missing symbol differs from a present stub returning -4, and never means absence. No unspecified version discovery via magic fallback/single global status. Record embedded-runtime linkage scope ([current LLVM executable linkage](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/src/nir/llvm/driver.rs#L152-L169)); JIT, native/zero-LLVM, and platforms without this ABI may remain explicitly unsupported.
* Experimental availability needs an explicit unstable feature gate before stabilization (candidate name `wal-checked-v1`; review CLI/API propagation including JSON/MCP, missing-gate diagnostics, and persisted cache identity). New source in a build without support fails closed with an actionable diagnostic; old source requires no flag. Migration is opt-in. A deterministic guide change is from `db.del(key)` / `db.put(key,value)` to the new typed method and all explicit arms; direct C/N2 use new symbol + full-width decode. Never blindly change old 0/1 truthiness or promise automatic repair to a success case.

## HTTP service behavior

Healthy PUT/DELETE unchanged, with absent DELETE 200 `{"ok":true,"deleted":0}`. Definite NotCommitted: 500 `{"error":"storage_write_failed"}`, retain service only when handle demonstrably usable. OutcomeUnknown: 503 `{"error":"storage_outcome_unknown"}`, stop serving and exit non-success. Unavailable: 503 `{"error":"storage_unavailable"}`, stop, as no current write has committed but handle is unusable. ProtocolError: 503 `{"error":"storage_protocol_error"}`, stop; InvalidArgument from internal handle/argument misuse: 500 `{"error":"storage_invalid_argument"}`, stop (not ordinary 400 without validating request); Unsupported: 503 `{"error":"storage_unsupported"}`, stop. Existing key materialization failure: 503 `storage_resource_failed` and stop, never pass null key as valid absence. GET must not serve after a poison. No automatic retry of unknown or unavailable outcomes, no blind retry by a generic 503 client. Close, successful reopen/recovery and reconciliation precede further traffic; an interrupted request without acknowledgement is not proof of noncommit. Keep healthy response/contract fixtures.

## Conformance and acceptance

The detailed work queue and ongoing evidence belong in [#145](https://github.com/nightwhite/noesis/issues/145) and [#111](https://github.com/nightwhite/noesis/issues/111). No implementation is authorized solely by this draft. Required test boundaries:

1. **Baseline/ABI & runtime**: after #119 equivalent scoped transactional runtime/replay fixes are accepted on current main, develop separately in isolated worktree/branch, leave #119's no-new-ABI scope intact. Add `tests/fixtures/m13_wal_checked/abi.c` and fault fixture using child-scoped proven injection, `tests/m13_wal_checked.rs::checked_abi_results`. Before implementation require RED for missing new API or wrong outcomes using baseline fixtures; retain unchanged `tests/m13_wal.rs`. Exercise real PUT/new/overwrite, DELETE existed/absent, failed alloc, short/zero/EINTR write, complete-record sync error + successful rollback, failed rollback truncate/sync, preflight seek/stat/offset mismatch, successful rollback + failed reposition. Assert exact status, live/file/reopen checks, later healthy mutation only for -1, no growth on poison including absent DELETE; definite results must agree on independent reopen, unknown results preserve prefix but need not establish ambiguous key. Then implement common internal checked paths in `src/rt_c/libnoesis_rt.c`; expose two versioned symbols, public declarations and fixed-width constants; keep legacy projections.
2. **Binding and typed outcomes**: add opt-in checked frontend catalog and local variant decode in `src/sys/frontend/n3_std_raii.rs`, existing enum pipeline only as needed, preserving module resolution and origin. Add `tests/m13_wal_checked.rs::checked_outcome_lowering` and `checked_outcome_mixed_abi`: positive N2 and N3 syntax/check/lower/lens/build and real call; each raw status incl negative extremes, 256, PUT +1, mismatch. Assert no coercion, missing named arm diagnostic for non-wildcard match, actionable original path/line across CLI JSON/MCP, exact one foreign mutation even directly in match and with side-effectful expressions, cleanup and no extra records, no gate/name collision in unrelated modules. Compile old N2/N3/C objects once, link unchanged to old and new runtime; prove mixed mutations/poison on same handle, new objects + old runtime fail explicitly before serving, unsupported stub and dynamic detection semantics if claiming dynamic support. Include immutable old source tests and no ABI/hashing format change.
   * Test a PUT-only caller against a runtime that exports checked PUT but not checked DELETE, and a DELETE-only caller against a runtime that exports checked DELETE but not checked PUT. In each case the symbol the caller uses is present, but the unused counterpart is missing: static linking must fail, and any supported dynamic binding must decline checked mode before any mutation.
   * With the gate both off and on, test same-scope locals and parameters whose names match generated temporaries, and user-defined types and methods whose names match the proposed checked types and methods. In both configurations, user names must resolve without capture, and each receiver and argument must be evaluated once in its original order.
3. **Actual HTTP/E2E and evidence**: update `examples/pure_noe_server/main.noe` only in the approved checked-API layer; `tests/m12_pure_noe_e2e.rs::wal_checked_http_status_and_process_kill` must prove healthy CRUD, absent DELETE 200, exact 500 and 503 bodies, continued service only after healthy definite rollback, no subsequent request after unknown/unavailable, fault hit verification, real SIGKILL separate from graceful restart, and independent recovery/reconcile. Build fresh linked runtime (isolate with `--no-cache` and fresh runtime object/provenance); #120 controls cached upgrade acceptance, not a dependency on WAL correctness itself. Run targeted tests, existing runtime/RAII/HTTP tests, full locked tests, fmt/Clippy, declared platform link/smoke, existing conformance plus differential fault/model checks, `MaskEngine` N2 prefix and diagnostic tests, actual selfhost checked-call path + unchanged Stage fixed-point, Noesis-Bench and selfhost_bootstrap regression checks; record environment, RED/GREEN, exact commit and unsupported cases. Do not declare other architectures verified from compilation alone.
4. **Governance & stabilization:** update `docs/SPEC.md`, embedded `skills/noesis/SKILL.md`, ABI docs and migration examples only on approved track; no silent .noeb/edition change. Follow Stage 1 formal draft PR (owner authorization still required), Stage 2 owning-team/soundness/AI-fluency review, Stage 3 10-day FCP with 2/3 active owning-team support and no unresolved objections, Stage 4 tracking/unstable implementation, Stage 5 stabilization report and 7-day FCP. Agent reviews below inform but do not substitute for governance. No new public stable claim, merge, release/tag, close #111 or mark Done until respective acceptance/ratification gates pass. A proposal is not evidence these tasks passed.

## Independent source-review observations

- ABI/runtime independent advisory: #119's pre-append seek/stat and position mismatch may poison without submitting bytes; a verified rollback can be followed by failed reposition. Split -5 (definite noncommit + unavailable) from -2 (this call ambiguous) and -1 (usable handle). Added both fault cases, mixed caller and absent-write rejection tests, symbol absence vs unsupported checks. [Source evidence](https://github.com/nightwhite/noesis/blob/6976ef73a73cc38432b8ec41891b5379eaa5411a/src/rt_c/libnoesis_rt.c#L1110-L1131).
- AI/type/compiler independent advisory: N2 enum ordinal u8 and no enum-return functions, N3 inlined composite returns and wildcard matches, N2-only MaskEngine. Added full-width decode, single materialization, existing-syntax local N2 adapter, real check/lower/match diagnostics and representative selfhost fixture. [N2 enum return restriction](https://github.com/nightwhite/noesis/blob/8f0ff5f7b5115ce55f070e7fd44dcc02bc340bd0/src/sys/frontend/enums.rs#L151-L168). Reviews examined source only: **no code, builds, formal voter/sign-off, or accepted results**.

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

Before formal acceptance:

- Review names/tag values, -5 Unavailable distinction from -2 unknown current outcome, HTTP stop/response rules, and the proposed experimental gate and namespace/hygiene mechanism.
- Appoint the actual owning-team shepherd within seven days under §4; obtain applicable team consensus and explicit Soundness & AI-Fluency Sign-Off. Independent agent source advisories do not constitute votes, ratification or a human/team assignment.
- The real team initiates a 10-calendar-day FCP after at least two-thirds of active owning-team members sign off and no unresolved blocking objections remain. Novel concerns pause the period. FCP is not initiated by opening this draft.
- Confirm the actual target/backend/runtime link matrix and compile the proposed guide examples, including no-support behavior, actual call site origin and one mutation per expression.
- Following FCP acceptance, establish/confirm tracking links, settle the unstable feature gate, and conduct conformance, differential/SMT validation, benchmark/self-host regressions and docs updates. Stabilization requires a report and seven-day stability FCP. No public stable API, feature rollout, release or merge claimed here.

# Future Possibilities
[future-possibilities]: #future-possibilities

Future multi-writer transactions, explicit read outcomes, richer error payloads, or generalizing checked runtime abstractions to other domains may need separate RFCs. Excluded from this proposal: concurrent writers/handles, host power-loss guarantee, new on-disk framing, new runtime service, compiler grammar/ABI format change, Rust-host KV rewrite, and any immediate release or broad backend-support claim.

---

The Stage 1 draft and current implementation are distinct. [#111](https://github.com/nightwhite/noesis/issues/111) stays open, [#119](https://github.com/nightwhite/noesis/pull/119)'s legacy-compatible code-only subset was merged at [`931aa7d6`](https://github.com/nightwhite/noesis/commit/931aa7d6d68a8d50908fd508e4d6d8265355787a), and [#145](https://github.com/nightwhite/noesis/issues/145) remains P0/Todo. Do not bypass the RFC process or mistake a draft PR for completed acceptance.
