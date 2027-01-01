# Paired AI replay v1 (offline only)

The checked-in example is **synthetic**. It exercises two public calibration tasks; it contains no model calls, no private pack, no measured model results, and no efficiency claim. Do not add credentials, private holdouts, diagnoses containing case data, raw HTTP headers/bodies, or campaign ledgers to this repository. Replay requires only the Python standard library. There is no provider client, collection command, environment-key lookup, or dispatch flag.

From the repository root:

```sh
python3 bench/ai_eval/report.py \
  --protocol bench/ai_eval/fixtures/mock_protocol.json \
  --events bench/ai_eval/fixtures/mock_pair.jsonl --out /tmp/noesis-mock.json
```

## Before observing results

Freeze the filled config **and** the versioned policy in `v1/pair_protocol.json`. Archive the digest returned by `freeze_protocol` independently with its timestamp, immutable toolchain and provider snapshot attestations, public prompt/manifest and private pack commitments. The filled example is under `fixtures/`; it is not a template for buying model access. Names such as “latest” cannot establish an immutable snapshot. A null provider seed means unsupported, not a promise of determinism. A request identifies the protocol, task, replicate, arm and fresh context. The digest pins shared controls; every request must also record the actual observed controls, requested output cap and returned model snapshot. Arm order alternates after seeded task/replicate ordering, with no overlap between scheduled arms.

Use the public view of #107's task only. The first prompt is the same canonical public object except for language entry syntax. A repair must stay in the same isolated trial context and refer to the exact first source and its coarse status/diagnostic availability, never a failed case, expected output, compiler patch, private pack or another arm. Record the canonical prompt and feedback commitments; exact submitted candidate bytes are captured as base64. The #107 scorer is independent and must receive those same bytes; its own source and corpus digests and its entire versioned verdict must reconcile.

## Request receipts

`fixtures/mock_pair.jsonl` illustrates the complete field names. One row is one actual attempted request, including transport retries, timeout, or cancellation. IDs and response IDs must be unique. `turn=1|2`; `attempt` starts at 1 in each turn. Another attempt of the same turn is allowed only after an API error/timeout and under the frozen cap, never to replace a returned candidate. One optional repair is allowed only after a listed, scored failure. Retain erred receipts even if a later attempt passes. Epoch-millisecond clocks cover dispatch start, provider response/error receipt, and completion of the independent check; later requests cannot erase time spent checking, waiting or repairing. A scheduled arm with no attempted request has no request bill, not a zero-token trial.

`usage` is either null or a versioned, redacted accounting projection: `{"kind":"actual","adapter":"openai-chat-usage-v1","raw":{...}}`. Copy only the provider's usage object, not an API response. This v1 adapter accepts OpenAI Chat Completions (or its deliberately synthetic fixture), prefers `total_tokens`, or uses the disjoint `prompt_tokens + completion_tokens` pair when both are present. Cached prompt tokens, reasoning tokens and other detail counts are subsets. Never add them again. Use a separate reviewed adapter before admitting another accounting layout. Unknown/malformed/estimated receipts retain their request and known subtotal but invalidate complete efficiency. Documented zero is different from unavailable. A provider total also constrains the possible component counts. Subset detail fields bound their respective component from below (do not assume they are disjoint); contradictory bounds make the receipt unknown. When the actual completion-token cap is provably exceeded, keep the valid bill but withhold success and comparison. If the available bounds cannot establish compliance, record indeterminate eligibility separately from unknown billing. Cost is an independent actual amount in integer millionths of the stated currency, not a conversion into tokens.

The ledger joins by source, corpus, task, arm, response and verdict commitments. Duplicate identities or incompatible verdicts reject the evidence; the replay does not replace missing data. Control/cap violations, missing arms, unresolved infrastructure/API outcomes and unknown usage are reported explicitly and suppress comparisons. An infrastructure failure is not evidence a model wrote wrong code.

## Reading the report

Pass@1 and pass@budget are confirmed successes over **all scheduled arms**, with unstarted and indeterminate outcomes shown separately. A repaired pass counts once. Token efficiency uses *all* actual attempt totals in that arm, not just the successful request. In the mock, 500 + 720 for a repaired pass plus 180 for a failed trial is 1 pass / 1,400 tokens, or about 714.286 per million. The mock Rust baseline is zero, so the relative ratio is null, not infinity. Per-trial clocks distinguish raw observed behavioral-pass time from eligible time to correct. Only protocol-eligible successes contribute to the latter; a pass with an invalid or indeterminate receipt/controls is censored at its elapsed trial time while its observed pass time remains visible. Cost and token coverage are independent.

The interval is a two-sided linearly interpolated 95% percentile interval over 10,000 seed-13 paired task-cluster draws, retaining both arms and every replicate. Fewer than five distinct tasks, or ineligible comparisons, receive no interval. An undefined ratio in even one draw suppresses the entire ratio interval and reports the count; draws are not silently discarded. A two-task pilot is descriptive even when all receipts are complete.

## Separately authorized historical evidence only

No model run is authorized here. A future collection requires a trusted owner approval **before** collection (exact model/provider, call, token and currency ceilings, pricing basis, UTC window) and a precommitted private holdout/evaluator. A separately reviewed collector must reserve headroom and stop *before* exceeding any ceiling or when remaining headroom is unknown. This code cannot dispatch or enforce a live stop; it can audit historical evidence for known violations.

To audit such a campaign offline, pass its non-mock config plus `--approval FILE --collection-record FILE`. The approval schema is exercised by `test_protocol.py`. The independent custody record uses schema `ai-collection-record-v1` with the precommitted protocol digest, UTC preregistration time, approval digest, private-pack and immutable-snapshot review identifiers, sorted complete provider request IDs, and digest of the canonical request evidence array sorted by request ID. Obtain the request list independently from the provider/operator; include requests with no returned candidate. These records are trusted operator inputs, not self-authenticating signatures: replay cannot establish what a provider billed, who approved a spend, or when a file was really created. A mock/calibration pack cannot be promoted by attaching an approval. Do not interpret any pilot as proof of general AI productivity or a 10× goal.
