"""Join immutable, redacted offline request evidence to the scorer's verdict."""
import base64
from collections import defaultdict
from hashlib import sha256

from corpus import Corpus, MANIFEST_SHA, public_task
from protocol import ROOT, digest, freeze_protocol, hexid, identifier, keys, loads, natural, require

REPAIRABLE = {"static_reject", "entry_mismatch", "wrong_output", "invalid_output"}
STATUSES = REPAIRABLE | {"pass", "crash", "timeout", "infrastructure_error"}
API_FAILURES = {"api_error", "api_timeout", "cancelled"}
FIELDS = ("schema provenance protocol_digest task_id replicate language context_id turn attempt request_id "
          "response_id outcome controls prompt_sha256 feedback_sha256 candidate_b64 verdict verdict_sha256 "
          "started_ms received_ms finished_ms usage cost")


def controls(schedule, row):
    c = schedule["config"]
    result = {k: c[k] for k in ("provider", "model_revision", "evaluator_revision", "compiler_revision",
              "rust_toolchain", "image_sha256", "manifest_sha256", "corpus_sha256", "temperature",
              "provider_seed", "output_cap", "trial_token_cap", "trial_time_ms", "max_attempts_per_turn")}
    return dict(result, policy_sha256=digest(schedule["policy"]), tools=[], context_id=row["context_id"])


def initial_prompt(schedule, row):
    """Exact canonical public prompt payload. No pack or oracle is read."""
    data = (ROOT / "v1/tasks.json").read_bytes()
    require(sha256(data).hexdigest() == MANIFEST_SHA, "public task manifest changed")
    public = {t["id"]: t for t in loads(data)["tasks"]}
    task = row["task_id"]
    if task not in public:
        require(schedule["config"]["provenance"] == "mock", "unknown measured contract")
        return {"synthetic_contract": task, "language": row["language"]}
    return public_task(Corpus(public, {}, ""), task, row["language"])


def repair_feedback(verdict):
    # No source diagnostics, compiler-proposed fix, failed vector or expected output.
    return {k: verdict[k] for k in ("status", "diagnostics_state")}


def usage_bounds(usage, provider):
    """Return (actual total, completion lower bound, completion upper bound).

    OpenAI Chat Completions has disjoint prompt/completion totals; detail fields
    are subsets, not extra charges. A subset provides a lower bound, but we do
    not assume overlapping detail fields are additive. Missing bounds are not
    zero. Reject contradictions even when a component is only implied by the
    other component and the provider total.
    """
    unknown = (None, 0, None)
    if not isinstance(usage, dict) or set(usage) != {"kind", "adapter", "raw"}:
        return unknown
    raw = usage["raw"]
    if (usage["kind"] != "actual" or usage["adapter"] != "openai-chat-usage-v1" or
        provider not in ("openai", "synthetic-provider") or not isinstance(raw, dict)):
        return unknown
    counts = {"total_tokens", "prompt_tokens", "completion_tokens"}
    details = {"prompt_tokens_details": {"cached_tokens", "audio_tokens"},
               "completion_tokens_details": {"reasoning_tokens", "audio_tokens",
                   "accepted_prediction_tokens", "rejected_prediction_tokens"}}
    if set(raw) - counts - details.keys() or any(not natural(raw[k]) for k in raw.keys() & counts):
        return unknown
    for k in raw.keys() & details.keys():
        d = raw[k]
        if (not isinstance(d, dict) or set(d) - details[k] or any(not natural(n) for n in d.values())):
            return unknown
    total, prompt, completion = (raw.get(k) for k in ("total_tokens", "prompt_tokens", "completion_tokens"))
    prompt_min = max(raw.get("prompt_tokens_details", {}).values(), default=0)
    completion_min = max(raw.get("completion_tokens_details", {}).values(), default=0)
    if prompt is not None:
        if prompt < prompt_min:
            return unknown
        prompt_min = prompt
    if completion is not None:
        if completion < completion_min:
            return unknown
        completion_min = completion
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    completion_max = completion
    if total is not None:
        # With total = prompt + completion, each known prompt bound narrows
        # the admissible completion range, including when one count is absent.
        ceiling = total - prompt_min
        completion_max = ceiling if completion is None else min(completion, ceiling)
        if prompt is not None:
            completion_min = max(completion_min, total - prompt)
        if completion_min > completion_max:
            return unknown
    return total, completion_min, completion_max


def tokens(usage, provider):
    return usage_bounds(usage, provider)[0]


def cost_micros(cost, currency):
    if (isinstance(cost, dict) and set(cost) == {"kind", "currency", "micros"} and
        cost["kind"] == "actual" and cost["currency"] == currency and natural(cost["micros"])):
        return cost["micros"]
    return None


def validate_verdict(e, c):
    v = e["verdict"]
    keys(v, "schema task language source_sha256 corpus_sha256 static_ok status diagnostics_state elapsed_ms")
    require(isinstance(e["candidate_b64"], str), "missing submitted bytes")
    raw = base64.b64decode(e["candidate_b64"], validate=True)
    require(v["schema"] == "ai-verdict-v1" and v["task"] == e["task_id"] and v["language"] == e["language"]
            and v["source_sha256"] == sha256(raw).hexdigest() and v["corpus_sha256"] == c["corpus_sha256"]
            and e["verdict_sha256"] == digest(v), "candidate/verdict identity mismatch")
    require(v["status"] in STATUSES and v["diagnostics_state"] in ("present", "missing", "not_applicable")
            and (v["static_ok"] is None or type(v["static_ok"]) is bool)
            and natural(v["elapsed_ms"]) and v["elapsed_ms"] <= e["finished_ms"] - e["received_ms"],
            "malformed scorer evidence")
    status = v["status"]
    if status in ("pass", "entry_mismatch", "wrong_output"):
        require(v["static_ok"] is True, "missing positive static evidence")
    elif status == "static_reject":
        require(v["static_ok"] is False, "missing negative static evidence")
    if status == "pass":
        require(v["diagnostics_state"] == "not_applicable", "inconsistent pass verdict")


def validate_event(e, s, row):
    c = s["config"]
    keys(e, FIELDS)
    require(e["schema"] == "ai-request-v1" and e["provenance"] == c["provenance"]
            and e["protocol_digest"] == s["protocol_digest"] and e["context_id"] == row["context_id"],
            "request/schedule identity mismatch")
    require(identifier(e["request_id"]) and natural(e["turn"], 1) and natural(e["attempt"], 1), "invalid request identity")
    require(all(natural(e[k]) for k in ("started_ms", "received_ms", "finished_ms"))
            and e["started_ms"] <= e["received_ms"] <= e["finished_ms"], "nonmonotonic request clock")
    require(e["outcome"] in API_FAILURES | {"candidate"}, "unknown request outcome")
    if e["outcome"] == "candidate":
        require(identifier(e["response_id"]), "missing response ID")
        validate_verdict(e, c)
    else:
        require(all(e[k] is None for k in ("candidate_b64", "verdict", "verdict_sha256"))
                and (e["response_id"] is None or identifier(e["response_id"])), "unexpected verdict/response")


def replay_row(s, row, requests):
    c = s["config"]
    expected_controls = controls(s, row)
    prompt = initial_prompt(s, row)
    issues, details = set(), []
    known = unknown = cost = unknown_cost = cap_unknown = 0
    first_pass = first_turn_pass = initial = previous = None
    status = "unstarted"
    for e in requests:
        turn, attempt = e["turn"], e["attempt"]
        if turn > 2:
            issues.add("turn_cap_exceeded")
        if digest(e["controls"]) != digest(expected_controls):
            issues.add("control_mismatch")
        if previous:
            if e["started_ms"] < previous["finished_ms"]:
                issues.add("clock_overlap")
            if turn == previous["turn"]:
                require(attempt == previous["attempt"] + 1, "non-contiguous request attempts")
                if previous["outcome"] not in ("api_error", "api_timeout"):
                    issues.add("posthoc_replacement")
            else:
                require(turn == previous["turn"] + 1 and attempt == 1, "bad repair sequence")
                if initial is None or initial["status"] not in REPAIRABLE:
                    issues.add("unauthorized_repair")
            if unknown or known >= c["trial_token_cap"] or e["started_ms"] - requests[0]["started_ms"] >= c["trial_time_ms"]:
                issues.add("dispatch_after_stop")
        else:
            require(turn == attempt == 1, "missing initial request")
        feedback = repair_feedback(initial) if turn == 2 and initial else None
        payload = prompt if turn == 1 else {"initial": prompt, "source_sha256":
                  initial["source_sha256"] if initial else None, "feedback": feedback}
        if e["prompt_sha256"] != digest(payload) or e["feedback_sha256"] != (digest(feedback) if feedback else None):
            issues.add("prompt_or_feedback_mismatch")
        if attempt > c["max_attempts_per_turn"]:
            issues.add("attempt_cap")
        observed = e["controls"] if isinstance(e["controls"], dict) else {}
        u, output_min, output_max = usage_bounds(e["usage"], observed.get("provider"))
        if output_min > c["output_cap"]:
            output_cap_state = "exceeded"
            issues.add("output_cap_exceeded")
        elif output_max is not None and output_max <= c["output_cap"]:
            output_cap_state = "within_cap"
        else:
            output_cap_state = "indeterminate"
            cap_unknown += 1
        price = cost_micros(e["cost"], c["pricing_currency"])
        known += u or 0
        unknown += u is None
        cost += price or 0
        unknown_cost += price is None
        status = e["outcome"] if e["verdict"] is None else e["verdict"]["status"]
        if turn == 1 and e["verdict"] is not None:
            initial = e["verdict"]
        if status == "pass" and first_pass is None:
            first_pass = e["finished_ms"]
            first_turn_pass = turn == 1
        # Keep local raw redacted receipt, not source or hidden case data in report.
        details.append({**{k: e[k] for k in ("request_id", "response_id", "turn", "attempt", "outcome",
            "started_ms", "received_ms", "finished_ms", "controls", "prompt_sha256", "feedback_sha256",
            "verdict", "verdict_sha256", "usage", "cost")}, "tokens": u, "cost_micros": price,
            "output_cap_state": output_cap_state})
        previous = e
    start = min(e["started_ms"] for e in requests) if requests else None
    end = max(e["finished_ms"] for e in requests) if requests else None
    elapsed = end - start if requests else None
    if known > c["trial_token_cap"] or (requests and elapsed > c["trial_time_ms"]):
        issues.add("trial_cap_exceeded")
    success = first_pass is not None and not issues and not unknown and not cap_unknown
    observed_time = (first_pass - start) if first_pass is not None else None
    return dict(row, status=status, issues=sorted(issues), requests=details, started_ms=start, finished_ms=end,
                elapsed_ms=elapsed, observed_time_to_correct_ms=observed_time,
                time_to_correct_ms=observed_time if success else None,
                censored_ms=None if success else elapsed, success=success, pass_at_1=bool(success and first_turn_pass),
                after_repair=bool(success and not first_turn_pass), observed_pass=first_pass is not None,
                budget_indeterminate=bool((unknown or cap_unknown) and not issues),
                output_cap_indeterminate_receipts=cap_unknown, known_tokens=known, unknown_receipts=unknown,
                total_tokens=known if requests and not unknown else None, known_cost_micros=cost,
                unknown_cost_receipts=unknown_cost, total_cost_micros=cost if requests and not unknown_cost else None)


def replay(schedule, events):
    require(schedule == freeze_protocol(schedule["config"]), "preregistered schedule changed")
    by_context = {r["context_id"]: r for r in schedule["rows"]}
    grouped = defaultdict(list)
    seen, responses, attempts = set(), set(), set()
    for e in events:
        keys(e, FIELDS)
        row = by_context.get(e["context_id"])
        require(row is not None and natural(e["replicate"]) and all(e[k] == row[k] for k in
                ("task_id", "replicate", "language")), "unscheduled arm")
        validate_event(e, schedule, row)
        attempt = (e["context_id"], e["turn"], e["attempt"])
        require(e["request_id"] not in seen and attempt not in attempts, "duplicate request/attempt")
        seen.add(e["request_id"])
        attempts.add(attempt)
        if e["response_id"] is not None:
            require(e["response_id"] not in responses, "duplicate response")
            responses.add(e["response_id"])
        grouped[e["context_id"]].append(e)
    rows, last_finish = [], None
    for row in schedule["rows"]:
        requests = sorted(grouped[row["context_id"]], key=lambda e: (e["turn"], e["attempt"]))
        result = replay_row(schedule, row, requests)
        if requests:
            if last_finish is not None and result["started_ms"] < last_finish:
                result["issues"].append("preregistered_order")
                result.update(success=False, pass_at_1=False, after_repair=False,
                              budget_indeterminate=False, time_to_correct_ms=None,
                              censored_ms=result["elapsed_ms"])
            last_finish = max(last_finish or 0, result["finished_ms"])
        rows.append(result)
    return rows
