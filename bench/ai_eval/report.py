#!/usr/bin/env python3
"""Deterministic offline report; see paired_replay.md for custody and schema."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random

from ledger import API_FAILURES, replay
from protocol import LANGUAGES, digest, freeze_protocol, identifier, keys, loads, require, utc, validate_approval

INFRA = API_FAILURES | {"infrastructure_error"}


def issues(rows):
    reasons = {i for r in rows for i in r["issues"]}
    if any(r["status"] == "unstarted" for r in rows):
        reasons.add("missing_scheduled_arm")
    if any(r["unknown_receipts"] for r in rows):
        reasons.add("unknown_usage")
    if any(r["output_cap_indeterminate_receipts"] for r in rows):
        reasons.add("output_cap_indeterminate")
    if any(r["status"] in INFRA for r in rows):
        reasons.add("infrastructure_or_api_failure")
    return sorted(reasons)


def summarize(rows):
    n = len(rows)
    started = sum(r["started_ms"] is not None for r in rows)
    passed = sum(r["success"] for r in rows)
    initial = sum(r["pass_at_1"] for r in rows)
    known = sum(r["known_tokens"] for r in rows)
    known_cost = sum(r["known_cost_micros"] for r in rows)
    unknown = sum(r["unknown_receipts"] for r in rows)
    unknown_cost = sum(r["unknown_cost_receipts"] for r in rows)
    requests = sum(len(r["requests"]) for r in rows)
    total = known if not unknown and n == started else None
    total_cost = known_cost if not unknown_cost and n == started else None
    reasons = issues(rows)
    if total == 0:
        reasons.append("zero_tokens")
    return dict(scheduled=n, started=started, completed=sum(r["status"] not in INFRA | {"unstarted"} for r in rows),
        infra_failed=sum(r["status"] in INFRA for r in rows), unstarted=n-started, requests=requests,
        turns=sum(len({d["turn"] for d in r["requests"]}) for r in rows),
        statuses=dict(Counter(r["status"] for r in rows)), pass_at_1=initial, pass_at_budget=passed,
        after_repair=sum(r["after_repair"] for r in rows), pass_at_budget_rate=passed/n if n else None,
        pass_at_1_rate=initial/n if n else None, rate_denominator="all scheduled arms; confirmed in-budget successes",
        budget_indeterminate=sum(r["budget_indeterminate"] for r in rows),
        output_cap_indeterminate_receipts=sum(r["output_cap_indeterminate_receipts"] for r in rows),
        known_tokens=known,
        total_tokens=total, unknown_receipts=unknown, known_receipts=requests-unknown,
        known_cost_micros=known_cost, unknown_cost_receipts=unknown_cost, known_cost_receipts=requests-unknown_cost,
        total_cost_micros=total_cost, ineligible_reasons=reasons,
        passes_per_million_tokens=1e6*passed/total if total and not reasons else None,
        time_to_correct_ms=[r["time_to_correct_ms"] for r in rows if r["time_to_correct_ms"] is not None],
        observed_time_to_correct_ms=[r["observed_time_to_correct_ms"] for r in rows
                                     if r["observed_time_to_correct_ms"] is not None],
        censored_ms=[r["censored_ms"] for r in rows if r["censored_ms"] is not None])


def by_arm(rows):
    return {lang: summarize([r for r in rows if r["language"] == lang]) for lang in LANGUAGES}


def breakdown(rows, field):
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r)
    return {key: by_arm(group) for key, group in sorted(groups.items())}


def percentile95(samples):
    samples.sort()
    def percentile(p):
        index = (len(samples)-1)*p
        lo = math.floor(index)
        return samples[lo] + (index-lo)*(samples[math.ceil(index)]-samples[lo])
    return [percentile(.025), percentile(.975)]


def bootstrap(per_task, eligible, policy):
    # Preaggregate within task, preserving all paired arms and replicates.
    clusters = [[(a[lang]["pass_at_budget"], a[lang]["total_tokens"], a[lang]["scheduled"])
                 for lang in LANGUAGES] for _, a in sorted(per_task.items())]
    n, draws, seed = len(clusters), policy["draws"], policy["seed"]
    result = dict(unit="paired task (all replicates)", task_clusters=n, draws=draws, seed=seed,
        confidence=policy["confidence"], reason=None, ratio_reason=None, invalid_ratio_draws=None,
        ratio_ci=None, efficiency_difference_ci=None, pass_rate_difference_ci=None)
    if not eligible or n < policy["min_clusters"]:
        result["reason"] = "incomplete_pairs" if not eligible else "fewer_than_five_task_clusters"
        return result
    rng = random.Random(seed)
    ratios, efficiency_diffs, rate_diffs = [], [], []
    invalid = 0
    for _ in range(draws):
        sample = [clusters[rng.randrange(n)] for _ in range(n)]
        efficiencies, rates = [], []
        for lang in range(2):
            successes, tokens, scheduled = map(sum, zip(*(pair[lang] for pair in sample)))
            efficiencies.append(1e6*successes/tokens if tokens else None)
            rates.append(successes/scheduled)
        rust, noesis = efficiencies
        rate_diffs.append(rates[1] - rates[0])
        if rust is not None and noesis is not None:
            efficiency_diffs.append(noesis-rust)
        if not rust or noesis is None:
            invalid += 1
        else:
            ratios.append(noesis/rust)
    result.update(invalid_ratio_draws=invalid, ratio_ci=None if invalid else percentile95(ratios),
        ratio_reason="undefined_bootstrap_denominator" if invalid else None,
        efficiency_difference_ci=percentile95(efficiency_diffs) if len(efficiency_diffs)==draws else None,
        pass_rate_difference_ci=percentile95(rate_diffs))
    return result


def custody(schedule, events, approval, record):
    """Offline audit only. Operator must supply independently obtained trusted records.
    Locally typed JSON does not authenticate an owner or prove external billing completeness.
    """
    if schedule["config"]["provenance"] == "mock":
        require(approval is None and record is None, "mock cannot consume measured authorization")
        return []
    require(approval is not None and record is not None, "separate prior approval and collection record required")
    validate_approval(schedule, approval)
    keys(record, "schema protocol_digest approval_sha256 preregistered_utc private_pack_review "
         "snapshot_review request_ids event_set_sha256")
    ids = sorted(e["request_id"] for e in events)
    require(record["schema"] == "ai-collection-record-v1" and record["protocol_digest"] == schedule["protocol_digest"]
            and record["approval_sha256"] == digest(approval)
            and identifier(record["private_pack_review"]) and identifier(record["snapshot_review"])
            and record["request_ids"] == ids and record["event_set_sha256"] == digest(sorted(events, key=lambda e:e["request_id"])),
            "collection/preregistration reconciliation failed")
    earliest = max(utc(approval["start_utc"]), utc(record["preregistered_utc"]))
    latest = utc(approval["end_utc"])
    reasons = []
    if len(events) > approval["max_calls"]:
        reasons.append("approval_call_cap")
    if any(datetime.fromtimestamp(e["started_ms"]/1000, tz=timezone.utc) < earliest
           or datetime.fromtimestamp(e["finished_ms"]/1000, tz=timezone.utc) > latest for e in events):
        reasons.append("outside_approved_window")
    return reasons


def make_report(schedule, events, approval=None, record=None):
    rows = replay(schedule, events)
    reasons = set(custody(schedule, events, approval, record))
    c = schedule["config"]
    arms = by_arm(rows)
    per_task = breakdown(rows, "task_id")
    if approval is not None:
        if sum(r["known_tokens"] for r in rows) > approval["max_tokens"]:
            reasons.add("approval_token_cap")
        if any(r["unknown_cost_receipts"] for r in rows):
            reasons.add("approval_cost_unknown")
        if sum(r["known_cost_micros"] for r in rows) > approval["max_cost_micros"]:
            reasons.add("approval_cost_cap")
    reasons.update(i for a in arms.values() for i in a["ineligible_reasons"])
    rust, noesis = (arms[lang]["passes_per_million_tokens"] for lang in LANGUAGES)
    reason = sorted(reasons)[0] if reasons else ("zero_baseline" if rust == 0 else None)
    paired = dict(ratio=None if reason else noesis/rust, reason=reason,
        efficiency_difference=None if reasons else noesis-rust,
        pass_rate_difference=None if reasons else arms["noesis"]["pass_at_budget_rate"]-arms["rust"]["pass_at_budget_rate"])
    # Request details, raw accounting and source bytes remain in the private ledger;
    # the report includes join IDs and per-trial outcomes, not prompts/transcripts.
    trials = [{**{k: v for k, v in r.items() if k != "requests"},
               "request_ids": [e["request_id"] for e in r["requests"]]} for r in rows]
    measured = c["provenance"] == "measured"
    return dict(schema="ai-pair-report-v1", provenance=c["provenance"], protocol_digest=schedule["protocol_digest"],
        corpus_sha256=c["corpus_sha256"], event_set_sha256=digest(sorted(events, key=lambda e:e["request_id"])),
        approval_digest=digest(approval) if approval else None, collection_record_digest=digest(record) if record else None,
        cost_currency=c["pricing_currency"], measured_claim_eligible=measured and reason is None,
        limitations="Descriptive pilot only; synthetic receipts are never measured evidence.",
        ineligible_reasons=sorted(reasons), paired=paired, arms=arms, per_task=per_task,
        per_category=breakdown(rows, "category"), trials=trials,
        uncertainty=bootstrap(per_task, not reasons, schedule["policy"]["bootstrap"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "events", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    for name in ("approval", "collection-record"):
        p.add_argument("--"+name, type=Path)
    a = p.parse_args()
    try:
        paths = [path.resolve() for path in (a.protocol, a.events, a.approval, a.collection_record) if path]
        require(a.out.resolve() not in paths, "output would overwrite evidence")
        s = freeze_protocol(loads(a.protocol.read_bytes()))
        events = [loads(line) for line in a.events.read_bytes().splitlines()]
        result = make_report(s, events, loads(a.approval.read_bytes()) if a.approval else None,
                             loads(a.collection_record.read_bytes()) if a.collection_record else None)
        a.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        p.exit(2, "invalid or incomplete replay input: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
