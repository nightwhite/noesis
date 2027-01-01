"""Offline preregistration. No provider SDK, transport, key lookup or live flag."""
import copy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

from corpus import IDS, MANIFEST_SHA

ROOT = Path(__file__).resolve().parent
CALIBRATION = "80bb6cbdc5086760c95bb68dcd03a58effe291465955bd64cf28a894816b5bb8"
LANGUAGES = ("rust", "noesis")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(obj, names):
    require(type(obj) is dict and set(obj) == set(names.split()), "unexpected or missing fields")


def loads(raw):
    """Ambiguous duplicate keys or nonfinite numbers are not evidence."""
    def pairs(items):
        obj = dict(items)
        require(len(items) == len(obj), "duplicate JSON key")
        return obj
    def invalid(value):
        raise ValueError("invalid JSON number")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256(raw.encode("ascii")).hexdigest()


def identifier(v):
    return isinstance(v, str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@/+\-]{0,199}", v))


def hexid(v, n=64):
    return isinstance(v, str) and bool(re.fullmatch("[0-9a-f]{%d}" % n, v))


def natural(v, minimum=0):
    return type(v) is int and minimum <= v < 2**63


def freeze_protocol(config):
    c = copy.deepcopy(config)
    keys(c, "schema provenance provider model_revision corpus_sha256 manifest_sha256 evaluator_revision "
         "compiler_revision rust_toolchain image_sha256 temperature provider_seed output_cap trial_token_cap "
         "trial_time_ms max_attempts_per_turn replicates order_seed pricing_currency tasks")
    require(c["schema"] == "ai-pair-config-v1" and c["provenance"] in ("mock", "measured"), "config version")
    for k in ("provider", "model_revision", "rust_toolchain"):
        require(identifier(c[k]), "missing exact " + k)
    revision = c["model_revision"].lower()
    require(bool(re.search(r"[0-9]", revision)) and not re.search(r"(?:^|[-/:])(latest|current|preview)$", revision),
            "exact immutable provider snapshot required, not a rolling alias")
    for k in ("evaluator_revision", "compiler_revision"):
        require(hexid(c[k], 40) or hexid(c[k]), "pin " + k)
    for k in ("corpus_sha256", "manifest_sha256", "image_sha256"):
        require(hexid(c[k]), "pin " + k)
    require(type(c["temperature"]) in (int, float) and 0 <= c["temperature"] <= 2, "temperature")
    require(c["provider_seed"] is None or natural(c["provider_seed"]), "seed or null for unsupported")
    for k in ("output_cap", "trial_token_cap", "trial_time_ms", "max_attempts_per_turn", "replicates"):
        require(natural(c[k], 1), "invalid " + k)
    require(natural(c["order_seed"]) and c["output_cap"] <= c["trial_token_cap"], "caps/order")
    require(isinstance(c["pricing_currency"], str) and re.fullmatch("[A-Z]{3}", c["pricing_currency"]),
            "currency unit")
    require(isinstance(c["tasks"], list) and 0 < len(c["tasks"]) * c["replicates"] <= 100000, "trial count")
    tasks = set()
    for task in c["tasks"]:
        keys(task, "id category")
        require(all(identifier(x) for x in task.values()) and task["id"] not in tasks, "duplicate/invalid task")
        tasks.add(task["id"])
    if c["provenance"] == "measured":
        require(c["manifest_sha256"] == MANIFEST_SHA and tasks == set(IDS), "unsupported measured task contract")
        require(c["corpus_sha256"] != CALIBRATION and not any("synthetic" in c[k].lower()
                for k in ("provider", "model_revision", "rust_toolchain")), "mock/calibration is not measured")
    policy = loads((ROOT / "v1/pair_protocol.json").read_bytes())
    protocol_digest = digest({"config": c, "policy": policy})
    # Stable hash ordering; alternate which language goes first across all pairs.
    pairs = [(t, rep) for t in c["tasks"] for rep in range(c["replicates"])]
    pairs.sort(key=lambda x: digest([c["order_seed"], x[0]["id"], x[1]]))
    rows = []
    for i, (task, rep) in enumerate(pairs):
        langs = LANGUAGES if (i + c["order_seed"]) % 2 == 0 else LANGUAGES[::-1]
        for lang in langs:
            key = [protocol_digest, task["id"], rep, lang]
            rows.append(dict(protocol_digest=protocol_digest, task_id=task["id"], category=task["category"],
                             replicate=rep, language=lang, context_id=digest(key)))
    return dict(protocol_digest=protocol_digest, config=c, policy=policy, rows=rows)


def utc(value):
    require(isinstance(value, str) and value.endswith("Z"), "expected UTC time")
    return datetime.fromisoformat(value[:-1] + "+00:00").astimezone(timezone.utc)


def validate_approval(schedule, approval):
    """Validate an offline operator-supplied manifest, not a grant of authority."""
    a, c = approval, schedule["config"]
    keys(a, "schema protocol_digest approval_id provider model_revision max_calls max_tokens max_cost_micros "
         "currency pricing_basis start_utc end_utc")
    require(a["schema"] == "ai-approval-v1" and a["protocol_digest"] == schedule["protocol_digest"],
            "approval does not bind preregistration")
    require(a["provider"] == c["provider"] and a["model_revision"] == c["model_revision"]
            and a["currency"] == c["pricing_currency"], "approval controls")
    require(all(natural(a[k], 1) for k in ("max_calls", "max_tokens", "max_cost_micros")), "approval ceilings")
    require(identifier(a["approval_id"]) and identifier(a["pricing_basis"]) and
            utc(a["start_utc"]) < utc(a["end_utc"]), "approval metadata")
