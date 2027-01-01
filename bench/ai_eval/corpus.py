"""Controller only: no worker gets this module, the pack, or an oracle."""
from bisect import bisect_left
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

IDS = ("lower_bound_u64", "count_byte_runs")
MANIFEST_SHA = "73abf15a5b8278a906bc513839b12093c08303f740b2677d6eaece5bcdb77f92"


@dataclass
class Corpus:
    tasks: dict
    cases: dict
    sha256: str


def oracle(task, values, key):
    if task == IDS[0]:
        return bisect_left(values, key)
    if task == IDS[1]:
        return sum(x == key and (i == 0 or values[i-1] != key) for i, x in enumerate(values))
    raise ValueError("unknown oracle")


def load_corpus(manifest_path, case_pack_path, expected_sha256):
    raw = Path(case_pack_path).read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("case pack commitment mismatch")
    public = Path(manifest_path).read_bytes()
    if sha256(public).hexdigest() != MANIFEST_SHA:
        raise ValueError("pilot task contract changed")
    manifest, pack = json.loads(public), json.loads(raw)
    if pack["schema"] != "ai-cases-v1" or manifest["schema"] != "ai-tasks-v1":
        raise ValueError("unsupported schema")
    tasks = {t["id"]: t for t in manifest["tasks"]}
    if set(tasks) != set(IDS) or len(manifest["tasks"]) != len(IDS):
        raise ValueError("duplicate or missing task")
    cases, seen = {k: [] for k in IDS}, set()
    for c in pack["cases"]:
        if set(c) != {"task", "id", "values", "key"}:
            raise ValueError("malformed case")
        task, cid, values, key = c["task"], c["id"], c["values"], c["key"]
        if task not in cases or not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError("unknown task/duplicate ID")
        seen.add(cid)
        maximum = (1 << (64 if task == IDS[0] else 8)) - 1
        if (not isinstance(values, list) or len(values) > 4096
                or any(type(n) is not int or not 0 <= n <= maximum for n in [*values, key])):
            raise ValueError("invalid bounded unsigned input")
        if task == IDS[0] and values != sorted(values):
            raise ValueError("expected ascending slice")
        cases[task].append((values, key))
    if not all(cases.values()):
        raise ValueError("missing cases")
    return Corpus(tasks, cases, digest)


def public_task(corpus, task_id, language):
    t = corpus.tasks[task_id]
    return {"task": task_id, "semantics": t["semantics"], "examples": t["examples"],
            "entry": t["entry"][language],
            "capabilities": ("Pure local arithmetic, control flow, slice reads and internal "
                             "helpers only. Rust: standalone ASCII no_std source with one "
                             "monomorphic public entry; no attributes, macros, strings, "
                             "lifetimes, block comments, imports or external modules. Noesis: "
                             "!N2 text with verified read-only inputs; no cells, schemas, "
                             "heap/arena, preconditions, external functions or slice writes.")}
