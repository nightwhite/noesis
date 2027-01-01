"""Release-only cache latency diagnostic for issue #131 (Python stdlib, Linux x86-64).

python3 -m bench.evidence.cache_latency run --historical-tree H --correct-tree C \
    --mode smoke --host-class shared --out NEW_DIR
python3 -m bench.evidence.cache_latency replay --out NEW_DIR

H and C are clean, detached or branch checkouts of the exact registered revisions.
Run builds each distinct CLI once (including the A/A control). This can be expensive.
The evidence directory is new, never reused. A failed or interrupted run is retained;
do not replace missing observations or publish ratios for an incomplete cohort.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import resource
import shlex
import shutil
import signal
from statistics import median
import subprocess
import tempfile
import time

REG_FILE = Path(__file__).with_name("cache_latency_v1.json")
REG = json.loads(REG_FILE.read_bytes())
SIDES = {"C": "candidate", "R": "reference"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def source(case, value):
    return REG["fixtures"][case].replace("const 17", f"const {value}").encode()


def orders(n):
    # Shuffle a balanced block, never choose an independent coin for each pair.
    result = (["CR", "RC"] * ((n + 1) // 2))[:n]
    random.Random(REG["seed"]).shuffle(result)
    return result


def schedule(mode):
    for phase, count in zip(("warmup", "measured"), REG[mode]):
        for pair, order in enumerate(orders(count)):
            for position, side in enumerate(order):
                yield phase, pair, position, side


def cache_state(root):
    return dict(final_entries=sum(1 for _ in (root/"cache").rglob("meta.txt")),
                runtime_objects=sum(1 for _ in (root/"tmp/noesis_rt_cache").glob("*.o")))


def child_limits():
    limit = REG["per_process_address_limit_bytes"]
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = min(limit, hard) if hard != resource.RLIM_INFINITY else limit
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def command(argv, root, env, budget):
    """No shell; kill descendants on timeout even if the group leader exited."""
    start = time.perf_counter_ns()
    try:
        p = subprocess.Popen(argv, cwd=root, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             start_new_session=True, preexec_fn=child_limits)
    except OSError:
        return "spawn", None, b"", b"", start, time.perf_counter_ns()
    try:
        stdout, stderr = p.communicate(timeout=max(0, budget - (time.perf_counter_ns()-start)/1e9))
        state = "exited"
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = p.communicate()
        state = "timeout"
    return state, p.returncode, stdout, stderr, start, time.perf_counter_ns()


def streams(exit_code, out, err):
    # Preserve sizes/digests and structured exit/status without publishing
    # private paths or arbitrary diagnostics from the tools running on the host.
    return dict(exit=exit_code, stdout_bytes=len(out), stderr_bytes=len(err),
                stdout_sha256=digest(out), stderr_sha256=digest(err))


def elf_x86_exec(path):
    if path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK):
        return False
    with path.open("rb") as f:
        header = f.read(64)
    return (len(header) == 64 and header[:7] == b"\x7fELF\x02\x01\x01"
            and int.from_bytes(header[16:18], "little") in (2, 3)
            and int.from_bytes(header[18:20], "little") == 62
            and int.from_bytes(header[24:32], "little") != 0)


def attempt(cli, root, case, value, expected_status, timeout):
    src = source(case, value)
    (root/"main.noe").write_bytes(src)
    out = root/"out"
    out.unlink(missing_ok=True)
    env = dict(PATH=REG["runtime_path"], TMPDIR=str(root/"tmp"), HOME=str(root/"home"), LC_ALL="C")
    args = REG["build_argv"] + (["--no-cache"] if expected_status == "off" else [])
    row = dict(ok=False, source_sha256=digest(src), expected_exit=value,
               expected_cache=expected_status, cache_before=cache_state(root))
    state, rc, stdout, stderr, start, built = command([cli, *args], root, env, timeout)
    row.update(build=streams(rc, stdout, stderr), build_wall_ns=built-start)
    matches = re.findall(rb"backend=llvm, cache=(hit|miss|off),", stdout)
    status = matches[0].decode() if len(matches) == 1 else None
    row["cache_status"] = status
    if state != "exited":
        row["reason"] = "build_" + state
    elif rc:
        row["reason"] = "build_exit"
    elif not elf_x86_exec(out):
        row["reason"] = "artifact"
    else:
        remaining = timeout - (time.perf_counter_ns()-start)/1e9
        state, rc, stdout, stderr, _, _ = command(["./out"], root, env, remaining)
        correct = (state == "exited" and rc == value and not stdout and not stderr)
        row["artifact_verified_ns"] = time.perf_counter_ns() - start
        row.update(program=streams(rc, stdout, stderr), artifact_sha256=file_hash(out))
        if not correct:
            row["reason"] = "behavior" if state == "exited" else "program_" + state
        elif status != expected_status:
            row["reason"] = "cache_status"
    row["cache_after"] = cache_state(root)
    if "reason" not in row:
        after = row["cache_after"]
        if bool(after["runtime_objects"]) != (case == "runtime") or not after["final_entries"]:
            row["reason"] = "cache_contents"
        elif expected_status in ("hit","off") and row["cache_before"] != after:
            row["reason"] = "cache_changed"
    row["ok"] = "reason" not in row
    return row


def member(cli, case, scenario, scratch, timeout=REG["timeout_s"]):
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        root = Path(d).resolve()
        for name in ("tmp", "home", "cache"):
            (root/name).mkdir()
        prime = None
        if scenario != "cold":
            prime = attempt(cli, root, case, 17, "miss", timeout)
            if not prime["ok"]:
                return dict(ok=False, reason="prime_" + prime["reason"], prime=prime)
        row = attempt(cli, root, case, 29 if scenario == "edit" else 17,
                      REG["scenarios"][scenario], timeout)
        if prime is not None:
            row["prime"] = prime
        return row


def quantile(values, q):
    xs = sorted(values)
    i = (len(xs)-1)*q
    low, high = math.floor(i), math.ceil(i)
    return xs[low] + (xs[high]-xs[low])*(i-low)


def gate(reference, scenario, r50, r95, c50, c95):
    def budget(base, key):
        factor, additive = REG[key]
        return max(base*factor, base+additive)
    if reference == "historical" and scenario == "noop":
        ok = c50 <= budget(r50, "warm_p50") and c95 <= budget(r95, "warm_p95")
        return "within_budget" if ok else "over_budget"
    if reference == "correct" and scenario != "noop":
        return "owner_disposition" if c50 > budget(r50, "other_p50") else "within_budget"
    return "descriptive"


def endpoint_stats(c, r):
    diff = [a-b for a,b in zip(c,r)]
    ratio = [a/b for a,b in zip(c,r)]
    rng = random.Random(REG["seed"])
    ds, rs = [], []
    for _ in range(REG["bootstrap_resamples"]):
        indices = rng.choices(range(len(c)), k=len(c))
        ds.append(median(diff[i] for i in indices))
        rs.append(median(ratio[i] for i in indices))
    def pct(xs):
        return {f"p{p}": quantile(xs,p/100) for p in (50,95,99)}
    return dict(candidate_ns=pct(c), reference_ns=pct(r), candidate_minus_reference_ns=diff,
                candidate_over_reference=ratio,
                median_difference_ci95_ns=[quantile(ds,.025),quantile(ds,.975)],
                median_ratio_ci95=[quantile(rs,.025),quantile(rs,.975)])


def cohort(rows, mode, reference, scenario, *, eligible=False):
    expected = list(schedule(mode))
    keys = [(r.get("phase"),r.get("pair"),r.get("position"),r.get("side")) for r in rows]
    valid = (Counter(expected) == Counter(keys) and all(
        r.get("ok") is True and all(type(r.get(e)) is int and r[e]>0 for e in REG["endpoints"])
        and r["artifact_verified_ns"] >= r["build_wall_ns"] for r in rows))
    result = dict(valid=valid, expected_members=len(expected), observed_members=len(rows),
                  failed_members=sum(not r.get("ok") for r in rows),
                  performance_evidence=valid and mode=="full" and eligible)
    if not valid:
        return result
    measured = {(r["pair"],r["side"]):r for r in rows if r["phase"]=="measured"}
    for e in REG["endpoints"]:
        c,r = ([measured[(i,s)][e] for i in range(REG[mode][1])] for s in ("C","R"))
        result[e] = endpoint_stats(c,r)
    if result["performance_evidence"]:
        b = result["build_wall_ns"]
        r,c = b["reference_ns"],b["candidate_ns"]
        result["budget_observation"] = gate(reference,scenario,r["p50"],r["p95"],c["p50"],c["p95"])
    return result
