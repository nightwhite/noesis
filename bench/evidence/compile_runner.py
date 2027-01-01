"""Paired, fail-closed compile-to-runnable evidence. See COMPILE.md."""
import hashlib
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import stat
import struct
import subprocess
import time

from . import compile_fixtures as fx
from . import replay
from .validation import strict_json

LIMIT = 2**31


class Failure(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def clean_env():
    # No wrappers, RUSTFLAGS, cache env overrides, locale-dependent messages or
    # preload injection. PATH is captured and the actual tools are pinned at registration.
    return {"PATH": os.environ["PATH"], "LANG": "C", "LC_ALL": "C", "TZ": "UTC"}


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def invoke(cmd, cwd, deadline, stage, details):
    """Spawn and wait for the complete process. Charge the same cumulative member budget."""
    info = details[stage] = {"argv": cmd, "exit_code": None}
    left = deadline - time.monotonic()
    if left <= 0:
        raise Failure(stage+"_timeout", "member deadline exceeded before "+stage)
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=clean_env(), start_new_session=True, preexec_fn=limits,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        raise Failure(stage+"_error", str(exc)) from exc
    timed_out = False
    try:
        out, err = proc.communicate(timeout=max(0, deadline-time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
    end = time.monotonic_ns()
    info.update(exit_code=proc.returncode, stdout=out.decode(errors="backslashreplace"),
                stderr=err.decode(errors="backslashreplace"))
    if timed_out:
        raise Failure(stage+"_timeout", "member deadline exceeded during "+stage)
    return info, end


def executable(path):
    try:
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode) or not (st.st_mode & 0o111):
            raise ValueError("not a regular executable")
        with path.open("rb") as f:
            h = f.read(64)
            if h[:7] != b"\x7fELF\x02\x01\x01" or len(h) != 64:
                raise ValueError("not little-endian ELF64")
            kind, machine = struct.unpack_from("<HH", h, 16)
            entry, phoff = struct.unpack_from("<QQ", h, 24)
            size, count = struct.unpack_from("<HH", h, 54)
            if machine != 62 or not entry or size != 56 or not 0 < count <= 128:
                raise ValueError("invalid x86-64 executable header")
            f.seek(phoff)
            headers = [struct.unpack("<IIQQQQQQ", f.read(size)) for _ in range(count)]
            if not any(t==1 and fl&1 and va <= entry < va+mem for t,fl,_,va,_,_,mem,_ in headers):
                raise ValueError("no executable entry segment")
            if kind == 2:
                return "ELF64 x86-64 executable"
            if kind == 3 and any(p[0] == 3 for p in headers):
                return "ELF64 x86-64 dynamic PIE"
            raise ValueError("not executable or supported dynamic PIE")
    except (ValueError, OSError, struct.error) as exc:
        raise Failure("artifact_error", str(exc)) from exc


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(cache):
    return sum(p.is_file() for p in cache.rglob("*"))


def prepare(case, lang, variant, work):
    src = work/"src"
    root = fx.materialize(case["id"], lang, variant, src)
    facts = {p.relative_to(src).as_posix(): fingerprint(p) for p in src.rglob("*") if p.is_file()}
    if facts != case["trees"][lang][variant]:
        raise Failure("source_mismatch", "source hashes differ from frozen fixture")
    return root, facts


def command(lang, tool, work):
    root = work/"src"/("main.rs" if lang=="rust" else "main.noe")
    return fx.argv(lang, tool, root, work/"cache", work/"program")


def build(case, lang, variant, work, tool, deadline, details):
    _, facts = prepare(case, lang, variant, work)
    cache, out = work/"cache", work/"program"
    out.unlink(missing_ok=True)
    cmd = command(lang, tool, work)
    details.update(source_sha256=facts, cache_before_files=inventory(cache))
    start = time.monotonic_ns()
    driver, end = invoke(cmd, work, deadline, "build", details)
    details["build_wall_ns"] = end - start
    if driver["exit_code"] != 0:
        raise Failure("build_error", f"compiler exited {driver['exit_code']}")
    details["artifact_kind"] = executable(out)
    result, _ = invoke([str(out)], work, deadline, "program", details)
    oracle = {k:result[k] for k in ("exit_code", "stdout", "stderr")}
    actual = replay.digest(oracle)
    details["actual_sha256"] = actual
    if oracle != fx.behavior(case["exits"][int(variant=="edited")]):
        raise Failure("wrong_output", f"behavior differs: {oracle!r}")
    details["artifact_verified_ns"] = time.monotonic_ns()-start
    details["artifact_sha256"] = fingerprint(out)
    details["cache_after_files"] = inventory(cache)
    if not details["cache_after_files"]:
        raise Failure("cache_mismatch", "requested private cache was not populated")
    if lang == "noesis":
        match = re.search(r"target=x86_64-pc-linux-gnu, backend=llvm, cache=(hit|miss),", driver["stdout"])
        if not match:
            raise Failure("cache_mismatch", "expected Linux x86-64 LLVM and active disk cache")
        details["cache_label"] = match[1]
        if match[1]=="hit" and not details["cache_before_files"]:
            raise Failure("cache_mismatch", "reported hit from an empty cache")
    else:
        details["cache_label"] = "incremental files present; per-query hits unobserved"
    if time.monotonic() > deadline:
        raise Failure("member_timeout", "member budget exhausted")


def case_spec(case_id):
    return next(c for c in strict_json(fx.MANIFEST.read_bytes())["cases"] if c["id"]==case_id)


def member(case_id, lang, workspace, timeout_s, tool):
    if not 0 < timeout_s <= 120 or lang not in ("noesis", "rust"):
        raise ValueError("unsupported resource budget/language")
    deadline = time.monotonic() + timeout_s
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    (workspace/"cache").mkdir()
    tool = tool or shutil.which("rustc" if lang=="rust" else "noesis")
    if not tool:
        raise Failure("missing_tool", "compiler unavailable: "+lang)
    return case_spec(case_id), str(Path(tool).resolve()), workspace, deadline


def measure_build(case_id: str, language: str, scenario: str, workspace: Path, timeout_s: int, *, tool=None):
    details = {}
    row = {"status": "not_run", "reason": None, "elapsed_ns": None, "details": details}
    try:
        if scenario not in fx.MODES:
            raise ValueError("unknown scenario")
        case, tool, work, deadline = member(case_id, language, workspace, timeout_s, tool)
        row["command"] = command(language, tool, work)
        prepare(case, language, "base", work)
        if scenario.startswith("warm"):
            details["prime"] = {}
            build(case, language, "base", work, tool, deadline, details["prime"])
        build(case, language, "edited" if scenario.endswith("edit") else "base",
              work, tool, deadline, details)
        row.update(status="ok", elapsed_ns=details["artifact_verified_ns" if scenario.endswith("edit") else "build_wall_ns"])
    except (Failure, OSError, ValueError) as exc:
        row.update(status=getattr(exc, "status", "setup_error"), reason=str(exc))
    return row


def negative_control(case_id, language, workspace, timeout_s, *, tool=None):
    """Prime with a verified binary, then reject an invalid source with that same cache."""
    d = {"ok": False, "reason": None, "prime": {}}
    try:
        case, tool, work, deadline = member(case_id, language, workspace, timeout_s, tool)
        build(case, language, "base", work, tool, deadline, d["prime"])
        _, d["source_sha256"] = prepare(case, language, "invalid", work)
        out = work/"program"
        out.unlink()
        proc, _ = invoke(command(language,tool,work), work, deadline, "build", d)
        diag = proc["stderr"].lower()
        d["artifact_present"] = os.path.lexists(out)
        if not (proc["exit_code"] > 0 and not d["artifact_present"] and
                re.search(r"\bbool(?:ean)?\b", diag) and "i64" in diag and "expected" in diag):
            raise Failure("negative_failed", "invalid source did not yield an attributable type rejection and no artifact")
        d["ok"] = True
    except (Failure, OSError, ValueError) as exc:
        d["reason"] = str(exc)
    return d

