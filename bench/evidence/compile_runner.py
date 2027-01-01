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
    if result["exit_code"] < 0:
        raise Failure("program_error", f"artifact terminated by signal {-result['exit_code']}")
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
        invalid_tree = case["trees"][language]["invalid"]
        leaf, = (name for name, digest in invalid_tree.items() if case["trees"][language]["base"][name] != digest)
        module = Path(leaf).stem
        if language == "rust":
            location = re.search(r"(?m)^\s*--> .*?/" + re.escape(leaf) + r":\d+:\d+", diag)
        else:
            # Baseline N3 lowerer namespaces imported functions; do not credit an
            # unrelated bool/i64 error from the root or another dependency.
            fn = "main" if module=="main" else module+"__"+module+"_fn"
            location = f"in `fn {fn}`" in diag
        if not (proc["exit_code"] > 0 and not d["artifact_present"] and location and
                re.search(r"\bbool(?:ean)?\b", diag) and "i64" in diag and "expected" in diag):
            raise Failure("negative_failed", "invalid source did not yield an attributable type rejection and no artifact")
        d["ok"] = True
    except (Failure, OSError, ValueError) as exc:
        d["reason"] = str(exc)
    return d

def collect(manifest, header, scratch, tools, worker=measure_build):
    from tempfile import TemporaryDirectory
    context = replay.digest(header)
    for case,mode,phase,pair,order,lang in replay.keys(manifest,header):
        with TemporaryDirectory(prefix=f"{case['id']}-{mode}-{phase}-{pair}-{lang}-",dir=scratch) as tmp:
            work=Path(tmp)/"member"
            profile=header.get("profile") or {}
            expected=case["oracles"][mode]
            row={"type":"observation","run":header["run"],"context_sha256":context,"case":case["id"],
                 "class":case["class"],"mode":mode,"phase":phase,"pair":pair,"order":order,"language":lang,
                 "backend":case["backends"][mode][lang],"work_units":case["work_units"],
                 "tool_sha256":profile.get("tools",{}).get("rustc" if lang=="rust" else "noesis",{}).get("sha256"),
                 "command":command(lang,tools[lang],work),"elapsed_ns":None,"status":"not_run",
                 "reason":header["preflight"]["reason"],"details":{},
                 "metrics":{k:{"value":None,"reason":"per-member compiler tree counters not collected",
                               "unit":unit,"scope":"build and descendants"}
                            for k,unit in (("io","bytes"),("peak_rss","KiB"))},
                 "oracle":{"status":"not_run","expected_sha256":expected,"actual_sha256":None}}
            if header["preflight"]["ok"]:
                measured=worker(case["id"],lang,mode,work,120,tool=tools[lang])
                row.update(measured)
                actual=row["details"].get("actual_sha256")
                ok=row["status"]=="ok" and actual==expected
                if not ok and row["status"]=="ok":
                    row.update(status="wrong_output",reason="registered oracle mismatch",elapsed_ns=None)
                row["oracle"].update(status="ok" if ok else "failed",actual_sha256=actual)
            yield row


def git(*args):
    return subprocess.run(["git",*args],cwd=fx.MANIFEST.parent,check=True,capture_output=True).stdout


def commit_for(manifest):
    root=Path(git("rev-parse","--show-toplevel").decode().strip())
    path=manifest.resolve().relative_to(root).as_posix()
    if git("status","--porcelain","--untracked-files=normal","--",str(root/"bench/evidence")):
        raise ValueError("evidence tools/registration must be clean and committed")
    if git("show","HEAD:"+path)!=manifest.read_bytes():
        raise ValueError("registration must match committed file")
    return git("log","-1","--format=%H","--",str(manifest.resolve())).decode().strip()


def untimed(record):
    """Preflight records cannot be mistaken for scored timing samples."""
    return {k:(untimed(v) if isinstance(v,dict) else v) for k,v in record.items() if not k.endswith("_ns")}


def preflights(cases, tools, scratch):
    from tempfile import TemporaryDirectory
    log=[]
    for case in cases:
        for lang in ("rust","noesis"):
            for check in ("base","edited","invalid_after_valid"):
                with TemporaryDirectory(dir=scratch) as tmp:
                    work=Path(tmp)/"probe"
                    if check=="invalid_after_valid":
                        d=negative_control(case["id"],lang,work,120,tool=tools[lang])
                        ok=d["ok"]
                    else:
                        d=measure_build(case["id"],lang,"clean" if check=="base" else "cold_edit",
                                        work,120,tool=tools[lang])
                        ok=d["status"]=="ok"
                    log.append({"case":case["id"],"language":lang,"check":check,"ok":ok,"result":untimed(d)})
    return log


def run(args):
    from datetime import datetime, timezone
    import json
    import uuid
    from . import compile_registration as reg
    from .validation import equal, profile_errors, sha
    args.out.mkdir(parents=True,exist_ok=False)
    manifest=strict_json(args.manifest.read_bytes())
    corpus=fx.corpus()
    scratch=args.out/"work"
    scratch.mkdir()
    paths={"rust":str(args.rustc.absolute()),"noesis":str(args.noesis.absolute())}
    observed=None
    controls=[]
    registered_cases=corpus["cases"]
    prereg=None
    runner_revision=None
    check={"ok":False,"reason":"registration not verified"}
    try:
        revision = git("rev-parse","HEAD").decode().strip()
        if not sha(revision,40):
            raise ValueError("cannot resolve runner Git revision")
        runner_revision = revision
        if (manifest.get("schema")!="noesis.compile-registration/1" or
                not equal(manifest["registration_required"],False)):
            raise ValueError("unregistered host: freeze and commit an approved compile host registration first")
        if (not equal(strict_json(fx.MANIFEST.read_bytes()),corpus) or
                not equal(manifest.get("corpus_sha256"),fingerprint(fx.MANIFEST)) or
                not all(equal(manifest.get(k),v) for k,v in corpus.items() if k not in ("schema","profile","registration_required","cases"))):
            raise ValueError("registered corpus or protocol differs")
        prereg=commit_for(args.manifest)
        profile=manifest["profile"]
        if not equal(manifest["cases"],reg.bound_cases(corpus,profile)):
            raise ValueError("registered cases or exact compiler paths differ")
        registered_cases=manifest["cases"]
        errors=profile_errors(profile,106)
        if errors:
            raise ValueError("; ".join(errors))
        if profile["permitted_run_kind"]!=args.mode:
            raise ValueError("requested mode differs from committed host registration")
        cpu,=profile["host"]["affinity"]
        os.sched_setaffinity(0,{cpu})
        def current():
            return reg.host_profile(args.noesis,args.rustc,manifest["receipt"],cpu,args.mode)
        observed=current()
        if not equal(profile,observed):
            raise ValueError("host, compiler, source or build receipt differs from registration")
        paths["rust"]=observed["tools"]["rustc"]["path"]
        paths["noesis"]=observed["tools"]["noesis"]["path"]
        controls=preflights(corpus["cases"],paths,scratch)
        failed=[f"{x['case']}/{x['language']}/{x['check']}" for x in controls if not x["ok"]]
        if failed:
            raise ValueError("failed untimed controls: "+", ".join(failed))
        check={"ok":True,"reason":None}
    except (OSError,ValueError,TypeError,KeyError,ImportError,subprocess.SubprocessError) as exc:
        reason=str(exc)
        stderr=getattr(exc,"stderr",None)
        if stderr:
            reason += ": " + (stderr.decode(errors="replace") if isinstance(stderr,bytes) else str(stderr)).strip()
        check={"ok":False,"reason":reason}
    header={"type":"header","schema":replay.SCHEMA,"track":"compile","kind":args.mode,"run":str(uuid.uuid4()),
            "timestamp":datetime.now(timezone.utc).isoformat(),"runner_revision":runner_revision,
            "manifest_sha256":fingerprint(args.manifest),"manifest_revision":prereg,"protocol_sha256":replay.PROTOCOL_DIGEST,
            "profile":manifest.get("profile"),"preflight":check}
    (args.out/"controls.json").write_text(json.dumps(controls,indent=2)+"\n")
    (args.out/"provenance.json").write_text(json.dumps({"header":header,"observed_profile":observed},indent=2)+"\n")
    (args.out/"manifest.json").write_bytes(args.manifest.read_bytes())
    raw=args.out/"samples.jsonl"
    with raw.open("x") as f:
        def emit(record):
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=f,flush=True)
        emit(header)
        for row in collect({"cases":registered_cases},header,scratch,paths):
            emit(row)
        if check["ok"]:
            try:
                if not equal(observed,current()):
                    raise ValueError("host/tool/receipt changed during collection")
            except (OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError) as exc:
                # The common replay treats unexpected records as global failures,
                # retaining every raw member without replacing or relabeling it.
                emit({"type":"run_error","status":"profile_drift","reason":str(exc)})
    summary=replay.reduce_run(manifest,header["manifest_sha256"],replay.read_jsonl(raw))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({"complete":summary["complete"],"preflight":check,"kind":args.mode}))
    return 0 if summary["complete"] else 1


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","noesis","rustc","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--mode",choices=["smoke","full"],required=True)
    return run(p.parse_args())


if __name__=="__main__":
    raise SystemExit(main())
