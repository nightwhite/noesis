"""Capture one registered run. Never retry a failed member or overwrite evidence."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import time
import uuid

from . import replay
from .preregister_runtime import (ROOT, FIXTURES, SIZES, DRIVER, file_sha, sha,
                                  source_hashes, profile, case_spec, frozen_corpus, build_corpus)
from .runtime_oracles import canonical, input_bytes, decode_block
from .validation import equal, strict_json, sha as is_hex_sha

LIMIT = 2**31
TIMEOUT = 30


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def execute(argv, cwd, timeout, *, bounded=False, clock=time.monotonic_ns):
    start = clock()
    proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True, preexec_fn=limits if bounded else None)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        raise subprocess.TimeoutExpired(argv, timeout, output=out, stderr=err)
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace"), clock()-start


class WorkerFailure(ValueError):
    def __init__(self, reason, details):
        super().__init__(reason)
        self.details = details


def measure(case, cmd, wd, source, golden, *, clock=time.monotonic_ns):
    # Read every input page before each side; then fresh driver process,
    # allocations/copy/reset and validation symmetric on both sides.
    if (wd/(case["id"]+".input")).read_bytes() != source:
        raise ValueError("input file drift")
    result = wd/"result.bin"
    result.unlink(missing_ok=True)
    code, stdout, stderr, wall = execute(cmd, wd, TIMEOUT, bounded=True, clock=clock)
    details = {"exit_code": code, "stdout": stdout, "stderr": stderr, "driver_wall_ns": wall}
    if code:
        raise WorkerFailure(f"driver exit {code}", details)
    try:
        info = strict_json(stdout)
        if result.stat().st_size > max(case["output_bytes"], len(source)*4+16384):
            raise ValueError("excessive driver output")
        output = result.read_bytes()
        if type(info["peak_rss_kib"]) is not int or info["peak_rss_kib"] < 0:
            raise ValueError("invalid peak RSS")
        if info["output_bytes"] != len(output):
            raise ValueError("driver output length mismatch")
        endpoint = wall if case["id"] == "csv" else info["kernel_ns"]
        if type(endpoint) is not int or endpoint <= 0:
            raise ValueError("nonpositive elapsed_ns")
        valid = output == golden
        if case["id"] == "lz4":
            try:
                valid = (decode_block(output,len(source)) == source) and valid
            except ValueError:
                valid = False
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise WorkerFailure(str(exc), details) from exc
    details["kernel_ns"] = info["kernel_ns"]
    return {"elapsed_ns": endpoint, "actual_sha256": sha(output), "peak_rss_kib": info["peak_rss_kib"],
            "output_bytes": len(output), "valid": valid, "details": details}


def capture_text(value):
    return value.decode(errors="replace") if isinstance(value,bytes) else value or ""


def collect(manifest, header, worker):
    context = replay.digest(header)
    for case,mode,phase,pair,order,lang in replay.keys(manifest,header):
        cmd = case["commands"][mode][lang]
        oracle = {"status": "not_run", "expected_sha256": case["oracles"][mode], "actual_sha256": None}
        metrics = {"peak_rss": {"unit":"KiB","scope":"post-exec Linux VmHWM; driver address-space lifetime, includes loader",
                                "value":None,"reason":"no worker report"},
                   "io": {"unit":"bytes","scope":"logical driver input plus output files; not physical disk I/O",
                          "value":None,"reason":"no worker report"}}
        tool = "rustc" if lang=="rust" else "noesis"
        row = {"type":"observation","run":header["run"],"context_sha256":context,
               "case":case["id"],"class":case["class"],"mode":mode,"phase":phase,"pair":pair,"order":order,
               "language":lang,"command":cmd,"backend":case["backends"][mode][lang],
               "tool_sha256":manifest["profile"]["tools"][tool]["sha256"],
               "elapsed_ns":None,"status":"not_run","reason":header["preflight"]["reason"],
               "oracle":oracle,"work_units":case["work_units"],"metrics":metrics,"details":{}}
        if header["preflight"]["ok"]:
            try:
                result=worker(case,cmd)
                ok=result["valid"] and result["actual_sha256"]==oracle["expected_sha256"]
                oracle.update(status="ok" if ok else "wrong",actual_sha256=result["actual_sha256"])
                row.update(status="ok" if ok else "wrong_output",reason=None if ok else "full bytes differ",
                           elapsed_ns=result["elapsed_ns"],details=result.get("details",{}))
                row["details"].update(input_bytes=case["input_bytes"],output_bytes=result["output_bytes"])
                metrics["peak_rss"].update(value=result["peak_rss_kib"],reason=None)
                metrics["io"].update(value=case["input_bytes"]+result["output_bytes"],reason=None)
            except subprocess.TimeoutExpired as exc:
                row.update(status="timeout",reason=f"worker exceeded {exc.timeout}s",
                           details={"stdout":capture_text(exc.stdout),"stderr":capture_text(exc.stderr)})
            except (OSError,ValueError) as exc:
                row.update(status="worker_error",reason=str(exc),details=getattr(exc,"details",{}))
        yield row


def git(*args):
    return subprocess.run(["git",*args],cwd=ROOT,check=True,capture_output=True).stdout


def preregistered_paths(path):
    top=Path(git("rev-parse","--show-toplevel").decode().strip())
    file=path.resolve().relative_to(top).as_posix()
    if git("show","HEAD:"+file)!=path.read_bytes():
        raise ValueError("manifest differs from commit")
    if git("status","--porcelain","--untracked-files=normal","--","."):
        raise ValueError("evidence toolchain or corpus is not clean and committed")
    return git("log","-1","--format=%H","--",str(path.resolve())).decode().strip()


def build_case(wd, argv, log):
    try:
        status,stdout,stderr,_=execute(argv,wd,120)
    except subprocess.TimeoutExpired as exc:
        log.append({"argv":argv,"status":"timeout","stdout":capture_text(exc.stdout),"stderr":capture_text(exc.stderr)})
        raise
    log.append({"argv":argv,"exit_code":status,"stdout":stdout,"stderr":stderr})
    if status:
        raise ValueError(f"build failed: {argv[0]} (see build.json)")
    if argv[0]=="./noesis" and "backend=llvm, cache=off," not in stdout:
        raise ValueError("unexpected Noesis backend/cache report (see build.json)")


def preflight_case(wd,cid,lang,cmd,golden,log,*,timeout=TIMEOUT):
    """Full behavior gate before sampling; retain logs even for a killed worker."""
    try:
        status,stdout,stderr,_=execute(cmd,wd,timeout,bounded=True)
    except subprocess.TimeoutExpired as exc:
        log.append({"stage":"behavior_preflight","argv":cmd,"status":"timeout",
                    "stdout":capture_text(exc.stdout),"stderr":capture_text(exc.stderr)})
        raise
    log.append({"stage":"behavior_preflight","argv":cmd,"exit_code":status,"stdout":stdout,"stderr":stderr})
    result=wd/"result.bin"
    if status or result.read_bytes()!=golden:
        raise ValueError(f"failed full behavior preflight: {cid}/{lang} exit {status}: {stderr}")
    result.unlink()


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    wd=args.out/"build"
    wd.mkdir()
    manifest=strict_json(args.manifest.read_bytes())
    got_profile,buildlog,inputs,goldens,artifact_digests=None,[],{},{},{}
    prereg=None
    runner_revision=None
    preflight={"ok":True,"reason":None}
    try:
        revision=git("rev-parse","HEAD").decode().strip()
        if not is_hex_sha(revision,40):
            raise ValueError("cannot resolve runner Git revision")
        runner_revision=revision
        prereg=preregistered_paths(args.manifest)
        if manifest["profile"].get("permitted_run_kind")!=args.mode:
            raise ValueError("run kind differs from registered permitted_run_kind")
        if manifest["protocol_sha256"]!=replay.PROTOCOL_DIGEST or not equal(manifest["corpus"],frozen_corpus()):
            raise ValueError("protocol or frozen corpus digest mismatch")
        if not equal(manifest["cases"],manifest["corpus"]["cases"]) or manifest["corpus"]["source_hashes"]!=source_hashes():
            raise ValueError("registered cases or source digest mismatch")
        if not equal(manifest["corpus"],build_corpus()):
            raise ValueError("input/expected data differs from frozen corpus")
        core,=manifest["profile"]["host"]["affinity"]
        got_profile=profile(args.noesis.resolve(),core,manifest["build_receipt"],args.mode)
        if not equal(got_profile,manifest["profile"]):
            raise ValueError("host or tool fingerprint differs: register a new manifest before timing")
        os.sched_setaffinity(0,{core})
        shutil.copyfile(FIXTURES/"driver.c",wd/"driver.c")
        # Use identical pinned CLI bits, do not substitute a newly built tool.
        shutil.copyfile(args.noesis.resolve(),wd/"noesis")
        os.chmod(wd/"noesis",0o755)
        if file_sha(wd/"noesis")!=manifest["profile"]["tools"]["noesis"]["sha256"]:
            raise ValueError("copied CLI digest mismatch")
        build_case(wd,DRIVER,buildlog)
        artifact_digests["driver"]=file_sha(wd/"driver")
        for case in manifest["cases"]:
            cid=case["id"]
            data=input_bytes(cid,SIZES[cid])
            golden=canonical(cid,data)
            inputs[cid],goldens[cid]=data,golden
            (wd/(cid+".input")).write_bytes(data)
            for lang,ext in (("rust",".rs"),("noesis",".noe")):
                shutil.copyfile(FIXTURES/(cid+ext),wd/(cid+ext))
                argv=case["build"][lang][:]
                if lang=="rust":
                    argv[0]=got_profile["tools"]["rustc"]["path"]
                build_case(wd,argv,buildlog)
                so=lang+"-"+cid+".so"
                artifact_digests[so]=file_sha(wd/so)
                preflight_case(wd,cid,lang,case["commands"]["execute"][lang],golden,buildlog)
    except (ValueError,OSError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        reason=str(exc)
        # A captured Git failure (e.g. container checkout ownership) must remain
        # an explicit failed provenance gate rather than an uncaught exception.
        stderr=capture_text(getattr(exc,"stderr",None)).strip()
        if stderr:
            reason+=": "+stderr
        preflight={"ok":False,"reason":reason}
    header={"type":"header","schema":replay.SCHEMA,"run":str(uuid.uuid4()),"track":"runtime","kind":args.mode,
            "protocol_sha256":replay.PROTOCOL_DIGEST,"manifest_sha256":file_sha(args.manifest),
            "timestamp":datetime.now(timezone.utc).isoformat(),"profile":manifest["profile"],
            "runner_revision":runner_revision,"manifest_revision":prereg,
            "artifact_sha256":artifact_digests,"preflight":preflight}
    (args.out/"build.json").write_text(json.dumps(buildlog,indent=2)+"\n")
    (args.out/"provenance.json").write_text(json.dumps({"header":header,"observed_profile":got_profile},indent=2)+"\n")
    rawfile=args.out/"samples.jsonl"
    with rawfile.open("x") as raw:
        def emit(record):
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=raw,flush=True)
        emit(header)
        for row in collect(manifest,header,lambda c,cmd: measure(c,cmd,wd,inputs[c["id"]],goldens[c["id"]])):
            emit(row)
    result=replay.reduce_run(manifest,header["manifest_sha256"],replay.read_jsonl(rawfile))
    (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"complete":result["complete"],"kind":args.mode,"preflight":preflight}))
    return 0 if result["complete"] else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--mode",choices=("smoke","full"),required=True)
    p.add_argument("--noesis",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    return run(p.parse_args())


if __name__=="__main__":
    raise SystemExit(main())
