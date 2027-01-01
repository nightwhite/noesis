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
IR_DRIVER_ARGS = ["-x","ir","-","--target=x86_64-pc-linux-gnu","-O3","-fno-unwind-tables",
                  "-fno-asynchronous-unwind-tables","-march=native","-mprefer-vector-width=512"]
# Identical at both pinned revisions. These are source facts, not measured data.
CARGO_HASHES = {
    "cargo_toml_sha256":"50b041a2f2805d206dc5879ee5392ea7415a0be3c43740a38de3a4a1d919fbc0",
    "cargo_lock_sha256":"a2e18f4f5a12f42eb34c7b21dcd1dc2790bd52b19e81f39e170561a0a4a85d96",
}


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
    srcpath = root/"main.noe"
    src = srcpath.read_bytes()
    mtime = srcpath.stat().st_mtime_ns
    if src != source(case,value):
        return dict(ok=False,reason="wrong_source")
    out = root/"out"
    out.unlink(missing_ok=True)
    env = dict(PATH=REG["runtime_path"], TMPDIR=str(root/"tmp"), HOME=str(root/"home"), LC_ALL="C")
    args = REG["build_argv"] + (["--no-cache"] if expected_status == "off" else [])
    row = dict(ok=False, source_sha256=digest(src), source_mtime_ns=mtime, expected_exit=value,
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
    if srcpath.is_file():
        row["source_after_sha256"] = file_hash(srcpath)
        row["source_after_mtime_ns"] = srcpath.stat().st_mtime_ns
    if "reason" not in row and (row.get("source_after_sha256") != row["source_sha256"]
                                or row.get("source_after_mtime_ns") != mtime):
        row["reason"] = "source_changed_during_build"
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
        srcpath = root/"main.noe"
        srcpath.write_bytes(source(case,17))
        prime = None
        if scenario != "cold":
            prime = attempt(cli, root, case, 17, "miss", timeout)
            if not prime["ok"]:
                return dict(ok=False, reason="prime_" + prime["reason"], prime=prime)
        if scenario == "edit":
            srcpath.write_bytes(source(case,29))
        row = attempt(cli, root, case, 29 if scenario == "edit" else 17,
                      REG["scenarios"][scenario], timeout)
        if prime is not None:
            row["prime"] = prime
            if row["ok"] and scenario in ("noop","off") and (
                    row["source_mtime_ns"] != prime["source_after_mtime_ns"]):
                row.update(ok=False,reason="source_rewritten")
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


def oracle(row, case, scenario):
    """Replay behavior/cache facts, not merely the producer's verdict or elapsed time."""
    expect = 29 if scenario == "edit" else 17
    status = REG["scenarios"][scenario]
    build, program = row.get("build",{}), row.get("program",{})
    before, after = row.get("cache_before",{}), row.get("cache_after",{})
    primed = scenario != "cold"
    if not (row.get("ok") is True and "reason" not in row
            and build.get("exit") == 0 and program.get("exit") == expect
            and program.get("stdout_bytes") == program.get("stderr_bytes") == 0
            and program.get("stdout_sha256") == program.get("stderr_sha256") == digest(b"")
            and row.get("source_sha256") == row.get("source_after_sha256") == digest(source(case, expect))
            and type(row.get("source_mtime_ns")) is int and row["source_mtime_ns"] >= 0
            and row["source_mtime_ns"] == row.get("source_after_mtime_ns")
            and re.fullmatch("[0-9a-f]{64}", row.get("artifact_sha256",""))
            and row.get("cache_status") == row.get("expected_cache") == status
            and row.get("expected_exit") == expect
            and before.get("final_entries") == int(primed)
            and before.get("runtime_objects") == int(primed and case=="runtime")
            and after.get("final_entries") == (2 if scenario=="edit" else 1)
            and after.get("runtime_objects") == int(case=="runtime")):
        return False
    if not primed:
        return "prime" not in row
    prime = row.get("prime",{})
    return (oracle(prime,case,"cold") and
            (scenario=="edit" or row["source_mtime_ns"]==prime["source_after_mtime_ns"]))


def capture(argv, **kwargs):
    return subprocess.run(argv, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=30, **kwargs).stdout.decode().strip()


def tool(path, env):
    line = capture([path,"--version"],env=env).splitlines()[0]
    # Keep version numbers, never arbitrary path-bearing banners.
    match = re.search(r"(?<!\d)\d+\.\d+(?:\.\d+)*", line)
    if not match:
        raise ValueError("missing_tool_version")
    return dict(name=path.name, version=match[0], sha256=file_hash(path),
                version_banner_sha256=digest(line.encode()))


def host_info():
    env = {"PATH":REG["runtime_path"], "LC_ALL":"C"}
    info = dict(os=platform.system(), arch=platform.machine(), kernel=platform.release(),
                python=platform.python_version(), affinity=sorted(os.sched_getaffinity(0)),
                ci=bool(os.environ.get("CI")))
    if info["os"] != "Linux" or info["arch"] != "x86_64" or len(info["affinity"]) != 1:
        raise ValueError("ineligible_platform_or_affinity")
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")
    fields = [{k.strip():v.strip() for k,v in (line.split(":",1) for line in block.splitlines()
                                               if ":" in line)} for block in cpu]
    record = next(d for d in fields if d.get("processor")==str(info["affinity"][0]))
    info.update(cpu=record["model name"], isa=record["flags"].split(),
                microcode=record.get("microcode"), libc=list(platform.libc_ver()))
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    info["as_limit"] = [soft,hard]
    if hard != resource.RLIM_INFINITY and hard < REG["per_process_address_limit_bytes"]:
        raise ValueError("insufficient_as_limit")
    for name in ("clang-18","clang-19","clang-17","clang-16","clang"):
        driver = shutil.which(name,path=env["PATH"])
        if driver:
            try:
                info["clang"] = tool(Path(driver),env)
            except subprocess.CalledProcessError:
                continue
            break
    else:
        raise ValueError("missing_clang")
    # Same host-target options as the registered Noesis drivers. Use clang's
    # expanded jobs to identify the selected linker, not whichever 'ld' is first.
    args = IR_DRIVER_ARGS
    trace = subprocess.run([driver,*args,"-###","-o","out"],stdin=subprocess.DEVNULL,
                           capture_output=True,env=env,timeout=30,check=True).stderr.decode()
    jobs = [shlex.split(line) for line in trace.splitlines() if line.lstrip().startswith('"')]
    if len(jobs) != 2 or "-cc1" not in jobs[0] or not Path(jobs[1][0]).is_absolute():
        raise ValueError("unsupported_driver_trace")
    info.update(ir_driver_args=args, effective_cpu=jobs[0][jobs[0].index("-target-cpu")+1],
                linker=tool(Path(jobs[1][0]),env),
                codegen=tool(Path(jobs[0][0]),env))
    return info


def rust_tools():
    # Select the active Rust toolchain once. Invoke real binaries from its
    # sysroot for both checkouts, not rustup proxies that select by directory.
    root = Path(capture(["rustc","--print","sysroot"]))
    paths = {n:root/"bin"/n for n in ("rustc","cargo")}
    env = dict(PATH=REG["runtime_path"], LC_ALL="C")
    facts = {n:tool(p,env) for n,p in paths.items()}
    cc = shutil.which("cc",path=env["PATH"])
    if not cc:
        raise ValueError("missing_release_cc")
    facts["cc"] = tool(Path(cc),env)
    return paths,facts


def build_release(tree, revision, work, paths, _unused=None):
    import tarfile
    import io
    if capture(["git","rev-parse","HEAD"],cwd=tree) != revision:
        raise ValueError("source_revision")
    # Export only the registered tree. No ignored files, target artifacts,
    # uncommitted source, inherited cargo wrappers, profile or flag overrides.
    root = work / revision
    root.mkdir()
    data = subprocess.run(["git","archive",revision],cwd=tree,check=True,capture_output=True,
                          timeout=120).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(root,filter="data")
    home = work/"cargo-home"
    home.mkdir(exist_ok=True)
    env = dict(PATH=f"{paths['rustc'].parent}:{REG['runtime_path']}",LC_ALL="C",
               HOME=str(home),CARGO_HOME=str(home), CARGO_NET_OFFLINE="true",
               RUSTC=str(paths["rustc"]))
    subprocess.run([paths["cargo"], *REG["release_argv"][1:]],cwd=root,env=env,
                   check=True,capture_output=True,timeout=1800)
    binpath = root/"target/release/noesis"
    if not elf_x86_exec(binpath):
        raise ValueError("invalid_release_cli")
    return binpath, dict(revision=revision, binary_sha256=file_hash(binpath),
                         cargo_lock_sha256=file_hash(root/"Cargo.lock"),
                         cargo_toml_sha256=file_hash(root/"Cargo.toml"))


def fixture_fingerprints():
    return {c:{str(n):digest(source(c,n)) for n in (17,29)} for c in REG["fixtures"]}


def freeze(mode, host_class, host, builds, problems):
    return dict(registration=REG, registration_sha256=file_hash(REG_FILE),
                runner_sha256=file_hash(Path(__file__)), mode=mode, host_class=host_class,
                host=host, builds=builds, preparation_failures=problems,
                fixture_sha256=fixture_fingerprints())


def preflight(bins, scratch):
    # Per-role edit covers a verified base miss/17 and an edited miss/29.
    return {side:{c:member(cli,c,"edit",scratch) for c in REG["fixtures"]}
            for side,cli in bins.items()}


def checks_ok(checks):
    return set(checks)==set(REG["refs"]) and all(
        set(checks[s])==set(REG["fixtures"]) and
        all(oracle(row,c,"edit") for c,row in checks[s].items()) for s in checks)


def group_keys():
    return ((ref,c,s) for ref in ("historical","correct") for c in REG["fixtures"]
            for s in REG["scenarios"])


def collect(manifest, bins, scratch, out):
    write_json(out/"manifest.json",manifest)  # durable BEFORE any fixture executions
    mh = file_hash(out/"manifest.json")
    checks = {} if manifest["preparation_failures"] else preflight(bins,scratch)
    write_json(out/"preflight.json",checks)
    go = not manifest["preparation_failures"] and checks_ok(checks)
    with (out/"samples.jsonl").open("x",buffering=1) as log:
        for ref,c,s in group_keys():
            for phase,pair,pos,side in schedule(manifest["mode"]):
                role = ref if side=="R" else "candidate"
                row = member(bins[role],c,s,scratch) if go else dict(
                    ok=False,reason="blocked_by_preparation" if manifest["preparation_failures"]
                    else "blocked_by_preflight")
                row.update(reference=ref,fixture=c,scenario=s,pair=pair,phase=phase,
                           position=pos,side=side,revision=REG["refs"][role],manifest_sha256=mh)
                log.write(json.dumps(row, sort_keys=True)+"\n")


def is_hash(value):
    return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{64}",value) is not None


def nonempty(value):
    return isinstance(value,str) and bool(value.strip())


def tool_facts_ok(facts):
    return (isinstance(facts,dict) and nonempty(facts.get("name"))
            and isinstance(facts.get("version"),str)
            and re.fullmatch(r"\d+\.\d+(?:\.\d+)*",facts["version"]) is not None
            and is_hash(facts.get("sha256")) and is_hash(facts.get("version_banner_sha256")))


def host_metadata_ok(host, classification):
    if not isinstance(host,dict) or classification not in ("shared","dedicated"):
        return False
    affinity,isa,libc,limit = (host.get(k) for k in ("affinity","isa","libc","as_limit"))
    if not (host.get("os")=="Linux" and host.get("arch")=="x86_64"
            and all(nonempty(host.get(k)) for k in ("kernel","python","cpu","effective_cpu"))
            and isinstance(affinity,list) and len(affinity)==1
            and type(affinity[0]) is int and affinity[0]>=0
            and isinstance(isa,list) and "lm" in isa and all(nonempty(flag) for flag in isa)
            and "microcode" in host and (host["microcode"] is None or nonempty(host["microcode"]))
            and isinstance(libc,list) and len(libc)==2 and all(nonempty(v) for v in libc)
            and isinstance(limit,list) and len(limit)==2
            and all(type(v) is int and v>=-1 for v in limit)
            and (limit[1]==-1 or (0<=limit[0]<=limit[1] and
                                  limit[1]>=REG["per_process_address_limit_bytes"]))
            and type(host.get("ci")) is bool and host.get("ir_driver_args")==IR_DRIVER_ARGS
            and all(tool_facts_ok(host.get(k)) for k in ("clang","linker","codegen"))):
        return False
    if classification=="dedicated" and (host["ci"] or "hypervisor" in isa):
        return False
    release = host.get("release_tools")
    return (isinstance(release,dict) and set(release)=={"cargo","rustc","cc"}
            and all(tool_facts_ok(t) for t in release.values()))


def build_metadata_ok(builds):
    return (isinstance(builds,dict) and set(builds)==set(REG["refs"]) and all(
        isinstance(builds[r],dict) and builds[r].get("revision")==revision
        and is_hash(builds[r].get("binary_sha256"))
        and all(builds[r].get(k)==h for k,h in CARGO_HASHES.items())
        for r,revision in REG["refs"].items())
        and builds["candidate"]==builds["correct"])


def replay(out):
    m = json.loads((out/"manifest.json").read_bytes())
    mh = file_hash(out/"manifest.json")
    checks = json.loads((out/"preflight.json").read_bytes())
    mode = m["mode"]
    reasons = list(m["preparation_failures"])
    if not checks_ok(checks):
        reasons.append("preflight")
    if not host_metadata_ok(m.get("host"),m.get("host_class")):
        reasons.append("invalid_host_metadata")
    if not build_metadata_ok(m.get("builds")):
        reasons.append("invalid_build_metadata")
    if m.get("fixture_sha256") != fixture_fingerprints():
        reasons.append("invalid_fixture_metadata")
    if (m["registration"] != REG or m["registration_sha256"] != file_hash(REG_FILE)
            or m["runner_sha256"] != file_hash(Path(__file__))):
        reasons.append("protocol_drift")
    seal_path = out/"completion.json"
    if not seal_path.exists():
        reasons.append("no_completion_seal")
    else:
        seal = json.loads(seal_path.read_bytes())
        if not seal["stable"] or any(file_hash(out/name)!=seal["sha256"].get(name)
                                     for name in ("manifest.json","preflight.json","samples.jsonl")):
            reasons.append("drift_or_modified_raw")
    groups = {k:[] for k in group_keys()}
    for line in (out/"samples.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
            key = (row["reference"],row["fixture"],row["scenario"])
            group = groups[key]
            role = row["reference"] if row["side"]=="R" else "candidate"
            if (row["manifest_sha256"] != mh or row["revision"] != REG["refs"][role]
                    or not oracle(row,key[1],key[2])):
                row["ok"] = False
            group.append(row)
        except (KeyError,ValueError,TypeError):
            reasons.append("malformed_raw")
    eligible = not reasons and mode=="full" and m["host_class"]=="dedicated"
    result = {}
    for (ref,c,s),rows in groups.items():
        if reasons:
            result[f"{ref}/{c}/{s}"] = dict(valid=False,observed_members=len(rows),
                                           expected_members=sum(REG[mode])*2)
        else:
            result[f"{ref}/{c}/{s}"] = cohort(rows,mode,ref,s,eligible=eligible)
    valid = not reasons and all(g["valid"] for g in result.values())
    summary = dict(valid=valid, gate_eligible=valid and eligible, reasons=reasons,
                   cohorts=result, mode=mode, host_class=m["host_class"],
                   notice="No automatic gate clearance. Independent replay/reproduction required.")
    write_json(out/"summary.json",summary)
    return summary


def seal(out, stable):
    write_json(out/"completion.json",dict(stable=stable,sha256={
        name:file_hash(out/name) for name in ("manifest.json","preflight.json","samples.jsonl")}))


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action",required=True)
    run = sub.add_parser("run")
    for side in ("historical","correct"):
        run.add_argument(f"--{side}-tree",type=Path,required=True)
    run.add_argument("--mode",choices=("smoke","full"),required=True)
    run.add_argument("--host-class",choices=("shared","dedicated"),required=True,
                     help="dedicated attests exclusive idle hardware; cloud and shared use shared")
    run.add_argument("--out",type=Path,required=True)
    sub.add_parser("replay").add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    out = args.out.resolve()
    if args.action == "replay":
        return 0 if replay(out)["valid"] else 1
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        errors, bins, builds, host = [], {}, {}, {}
        try:
            os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
            host = host_info()
            if args.host_class=="dedicated" and (host["ci"] or "hypervisor" in host["isa"]):
                raise ValueError("shared_host_cannot_attest_dedicated")
            paths,host["release_tools"] = rust_tools()
            for ref in ("historical","correct"):
                bins[ref],builds[ref] = build_release(getattr(args,ref+"_tree"),REG["refs"][ref],
                                                      work,paths)
            bins["candidate"],builds["candidate"] = bins["correct"],builds["correct"]
            if not host_metadata_ok(host,args.host_class) or not build_metadata_ok(builds):
                raise ValueError("invalid_provenance_metadata")
        except (OSError,ValueError,subprocess.SubprocessError,AttributeError) as exc:
            # Never publish raw paths, commands or environment from an exception.
            errors.append(str(exc) if type(exc) is ValueError and re.fullmatch("[a-z_]+",str(exc))
                          else type(exc).__name__)
        manifest = freeze(args.mode,args.host_class,host,builds,errors)
        collect(manifest,bins,work,out)
        stable = False
        if not errors:
            try:
                observed = host_info()
                _,observed["release_tools"] = rust_tools()
                stable = (host == observed and all(file_hash(p)==builds[r]["binary_sha256"]
                                                   for r,p in bins.items()))
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
        seal(out,stable)
        return 0 if replay(out)["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
