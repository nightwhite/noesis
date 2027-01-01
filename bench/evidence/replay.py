"""Runner-independent paired evidence reducer. Only consumes a manifest and raw JSONL."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from .pairing import schedule
from .validation import obj, text, sha, integer, equal, timestamp, manifest_cases, profile_errors, strict_json

PROTOCOL_FILE = Path(__file__).with_name("v1") / "protocol.json"
PROTOCOL = json.loads(PROTOCOL_FILE.read_bytes())
PROTOCOL_DIGEST = hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest()
SCHEMA = PROTOCOL["schema"]


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def keys(manifest, header):
    """Yield (case dict, mode, phase, 0-based pair, 0-based order, language)."""
    plan = PROTOCOL["plans"][header["kind"]]
    for case in manifest["cases"]:
        for mode in case["modes"]:
            for phase in ("warmup", "measured"):
                seed = PROTOCOL["pairing_seed"] + (phase == "warmup")
                for pair, sides in enumerate(schedule(plan[phase], seed)):
                    for order, language in enumerate(sides):
                        yield case, mode, phase, pair, order, language


def stats(seq):
    ordered = sorted(seq)
    return {"n": len(seq), "min": ordered[0], "max": ordered[-1], **{
        f"p{p}": ordered[math.ceil(len(seq)*p/100)-1] for p in (50,95,99)}}


def envelope_errors(manifest, manifest_sha, header):
    expected = {"schema": SCHEMA, "type": "header", "track": manifest.get("track"),
                "manifest_sha256": manifest_sha, "protocol_sha256": PROTOCOL_DIGEST,
                "profile": manifest.get("profile")}
    errors = [f"header mismatch: {k}" for k,v in expected.items() if not equal(header.get(k),v)]
    if manifest.get("track") not in ("runtime","compile"):
        errors.append("invalid manifest track")
    if not text(header.get("run")):
        errors.append("invalid header.run")
    if not timestamp(header.get("timestamp")):
        errors.append("invalid header.timestamp")
    for k in ("runner_revision","manifest_revision"):
        if not sha(header.get(k),40):
            errors.append("invalid header."+k)
    errors.extend(profile_errors(manifest.get("profile"),PROTOCOL["pairing_seed"]))
    # Optional, additive registration constraint. Legacy/compile manifests without
    # this field retain the reviewed v1 contract.
    profile=obj(manifest.get("profile"))
    if "permitted_run_kind" in profile:
        kind=profile["permitted_run_kind"]
        if kind not in ("smoke","full") or not equal(kind,header.get("kind")):
            errors.append("run kind differs from registered permitted_run_kind")
    preflight = obj(header.get("preflight"))
    if preflight.get("ok") is not True or "reason" not in preflight or preflight.get("reason") is not None:
        errors.append("preflight: " + str(preflight.get("reason") or "not verified"))
    return errors


def command_matches(template, argv):
    """Literal argv except absolute paths at preregistered {path} substitutions."""
    if not isinstance(argv,list) or len(argv) != len(template):
        return False
    for pattern, arg in zip(template,argv):
        parts = pattern.split("{path}")
        if not isinstance(arg,str) or not re.fullmatch(r"/[^\0]*?".join(map(re.escape,parts)), arg):
            return False
    return True


def member_errors(row, header, context, case, mode, order, lang):
    tool = "rustc" if lang=="rust" else "noesis"
    compiler = obj(obj(obj(header.get("profile")).get("tools")).get(tool))
    fixed = {"type":"observation","context_sha256":context,"run":header.get("run"),
             "class":case["class"],"order":order,"work_units":case["work_units"],
             "backend":case["backends"][mode][lang],"tool_sha256":compiler.get("sha256")}
    errors = [f"mismatch: {k}" for k,v in fixed.items() if not equal(row.get(k),v)]
    if not command_matches(case["commands"][mode][lang],row.get("command")):
        errors.append("command mismatch")
    if not isinstance(row.get("details"),dict):
        errors.append("missing execution metadata")
    if row.get("status")!="ok" or "reason" not in row or row.get("reason") is not None:
        errors.append(f"{row.get('status')}: {row.get('reason')}")
    if not integer(row.get("elapsed_ns"),1):
        errors.append("missing or invalid elapsed_ns")
    oracle = obj(row.get("oracle"))
    expected = case["oracles"][mode]
    if (oracle.get("status")!="ok" or oracle.get("expected_sha256")!=expected or oracle.get("actual_sha256")!=expected):
        errors.append("failed or unavailable oracle")
    metrics=obj(row.get("metrics"))
    for name in ("peak_rss","io"):
        entry = obj(metrics.get(name))
        v = entry.get("value")
        if not ("value" in entry and text(entry.get("unit")) and text(entry.get("scope")) and
                ((integer(v) and entry.get("reason") is None) or
                 (v is None and text(entry.get("reason"))))):
            errors.append(f"invalid metric: {name}")
    if header.get("track") == "compile":
        from .compile_replay import compile_member_errors
        errors.extend(compile_member_errors(row, header, mode))
    return errors


@dataclass(frozen=True)
class BadLine:
    reason: str


def reduce_run(manifest, manifest_digest, records):
    by_key, results, rejected = defaultdict(list), [], []
    manifest = obj(manifest)
    header = obj(records[0]) if records else {}
    errors = envelope_errors(manifest,manifest_digest,header)
    if records and isinstance(records[0],BadLine):
        errors.append("invalid header at line 1: "+records[0].reason)
    cases,bad_cases,registration_errors = manifest_cases(manifest)
    errors.extend(registration_errors)
    kind = header.get("kind")
    known_kind = isinstance(kind,str) and kind in PROTOCOL["plans"]
    if not known_kind:
        errors.append("missing/unknown run kind")
    members = list(keys({"cases":cases},header)) if known_kind else []
    expected_order = {(c["id"],m,ph,p,lang):i for i,(c,m,ph,p,_,lang) in enumerate(members)}
    context = digest(header)
    prior = -1
    # Parse each row independently. Malformed lines, unknown keys, and non-success
    # statuses remain visible instead of aborting the reducer.
    for n,raw in enumerate(records[1:],2):
        row = obj(raw)
        k = tuple(row.get(f) for f in ("case","mode","phase","pair","language"))
        if isinstance(raw,BadLine):
            reason = f"invalid JSONL at line {n}: {raw.reason}"
        elif not (all(isinstance(k[i],str) for i in (0,1,2,4)) and type(k[3]) is int and k in expected_order):
            reason = f"unexpected observation at line {n}: {row.get('status')}: {row.get('reason')}"
        else:
            index=expected_order[k]
            if index<prior:
                errors.append(f"out-of-schedule observation at line {n}")
            prior=max(prior,index)
            by_key[k].append((n,row))
            continue
        errors.append(reason)
        rejected.append({"line":n,"reason":reason})
    cohorts = {(c["id"],c["class"],mode):[] for c in cases for mode in c["modes"]}
    for c,m,ph,p,o,lang in members:
        cohorts[c["id"],c["class"],m].append((c,ph,p,o,lang))
    classes = defaultdict(list)
    for (cid,cls,mode),cohort in cohorts.items():
        issues, counts, statuses = Counter(errors),Counter(),Counter()
        times, failures = defaultdict(dict),[]
        for case,phase,pair,order,lang in cohort:
            group=by_key[cid,mode,phase,pair,lang]
            counts[phase]+=len(group)
            if len(group)!=1:
                issues["duplicate member" if group else "missing member"]+=1
                if not group:
                    failures.append({"phase":phase,"pair":pair,"language":lang,"reason":["missing member"]})
            for line,row in group:
                status = row.get("status")
                statuses[status if isinstance(status,str) else "<invalid>"]+=1
                faults = member_errors(row,header,context,case,mode,order,lang)
                issues.update(faults)
                if faults:
                    failures.append({"line":line,"phase":phase,"pair":pair,"language":lang,
                                     "status":status,"reason":faults})
                if not faults and len(group)==1 and phase=="measured":
                    times[lang][pair]=row["elapsed_ns"]
        result = {"case":cid,"class":cls,"mode":mode,"reasons":dict(issues),"rows":dict(counts),
                  "status_counts":dict(statuses),"failures":failures,"ratio":None,"rust_ns":None,
                  "noesis_ns":None,"paired_ratios":None,"losing_pairs":None}
        if not issues and cohort:
            ratios=[times["rust"][p]/times["noesis"][p] for p in sorted(times["rust"])]
            result.update(ratio=stats(ratios),paired_ratios=ratios,losing_pairs=sum(r<1 for r in ratios),
                          rust_ns=stats(times["rust"].values()),noesis_ns=stats(times["noesis"].values()))
        results.append(result)
        classes[cls,mode].append(result)
    for bad in bad_cases:
        mode_list=bad["mode"] if isinstance(bad["mode"],list) and bad["mode"] else [None]
        for mode in mode_list:
            mode=mode if isinstance(mode,str) else None
            result={"case":bad["case"],"class":bad["class"],"mode":mode,"ratio":None,
                    "rust_ns":None,"noesis_ns":None,"paired_ratios":None,"losing_pairs":None,
                    "rows":{},"status_counts":{},"failures":[],
                    "reasons":dict(Counter(bad["registration_errors"]))}
            results.append(result)
            classes[bad["class"],mode].append(result)
    aggregates=[]
    for (cls,mode),group in classes.items():
        medians=[c["ratio"]["p50"] for c in group if c["ratio"]]
        aggregates.append({"class":cls,"mode":mode,
                           "geomean":statistics.geometric_mean(medians) if medians and len(medians)==len(group) else None,
                           "losing_cases":[c["case"] for c in group if c["ratio"] and c["ratio"]["p50"]<1]})
    reasons=errors+[f'{r["case"]}/{r["mode"]}: {k} ({v})' for r in results for k,v in r["reasons"].items()]
    return {"complete":not reasons,"headline_eligible":not reasons and kind=="full",
            "run":header.get("run"),"track":manifest.get("track"),"kind":kind,"context_sha256":context,
            "cases":results,"classes":aggregates,"reasons":reasons,"rejected_rows":rejected,
            "tail_resolution":"nearest rank; with 30 measured pairs p99 is the maximum"}


def read_jsonl(path):
    records = []
    with path.open("rb") as f:
        for line in f:
            try:
                records.append(strict_json(line))
            except (ValueError,UnicodeError) as exc:
                records.append(BadLine(str(exc)))
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","raw","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    try:
        data=args.manifest.read_bytes()
        manifest=strict_json(data)
        records=read_jsonl(args.raw)
        summary=reduce_run(manifest,hashlib.sha256(data).hexdigest(),records)
    except (ValueError,KeyError,TypeError,OSError,AttributeError) as exc:
        summary={"complete":False,"headline_eligible":False,"cases":[],"classes":[],
                 "reasons":["invalid evidence: "+str(exc)]}
    args.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return 0 if summary["complete"] else 1


if __name__=="__main__":
    raise SystemExit(main())
