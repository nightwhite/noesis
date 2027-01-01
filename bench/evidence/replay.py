"""Runner-independent paired evidence reducer. Only consumes a manifest and raw JSONL."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from .pairing import schedule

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
    expected = {"schema": SCHEMA, "type": "header", "track": manifest["track"],
                "manifest_sha256": manifest_sha, "protocol_sha256": PROTOCOL_DIGEST,
                "profile": manifest["profile"]}
    errors = [f"header mismatch: {k}" for k,v in expected.items() if header.get(k) != v]
    for k in ("run", "timestamp", "runner_revision"):
        if not header.get(k):
            errors.append(f"missing header: {k}")
    for k in ("host", "tools", "effective_flags", "budgets", "source_revision", "input_seed", "pairing_seed"):
        if k not in manifest["profile"]:
            errors.append(f"missing profile: {k}")
    if manifest["profile"].get("pairing_seed") != PROTOCOL["pairing_seed"]:
        errors.append("unregistered pairing seed")
    if header.get("preflight", {}).get("ok") is not True:
        errors.append("preflight: " + str(header.get("preflight", {}).get("reason", "missing")))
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
    fixed = {"type":"observation", "context_sha256":context, "run":header["run"],
             "class":case["class"],"order":order,"work_units":case["work_units"]}
    errors = [f"mismatch: {k}" for k,v in fixed.items() if row.get(k)!=v]
    if not command_matches(case["commands"][mode][lang],row.get("command")):
        errors.append("command mismatch")
    if not isinstance(row.get("details"),dict) or not row.get("backend"):
        errors.append("missing execution metadata")
    if row.get("status")!="ok" or row.get("reason") is not None:
        errors.append(f"{row.get('status')}: {row.get('reason')}")
    ns = row.get("elapsed_ns")
    if type(ns) is not int or not 0<ns<2**63:
        errors.append("missing or invalid elapsed_ns")
    oracle = row.get("oracle",{})
    expected = case["oracles"][mode]
    if (not re.fullmatch(r"[a-f0-9]{64}",expected) or oracle.get("status")!="ok"
            or oracle.get("expected_sha256")!=expected or oracle.get("actual_sha256")!=expected):
        errors.append("failed oracle")
    for name in ("peak_rss","io"):
        entry = row.get("metrics",{}).get(name,{})
        v = entry.get("value")
        if not (entry.get("unit") and entry.get("scope") and
                ((type(v) is int and v >= 0) or (v is None and entry.get("reason")))):
            errors.append(f"invalid metric: {name}")
    return errors


def reduce_run(manifest, manifest_digest, records):
    by_key, results = defaultdict(list), []
    header = records[0] if records else {}
    errors = envelope_errors(manifest,manifest_digest,header)
    if header.get("kind") not in PROTOCOL["plans"]:
        return {"complete":False, "headline_eligible":False, "cases":[], "classes":[],
                "reasons":errors+["missing/unknown run kind"]}
    members = list(keys(manifest,header))
    expected = {(c["id"],m,ph,p,lang) for c,m,ph,p,_,lang in members}
    if len(expected)!=len(members) or not members:
        errors.append("duplicate or empty registered cohort")
    context = digest(header)
    for n,row in enumerate(records[1:],2):
        k = tuple(row.get(f) for f in ("case","mode","phase","pair","language"))
        if type(k[3]) is not int or k not in expected:
            errors.append(f"unexpected observation at line {n}")
        else:
            by_key[k].append(row)
    cohorts = defaultdict(list)
    for c,m,ph,p,o,lang in members:
        cohorts[c["id"],c["class"],m].append((c,ph,p,o,lang))
    classes = defaultdict(list)
    for (cid,cls,mode),cohort in cohorts.items():
        issues,counts = Counter(errors),Counter()
        times = defaultdict(dict)
        for case,phase,pair,order,lang in cohort:
            group = by_key[cid,mode,phase,pair,lang]
            counts[phase] += len(group)
            if len(group)!=1:
                issues["duplicate member" if group else "missing member"] += 1
                continue
            faults = member_errors(group[0],header,context,case,mode,order,lang)
            issues.update(faults)
            if not faults and phase=="measured":
                times[lang][pair] = group[0]["elapsed_ns"]
        result = {"case":cid,"class":cls,"mode":mode,"reasons":dict(issues),"rows":dict(counts),
                  "ratio":None,"rust_ns":None,"noesis_ns":None,"paired_ratios":None,"losing_pairs":None}
        if not issues:
            ratios = [times["rust"][p]/times["noesis"][p] for p in sorted(times["rust"])]
            result.update(ratio=stats(ratios),paired_ratios=ratios,losing_pairs=sum(r<1 for r in ratios),
                          rust_ns=stats(times["rust"].values()),noesis_ns=stats(times["noesis"].values()))
        results.append(result)
        classes[cls,mode].append(result)
    aggregates = []
    for (cls,mode),cases in classes.items():
        medians = [c["ratio"]["p50"] for c in cases if c["ratio"]]
        aggregates.append({"class":cls,"mode":mode,
                           "geomean":statistics.geometric_mean(medians) if len(medians)==len(cases) else None,
                           "losing_cases":[c["case"] for c in cases if c["ratio"] and c["ratio"]["p50"]<1]})
    reasons = errors+[f'{r["case"]}/{r["mode"]}: {k} ({v})' for r in results for k,v in r["reasons"].items()]
    return {"complete":not reasons,"headline_eligible":not reasons and header["kind"]=="full",
            "run":header.get("run"),"track":manifest["track"],"kind":header["kind"],"context_sha256":context,
            "cases":results,"classes":aggregates,"reasons":reasons,
            "tail_resolution":"nearest rank; with 30 measured pairs p99 is the maximum"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","raw","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args = p.parse_args()
    try:
        data = args.manifest.read_bytes()
        records = [json.loads(line) for line in args.raw.read_text().splitlines()]
        summary = reduce_run(json.loads(data),hashlib.sha256(data).hexdigest(),records)
    except (ValueError,KeyError,TypeError,OSError,AttributeError) as e:
        summary = {"complete":False,"headline_eligible":False,"reasons":["invalid evidence: "+str(e)]}
    args.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return 0 if summary["complete"] else 1


if __name__=="__main__":
    raise SystemExit(main())
