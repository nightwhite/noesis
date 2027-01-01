"""Shared v1 reader validation. JSON booleans and numbers are not interchangeable."""
import json
import math
import re
from datetime import datetime


def obj(value):
    return value if isinstance(value,dict) else {}


def text(value):
    return isinstance(value,str) and bool(value.strip()) and "\0" not in value


def sha(value, length=64):
    return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{"+str(length)+r"}",value) is not None


def integer(value, lower=0, upper=2**63):
    return type(value) is int and lower <= value < upper


def equal(a,b):
    """Compare a JSON tree with exact types, independent of object key ordering."""
    if type(a) is not type(b):
        return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def list_text(v, *, nonempty=True):
    return isinstance(v,list) and (bool(v) or not nonempty) and all(text(x) for x in v)


def timestamp(v):
    if not text(v):
        return False
    try:
        d=datetime.fromisoformat(v.replace("Z","+00:00"))
        return d.tzinfo is not None
    except ValueError:
        return False


def profile_errors(value,pairing_seed):
    p=obj(value)
    errors=[]
    host=obj(p.get("host"))
    for k in ("system","machine","kernel","os","cpu"):
        if not text(host.get(k)):
            errors.append(f"invalid profile.host.{k}")
    flags=host.get("flags")
    if not list_text(flags) or len(flags)!=len(set(flags)):
        errors.append("invalid profile.host.flags")
    affinity=host.get("affinity")
    if not isinstance(affinity,list) or not affinity or not all(integer(i) for i in affinity) or len(affinity)!=len(set(affinity)):
        errors.append("invalid profile.host.affinity")
    if not sha(host.get("boot_fingerprint")):
        errors.append("invalid profile.host.boot_fingerprint")
    tools=obj(p.get("tools"))
    for name in ("noesis","rustc","clang","linker"):
        t=obj(tools.get(name))
        if not sha(t.get("sha256")) or not (text(t.get("version")) or sha(t.get("revision"),40)):
            errors.append(f"invalid profile.tools.{name}: expected binary digest and version/revision")
    if not sha(p.get("source_revision"),40):
        errors.append("invalid profile.source_revision")
    if tools.get("noesis") and not equal(obj(tools["noesis"]).get("revision"),p.get("source_revision")):
        errors.append("profile.tools.noesis revision differs from source_revision")
    flags=obj(p.get("effective_flags"))
    for lang in ("rust","noesis"):
        if not list_text(flags.get(lang)):
            errors.append(f"invalid profile.effective_flags.{lang}")
    budgets=obj(p.get("budgets"))
    for k in ("seconds","address_space_bytes"):
        if not integer(budgets.get(k),1):
            errors.append(f"invalid profile.budgets.{k}")
    if not integer(p.get("input_seed")):
        errors.append("invalid profile.input_seed")
    if not equal(p.get("pairing_seed"),pairing_seed):
        errors.append("invalid profile.pairing_seed")
    return errors


def manifest_cases(manifest):
    """Return validly keyed registrations, rejected registrations and diagnostics.

    Invalid registrations are retained for summary reporting, never silently dropped.
    """
    good,bad,errors=[],[],[]
    cases=manifest.get("cases")
    if not isinstance(cases,list) or not cases:
        return [],[],["manifest has no registered cases"]
    seen=set()
    for i,raw in enumerate(cases):
        c=obj(raw)
        cid,cls,modes=c.get("id"),c.get("class"),c.get("modes")
        problems=[]
        if not text(cid):
            problems.append("invalid case ID")
            cid=f"<invalid #{i}>"
        if cid in seen:
            problems.append(f"duplicate case ID: {cid}")
        seen.add(cid)
        if not text(cls):
            problems.append("invalid class")
            cls="<unregistered>"
        if not list_text(modes) or len(set(modes))!=len(modes):
            problems.append("invalid modes: expected nonempty unique strings")
        units=obj(c.get("work_units"))
        if not text(units.get("unit")) or not integer(units.get("count")):
            problems.append("invalid work_units")
        if list_text(modes):
            for mode in modes:
                if not sha(obj(c.get("oracles")).get(mode)):
                    problems.append(f"{mode}: invalid oracle fingerprint")
                for lang in ("rust","noesis"):
                    if not list_text(obj(obj(c.get("commands")).get(mode)).get(lang)):
                        problems.append(f"{mode}/{lang}: invalid command")
                    if not text(obj(obj(c.get("backends")).get(mode)).get(lang)):
                        problems.append(f"{mode}/{lang}: invalid backend")
        if problems:
            bad.append({"case":cid,"class":cls,"mode":modes if isinstance(modes,list) else None,
                        "registration_errors":problems})
            errors.extend(f"{cid}: {p}" for p in problems)
        else:
            good.append(c)
    return good,bad,errors


def strict_json(line):
    """Reject duplicate names and non-JSON numeric constants at every depth."""
    def pairs(items):
        result={}
        for k,v in items:
            if k in result:
                raise ValueError(f"duplicate JSON key: {k}")
            result[k]=v
        return result

    def constant(value):
        raise ValueError(f"invalid JSON number: {value}")

    def finite(value):
        n=float(value)
        if not math.isfinite(n):
            return constant(value)
        return n

    return json.loads(line,object_pairs_hook=pairs,parse_constant=constant,parse_float=finite)
