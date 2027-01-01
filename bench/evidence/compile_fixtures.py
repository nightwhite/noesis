"""Deterministic, disk-source paired compile corpus; no toolchain invocation."""
from hashlib import sha256
from pathlib import Path

from .replay import PROTOCOL_DIGEST, digest

MANIFEST = Path(__file__).with_name("v1") / "compile.json"
MODES = ("clean", "warm_noop", "cold_edit", "warm_edit")
EXITS = {"sum10": (55, 56), "scale": (14, 21), "chain8": (232, 248)}
BASE = "f355b280d8d1e2618ce0884a8791224009fdbb82"
RUST = ["--edition=2021", "{root}", "--crate-type", "bin", "-C", "opt-level=3",
        "-C", "target-cpu=native", "-C", "panic=abort", "-C", "codegen-units=1",
        "-C", "incremental={cache}", "-o", "{out}"]
NOESIS = ["build", "{root}", "--backend", "llvm", "--crate-type", "bin",
          "--cache-dir", "{cache}", "-o", "{out}"]


def sources(case_id, language, variant):
    if case_id not in EXITS or language not in ("rust", "noesis") or variant not in ("base", "edited", "invalid"):
        raise ValueError("unknown compile fixture")
    rust = language == "rust"
    ext = ".rs" if rust else ".noe"
    files = {}
    def func(module, name, body, *, arg=False, child=None):
        prefix = ""
        if child:
            prefix = (f'#[path="{child}.rs"] mod {child};\nuse self::{child}::{child}_fn;\n' if rust else
                      f"use {child} {child}_fn\n")
        sig = ("x: i64" if arg else "")
        pub = "pub " if arg else ""
        txt = prefix + f"{pub}fn {name}({sig}) -> i64 {{\n{body}\n}}\n"
        if module == "main" and rust:
            txt += "fn main() { std::process::exit(entry() as i32); }\n"
        files[module+ext] = ("" if rust else "!N3\n") + txt

    def ret(expr):
        return "    " + (expr if rust else "ret "+expr)

    def loop(start, stop, acc, term, result):
        bindings = (f"    let mut i: i64 = {start};\n    let mut acc: i64 = {acc};" if rust else
                    f"    var i: i64 = {start}\n    var acc: i64 = {acc}")
        semi = ";" if rust else ""
        return (f"{bindings}\n    while i < {stop} {{\n        acc += {term}{semi}\n"
                f"        i += 1{semi}\n    }}\n{ret(result)}")

    root = "entry" if rust else "main"
    edit = int(variant == "edited")
    if case_id == "sum10":
        func("main", root, ret("true") if variant == "invalid" else loop(1, 11, edit, "i", "acc"))
    elif case_id == "scale":
        func("main", root, ret("helper_fn(7)"), child="helper")
        func("helper", "helper_fn", ret("true" if variant == "invalid" else f"x * {2+edit}"), arg=True)
    else:
        func("main", root, loop(0, 16, 0, "h1_fn(i)", "acc % 251"), child="h1")
        for i in range(1, 8):
            child = f"h{i+1}" if i < 7 else None
            expr = f"{child}_fn(x) + 1" if child else ("true" if variant == "invalid" else f"x + {1+edit}")
            func(f"h{i}", f"h{i}_fn", ret(expr), arg=True, child=child)
    return files


def materialize(case_id: str, language: str, variant: str, dest: Path) -> Path:
    """Only write changed files; preserve root path and mtimes on dependency edits."""
    files = sources(case_id, language, variant)
    dest.mkdir(parents=True, exist_ok=True)
    for name, src in files.items():
        p = dest/name
        data = src.encode()
        if not p.exists() or p.read_bytes() != data:
            p.write_bytes(data)
    return dest/("main.rs" if language == "rust" else "main.noe")


def behavior(exit_code, stdout="", stderr=""):
    return {"exit_code": exit_code, "stdout": stdout, "stderr": stderr}


def argv(language, tool, root, cache, out):
    flags = RUST if language == "rust" else NOESIS
    return [str(tool), *(p.format(root=root, cache=cache, out=out) for p in flags)]


def corpus():
    cases = []
    for cid, exits in EXITS.items():
        cases.append({
            "id": cid, "class": "direct-compile-to-executable", "modes": list(MODES),
            "work_units": {"unit": "executable", "count": 1}, "exits": list(exits),
            "streams": {"stdout": "", "stderr": ""},
            "oracles": {m:digest(behavior(exits[int(m.endswith("edit"))])) for m in MODES},
            "trees": {lang: {v: {k:sha256(s.encode()).hexdigest() for k,s in sources(cid,lang,v).items()}
                             for v in ("base", "edited", "invalid")} for lang in ("rust","noesis")},
            "backends": {m:{"rust":"rustc-llvm", "noesis":"noesis-llvm"} for m in MODES},
            "commands": {m:{lang:argv(lang, *["{path}"]*4) for lang in ("rust", "noesis")} for m in MODES}})
    return {"schema": "noesis.compile-corpus/1", "track": "compile",
            "protocol_sha256": PROTOCOL_DIGEST, "source_revision": BASE,
            "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "profile": None, "registration_required": True,
            "limits": {"seconds_per_member": 120, "address_space_bytes_per_process": 2**31},
            "endpoints": {m:"artifact_verified_ns" if m.endswith("edit") else "build_wall_ns" for m in MODES},
            "cases": cases}

