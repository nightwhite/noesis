"""Untimed compile registration: bind the corpus, paired drivers, receipt and one actual host."""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import compile_fixtures as fx
from . import replay
from .compile_runner import clean_env, fingerprint
from .validation import equal, strict_json

HERE = Path(__file__).resolve().parent


def source_hashes():
    files = ["compile_fixtures.py", "compile_registration.py", "compile_runner.py", "v1/compile.json",
             "build_reference.py", "compile_replay.py", "replay.py", "pairing.py", "validation.py", "v1/protocol.json"]
    return {f:fingerprint(HERE/f) for f in files}


def probe(argv, *, trace=False):
    p = subprocess.run(list(map(str,argv)), env=clean_env(), capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=30)
    if p.returncode:
        raise ValueError(f"tool probe failed: {argv[0]}: {p.stderr.strip()}")
    return (p.stderr if trace else p.stdout).strip()


def tool_fact(path, version_args=()):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as f:
        native = f.read(4) == b"\x7fELF"
    if not native:
        raise ValueError(f"expected native tool, not a script: {path}")
    return {"path":str(path), "sha256":fingerprint(path), "version":probe([path,*version_args,"--version"]).splitlines()[0]}


def implementation_libraries(rustc):
    """Fingerprint actual loader-resolved dependencies under the measured env.

    Bind driver and dynamically linked LLVM (if present), plus loader/system
    dependencies. Missing/unrecognized paths are unsupported, never eligible.
    """
    binary = Path(rustc)
    lines = probe(["ldd", binary]).splitlines()
    libs = {}
    for line in lines:
        text = line.strip()
        if re.fullmatch(r"linux-vdso\.so\.1 \(0x[0-9a-fA-F]+\)", text):
            continue
        match = re.fullmatch(r"(?:[^ ]+ => )?(/.+?) \(0x[0-9a-fA-F]+\)", text)
        if not match:
            raise ValueError("unresolved compiler implementation dependency: "+text)
        path = Path(match[1]).resolve(strict=True)
        if not path.is_file():
            raise ValueError("compiler implementation dependency unavailable: "+str(path))
        libs[str(path)] = fingerprint(path)
    if not any(Path(p).name.startswith("librustc_driver") for p in libs):
        raise ValueError("missing actual rustc driver implementation library")
    return libs


def link_profile(rust, clang):
    """One untimed representative link probe, not an IR-only measurement."""
    with TemporaryDirectory() as tmp:
        wd=Path(tmp)
        root=fx.materialize("sum10","rust","base",wd/"src")
        args=fx.argv("rust",rust,root,wd/"cache",wd/"out")
        tokens=shlex.split(probe([args[0],"--print","link-args",*args[1:]]))
        while tokens and re.match(r"^[A-Z_]+=",tokens[0]):
            tokens.pop(0)
        if not tokens or tokens[0] != "cc":
            raise ValueError("unregistered rustc linker driver (expected cc)")
        # Modern Linux rustc may select bundled lld via gcc-ld and -fuse-ld.
        cc=shutil.which("cc")
        searches=[t for t in tokens if t.startswith("-B") and len(t)>2]
        choices=[t.split("=",1)[1] for t in tokens if t.startswith("-fuse-ld=")]
        if len(choices)>1:
            raise ValueError("ambiguous linker selection")
        name="ld."+choices[0] if choices else "ld"
        link=probe([cc,*searches,"-print-prog-name="+name])
        if not os.path.isabs(link):
            link=shutil.which(link)
        if not link:
            raise ValueError("cannot resolve Rust linker")
        rust_link=tool_fact(link)
        # Fingerprint the actual libraries linked, not just sysroot path/version.
        libs={str(Path(t).resolve()):fingerprint(Path(t)) for t in tokens
              if t.endswith(".rlib") and Path(t).is_file()}
        if not libs:
            raise ValueError("rustc link probe exposed no std libraries")
        cflags=["--target=x86_64-pc-linux-gnu","-O3","-fno-unwind-tables",
                "-fno-asynchronous-unwind-tables","-march=native","-mprefer-vector-width=512"]
        trace=probe([clang,"-###","-x","ir","-",*cflags,"-o",str(wd/"c")],trace=True)
        invocations=[shlex.split(s) for s in trace.splitlines() if s.strip().startswith('"')]
        cc1=next(t for t in invocations if "-cc1" in t)
        ld=Path(invocations[-1][0])
        if not ld.is_absolute() or not ld.name.startswith("ld"):
            raise ValueError("unrecognized Clang linker")
        facts={"rust_cc":tool_fact(cc), "rust_linker":rust_link, "linker":tool_fact(ld)}
        if Path(link).name=="ld.lld" and (Path(rust).parent.parent/"lib/rustlib/x86_64-unknown-linux-gnu/bin/rust-lld").is_file():
            facts["rust_lld_backend"]=tool_fact(Path(rust).parent.parent/"lib/rustlib/x86_64-unknown-linux-gnu/bin/rust-lld", ("-flavor","gnu"))
        return facts, {"noesis_clang_args":cflags, "clang_cpu":cc1[cc1.index("-target-cpu")+1],
                       "clang_features":[cc1[i+1] for i,x in enumerate(cc1) if x=="-target-feature"],
                       "rust_link_search":searches,"rust_fuse_ld":choices,"rust_linked_libraries":libs,
                       "rust_cfg":probe([rust,"-C","target-cpu=native","--print","cfg"]).splitlines()}


def host_profile(noesis, rustc, receipt, cpu, kind):
    # From the #108 common baseline build. A caller-supplied revision or hash is
    # not a build receipt; dirty/debug/foreign artifacts cannot be registered.
    if kind not in ("smoke","full") or (kind=="full" and any(os.getenv(k) for k in ("CI","GITHUB_ACTIONS"))):
        raise ValueError("full registration requires a dedicated non-CI host")
    if any(not Path(p).is_absolute() for p in os.environ["PATH"].split(os.pathsep)):
        raise ValueError("relative PATH entries would resolve differently in each member")
    from .build_reference import rustc_identity, verify_receipt
    rust=rustc_identity(Path(rustc))
    verify_receipt(receipt, Path(noesis), rust)
    rust["implementation_libraries"] = implementation_libraries(rust["path"])
    if platform.system()!="Linux" or platform.machine()!="x86_64" or cpu not in os.sched_getaffinity(0):
        raise ValueError("requires registered Linux x86-64 CPU affinity")
    data=next((s for s in Path("/proc/cpuinfo").read_text().split("\n\n")
               if re.search(rf"^processor\s*:\s*{cpu}\s*$",s,re.M)),None)
    if not data:
        raise ValueError("no CPU description for selected CPU")
    info={k.strip():v.strip() for k,v in (s.split(":",1) for s in data.splitlines() if ":" in s)}
    clang=next((shutil.which(k) for k in ("clang-18","clang-19","clang-17","clang-16","clang") if shutil.which(k)),None)
    if not clang:
        raise ValueError("missing Noesis LLVM driver")
    facts,flags=link_profile(rust["path"],clang)
    facts.update(rustc=rust, noesis={"path":str(Path(noesis).resolve()),"revision":fx.BASE,
                                    "sha256":fingerprint(Path(noesis))}, clang=tool_fact(clang))
    flags.update(rust=fx.RUST,noesis=fx.NOESIS,
                 note="Noesis prefers 512-bit vectors; rustc native cost model and std startup. Direct drivers, not Cargo.")
    host={"system":platform.system(),"machine":platform.machine(),"kernel":platform.release(),
          "os":platform.freedesktop_os_release()["PRETTY_NAME"],"cpu":info["model name"],"flags":info["flags"].split(),
          "affinity":[cpu],"boot_fingerprint":fingerprint(Path("/proc/sys/kernel/random/boot_id"))}
    return {"host":host,"tools":facts,"effective_flags":flags,"budgets":{"seconds":120,"address_space_bytes":2**31},
            "input_seed":106,"pairing_seed":106,"source_revision":fx.BASE,"permitted_run_kind":kind,
            "environment":clean_env(),"receipt_sha256":replay.digest(receipt),"source_hashes":source_hashes(),
            "python":{"version":platform.python_version(),"sha256":fingerprint(Path(sys.executable))}}


def bound_cases(corpus, profile):
    """Fill exact compiler path into the frozen template; only fresh member paths vary."""
    cases = copy.deepcopy(corpus["cases"])
    for case in cases:
        for mode in case["modes"]:
            for lang, tool in (("rust","rustc"),("noesis","noesis")):
                path = profile["tools"][tool]["path"]
                if not Path(path).is_absolute() or "{path}" in path:
                    raise ValueError("tool path must identify one actual executable")
                case["commands"][mode][lang][0] = path
    return cases


def register(args):
    if args.out.exists():
        raise ValueError("never overwrite a registration")
    frozen=strict_json(fx.MANIFEST.read_bytes())
    if not equal(frozen,fx.corpus()):
        raise ValueError("frozen compile corpus differs from generator")
    if args.kind=="full" and not args.isolated_host:
        raise ValueError("--isolated-host is a required operator attestation for full")
    receipt=strict_json(args.receipt.read_bytes())
    os.sched_setaffinity(0,{args.cpu})
    p=host_profile(args.noesis,args.rustc,receipt,args.cpu,args.kind)
    result={**frozen,"schema":"noesis.compile-registration/1","profile":p,
            "registration_required":False,"corpus_sha256":fingerprint(fx.MANIFEST),"receipt":receipt,
            "cases":bound_cases(frozen,p)}
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True); f.write("\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("noesis","rustc","receipt","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--kind",choices=["smoke","full"],required=True)
    p.add_argument("--isolated-host",action="store_true")
    register(p.parse_args())


if __name__=="__main__":
    main()
