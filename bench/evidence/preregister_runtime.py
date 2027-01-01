"""Untimed registration. A new host/toolchain needs a new committed manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys

from .replay import PROTOCOL_DIGEST, digest
from .build_reference import BASE, rustc_identity, verify_receipt
from .validation import strict_json, equal
from .runtime_oracles import SIZES, SEED, canonical, decode_block, layout, input_bytes

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "runtime_fixtures"
DRIVER = ["clang-19", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "driver.c", "-ldl", "-o", "driver"]
RUST = ["rustc", "--edition=2021", "--crate-type", "cdylib", "-C", "opt-level=3",
        "-C", "target-cpu=native", "-C", "panic=abort", "-C", "linker=clang-19",
        "-C", "linker-features=-lld", "-C", "link-arg=-fuse-ld=bfd"]
NOESIS = ["--backend", "llvm", "--crate-type", "cdylib", "--no-cache"]
BACKENDS = {"rust": "rustc-llvm", "noesis": "noesis-llvm"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_hashes():
    files = [*FIXTURES.glob("*.rs"), *FIXTURES.glob("*.noe"), FIXTURES/"driver.c",
             ROOT/"runtime_oracles.py", ROOT/"preregister_runtime.py", ROOT/"pairing.py",
             ROOT/"replay.py", ROOT/"validation.py", ROOT/"runtime.py", ROOT/"build_reference.py"]
    return {f.name: file_sha(f) for f in sorted(files)}


def probe(argv):
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=30).stdout.strip()


def profile(noesis, core, receipt, kind):
    if kind not in ("smoke","full"):
        raise ValueError("invalid registered run kind")
    compiler=rustc_identity()
    verify_receipt(receipt,noesis,compiler)
    if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.byteorder != "little":
        raise ValueError("requires Linux x86-64 little endian")
    if core not in os.sched_getaffinity(0):
        raise ValueError(f"registered CPU {core} unavailable")
    cpu = dict(line.split(":", 1) for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines() if ":" in line)
    cpu = {k.strip(): v.strip() for k, v in cpu.items()}
    host = {"system": platform.system(), "machine": platform.machine(), "kernel": platform.release(),
            "os": platform.freedesktop_os_release()["PRETTY_NAME"], "cpu": cpu["model name"],
            "microcode": cpu.get("microcode"), "flags": cpu["flags"].split(), "affinity": [core],
            "boot_fingerprint": sha(Path("/proc/sys/kernel/random/boot_id").read_bytes())}
    clang = next((c for c in ("clang-18", "clang-19", "clang-17", "clang-16", "clang") if shutil.which(c)), None)
    if clang != "clang-19":
        raise ValueError(f"Noesis would select {clang!r}; requires pinned clang-19")
    paths = {"clang": shutil.which(clang),
             "linker": probe([clang, "-print-prog-name=ld"])}
    if not all(paths.values()):
        raise ValueError("missing toolchain component")
    tools = {k: {"sha256": file_sha(v), "version": probe([v, "--version"]).splitlines()[0]}
             for k, v in paths.items()}
    tools["noesis"] = {"sha256": file_sha(noesis), "revision": BASE}
    tools["rustc"] = compiler
    tools["python"] = {"version": platform.python_version(), "sha256": file_sha(sys.executable)}
    cc1 = subprocess.run([clang, "-###", "-O3", "-march=native", "-mprefer-vector-width=512",
                          "-x", "c", "-c", "/dev/null"], check=True, text=True, capture_output=True).stderr
    args = shlex.split(next(l for l in cc1.splitlines() if '"-cc1"' in l))
    flags = {"clang_cpu": args[args.index("-target-cpu")+1],
             "clang_features": [args[i+1] for i,t in enumerate(args) if t=="-target-feature"],
             "rust_cpu": next(l.strip() for l in probe([compiler["path"],"--print","target-cpus"]).splitlines() if l.strip().startswith("native ")),
             "rust_features": [l for l in probe([compiler["path"],"-C","target-cpu=native","--print","cfg"]).splitlines() if l.startswith("target_feature")],
             "noesis_clang": ["-x","ir","-","-O3","-fno-unwind-tables","-fno-asynchronous-unwind-tables",
                               "-march=native","-mprefer-vector-width=512","-fPIC","-shared"],
             "driver": DRIVER, "noesis": NOESIS, "rust": RUST,
             "vector_tuning": "Noesis prefers 512 bits; rustc native cost model. Same algorithm/layout, not identical compiler tuning."}
    return {"source_revision": BASE, "host": host, "tools": tools, "effective_flags": flags,
            "budgets": {"seconds": 30, "address_space_bytes": 2**31}, "pairing_seed": 106, "input_seed": SEED,
            "permitted_run_kind":kind,"build_receipt_sha256":digest(receipt)}


def case_spec(name, data):
    golden = canonical(name, data)
    if name == "lz4" and decode_block(golden, len(data)) != data:
        raise ValueError("canonical stream did not round trip")
    return {"id": name, "class": "optimized-file-system" if name=="csv" else "same-algorithm-layout",
            "modes": ["execute"], "oracles": {"execute": sha(golden)}, "layout": layout(name, len(data)),
            "input_bytes": len(data), "input_sha256": sha(data), "output_bytes": len(golden),
            "work_units": {"unit": "messages" if name=="ring" else "input_bytes",
                           "count": len(data)//8 if name=="ring" else len(data)},
            "build": {"rust": RUST+[name+".rs","-o","rust-"+name+".so"],
                      "noesis": ["./noesis","build",name+".noe"]+NOESIS+["-o","noesis-"+name+".so"]},
            "commands": {"execute": {lang: ["./driver",name,"./"+lang+"-"+name+".so",name+".input","result.bin"]
                                    for lang in ("rust","noesis")}},
            "backends": {"execute": dict(BACKENDS)}}


def build_corpus():
    small_inputs={"ring":bytes.fromhex("01000000000000000200000000000000"),
                  "lz4":b"abcabcabcabcabcabcabc","csv":b'a,"b,c"\n'}
    small={}
    for name,data in small_inputs.items():
        result=canonical(name,data)
        small[name]={"input_hex":data.hex(),"output_sha256":sha(result),"output_bytes":len(result)}
        if name!="ring":
            small[name]["output_hex"]=result.hex()
    return {"schema":"noesis.runtime-corpus/1","protocol_sha256":PROTOCOL_DIGEST,
            "origin":{"revision":BASE,"file":"bench/noesis_bench/tasks.rs",
                      "ring":"NOESIS_SRC_RINGBUFFER verbatim; RUST_SRC_RINGBUFFER safe workload + audited slice ABI wrapper",
                      "lz4":"NOESIS_SRC_LZ4_COMPRESS and RUST_SRC_LZ4_COMPRESS with caller-owned u32[4096] scratch (instead of arena/stack); reset inside both calls; Rust slice ABI wrapper",
                      "csv":"NOESIS_SRC_CSV_SCANNER verbatim; RUST_SRC_CSV_SCANNER + slice ABI wrapper"},
            "policy":{"endianness":"little","buffers":"64-byte aligned; 64-byte canaries each end; destinations zeroed, LZ4 scratch poisoned outside call; no overlapping slices",
                      "ring":"one process sequential enqueue/dequeue batch, equal initial head/tail 1000, cap 1024, burst 64; verify checksum + messages + entire final ring; not concurrency",
                      "lz4":"greedy in-repository block format (not standard LZ4 interchange), canonical bytes and entire decoded payload; preallocated scratch/dst, scratch zeroing included",
                      "csv":"quote parity scanner; unquoted comma offsets and LF offsets | 0x80000000, CR ignored; little-endian u64 packed row_count/count then u32 tape; not a general CSV parser",
                      "endpoint":"ring/LZ4 CLOCK_MONOTONIC interval around identical C ABI call only; CSV monotonic wall time from fresh same driver launch to exit through read/scan/write/close; excludes full post-run oracle",
                      "cache":"read all input bytes before each side; no system cache flush; fresh worker process and destination each time; no fsync/durability claim",
                      "rss":"Linux /proc/self/status VmHWM for the post-exec driver address space; not inherited parent high-water RSS",
                      "limits":{"seconds":30,"address_space_bytes":2**31},"optimization":"native -O3 with compiler-specific vector tuning, not isolated language effect",
                      "counts":"ring 1048576 messages, LZ4 1048576 bytes, CSV 4194304 bytes, same full corpus in smoke and full",
                      "scope":"smoke never headline; full only on isolated preregistered host; no cross-host aggregate"},
            "source_hashes":source_hashes(),"small_goldens":small,
            "cases":[case_spec(k,input_bytes(k,n)) for k,n in SIZES.items()]}


def frozen_corpus():
    return strict_json((ROOT/"v1"/"runtime_corpus.json").read_bytes())


def registration(noesis, core, receipt=None, kind=None):
    if not isinstance(receipt,dict):
        raise ValueError("a verified baseline release build receipt is required")
    registered_profile=profile(noesis,core,receipt,kind)
    corpus=frozen_corpus()
    if not equal(corpus,build_corpus()):
        raise ValueError("frozen corpus differs from fixtures or protocol")
    return {"schema":"noesis.runtime-registration/1","track":"runtime",
            "protocol_sha256":PROTOCOL_DIGEST,"profile":registered_profile,"build_receipt":receipt,"corpus":corpus,
            "cases":corpus["cases"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--noesis", type=Path)
    p.add_argument("--freeze-corpus",action="store_true")
    p.add_argument("--cpu", type=int)
    p.add_argument("--receipt",type=Path)
    p.add_argument("--kind",choices=("smoke","full"))
    p.add_argument("--out", type=Path, required=True)
    a=p.parse_args()
    if not a.freeze_corpus and (a.noesis is None or a.cpu is None or a.receipt is None or a.kind is None):
        p.error("--noesis, --cpu, --receipt and --kind are required for host registration")
    frozen=build_corpus() if a.freeze_corpus else registration(a.noesis,a.cpu,strict_json(a.receipt.read_bytes()),a.kind)
    with a.out.open("x") as f:
        json.dump(frozen,f,indent=2,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    main()
