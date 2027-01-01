"""Create a checked baseline release-build receipt, outside any timed interval.

This is local reproducibility evidence, not a signed supply-chain attestation.
The receipt originates from a fresh Cargo build in a clean source checkout; a
caller cannot register an arbitrary executable merely by naming a revision.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from .validation import equal, obj, sha, strict_json, text

BASE = "f355b280d8d1e2618ce0884a8791224009fdbb82"
BASE_TREE = "1b575bfe402f3e8dc497e2faf79b975f166d7745"
BUILD_ARGS = ["cargo","build","--locked","--release","--bin","noesis",
              "--message-format=json-render-diagnostics","--jobs","2"]
BUILD_ENV = {"CARGO_INCREMENTAL":"0","CARGO_NET_OFFLINE":"true"}


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def data_sha(data):
    return hashlib.sha256(data).hexdigest()


def probe(argv, **kw):
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=30, **kw).stdout.strip()


def rustc_identity(launcher=None):
    """Resolve a rustup shim to the actual compiler used for build/codegen."""
    launcher=launcher or shutil.which("rustc")
    if not launcher:
        raise ValueError("rustc unavailable")
    system=Path(probe([launcher,"--print","sysroot"])).resolve()
    real=(system/"bin/rustc").resolve()
    if not real.is_file() or not os.access(real,os.X_OK):
        raise ValueError("actual sysroot rustc unavailable")
    version=probe([real,"-vV"])
    if not version or probe([launcher,"-vV"])!=version:
        raise ValueError("rustc launcher and actual compiler disagree")
    return {"path":str(real),"sha256":file_sha(real),"version":version.splitlines()[0],
            "verbose_version":version,"sysroot":str(system)}


def checked_checkout(source):
    source=source.resolve()
    top=probe(["git","rev-parse","--show-toplevel"],cwd=source)
    revision=probe(["git","rev-parse","HEAD"],cwd=source)
    tree=probe(["git","rev-parse","HEAD^{tree}"],cwd=source)
    dirty=probe(["git","status","--porcelain","--untracked-files=all","--ignored"],cwd=source)
    if Path(top).resolve()!=source or revision!=BASE or tree!=BASE_TREE or dirty:
        raise ValueError("reference source must be a pristine checkout at the pinned baseline")
    # Do not silently inherit Cargo settings from source or ancestor directories.
    for directory in (source,*source.parents):
        for name in ("config","config.toml"):
            if (directory/".cargo"/name).exists():
                raise ValueError(f"unregistered Cargo config at {directory}/.cargo/{name}")
    return source


def validate_build_record(stdout, source, executable):
    source,executable=Path(source),Path(executable)
    messages=[strict_json(line) for line in stdout.splitlines() if line.strip()]
    artifacts=[]
    for message in messages:
        target=obj(obj(message).get("target"))
        if obj(message).get("reason")=="compiler-artifact" and target.get("name")=="noesis" and target.get("kind")==["bin"]:
            artifacts.append(message)
    if len(artifacts)!=1:
        raise ValueError("receipt requires exactly one Cargo Noesis binary artifact")
    a=artifacts[0]
    target,profile=obj(a.get("target")),obj(a.get("profile"))
    if (a.get("manifest_path")!=str(source/"Cargo.toml") or target.get("src_path")!=str(source/"src/main.rs") or
        a.get("executable")!=str(executable) or a.get("fresh") is not False or
        profile.get("opt_level")!="3" or profile.get("debug_assertions") is not False):
        raise ValueError("receipt does not attest the fresh optimized baseline release executable")
    finish=[m for m in messages if obj(m).get("reason")=="build-finished"]
    if len(finish)!=1 or finish[0].get("success") is not True:
        raise ValueError("receipt has no successful Cargo build endpoint")
    return a


def validate_receipt_contents(receipt, noesis, compiler):
    """Recheck recorded command, build event, digest and current compiler."""
    r=obj(receipt)
    expected={"schema":"noesis.baseline-release-receipt/1","source_revision":BASE,
              "source_tree":BASE_TREE,"source_clean":True,"command":BUILD_ARGS,
              "rustc":compiler,"exit_code":0,"environment":BUILD_ENV}
    for key,value in expected.items():
        if not equal(r.get(key),value):
            raise ValueError("invalid build receipt: "+key)
    source=r.get("source_path")
    cargo=obj(r.get("cargo"))
    if not text(source) or not Path(source).is_absolute() or not text(cargo.get("path")) or not sha(cargo.get("sha256")) or not text(cargo.get("version")):
        raise ValueError("invalid build receipt: source path or Cargo fingerprint")
    actual=Path(noesis).resolve()
    artifact=obj(r.get("artifact"))
    if (artifact.get("path")!=str(actual) or actual.name!="noesis" or actual.parent.name!="release" or
            actual.parent.parent.name!="target" or not sha(artifact.get("sha256")) or
            artifact["sha256"]!=file_sha(actual)):
        raise ValueError("invalid build receipt: executable path/digest")
    for stream in ("stdout","stderr"):
        if not isinstance(r.get(stream),str) or r.get(stream+"_sha256")!=data_sha(r[stream].encode()):
            raise ValueError("invalid build receipt: "+stream+" digest")
    validate_build_record(r["stdout"],Path(source),actual)


def verify_receipt(receipt,noesis,compiler):
    """Validate the receipt and recheck the pinned clean checkout and CLI startup."""
    validate_receipt_contents(receipt,noesis,compiler)
    try:
        checked_checkout(Path(receipt["source_path"]))
        help_result=subprocess.run([noesis,"--help"],check=True,capture_output=True,text=True,timeout=30)
    except (OSError,subprocess.SubprocessError) as exc:
        raise ValueError("build receipt source/CLI verification failed") from exc
    output=help_result.stdout+help_result.stderr
    if "Noesis (Νόησις) v1.2.0" not in output or "noesis build " not in output:
        raise ValueError("build receipt CLI did not show the pinned Noesis usage")


def build(source,out):
    source=checked_checkout(source)
    out=Path(out).resolve()
    if out==source or source in out.parents:
        raise ValueError("reference build output must be outside the pinned source checkout")
    out.mkdir(parents=True,exist_ok=False)
    compiler=rustc_identity()
    cargo=(Path(compiler["sysroot"])/"bin/cargo").resolve()
    if not cargo.is_file():
        raise ValueError("actual Cargo behind toolchain launcher is unavailable")
    cargo_info={"path":str(cargo),"sha256":file_sha(cargo),"version":probe([cargo,"--version"])}
    env={k:v for k,v in os.environ.items() if not k.startswith(("CARGO","RUST"))}
    env.update(**BUILD_ENV,CARGO_HOME=str(out/"cargo-home"),CARGO_TARGET_DIR=str(out/"target"),RUSTC=compiler["path"])
    result=subprocess.run([cargo,*BUILD_ARGS[1:]],cwd=source,env=env,capture_output=True,text=True)
    (out/"cargo.stdout.log").write_text(result.stdout)
    (out/"cargo.stderr.log").write_text(result.stderr)
    if result.returncode:
        raise ValueError(f"baseline cargo build failed ({result.returncode}); see build logs")
    checked_checkout(source)
    executable=out/"target/release/noesis"
    receipt={"schema":"noesis.baseline-release-receipt/1","source_revision":BASE,"source_tree":BASE_TREE,
             "source_path":str(source),"source_clean":True,"command":BUILD_ARGS,"rustc":compiler,
             "cargo":cargo_info,"artifact":{"path":str(executable),"sha256":file_sha(executable)},
             "stdout":result.stdout,"stdout_sha256":data_sha(result.stdout.encode()),
             "stderr":result.stderr,"stderr_sha256":data_sha(result.stderr.encode()),
             "exit_code":result.returncode,"environment":BUILD_ENV}
    verify_receipt(receipt,executable,compiler)
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=build(args.source,args.out)
    print(json.dumps({"artifact":result["artifact"],"receipt":str(args.out/"receipt.json")}))


if __name__=="__main__":
    main()
