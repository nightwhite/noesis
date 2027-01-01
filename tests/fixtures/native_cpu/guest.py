"""Run ISA probes with a baseline guest loader, independently of host ISA."""
from pathlib import Path
import os
import subprocess


def run(args, label):
    print(label, flush=True)
    result = subprocess.run(args, timeout=30, text=True, capture_output=True)
    if result.returncode:
        print(result.stdout, end="")
        print(result.stderr, end="")
        if "-D" in args:
            trace = Path(args[args.index("-D") + 1])
            if trace.is_file():
                with trace.open("rb") as log:
                    log.seek(max(0, trace.stat().st_size - 65536))
                    print(log.read().decode(errors="replace").splitlines()[-30:])
        result.check_returncode()
    return result.stdout


def build(source, runner):
    run(["cc", "-O2", "-march=x86-64", "-mtune=generic", "-mno-avx",
         str(Path(__file__).with_name(source)), "-ldl", "-o", str(runner)],
        f"build baseline x86-64 guest probe {source}")


def guest_command(qemu, cpu, runner, *args, trace=None):
    # Ubuntu's amd64v3 host loader itself executes AVX on startup. Pin the
    # guest loader and library search path; never start host Python in QEMU.
    command = [qemu, "-cpu", cpu, "-strace"]
    if trace:
        command += ["-d", "in_asm,exec,nochain", "-D", str(trace)]
    root = os.environ.get("NOESIS_TEST_GUEST_SYSROOT")
    if root:
        root = Path(root).absolute()
        libs = root / "usr/lib/x86_64-linux-gnu"
        loader = libs / "ld-linux-x86-64.so.2"
        if not loader.is_file() or not (libs / "libc.so.6").is_file():
            raise RuntimeError(f"missing baseline guest runtime in {root}")
        command += ["-L", str(root), str(loader), "--library-path", str(libs)]
    return command + [str(runner), *map(str, args)]
