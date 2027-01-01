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
    source = str(Path(__file__).with_name(source))
    command = ["cc", "-O2", "-march=x86-64", "-mtune=generic", "-mno-avx"]
    root = os.environ.get("NOESIS_TEST_GUEST_SYSROOT")
    if root:
        libs = Path(root).absolute() / "usr/lib/x86_64-linux-gnu"
        # Compiling C at baseline ISA does not alter the host CRT objects.
        # Link with the matching verified baseline package's real startup
        # objects and libc, avoiding every default host CRT/library.
        for name in ("Scrt1.o", "crti.o", "crtn.o", "libc.so.6", "ld-linux-x86-64.so.2"):
            if not (libs / name).is_file():
                raise RuntimeError(f"missing baseline guest link input: {name}")
        command += ["-fPIE", "-pie", "-nostdlib",
                    "-Wl,--dynamic-linker=/lib64/ld-linux-x86-64.so.2",
                    "-Wl,-rpath-link," + str(libs),
                    str(libs / "Scrt1.o"), str(libs / "crti.o"), source,
                    str(libs / "libc.so.6"), str(libs / "crtn.o")]
    else:
        command += [source, "-ldl"]
    run(command + ["-o", str(runner)], f"build baseline x86-64 guest probe {source}")
    notes = run(["readelf", "-n", str(runner)], f"verify guest ELF ISA note ({runner.name})")
    print(notes, end="", flush=True)
    # Do not remove or rewrite ISA metadata to get past the loader. A
    # host-CRT leak must fail here, before any CPU/model/noesis execution.
    required = [line.split("x86 ISA needed:", 1)[1].strip()
                for line in notes.splitlines() if "x86 ISA needed:" in line]
    if root:
        assert required == ["x86-64-baseline"], f"not a baseline guest ELF: {required}"
    else:
        assert all(level == "x86-64-baseline" for level in required), (
            f"not a baseline guest ELF: {required}")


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
