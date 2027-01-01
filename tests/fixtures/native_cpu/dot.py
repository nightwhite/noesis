"""Exercise the same actual emitted Stage-2 ELF on native and guest CPUs."""
from pathlib import Path
import os
import sys
import tempfile
sys.dont_write_bytecode = True
from guest import build, guest_command, run

lib = Path(sys.argv[1]).absolute()
mode = sys.argv[2]
with tempfile.TemporaryDirectory(prefix="noesis-cpu-dot-") as tmp:
    runner = Path(tmp) / "dot"
    build("dot.c", runner)
    print(run([str(runner), str(lib), mode], f"native dot ({mode})"), end="")
    qemu = os.environ.get("NOESIS_TEST_QEMU_X86_64")
    if qemu:
        for cpu in ("Haswell", "Haswell,-xsave", "qemu64"):
            # Diagnose loader/startup failures separately from generated code.
            print(run(guest_command(qemu, cpu, runner, "--control"),
                      f"guest control ({cpu}), no Noesis library"), end="")
            print(run(guest_command(qemu, cpu, runner, lib, "scalar"),
                      f"guest dot ({cpu}), same emitted ELF"), end="")
