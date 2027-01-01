"""Count executed ISA probes in the real Q8 row kernel, not elapsed time."""
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile


def run(args):
    return subprocess.run(args, check=True, timeout=30, text=True, stdout=subprocess.PIPE).stdout


def probe_counts(log, base, size):
    # QEMU -d in_asm,exec,nochain logs each translated block's instructions
    # once, then each execution. Restrict to the dynamically loaded Q8 symbol,
    # excluding CPUID in libc and other code; count executions, not translations.
    blocks = {}
    current = None
    cpuid = xgetbv = 0
    for line in log.open():
        if line.startswith("IN:"):
            current = None
        insn = re.match(r"0x([0-9a-f]+):\s+(?:[0-9a-f]{2}\s+)+(\w+)", line)
        if insn:
            address = int(insn[1], 16)
            if current is None:
                current = address
                blocks.pop(current, None)
            if base <= current < base + size and insn[2] in ("cpuid", "xgetbv"):
                a, b = blocks.get(current, (0, 0))
                blocks[current] = (a + (insn[2] == "cpuid"), b + (insn[2] == "xgetbv"))
        elif line.startswith("Trace "):
            pc = re.search(r"\[[0-9a-f]+/([0-9a-f]+)/", line)
            if pc:
                a, b = blocks.get(int(pc[1], 16), (0, 0))
                cpuid += a
                xgetbv += b
    return cpuid, xgetbv


lib = Path(sys.argv[1]).absolute()
with tempfile.TemporaryDirectory(prefix="noesis-cpu-rows-") as tmp:
    tmp = Path(tmp)
    runner = tmp / "rows"
    run(["cc", "-O2", str(Path(__file__).with_name("rows.c")), "-ldl", "-o", str(runner)])
    run([str(runner), str(lib)])
    qemu = os.environ.get("NOESIS_TEST_QEMU_X86_64")
    if qemu:
        sym = next(line.split() for line in run(["objdump", "-T", str(lib)]).splitlines()
                   if line.endswith(" noesis_q8_batch_rerank"))
        size = int(sym[-2], 16)
        trace = tmp / "trace.log"
        out = run([qemu, "-cpu", "Haswell", "-d", "in_asm,exec,nochain", "-D",
                   str(trace), str(runner), str(lib)])
        base = int(re.search(r"q8=(0x[0-9a-f]+)", out)[1], 16)
        feature = re.search(r"leaf1=([0-9a-f]+) leaf7=([0-9a-f]+) xcr0=([0-9a-f]+)", out)
        leaf1, leaf7, xcr0 = (int(value, 16) for value in feature.groups())
        assert leaf1 & 0x1c000000 == 0x1c000000
        assert leaf7 & 0x40030000 == 0 and xcr0 == 7
        counts = probe_counts(trace, base, size)
        # Two invocations of eight full-vector rows, plus two tiny calls:
        # each full invocation probes leaf 0, leaf 1, then XCR0 once. Haswell
        # has XCR0=7 (no enabled ZMM state), so it never probes leaf 7 here.
        assert counts == (4, 2), f"expected once per invocation, got CPUID/XGETBV {counts}"
        print(f"Q8 Haswell CPUID/XGETBV counts = {counts}")

        for cpu in ("Haswell,-xsave", "qemu64"):
            out = run([qemu, "-cpu", cpu, str(runner), str(lib)])
            feature = re.search(r"leaf1=([0-9a-f]+) leaf7=([0-9a-f]+) xcr0=([0-9a-f]+)", out)
            leaf1, leaf7, xcr0 = (int(value, 16) for value in feature.groups())
            assert leaf1 & 0x0c000000 == 0
            assert leaf7 & 0x40030000 == 0 and xcr0 == 0
