"""Count executed ISA probes in the real Q8 row kernel, not elapsed time."""
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile
sys.dont_write_bytecode = True
from guest import build, guest_command, run


def raw_probe_counts(raw, scratch):
    # QEMU 10.2+ may log raw OBJD-T bytes instead of mnemonics. Decode whole
    # instruction streams; an 0f a2 or 0f 01 d0 in an immediate is NOT a probe.
    if b"\x0f\xa2" not in raw and b"\x0f\x01\xd0" not in raw:
        return 0, 0
    scratch.write_bytes(raw)
    decoded = subprocess.run(
        ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", str(scratch)],
        check=True, timeout=10, text=True, stdout=subprocess.PIPE,
    ).stdout
    probes = re.findall(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+(cpuid|xgetbv)\b",
                        decoded, re.MULTILINE)
    return probes.count("cpuid"), probes.count("xgetbv")


def probe_counts(log, base, size, scratch):
    # QEMU -d in_asm,exec,nochain logs each translated block's instructions
    # once, then each execution. Restrict to the dynamically loaded Q8 symbol,
    # excluding CPUID in libc and other code; count executions, not translations.
    blocks = {}
    current = None
    decoded = [0, 0]
    segments = []
    cpuid = xgetbv = 0

    def finish_block():
        nonlocal current, decoded, segments
        if current is not None and base <= current < base + size:
            for raw in segments:
                a, b = raw_probe_counts(raw, scratch)
                decoded[0] += a
                decoded[1] += b
            blocks[current] = tuple(decoded)
        current = None
        decoded = [0, 0]
        segments = []

    with log.open() as lines:
        for line in lines:
            if line.startswith("IN:"):
                finish_block()
                continue
            if line.startswith("Trace "):
                finish_block()
                pc = re.search(r"\[[0-9a-f]+/([0-9a-f]+)/", line)
                if pc:
                    a, b = blocks.get(int(pc[1], 16), (0, 0))
                    cpuid += a
                    xgetbv += b
                continue
            address = re.match(r"0x([0-9a-f]+):\s*(.*)", line)
            if address:
                if current is None:
                    current = int(address[1], 16)
                if not base <= current < base + size:
                    continue
                insn = re.match(r"(?:[0-9a-f]{2}\s+)+(\w+)", address[2])
                if insn:
                    decoded[0] += insn[1] == "cpuid"
                    decoded[1] += insn[1] == "xgetbv"
                else:
                    segments.append(bytearray())
            elif line.startswith("OBJD-T:") and segments:
                segments[-1].extend(bytes.fromhex(line.split(":", 1)[1].strip()))
    return cpuid, xgetbv


def check_trace_formats(tmp):
    # Both QEMU formats must count the actual CPUID and XGETBV once per
    # execution, ignore a CPUID-looking immediate and ignore unrelated code.
    log = tmp / "parser-fixture.log"
    scratch = tmp / "raw-block"
    executions = ("Trace 0: 0xabc [00000000/0000000000001000/1040c0b3/00000200]\n"
                  "Trace 0: 0xabc [00000000/0000000000001000/1040c0b3/00000200]\n")
    unrelated = "Trace 0: 0xdef [00000000/0000000000002000/1040c0b3/00000200]\n"
    log.write_text("IN: \n0x1000: b8 0f a2 00 00 movl $0xa20f, %eax\n"
                   "0x1005: 0f a2 cpuid\n0x1007: 0f 01 d0 xgetbv\n\n" + executions
                   + "IN: \n0x2000: 0f a2 cpuid\n\n" + unrelated)
    assert probe_counts(log, 0x1000, 0x10, scratch) == (2, 2)
    log.write_text("IN: \n0x1000: \nOBJD-T: b80fa200000fa2\n"
                   "OBJD-T: 0f01d0\n\n" + executions
                   + "IN: \n0x2000: \nOBJD-T: 0fa2\n\n" + unrelated)
    assert probe_counts(log, 0x1000, 0x10, scratch) == (2, 2)
    print("QEMU mnemonic and raw trace format controls passed", flush=True)


def features(output):
    feature = re.search(r"leaf1=([0-9a-f]+) leaf7=([0-9a-f]+) xcr0=([0-9a-f]+)", output)
    return tuple(int(value, 16) for value in feature.groups())


lib = Path(sys.argv[1]).absolute()
with tempfile.TemporaryDirectory(prefix="noesis-cpu-rows-") as tmp:
    tmp = Path(tmp)
    check_trace_formats(tmp)
    runner = tmp / "rows"
    build("rows.c", runner)
    print(run([str(runner), str(lib)], "native Q8/SoA/delimiter"), end="")
    qemu = os.environ.get("NOESIS_TEST_QEMU_X86_64")
    if qemu:
        sym = next(line.split() for line in run(["objdump", "-T", str(lib)],
                   "read emitted Q8 symbol").splitlines()
                   if line.endswith(" noesis_q8_batch_rerank"))
        size = int(sym[-2], 16)
        trace = tmp / "trace.log"
        print(run(guest_command(qemu, "Haswell", runner, "--control"),
                  "guest control (Haswell), no Noesis library"), end="")
        out = run(guest_command(qemu, "Haswell", runner, lib, trace=trace),
                  "guest Q8/SoA/delimiter and probe-count trace (Haswell)")
        print(out, end="")
        base = int(re.search(r"q8=(0x[0-9a-f]+)", out)[1], 16)
        leaf1, leaf7, xcr0 = features(out)
        assert leaf1 & 0x1c000000 == 0x1c000000
        assert leaf7 & 0x40030000 == 0 and xcr0 == 7
        counts = probe_counts(trace, base, size, tmp / "raw-block")
        # Two invocations of eight full-vector rows, plus two tiny calls:
        # each full invocation probes leaf 0, leaf 1, then XCR0 once. Haswell
        # has XCR0=7 (no enabled ZMM state), so it never probes leaf 7 here.
        assert counts == (4, 2), f"expected once per invocation, got CPUID/XGETBV {counts}"
        print(f"Q8 Haswell CPUID/XGETBV counts = {counts}", flush=True)

        for cpu in ("Haswell,-xsave", "qemu64"):
            print(run(guest_command(qemu, cpu, runner, "--control"),
                      f"guest control ({cpu}), no Noesis library"), end="")
            out = run(guest_command(qemu, cpu, runner, lib),
                      f"guest Q8/SoA/delimiter ({cpu})")
            print(out, end="")
            leaf1, leaf7, xcr0 = features(out)
            assert leaf1 & 0x0c000000 == 0
            assert leaf7 & 0x40030000 == 0 and xcr0 == 0
