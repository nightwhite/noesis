#!/usr/bin/env python3
"""Production Dogfooding Template: Hybrid Python + Noesis ML/Data-Plane Service.

Demonstrates calling formally verified (`0 unsafe`, `0 trusted`, 0 inner-loop
bounds checks) Noesis `!N2` hot-path kernels packaged by
`noesis::bind::generate_binding_package(..., BindTarget::Python)` directly from
Python using zero-copy PEP 3118 buffers (`memoryview`, `bytearray`, `array`).

Zero third-party Python dependencies required (standard library only).

Usage:
    python3 app.py --pkg-dir /path/to/generated/rerank_scan_kernels --verify [--json]
"""

from __future__ import annotations

import argparse
import array
import json
import math
import sys
from pathlib import Path
from typing import Any


# =============================================================================
# Pure Python Reference Implementations (100% Equivalent Semantics)
# =============================================================================


def py_json_structural_index(payload: bytes | bytearray | memoryview) -> list[int]:
    """Pure Python RFC 8259 JSON structural tokenizer (`{ } [ ] : ,`)."""
    in_string = False
    escaped = False
    tape: list[int] = []
    # Structural ASCII bytes: '{'=123, '}'=125, '['=91, ']'=93, ':'=58, ','=44
    for i, b in enumerate(payload):
        if in_string:
            if escaped:
                escaped = False
            elif b == 92:  # '\\'
                escaped = True
            elif b == 34:  # '"'
                in_string = False
        elif b == 34:  # '"'
            in_string = True
        elif b in (123, 125, 91, 93, 58, 44):
            tape.append(i)
    return tape


def py_q8_batch_rerank_argmax(
    query: array.array,
    bank: bytearray | bytes,
    rows: int,
    cols: int,
    scale: float,
    bias: float,
) -> tuple[int, list[float]]:
    """Pure Python @Q8 batch embedding similarity rerank + top-1 argmax."""
    if rows <= 0 or cols > len(query) or rows * cols > len(bank):
        raise ValueError("invalid shape")
    scores = [0.0] * rows
    best_idx = 0
    best_val = -math.inf
    for r in range(rows):
        base = r * cols
        acc = 0.0
        for c in range(cols):
            w = (float(bank[base + c]) + bias) * scale
            acc += w * query[c]
        scores[r] = acc
        if r == 0 or best_val < acc:
            best_val = acc
            best_idx = r
    return best_idx, scores


def py_q8_dequantize_relu(
    q8_buf: bytearray | bytes, scale: float, bias: float
) -> list[float]:
    """Pure Python fused @Q8 dequantization + ReLU."""
    out = [0.0] * len(q8_buf)
    for i, b in enumerate(q8_buf):
        v = (float(b) + bias) * scale
        out[i] = v if v > 0.0 else 0.0
    return out


def py_feature_tick_score(
    ts: array.array,
    prices: array.array,
    qtys: array.array,
    flags: array.array,
    min_ts: int,
    neg_fee_bias: float,
) -> float:
    """Pure Python columnar tick notional filter & FMA-equivalent accumulator."""
    n = len(ts)
    acc = 0.0
    for i in range(n):
        if (flags[i] & 1) != 0 and ts[i] >= min_ts:
            val = prices[i] * qtys[i] + neg_fee_bias
            if val > 0.0:
                acc += val
    return acc


# =============================================================================
# Deterministic Payload Builders (Shared with bench_python_vs_noesis.py)
# =============================================================================


class SplitMix64:
    """Deterministic 64-bit PRNG matching the Rust dogfooding harness."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def build_json_payload(target_bytes: int) -> bytearray:
    records = [
        b'{"id":1048576,"event":"order.fill","symbol":"NOE-USD","side":"buy","price":142.85,"qty":500,"note":"escaped \\"quote\\" and {braces:[1,2]}","path":"C:\\\\data\\\\feeds\\\\2026","meta":{"venue":"ARCX","maker":true,"flags":[1,0,3]}},',
        b'{"id":1048577,"event":"telemetry.span","service":"edge-router","trace_id":"9f8e7d6c5b4a3210","latency_us":418.75,"ok":true,"tags":["env:prod","region:us-west-2","uri:/v1/items?a=1,b=2"],"err":null},',
        b'{"id":1048578,"event":"chat.message","author":"alice_dev","body":"line1\\\\nline2\\\\\\"quoted}\\\\\\"end\\\\\\\\","reactions":[{"emoji":":rocket:","users":["bob","carol","dave"]},{"emoji":":fire:","users":[]}]},',
        b'{"id":1048579,"event":"metrics.batch","host":"xeon-042","cpu":[0.12,0.45,0.88,0.31],"mem":{"used_mb":16384,"free_mb":49152},"nested":{"a":{"b":{"c":[true,false,null,0,-123.45e6]}}}},',
    ]
    out = bytearray(b"[")
    idx = 0
    while len(out) + 300 < target_bytes:
        out.extend(records[idx % len(records)])
        idx += 1
    out.extend(
        b'{"id":9999999,"final":true,"escaped":"a\\\\\\"b\\\\"}","arr":[1,2,3]}]'
    )
    return out


def build_q8_dataset(
    rows: int, cols: int, winner_row: int
) -> tuple[array.array, bytearray]:
    rng = SplitMix64(0xD06F00D000000101)
    query = array.array("f")
    for c in range(cols):
        raw = float(rng.next_u64() & 0xFFFF) / 65535.0
        sign = -1.0 if (c % 3 == 0) else 1.0
        query.append(sign * (0.25 + raw))

    bank = bytearray(rows * cols)
    for r in range(rows):
        base = r * cols
        if r == winner_row:
            for c in range(cols):
                bank[base + c] = 248 if query[c] >= 0.0 else 8
        else:
            for c in range(cols):
                bank[base + c] = 96 + (rng.next_u64() % 64)
    return query, bank


def build_feature_ticks(
    n: int,
) -> tuple[array.array, array.array, array.array, array.array]:
    rng = SplitMix64(0xD06F00D000000102)
    ts = array.array("Q")
    prices = array.array("f")
    qtys = array.array("f")
    flags = array.array("I")
    for i in range(n):
        ts.append(1_700_000_000 + i * 3 + (rng.next_u64() % 7))
        prices.append(10.0 + float(rng.next_u64() % 5000) * 0.05)
        qtys.append(0.5 + float(rng.next_u64() % 200) * 0.25)
        flags.append(rng.next_u64() & 0xF)
    return ts, prices, qtys, flags


# =============================================================================
# Hybrid Python + Noesis Service Class
# =============================================================================


class HybridMlDataPlaneService:
    """Production Python service delegating hot-path compute to Noesis `.so`."""

    def __init__(self, kernel_module: Any) -> None:
        self._k = kernel_module
        if len(self._k.MODULE_BLAKE3_HEX) != 64:
            raise RuntimeError("invalid MODULE_BLAKE3_HEX on Noesis kernel module")

    @property
    def blake3_hex(self) -> str:
        return str(self._k.MODULE_BLAKE3_HEX)

    @property
    def package_version(self) -> str:
        return str(self._k.PACKAGE_VERSION)

    def scan_json_zero_copy(
        self, payload_mv: memoryview, out_tape_u32: array.array
    ) -> int:
        """Zero-copy JSON structural indexing into caller-owned `array('I')`."""
        return int(self._k.json_structural_index(payload_mv, out_tape_u32))

    def rerank_q8_zero_copy(
        self,
        query_f32: array.array,
        bank_u8: bytearray | memoryview,
        out_scores_f32: array.array,
        rows: int,
        cols: int,
        scale: float,
        bias: float,
    ) -> int:
        """Zero-copy @Q8 batch rerank + top-1 argmax returning best row index."""
        res = self._k.q8_batch_rerank_argmax(
            query_f32, bank_u8, out_scores_f32, rows, cols, scale, bias
        )
        return int(res.unwrap())

    def dequantize_relu_zero_copy(
        self,
        q8_in: bytearray | memoryview,
        out_f32: array.array,
        scale: float,
        bias: float,
    ) -> int:
        """Zero-copy fused @Q8 dequantize + ReLU into preallocated `array('f')`."""
        res = self._k.q8_dequantize_relu(q8_in, out_f32, scale, bias)
        return int(res.unwrap())

    def score_feature_ticks_zero_copy(
        self,
        ts: array.array,
        prices: array.array,
        qtys: array.array,
        flags: array.array,
        min_ts: int,
        neg_fee_bias: float,
    ) -> float:
        """Zero-copy columnar `FeatureTickSoaView` scoring over `array.array` columns."""
        view = self._k.FeatureTickSoaView(
            ts=memoryview(ts),
            price=memoryview(prices),
            qty=memoryview(qtys),
            flags=memoryview(flags),
        )
        return float(self._k.feature_tick_score(view, min_ts, neg_fee_bias))


def load_kernel_module(pkg_dir: str | None) -> Any:
    if pkg_dir:
        resolved = str(Path(pkg_dir).resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
    import rerank_scan_kernels  # type: ignore[import-not-found]

    return rerank_scan_kernels


def run_verify(pkg_dir: str | None) -> dict[str, Any]:
    mod = load_kernel_module(pkg_dir)
    svc = HybridMlDataPlaneService(mod)

    assert array.array("I").itemsize == 4, "expected 32-bit unsigned int array('I')"
    assert array.array("Q").itemsize == 8, "expected 64-bit unsigned long long array('Q')"
    assert array.array("f").itemsize == 4, "expected 32-bit float array('f')"

    # 1. Zero-copy JSON structural scan parity (including sliced memoryview!)
    raw = bytearray(b"HDR_") + build_json_payload(8192) + bytearray(b"_TRL")
    mv_slice = memoryview(raw)[4:-4]
    tape_u32 = array.array("I", [0]) * len(mv_slice)
    n_tok = svc.scan_json_zero_copy(mv_slice, tape_u32)
    py_tape = py_json_structural_index(mv_slice)
    assert n_tok == len(py_tape), f"json count mismatch: {n_tok} vs {len(py_tape)}"
    assert list(tape_u32[:n_tok]) == py_tape, "json tape byte-offset mismatch"
    assert int(mod.json_structural_count(mv_slice)) == n_tok

    # 2. Zero-copy @Q8 batch rerank + top-1 argmax parity
    rows, cols, winner = 128, 64, 91
    query, bank = build_q8_dataset(rows, cols, winner)
    scale, bias = 0.015625, -128.0
    out_scores = array.array("f", [0.0]) * rows
    got_top = svc.rerank_q8_zero_copy(
        query, memoryview(bank), out_scores, rows, cols, scale, bias
    )
    exp_top, exp_scores = py_q8_batch_rerank_argmax(
        query, bank, rows, cols, scale, bias
    )
    assert got_top == exp_top == winner, f"top1 mismatch: {got_top} vs {exp_top}"
    q8_max_err = max(abs(out_scores[i] - exp_scores[i]) for i in range(rows))
    assert q8_max_err < 1e-3, f"q8 max err too high: {q8_max_err}"

    # Verify algebraic NoesisResult Err(1) on invalid shapes
    err_res = mod.q8_batch_rerank_argmax(query, bank, out_scores, 0, cols, scale, bias)
    assert (not err_res.is_ok) and err_res.unwrap_err() == 1

    # 3. Zero-copy fused @Q8 dequantize + ReLU parity
    q8_vec = bank[:1024]
    deq_out = array.array("f", [0.0]) * len(q8_vec)
    n_deq = svc.dequantize_relu_zero_copy(memoryview(q8_vec), deq_out, scale, bias)
    assert n_deq == len(q8_vec)
    exp_deq = py_q8_dequantize_relu(q8_vec, scale, bias)
    deq_max_err = max(abs(deq_out[i] - exp_deq[i]) for i in range(len(q8_vec)))
    assert deq_max_err < 1e-5, f"dequantize_relu max err too high: {deq_max_err}"

    # 4. Zero-copy columnar FeatureTickSoaView parity
    ts, prices, qtys, flags = build_feature_ticks(4096)
    min_ts = ts[len(ts) // 3]
    neg_fee_bias = -12.5
    got_score = svc.score_feature_ticks_zero_copy(
        ts, prices, qtys, flags, min_ts, neg_fee_bias
    )
    exp_score = py_feature_tick_score(ts, prices, qtys, flags, min_ts, neg_fee_bias)
    tick_rel_err = abs(got_score - exp_score) / max(abs(exp_score), 1.0)
    assert tick_rel_err < 1e-4, f"tick score mismatch: {got_score} vs {exp_score}"

    # 5. PEP 3118 zero-copy safety invariants
    # 5a. Read-only `bytes` MUST be rejected for mutable output slice
    readonly_rejected = False
    try:
        mod.q8_dequantize_relu(q8_vec, bytes(len(q8_vec) * 4), scale, bias)
    except (TypeError, BufferError):
        readonly_rejected = True
    assert readonly_rejected, "readonly bytes must be rejected for mut<f32>"

    # 5b. Non-contiguous strided memoryview MUST be rejected
    noncontig_rejected = False
    try:
        mod.json_structural_count(memoryview(bytearray(32))[::2])
    except (BufferError, ValueError, TypeError):
        noncontig_rejected = True
    assert noncontig_rejected, "non-contiguous memoryview must be rejected"

    # 5c. Mismatched SoA column lengths MUST raise ValueError
    soa_mismatch_rejected = False
    try:
        bad_view = mod.FeatureTickSoaView(
            ts=ts, price=prices[:4], qty=qtys, flags=flags
        )
        mod.feature_tick_score(bad_view, min_ts, neg_fee_bias)
    except ValueError:
        soa_mismatch_rejected = True
    assert soa_mismatch_rejected, "mismatched SoA column lengths must raise ValueError"

    return {
        "status": "ok",
        "blake3_hex": svc.blake3_hex,
        "package_version": svc.package_version,
        "json_tokens_verified": n_tok,
        "q8_top1": got_top,
        "q8_max_err": q8_max_err,
        "dequantize_relu_max_err": deq_max_err,
        "tick_rel_err": tick_rel_err,
        "pep3118_safety_checks": {
            "readonly_rejected": readonly_rejected,
            "noncontiguous_rejected": noncontig_rejected,
            "soa_mismatch_rejected": soa_mismatch_rejected,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid Python+Noesis zero-copy ML/data-plane service"
    )
    parser.add_argument(
        "--pkg-dir",
        default=None,
        help="Directory containing generated `rerank_scan_kernels/` package",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run exact numerical/structural parity & PEP 3118 safety checks",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    args = parser.parse_args()

    result = run_verify(args.pkg_dir)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            "PYTHON_HYBRID_VERIFY_OK "
            f"blake3={result['blake3_hex'][:16]} "
            f"version={result['package_version']} "
            f"json_tokens={result['json_tokens_verified']} "
            f"q8_top1={result['q8_top1']} "
            f"q8_max_err={result['q8_max_err']:.2e}"
        )


if __name__ == "__main__":
    main()
