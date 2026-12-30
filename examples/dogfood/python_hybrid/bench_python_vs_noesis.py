#!/usr/bin/env python3
"""Head-to-Head Benchmark: Pure Python vs. Hybrid Python+Noesis Zero-Copy `.so`.

Measures real per-request latency distribution (P50, P95, P99, Mean in µs) AND
real OS process CPU time per request (`time.process_time_ns()`) across four
production ML & data-plane workloads, verifying 100% exact parity before timing.

Usage:
    python3 bench_python_vs_noesis.py --pkg-dir /path/to/generated/rerank_scan_kernels [--quick] [--json]
"""

from __future__ import annotations

import argparse
import array
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Import reference implementations and dataset generators from sibling `app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))
import app  # noqa: E402


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((len(sorted_vals) - 1) * p))
    idx = max(0, min(idx, len(sorted_vals) - 1))
    return sorted_vals[idx]


def measure(
    warmup: int, trials: int, fn: Callable[[], Any]
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples_us: list[float] = []
    cpu_t0 = time.process_time_ns()
    for _ in range(trials):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        samples_us.append((t1 - t0) / 1_000.0)
    cpu_t1 = time.process_time_ns()
    samples_us.sort()
    cpu_us_per_req = ((cpu_t1 - cpu_t0) / 1_000.0) / max(trials, 1)
    return {
        "p50_us": percentile(samples_us, 0.50),
        "p95_us": percentile(samples_us, 0.95),
        "p99_us": percentile(samples_us, 0.99),
        "mean_us": sum(samples_us) / max(len(samples_us), 1),
        "cpu_us": cpu_us_per_req,
    }


def build_entry(
    name: str,
    workload_desc: str,
    trials: int,
    parity_detail: str,
    py_stats: dict[str, float],
    noe_stats: dict[str, float],
) -> dict[str, Any]:
    p50_speedup = py_stats["p50_us"] / max(noe_stats["p50_us"], 1e-9)
    p99_speedup = py_stats["p99_us"] / max(noe_stats["p99_us"], 1e-9)
    cpu_speedup = py_stats["cpu_us"] / max(noe_stats["cpu_us"], 1e-9)
    cpu_savings_pct = (
        (1.0 - (noe_stats["cpu_us"] / py_stats["cpu_us"])) * 100.0
        if py_stats["cpu_us"] > 0.0
        else 0.0
    )
    return {
        "name": name,
        "workload": workload_desc,
        "trials": trials,
        "parity_ok": True,
        "parity_detail": parity_detail,
        "python_p50_us": round(py_stats["p50_us"], 3),
        "python_p95_us": round(py_stats["p95_us"], 3),
        "python_p99_us": round(py_stats["p99_us"], 3),
        "python_mean_us": round(py_stats["mean_us"], 3),
        "python_cpu_us": round(py_stats["cpu_us"], 3),
        "noesis_p50_us": round(noe_stats["p50_us"], 3),
        "noesis_p95_us": round(noe_stats["p95_us"], 3),
        "noesis_p99_us": round(noe_stats["p99_us"], 3),
        "noesis_mean_us": round(noe_stats["mean_us"], 3),
        "noesis_cpu_us": round(noe_stats["cpu_us"], 3),
        "p50_speedup": round(p50_speedup, 2),
        "p99_speedup": round(p99_speedup, 2),
        "cpu_speedup": round(cpu_speedup, 2),
        "cpu_savings_pct": round(cpu_savings_pct, 2),
    }


def run_benchmark(pkg_dir: str | None, quick: bool) -> dict[str, Any]:
    mod = app.load_kernel_module(pkg_dir)
    svc = app.HybridMlDataPlaneService(mod)

    py_trials = 8 if quick else 25
    py_warmup = 2 if quick else 4
    noe_trials = 40 if quick else 200
    noe_warmup = 5 if quick else 20

    results: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Workload 1: Zero-Copy JSON Structural Tape Indexing
    # -------------------------------------------------------------------------
    json_target = 16 * 1024 if quick else 64 * 1024
    json_buf = app.build_json_payload(json_target)
    json_mv = memoryview(json_buf)
    tape_u32 = array.array("I", [0]) * len(json_buf)

    py_tape = app.py_json_structural_index(json_buf)
    n_tok = svc.scan_json_zero_copy(json_mv, tape_u32)
    assert n_tok == len(py_tape) and list(tape_u32[:n_tok]) == py_tape

    py_json = measure(py_warmup, py_trials, lambda: app.py_json_structural_index(json_buf))
    noe_json = measure(
        noe_warmup, noe_trials, lambda: mod.json_structural_index(json_mv, tape_u32)
    )
    results.append(
        build_entry(
            "json_structural_index",
            f"{len(json_buf) // 1024} KiB nested JSON ({n_tok} tokens)",
            noe_trials,
            f"exact tape match ({n_tok} u32 offsets)",
            py_json,
            noe_json,
        )
    )

    # -------------------------------------------------------------------------
    # Workload 2: Zero-Copy @Q8 Batch Embedding Rerank + Top-1 Argmax
    # -------------------------------------------------------------------------
    rows, cols = (128, 128) if quick else (512, 128)
    winner = (rows * 2) // 3
    query, bank = app.build_q8_dataset(rows, cols, winner)
    bank_mv = memoryview(bank)
    out_scores = array.array("f", [0.0]) * rows
    scale, bias = 0.015625, -128.0

    exp_top, exp_scores = app.py_q8_batch_rerank_argmax(
        query, bank, rows, cols, scale, bias
    )
    got_top = svc.rerank_q8_zero_copy(
        query, bank_mv, out_scores, rows, cols, scale, bias
    )
    max_q8_err = max(abs(out_scores[i] - exp_scores[i]) for i in range(rows))
    assert got_top == exp_top == winner and max_q8_err < 1e-3

    py_q8 = measure(
        py_warmup,
        py_trials,
        lambda: app.py_q8_batch_rerank_argmax(query, bank, rows, cols, scale, bias),
    )
    noe_q8 = measure(
        noe_warmup,
        noe_trials,
        lambda: mod.q8_batch_rerank_argmax(
            query, bank_mv, out_scores, rows, cols, scale, bias
        ),
    )
    results.append(
        build_entry(
            "q8_batch_rerank",
            f"{rows} x {cols} @Q8 rerank + argmax",
            noe_trials,
            f"exact top-1={got_top}, max_err={max_q8_err:.2e}",
            py_q8,
            noe_q8,
        )
    )

    # -------------------------------------------------------------------------
    # Workload 3: Zero-Copy Fused @Q8 Dequantize + ReLU
    # -------------------------------------------------------------------------
    deq_len = 8192 if quick else 65536
    deq_in = bank[:deq_len]
    deq_mv = memoryview(deq_in)
    deq_out = array.array("f", [0.0]) * deq_len

    exp_deq = app.py_q8_dequantize_relu(deq_in, scale, bias)
    n_deq = svc.dequantize_relu_zero_copy(deq_mv, deq_out, scale, bias)
    max_deq_err = max(abs(deq_out[i] - exp_deq[i]) for i in range(deq_len))
    assert n_deq == deq_len and max_deq_err < 1e-5

    py_deq = measure(
        py_warmup,
        py_trials,
        lambda: app.py_q8_dequantize_relu(deq_in, scale, bias),
    )
    noe_deq = measure(
        noe_warmup,
        noe_trials,
        lambda: mod.q8_dequantize_relu(deq_mv, deq_out, scale, bias),
    )
    results.append(
        build_entry(
            "q8_dequantize_relu",
            f"{deq_len} @Q8 elements dequantize + ReLU",
            noe_trials,
            f"max_err={max_deq_err:.2e}",
            py_deq,
            noe_deq,
        )
    )

    # -------------------------------------------------------------------------
    # Workload 4: Zero-Copy Columnar FeatureTickSoaView Scoring
    # -------------------------------------------------------------------------
    tick_n = 8192 if quick else 65536
    ts, prices, qtys, flags = app.build_feature_ticks(tick_n)
    min_ts = ts[tick_n // 4]
    neg_fee_bias = -15.0
    soa_view = mod.FeatureTickSoaView(
        ts=memoryview(ts),
        price=memoryview(prices),
        qty=memoryview(qtys),
        flags=memoryview(flags),
    )

    exp_tick = app.py_feature_tick_score(ts, prices, qtys, flags, min_ts, neg_fee_bias)
    got_tick = float(mod.feature_tick_score(soa_view, min_ts, neg_fee_bias))
    tick_rel_err = abs(got_tick - exp_tick) / max(abs(exp_tick), 1.0)
    assert tick_rel_err < 1e-4

    py_tick = measure(
        py_warmup,
        py_trials,
        lambda: app.py_feature_tick_score(ts, prices, qtys, flags, min_ts, neg_fee_bias),
    )
    noe_tick = measure(
        noe_warmup,
        noe_trials,
        lambda: mod.feature_tick_score(soa_view, min_ts, neg_fee_bias),
    )
    results.append(
        build_entry(
            "feature_tick_score",
            f"{tick_n} FeatureTickSoaView columnar filter",
            noe_trials,
            f"rel_err={tick_rel_err:.2e}",
            py_tick,
            noe_tick,
        )
    )

    return {
        "service": "noesis-python-hybrid-service",
        "python_version": sys.version.split()[0],
        "module_blake3_hex": svc.blake3_hex,
        "package_version": svc.package_version,
        "zero_copy_protocol": "PEP 3118 memoryview/array -> native .so",
        "workloads": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Pure Python vs. Hybrid Python+Noesis zero-copy kernels"
    )
    parser.add_argument(
        "--pkg-dir",
        default=None,
        help="Directory containing generated `rerank_scan_kernels/` package",
    )
    parser.add_argument("--quick", action="store_true", help="Compact fast mode")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    report = run_benchmark(args.pkg_dir, args.quick)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Hybrid Python+Noesis Benchmark (Python {report['python_version']}, "
            f"blake3={report['module_blake3_hex'][:16]}...)"
        )
        print(
            f"{'Workload':<24} {'Py P50':>10} {'Noe P50':>10} "
            f"{'Py P99':>10} {'Noe P99':>10} {'P99 Spd':>9} {'CPU Save':>9}"
        )
        for r in report["workloads"]:
            print(
                f"{r['name']:<24} {r['python_p50_us']:>8.1f}us {r['noesis_p50_us']:>8.1f}us "
                f"{r['python_p99_us']:>8.1f}us {r['noesis_p99_us']:>8.1f}us "
                f"{r['p99_speedup']:>8.1f}x {r['cpu_savings_pct']:>8.2f}%"
            )


if __name__ == "__main__":
    main()
