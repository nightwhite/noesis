#![forbid(unsafe_code)]
//! Production Dogfooding Template: Hybrid Rust + Noesis Data-Plane Service.
//!
//! Demonstrates embedding formally verified (`0 unsafe`, `0 trusted`, 0 inner-loop
//! bounds checks) Noesis `!N2` hot-path kernels generated via
//! `noesis::bind::generate_binding_package(..., BindTarget::Rust)` into an
//! idiomatic `#![forbid(unsafe_code)]` Rust service with zero third-party crates.
//!
//! Usage:
//!   noesis-rust-hybrid-service --verify
//!   noesis-rust-hybrid-service --bench [--quick] [--json]

use std::env;
use std::fs;
use std::hint::black_box;
use std::process;
use std::time::Instant;

use data_plane_kernels::{
    json_structural_count, json_structural_index, q8_batch_rerank, q8_batch_rerank_argmax,
    tick_notional_filter, OrderTickSoaView, MODULE_BLAKE3_HEX, PACKAGE_VERSION,
};

// ============================================================================
// Pure Idiomatic Safe Rust Baselines (Zero unsafe, 100% Equivalent Semantics)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct OrderTickAoS {
    ts: u64,
    price: f32,
    qty: f32,
    flags: u32,
}

#[inline(never)]
fn rust_json_structural_index(buf: &[u8], tape: &mut [u32]) -> u64 {
    if buf.len() > tape.len() {
        return 0;
    }
    let mut in_string = false;
    let mut escaped = false;
    let mut w = 0usize;
    for (i, &b) in buf.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') {
            tape[w] = i as u32;
            w += 1;
        }
    }
    w as u64
}

#[inline(never)]
fn rust_json_structural_count(buf: &[u8]) -> u64 {
    let mut in_string = false;
    let mut escaped = false;
    let mut count = 0u64;
    for &b in buf {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') {
            count += 1;
        }
    }
    count
}

#[inline(never)]
fn rust_q8_batch_rerank_argmax(
    query: &[f32],
    bank: &[u8],
    scores: &mut [f32],
    rows: usize,
    cols: usize,
    scale: f32,
    bias: f32,
) -> Result<usize, u32> {
    if rows == 0 || cols > query.len() || rows > scores.len() {
        return Err(1);
    }
    let Some(total) = rows.checked_mul(cols) else {
        return Err(1);
    };
    if total > bank.len() {
        return Err(1);
    }
    for (r, slot) in scores.iter_mut().enumerate().take(rows) {
        let base = r * cols;
        let mut acc = 0.0_f32;
        for c in 0..cols {
            let w = (f32::from(bank[base + c]) + bias) * scale;
            acc += w * query[c];
        }
        *slot = acc;
    }
    let mut best_idx = 0usize;
    let mut best_val = scores[0];
    for (r, &v) in scores.iter().enumerate().take(rows).skip(1) {
        if best_val < v {
            best_val = v;
            best_idx = r;
        }
    }
    Ok(best_idx)
}

#[inline(never)]
fn rust_aos_tick_notional_filter(ticks: &[OrderTickAoS], min_ts: u64, neg_fee_bias: f32) -> f32 {
    ticks
        .iter()
        .filter(|t| (t.flags & 1) != 0 && t.ts >= min_ts)
        .map(|t| (t.price * t.qty + neg_fee_bias).max(0.0))
        .sum()
}

// ============================================================================
// Deterministic Production Payload Generators
// ============================================================================

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn build_json_payload(target_bytes: usize) -> Vec<u8> {
    let records: &[&[u8]] = &[
        br#"{"id":1048576,"event":"order.fill","symbol":"NOE-USD","side":"buy","price":142.85,"qty":500,"note":"escaped \"quote\" and {braces:[1,2]}","path":"C:\\data\\feeds\\2026","meta":{"venue":"ARCX","maker":true,"flags":[1,0,3]}},"#,
        br#"{"id":1048577,"event":"telemetry.span","service":"edge-router","trace_id":"9f8e7d6c5b4a3210","latency_us":418.75,"ok":true,"tags":["env:prod","region:us-west-2","uri:/v1/items?a=1,b=2"],"err":null},"#,
        br#"{"id":1048578,"event":"chat.message","author":"alice_dev","body":"line1\\nline2\\\"quoted}\\\"end\\\\","reactions":[{"emoji":":rocket:","users":["bob","carol","dave"]},{"emoji":":fire:","users":[]}]},"#,
        br#"{"id":1048579,"event":"metrics.batch","host":"xeon-042","cpu":[0.12,0.45,0.88,0.31],"mem":{"used_mb":16384,"free_mb":49152},"nested":{"a":{"b":{"c":[true,false,null,0,-123.45e6]}}}},"#,
    ];

    let mut out = Vec::with_capacity(target_bytes + 512);
    out.push(b'[');
    let mut idx = 0usize;
    while out.len() + 300 < target_bytes {
        out.extend_from_slice(records[idx % records.len()]);
        idx += 1;
    }
    out.extend_from_slice(br#"{"id":9999999,"final":true,"escaped":"a\\\"b\\"}","arr":[1,2,3]}]"#);
    out
}

fn build_q8_dataset(rows: usize, cols: usize, winner_row: usize) -> (Vec<f32>, Vec<u8>) {
    let mut rng = SplitMix64::new(0xD06F_00D0_0000_0001);
    let mut query = Vec::with_capacity(cols);
    for c in 0..cols {
        let raw = (rng.next_u64() & 0xFFFF) as f32 / 65535.0;
        let sign = if c % 3 == 0 { -1.0 } else { 1.0 };
        query.push(sign * (0.25 + raw));
    }

    let mut bank = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for &q in &query {
            if r == winner_row {
                // Plant a clear top-1 match aligned with the query signs so argmax is exact.
                bank.push(if q >= 0.0 { 248 } else { 8 });
            } else {
                let v = 96 + (rng.next_u64() % 64) as u8;
                bank.push(v);
            }
        }
    }
    (query, bank)
}

struct TickDataset {
    ts: Vec<u64>,
    price: Vec<f32>,
    qty: Vec<f32>,
    flags: Vec<u32>,
    aos: Vec<OrderTickAoS>,
}

fn build_tick_dataset(n: usize) -> TickDataset {
    let mut rng = SplitMix64::new(0xD06F_00D0_0000_0002);
    let mut ts = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut qty = Vec::with_capacity(n);
    let mut flags = Vec::with_capacity(n);
    let mut aos = Vec::with_capacity(n);

    for i in 0..n {
        let t = 1_700_000_000_u64 + ((i as u64) * 3) + (rng.next_u64() % 7);
        let p = 10.0 + ((rng.next_u64() % 5000) as f32) * 0.05;
        let q = 0.5 + ((rng.next_u64() % 200) as f32) * 0.25;
        let f = (rng.next_u64() & 0xF) as u32;
        ts.push(t);
        price.push(p);
        qty.push(q);
        flags.push(f);
        aos.push(OrderTickAoS {
            ts: t,
            price: p,
            qty: q,
            flags: f,
        });
    }

    TickDataset {
        ts,
        price,
        qty,
        flags,
        aos,
    }
}

// ============================================================================
// Zero-Unsafe Process CPU Time & Percentile Latency Measurement
// ============================================================================

/// Reads Linux kernel nanosecond CPU execution time for this process from
/// `/proc/self/schedstat` with zero `unsafe` code. Falls back to `None` on
/// non-Linux hosts where callers use wall time.
fn read_process_cpu_ns() -> Option<u64> {
    let raw = fs::read_to_string("/proc/self/schedstat").ok()?;
    let first = raw.split_whitespace().next()?;
    first.parse::<u64>().ok()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct LatencyStats {
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    mean_us: f64,
    cpu_us_per_req: f64,
    cpu_source: &'static str,
}

fn measure_workload<F: FnMut()>(
    warmup: usize,
    trials: usize,
    min_cpu_window_ms: u64,
    mut f: F,
) -> LatencyStats {
    for _ in 0..warmup {
        f();
    }
    let mut samples_us = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    // Measure OS process CPU time across a multi-tick window (`min_cpu_window_ms`)
    // so `/proc/self/schedstat` (4ms Linux kernel scheduler tick) yields accurate
    // per-request CPU microseconds even for sub-10us Noesis kernels.
    let cpu_start = read_process_cpu_ns();
    let wall_start = Instant::now();
    let mut cpu_iters = 0usize;
    let target = std::time::Duration::from_millis(min_cpu_window_ms);
    loop {
        f();
        cpu_iters += 1;
        if cpu_iters >= trials && wall_start.elapsed() >= target {
            break;
        }
    }
    let wall_total_us = wall_start.elapsed().as_secs_f64() * 1e6;
    let cpu_end = read_process_cpu_ns();

    samples_us.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = samples_us.iter().sum();
    let mean_us = sum / samples_us.len().max(1) as f64;

    let (cpu_us_per_req, cpu_source) = match (cpu_start, cpu_end) {
        (Some(s), Some(e)) if e > s => (
            ((e - s) as f64 / 1_000.0) / cpu_iters.max(1) as f64,
            "schedstat_ns",
        ),
        _ => (wall_total_us / cpu_iters.max(1) as f64, "wall_fallback"),
    };

    LatencyStats {
        p50_us: percentile(&samples_us, 0.50),
        p95_us: percentile(&samples_us, 0.95),
        p99_us: percentile(&samples_us, 0.99),
        mean_us,
        cpu_us_per_req,
        cpu_source,
    }
}

// ============================================================================
// Verification & Parity Suite
// ============================================================================

fn run_verify() -> Result<(), String> {
    if MODULE_BLAKE3_HEX.len() != 64 {
        return Err(format!(
            "unexpected MODULE_BLAKE3_HEX length: {}",
            MODULE_BLAKE3_HEX.len()
        ));
    }
    if PACKAGE_VERSION.is_empty() {
        return Err("empty PACKAGE_VERSION".to_string());
    }

    // 1. JSON structural tape & count parity across tricky escape/64B boundaries
    let mut json_buf = build_json_payload(16_384);
    json_buf.extend_from_slice(br#" {"tail":"x\\\"y\\","v":[1,2,3]}"#);
    let mut rust_tape = vec![0u32; json_buf.len()];
    let mut noe_tape = vec![0u32; json_buf.len()];

    let r_idx = rust_json_structural_index(&json_buf, &mut rust_tape);
    let n_idx = json_structural_index(&json_buf, &mut noe_tape);
    if r_idx != n_idx {
        return Err(format!(
            "json_structural_index count mismatch: rust={r_idx}, noesis={n_idx}"
        ));
    }
    let count = r_idx as usize;
    if rust_tape[..count] != noe_tape[..count] {
        return Err("json_structural_index tape offset mismatch".to_string());
    }
    let r_cnt = rust_json_structural_count(&json_buf);
    let n_cnt = json_structural_count(&json_buf);
    if r_cnt != n_cnt || n_cnt != n_idx {
        return Err(format!(
            "json_structural_count mismatch: rust={r_cnt}, noesis={n_cnt}, index={n_idx}"
        ));
    }

    // Guard check: undersized output tape returns 0 safely without panicking
    let mut small_tape = [0u32; 4];
    if json_structural_index(&json_buf, &mut small_tape) != 0 {
        return Err("expected 0 when output tape is shorter than input JSON".to_string());
    }

    // 2. @Q8 batch rerank + fused Result<usize, u32> argmax parity & error checks
    let (rows, cols, winner) = (256usize, 128usize, 173usize);
    let (query, bank) = build_q8_dataset(rows, cols, winner);
    let scale = 0.015_625_f32;
    let bias = -128.0_f32;
    let mut rust_scores = vec![0.0_f32; rows];
    let mut noe_scores = vec![0.0_f32; rows];
    let mut noe_scores_direct = vec![0.0_f32; rows];

    let r_top =
        rust_q8_batch_rerank_argmax(&query, &bank, &mut rust_scores, rows, cols, scale, bias)
            .map_err(|e| format!("rust rerank error: {e}"))?;
    let n_top = q8_batch_rerank_argmax(&query, &bank, &mut noe_scores, rows, cols, scale, bias)
        .map_err(|e| format!("noesis rerank error: {e}"))?;
    q8_batch_rerank(
        &query,
        &bank,
        &mut noe_scores_direct,
        rows,
        cols,
        scale,
        bias,
    );

    if r_top != n_top || n_top != winner {
        return Err(format!(
            "q8_batch_rerank_argmax mismatch: rust={r_top}, noesis={n_top}, expected={winner}"
        ));
    }
    let mut max_err = 0.0_f32;
    for r in 0..rows {
        let e1 = (rust_scores[r] - noe_scores[r]).abs();
        let e2 = (noe_scores[r] - noe_scores_direct[r]).abs();
        max_err = max_err.max(e1).max(e2);
    }
    if max_err > 1e-3 {
        return Err(format!(
            "q8_batch_rerank float parity error {max_err} > 1e-3"
        ));
    }

    // Algebraic error handling check (empty / bad shape -> Err(1))
    let err_empty = q8_batch_rerank_argmax(&query, &bank, &mut noe_scores, 0, cols, scale, bias);
    if err_empty != Err(1) {
        return Err(format!("expected Err(1) for rows=0, got {err_empty:?}"));
    }
    let err_oob = q8_batch_rerank_argmax(
        &query,
        &bank[..16],
        &mut noe_scores,
        rows,
        cols,
        scale,
        bias,
    );
    if err_oob != Err(1) {
        return Err(format!(
            "expected Err(1) for truncated bank, got {err_oob:?}"
        ));
    }

    // 3. Columnar OrderTickSoaView parity & length-mismatch safety check
    let ticks = build_tick_dataset(16_384);
    if OrderTickSoaView::try_new(&ticks.ts, &ticks.price[..4], &ticks.qty, &ticks.flags).is_ok() {
        return Err("OrderTickSoaView::try_new must reject unequal column lengths".to_string());
    }
    let view = OrderTickSoaView::try_new(&ticks.ts, &ticks.price, &ticks.qty, &ticks.flags)
        .map_err(|e| format!("OrderTickSoaView::try_new failed: {e}"))?;
    let min_ts = ticks.ts[ticks.ts.len() / 3];
    let neg_fee_bias = -12.5_f32;
    let r_notional = rust_aos_tick_notional_filter(&ticks.aos, min_ts, neg_fee_bias);
    let n_notional = tick_notional_filter(view, min_ts, neg_fee_bias);
    let rel_err = (r_notional - n_notional).abs() / r_notional.abs().max(1.0);
    if rel_err > 1e-4 {
        return Err(format!(
            "tick_notional_filter mismatch: rust={r_notional}, noesis={n_notional}, rel_err={rel_err}"
        ));
    }

    println!(
        "RUST_HYBRID_VERIFY_OK blake3={} version={} json_tokens={} q8_top1={} q8_max_err={:.2e} tick_rel_err={:.2e}",
        &MODULE_BLAKE3_HEX[..16],
        PACKAGE_VERSION,
        n_idx,
        n_top,
        max_err,
        rel_err
    );
    Ok(())
}

// ============================================================================
// Head-to-Head Production Benchmark (Pure Safe Rust vs Hybrid Rust+Noesis)
// ============================================================================

struct WorkloadResult {
    name: &'static str,
    workload_desc: String,
    trials: usize,
    parity_ok: bool,
    parity_detail: String,
    rust: LatencyStats,
    noesis: LatencyStats,
}

impl WorkloadResult {
    fn p50_speedup(&self) -> f64 {
        self.rust.p50_us / self.noesis.p50_us.max(1e-9)
    }

    fn p99_speedup(&self) -> f64 {
        self.rust.p99_us / self.noesis.p99_us.max(1e-9)
    }

    fn cpu_speedup(&self) -> f64 {
        self.rust.cpu_us_per_req / self.noesis.cpu_us_per_req.max(1e-9)
    }

    fn cpu_savings_pct(&self) -> f64 {
        if self.rust.cpu_us_per_req <= 0.0 {
            0.0
        } else {
            (1.0 - (self.noesis.cpu_us_per_req / self.rust.cpu_us_per_req)) * 100.0
        }
    }
}

fn run_benchmarks(quick: bool) -> Result<Vec<WorkloadResult>, String> {
    let trials = if quick { 20usize } else { 400usize };
    let warmup = if quick { 4usize } else { 24usize };
    let cpu_window_ms = if quick { 20u64 } else { 80u64 };

    // Workload 1: 256 KiB JSON structural tape indexing
    let json_target = if quick { 64 * 1024 } else { 256 * 1024 };
    let json_buf = build_json_payload(json_target);
    let mut rust_tape = vec![0u32; json_buf.len()];
    let mut noe_tape = vec![0u32; json_buf.len()];

    let r_toks = rust_json_structural_index(&json_buf, &mut rust_tape);
    let n_toks = json_structural_index(&json_buf, &mut noe_tape);
    let json_parity =
        r_toks == n_toks && rust_tape[..r_toks as usize] == noe_tape[..n_toks as usize];
    if !json_parity {
        return Err("JSON benchmark parity check failed".to_string());
    }

    let rust_json_stats = measure_workload(warmup, trials, cpu_window_ms, || {
        let n = rust_json_structural_index(black_box(&json_buf), black_box(&mut rust_tape));
        black_box(n);
    });
    let noe_json_stats = measure_workload(warmup, trials, cpu_window_ms, || {
        let n = json_structural_index(black_box(&json_buf), black_box(&mut noe_tape));
        black_box(n);
    });

    // Workload 2: @Q8 vector DB batch rerank + top-1 argmax
    let (q8_rows, q8_cols) = if quick {
        (512usize, 128usize)
    } else {
        (2048usize, 256usize)
    };
    let winner_row = q8_rows * 2 / 3;
    let (query, bank) = build_q8_dataset(q8_rows, q8_cols, winner_row);
    let scale = 0.015_625_f32;
    let bias = -128.0_f32;
    let mut r_scores = vec![0.0_f32; q8_rows];
    let mut n_scores = vec![0.0_f32; q8_rows];

    let r_top =
        rust_q8_batch_rerank_argmax(&query, &bank, &mut r_scores, q8_rows, q8_cols, scale, bias)
            .map_err(|e| format!("rust q8 error {e}"))?;
    let n_top = q8_batch_rerank_argmax(&query, &bank, &mut n_scores, q8_rows, q8_cols, scale, bias)
        .map_err(|e| format!("noesis q8 error {e}"))?;
    let max_q8_err = r_scores
        .iter()
        .zip(n_scores.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    if r_top != n_top || max_q8_err > 1e-3 {
        return Err(format!(
            "Q8 benchmark parity failed: rust_top={r_top}, noesis_top={n_top}, max_err={max_q8_err}"
        ));
    }

    let rust_q8_stats = measure_workload(warmup, trials, cpu_window_ms, || {
        let idx = rust_q8_batch_rerank_argmax(
            black_box(&query),
            black_box(&bank),
            black_box(&mut r_scores),
            q8_rows,
            q8_cols,
            scale,
            bias,
        );
        let _ = black_box(idx);
    });
    let noe_q8_stats = measure_workload(warmup, trials, cpu_window_ms, || {
        let idx = q8_batch_rerank_argmax(
            black_box(&query),
            black_box(&bank),
            black_box(&mut n_scores),
            q8_rows,
            q8_cols,
            scale,
            bias,
        );
        let _ = black_box(idx);
    });

    // Workload 3: Columnar OrderTickSoaView filter vs Idiomatic AoS slice filter
    let tick_rows = if quick { 65_536usize } else { 262_144usize };
    let ticks = build_tick_dataset(tick_rows);
    let min_ts = ticks.ts[tick_rows / 4];
    let neg_fee_bias = -15.0_f32;
    let soa_view = OrderTickSoaView::try_new(&ticks.ts, &ticks.price, &ticks.qty, &ticks.flags)
        .map_err(|e| format!("OrderTickSoaView error: {e}"))?;

    let r_sum = rust_aos_tick_notional_filter(&ticks.aos, min_ts, neg_fee_bias);
    let n_sum = tick_notional_filter(soa_view, min_ts, neg_fee_bias);
    let tick_rel_err = (r_sum - n_sum).abs() / r_sum.abs().max(1.0);
    if tick_rel_err > 1e-4 {
        return Err(format!(
            "tick benchmark parity failed: rust={r_sum}, noesis={n_sum}, rel_err={tick_rel_err}"
        ));
    }

    let rust_tick_stats = measure_workload(warmup, trials, cpu_window_ms, || {
        let s = rust_aos_tick_notional_filter(black_box(&ticks.aos), min_ts, neg_fee_bias);
        black_box(s);
    });
    let noe_tick_stats = measure_workload(warmup, trials, cpu_window_ms, || {
        let s = tick_notional_filter(black_box(soa_view), min_ts, neg_fee_bias);
        black_box(s);
    });

    // Workload 4: Composite end-to-end data-plane request (JSON ingest + @Q8 rerank + Tick filter)
    let pipe_json = build_json_payload(if quick { 32 * 1024 } else { 64 * 1024 });
    let mut pipe_r_tape = vec![0u32; pipe_json.len()];
    let mut pipe_n_tape = vec![0u32; pipe_json.len()];
    let (p_rows, p_cols) = if quick {
        (256usize, 128usize)
    } else {
        (1024usize, 128usize)
    };
    let (p_query, p_bank) = build_q8_dataset(p_rows, p_cols, p_rows / 2);
    let mut p_r_scores = vec![0.0_f32; p_rows];
    let mut p_n_scores = vec![0.0_f32; p_rows];
    let p_ticks = build_tick_dataset(if quick { 32_768 } else { 65_536 });
    let p_min_ts = p_ticks.ts[p_ticks.ts.len() / 4];
    let p_view =
        OrderTickSoaView::try_new(&p_ticks.ts, &p_ticks.price, &p_ticks.qty, &p_ticks.flags)
            .map_err(|e| format!("pipeline SoA error: {e}"))?;

    let pr_tok = rust_json_structural_index(&pipe_json, &mut pipe_r_tape);
    let pn_tok = json_structural_index(&pipe_json, &mut pipe_n_tape);
    let pr_top = rust_q8_batch_rerank_argmax(
        &p_query,
        &p_bank,
        &mut p_r_scores,
        p_rows,
        p_cols,
        scale,
        bias,
    )
    .map_err(|e| format!("pipe rust q8 error {e}"))?;
    let pn_top = q8_batch_rerank_argmax(
        &p_query,
        &p_bank,
        &mut p_n_scores,
        p_rows,
        p_cols,
        scale,
        bias,
    )
    .map_err(|e| format!("pipe noesis q8 error {e}"))?;
    let pr_sum = rust_aos_tick_notional_filter(&p_ticks.aos, p_min_ts, neg_fee_bias);
    let pn_sum = tick_notional_filter(p_view, p_min_ts, neg_fee_bias);
    let p_rel = (pr_sum - pn_sum).abs() / pr_sum.abs().max(1.0);
    if pr_tok != pn_tok || pr_top != pn_top || p_rel > 1e-4 {
        return Err("end-to-end pipeline parity check failed".to_string());
    }

    let rust_pipe_stats = measure_workload(warmup, trials, cpu_window_ms, || {
        let a = rust_json_structural_index(black_box(&pipe_json), black_box(&mut pipe_r_tape));
        let b = rust_q8_batch_rerank_argmax(
            black_box(&p_query),
            black_box(&p_bank),
            black_box(&mut p_r_scores),
            p_rows,
            p_cols,
            scale,
            bias,
        );
        let c = rust_aos_tick_notional_filter(black_box(&p_ticks.aos), p_min_ts, neg_fee_bias);
        let _ = black_box((a, b, c));
    });
    let noe_pipe_stats = measure_workload(warmup, trials, cpu_window_ms, || {
        let a = json_structural_index(black_box(&pipe_json), black_box(&mut pipe_n_tape));
        let b = q8_batch_rerank_argmax(
            black_box(&p_query),
            black_box(&p_bank),
            black_box(&mut p_n_scores),
            p_rows,
            p_cols,
            scale,
            bias,
        );
        let c = tick_notional_filter(black_box(p_view), p_min_ts, neg_fee_bias);
        let _ = black_box((a, b, c));
    });

    Ok(vec![
        WorkloadResult {
            name: "json_structural_index",
            workload_desc: format!(
                "{} KiB nested JSON ({} tokens)",
                json_buf.len() / 1024,
                n_toks
            ),
            trials,
            parity_ok: true,
            parity_detail: format!("exact tape match ({n_toks} u32 offsets)"),
            rust: rust_json_stats,
            noesis: noe_json_stats,
        },
        WorkloadResult {
            name: "q8_batch_rerank",
            workload_desc: format!("{q8_rows} x {q8_cols} @Q8 rerank + argmax"),
            trials,
            parity_ok: true,
            parity_detail: format!("exact top-1={n_top}, max_err={max_q8_err:.2e}"),
            rust: rust_q8_stats,
            noesis: noe_q8_stats,
        },
        WorkloadResult {
            name: "tick_notional_filter",
            workload_desc: format!("{tick_rows} OrderTick SoA vs AoS filter"),
            trials,
            parity_ok: true,
            parity_detail: format!("rel_err={tick_rel_err:.2e}"),
            rust: rust_tick_stats,
            noesis: noe_tick_stats,
        },
        WorkloadResult {
            name: "end_to_end_pipeline",
            workload_desc: format!(
                "{} KiB JSON + {p_rows}x{p_cols} @Q8 + {} ticks",
                pipe_json.len() / 1024,
                p_ticks.ts.len()
            ),
            trials,
            parity_ok: true,
            parity_detail: format!("exact tokens={pn_tok}, top-1={pn_top}, rel_err={p_rel:.2e}"),
            rust: rust_pipe_stats,
            noesis: noe_pipe_stats,
        },
    ])
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn print_json_report(results: &[WorkloadResult]) {
    println!("{{");
    println!("  \"service\": \"noesis-rust-hybrid-service\",");
    println!("  \"zero_unsafe_service\": true,");
    println!(
        "  \"module_blake3_hex\": \"{}\",",
        escape_json(MODULE_BLAKE3_HEX)
    );
    println!(
        "  \"package_version\": \"{}\",",
        escape_json(PACKAGE_VERSION)
    );
    println!("  \"workloads\": [");
    for (i, r) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        println!("    {{");
        println!("      \"name\": \"{}\",", escape_json(r.name));
        println!("      \"workload\": \"{}\",", escape_json(&r.workload_desc));
        println!("      \"trials\": {},", r.trials);
        println!("      \"parity_ok\": {},", r.parity_ok);
        println!(
            "      \"parity_detail\": \"{}\",",
            escape_json(&r.parity_detail)
        );
        println!(
            "      \"cpu_source\": \"{}\",",
            escape_json(r.noesis.cpu_source)
        );
        println!("      \"rust_p50_us\": {:.3},", r.rust.p50_us);
        println!("      \"rust_p95_us\": {:.3},", r.rust.p95_us);
        println!("      \"rust_p99_us\": {:.3},", r.rust.p99_us);
        println!("      \"rust_mean_us\": {:.3},", r.rust.mean_us);
        println!("      \"rust_cpu_us\": {:.3},", r.rust.cpu_us_per_req);
        println!("      \"noesis_p50_us\": {:.3},", r.noesis.p50_us);
        println!("      \"noesis_p95_us\": {:.3},", r.noesis.p95_us);
        println!("      \"noesis_p99_us\": {:.3},", r.noesis.p99_us);
        println!("      \"noesis_mean_us\": {:.3},", r.noesis.mean_us);
        println!("      \"noesis_cpu_us\": {:.3},", r.noesis.cpu_us_per_req);
        println!("      \"p50_speedup\": {:.3},", r.p50_speedup());
        println!("      \"p99_speedup\": {:.3},", r.p99_speedup());
        println!("      \"cpu_speedup\": {:.3},", r.cpu_speedup());
        println!("      \"cpu_savings_pct\": {:.2}", r.cpu_savings_pct());
        println!("    }}{comma}");
    }
    println!("  ]");
    println!("}}");
}

fn print_human_report(results: &[WorkloadResult]) {
    println!(
        "Hybrid Rust+Noesis Data-Plane Service (`#![forbid(unsafe_code)]`, blake3={}...)",
        &MODULE_BLAKE3_HEX[..16]
    );
    println!(
        "{:<24} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9}",
        "Workload", "Rust P50", "Noe P50", "Rust P99", "Noe P99", "P99 Spd", "CPU Save"
    );
    for r in results {
        println!(
            "{:<24} {:>8.1}us {:>8.1}us {:>8.1}us {:>8.1}us {:>8.2}x {:>8.1}%",
            r.name,
            r.rust.p50_us,
            r.noesis.p50_us,
            r.rust.p99_us,
            r.noesis.p99_us,
            r.p99_speedup(),
            r.cpu_savings_pct()
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut verify = false;
    let mut bench = false;
    let mut quick = false;
    let mut json = false;

    for arg in &args {
        match arg.as_str() {
            "--verify" => verify = true,
            "--bench" => bench = true,
            "--quick" => quick = true,
            "--json" => json = true,
            "-h" | "--help" => {
                eprintln!(
                    "Usage: noesis-rust-hybrid-service [--verify] [--bench] [--quick] [--json]"
                );
                return;
            }
            other => {
                eprintln!("unknown option: {other}");
                process::exit(2);
            }
        }
    }

    if !verify && !bench {
        verify = true;
        bench = true;
    }

    if verify {
        if let Err(e) = run_verify() {
            eprintln!("verify failed: {e}");
            process::exit(1);
        }
    }

    if bench {
        match run_benchmarks(quick) {
            Ok(results) => {
                if json {
                    print_json_report(&results);
                } else {
                    print_human_report(&results);
                }
            }
            Err(e) => {
                eprintln!("benchmark failed: {e}");
                process::exit(1);
            }
        }
    }
}
