//! Head-to-Head Native Benchmark: Noesis (`!N2` AOT) vs. Safe Rust (`rustc -O3`).
//!
//! Run with full native AVX-512 / NEON optimizations enabled on BOTH compilers:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_vs_rust

use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use noesis::sys::{compile_shared_lib, parse_sys_noe, render_sys_lens_report};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

// ============================================================================
// Baseline Rust Implementations (100% Safe Idiomatic & Hand-Tuned Rust)
// ============================================================================

#[derive(Clone, Copy)]
struct TickAoS {
    _ts: u64,
    price: f32,
    qty: f32,
    flags: u32,
}

#[inline(never)]
fn rust_idiomatic_aos_tick_filter(ticks: &[TickAoS], neg_fee_bias: f32) -> f32 {
    ticks
        .iter()
        .filter(|t| (t.flags & 1) != 0)
        .map(|t| (t.price * t.qty + neg_fee_bias).max(0.0))
        .sum()
}

#[inline(never)]
fn rust_safe_soa_tick_filter(
    prices: &[f32],
    qtys: &[f32],
    flags: &[u32],
    neg_fee_bias: f32,
) -> f32 {
    let n = prices.len().min(qtys.len()).min(flags.len());
    let mut acc = 0.0_f32;
    for i in 0..n {
        if (flags[i] & 1) != 0 {
            acc += (prices[i] * qtys[i] + neg_fee_bias).max(0.0);
        }
    }
    acc
}

#[inline(never)]
fn rust_idiomatic_json_delim_scan(buf: &[u8]) -> u64 {
    buf.iter()
        .filter(|&&b| matches!(b, b'{' | b'}' | b':' | b','))
        .count() as u64
}

#[inline(never)]
fn rust_safe_q8_batch_rerank(
    query: &[f32],
    q8_bank: &[u8],
    out_scores: &mut [f32],
    rows: usize,
    cols: usize,
    scale: f32,
    bias: f32,
) {
    if cols > query.len() || rows > out_scores.len() {
        return;
    }
    let Some(total) = rows.checked_mul(cols) else {
        return;
    };
    if total > q8_bank.len() {
        return;
    }
    for (r, slot) in out_scores.iter_mut().enumerate().take(rows) {
        let row_off = r * cols;
        let mut sum = 0.0_f32;
        for c in 0..cols {
            let w = (f32::from(q8_bank[row_off + c]) + bias) * scale;
            sum += w * query[c];
        }
        *slot = sum;
    }
}

#[inline(never)]
fn rust_std_lower_bound_batch(sorted_keys: &[u64], queries: &[u64]) -> u64 {
    queries
        .iter()
        .map(|&q| sorted_keys.partition_point(|&x| x < q) as u64)
        .sum()
}

fn measure_min_us<F: FnMut()>(warmup: usize, trials: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        if elapsed_us < best {
            best = elapsed_us;
        }
    }
    best
}

fn main() {
    let src = fs::read_to_string("examples/sys/systems_kernels.noe")
        .expect("failed to read examples/sys/systems_kernels.noe");
    let module = parse_sys_noe(&src).expect("parse failed");

    println!("{}", render_sys_lens_report(&module).unwrap());

    let so_path = PathBuf::from("/tmp/libnoesis_bench_kernels.so");
    compile_shared_lib(&module, "noesis", &so_path).expect("native compilation failed");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let fn_tick: unsafe extern "C" fn(
            *const f32,
            usize,
            *const f32,
            usize,
            *const u32,
            usize,
            f32,
        ) -> f32 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_soa_tick_filter").unwrap().as_ptr(),
        ));

        let fn_scan: unsafe extern "C" fn(*const u8, usize) -> u64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_json_delim_scan").unwrap().as_ptr(),
        ));

        let fn_rerank: unsafe extern "C" fn(
            *const f32,
            usize,
            *const u8,
            usize,
            *mut f32,
            usize,
            usize,
            usize,
            f32,
            f32,
        ) = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_q8_batch_rerank").unwrap().as_ptr(),
        ));

        let fn_bsearch: unsafe extern "C" fn(*const u64, usize, *const u64, usize) -> u64 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_branchless_lower_bound_batch")
                    .unwrap()
                    .as_ptr(),
            ));

        // --------------------------------------------------------------------
        // Benchmark 1: 1,048,576 Financial/Telemetry Ticks
        // --------------------------------------------------------------------
        let n_ticks = 1_048_576usize;
        let mut prices = Vec::with_capacity(n_ticks);
        let mut qtys = Vec::with_capacity(n_ticks);
        let mut flags = Vec::with_capacity(n_ticks);
        let mut aos_ticks = Vec::with_capacity(n_ticks);

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..n_ticks {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let p = 10.0 + ((rng >> 40) as f32) * 0.001;
            let q = 1.0 + (((rng >> 24) & 0xFFFF) as f32) * 0.01;
            let fl = ((rng >> 16) as u32) & 3;
            prices.push(p);
            qtys.push(q);
            flags.push(fl);
            aos_ticks.push(TickAoS {
                _ts: i as u64,
                price: p,
                qty: q,
                flags: fl,
            });
        }
        let neg_fee = -5.0_f32;

        let mut r_aos_out = 0.0_f32;
        let t_rust_aos = measure_min_us(5, 40, || {
            r_aos_out = rust_idiomatic_aos_tick_filter(black_box(&aos_ticks), black_box(neg_fee));
            black_box(r_aos_out);
        });

        let mut r_soa_out = 0.0_f32;
        let t_rust_soa = measure_min_us(5, 40, || {
            r_soa_out = rust_safe_soa_tick_filter(
                black_box(&prices),
                black_box(&qtys),
                black_box(&flags),
                black_box(neg_fee),
            );
            black_box(r_soa_out);
        });

        let mut noe_tick_out = 0.0_f32;
        let t_noesis_tick = measure_min_us(5, 40, || {
            noe_tick_out = fn_tick(
                black_box(prices.as_ptr()),
                black_box(prices.len()),
                black_box(qtys.as_ptr()),
                black_box(qtys.len()),
                black_box(flags.as_ptr()),
                black_box(flags.len()),
                black_box(neg_fee),
            );
            black_box(noe_tick_out);
        });

        let rel_err_tick = ((noe_tick_out - r_soa_out).abs() / r_soa_out.abs()) as f64;
        assert!(
            rel_err_tick < 1e-3,
            "tick parity mismatch: rust={r_soa_out} vs noesis={noe_tick_out}"
        );

        // --------------------------------------------------------------------
        // Benchmark 2: 16 MiB Raw JSON / Protocol Byte-Stream Scan
        // --------------------------------------------------------------------
        let pattern = br#"{"event":"trade","symbol":"NOE-USD","price":142.85,"qty":500,"ok":true}"#;
        let n_bytes = 16 * 1024 * 1024;
        let mut json_buf = Vec::with_capacity(n_bytes);
        while json_buf.len() < n_bytes {
            let take = pattern.len().min(n_bytes - json_buf.len());
            json_buf.extend_from_slice(&pattern[..take]);
        }

        let mut r_scan_cnt = 0u64;
        let t_rust_scan = measure_min_us(5, 40, || {
            r_scan_cnt = rust_idiomatic_json_delim_scan(black_box(&json_buf));
            black_box(r_scan_cnt);
        });

        let mut noe_scan_cnt = 0u64;
        let t_noesis_scan = measure_min_us(5, 40, || {
            noe_scan_cnt = fn_scan(black_box(json_buf.as_ptr()), black_box(json_buf.len()));
            black_box(noe_scan_cnt);
        });
        assert_eq!(r_scan_cnt, noe_scan_cnt);

        // --------------------------------------------------------------------
        // Benchmark 3: 4,096 × 256 @Q8 Quantized Vector Reranking (1M weights)
        // --------------------------------------------------------------------
        let rows = 4096usize;
        let cols = 256usize;
        let query: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.031).sin()).collect();
        let q8_bank: Vec<u8> = (0..rows * cols)
            .map(|i| ((i.wrapping_mul(73) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        let mut r_scores = vec![0.0_f32; rows];
        let mut noe_scores = vec![0.0_f32; rows];

        let t_rust_rerank = measure_min_us(5, 40, || {
            rust_safe_q8_batch_rerank(
                black_box(&query),
                black_box(&q8_bank),
                black_box(&mut r_scores),
                black_box(rows),
                black_box(cols),
                black_box(0.015625),
                black_box(-128.0),
            );
        });

        let t_noesis_rerank = measure_min_us(5, 40, || {
            fn_rerank(
                black_box(query.as_ptr()),
                black_box(query.len()),
                black_box(q8_bank.as_ptr()),
                black_box(q8_bank.len()),
                black_box(noe_scores.as_mut_ptr()),
                black_box(noe_scores.len()),
                black_box(rows),
                black_box(cols),
                black_box(0.015625),
                black_box(-128.0),
            );
        });

        for (a, b) in r_scores.iter().zip(noe_scores.iter()) {
            assert!(
                (a - b).abs() < 1e-3,
                "rerank parity mismatch: rust={a} vs noesis={b}"
            );
        }

        // --------------------------------------------------------------------
        // Benchmark 4: 131,072 Sorted Index Lookups over 65,536 u64 Keys
        // --------------------------------------------------------------------
        let n_keys = 65_536usize;
        let n_queries = 131_072usize;
        let mut sorted_keys = Vec::with_capacity(n_keys);
        let mut acc_k = 100u64;
        for _ in 0..n_keys {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            acc_k += (rng >> 58) + 1;
            sorted_keys.push(acc_k);
        }
        let max_key = *sorted_keys.last().unwrap() + 500;
        let mut queries = Vec::with_capacity(n_queries);
        for _ in 0..n_queries {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            queries.push(rng % max_key);
        }

        let mut r_bsearch_sum = 0u64;
        let t_rust_bsearch = measure_min_us(5, 30, || {
            r_bsearch_sum =
                rust_std_lower_bound_batch(black_box(&sorted_keys), black_box(&queries));
            black_box(r_bsearch_sum);
        });

        let mut noe_bsearch_sum = 0u64;
        let t_noesis_bsearch = measure_min_us(5, 30, || {
            noe_bsearch_sum = fn_bsearch(
                black_box(sorted_keys.as_ptr()),
                black_box(sorted_keys.len()),
                black_box(queries.as_ptr()),
                black_box(queries.len()),
            );
            black_box(noe_bsearch_sum);
        });
        assert_eq!(r_bsearch_sum, noe_bsearch_sum);

        println!(
            "================================================================================"
        );
        println!("  HEAD-TO-HEAD BENCHMARK: NOESIS (!N2 NATIVE) vs. SAFE RUST (rustc -O3)");
        println!(
            "================================================================================"
        );
        println!(
            "  1. Telemetry Tick Filter (1,048,576 ticks)\n\
             \x20    • Idiomatic Safe Rust (AoS + Iterator) : {:>8.2} µs\n\
             \x20    • Hand-Tuned Safe Rust (SoA Loop)      : {:>8.2} µs\n\
             \x20    • Noesis !N2 Native (Proven 0-BC SIMD) : {:>8.2} µs  --> {:.2}x vs AoS Rust | {:.2}x vs SoA Rust",
            t_rust_aos,
            t_rust_soa,
            t_noesis_tick,
            t_rust_aos / t_noesis_tick,
            t_rust_soa / t_noesis_tick
        );
        println!(
            "\n  2. JSON/Protocol Byte-Stream Scanner (16 MiB buffer)\n\
             \x20    • Idiomatic Safe Rust (Iterator match) : {:>8.2} µs  ({:>5.2} GB/s)\n\
             \x20    • Noesis !N2 Native (64-Lane StripMine): {:>8.2} µs  ({:>5.2} GB/s) --> {:.2}x vs Safe Rust",
            t_rust_scan,
            (n_bytes as f64 / 1e9) / (t_rust_scan / 1e6),
            t_noesis_scan,
            (n_bytes as f64 / 1e9) / (t_noesis_scan / 1e6),
            t_rust_scan / t_noesis_scan
        );
        println!(
            "\n  3. @Q8 Quantized Vector Rerank (4,096 x 256 = 1,048,576 weights, 2D Affine Proof)\n\
             \x20    • Safe Rust (2D index bounds-checked)  : {:>8.2} µs\n\
             \x20    • Noesis !N2 Native (Proven 0-BC SIMD) : {:>8.2} µs  --> {:.2}x vs Safe Rust",
            t_rust_rerank,
            t_noesis_rerank,
            t_rust_rerank / t_noesis_rerank
        );
        println!(
            "\n  4. Sorted Index Binary Search (131,072 queries over 65,536 u64 keys)\n\
             \x20    • Rust std `slice::partition_point`    : {:>8.2} µs\n\
             \x20    • Noesis !N2 Native (0-BC Branchless)  : {:>8.2} µs  --> {:.2}x vs Rust std",
            t_rust_bsearch,
            t_noesis_bsearch,
            t_rust_bsearch / t_noesis_bsearch
        );
        println!(
            "================================================================================"
        );

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}
