//! Flagship Benchmark 1: Zero-Unsafe Zero-Copy JSON Structural Parser vs. Safe Rust (`rustc -O3`).
//!
//! Run with full native AVX-512 / NEON optimizations enabled on BOTH compilers:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_json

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
// Baseline Safe Rust Implementations (100% Idiomatic, Bounds-Checked)
// ============================================================================

#[inline(never)]
fn rust_safe_json_structural_index(buf: &[u8], tape: &mut [u32]) -> u64 {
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
fn rust_safe_json_structural_count(buf: &[u8]) -> u64 {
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

fn build_realistic_nested_json(target_bytes: usize) -> Vec<u8> {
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
    let src = fs::read_to_string("examples/sys/json_parser.noe")
        .expect("failed to read examples/sys/json_parser.noe");
    let module = parse_sys_noe(&src).expect("parse failed");

    println!("{}", render_sys_lens_report(&module).unwrap());

    let so_path = PathBuf::from(format!(
        "/tmp/libnoesis_bench_json_{}.so",
        std::process::id()
    ));
    compile_shared_lib(&module, "noesis", &so_path).expect("native compilation failed");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let fn_index: unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> u64 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_json_structural_index")
                    .unwrap()
                    .as_ptr(),
            ));

        let fn_count: unsafe extern "C" fn(*const u8, usize) -> u64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_json_structural_count")
                .unwrap()
                .as_ptr(),
        ));

        let target_bytes = 8 * 1024 * 1024;
        let json_buf = build_realistic_nested_json(target_bytes);
        let n_bytes = json_buf.len();

        let mut rust_tape = vec![0u32; n_bytes];
        let mut noe_tape = vec![0u32; n_bytes];

        let mut rust_cnt = 0u64;
        let t_rust_index = measure_min_us(3, 20, || {
            rust_cnt =
                rust_safe_json_structural_index(black_box(&json_buf), black_box(&mut rust_tape));
            black_box(rust_cnt);
        });

        let mut noe_cnt = 0u64;
        let t_noe_index = measure_min_us(3, 20, || {
            noe_cnt = fn_index(
                black_box(json_buf.as_ptr()),
                black_box(json_buf.len()),
                black_box(noe_tape.as_mut_ptr()),
                black_box(noe_tape.len()),
            );
            black_box(noe_cnt);
        });

        assert_eq!(
            noe_cnt, rust_cnt,
            "structural token count mismatch: noesis={noe_cnt} vs rust={rust_cnt}"
        );
        assert_eq!(
            &noe_tape[..noe_cnt as usize],
            &rust_tape[..rust_cnt as usize],
            "structural byte-offset tape mismatch between Noesis !N2 and Safe Rust"
        );

        let mut rust_count_only = 0u64;
        let t_rust_count = measure_min_us(3, 20, || {
            rust_count_only = rust_safe_json_structural_count(black_box(&json_buf));
            black_box(rust_count_only);
        });

        let mut noe_count_only = 0u64;
        let t_noe_count = measure_min_us(3, 20, || {
            noe_count_only = fn_count(black_box(json_buf.as_ptr()), black_box(json_buf.len()));
            black_box(noe_count_only);
        });

        assert_eq!(noe_count_only, rust_count_only);
        assert_eq!(noe_count_only, rust_cnt);

        let gb = n_bytes as f64 / 1e9;
        let rust_idx_gbps = gb / (t_rust_index / 1e6);
        let noe_idx_gbps = gb / (t_noe_index / 1e6);
        let rust_cnt_gbps = gb / (t_rust_count / 1e6);
        let noe_cnt_gbps = gb / (t_noe_count / 1e6);

        println!(
            "================================================================================"
        );
        println!("  FLAGSHIP BENCHMARK 1: ZERO-UNSAFE JSON STRUCTURAL PARSER (NOESIS !N2 vs RUST)");
        println!(
            "================================================================================"
        );
        println!(
            "  Payload: {:.2} MiB ({} bytes) realistic nested JSON | {} structural tokens\n",
            n_bytes as f64 / (1024.0 * 1024.0),
            n_bytes,
            rust_cnt
        );
        println!(
            "  1. Full Structural Tape Tokenizer (`json_structural_index` -> `mut<u32>`)\n\
             \x20    • Safe Rust (bounds-checked &[u8]/&mut[u32]) : {:>8.2} µs  ({:>5.2} GB/s)\n\
             \x20    • Noesis !N2 Native (0-unsafe, 0-BC SIMD)    : {:>8.2} µs  ({:>5.2} GB/s) --> {:.2}x vs Safe Rust",
            t_rust_index,
            rust_idx_gbps,
            t_noe_index,
            noe_idx_gbps,
            t_rust_index / t_noe_index
        );
        println!(
            "\n  2. Structural Token Counter (`json_structural_count` respecting strings/escapes)\n\
             \x20    • Safe Rust (bounds-checked &[u8])           : {:>8.2} µs  ({:>5.2} GB/s)\n\
             \x20    • Noesis !N2 Native (0-unsafe, 0-BC SIMD)    : {:>8.2} µs  ({:>5.2} GB/s) --> {:.2}x vs Safe Rust",
            t_rust_count,
            rust_cnt_gbps,
            t_noe_count,
            noe_cnt_gbps,
            t_rust_count / t_noe_count
        );
        println!(
            "\n  Parity: 100% byte-offset-for-byte-offset tape match ({} tokens verified)",
            noe_cnt
        );
        println!(
            "================================================================================"
        );

        dlclose(handle);
    }

    let _ = fs::remove_file(&so_path);
}
