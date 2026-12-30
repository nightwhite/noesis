//! Comprehensive Verification Suite for Flagship Multi-Core Noesis Server Showcase
//! (`M6/PR-5`, Issue #35).
//!
//! 16 end-to-end tests verifying:
//! - Formal `0 unsafe` + positive eliminated bounds-check compilation of `core::swisstable`,
//!   `core::json_tape`, and `core::q8_tensor` to native `-O3 -march=native` `.so` libraries.
//! - Exact HTTP/1.1 response parity between `NoesisShowcaseServer` and `RustBaselineServer`
//!   across `/health`, `/kv` (hit, miss, edge keys `0` & `u64::MAX`, invalid `400`),
//!   `/json/scan` (nested objects, escapes, 64-byte SIMD carry boundary, strict RFC 8259 errors),
//!   `/vector/rerank` (`1024 × 128` exact Top-K doc IDs & float scores within `1e-3`, plus
//!   `WorkStealingPool` parallel fan-out), and `404 Not Found`.
//! - HTTP/1.1 keep-alive connection reuse, pipelining, and fragmented TCP POST reassembly.
//! - Per-request `RequestArena` bump allocation, stable address, overflow rejection, and exact
//!   `arena_resets == requests_served` under a sustained 20,000+ request burst with bounded
//!   `/proc/self/status` `VmRSS` (`<= 2 MiB`, proving zero memory leaks).
//! - Clean graceful shutdown with idle keep-alive clients and valid Markdown report generation.

#[path = "../bench/server_showcase/mod.rs"]
mod server_showcase;

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::thread;
use std::time::{Duration, Instant};

use noesis::mcp::json::parse_json;
use noesis::net_std::HttpClient;

use server_showcase::loadgen::{
    read_vm_rss_kib, run_load_test, run_sustained_leak_test, LoadConfig, WorkloadKind,
};
use server_showcase::noesis_server::{
    NativeNoesisKernels, NoesisServerConfig, NoesisShowcaseServer, RequestArena,
};
use server_showcase::rust_baseline::RustBaselineServer;
use server_showcase::{
    build_sample_json_payload, build_sample_query_vector, format_rerank_request_json,
    render_showcase_markdown, run_showcase_benchmark, write_showcase_report, ShowcaseConfig,
    ShowcaseDataset,
};

/// Coordinates tests that measure process-wide `/proc/self/status` `VmRSS` so concurrent test
/// allocations inside the same `cargo test` binary cannot skew leak-proof RSS deltas.
static PROCESS_RSS_GATE: RwLock<()> = RwLock::new(());

fn rss_shared_guard() -> RwLockReadGuard<'static, ()> {
    PROCESS_RSS_GATE.read().unwrap_or_else(|e| e.into_inner())
}

fn rss_exclusive_guard() -> RwLockWriteGuard<'static, ()> {
    PROCESS_RSS_GATE.write().unwrap_or_else(|e| e.into_inner())
}

fn start_pair() -> (
    Arc<ShowcaseDataset>,
    NoesisShowcaseServer,
    RustBaselineServer,
) {
    let dataset = Arc::new(ShowcaseDataset::standard());
    let kernels = NativeNoesisKernels::global().expect("native core kernels must compile");
    let noesis =
        NoesisShowcaseServer::start(Arc::clone(&dataset), kernels, NoesisServerConfig::default())
            .expect("NoesisShowcaseServer must bind and start");
    let rust = RustBaselineServer::start(Arc::clone(&dataset))
        .expect("RustBaselineServer must bind and start");
    (dataset, noesis, rust)
}

fn extract_top_k(json_body: &str) -> (Vec<(usize, f64)>, usize, usize) {
    let val = parse_json(json_body).unwrap_or_else(|e| panic!("invalid JSON `{json_body}`: {e}"));
    let obj = val.as_object().expect("expected JSON object");
    let rows = obj
        .get("rows_scored")
        .and_then(|v| v.as_usize())
        .expect("missing rows_scored");
    let dims = obj
        .get("dims")
        .and_then(|v| v.as_usize())
        .expect("missing dims");
    let arr = obj
        .get("top_k")
        .and_then(|v| v.as_array())
        .expect("missing top_k array");
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let eobj = entry.as_object().expect("top_k item must be object");
        let id = eobj
            .get("id")
            .and_then(|v| v.as_usize())
            .expect("missing id");
        let score = eobj
            .get("score")
            .and_then(|v| v.as_f64())
            .expect("missing score");
        out.push((id, score));
    }
    (out, rows, dims)
}

// =============================================================================
// 1. Native `core::swisstable`, `core::json_tape`, `core::q8_tensor` Audit
// =============================================================================

#[test]
fn core_modules_verify_zero_unsafe_and_compile_native_so() {
    let _guard = rss_shared_guard();
    let kernels = NativeNoesisKernels::compile_fresh()
        .expect("fresh compilation of core::{swisstable,json_tape,q8_tensor} must succeed");
    let audit = kernels.audit_summary();

    assert_eq!(audit.modules.len(), 3);
    assert_eq!(audit.total_unsafe_blocks, 0, "must enforce 0 unsafe blocks");
    assert!(
        audit.total_eliminated_bounds_checks >= 50,
        "expected substantial statically eliminated bounds checks across the 3 core modules, got {}",
        audit.total_eliminated_bounds_checks
    );

    let names: Vec<&str> = audit.modules.iter().map(|m| m.name).collect();
    assert_eq!(names, vec!["swisstable", "json_tape", "q8_tensor"]);
    for m in &audit.modules {
        assert_eq!(m.unsafe_blocks, 0);
        assert!(m.function_count > 0);
        assert!(
            m.eliminated_bounds_checks > 0,
            "{} must have positive eliminated bounds checks",
            m.module_path
        );
        assert!(m.output_bytes > 0);
        assert_eq!(m.blake3_hex.len(), 64);
    }
}

// =============================================================================
// 2-8. Exact Response Parity Between Noesis Server and Rust Baseline
// =============================================================================

#[test]
fn health_endpoint_exact_parity() {
    let _guard = rss_shared_guard();
    let (_ds, mut noesis, mut rust) = start_pair();
    let mut cn = HttpClient::connect_loopback(noesis.port()).unwrap();
    let mut cr = HttpClient::connect_loopback(rust.port()).unwrap();

    let rn = cn.get("/health").unwrap();
    let rr = cr.get("/health").unwrap();

    assert_eq!(rn.status, 200);
    assert_eq!(rr.status, 200);
    assert_eq!(rn.body_str().unwrap(), r#"{"status":"ok"}"#);
    assert_eq!(rr.body_str().unwrap(), r#"{"status":"ok"}"#);
    assert_eq!(rn.header("content-type"), Some("application/json"));
    assert_eq!(rr.header("content-type"), Some("application/json"));

    noesis.shutdown();
    rust.shutdown();
}

#[test]
fn kv_endpoint_hit_miss_edge_keys_and_bad_request_parity() {
    let _guard = rss_shared_guard();
    let (ds, mut noesis, mut rust) = start_pair();
    let mut cn = HttpClient::connect_loopback(noesis.port()).unwrap();
    let mut cr = HttpClient::connect_loopback(rust.port()).unwrap();

    // Hits: key 0, mid keys, last even key, and u64::MAX boundary key.
    let hit_keys = [
        0u64,
        2,
        42,
        1024,
        ds.hit_key(12_345),
        ds.hit_key(30_000),
        u64::MAX,
    ];
    for key in hit_keys {
        let path = format!("/kv?key={key}");
        let rn = cn.get(&path).unwrap();
        let rr = cr.get(&path).unwrap();
        assert_eq!(rn.status, 200);
        assert_eq!(rr.status, 200);
        assert_eq!(
            rn.body_str().unwrap(),
            rr.body_str().unwrap(),
            "KV hit parity mismatch for key={key}"
        );
        assert!(rn.body_str().unwrap().contains(r#""found":true"#));
    }

    // Misses: odd keys & large absent keys.
    let miss_keys = [1u64, 3, 999_999, ds.miss_key(42), ds.miss_key(999)];
    for key in miss_keys {
        let path = format!("/kv?key={key}");
        let rn = cn.get(&path).unwrap();
        let rr = cr.get(&path).unwrap();
        assert_eq!(rn.status, 200);
        assert_eq!(rr.status, 200);
        assert_eq!(
            rn.body_str().unwrap(),
            rr.body_str().unwrap(),
            "KV miss parity mismatch for key={key}"
        );
        assert_eq!(
            rn.body_str().unwrap(),
            format!(r#"{{"found":false,"key":{key}}}"#)
        );
    }

    // Invalid key queries -> 400 Bad Request parity.
    for bad in ["/kv", "/kv?key=not_a_number", "/kv?key=-5"] {
        let rn = cn.get(bad).unwrap();
        let rr = cr.get(bad).unwrap();
        assert_eq!(rn.status, 400);
        assert_eq!(rr.status, 400);
        assert_eq!(rn.body_str().unwrap(), rr.body_str().unwrap());
    }

    noesis.shutdown();
    rust.shutdown();
}

#[test]
fn json_scan_nested_objects_escapes_and_64b_boundary_parity() {
    let _guard = rss_shared_guard();
    let (_ds, mut noesis, mut rust) = start_pair();
    let mut cn = HttpClient::connect_loopback(noesis.port()).unwrap();
    let mut cr = HttpClient::connect_loopback(rust.port()).unwrap();

    // Specifically construct a payload with a backslash at byte 63 carrying into byte 64!
    let mut boundary_esc = String::from(r#"{"pad":""#);
    while boundary_esc.len() < 63 {
        boundary_esc.push('x');
    }
    boundary_esc.push('\\');
    boundary_esc.push('"');
    boundary_esc.push_str(r#"{[:,]}","even":"\\","odd":"\\\"{}","arr":[1,2,3]}"#);

    let big_nested = build_sample_json_payload(16 * 1024);

    let payloads: Vec<&str> = vec![
        "{}",
        "[]",
        r#"{"a":1,"b":[true,false,null,"x:y,{z}"]}"#,
        r#"{"esc":"a\\","esc2":"a\\\"b","nested":{"k":[1,2,3],"m":{"p":true}}}"#,
        &boundary_esc,
        &big_nested,
    ];

    for payload in payloads {
        let rn = cn.post_json("/json/scan", payload).unwrap();
        let rr = cr.post_json("/json/scan", payload).unwrap();
        assert_eq!(rn.status, 200);
        assert_eq!(rr.status, 200);
        assert_eq!(
            rn.body_str().unwrap(),
            rr.body_str().unwrap(),
            "JSON scan parity mismatch for payload len={}",
            payload.len()
        );
        let parsed = parse_json(rn.body_str().unwrap()).unwrap();
        assert_eq!(
            parsed.as_object().unwrap().get("bytes").unwrap().as_usize(),
            Some(payload.len())
        );
    }

    noesis.shutdown();
    rust.shutdown();
}

#[test]
fn json_scan_strict_validation_errors_parity() {
    let _guard = rss_shared_guard();
    let (_ds, mut noesis, mut rust) = start_pair();
    let mut cn = HttpClient::connect_loopback(noesis.port()).unwrap();
    let mut cr = HttpClient::connect_loopback(rust.port()).unwrap();

    // Valid JSON in strict mode -> 200 OK
    let valid = r#"{"ok":true,"items":[1,2,{"k":"v\"x"}]}"#;
    let rn = cn.post_json("/json/scan?strict=1", valid).unwrap();
    let rr = cr.post_json("/json/scan?strict=1", valid).unwrap();
    assert_eq!(rn.status, 200);
    assert_eq!(rr.status, 200);
    assert_eq!(rn.body_str().unwrap(), rr.body_str().unwrap());

    // Malformed cases: unterminated string (1), unbalanced braces/brackets (3), control char (4).
    let invalid_cases = [
        (r#"{"unterminated":"abc"#, 1u64),
        (r#"{"unbalanced":[1,2}"#, 3u64),
        ("{\"ctrl\":\"bad\x07char\"}", 4u64),
    ];
    for (bad, exp_code) in invalid_cases {
        let rn = cn.post_json("/json/scan?strict=1", bad).unwrap();
        let rr = cr.post_json("/json/scan?strict=1", bad).unwrap();
        assert_eq!(rn.status, 400);
        assert_eq!(rr.status, 400);
        assert_eq!(rn.body_str().unwrap(), rr.body_str().unwrap());
        let parsed = parse_json(rn.body_str().unwrap()).unwrap();
        assert_eq!(
            parsed
                .as_object()
                .unwrap()
                .get("error_code")
                .and_then(|v| v.as_u64()),
            Some(exp_code)
        );
    }

    noesis.shutdown();
    rust.shutdown();
}

#[test]
fn vector_rerank_top_k_exact_ids_and_scores_parity() {
    let _guard = rss_shared_guard();
    let (ds, mut noesis, mut rust) = start_pair();
    let mut cn = HttpClient::connect_loopback(noesis.port()).unwrap();
    let mut cr = HttpClient::connect_loopback(rust.port()).unwrap();

    for &(seed, k) in &[(1u64, 1usize), (7, 5), (42, 10), (99, 5)] {
        let query = build_sample_query_vector(seed, ds.vec_cols);
        let body = format_rerank_request_json(&query, k);

        let rn = cn.post_json("/vector/rerank", &body).unwrap();
        let rr = cr.post_json("/vector/rerank", &body).unwrap();
        assert_eq!(rn.status, 200);
        assert_eq!(rr.status, 200);

        let (top_n, rows_n, dims_n) = extract_top_k(rn.body_str().unwrap());
        let (top_r, rows_r, dims_r) = extract_top_k(rr.body_str().unwrap());

        assert_eq!(rows_n, ds.vec_rows);
        assert_eq!(rows_r, ds.vec_rows);
        assert_eq!(dims_n, ds.vec_cols);
        assert_eq!(dims_r, ds.vec_cols);
        assert_eq!(top_n.len(), k);
        assert_eq!(top_r.len(), k);

        for idx in 0..k {
            assert_eq!(
                top_n[idx].0, top_r[idx].0,
                "seed={seed} k={k} rank={idx}: doc_id mismatch (noesis={} vs rust={})",
                top_n[idx].0, top_r[idx].0
            );
            let diff = (top_n[idx].1 - top_r[idx].1).abs();
            assert!(
                diff < 1e-3,
                "seed={seed} k={k} rank={idx}: score diff {diff} >= 1e-3 (noesis={} vs rust={})",
                top_n[idx].1,
                top_r[idx].1
            );
        }
    }

    // Wrong query dimension -> 400 Bad Request parity.
    let bad_body = r#"{"k":5,"query":[0.1,0.2,0.3]}"#;
    let rn = cn.post_json("/vector/rerank", bad_body).unwrap();
    let rr = cr.post_json("/vector/rerank", bad_body).unwrap();
    assert_eq!(rn.status, 400);
    assert_eq!(rr.status, 400);
    assert_eq!(rn.body_str().unwrap(), rr.body_str().unwrap());

    noesis.shutdown();
    rust.shutdown();
}

#[test]
fn vector_rerank_work_stealing_pool_parallel_fanout_parity() {
    let _guard = rss_shared_guard();
    let dataset = Arc::new(ShowcaseDataset::standard());
    let kernels = NativeNoesisKernels::global().unwrap();
    let cfg = NoesisServerConfig {
        num_workers: 4,
        parallel_rerank: true,
        ..NoesisServerConfig::default()
    };
    let mut noesis = NoesisShowcaseServer::start(Arc::clone(&dataset), kernels, cfg).unwrap();
    let mut rust = RustBaselineServer::start(Arc::clone(&dataset)).unwrap();

    let mut cn = HttpClient::connect_loopback(noesis.port()).unwrap();
    let mut cr = HttpClient::connect_loopback(rust.port()).unwrap();

    let query = build_sample_query_vector(1234, dataset.vec_cols);
    let body = format_rerank_request_json(&query, 8);

    let r_par = cn.post_json("/vector/rerank?parallel=1", &body).unwrap();
    let r_seq = cn.post_json("/vector/rerank?parallel=0", &body).unwrap();
    let r_rust = cr.post_json("/vector/rerank", &body).unwrap();

    assert_eq!(r_par.status, 200);
    assert_eq!(r_seq.status, 200);
    assert_eq!(r_rust.status, 200);
    // Bit-for-bit identical between WorkStealingPool parallel fan-out and single-core Noesis!
    assert_eq!(r_par.body_str().unwrap(), r_seq.body_str().unwrap());
    assert!(
        noesis.parallel_reranks_executed() >= 1,
        "WorkStealingPool parallel rerank fan-out must have executed"
    );

    let (top_par, _, _) = extract_top_k(r_par.body_str().unwrap());
    let (top_rust, _, _) = extract_top_k(r_rust.body_str().unwrap());
    for (p, r) in top_par.iter().zip(top_rust.iter()) {
        assert_eq!(p.0, r.0);
        assert!((p.1 - r.1).abs() < 1e-3);
    }

    noesis.shutdown();
    rust.shutdown();
}

#[test]
fn not_found_404_and_keep_alive_continuity_parity() {
    let _guard = rss_shared_guard();
    let (_ds, mut noesis, mut rust) = start_pair();
    let mut cn = HttpClient::connect_loopback(noesis.port()).unwrap();
    let mut cr = HttpClient::connect_loopback(rust.port()).unwrap();

    let rn = cn.get("/does-not-exist").unwrap();
    let rr = cr.get("/does-not-exist").unwrap();
    assert_eq!(rn.status, 404);
    assert_eq!(rr.status, 404);
    assert_eq!(rn.body_str().unwrap(), rr.body_str().unwrap());
    assert_eq!(
        rn.body_str().unwrap(),
        r#"{"error":"not_found","path":"/does-not-exist"}"#
    );

    // Keep-alive socket remains healthy after a 404 response.
    let rn2 = cn.get("/health").unwrap();
    let rr2 = cr.get("/health").unwrap();
    assert_eq!(rn2.status, 200);
    assert_eq!(rr2.status, 200);
    assert_eq!(cn.connection_count(), 1);
    assert_eq!(cr.connection_count(), 1);

    noesis.shutdown();
    rust.shutdown();
}

// =============================================================================
// 9-10. Keep-Alive Pipelining & Per-Request `RequestArena` Unit Proof
// =============================================================================

#[test]
fn http11_keep_alive_connection_reuse_and_pipelining() {
    let _guard = rss_shared_guard();
    let (ds, mut noesis, mut rust) = start_pair();
    let mut client = HttpClient::connect_loopback(noesis.port()).unwrap();
    for i in 0..50usize {
        let resp = if i % 2 == 0 {
            client.get("/health").unwrap()
        } else {
            client.get(&format!("/kv?key={}", ds.hit_key(i))).unwrap()
        };
        assert_eq!(resp.status, 200);
    }
    assert_eq!(client.connection_count(), 1);
    assert_eq!(client.requests_on_current_conn(), 50);

    // Also test two pipelined HTTP/1.1 requests sent in a single TCP write!
    let mut raw_stream = TcpStream::connect(("127.0.0.1", noesis.port())).unwrap();
    raw_stream.set_nodelay(true).unwrap();
    raw_stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let pipelined = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nConnection: keep-alive\r\n\r\n\
         GET /kv?key=0 HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nConnection: close\r\n\r\n",
        p = noesis.port()
    );
    raw_stream.write_all(pipelined.as_bytes()).unwrap();
    let mut collected = Vec::new();
    raw_stream.read_to_end(&mut collected).unwrap();
    let text = String::from_utf8(collected).unwrap();
    assert!(text.contains(r#"{"status":"ok"}"#));
    assert!(text.contains(r#""found":true,"key":0"#));

    assert_eq!(noesis.arena_resets(), noesis.requests_served());
    noesis.shutdown();
    rust.shutdown();
}

#[test]
fn request_arena_unit_reset_alignment_and_overflow_safety() {
    let _guard = rss_shared_guard();
    let mut arena = RequestArena::new(4096);
    let base_addr = arena.raw_addr();
    assert_eq!(arena.alignment(), 64);
    assert_eq!(base_addr % 64, 0);
    assert_eq!(arena.offset(), 0);
    assert_eq!(arena.resets(), 0);

    {
        let b = arena.alloc_bytes(13, 1).unwrap();
        b.fill(0xAA);
        let u = arena.alloc_u32_slice(16).unwrap();
        assert_eq!(u.len(), 16);
        u[0] = 42;
        u[15] = 99;
        let f = arena.alloc_f32_slice(32).unwrap();
        assert_eq!(f.len(), 32);
        f[0] = 1.25;
    }
    assert!(arena.offset() > 0);
    let peak = arena.peak_offset();
    assert!(peak >= 13 + 64 + 128);
    // Overflow returns None cleanly without panicking or reallocating.
    assert!(arena.alloc_bytes(8192, 8).is_none());

    // Reset restores offset to 0 while preserving exact allocation address.
    arena.reset();
    assert_eq!(arena.offset(), 0);
    assert_eq!(arena.resets(), 1);
    assert_eq!(arena.raw_addr(), base_addr);
    assert_eq!(arena.peak_offset(), peak);
}

// =============================================================================
// 11-13. Concurrent Multi-Client Load Tests & Sustained 20,000+ Leak Proof
// =============================================================================

#[test]
fn concurrent_multi_client_keep_alive_load_noesis() {
    let _guard = rss_shared_guard();
    let dataset = Arc::new(ShowcaseDataset::standard());
    let kernels = NativeNoesisKernels::global().unwrap();
    let mut server =
        NoesisShowcaseServer::start(Arc::clone(&dataset), kernels, NoesisServerConfig::default())
            .unwrap();

    let cfg = LoadConfig {
        connections: 8,
        warmup_per_conn: 25,
        requests_per_conn: 250,
        workload: WorkloadKind::Mixed,
        json_payload_bytes: 4096,
    };
    let m = run_load_test(server.port(), &dataset, &cfg).unwrap();
    assert_eq!(m.errors, 0, "expected 0 errors on concurrent Noesis load");
    assert_eq!(m.total_requests, 2_000);
    assert!(m.qps > 0.0);
    assert!(m.p50_us <= m.p95_us && m.p95_us <= m.p99_us);
    assert_eq!(server.arena_resets(), server.requests_served());
    assert!(server.requests_served() >= 2_200);

    server.shutdown();
}

#[test]
fn concurrent_multi_client_keep_alive_load_rust_baseline() {
    let _guard = rss_shared_guard();
    let dataset = Arc::new(ShowcaseDataset::standard());
    let mut server = RustBaselineServer::start(Arc::clone(&dataset)).unwrap();

    let cfg = LoadConfig {
        connections: 8,
        warmup_per_conn: 25,
        requests_per_conn: 250,
        workload: WorkloadKind::Mixed,
        json_payload_bytes: 4096,
    };
    let m = run_load_test(server.port(), &dataset, &cfg).unwrap();
    assert_eq!(
        m.errors, 0,
        "expected 0 errors on concurrent Rust baseline load"
    );
    assert_eq!(m.total_requests, 2_000);
    assert!(m.qps > 0.0);
    assert!(m.p50_us <= m.p95_us && m.p95_us <= m.p99_us);
    assert!(server.requests_served() >= 2_200);

    server.shutdown();
}

#[test]
fn sustained_20k_burst_proves_arena_reset_and_zero_memory_leak() {
    let _guard = rss_exclusive_guard();
    let dataset = Arc::new(ShowcaseDataset::standard());
    let kernels = NativeNoesisKernels::global().unwrap();
    let mut server =
        NoesisShowcaseServer::start(Arc::clone(&dataset), kernels, NoesisServerConfig::default())
            .unwrap();

    // 8 concurrent keep-alive connections × 2,600 requests = 20,800 measured requests (+ 800 warmup)!
    let cfg = LoadConfig {
        connections: 8,
        warmup_per_conn: 100,
        requests_per_conn: 2_600,
        workload: WorkloadKind::KvLookup,
        json_payload_bytes: 4096,
    };
    let res = run_sustained_leak_test(server.port(), &dataset, &cfg).unwrap();

    assert_eq!(
        res.load.errors, 0,
        "sustained 20k+ burst must have 0 errors"
    );
    assert_eq!(res.load.total_requests, 20_800);
    assert!(server.requests_served() >= 21_600);
    assert_eq!(
        server.arena_resets(),
        server.requests_served(),
        "every handled request must reset its worker's RequestArena to offset 0"
    );
    assert!(
        server.max_arena_peak_bytes() <= server.arena_capacity_bytes(),
        "arena peak {} exceeded fixed capacity {}",
        server.max_arena_peak_bytes(),
        server.arena_capacity_bytes()
    );

    // On Linux, `/proc/self/status` VmRSS must be readable and bounded (`<= 2 MiB` growth post-warmup).
    if let Some(cur_rss) = read_vm_rss_kib() {
        assert!(cur_rss > 0);
        assert!(
            res.rss_delta_kib <= 2048,
            "post-warmup VmRSS growth {} KiB exceeded 2048 KiB (2 MiB) leak bound (pre={}, post_warm={}, post_sustained={})",
            res.rss_delta_kib,
            res.rss_before_warmup_kib,
            res.rss_after_warmup_kib,
            res.rss_after_sustained_kib
        );
    }

    server.shutdown();
}

// =============================================================================
// 14-16. Fragmented TCP Reassembly, Graceful Shutdown, and Markdown Report
// =============================================================================

#[test]
fn fragmented_tcp_post_body_handling_parity() {
    let _guard = rss_shared_guard();
    let (_ds, mut noesis, mut rust) = start_pair();
    let payload = build_sample_json_payload(8192);

    let send_fragmented = |port: u16| -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_nodelay(true).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let full = format!(
            "POST /json/scan HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        let bytes = full.as_bytes();
        // Send in fragmented 37-byte chunks with brief pauses to exercise multi-read reassembly.
        for chunk in bytes.chunks(37) {
            s.write_all(chunk).unwrap();
            thread::sleep(Duration::from_micros(20));
        }
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let (_, body) = resp.split_once("\r\n\r\n").expect("missing HTTP body");
        body.to_string()
    };

    let body_n = send_fragmented(noesis.port());
    let body_r = send_fragmented(rust.port());
    assert_eq!(body_n, body_r);
    assert!(body_n.contains(&format!(r#""bytes":{}"#, payload.len())));

    noesis.shutdown();
    rust.shutdown();
}

#[test]
fn graceful_shutdown_joins_cleanly_with_idle_keep_alive_clients() {
    let _guard = rss_shared_guard();
    let (_ds, mut noesis, mut rust) = start_pair();

    // Open 4 persistent keep-alive clients on each server and leave them idle.
    let mut noesis_clients: Vec<HttpClient> = (0..4)
        .map(|_| {
            let mut c = HttpClient::connect_loopback(noesis.port()).unwrap();
            assert_eq!(c.get("/health").unwrap().status, 200);
            c
        })
        .collect();
    let mut rust_clients: Vec<HttpClient> = (0..4)
        .map(|_| {
            let mut c = HttpClient::connect_loopback(rust.port()).unwrap();
            assert_eq!(c.get("/health").unwrap().status, 200);
            c
        })
        .collect();

    let t0 = Instant::now();
    noesis.shutdown();
    rust.shutdown();
    let elapsed = t0.elapsed();

    assert!(
        elapsed < Duration::from_secs(2),
        "graceful shutdown with idle keep-alive clients took too long: {elapsed:?}"
    );
    drop(noesis_clients.drain(..));
    drop(rust_clients.drain(..));
}

#[test]
fn showcase_report_generation_produces_valid_markdown() {
    let _guard = rss_exclusive_guard();
    let cfg = ShowcaseConfig::quick();
    let report = run_showcase_benchmark(&cfg).expect("quick showcase benchmark must succeed");
    assert_eq!(report.workloads.len(), 4);
    assert_eq!(report.kernel_audit.total_unsafe_blocks, 0);
    assert!(report.kernel_audit.total_eliminated_bounds_checks > 0);
    assert_eq!(
        report.noesis_arena_resets_sustained,
        report.noesis_requests_sustained
    );
    assert!(report.noesis_sustained.rss_delta_kib <= 2048);

    let md = render_showcase_markdown(&report);
    for required in [
        "# Flagship Server Showcase",
        "## Host Environment",
        "## Headline Summary",
        "## 1. End-to-End HTTP/1.1 Keep-Alive Throughput & Latency",
        "## 2. Sustained Load & Zero-Memory-Leak Proof",
        "## 3. Formally Verified Native Noesis Core Modules Compiled",
        "`kv_lookup`",
        "`json_scan`",
        "`vector_rerank`",
        "`mixed_fullstack`",
        "`core::swisstable`",
        "`core::json_tape`",
        "`core::q8_tensor`",
    ] {
        assert!(
            md.contains(required),
            "generated Markdown missing expected section/token `{required}`"
        );
    }

    let tmp_path = PathBuf::from(format!(
        "/tmp/noesis_server_showcase_report_{}.md",
        std::process::id()
    ));
    write_showcase_report(&report, &tmp_path).expect("write_showcase_report must succeed");
    let written = fs::read_to_string(&tmp_path).unwrap();
    let _ = fs::remove_file(&tmp_path);
    assert_eq!(written, md);
}
