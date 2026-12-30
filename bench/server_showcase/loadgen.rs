//! High-Throughput Multi-Connection HTTP/1.1 Keep-Alive Load Generator & VmRSS Leak Prover.
//!
//! Zero external Cargo dependencies, zero `unsafe`.
//! Features:
//! - Two-barrier synchronized concurrent keep-alive client pool (zero thread-spawn skew).
//! - Pre-encoded wire request pools and pre-faulted per-thread latency buffers so the load
//!   generator itself performs zero heap allocations during the measured burst.
//! - Accurate per-request latency recording (P50 / P95 / P99 / min / mean / max in µs),
//!   aggregate QPS, and strict HTTP status + JSON payload validation (`0` errors required).
//! - Linux `/proc/self/status` `VmRSS` sampling before warmup, after warmup, and after
//!   sustained 20,000+ request bursts to prove bounded RSS (`<= 2 MiB`) and zero memory leaks.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use super::{
    build_sample_json_payload, build_sample_query_vector, format_rerank_request_json,
    ShowcaseDataset,
};

/// Benchmark workload profile executed over persistent HTTP/1.1 keep-alive connections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadKind {
    KvLookup,
    JsonScan,
    VectorRerank,
    Mixed,
}

impl WorkloadKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::KvLookup => "kv_lookup",
            Self::JsonScan => "json_scan",
            Self::VectorRerank => "vector_rerank",
            Self::Mixed => "mixed_fullstack",
        }
    }
}

/// Configuration for a concurrent HTTP/1.1 keep-alive load run.
#[derive(Debug, Clone)]
pub struct LoadConfig {
    pub connections: usize,
    pub warmup_per_conn: usize,
    pub requests_per_conn: usize,
    pub workload: WorkloadKind,
    pub json_payload_bytes: usize,
}

/// Measured throughput, latency percentile, and error metrics from one load run.
#[derive(Debug, Clone)]
pub struct LoadMetrics {
    pub total_requests: u64,
    pub errors: u64,
    pub elapsed_ms: f64,
    pub qps: f64,
    pub min_us: f64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub max_us: f64,
}

/// Sustained load metrics paired with `/proc/self/status` `VmRSS` leak-proof snapshots.
#[derive(Debug, Clone)]
pub struct SustainedLeakMetrics {
    pub load: LoadMetrics,
    pub rss_before_warmup_kib: u64,
    pub rss_after_warmup_kib: u64,
    pub rss_after_sustained_kib: u64,
    /// Non-negative post-warmup RSS increase (`after_sustained.saturating_sub(after_warmup)`).
    pub rss_delta_kib: u64,
    /// Signed post-warmup RSS change (`after_sustained - after_warmup`).
    pub rss_signed_delta_kib: i64,
}

/// Reads current process resident set size (`VmRSS` in KiB) from Linux `/proc/self/status`.
pub fn read_vm_rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let num_str = rest.split_whitespace().next()?;
            return num_str.parse::<u64>().ok();
        }
    }
    None
}

struct EncodedRequest {
    wire: Vec<u8>,
    expected_marker: &'static [u8],
}

fn build_request_pool(
    port: u16,
    dataset: &ShowcaseDataset,
    workload: WorkloadKind,
    json_payload_bytes: usize,
) -> Vec<EncodedRequest> {
    let health_req = || EncodedRequest {
        wire: format!(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: keep-alive\r\n\r\n"
        )
        .into_bytes(),
        expected_marker: br#""status":"ok""#,
    };

    let kv_req = |idx: usize| {
        // 80% hits, 20% misses.
        let key = if idx % 5 == 4 {
            dataset.miss_key(idx)
        } else {
            dataset.hit_key(idx * 17 + 3)
        };
        let mut wire = String::with_capacity(96);
        let _ = write!(
            wire,
            "GET /kv?key={key} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: keep-alive\r\n\r\n"
        );
        EncodedRequest {
            wire: wire.into_bytes(),
            expected_marker: br#""found":"#,
        }
    };

    let json_body = build_sample_json_payload(json_payload_bytes);
    let json_req = || {
        let mut wire = String::with_capacity(json_body.len() + 160);
        let _ = write!(
            wire,
            "POST /json/scan HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
            json_body.len(),
            json_body
        );
        EncodedRequest {
            wire: wire.into_bytes(),
            expected_marker: br#""structural_tokens":"#,
        }
    };

    let vec_req = |seed: u64| {
        let q = build_sample_query_vector(seed, dataset.vec_cols);
        let body = format_rerank_request_json(&q, 5);
        let mut wire = String::with_capacity(body.len() + 160);
        let _ = write!(
            wire,
            "POST /vector/rerank HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
            body.len(),
            body
        );
        EncodedRequest {
            wire: wire.into_bytes(),
            expected_marker: br#""top_k":["#,
        }
    };

    match workload {
        WorkloadKind::KvLookup => (0..100).map(kv_req).collect(),
        WorkloadKind::JsonScan => vec![json_req()],
        WorkloadKind::VectorRerank => (1..=16).map(vec_req).collect(),
        WorkloadKind::Mixed => {
            // 20-slot weighted cycle:
            //   2 health (10%), 7 kv (35%), 5 json/scan (25%), 6 vector/rerank (30%).
            let mut pool = Vec::with_capacity(20);
            for slot in 0..20usize {
                match slot {
                    0 | 10 => pool.push(health_req()),
                    1 | 4 | 7 | 11 | 14 | 17 | 19 => pool.push(kv_req(slot * 31 + 5)),
                    2 | 6 | 9 | 13 | 16 => pool.push(json_req()),
                    _ => pool.push(vec_req((slot as u64) + 1)),
                }
            }
            pool
        }
    }
}

/// Sends one pre-encoded HTTP/1.1 request over a persistent `TcpStream` and validates
/// `200 OK`, framing, and expected JSON payload marker using `rx_buf` without heap allocations.
fn execute_keep_alive_request(
    stream: &mut TcpStream,
    req: &EncodedRequest,
    rx_buf: &mut Vec<u8>,
    rx_valid: &mut usize,
) -> Result<(), &'static str> {
    stream.write_all(&req.wire).map_err(|_| "write failed")?;

    let hdr_end = loop {
        if let Some(pos) = find_header_end(&rx_buf[..*rx_valid]) {
            break pos;
        }
        if *rx_valid == rx_buf.len() {
            rx_buf.resize(rx_buf.len() * 2, 0);
        }
        let n = stream
            .read(&mut rx_buf[*rx_valid..])
            .map_err(|_| "read header failed")?;
        if n == 0 {
            return Err("unexpected EOF while reading headers");
        }
        *rx_valid += n;
    };

    let head = &rx_buf[..hdr_end];
    if head.len() < 12 || &head[9..12] != b"200" {
        return Err("non-200 HTTP status");
    }
    let content_length = parse_content_length(head).ok_or("missing Content-Length")?;
    let body_start = hdr_end + 4;
    let total_len = body_start + content_length;

    if total_len > rx_buf.len() {
        rx_buf.resize(total_len.next_power_of_two(), 0);
    }
    while *rx_valid < total_len {
        let n = stream
            .read(&mut rx_buf[*rx_valid..])
            .map_err(|_| "read body failed")?;
        if n == 0 {
            return Err("unexpected EOF while reading body");
        }
        *rx_valid += n;
    }

    let body = &rx_buf[body_start..total_len];
    let marker_ok = contains_subslice(body, req.expected_marker);

    let leftover = *rx_valid - total_len;
    if leftover > 0 {
        rx_buf.copy_within(total_len..*rx_valid, 0);
    }
    *rx_valid = leftover;

    if marker_ok {
        Ok(())
    } else {
        Err("response body missing expected JSON marker")
    }
}

#[inline]
fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

#[inline]
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn parse_content_length(head: &[u8]) -> Option<usize> {
    let text = std::str::from_utf8(head).ok()?;
    for line in text.split("\r\n").skip(1) {
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                return val.trim().parse::<usize>().ok();
            }
        }
    }
    None
}

fn percentile_us(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_ns.len() - 1) as f64) * pct).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1000.0
}

fn summarize_load(latencies_ns: &mut [u64], errors: u64, elapsed: Duration) -> LoadMetrics {
    latencies_ns.sort_unstable();
    let total_requests = latencies_ns.len() as u64;
    let elapsed_secs = elapsed.as_secs_f64().max(1e-9);
    let elapsed_ms = elapsed_secs * 1000.0;
    let qps = (total_requests as f64) / elapsed_secs;

    let min_us = latencies_ns
        .first()
        .map(|&ns| ns as f64 / 1000.0)
        .unwrap_or(0.0);
    let max_us = latencies_ns
        .last()
        .map(|&ns| ns as f64 / 1000.0)
        .unwrap_or(0.0);
    let mean_us = if latencies_ns.is_empty() {
        0.0
    } else {
        let sum: u128 = latencies_ns.iter().map(|&v| u128::from(v)).sum();
        (sum as f64) / (latencies_ns.len() as f64) / 1000.0
    };

    LoadMetrics {
        total_requests,
        errors,
        elapsed_ms,
        qps,
        min_us,
        mean_us,
        p50_us: percentile_us(latencies_ns, 0.50),
        p95_us: percentile_us(latencies_ns, 0.95),
        p99_us: percentile_us(latencies_ns, 0.99),
        max_us,
    }
}

/// Executes a synchronized concurrent HTTP/1.1 keep-alive load test against `127.0.0.1:port`.
pub fn run_load_test(
    port: u16,
    dataset: &ShowcaseDataset,
    cfg: &LoadConfig,
) -> io::Result<LoadMetrics> {
    let res = run_load_internal(port, dataset, cfg)?;
    Ok(res.load)
}

/// Executes warmup + sustained concurrent keep-alive burst while sampling `/proc/self/status`
/// `VmRSS` before warmup, immediately after warmup (with all client buffers pre-faulted),
/// and immediately after the sustained burst (before closing connections).
pub fn run_sustained_leak_test(
    port: u16,
    dataset: &ShowcaseDataset,
    cfg: &LoadConfig,
) -> io::Result<SustainedLeakMetrics> {
    run_load_internal(port, dataset, cfg)
}

fn run_load_internal(
    port: u16,
    dataset: &ShowcaseDataset,
    cfg: &LoadConfig,
) -> io::Result<SustainedLeakMetrics> {
    let connections = cfg.connections.max(1);
    let pool = Arc::new(build_request_pool(
        port,
        dataset,
        cfg.workload,
        cfg.json_payload_bytes,
    ));

    let rss_before_warmup_kib = read_vm_rss_kib().unwrap_or(0);
    let rss_after_warmup = Arc::new(AtomicU64::new(0));
    let rss_after_sustained = Arc::new(AtomicU64::new(0));
    let total_errors = Arc::new(AtomicU64::new(0));

    // Synchronize all client threads + coordinator with exact pre-burst and post-burst quiescence:
    //   1. `warmup_done`: all clients finish warmup & pre-fault pages.
    //   2. `go`: coordinator finishes sampling post-warmup VmRSS & starts timer, then releases.
    //   3. `burst_done`: all clients finish measured burst; coordinator stops timer & samples VmRSS.
    //   4. `release`: coordinator finishes sampling VmRSS; clients exit cleanly.
    let warmup_done = Arc::new(Barrier::new(connections + 1));
    let go = Arc::new(Barrier::new(connections + 1));
    let burst_done = Arc::new(Barrier::new(connections + 1));
    let release = Arc::new(Barrier::new(connections + 1));

    let mut handles = Vec::with_capacity(connections);
    for conn_idx in 0..connections {
        let pool_c = Arc::clone(&pool);
        let warmup_done_b = Arc::clone(&warmup_done);
        let go_b = Arc::clone(&go);
        let burst_done_b = Arc::clone(&burst_done);
        let release_b = Arc::clone(&release);
        let err_c = Arc::clone(&total_errors);
        let warmup = cfg.warmup_per_conn;
        let measured = cfg.requests_per_conn;

        let handle = thread::Builder::new()
            .name(format!("loadgen-c{conn_idx}"))
            .spawn(move || -> io::Result<Vec<u64>> {
                let mut stream = TcpStream::connect(("127.0.0.1", port))?;
                stream.set_nodelay(true)?;
                stream.set_read_timeout(Some(Duration::from_secs(10)))?;
                stream.set_write_timeout(Some(Duration::from_secs(10)))?;

                // Pre-allocate AND physically fault in every page of `rx_buf` & `latencies`
                // BEFORE post-warmup VmRSS is sampled (avoiding lazy calloc zero-page faults).
                let mut rx_buf = vec![1u8; 16 * 1024];
                let mut rx_valid = 0usize;
                let mut latencies = vec![1u64; measured];
                let pool_len = pool_c.len();

                for step in 0..warmup {
                    let req = &pool_c[(conn_idx + step) % pool_len];
                    if execute_keep_alive_request(&mut stream, req, &mut rx_buf, &mut rx_valid)
                        .is_err()
                    {
                        err_c.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                }

                // Signal warmup done, wait while coordinator samples post-warmup VmRSS.
                warmup_done_b.wait();
                go_b.wait();

                let mut local_err = 0u64;
                for (step, slot) in latencies.iter_mut().enumerate() {
                    let req = &pool_c[(conn_idx + warmup + step) % pool_len];
                    let t0 = Instant::now();
                    if execute_keep_alive_request(&mut stream, req, &mut rx_buf, &mut rx_valid)
                        .is_err()
                    {
                        local_err += 1;
                        *slot = t0.elapsed().as_nanos() as u64;
                        break;
                    }
                    *slot = t0.elapsed().as_nanos() as u64;
                }
                if local_err > 0 {
                    err_c.fetch_add(local_err, Ordering::Relaxed);
                }

                // Signal burst done and hold sockets open while coordinator samples post-burst RSS.
                burst_done_b.wait();
                release_b.wait();
                Ok(latencies)
            })?;
        handles.push(handle);
    }

    warmup_done.wait();
    let after_warmup_kib = read_vm_rss_kib().unwrap_or(0);
    rss_after_warmup.store(after_warmup_kib, Ordering::Relaxed);
    let t_start = Instant::now();
    go.wait();

    burst_done.wait();
    let elapsed = t_start.elapsed();
    let after_sustained_kib = read_vm_rss_kib().unwrap_or(0);
    rss_after_sustained.store(after_sustained_kib, Ordering::Relaxed);
    release.wait();

    let mut all_latencies = Vec::with_capacity(connections * cfg.requests_per_conn);
    for h in handles {
        let lats = h
            .join()
            .map_err(|_| io::Error::other("loadgen worker thread panicked"))??;
        all_latencies.extend_from_slice(&lats);
    }

    let errors = total_errors.load(Ordering::Relaxed);
    let load = summarize_load(&mut all_latencies, errors, elapsed);
    let rss_after_warmup_kib = rss_after_warmup.load(Ordering::Relaxed);
    let rss_after_sustained_kib = rss_after_sustained.load(Ordering::Relaxed);
    let rss_delta_kib = rss_after_sustained_kib.saturating_sub(rss_after_warmup_kib);
    let rss_signed_delta_kib = (rss_after_sustained_kib as i64) - (rss_after_warmup_kib as i64);

    Ok(SustainedLeakMetrics {
        load,
        rss_before_warmup_kib,
        rss_after_warmup_kib,
        rss_after_sustained_kib,
        rss_delta_kib,
        rss_signed_delta_kib,
    })
}
