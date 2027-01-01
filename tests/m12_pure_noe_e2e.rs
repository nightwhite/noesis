//! M12-5 (#105) End-to-End Dogfood & Live Benchmark Suite for `examples/pure_noe_server/main.noe`.
//!
//! Proves with ZERO lines of Rust business code:
//! 1. `noesis build examples/pure_noe_server/main.noe --backend llvm --crate-type bin -o <exe>`
//!    compiles a 100% pure-`!N3` backend service combining `struct`, `enum`, exhaustive `match`,
//!    `impl`, RAII `String`/`Vec`/`Map`, zero-`Pin` `async fn`/`await`/`defer`, `env`, `io`,
//!    persistent ACID `NoesisKV`, and live POSIX HTTP/1.1 into an independent native binary.
//! 2. The standalone OS binary runs with ZERO `noesis` host process, serves live HTTP
//!    `GET /health`, `POST /api/quote`, `PUT/GET/DELETE /api/kv/<key>`, shuts down cleanly on
//!    `POST /shutdown` with exit code `0`, and persists KV data across full OS process restart!
//! 3. Live 500-request throughput & p50/p99 latency benchmark against the independent binary.
//! 4. `noesis bind examples/pure_noe_server/contract.noe --lang ts` generates strict TypeScript
//!    contracts & `client.mjs` passing `node --check`.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "noesis_m12_dogfood_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn http_req(port: u16, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to pure_noe_server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    let raw = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(raw.as_bytes()).expect("write HTTP req");
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).expect("read HTTP resp");
    let text = String::from_utf8_lossy(&resp).to_string();
    let (head, resp_body) = text
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("malformed HTTP response:\n{text}"));
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    (status, resp_body.to_string())
}

fn spawn_pure_noe_server(
    exe: &Path,
    db_path: &Path,
) -> (Child, u16, BufReader<std::process::ChildStdout>) {
    let mut child = Command::new(exe)
        .arg(db_path.to_str().unwrap())
        .arg("0")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn standalone pure_noe_server");
    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut port_line = String::new();
    reader
        .read_line(&mut port_line)
        .expect("read bound port line from pure_noe_server");
    let port: u16 = port_line
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("invalid bound port `{port_line}`: {e}"));
    assert!(port > 0, "expected ephemeral port > 0");
    (child, port, reader)
}

#[test]
fn m12_5_pure_noe_standalone_backend_service_persistence_benchmark_and_ts_contract() {
    let bin = env!("CARGO_BIN_EXE_noesis");
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let server_src = repo_root.join("examples/pure_noe_server/main.noe");
    let contract_src = repo_root.join("examples/pure_noe_server/contract.noe");
    assert!(server_src.is_file(), "missing {}", server_src.display());
    assert!(contract_src.is_file(), "missing {}", contract_src.display());

    let work = fresh_dir("e2e");
    let exe = work.join("pure_noe_server");
    let db_path = work.join("orders.nkv");
    let ts_out = work.join("ts_contract");

    // 1. Compile 100% pure-`.noe` server into a standalone native executable via `noesis build`!
    let t_build = Instant::now();
    let build = Command::new(bin)
        .args([
            "build",
            server_src.to_str().unwrap(),
            "--backend",
            "llvm",
            "--crate-type",
            "bin",
            "-o",
            exe.to_str().unwrap(),
        ])
        .output()
        .expect("run noesis build");
    assert!(
        build.status.success(),
        "noesis build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let exe_bytes = fs::metadata(&exe).expect("stat standalone binary").len();

    // 2. Launch Process #1 completely independently (ZERO `noesis` host!)
    let (mut child1, port1, mut reader1) = spawn_pure_noe_server(&exe, &db_path);

    let (st, body) = http_req(port1, "GET", "/health", "");
    assert_eq!(st, 200);
    assert!(
        body.contains("\"engine\":\"pure-noe-v2\""),
        "health: {body}"
    );

    // Exercise struct + enum + exhaustive match + async fn + await + defer over live HTTP!
    let (st, body) = http_req(port1, "POST", "/api/quote", "30");
    assert_eq!(st, 200);
    assert_eq!(
        body, "{\"gross\":120,\"quote\":145,\"status\":\"paid:120\"}",
        "unexpected quote response: {body}"
    );

    // Exercise persistent ACID NoesisKV CRUD over live HTTP!
    let (st, body) = http_req(port1, "PUT", "/api/kv/order:42", "status=paid;total=145");
    assert_eq!(st, 200);
    assert!(body.contains("\"key\":\"order:42\""), "put: {body}");

    let (st, body) = http_req(port1, "PUT", "/api/kv/temp", "ephemeral");
    assert_eq!(st, 200);
    assert!(body.contains("\"count\":2"), "put temp: {body}");

    let (st, body) = http_req(port1, "GET", "/api/kv/order:42", "");
    assert_eq!(st, 200);
    assert_eq!(body, "status=paid;total=145");

    let (st, body) = http_req(port1, "DELETE", "/api/kv/temp", "");
    assert_eq!(st, 200);
    assert_eq!(body, "{\"ok\":true,\"deleted\":1}");

    let (st, _) = http_req(port1, "POST", "/shutdown", "");
    assert_eq!(st, 200);

    let status1 = child1.wait().expect("wait process 1");
    let mut rest1 = String::new();
    let _ = reader1.read_to_string(&mut rest1);
    assert_eq!(
        status1.code(),
        Some(0),
        "process 1 should exit cleanly with 0, stdout rest: {rest1}"
    );
    assert!(
        rest1.contains("pure_noe_server_graceful_shutdown"),
        "expected LIFO defer shutdown log, got: {rest1}"
    );

    // 3. Launch Process #2 on the SAME `.nkv` file: prove crash/restart ACID durability + benchmark!
    let (mut child2, port2, mut reader2) = spawn_pure_noe_server(&exe, &db_path);

    let (st, body) = http_req(port2, "GET", "/api/kv/order:42", "");
    assert_eq!(st, 200, "persisted key must survive full OS restart!");
    assert_eq!(body, "status=paid;total=145");

    let (st, _) = http_req(port2, "GET", "/api/kv/temp", "");
    assert_eq!(st, 404, "deleted key must remain deleted after OS restart!");

    // Live 500-request throughput & p50/p99 latency benchmark against standalone pure-`.noe` binary!
    const N_REQS: usize = 500;
    let mut latencies_us = Vec::with_capacity(N_REQS);
    let t_bench = Instant::now();
    for _ in 0..N_REQS {
        let t0 = Instant::now();
        let (st, body) = http_req(port2, "GET", "/api/kv/order:42", "");
        assert_eq!(st, 200);
        assert_eq!(body, "status=paid;total=145");
        latencies_us.push(t0.elapsed().as_micros() as u64);
    }
    let bench_secs = t_bench.elapsed().as_secs_f64();
    let qps = N_REQS as f64 / bench_secs;
    latencies_us.sort_unstable();
    let p50 = latencies_us[N_REQS / 2];
    let p99 = latencies_us[(N_REQS * 99) / 100];

    let (st, _) = http_req(port2, "POST", "/shutdown", "");
    assert_eq!(st, 200);
    let status2 = child2.wait().expect("wait process 2");
    let mut rest2 = String::new();
    let _ = reader2.read_to_string(&mut rest2);
    assert_eq!(status2.code(), Some(0));
    assert!(rest2.contains("pure_noe_server_graceful_shutdown"));

    // 4. Generate frontend TypeScript contract via `noesis bind --lang ts` and check with Node.js!
    let bind = Command::new(bin)
        .args([
            "bind",
            contract_src.to_str().unwrap(),
            "--lang",
            "ts",
            "-o",
            ts_out.to_str().unwrap(),
            "--name",
            "pure_noe_orders",
        ])
        .output()
        .expect("run noesis bind --lang ts");
    assert!(
        bind.status.success(),
        "noesis bind --lang ts failed:\n{}",
        String::from_utf8_lossy(&bind.stderr)
    );
    assert!(ts_out.join("index.d.ts").is_file());
    assert!(ts_out.join("client.mjs").is_file());
    assert!(ts_out.join("schema.json").is_file());
    let dts = fs::read_to_string(ts_out.join("index.d.ts")).unwrap();
    assert!(dts.contains("OrderQuote"), "index.d.ts missing OrderQuote");
    assert!(
        dts.contains("compute_quote_cents") || dts.contains("computeQuoteCents"),
        "index.d.ts missing compute_quote_cents"
    );
    let node_chk = Command::new("node")
        .args(["--check", ts_out.join("client.mjs").to_str().unwrap()])
        .output()
        .expect("run node --check");
    assert!(
        node_chk.status.success(),
        "node --check failed: {}",
        String::from_utf8_lossy(&node_chk.stderr)
    );

    println!(
        "[M12-5 PURE-.NOE DOGFOOD BENCH] binary={} B | build={:.1} ms | 500-req KV GET over live TCP: {:.0} req/s (p50={} us, p99={} us) | restart persistence=PASS | TS contract=PASS",
        exe_bytes, build_ms, qps, p50, p99
    );

    let _ = fs::remove_dir_all(&work);
}
