//! M12-5 (#105) End-to-End Dogfood & Live Benchmark Suite for `examples/pure_noe_server/main.noe`.
//!
//! Proves with ZERO lines of Rust business code:
//! 1. `noesis build examples/pure_noe_server/main.noe --backend llvm --crate-type bin -o <exe>`
//!    compiles a 100% pure-`!N3` backend service combining `struct`, `enum`, exhaustive `match`,
//!    `impl`, RAII `String`/`Vec`/`Map`, zero-`Pin` `async fn`/`await`/`defer`, `env`, `io`,
//!    persistent ACID `NoesisKV`, and live POSIX HTTP/1.1 into an independent native binary.
//! 2. The standalone OS binary runs with ZERO `noesis` host process, serves live HTTP
//!    `GET /health`, `POST /api/quote`, `PUT/GET/DELETE /api/kv/<key>`, shuts down cleanly on
//!    `POST /shutdown` with exit code `0`, and persists KV data across a graceful process restart.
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
    spawn_server_command(Command::new(exe), db_path)
}

fn spawn_server_command(
    mut command: Command,
    db_path: &Path,
) -> (Child, u16, BufReader<std::process::ChildStdout>) {
    let mut child = command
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

    // 1. Compile a fresh standalone native executable from the candidate compiler.
    // Runtime regressions must not reuse linked artifacts from another compiler build.
    let t_build = Instant::now();
    let build = Command::new(bin)
        .args([
            "build",
            server_src.to_str().unwrap(),
            "--backend",
            "llvm",
            "--crate-type",
            "bin",
            "--no-cache",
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

    // 3. Launch Process #2 on the SAME `.nkv` file: verify graceful process restart persistence, then benchmark.
    let (mut child2, port2, mut reader2) = spawn_pure_noe_server(&exe, &db_path);

    let (st, body) = http_req(port2, "GET", "/api/kv/order:42", "");
    assert_eq!(
        st, 200,
        "persisted key must survive graceful process restart"
    );
    assert_eq!(body, "status=paid;total=145");

    let (st, _) = http_req(port2, "GET", "/api/kv/temp", "");
    assert_eq!(
        st, 404,
        "deleted key must remain deleted after graceful process restart"
    );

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

#[cfg(target_os = "linux")]
struct WalServer(Child);
#[cfg(target_os = "linux")]
impl Drop for WalServer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
#[cfg(target_os = "linux")]
impl WalServer {
    fn kill_and_wait(&mut self) {
        self.0.kill().unwrap();
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(self.0.wait().unwrap().signal(), Some(9));
    }
    fn require_stopped(&mut self) {
        let until = Instant::now() + Duration::from_secs(5);
        while self.0.try_wait().unwrap().is_none() {
            assert!(
                Instant::now() < until,
                "server did not stop after a storage failure"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(self.0.wait().unwrap().code(), Some(1));
    }
}

#[cfg(target_os = "linux")]
fn build_wal_http_fixture(exe: &Path, shim: &Path) {
    // The persistent executable cache can outlive the embedded C runtime.
    // Exercise this compiler's linked runtime, not a previously cached executable.
    let build = Command::new(env!("CARGO_BIN_EXE_noesis"))
        .args([
            "build",
            "examples/pure_noe_server/main.noe",
            "--backend",
            "llvm",
            "--crate-type",
            "bin",
            "--no-cache",
            "-o",
        ])
        .arg(exe)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(Command::new("cc")
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            "tests/fixtures/m13_wal/io_fault.c",
            "-o"
        ])
        .arg(shim)
        .status()
        .unwrap()
        .success());
}

// SIGKILL tests process death only; the host, filesystem and caches survive.
#[cfg(target_os = "linux")]
#[test]
fn wal_http_status_and_process_kill() {
    let dir = fresh_dir("wal_kill");
    let exe = dir.join("server");
    let db = dir.join("store.nkv");
    let shim = dir.join("io_fault.so");
    let events = dir.join("events");
    build_wal_http_fixture(&exe, &shim);
    let spawn = |fault: Option<&str>| {
        let mut command = Command::new(&exe);
        if let Some(mode) = fault {
            command
                .env("LD_PRELOAD", &shim)
                .env("M13_WAL_PATH", &db)
                .env("M13_WAL_EVENTS", &events)
                .env("M13_WAL_FAULT", mode);
        }
        let (child, port, stdout) = spawn_server_command(command, &db);
        (WalServer(child), port, stdout)
    };
    let get = |port: u16, path: &str| http_req(port, "GET", path, "");
    let key = "/api/kv/keep";
    let gone = "/api/kv/gone";
    let (mut child, port, _stdout) = spawn(None);
    assert_eq!(http_req(port, "PUT", key, "before").0, 200);
    assert_eq!(http_req(port, "PUT", gone, "remove").0, 200);
    assert_eq!(
        http_req(port, "DELETE", gone, ""),
        (200, r#"{"ok":true,"deleted":1}"#.into())
    );
    assert_eq!(
        http_req(port, "DELETE", gone, ""),
        (200, r#"{"ok":true,"deleted":0}"#.into())
    );
    child.kill_and_wait();

    // Public 0/1 DELETE and 0/-1 PUT have no "rollback indeterminate" status.
    // This single-writer service conservatively stops on any unconfirmed change.
    for (method, body) in [("PUT", "after"), ("DELETE", "")] {
        fs::write(&events, b"").unwrap();
        let (mut child, port, _stdout) = spawn(Some("full"));
        assert_eq!(get(port, key), (200, "before".into()));
        assert_eq!(get(port, gone).0, 404);
        assert!(get(port, "/health").1.contains(r#""kv_keys":1"#));
        let result = http_req(port, method, key, body);
        assert_eq!(fs::read(&events).unwrap(), b"F", "WAL fault did not fire");
        assert_eq!(
            result,
            (503, r#"{"error":"storage_outcome_unknown"}"#.into())
        );
        child.require_stopped();
    }
    let (mut child, port, _stdout) = spawn(None);
    assert_eq!(get(port, key), (200, "before".into()));
    assert!(get(port, "/health").1.contains(r#""kv_keys":1"#));
    child.kill_and_wait();

    fs::write(&events, b"").unwrap();
    let (mut child, port, _stdout) = spawn(Some("sync-truncate"));
    assert_eq!(
        http_req(port, "PUT", "/api/kv/ambiguous", "maybe"),
        (503, r#"{"error":"storage_outcome_unknown"}"#.into())
    );
    assert_eq!(fs::read(&events).unwrap(), b"YT");
    child.require_stopped();
    let (mut child, port, _stdout) = spawn(None);
    assert_eq!(get(port, key), (200, "before".into()));
    // No assertion about the key whose sync and rollback failed.
    child.kill_and_wait();

    // An unsuccessful open/recovery must not turn the entire database into apparent 404s.
    let mut startup = WalServer(
        Command::new(&exe)
            .arg(&dir)
            .arg("0")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    startup.require_stopped();
    let mut stdout = String::new();
    startup
        .0
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut stdout)
        .unwrap();
    assert!(
        stdout.trim().is_empty(),
        "published port or success output despite failed open"
    );
    fs::remove_dir_all(dir).unwrap();
}

// These use glibc's malloc entry point in the test-only LD_PRELOAD fixture.
// The C signatures still alias null/absent and allocation error; the service
// must not misrepresent either failed allocation as success or a missing key.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn wal_http_allocation_failure(method: &str, fail_key_copy: bool) {
    let dir = fresh_dir("wal_read_alloc");
    let exe = dir.join("server");
    let db = dir.join("store.nkv");
    let shim = dir.join("io_fault.so");
    let events = dir.join("events");
    build_wal_http_fixture(&exe, &shim);

    // The runtime allocates len+1 for the NUL-terminated copy. These unique
    // lengths differ from the path, method, empty body and routing strings,
    // so the armed size fails only the intended allocation.
    let key = "k".repeat(47);
    let val = "v".repeat(79);
    let route = format!("/api/kv/{key}");
    let fail_size = if fail_key_copy {
        key.len() + 1
    } else {
        val.len() + 1
    };

    let (child, port, _stdout) = spawn_pure_noe_server(&exe, &db);
    let mut healthy = WalServer(child);
    assert_eq!(http_req(port, "PUT", &route, &val).0, 200);
    healthy.kill_and_wait();
    let original_wal = fs::read(&db).unwrap();

    let mut command = Command::new(&exe);
    command
        .env("LD_PRELOAD", &shim)
        .env("M13_WAL_PATH", &db)
        .env("M13_WAL_EVENTS", &events)
        .env("M13_WAL_FAULT", "allocation")
        .env("M13_WAL_ALLOC_SIZE", fail_size.to_string());
    let (child, port, _stdout) = spawn_server_command(command, &db);
    let mut injected = WalServer(child);
    let response = http_req(port, method, &route, "");
    assert_eq!(
        fs::read(&events).unwrap(),
        b"A",
        "target allocation fault did not fire"
    );
    assert_eq!(
        response,
        (503, r#"{"error":"storage_resource_failed"}"#.into())
    );
    injected.require_stopped();

    assert_eq!(
        fs::read(&db).unwrap(),
        original_wal,
        "resource failure modified committed WAL"
    );
    let (child, port, _stdout) = spawn_pure_noe_server(&exe, &db);
    let mut healthy = WalServer(child);
    assert_eq!(http_req(port, "GET", &route, ""), (200, val));
    assert_eq!(http_req(port, "GET", "/api/kv/not_present", "").0, 404);
    assert!(http_req(port, "GET", "/health", "")
        .1
        .contains(r#""kv_keys":1"#));
    healthy.kill_and_wait();
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn wal_http_key_slice_failure_is_not_delete_success() {
    wal_http_allocation_failure("DELETE", true);
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn wal_http_value_copy_failure_is_not_missing() {
    wal_http_allocation_failure("GET", false);
}
