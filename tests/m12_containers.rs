//! TDD Integration & Conformance Suite for M12-2 (#102):
//! First-Class RAII Heap Containers (`String`, `Vec`, `Map`) + `std::*` Native Prelude
//! (`io`, `env`, `fs`, `kv`, `http`, `time`, `rt`) + `!N3` `extern fn` Support with
//! Automatic Compiler-Inserted RAII `drop` (Zero GC, Zero `'a` Lifetimes, Proven Zero Leaks).

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "noesis_m12_containers_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn build_n3_bin(dir: &Path, name: &str, src: &str) -> PathBuf {
    let bin = env!("CARGO_BIN_EXE_noesis");
    let noe_path = dir.join(format!("{name}.noe"));
    let exe_path = dir.join(name);
    fs::write(&noe_path, src).expect("write .noe source");

    let build = Command::new(bin)
        .args(["build"])
        .arg(&noe_path)
        .args(["--backend", "llvm", "--crate-type", "bin", "-o"])
        .arg(&exe_path)
        .output()
        .expect("run noesis build --backend llvm --crate-type bin");
    assert!(
        build.status.success(),
        "noesis build failed for {name}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(
        exe_path.is_file(),
        "expected compiled executable at {}",
        exe_path.display()
    );
    exe_path
}

fn send_http(port: u16, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut stream = None;
    for _ in 0..50 {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(_) => std::thread::sleep(Duration::from_millis(20)),
        }
    }
    let mut stream = stream.expect("connect to standalone noesis HTTP server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");

    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .expect("write HTTP request");
    stream.flush().expect("flush HTTP request");

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).expect("read HTTP response");
    let text = String::from_utf8(resp).expect("UTF-8 HTTP response");
    let (hdr, resp_body) = text
        .split_once("\r\n\r\n")
        .expect("HTTP response header/body separator");
    let status_line = hdr.lines().next().expect("HTTP status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("HTTP status code")
        .parse()
        .expect("parse status code");
    (status, resp_body.to_string())
}

#[test]
fn pure_n3_100k_string_vec_map_allocs_zero_leaks() {
    let dir = fresh_temp_dir("100k_zero_leaks");
    let src = r#"!N3
fn stress_containers() -> i64 {
    var total_count: i64 = 0
    var map_hits: i64 = 0
    var i: i64 = 0
    while i < 100000 {
        let key = "item:" + String::from_i64(i)
        var v: Vec<i64> = Vec::new()
        v.push(i)
        v.push(i + 1)
        v.set(1, i * 2)
        let popped = v.pop()
        if popped == i * 2 && v.len() == 1 && v.get(0) == i {
            total_count += 1
        }
        if i % 100 == 0 {
            var m: Map<String, i64> = Map::new()
            m.set(key, i + 7)
            if m.has(key) && m.get(key) == i + 7 && m.len() == 1 {
                map_hits += 1
            }
        }
        i += 1
    }
    io::print_i64(total_count)
    io::print_i64(map_hits)
    ret total_count + map_hits
}

fn main() -> i64 {
    let total = stress_containers()
    let live = rt::live_allocs()
    io::print_i64(total)
    io::print_i64(live)
    ret live
}
"#;

    let exe = build_n3_bin(&dir, "stress_100k", src);
    let out = Command::new(&exe)
        .output()
        .expect("execute standalone 100k binary");
    assert_eq!(
        out.status.code(),
        Some(0),
        "expected exit code 0 (zero live allocs), got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec!["100000", "1000", "101000", "0"],
        "unexpected stdout from 100k allocation stress binary:\n{stdout}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pure_n3_raii_early_return_move_out_reassignment_and_loop_break() {
    let dir = fresh_temp_dir("raii_edges");
    let src = r#"!N3
fn measure_borrowed(s: String, v: Vec<i64>, m: Map<String, i64>) -> i64 {
    let slen = s.len()
    let vlen = v.len()
    let mlen = m.len()
    ret slen * 100 + vlen * 10 + mlen
}

fn build_label(flag: i64) -> String {
    let prefix = "lbl"
    let extra = "unused_on_early_ret"
    if flag == 0 {
        let early = prefix + ":zero"
        ret early
    }
    if flag < 0 {
        ret "lbl:neg:" + String::from_i64(flag)
    }
    var acc: String = prefix.clone()
    acc = acc + ":" + String::from_i64(flag)
    acc = acc.concat("!")
    let _ = extra.len()
    ret acc
}

fn run_edge_cases() -> i64 {
    // 1. Move-out from helper, early return, reassignment
    let l0 = build_label(0)
    let lneg = build_label(-5)
    let lpos = build_label(42)
    io::println(l0)
    io::println(lneg)
    io::println(lpos)

    // 2. Var reassignment (self-referential and overwrite)
    var s: String = "start"
    s = s + "_mid"
    s = s.concat("_end")
    let sub = s.slice(6, 9)
    let b0 = sub.byte_at(0)
    let ok_sw = s.starts_with("start")
    let ok_ct = s.contains("mid")
    let num_s = "-987"
    let parsed = num_s.to_i64()
    io::println(s)
    io::println(sub)
    io::print_i64(b0)
    io::print_i64(i64(ok_sw))
    io::print_i64(i64(ok_ct))
    io::print_i64(parsed)

    // 3. Empty string & escapes
    let emp = String::empty()
    let emp2 = ""
    let eq_emp = emp.eq(emp2)
    let esc = "a\"b\\c"
    io::print_i64(i64(eq_emp))
    io::println(esc)

    // 4. Loop with `continue` and `break` dropping inner locals without dropping outer
    let outer_keep = "outer_ok"
    var sum_v: i64 = 0
    var i: i64 = 0
    while i < 10 {
        let iter_str = "iter_" + String::from_i64(i)
        var tmp_vec: Vec<i64> = Vec::new()
        tmp_vec.push(i)
        i += 1
        if i == 2 || i == 4 {
            let skipped = "skip_" + iter_str
            let _ = skipped.len()
            continue
        }
        if i == 6 {
            let stopped = "stop_" + iter_str
            io::println(stopped)
            break
        }
        sum_v += tmp_vec.get(0)
    }
    io::println(outer_keep)
    io::print_i64(sum_v)

    // 5. Borrowed parameters (zero double-free!)
    var bv: Vec<i64> = Vec::new()
    bv.push(10)
    bv.push(20)
    var bm: Map<String, i64> = Map::new()
    bm.set("k1", 1)
    bm.set("k2", 2)
    bm.set("k3", 3)
    let _ = bm.del("k2")
    let score1 = measure_borrowed(outer_keep, bv, bm)
    let score2 = measure_borrowed(outer_keep, bv, bm)
    io::print_i64(score1)
    io::print_i64(score2)
    ret 0
}

fn main() -> i64 {
    let _ = run_edge_cases()
    let live = rt::live_allocs()
    io::print_i64(live)
    ret live
}
"#;

    let exe = build_n3_bin(&dir, "raii_edges", src);
    let out = Command::new(&exe)
        .output()
        .expect("execute raii_edges binary");
    assert_eq!(
        out.status.code(),
        Some(0),
        "expected exit code 0 (zero leaks), got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    // sum_v: iterations with i=0 (next i=1), i=2 (next i=3), i=4 (next i=5) => 0 + 2 + 4 = 6
    // outer_keep.len() = 8, bv.len() = 2, bm.len() = 2 => 8*100 + 2*10 + 2 = 822
    assert_eq!(
        lines,
        vec![
            "lbl:zero",
            "lbl:neg:-5",
            "lbl:42!",
            "start_mid_end",
            "mid",
            "109",
            "1",
            "1",
            "-987",
            "1",
            "a\"b\\c",
            "stop_iter_5",
            "outer_ok",
            "6",
            "822",
            "822",
            "0",
        ],
        "unexpected stdout from raii_edges:\n{stdout}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pure_n3_composes_struct_enum_match_async_defer_and_kv_in_one_binary() {
    let dir = fresh_temp_dir("full_compose");
    let fs_file = dir.join("order_note.txt");
    let kv_file = dir.join("orders.nkv");
    let fs_path = fs_file.to_str().expect("UTF-8 path");
    let kv_path = kv_file.to_str().expect("UTF-8 path");

    let src = format!(
        r#"!N3
struct Order {{
    id: i64,
    price: i64,
    qty: i64,
}}

enum OrderState {{
    Pending,
    Paid(i64),
    Refunded(i64, i64),
    Cancelled,
}}

impl Order {{
    fn gross(self) -> i64 {{
        ret self.price * self.qty
    }}
}}

async fn compute_bonus(base: i64) -> i64 {{
    var cleaned: i64 = 0
    defer {{
        cleaned += 1
    }}
    let step1 = await (base + 25)
    let step2 = await (step1 * 2)
    ret step2
}}

fn run_pipeline() -> i64 {{
    let ord = Order {{ id: 7, price: 30, qty: 4 }}
    let gross = ord.gross()
    let st = OrderState::Paid(gross)
    let net = match st {{
        OrderState::Pending => 0,
        OrderState::Paid(amt) => amt,
        OrderState::Refunded(amt, fee) => amt - fee,
        OrderState::Cancelled => -1,
    }}
    let label = match st {{
        OrderState::Pending => "pending",
        OrderState::Paid(amt) => "paid:" + String::from_i64(amt),
        OrderState::Refunded(amt, fee) => "refunded:" + String::from_i64(amt - fee),
        OrderState::Cancelled => "cancelled",
    }}
    let bonus = block_on(compute_bonus(net))

    var hist: Vec<i64> = Vec::new()
    hist.push(net)
    hist.push(bonus)

    var idx: Map<String, i64> = Map::new()
    idx.set("net", net)
    idx.set("bonus", bonus)

    let summary = label + "|bonus=" + String::from_i64(idx.get("bonus"))
    io::println(summary)

    let fpath = "{fs_path}"
    let wrc = fs::write(fpath, summary)
    let fexists = fs::exists(fpath)
    let fread = fs::read(fpath)
    io::print_i64(wrc)
    io::print_i64(i64(fexists))
    io::println(fread)

    let db = kv::open("{kv_path}")
    let prc = db.put("order:7", fread)
    let has_k = db.has("order:7")
    let got_v = db.get("order:7")
    let cnt = db.count()
    let miss = db.get("order:missing")
    io::print_i64(prc)
    io::print_i64(i64(has_k))
    io::print_i64(cnt)
    io::print_i64(i64(miss.is_null()))
    io::println(got_v)

    defer {{
        io::println("defer_cleanup_ran")
    }}

    ret hist.get(0) + hist.get(1)
}}

fn main() -> i64 {{
    let total = run_pipeline()
    let live = rt::live_allocs()
    io::print_i64(total)
    io::print_i64(live)
    ret live
}}
"#
    );

    let exe = build_n3_bin(&dir, "full_compose", &src);
    let out = Command::new(&exe)
        .output()
        .expect("execute full_compose binary");
    assert_eq!(
        out.status.code(),
        Some(0),
        "expected exit code 0 (zero leaks), got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    // gross = 30 * 4 = 120; bonus = (120 + 25) * 2 = 290; total = 410
    assert_eq!(
        lines,
        vec![
            "paid:120|bonus=290",
            "0",
            "1",
            "paid:120|bonus=290",
            "0",
            "1",
            "1",
            "1",
            "paid:120|bonus=290",
            "defer_cleanup_ran",
            "410",
            "0",
        ],
        "unexpected stdout from full_compose:\n{stdout}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pure_n3_extern_fn_env_time_and_live_http_server_zero_leaks() {
    let dir = fresh_temp_dir("extern_env_http");
    let src = r#"!N3
extern fn noesis_time_now_ms() -> i64

fn run_server_and_env() -> i64 {
    let argc = env::argc()
    let a1 = env::argv(1)
    let ev = env::get("NOESIS_M12_ENV")
    let t0 = noesis_time_now_ms()
    time::sleep_ms(1)
    let t1 = time::now_ms()
    let time_ok = t1 >= t0

    let srv = http::listen(0)
    let port = srv.port()
    io::print_i64(port)

    let req = srv.accept()
    let meth = req.method()
    let path = req.path()
    let body = req.body()
    let resp = "{\"arg\":\"" + a1 + "\",\"env\":\"" + ev + "\",\"m\":\"" + meth + "\",\"p\":\"" + path + "\",\"b\":\"" + body + "\",\"argc\":" + String::from_i64(argc) + ",\"tok\":" + String::from_i64(i64(time_ok)) + "}"
    let rc = req.respond(200, "application/json", resp)
    ret rc
}

fn main() -> i64 {
    let rc = run_server_and_env()
    let live = rt::live_allocs()
    io::print_i64(rc)
    io::print_i64(live)
    ret live
}
"#;

    let exe = build_n3_bin(&dir, "http_env_app", src);
    let mut child = Command::new(&exe)
        .arg("hello_arg")
        .env("NOESIS_M12_ENV", "from_env")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn http_env_app");

    let stdout_pipe = child.stdout.take().expect("child stdout");
    let mut reader = BufReader::new(stdout_pipe);
    let mut port_line = String::new();
    reader
        .read_line(&mut port_line)
        .expect("read bound port line");
    let port: u16 = port_line.trim().parse().expect("parse ephemeral HTTP port");
    assert!(port > 0, "expected non-zero ephemeral port");

    let (status, resp_body) = send_http(port, "POST", "/ping", "payload");
    assert_eq!(status, 200);
    assert_eq!(
        resp_body,
        r#"{"arg":"hello_arg","env":"from_env","m":"POST","p":"/ping","b":"payload","argc":2,"tok":1}"#
    );

    let mut rest = String::new();
    reader
        .read_to_string(&mut rest)
        .expect("read remaining stdout");
    let exit = child.wait().expect("wait for http_env_app");
    assert_eq!(exit.code(), Some(0), "expected zero leaks exit code 0");
    let tail_lines: Vec<&str> = rest.lines().collect();
    assert_eq!(
        tail_lines,
        vec!["0", "0"],
        "expected rc=0 and live_allocs=0"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pure_n3_for_loop_coercion_async_strings_slice_intrinsics_and_operators() {
    let dir = fresh_temp_dir("edge_matrix");
    let src = r#"!N3
fn check_slice_intrinsic(buf: ro<u8>, out: mut<u8>) -> i64 {
    guard 4 <= #buf, 4 <= #out
    let ok = buf.at(0, "HTTP") && buf.at_ci(0, "http")
    let written = out.put(0, "OK!!")
    let msg = ok ? "slice_ok" : "slice_bad"
    std::io::println(msg)
    ret i64(written)
}

async fn async_string_worker(n: i64) -> i64 {
    let prefix = "async:"
    let step = await (n + 10)
    let full = prefix + String::from_i64(step)
    io::println(full)
    ret full.len()
}

fn main() -> i64 {
    // 1. Standalone block scope drops all owned handles before rt::live_allocs()
    {
        var v: Vec = Vec::new()
        var m: Map = Map::new()
        for i in 0..5 {
            let k = "k" + String::from_i64(i)
            v.push(i)
            m.set(k, i * 10)
        }
        var acc: String = "sum="
        acc += String::from_i64(v.len() + m.get("k4"))
        let eq_ok = acc == "sum=45"
        let ne_ok = acc != "sum=0"
        let tag = eq_ok && ne_ok ? "ops_ok" : "ops_bad"
        std::io::println(acc)
        std::io::println(tag)

        let alen = block_on(async_string_worker(5))
        io::print_i64(alen)
    }

    let live = std::rt::live_allocs()
    io::print_i64(live)
    ret live
}
"#;

    let exe = build_n3_bin(&dir, "edge_matrix", src);
    let out = Command::new(&exe)
        .output()
        .expect("execute edge_matrix binary");
    assert_eq!(
        out.status.code(),
        Some(0),
        "expected exit code 0 (zero leaks), got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    // "async:15" has len 8
    assert_eq!(
        lines,
        vec!["sum=45", "ops_ok", "async:15", "8", "0"],
        "unexpected stdout from edge_matrix:\n{stdout}"
    );
    let _ = fs::remove_dir_all(&dir);
}
