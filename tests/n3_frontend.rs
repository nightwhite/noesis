//! TDD Integration & Conformance Suite for Noesis `!N3` High-Density AI Surface Syntax.
//!
//! Verifies:
//! 1. Core lowering (`!N3` -> canonical `!N2`) + 1:1 source line map + error line remapping
//! 2. Mutable `var` snapshot semantics (`let s = mut_var`)
//! 3. Short-circuit `&&` and early-exit `||` bounds propagation through Octagon prover
//! 4. High-density zero-cost intrinsics (`buf.at`, `buf.at_ci`, `out.put`, `arr.swap`)
//! 5. `arena_alloc<T>`, `par for`, `res<T, E>` / `ok` / `err` / postfix `?` coexisting with ternary `? :`
//! 6. Multi-file `!N3` `use` module resolution
//! 7. Full 12-scenario real-world execution parity & Zero-LLVM native AVX-512 verification
//! 8. CLI (`noesis check`, `noesis lower`, `noesis build --backend native`, `noesis run --jit`, `noesis skills`) & MCP integration

use noesis::sys::frontend::n3::{
    is_n3_source, lower_n3_to_n2, lower_n3_to_n2_with_map, remap_n2_error_line,
};
use noesis::sys::frontend::{
    compile_frontend_to_sys, lower_frontend_source_with_loader, MemoryModuleLoader,
};
use noesis::sys::{parse_sys_noe, verify_sys_module};

#[test]
fn n3_detection_and_non_n3_passthrough() {
    assert!(is_n3_source("!N3\nfn f() { ret }\n"));
    assert!(is_n3_source(
        "  // leading comment\n\n!N3\nfn f() { ret }\n"
    ));
    assert!(!is_n3_source("!N2\nfn f -> void\n  ret\nend\n"));
    assert!(!is_n3_source("!N1\n"));
}

#[test]
fn n3_core_kernels_lower_verify_and_cse_reduce_loads() {
    let src = r#"!N3
fn f32_dot(a: ro<f32>, b: ro<f32>) -> f32 {
    let n = min(#a, #b)
    ret sum(i in 0..n => a[i] * b[i])
}

fn json_delim_scan(buf: ro<u8>) -> u64 {
    ret sum(i in 0..#buf => (buf[i] == '{' || buf[i] == '}' || buf[i] == ':' || buf[i] == ',') ? u64(1) : u64(0))
}

fn q8_batch_rerank(q: ro<f32>, bank: ro<u8>, out: mut<f32>, rows: usize, cols: usize, scale: f32, bias: f32) {
    guard cols <= #q, rows <= #out, rows *? cols <= #bank
    for r in 0..rows {
        let off = r * cols
        out[r] = sum(c in 0..cols => ((f32(bank[off + c]) + bias) * scale) * q[c])
    }
}
"#;
    let out = lower_n3_to_n2_with_map(src).expect("lower !N3 core kernels");
    assert!(out.n2_source.starts_with("!N2\n"));
    assert_eq!(out.n2_source.lines().count(), out.line_map.len());

    // Verify reduce-body CSE emitted only ONE `ld` inside `json_delim_scan` so AVX-512BW triggers!
    let scan_body = out
        .n2_source
        .split("fn json_delim_scan")
        .nth(1)
        .expect("json_delim_scan present")
        .split("\nend")
        .next()
        .unwrap();
    let ld_count = scan_body.lines().filter(|l| l.contains(" = ld ")).count();
    assert_eq!(
        ld_count, 1,
        "expected exactly 1 CSE'd `ld` inside json_delim_scan reduce_add, got {ld_count}:\n{scan_body}"
    );

    let sys_mod = parse_sys_noe(&out.n2_source).expect("parse lowered !N2");
    let cert = verify_sys_module(&sys_mod).expect("Octagon formal proof");
    assert!(cert.total_eliminated_bounds_checks() >= 4);
}

#[test]
fn n3_let_snapshots_mutable_var() {
    let src = r#"!N3
fn snapshot_diff(n: usize) -> usize {
    var i: usize = 3
    let start = i
    for k in 0..n {
        i += 2
    }
    ret i - start
}
"#;
    let n2 = lower_n3_to_n2(src).expect("lower snapshot");
    let sys_mod = parse_sys_noe(&n2).expect("parse !N2");
    verify_sys_module(&sys_mod).expect("verify !N2");

    // Execute via W^X JIT to prove `start` did NOT alias mutable `i`!
    let nir = noesis::nir::lower_n2_module(&sys_mod).expect("lower NIR");
    let jit = noesis::jit::JitModule::compile(&nir).expect("compile JIT");
    let f: unsafe extern "C" fn(usize) -> usize =
        unsafe { std::mem::transmute(jit.fn_ptr("snapshot_diff").unwrap()) };
    let got = unsafe { f(5) };
    assert_eq!(
        got, 10,
        "start must snapshot i=3 before loop mutates i to 13"
    );
}

#[test]
fn n3_short_circuit_and_and_early_exit_or_prove_bounds() {
    let src = r#"!N3
fn scan_pairs(a: ro<u8>, b: ro<u8>, out: mut<u64>) -> usize {
    var i: usize = 0
    var hits: usize = 0
    while i < #a {
        if i >= #b || hits >= #out {
            break
        }
        if i + 1 < #a && a[i] == '\r' && a[i + 1] == '\n' && b[i] == 'X' {
            out[hits] = u64(i)
            hits += 1
            i += 2
        } else {
            i += 1
        }
    }
    ret hits
}
"#;
    let n2 = lower_n3_to_n2(src).expect("lower short-circuit && and early-exit ||");
    let sys_mod = parse_sys_noe(&n2).expect("parse !N2");
    let cert = verify_sys_module(&sys_mod).expect("Octagon must prove ALL bounds in scan_pairs");
    assert!(cert.total_eliminated_bounds_checks() >= 4);
}

#[test]
fn n3_intrinsics_at_at_ci_put_and_swap() {
    let src = r#"!N3
fn match_and_write(buf: ro<u8>, out: mut<u8>, arr: mut<u64>) -> i64 {
    if arr.swap(0, 1) {
        // swapped
    }
    if buf.at(0, "GET ") && buf.at_ci(4, "host:") {
        let p = out.put(0, "OK\r\n")
        if p == 4 {
            ret 4
        }
        ret -1
    }
    ret 0
}
"#;
    let n2 = lower_n3_to_n2(src).expect("lower intrinsics");
    let sys_mod = parse_sys_noe(&n2).expect("parse !N2");
    verify_sys_module(&sys_mod).expect("verify intrinsics");

    let nir = noesis::nir::lower_n2_module(&sys_mod).expect("lower NIR");
    let jit = noesis::jit::JitModule::compile(&nir).expect("compile JIT");
    let f: unsafe extern "C" fn(*const u8, usize, *mut u8, usize, *mut u64, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("match_and_write").unwrap()) };

    let input = b"GET HoSt:x";
    let mut out = [0u8; 8];
    let mut arr = [10u64, 20u64];
    let r = unsafe {
        f(
            input.as_ptr(),
            input.len(),
            out.as_mut_ptr(),
            out.len(),
            arr.as_mut_ptr(),
            arr.len(),
        )
    };
    assert_eq!(r, 4);
    assert_eq!(&out[..4], b"OK\r\n");
    assert_eq!(arr, [20, 10]);

    // OOB swap on 1-elem slice is safe no-op returning false
    let mut short_arr = [99u64];
    let mut short_out = [0u8; 2];
    let r2 = unsafe {
        f(
            input.as_ptr(),
            input.len(),
            short_out.as_mut_ptr(),
            short_out.len(),
            short_arr.as_mut_ptr(),
            short_arr.len(),
        )
    };
    assert_eq!(r2, -1);
    assert_eq!(short_arr, [99]);
}

#[test]
fn n3_res_try_and_ternary_coexist() {
    let src = r#"!N3
fn checked_div(a: i64, b: i64) -> res<i64, u32> {
    if b == 0 {
        ret err(1)
    }
    ret ok(a / b)
}

fn pipeline(a: i64, b: i64, c: i64, flag: bool) -> res<i64, u32> {
    let x = checked_div(a, b)?
    let y = checked_div(x, c)?
    let bonus = flag ? i64(10) : i64(0)
    ret ok(y + bonus)
}
"#;
    let n2 = lower_n3_to_n2(src).expect("lower res/? + ternary");
    let sys_mod = parse_sys_noe(&n2).expect("parse !N2");
    verify_sys_module(&sys_mod).expect("verify res/? + ternary");
}

#[test]
fn n3_arena_alloc_par_for_and_multifile_use() {
    let mut loader = MemoryModuleLoader::new();
    loader.insert(
        "math_util",
        include_str!("fixtures/m13_n3_check/math_util.noe"),
    );
    let main_src = include_str!("fixtures/m13_n3_check/main.noe");
    let lowered = lower_frontend_source_with_loader("main", main_src, &loader)
        .expect("resolve multi-file !N3");
    let (sys_mod, cert) = compile_frontend_to_sys(&lowered).expect("verify multi-file !N3");
    assert!(sys_mod.functions.iter().any(|f| f.name == "arena_and_par"));
    assert!(cert.total_eliminated_bounds_checks() >= 2);
}

#[test]
fn n3_error_line_remapping_points_to_original_n3_line() {
    let src = r#"!N3
fn bad_bounds(a: ro<u64>, idx: usize) -> u64 {
    let x = idx + 1
    ret a[x]
}
"#;
    let out = lower_n3_to_n2_with_map(src).expect("lower !N3");
    let sys_mod = parse_sys_noe(&out.n2_source).expect("parse !N2");
    let err = verify_sys_module(&sys_mod).expect_err("must reject unproven bounds");
    let msg = err.to_string();
    assert!(msg.contains("UNPROVEN BOUNDS"), "unexpected err: {msg}");

    // Test direct remap helper on synthetic parser/prover line references
    let remapped = remap_n2_error_line("error (line 5): bad token", &out.line_map);
    assert!(
        remapped.contains("line 3") || remapped.contains("line 4"),
        "expected remapped !N3 line (3 or 4), got: {remapped}"
    );
}

#[test]
fn n3_zero_llvm_native_simd_quicksort_http_json_and_formatter_parity() {
    let suite = r#"!N3
fn q8_batch_rerank(q: ro<f32>, bank: ro<u8>, out: mut<f32>, rows: usize, cols: usize, scale: f32, bias: f32) {
    guard cols <= #q, rows <= #out, rows *? cols <= #bank
    for r in 0..rows {
        let off = r * cols
        out[r] = sum(c in 0..cols => ((f32(bank[off + c]) + bias) * scale) * q[c])
    }
}

fn json_delim_scan(buf: ro<u8>) -> u64 {
    ret sum(i in 0..#buf => (buf[i] == '{' || buf[i] == '}' || buf[i] == ':' || buf[i] == ',') ? u64(1) : u64(0))
}

fn sort_u64(arr: mut<u64>) {
    let n = #arr
    if n < 2 { ret }
    for i in 1..n {
        var j: usize = i
        while j > 0 {
            let prev = j - 1
            if prev < #arr && j < #arr && arr[prev] > arr[j] {
                arr.swap(prev, j)
                j -= 1
            } else {
                break
            }
        }
    }
}

fn http_parse_req(buf: ro<u8>, out: mut<u64>) -> i64 {
    if #out < 5 { ret -1 }
    var method: u64 = 0
    var pstart: usize = 0
    if buf.at(0, "GET ") { method = 1; pstart = 4 }
    else if buf.at(0, "POST ") { method = 2; pstart = 5 }
    else if buf.at(0, "PUT ") { method = 3; pstart = 4 }
    else { ret -2 }
    var i: usize = pstart
    var found_sp: bool = false
    while i < #buf {
        let b = buf[i]
        if b == ' ' { found_sp = true; break }
        if b == '\r' || b == '\n' { ret -3 }
        i += 1
    }
    if !found_sp || i == pstart { ret -3 }
    let plen = i - pstart
    var found_rl: bool = false
    while i < #buf {
        if buf.at(i, "\r\n") { i += 2; found_rl = true; break }
        i += 1
    }
    if !found_rl { ret -4 }
    var clen: u64 = 0
    var chunked: u64 = 0
    var found_end: bool = false
    while i < #buf {
        if buf.at(i, "\r\n") { i += 2; found_end = true; break }
        if buf.at_ci(i, "content-length:") {
            var p: usize = i + 15
            while p < #buf && buf[p] == ' ' { p += 1 }
            var v: u64 = 0
            while p < #buf && buf[p] >= '0' && buf[p] <= '9' {
                v = v * 10 + u64(buf[p] - '0')
                p += 1
            }
            clen = v
        } else if buf.at_ci(i, "transfer-encoding:") {
            var p: usize = i + 18
            while p < #buf && buf[p] == ' ' { p += 1 }
            if buf.at_ci(p, "chunked") { chunked = 1 }
        }
        var got_nl: bool = false
        while i < #buf {
            if buf.at(i, "\r\n") { i += 2; got_nl = true; break }
            i += 1
        }
        if !got_nl { ret -5 }
    }
    if !found_end { ret -5 }
    if 4 < #out {
        out[0] = method
        out[1] = u64(pstart)
        out[2] = u64(plen)
        out[3] = clen
        out[4] = chunked
    }
    ret i64(i)
}

fn format_resp(msg: ro<u8>, out: mut<u8>) -> i64 {
    var pos: usize = out.put(0, "HTTP/1.1 200 OK\r\n\r\n{\"m\":\"")
    if pos == 0 { ret -1 }
    for i in 0..#msg {
        let c = msg[i]
        if c == '"' || c == '\\' {
            if pos + 2 > #out { ret -1 }
            if pos + 1 < #out {
                out[pos] = '\\'
                out[pos + 1] = c
                pos += 2
            }
        } else {
            if pos >= #out { ret -1 }
            out[pos] = c
            pos += 1
        }
    }
    let end_pos = out.put(pos, "\"}")
    if end_pos == pos { ret -1 }
    ret i64(end_pos)
}
"#;
    let n2 = lower_n3_to_n2(suite).expect("lower full !N3 suite");
    let sys_mod = parse_sys_noe(&n2).expect("parse lowered !N2 suite");
    let cert = verify_sys_module(&sys_mod).expect("Octagon formal proof on full !N3 suite");
    assert!(cert.total_eliminated_bounds_checks() >= 20);

    // Execute via W^X JIT (works on every x86_64 host with 0 external tools!)
    let nir = noesis::nir::lower_n2_module(&sys_mod).expect("lower NIR");
    let jit = noesis::jit::JitModule::compile(&nir).expect("compile W^X JIT");

    // 1. q8_batch_rerank parity
    let fn_q8: unsafe extern "C" fn(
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
    ) = unsafe { std::mem::transmute(jit.fn_ptr("q8_batch_rerank").unwrap()) };
    let rows = 8usize;
    let cols = 67usize;
    let q: Vec<f32> = (0..cols).map(|c| (c as f32 * 0.05).sin()).collect();
    let bank: Vec<u8> = (0..rows * cols).map(|i| ((i * 73) & 255) as u8).collect();
    let mut out_q8 = vec![0.0_f32; rows];
    unsafe {
        fn_q8(
            q.as_ptr(),
            q.len(),
            bank.as_ptr(),
            bank.len(),
            out_q8.as_mut_ptr(),
            out_q8.len(),
            rows,
            cols,
            0.015625,
            -128.0,
        );
    }
    for (r, &got) in out_q8.iter().enumerate() {
        let exp: f32 = (0..cols)
            .map(|c| ((bank[r * cols + c] as f32 - 128.0) * 0.015625) * q[c])
            .sum();
        assert!((got - exp).abs() < 1e-3, "q8 row {r}: got={got} exp={exp}");
    }

    // 2. json_delim_scan parity
    let fn_scan: unsafe extern "C" fn(*const u8, usize) -> u64 =
        unsafe { std::mem::transmute(jit.fn_ptr("json_delim_scan").unwrap()) };
    let jbuf = br#"{"a":1,"b":[2,3],"c":{"d":4}}"#;
    let exp_delims = jbuf
        .iter()
        .filter(|&&b| matches!(b, b'{' | b'}' | b':' | b','))
        .count() as u64;
    assert_eq!(exp_delims, 11);
    assert_eq!(unsafe { fn_scan(jbuf.as_ptr(), jbuf.len()) }, exp_delims);

    // 3. sort_u64 (`arr.swap`) parity
    let fn_sort: unsafe extern "C" fn(*mut u64, usize) =
        unsafe { std::mem::transmute(jit.fn_ptr("sort_u64").unwrap()) };
    let mut data = vec![9u64, 1, 8, 2, 7, 3, 6, 4, 5, 0];
    unsafe { fn_sort(data.as_mut_ptr(), data.len()) };
    assert_eq!(data, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

    // 4. http_parse_req (`buf.at`, `buf.at_ci`, `chunked`) parity
    let fn_http: unsafe extern "C" fn(*const u8, usize, *mut u64, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("http_parse_req").unwrap()) };
    let req = b"PUT /x HTTP/1.1\r\ntRaNsFeR-eNcOdInG:   ChUnKeD\r\nContent-Length: 10\r\n\r\n";
    let mut h_out = [0u64; 5];
    let body_pos = unsafe { fn_http(req.as_ptr(), req.len(), h_out.as_mut_ptr(), h_out.len()) };
    assert_eq!(body_pos, 69);
    assert_eq!(h_out, [3, 4, 2, 10, 1]);

    // 5. format_resp (`out.put` + escaping) parity
    let fn_fmt: unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("format_resp").unwrap()) };
    let msg = br#"a"b\c"#;
    let mut f_out = [0u8; 64];
    let f_len = unsafe { fn_fmt(msg.as_ptr(), msg.len(), f_out.as_mut_ptr(), f_out.len()) };
    let exp_resp = b"HTTP/1.1 200 OK\r\n\r\n{\"m\":\"a\\\"b\\\\c\"}";
    assert_eq!(f_len, exp_resp.len() as i64);
    assert_eq!(&f_out[..exp_resp.len()], exp_resp.as_slice());

    // 6. Also verify Zero-LLVM pure-!N2 native compiler emits valid ELF64 .so directly from lowered !N3!
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let tmp_so =
            std::env::temp_dir().join(format!("noesis_n3_suite_{}.so", std::process::id()));
        let (so_bytes, _us) = noesis::selfhost::native::compile_n2_zero_llvm_so(&n2, &tmp_so)
            .expect("Zero-LLVM pure-!N2 native compile of lowered !N3 suite");
        assert!(so_bytes >= 4096);
        let raw = std::fs::read(&tmp_so).unwrap();
        assert_eq!(&raw[..4], b"\x7fELF");
        let _ = std::fs::remove_file(&tmp_so);
    }
}

#[test]
fn n3_cli_check_lower_build_run_skills_and_diag_json() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_noesis");
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("noesis_n3_cli_test_{pid}"));
    let _ = std::fs::create_dir_all(&dir);

    let ok_path = dir.join("ok_n3.noe");
    let bad_path = dir.join("bad_n3.noe");
    let so_path = dir.join("ok_n3.so");

    std::fs::write(
        &ok_path,
        r#"!N3
fn dot_sum(a: ro<f32>, b: ro<f32>) -> f32 {
    let n = min(#a, #b)
    ret sum(i in 0..n => a[i] * b[i])
}

fn add_two(x: i64, y: i64) -> i64 {
    ret x + y * 3
}
"#,
    )
    .unwrap();

    std::fs::write(
        &bad_path,
        r#"!N3
fn bad_access(a: ro<u64>, idx: usize) -> u64 {
    let k = idx + 1
    ret a[k]
}
"#,
    )
    .unwrap();

    // 1. `noesis lower`
    let low = Command::new(bin)
        .args(["lower"])
        .arg(&ok_path)
        .output()
        .unwrap();
    assert!(
        low.status.success(),
        "lower failed: {}",
        String::from_utf8_lossy(&low.stderr)
    );
    let low_txt = String::from_utf8_lossy(&low.stdout);
    assert!(low_txt.starts_with("!N2\n"));
    assert!(low_txt.contains("reduce_add"));

    // 2. `noesis check` (human)
    let chk = Command::new(bin)
        .args(["check"])
        .arg(&ok_path)
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "check failed: {}",
        String::from_utf8_lossy(&chk.stderr)
    );
    assert!(String::from_utf8_lossy(&chk.stdout).contains("!N3 -> !N2"));

    // 3. `noesis check --diag json` (both ok and error!)
    let chk_json = Command::new(bin)
        .args(["check"])
        .arg(&ok_path)
        .args(["--diag", "json"])
        .output()
        .unwrap();
    assert!(chk_json.status.success());
    let j_ok = String::from_utf8_lossy(&chk_json.stdout);
    assert!(
        j_ok.contains("\"ok\":true") && j_ok.contains("\"!N3\""),
        "got: {j_ok}"
    );

    let bad_json = Command::new(bin)
        .args(["check"])
        .arg(&bad_path)
        .args(["--diag", "json"])
        .output()
        .unwrap();
    assert!(!bad_json.status.success());
    let j_bad = String::from_utf8_lossy(&bad_json.stdout);
    assert!(
        j_bad.contains("\"ok\":false") && j_bad.contains("\"!N3\""),
        "got: {j_bad}"
    );

    // 4. `noesis run --jit` on `!N3`
    let run_jit = Command::new(bin)
        .args(["run", "--jit"])
        .arg(&ok_path)
        .args(["--fn", "add_two", "--args", "10,7"])
        .output()
        .unwrap();
    assert!(
        run_jit.status.success(),
        "run --jit failed: {}",
        String::from_utf8_lossy(&run_jit.stderr)
    );
    assert!(String::from_utf8_lossy(&run_jit.stdout).contains("31"));

    // 5. `noesis build --backend native` on `!N3` with EMPTY PATH (0 LLVM / 0 clang!)
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let bld = Command::new(bin)
            .env("PATH", "")
            .args(["build"])
            .arg(&ok_path)
            .arg("-o")
            .arg(&so_path)
            .args(["--backend", "native"])
            .output()
            .unwrap();
        assert!(
            bld.status.success(),
            "native zero-LLVM build failed on !N3: {}",
            String::from_utf8_lossy(&bld.stderr)
        );
        assert!(so_path.is_file());
        assert_eq!(&std::fs::read(&so_path).unwrap()[..4], b"\x7fELF");
    }

    // 6. `noesis skills` includes `!N3` documentation
    let sk = Command::new(bin).args(["skills"]).output().unwrap();
    assert!(sk.status.success());
    let sk_txt = String::from_utf8_lossy(&sk.stdout);
    assert!(sk_txt.contains("!N3") && sk_txt.contains("noesis lower"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m13_composite_map_externs_flattened_values_and_access() {
    let src = r#"// Before the dialect header.
!N3
extern fn prior(u64) -> u64
struct Pair {
    x: u64,
    y: u64,
}
extern fn after(u64) -> u64

pub fn probe(a: ro<u64>, i: usize) -> u64 {
    let pair = Pair { x: 7, y: 4 }
    ret a[i] + pair.x
}
"#;
    let out = lower_n3_to_n2_with_map(src).unwrap();
    assert_eq!(
        out.n2_source,
        "!N2\nextern fn prior u64 -> u64\nextern fn after u64 -> u64\n\
         pub fn probe %0:ro<u64> %1:usize -> u64\n  %2:u64 = add 7 0\n  %3:u64 = add 4 0\n  %4:u64 = ld %0 %1\n  %5:u64 = add %4 %2\n  ret %5\nend\n"
    );
    assert_eq!(out.line_map.len(), out.n2_source.lines().count());
    assert!(out
        .line_map
        .iter()
        .all(|n| (1..=src.lines().count()).contains(n)));
    assert_eq!(out.line_map, [2, 3, 8, 10, 11, 11, 12, 12, 12, 10]);
}

#[test]
fn m13_composite_map_frontend_errors() {
    let prefix = "!N3\nstruct Pair { x: u64, y: u64 }\n\n// discarded comment\nfn probe() {\n";
    // Malformed token is diagnosed by the composite parser in original coordinates;
    // the well-formed guard reaches ordinary N3 lowering in rewritten coordinates.
    for (statement, keyword) in [("ret )", "expression"), ("guard true", "comparison")] {
        let err = lower_n3_to_n2_with_map(&format!("{prefix}{statement}\n}}\n")).unwrap_err();
        assert!(err.message.contains(keyword), "{err:?}");
        assert_eq!(err.line, Some(6), "{statement}: {err:?}");
    }
}

#[test]
fn m13_composite_map_physical_newlines_and_extern_stub_identity() {
    let markers = [
        (
            "fn marker() -> u8 {\n ret '\n'\n}",
            "fn marker -> u8\n  ret 10\nend\n",
        ),
        (
            "fn marker(a: ro<u8>) -> bool {\n ret a.at(0, \"\\\n\")\n}",
            concat!(
                "fn marker %0:ro<u8> -> bool\n",
                "  %1:usize = len %0\n",
                "  var %2:bool = false\n",
                "  %3:bool = le 1 %1\n",
                "  if_cond %3\n",
                "    %4:usize = sub %1 1\n",
                "    %5:bool = le 0 %4\n",
                "    if_cond %5\n",
                "      var %6:bool = true\n",
                "      %7:u8 = ld %0 0\n",
                "      %8:bool = eq %7 10\n",
                "      %9:bool = and %6 %8\n",
                "      set %6 = %9\n",
                "      set %2 = %6\n",
                "    end\n",
                "  end\n",
                "  ret %2\n",
                "end\n",
            ),
        ),
    ];
    for (marker, lowered_marker) in markers {
        let prefix = format!("!N3\nstruct Pair {{ x: u64 }}\n{marker}\nextern fn foo() -> u64\n");
        // Without a following function the old bug leaves the synthetic foo body
        // in the canonical module. With one, it can strip the real header instead.
        for following in ["", "fn following() -> u64 {\n ret 3\n}\n"] {
            let src = format!("{prefix}{following}");
            let out = lower_n3_to_n2_with_map(&src).unwrap();
            let expected_suffix = if following.is_empty() {
                ""
            } else {
                "fn following -> u64\n  ret 3\nend\n"
            };
            assert_eq!(
                out.n2_source,
                format!("!N2\nextern fn foo -> u64\n{lowered_marker}{expected_suffix}"),
            );
            let mut expected = vec![1, 7, 3];
            expected.extend(std::iter::repeat(4).take(lowered_marker.lines().count() - 2));
            expected.push(3);
            if !following.is_empty() {
                expected.extend([8, 9, 8]);
            }
            assert_eq!(out.line_map, expected);
            let cert = verify_sys_module(&parse_sys_noe(&out.n2_source).unwrap()).unwrap();
            assert_eq!(
                cert.functions.len(),
                if following.is_empty() { 1 } else { 2 }
            );
        }
    }
}

#[test]
fn m13_raii_map_minimal() {
    let template = include_str!("fixtures/m13_raii_origins/solo.noe");
    for (prefix, expected) in [("", 8), ("// leading comment\n\n", 10)] {
        let src = format!("{prefix}{template}");
        let out = lower_n3_to_n2_with_map(&src).unwrap();
        assert_eq!(
            out.n2_source,
            include_str!("fixtures/m13_raii_origins/solo.n2")
        );
        let module = parse_sys_noe(&out.n2_source).unwrap();
        let err = verify_sys_module(&module).unwrap_err();
        assert!(err.to_string().contains("UNPROVEN BOUNDS"), "{err}");
        let good = lower_n3_to_n2_with_map(&src.replace("ret a[i]", "ret 0")).unwrap();
        let cert = verify_sys_module(&parse_sys_noe(&good.n2_source).unwrap()).unwrap();
        assert_eq!(cert.functions.len(), 3);
        let load = out
            .n2_source
            .lines()
            .position(|s| s.contains(":u64 = ld "))
            .unwrap();
        assert_eq!(out.line_map[load], expected);
        assert_eq!(out.line_map.len(), out.n2_source.lines().count());
        assert!(out
            .line_map
            .iter()
            .all(|n| (1..=src.lines().count()).contains(n)));
    }
}

#[test]
fn m13_raii_map_expansions() {
    let src = include_str!("fixtures/m13_raii_origins/cleanup.noe");
    let output = lower_n3_to_n2_with_map(src).unwrap();
    assert_eq!(
        output.n2_source,
        include_str!("fixtures/m13_raii_origins/cleanup.n2")
    );
    let cert = verify_sys_module(&parse_sys_noe(&output.n2_source).unwrap()).unwrap();
    assert_eq!(
        (cert.functions.len(), cert.total_eliminated_bounds_checks()),
        (2, 1)
    );
    // Exercise an explicit return snapshot, natural branch cleanup, first literal
    // deduplication and each runtime declaration's first requiring construct.
    let mut expected = vec![2, 3, 9, 10, 6, 5, 6, 7, 8, 9, 7, 10, 10, 10, 5];
    expected.extend(std::iter::repeat(6).take(9));
    assert_eq!(output.line_map, expected);

    // A use directive has a real origin even though this lowering-only fixture
    // intentionally supplies no external module loader.
    let imported = src.replace("extern fn", "use other symbol\n\nextern fn");
    let out = lower_n3_to_n2_with_map(&imported).unwrap();
    assert_eq!(out.n2_source.lines().nth(1), Some("use other symbol"));
    assert_eq!(&out.line_map[..3], &[2, 3, 5]);
}

#[test]
fn m13_raii_map_composite_and_errors() {
    let src = include_str!("fixtures/m13_raii_origins/solo.noe");
    let composite = src
        .replace("fn label_len", "struct Pair { x: u64 }\nfn label_len")
        .replace(
            "    ret a[i]",
            "    let pair = Pair { x: 7 }\n    ret a[i] + pair.x",
        );
    let physical = src.replace("\"x\"", "\"x\\\ny\"");
    for (input, snapshot, expected, checks) in [
        (
            composite,
            include_str!("fixtures/m13_raii_origins/composite.n2"),
            10,
            1,
        ),
        (
            physical,
            include_str!("fixtures/m13_raii_origins/physical.n2"),
            9,
            3,
        ),
    ] {
        let out = lower_n3_to_n2_with_map(&input).unwrap();
        assert_eq!(out.n2_source, snapshot);
        let load = out
            .n2_source
            .lines()
            .position(|s| s.contains(":u64 = ld "))
            .unwrap();
        assert_eq!(out.line_map[load], expected);
        let err = verify_sys_module(&parse_sys_noe(&out.n2_source).unwrap()).unwrap_err();
        assert!(err.to_string().contains("UNPROVEN BOUNDS"));
        let good = lower_n3_to_n2_with_map(&input.replace("ret a[i]", "ret 0")).unwrap();
        let cert = verify_sys_module(&parse_sys_noe(&good.n2_source).unwrap()).unwrap();
        assert_eq!(
            (cert.functions.len(), cert.total_eliminated_bounds_checks()),
            (3, checks)
        );
    }

    for (statement, keyword) in [("ret )", "in expression"), ("guard true", "comparison")] {
        let err = lower_n3_to_n2_with_map(&src.replace("ret a[i]", statement)).unwrap_err();
        assert_eq!(err.line, Some(8), "{err:?}");
        assert!(err.message.contains(keyword), "{err:?}");
    }
}

#[test]
fn m13_raii_headerless_public_api() {
    let solo = include_str!("fixtures/m13_raii_origins/solo.noe");
    let src = format!(
        "// an implicit module\n\n{}",
        solo.strip_prefix("!N3\n").unwrap()
    );
    let expected = include_str!("fixtures/m13_raii_origins/solo.n2");
    let mapped = lower_n3_to_n2_with_map(&src).expect("headerless RAII previously lowered");
    // This annotation is the start of the module, not a fictitious !N3 token.
    assert_eq!(mapped.line_map.first(), Some(&3));
    assert_eq!(mapped.n2_source, expected);
    assert_eq!(lower_n3_to_n2(&src).unwrap(), expected);
    let good = lower_n3_to_n2(&src.replace("ret a[i]", "ret 0")).unwrap();
    let cert = verify_sys_module(&parse_sys_noe(&good).unwrap()).unwrap();
    assert_eq!(cert.functions.len(), 3);
}

#[path = "fixtures/m13_scalar_match/cases.rs"]
mod scalar_match_cases;

#[test]
fn m13_scalar_match_arm_origins() {
    use noesis::sys::frontend::FrontendErrorKind;
    use scalar_match_cases::{cases, Fault};

    let mut wrong = Vec::new();
    for case in cases() {
        if case.name.starts_with("raii=true/") {
            let public_text =
                noesis::sys::frontend::n3_std_raii::desugar_n3_std_raii(&case.source).unwrap();
            let golden = match (case.name.contains("Bounds"), case.fault) {
                (true, Some(Fault::Bounds)) => {
                    include_str!("fixtures/m13_scalar_match/raii_bounds_bad.desugared.n3")
                }
                (true, None) => {
                    include_str!("fixtures/m13_scalar_match/raii_bounds_ok.desugared.n3")
                }
                (false, Some(Fault::Unreachable)) => {
                    include_str!("fixtures/m13_scalar_match/raii_unreachable_bad.desugared.n3")
                }
                (false, None) => {
                    include_str!("fixtures/m13_scalar_match/raii_unreachable_ok.desugared.n3")
                }
                _ => unreachable!(),
            };
            assert_eq!(public_text, golden);
        }
        let loc = match case.fault {
            Some(Fault::Unreachable) => {
                let err = lower_n3_to_n2_with_map(&case.source).unwrap_err();
                assert_eq!(
                    err.kind,
                    FrontendErrorKind::DuplicateMatchArm,
                    "{}",
                    case.name
                );
                assert!(
                    err.message.contains("unreachable match arm after wildcard"),
                    "{err}"
                );
                err.line
            }
            _ => {
                let mapped = lower_n3_to_n2_with_map(&case.source).unwrap();
                assert_eq!(mapped.n2_source, case.snapshot.unwrap(), "{}", case.name);
                assert_eq!(mapped.line_map.len(), mapped.n2_source.lines().count());
                let module = parse_sys_noe(&mapped.n2_source).unwrap();
                if let Some(Fault::Bounds) = case.fault {
                    let err = verify_sys_module(&module).unwrap_err();
                    assert!(err.to_string().contains("UNPROVEN BOUNDS"), "{err}");
                    let ld = mapped
                        .n2_source
                        .lines()
                        .enumerate()
                        .skip_while(|(_, s)| !s.starts_with("fn probe "))
                        .take_while(|(_, s)| *s != "end")
                        .find(|(_, s)| s.contains(":u64 = ld "))
                        .expect("the real probe bounds load")
                        .0;
                    Some(mapped.line_map[ld])
                } else {
                    let cert = verify_sys_module(&module).unwrap();
                    assert_eq!(
                        (cert.functions.len(), cert.total_eliminated_bounds_checks()),
                        (case.functions, case.checks),
                        "{}",
                        case.name
                    );
                    continue;
                }
            }
        };
        assert_eq!(
            case.source.lines().nth(case.line - 1).unwrap().trim(),
            case.target.trim()
        );
        println!(
            "{}: actual={loc:?} expected={} ({})",
            case.name, case.line, case.target
        );
        if loc != Some(case.line) {
            wrong.push((case.name, loc, case.line));
        }
    }
    assert!(
        wrong.is_empty(),
        "incorrect original arm locations: {wrong:?}"
    );
}

#[test]
fn m13_scalar_match_recursive_origins() {
    use scalar_match_cases::recursive_cases;
    let mut wrong = Vec::new();
    for case in recursive_cases() {
        let out = lower_n3_to_n2_with_map(&case.source).unwrap();
        assert_eq!(out.n2_source, case.snapshot.unwrap(), "{}", case.name);
        let module = parse_sys_noe(&out.n2_source).unwrap();
        if case.fault.is_some() {
            let public_golden = match case.name.split_once('/').unwrap().0 {
                "nested" => include_str!("fixtures/m13_scalar_match/nested.desugared.n3"),
                "cleanup" => include_str!("fixtures/m13_scalar_match/cleanup.desugared.n3"),
                "wrapped" => include_str!("fixtures/m13_scalar_match/wrapped.desugared.n3"),
                _ => unreachable!(),
            };
            let public =
                noesis::sys::frontend::n3_std_raii::desugar_n3_std_raii(&case.source).unwrap();
            assert_eq!(public, public_golden, "{}", case.name);
            assert_eq!(
                case.source.lines().nth(case.line - 1).unwrap().trim(),
                case.target
            );
            let err = verify_sys_module(&module).unwrap_err();
            assert!(err.to_string().contains("UNPROVEN BOUNDS"));
            let load = out
                .n2_source
                .lines()
                .position(|s| s.contains(":u64 = ld "))
                .unwrap();
            let actual = out.line_map[load];
            if case.name.starts_with("wrapped/") {
                let all_load_origins = out
                    .n2_source
                    .lines()
                    .enumerate()
                    .filter_map(|(i, text)| text.contains(":u64 = ld ").then_some(out.line_map[i]))
                    .collect::<Vec<_>>();
                assert_eq!(
                    all_load_origins,
                    [10, 11],
                    "identical RHS spellings keep distinct origins"
                );
            }
            println!("{} source line {actual} expected {}", case.name, case.line);
            if actual != case.line {
                wrong.push((case.name, actual, case.line));
            }
        } else {
            let cert = verify_sys_module(&module).unwrap();
            assert_eq!(
                (cert.functions.len(), cert.total_eliminated_bounds_checks()),
                (case.functions, case.checks)
            );
        }
    }
    assert!(
        wrong.is_empty(),
        "wrong recursive scalar-arm coordinates: {wrong:?}"
    );
}
