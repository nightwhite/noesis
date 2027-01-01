//! M12-4 Core (#104): `!N2`/NIR/LLVM `extern fn` C-ABI Support + Embedded `libnoesis_rt.c`
//! Runtime + Automatic Static Linking into Standalone `.noe` Executables.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use noesis::data_std::kv::{KvOptions, NoesisKv};
use noesis::nir::llvm::{
    compile_nir_llvm, emit_llvm_ir, CrateType, LlvmBuildOptions, TargetTriple,
};
use noesis::nir::{decode_noeb_v2, encode_noeb_v2, lower_n2_module};
use noesis::sys::{parse_sys_noe, verify_sys_module};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "noesis_m12_rt_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Emits pure Octagon-verified `!N2` helper `fn <fn_name> -> i64` that builds a runtime
/// `String` handle from `text` via `own_alloc` + `own_mut` + `st` + `own_ro` + `noesis_str_new`
/// + `own_free` (zero `unsafe`, zero leaks!).
fn emit_n2_str_helper(fn_name: &str, text: &str) -> String {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut s = String::new();
    s.push_str(&format!("fn {fn_name} -> i64\n"));
    if len == 0 {
        s.push_str("  %0:i64 = call noesis_str_empty\n");
        s.push_str("  ret %0\n");
        s.push_str("end\n\n");
        return s;
    }
    s.push_str(&format!("  own_alloc %0:own<u8> {len}\n"));
    s.push_str("  own_mut %2:mut<u8> %0\n");
    for (i, &b) in bytes.iter().enumerate() {
        s.push_str(&format!("  st %2 {i} {b}\n"));
    }
    s.push_str("  own_ro %3:ro<u8> %0\n");
    s.push_str("  %4:i64 = call noesis_str_new %3\n");
    s.push_str("  own_free %0\n");
    s.push_str("  ret %4\n");
    s.push_str("end\n\n");
    s
}

/// Sends a single HTTP/1.1 request over raw TCP and returns `(status_code, body_string)`.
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
fn extern_fn_parse_prove_nir_noeb_roundtrip_and_llvm_ir_declarations() {
    let mut src = String::from(
        "!N2\n\
         extern fn noesis_str_new ro<u8> -> i64\n\
         extern fn noesis_str_empty -> i64\n\
         extern fn noesis_str_drop i64 -> void\n\
         extern fn noesis_io_println i64 -> void\n\
         extern fn noesis_rt_live_allocs -> i64\n\n",
    );
    src.push_str(&emit_n2_str_helper("make_hello", "hello noesis"));
    src.push_str(
        "fn main -> i64\n\
           %0:i64 = call make_hello\n\
           call noesis_io_println %0\n\
           call noesis_str_drop %0\n\
           %1:i64 = call noesis_rt_live_allocs\n\
           ret %1\n\
         end\n",
    );

    let ast = parse_sys_noe(&src).expect("parse !N2 with extern fn");
    assert_eq!(ast.extern_fns.len(), 5);
    assert_eq!(ast.extern_fns[0].name, "noesis_str_new");

    let cert = verify_sys_module(&ast).expect("Octagon prover verifies extern fn calls");
    assert_eq!(cert.functions.len(), 2);

    let nir = lower_n2_module(&ast).expect("lower to NIR");
    assert_eq!(nir.extern_fns.len(), 5);

    // Lossless `.noeb` v2 round-trip with `extern_fns`
    let encoded = encode_noeb_v2(&nir);
    let decoded = decode_noeb_v2(&encoded).expect("decode .noeb v2 with extern_fns");
    assert_eq!(nir, decoded);

    // Verify emitted LLVM 18 IR uses UNMANGLED C symbols and `noesis_rt_init_args` in `@main`
    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin);
    let ir = emit_llvm_ir(&nir, &opts).expect("emit LLVM IR");
    assert!(
        ir.contains("declare i64 @noesis_str_new(ptr readonly, i64) nounwind"),
        "expected unmangled declare for noesis_str_new:\n{ir}"
    );
    assert!(
        ir.contains("declare void @noesis_io_println(i64) nounwind"),
        "expected unmangled declare for noesis_io_println:\n{ir}"
    );
    assert!(
        ir.contains("declare void @noesis_rt_init_args(i32, ptr) nounwind"),
        "expected declare for noesis_rt_init_args:\n{ir}"
    );
    assert!(
        ir.contains("define i32 @main(i32 %argc, ptr %argv)"),
        "expected main(argc, argv) wrapper:\n{ir}"
    );
    assert!(
        ir.contains("call void @noesis_rt_init_args(i32 %argc, ptr %argv)"),
        "expected main wrapper to initialize runtime args:\n{ir}"
    );
    assert!(
        ir.contains("call i64 @noesis_str_new(ptr "),
        "expected unmangled call to @noesis_str_new:\n{ir}"
    );

    // Negative check: calling extern fn with mismatched argument type is rejected by prover!
    let bad_src = "!N2\n\
        extern fn noesis_io_println i64 -> void\n\
        fn main -> i64\n\
          %0:i32 = const 7\n\
          call noesis_io_println %0\n\
          ret 0\n\
        end\n";
    let bad_ast = parse_sys_noe(bad_src).expect("parse bad type test");
    assert!(
        verify_sys_module(&bad_ast).is_err(),
        "prover must reject i32 passed to extern fn expecting i64"
    );
}

#[test]
fn standalone_app_args_fs_io_and_10k_allocs_zero_leaks() {
    let tmp = fresh_temp_dir("standalone_app");
    let exe_path = tmp.join("app");
    let io_file = tmp.join("hello_rt.txt");
    let io_file_str = io_file.to_str().expect("UTF-8 temp path");

    let mut src = String::from(
        "!N2\n\
         extern fn noesis_rt_live_allocs -> i64\n\
         extern fn noesis_str_new ro<u8> -> i64\n\
         extern fn noesis_str_empty -> i64\n\
         extern fn noesis_str_from_i64 i64 -> i64\n\
         extern fn noesis_str_concat i64 i64 -> i64\n\
         extern fn noesis_str_slice i64 i64 i64 -> i64\n\
         extern fn noesis_str_clone i64 -> i64\n\
         extern fn noesis_str_len i64 -> i64\n\
         extern fn noesis_str_byte_at i64 i64 -> i64\n\
         extern fn noesis_str_eq i64 i64 -> i64\n\
         extern fn noesis_str_starts_with i64 i64 -> i64\n\
         extern fn noesis_str_contains i64 i64 -> i64\n\
         extern fn noesis_str_to_i64 i64 -> i64\n\
         extern fn noesis_str_drop i64 -> void\n\
         extern fn noesis_vec_new -> i64\n\
         extern fn noesis_vec_push i64 i64 -> void\n\
         extern fn noesis_vec_pop i64 -> i64\n\
         extern fn noesis_vec_get i64 i64 -> i64\n\
         extern fn noesis_vec_set i64 i64 i64 -> void\n\
         extern fn noesis_vec_len i64 -> i64\n\
         extern fn noesis_vec_drop i64 -> void\n\
         extern fn noesis_map_new -> i64\n\
         extern fn noesis_map_set i64 i64 i64 -> void\n\
         extern fn noesis_map_get i64 i64 -> i64\n\
         extern fn noesis_map_has i64 i64 -> i64\n\
         extern fn noesis_map_del i64 i64 -> i64\n\
         extern fn noesis_map_len i64 -> i64\n\
         extern fn noesis_map_drop i64 -> void\n\
         extern fn noesis_io_println i64 -> void\n\
         extern fn noesis_io_print_i64 i64 -> void\n\
         extern fn noesis_env_argc -> i64\n\
         extern fn noesis_env_argv i64 -> i64\n\
         extern fn noesis_env_get i64 -> i64\n\
         extern fn noesis_fs_write i64 i64 -> i64\n\
         extern fn noesis_fs_read i64 -> i64\n\
         extern fn noesis_fs_exists i64 -> i64\n\
         extern fn noesis_time_sleep_ms i64 -> void\n\
         extern fn noesis_time_now_ms -> i64\n\n",
    );

    src.push_str(&emit_n2_str_helper("s_sep", ":"));
    src.push_str(&emit_n2_str_helper("s_file_path", io_file_str));
    src.push_str(&emit_n2_str_helper("s_env_key", "NOESIS_TEST_VAR"));
    src.push_str(&emit_n2_str_helper("s_prefix", "arg1"));
    src.push_str(&emit_n2_str_helper("s_needle", "arg2"));
    src.push_str(&emit_n2_str_helper("s_num", "-12345"));
    src.push_str(&emit_n2_str_helper("s_kpre", "k_"));

    src.push_str(
        "fn main -> i64\n\
           // 1. CLI argc/argv + String ops\n\
           %0:i64 = call noesis_env_argc\n\
           call noesis_io_print_i64 %0\n\
           %1:i64 = call noesis_env_argv 1\n\
           %2:i64 = call noesis_env_argv 2\n\
           %3:i64 = call s_sep\n\
           %4:i64 = call noesis_str_concat %1 %3\n\
           %5:i64 = call noesis_str_concat %4 %2\n\
           call noesis_io_println %5\n\
           // Verify starts_with, contains, slice, clone, len, byte_at, to_i64\n\
           %6:i64 = call s_prefix\n\
           %7:i64 = call s_needle\n\
           %8:i64 = call noesis_str_starts_with %5 %6\n\
           %9:i64 = call noesis_str_contains %5 %7\n\
           %10:i64 = call noesis_str_slice %5 0 4\n\
           %11:i64 = call noesis_str_eq %10 %6\n\
           %12:i64 = call noesis_str_clone %10\n\
           %13:i64 = call noesis_str_len %12\n\
           %14:i64 = call noesis_str_byte_at %12 0\n\
           %15:i64 = call s_num\n\
           %16:i64 = call noesis_str_to_i64 %15\n\
           call noesis_io_print_i64 %8\n\
           call noesis_io_print_i64 %9\n\
           call noesis_io_print_i64 %11\n\
           call noesis_io_print_i64 %13\n\
           call noesis_io_print_i64 %14\n\
           call noesis_io_print_i64 %16\n\
           // 2. Env var check\n\
           %17:i64 = call s_env_key\n\
           %18:i64 = call noesis_env_get %17\n\
           call noesis_io_println %18\n\
           // 3. File write / exists / read\n\
           %19:i64 = call s_file_path\n\
           %20:i64 = call noesis_fs_write %19 %5\n\
           %21:i64 = call noesis_fs_exists %19\n\
           %22:i64 = call noesis_fs_read %19\n\
           %23:i64 = call noesis_str_eq %22 %5\n\
           call noesis_io_print_i64 %20\n\
           call noesis_io_print_i64 %21\n\
           call noesis_io_print_i64 %23\n\
           // 4. Time check\n\
           %24:i64 = call noesis_time_now_ms\n\
           call noesis_time_sleep_ms 1\n\
           %25:i64 = call noesis_time_now_ms\n\
           %26:bool = ge %25 %24\n\
           %27:i64 = cast i64 %26\n\
           call noesis_io_print_i64 %27\n\
           // Drop all temporary strings from phases 1-4\n\
           call noesis_str_drop %1\n\
           call noesis_str_drop %2\n\
           call noesis_str_drop %3\n\
           call noesis_str_drop %4\n\
           call noesis_str_drop %5\n\
           call noesis_str_drop %6\n\
           call noesis_str_drop %7\n\
           call noesis_str_drop %10\n\
           call noesis_str_drop %12\n\
           call noesis_str_drop %15\n\
           call noesis_str_drop %17\n\
           call noesis_str_drop %18\n\
           call noesis_str_drop %19\n\
           call noesis_str_drop %22\n\
           // 5. 10,000 String + Vec + Map allocations & drops -> must end with 0 live allocs!\n\
           %30:i64 = call s_kpre\n\
           %31:i64 = call noesis_vec_new\n\
           %32:i64 = call noesis_map_new\n\
           var %33:i64 = 0\n\
           for_range %34 0 3334\n\
             %35:i64 = cast i64 %34\n\
             %36:i64 = call noesis_str_from_i64 %35\n\
             %37:i64 = call noesis_str_concat %30 %36\n\
             call noesis_vec_push %31 %35\n\
             call noesis_map_set %32 %37 %35\n\
             %38:i64 = call noesis_map_get %32 %37\n\
             %39:i64 = add %33 %38\n\
             set %33 = %39\n\
             call noesis_str_drop %36\n\
             call noesis_str_drop %37\n\
           end\n\
           // Also allocate & drop 3334 standalone Vec/Map/String handles (>10,000 total allocs!)\n\
           for_range %40 0 1112\n\
             %41:i64 = call noesis_vec_new\n\
             call noesis_vec_push %41 42\n\
             call noesis_vec_set %41 0 99\n\
             %42:i64 = call noesis_vec_get %41 0\n\
             %43:i64 = call noesis_vec_pop %41\n\
             call noesis_vec_drop %41\n\
             %44:i64 = call noesis_map_new\n\
             call noesis_map_set %44 %30 %42\n\
             %45:i64 = call noesis_map_has %44 %30\n\
             %46:i64 = call noesis_map_del %44 %30\n\
             %47:i64 = call noesis_map_len %44\n\
             call noesis_map_drop %44\n\
             %48:i64 = call noesis_str_from_i64 %43\n\
             call noesis_str_drop %48\n\
             %49:i64 = add %45 %46\n\
             %50:i64 = add %49 %47\n\
             %51:i64 = add %33 %50\n\
             set %33 = %51\n\
           end\n\
           %60:i64 = call noesis_vec_len %31\n\
           %61:i64 = call noesis_map_len %32\n\
           call noesis_io_print_i64 %60\n\
           call noesis_io_print_i64 %61\n\
           call noesis_io_print_i64 %33\n\
           call noesis_str_drop %30\n\
           call noesis_vec_drop %31\n\
           call noesis_map_drop %32\n\
           %70:i64 = call noesis_rt_live_allocs\n\
           call noesis_io_print_i64 %70\n\
           ret %70\n\
         end\n",
    );

    let ast = parse_sys_noe(&src).expect("parse standalone app !N2");
    verify_sys_module(&ast).expect("Octagon verify standalone app");
    let nir = lower_n2_module(&ast).expect("lower standalone app to NIR");

    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin);
    let built = compile_nir_llvm(&nir, &opts, &exe_path).expect("compile standalone native binary");
    assert!(built.output_bytes > 0);
    assert!(exe_path.is_file());

    // Execute `./app arg1 arg2` as a real standalone OS process!
    let out = Command::new(&exe_path)
        .args(["arg1", "arg2"])
        .env("NOESIS_TEST_VAR", "noesis_env_ok")
        .output()
        .expect("execute standalone ./app");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "standalone ./app exited {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );

    let lines: Vec<&str> = stdout.lines().collect();
    // Expected sum: sum(0..3334) + 1112 * (1 + 1 + 0) = 3333 * 3334 / 2 + 2224 = 5556111 + 2224 = 5558335
    let expected_sum = (3333_i64 * 3334 / 2) + (1112 * 2);
    assert_eq!(
        lines,
        vec![
            "3",             // argc (app, arg1, arg2)
            "arg1:arg2",     // concat
            "1",             // starts_with("arg1")
            "1",             // contains("arg2")
            "1",             // slice(0,4) == "arg1"
            "4",             // len("arg1")
            "97",            // byte_at(0) == 'a'
            "-12345",        // to_i64("-12345")
            "noesis_env_ok", // env_get
            "0",             // fs_write rc
            "1",             // fs_exists
            "1",             // fs_read == written
            "1",             // time_now_ms monotonic
            "3334",          // vec_len
            "3334",          // map_len
            &expected_sum.to_string(),
            "0", // live_allocs == 0!
        ]
    );
    assert_eq!(fs::read_to_string(&io_file).unwrap(), "arg1:arg2");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn standalone_kv_http_server_persists_across_restarts_and_zero_leaks() {
    let tmp = fresh_temp_dir("kv_http_srv");
    let exe_path = tmp.join("kv_http_server");
    let wal_path = tmp.join("data").join("store.nkv");

    let mut src = String::from(
        "!N2\n\
         extern fn noesis_rt_live_allocs -> i64\n\
         extern fn noesis_str_new ro<u8> -> i64\n\
         extern fn noesis_str_empty -> i64\n\
         extern fn noesis_str_slice i64 i64 i64 -> i64\n\
         extern fn noesis_str_len i64 -> i64\n\
         extern fn noesis_str_eq i64 i64 -> i64\n\
         extern fn noesis_str_starts_with i64 i64 -> i64\n\
         extern fn noesis_str_drop i64 -> void\n\
         extern fn noesis_io_print_i64 i64 -> void\n\
         extern fn noesis_env_argv i64 -> i64\n\
         extern fn noesis_kv_open i64 -> i64\n\
         extern fn noesis_kv_put i64 i64 i64 -> i64\n\
         extern fn noesis_kv_get i64 i64 -> i64\n\
         extern fn noesis_kv_del i64 i64 -> i64\n\
         extern fn noesis_kv_close i64 -> void\n\
         extern fn noesis_http_listen i64 -> i64\n\
         extern fn noesis_http_port i64 -> i64\n\
         extern fn noesis_http_accept i64 -> i64\n\
         extern fn noesis_http_req_method i64 -> i64\n\
         extern fn noesis_http_req_path i64 -> i64\n\
         extern fn noesis_http_req_body i64 -> i64\n\
         extern fn noesis_http_respond i64 i64 i64 i64 -> i64\n\
         extern fn noesis_http_close i64 -> void\n\n",
    );

    src.push_str(&emit_n2_str_helper("s_ctype", "text/plain"));
    src.push_str(&emit_n2_str_helper("s_shutdown", "/shutdown"));
    src.push_str(&emit_n2_str_helper("s_kv_pre", "/kv/"));
    src.push_str(&emit_n2_str_helper("s_put", "PUT"));
    src.push_str(&emit_n2_str_helper("s_get", "GET"));
    src.push_str(&emit_n2_str_helper("s_del", "DELETE"));
    src.push_str(&emit_n2_str_helper("s_ok", "ok"));
    src.push_str(&emit_n2_str_helper("s_bye", "bye"));
    src.push_str(&emit_n2_str_helper("s_not_found", "not found"));
    src.push_str(&emit_n2_str_helper("s_deleted", "deleted"));

    src.push_str(
        "fn main -> i64\n\
           %0:i64 = call noesis_env_argv 1\n\
           %1:i64 = call noesis_kv_open %0\n\
           call noesis_str_drop %0\n\
           %2:i64 = call noesis_http_listen 0\n\
           %3:i64 = call noesis_http_port %2\n\
           call noesis_io_print_i64 %3\n\
           %4:i64 = call s_ctype\n\
           %5:i64 = call s_shutdown\n\
           %6:i64 = call s_kv_pre\n\
           %7:i64 = call s_put\n\
           %8:i64 = call s_get\n\
           %9:i64 = call s_del\n\
           %10:i64 = call s_ok\n\
           %11:i64 = call s_bye\n\
           %12:i64 = call s_not_found\n\
           %13:i64 = call s_deleted\n\
           var %20:i64 = 0\n\
           while_lt %20 1\n\
             %21:i64 = call noesis_http_accept %2\n\
             %22:bool = eq %21 0\n\
             if_cond %22\n\
               break_loop\n\
             end\n\
             %23:i64 = call noesis_http_req_method %21\n\
             %24:i64 = call noesis_http_req_path %21\n\
             %25:i64 = call noesis_http_req_body %21\n\
             %26:i64 = call noesis_str_eq %24 %5\n\
             %27:bool = eq %26 1\n\
             if_cond %27\n\
               %28:i64 = call noesis_http_respond %21 200 %4 %11\n\
               call noesis_str_drop %23\n\
               call noesis_str_drop %24\n\
               call noesis_str_drop %25\n\
               set %20 = 1\n\
             else_br\n\
               %29:i64 = call noesis_str_starts_with %24 %6\n\
               %30:bool = eq %29 1\n\
               if_cond %30\n\
                 %31:i64 = call noesis_str_len %24\n\
                 %32:i64 = call noesis_str_slice %24 4 %31\n\
                 %33:i64 = call noesis_str_eq %23 %7\n\
                 %34:bool = eq %33 1\n\
                 if_cond %34\n\
                   %35:i64 = call noesis_kv_put %1 %32 %25\n\
                   %36:i64 = call noesis_http_respond %21 200 %4 %10\n\
                 else_br\n\
                   %37:i64 = call noesis_str_eq %23 %8\n\
                   %38:bool = eq %37 1\n\
                   if_cond %38\n\
                     %39:i64 = call noesis_kv_get %1 %32\n\
                     %40:bool = eq %39 0\n\
                     if_cond %40\n\
                       %41:i64 = call noesis_http_respond %21 404 %4 %12\n\
                     else_br\n\
                       %42:i64 = call noesis_http_respond %21 200 %4 %39\n\
                       call noesis_str_drop %39\n\
                     end\n\
                   else_br\n\
                     %43:i64 = call noesis_str_eq %23 %9\n\
                     %44:bool = eq %43 1\n\
                     if_cond %44\n\
                       %45:i64 = call noesis_kv_del %1 %32\n\
                       %46:bool = eq %45 1\n\
                       if_cond %46\n\
                         %47:i64 = call noesis_http_respond %21 200 %4 %13\n\
                       else_br\n\
                         %48:i64 = call noesis_http_respond %21 404 %4 %12\n\
                       end\n\
                     else_br\n\
                       %49:i64 = call noesis_http_respond %21 405 %4 %12\n\
                     end\n\
                   end\n\
                 end\n\
                 call noesis_str_drop %32\n\
               else_br\n\
                 %50:i64 = call noesis_http_respond %21 404 %4 %12\n\
               end\n\
               call noesis_str_drop %23\n\
               call noesis_str_drop %24\n\
               call noesis_str_drop %25\n\
             end\n\
           end\n\
           call noesis_str_drop %4\n\
           call noesis_str_drop %5\n\
           call noesis_str_drop %6\n\
           call noesis_str_drop %7\n\
           call noesis_str_drop %8\n\
           call noesis_str_drop %9\n\
           call noesis_str_drop %10\n\
           call noesis_str_drop %11\n\
           call noesis_str_drop %12\n\
           call noesis_str_drop %13\n\
           call noesis_http_close %2\n\
           call noesis_kv_close %1\n\
           %60:i64 = call noesis_rt_live_allocs\n\
           ret %60\n\
         end\n",
    );

    let ast = parse_sys_noe(&src).expect("parse kv_http_server !N2");
    verify_sys_module(&ast).expect("Octagon verify kv_http_server");
    let nir = lower_n2_module(&ast).expect("lower kv_http_server to NIR");

    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin);
    compile_nir_llvm(&nir, &opts, &exe_path).expect("compile standalone kv_http_server binary");
    assert!(exe_path.is_file());

    // --- Process 1: Start server, PUT + GET + DELETE + PUT, then /shutdown ---
    let mut child1 = Command::new(&exe_path)
        .arg(&wal_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kv_http_server process 1");

    let mut reader1 = BufReader::new(child1.stdout.take().expect("child1 stdout"));
    let mut port_line1 = String::new();
    reader1
        .read_line(&mut port_line1)
        .expect("read bound port from process 1");
    let port1: u16 = port_line1
        .trim()
        .parse()
        .expect("parse bound ephemeral port 1");
    assert!(port1 > 0, "expected ephemeral port > 0");

    assert_eq!(
        send_http(port1, "GET", "/kv/order1", ""),
        (404, "not found".to_string())
    );
    assert_eq!(
        send_http(port1, "PUT", "/kv/order1", "amount=4200"),
        (200, "ok".to_string())
    );
    assert_eq!(
        send_http(port1, "PUT", "/kv/temp_key", "ephemeral"),
        (200, "ok".to_string())
    );
    assert_eq!(
        send_http(port1, "DELETE", "/kv/temp_key", ""),
        (200, "deleted".to_string())
    );
    assert_eq!(
        send_http(port1, "GET", "/kv/order1", ""),
        (200, "amount=4200".to_string())
    );
    assert_eq!(
        send_http(port1, "GET", "/shutdown", ""),
        (200, "bye".to_string())
    );

    let status1 = child1.wait().expect("wait for process 1");
    assert_eq!(
        status1.code(),
        Some(0),
        "process 1 must exit 0 (proving live_allocs == 0!)"
    );

    // Verify 100% NKV1 WAL binary compatibility with Rust's `NoesisKv`!
    {
        let rust_kv = NoesisKv::open(&wal_path, KvOptions::durable()).expect("open NKV1 in Rust");
        assert_eq!(rust_kv.get(b"order1"), Some(b"amount=4200".as_slice()));
        assert_eq!(rust_kv.get(b"temp_key"), None);
        assert_eq!(rust_kv.len(), 1);
    }

    // Simulate a crash leaving a corrupted torn tail at the end of the WAL!
    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(&wal_path)
            .expect("open WAL for torn tail injection");
        f.write_all(b"NKV1\x01\x05\x00\x00\x00\x09\x00\x00\x00PARTIAL")
            .expect("append torn tail");
        f.sync_all().expect("sync torn tail");
    }

    // --- Process 2: Restart cleanly, recover WAL (truncating torn tail!), read persisted key ---
    let mut child2 = Command::new(&exe_path)
        .arg(&wal_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kv_http_server process 2");

    let mut reader2 = BufReader::new(child2.stdout.take().expect("child2 stdout"));
    let mut port_line2 = String::new();
    reader2
        .read_line(&mut port_line2)
        .expect("read bound port from process 2");
    let port2: u16 = port_line2
        .trim()
        .parse()
        .expect("parse bound ephemeral port 2");
    assert!(port2 > 0);

    assert_eq!(
        send_http(port2, "GET", "/kv/order1", ""),
        (200, "amount=4200".to_string())
    );
    assert_eq!(
        send_http(port2, "GET", "/kv/temp_key", ""),
        (404, "not found".to_string())
    );
    assert_eq!(
        send_http(port2, "GET", "/shutdown", ""),
        (200, "bye".to_string())
    );

    let status2 = child2.wait().expect("wait for process 2");
    assert_eq!(
        status2.code(),
        Some(0),
        "process 2 must exit 0 (proving live_allocs == 0!)"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn rt_eprintln_kv_helpers_cache_and_freestanding_invariants() {
    // 1. Pure !N2 without `extern fn` must NOT emit `noesis_rt_init_args`.
    let pure_src = "!N2\nfn main -> i32\n  ret 0\nend\n";
    let pure_ast = parse_sys_noe(pure_src).unwrap();
    verify_sys_module(&pure_ast).unwrap();
    let pure_nir = lower_n2_module(&pure_ast).unwrap();
    let pure_opts =
        LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin).with_prefix("");
    let pure_ir = emit_llvm_ir(&pure_nir, &pure_opts).unwrap();
    assert!(!pure_ir.contains("noesis_rt_init_args"));

    // 2. Empty `symbol_prefix` with `fn main -> i32` AND `extern fn` STILL calls `noesis_rt_init_args`.
    let tmp = fresh_temp_dir("rt_extras");
    let exe_path = tmp.join("extras_bin");
    let wal_path = tmp.join("extras.nkv");
    let wal_str = wal_path.to_str().unwrap();

    let mut src = String::from(
        "!N2\n\
         extern fn noesis_rt_live_allocs -> i64\n\
         extern fn noesis_str_new ro<u8> -> i64\n\
         extern fn noesis_str_empty -> i64\n\
         extern fn noesis_str_drop i64 -> void\n\
         extern fn noesis_io_eprintln i64 -> void\n\
         extern fn noesis_io_print_i64 i64 -> void\n\
         extern fn noesis_kv_open i64 -> i64\n\
         extern fn noesis_kv_put i64 i64 i64 -> i64\n\
         extern fn noesis_kv_has i64 i64 -> i64\n\
         extern fn noesis_kv_count i64 -> i64\n\
         extern fn noesis_kv_close i64 -> void\n\n",
    );
    src.push_str(&emit_n2_str_helper("s_wal", wal_str));
    src.push_str(&emit_n2_str_helper("s_k", "alpha"));
    src.push_str(&emit_n2_str_helper("s_v", "beta"));
    src.push_str(&emit_n2_str_helper("s_err", "stderr_probe"));
    src.push_str(
        "fn main -> i32\n\
           %0:i64 = call s_err\n\
           call noesis_io_eprintln %0\n\
           call noesis_str_drop %0\n\
           %1:i64 = call s_wal\n\
           %2:i64 = call noesis_kv_open %1\n\
           call noesis_str_drop %1\n\
           %3:i64 = call s_k\n\
           %4:i64 = call s_v\n\
           %5:i64 = call noesis_kv_has %2 %3\n\
           %6:i64 = call noesis_kv_put %2 %3 %4\n\
           %7:i64 = call noesis_kv_has %2 %3\n\
           %8:i64 = call noesis_kv_count %2\n\
           call noesis_io_print_i64 %5\n\
           call noesis_io_print_i64 %6\n\
           call noesis_io_print_i64 %7\n\
           call noesis_io_print_i64 %8\n\
           call noesis_str_drop %3\n\
           call noesis_str_drop %4\n\
           call noesis_kv_close %2\n\
           %9:i64 = call noesis_rt_live_allocs\n\
           %10:i32 = cast i32 %9\n\
           ret %10\n\
         end\n",
    );

    let ast = parse_sys_noe(&src).unwrap();
    verify_sys_module(&ast).unwrap();
    let nir = lower_n2_module(&ast).unwrap();
    let opts =
        LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin).with_prefix("");
    let built = compile_nir_llvm(&nir, &opts, &exe_path).unwrap();
    assert!(built
        .llvm_ir
        .contains("call void @noesis_rt_init_args(i32 %argc, ptr %argv)"));

    // 3. Cached `.o` object lookup is deterministic and reused.
    let obj1 = noesis::rt_c::compile_cached_rt_object(&built.compiler, &opts.target).unwrap();
    let obj2 = noesis::rt_c::compile_cached_rt_object(&built.compiler, &opts.target).unwrap();
    assert_eq!(obj1, obj2);
    assert!(obj1.is_file());

    let out = Command::new(&exe_path).output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&out.stderr).trim(), "stderr_probe");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .collect::<Vec<_>>(),
        vec!["0", "0", "1", "1"]
    );

    let _ = fs::remove_dir_all(&tmp);
}
