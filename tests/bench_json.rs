use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;

use noesis::sys::{compile_shared_lib, parse_sys_noe, render_sys_lens_report, verify_sys_module};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

fn tmp_so_path(tag: &str) -> PathBuf {
    PathBuf::from(format!(
        "/tmp/libnoesis_bench_json_{tag}_{}.so",
        std::process::id()
    ))
}

/// 100% Safe Rust reference JSON structural tape tokenizer (RFC 8259 strings & escapes).
fn rust_ref_json_structural_index(buf: &[u8]) -> Vec<u32> {
    let mut tape = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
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
            tape.push(i as u32);
        }
    }
    tape
}

fn build_realistic_api_json(target_bytes: usize) -> Vec<u8> {
    let records: &[&[u8]] = &[
        br#"{"id":1001,"type":"order.fill","symbol":"NVDA","side":"buy","price":142.85,"qty":250,"note":"quote \"escaped\" and {braces: [1,2]}","path":"C:\\data\\feeds\\2026","meta":{"venue":"NASDAQ","maker":true,"flags":[1,0,3]}},"#,
        br#"{"id":1002,"type":"telemetry.span","service":"api-gateway","trace_id":"9f8e7d6c5b4a3210","latency_us":418.75,"ok":true,"tags":["env:prod","region:us-west-2","path:/v1/items?a=1,b=2"],"err":null},"#,
        br#"{"id":1003,"type":"chat.msg","author":"alice","text":"line1\\nline2\\\"still_in_string}\\\"end\\\\","reactions":[{"emoji":":rocket:","users":["bob","carol","dave"]},{"emoji":":fire:","users":[]}]},"#,
        br#"{"id":1004,"type":"metrics.batch","host":"node-042","cpu":[0.12,0.45,0.88,0.31],"mem":{"used_mb":16384,"free_mb":49152},"nested":{"a":{"b":{"c":[true,false,null,0,-123.45e6]}}}},"#,
    ];

    let mut out = Vec::with_capacity(target_bytes + 512);
    out.push(b'[');
    let mut idx = 0usize;
    while out.len() + 300 < target_bytes {
        out.extend_from_slice(records[idx % records.len()]);
        idx += 1;
    }
    out.extend_from_slice(br#"{"id":999999,"final":true,"escaped":"a\\\"b\\"}","arr":[1,2,3]}]"#);
    out
}

#[test]
fn json_parser_noe_verifies_zero_unsafe_and_eliminated_bounds_checks() {
    let src = fs::read_to_string("examples/sys/json_parser.noe")
        .expect("failed to read examples/sys/json_parser.noe");
    let code_only: String = src
        .lines()
        .map(|l| l.split_once("//").map_or(l, |(code, _)| code))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !code_only.contains("unsafe"),
        "json_parser.noe must contain zero `unsafe` keywords in code"
    );

    let module = parse_sys_noe(&src).expect("json_parser.noe must parse cleanly");
    let cert = verify_sys_module(&module).expect("json_parser.noe must pass formal bounds prover");

    assert_eq!(cert.functions.len(), 2);
    assert_eq!(cert.functions[0].name, "json_structural_index");
    assert_eq!(cert.functions[1].name, "json_structural_count");
    assert!(
        cert.total_eliminated_bounds_checks() >= 6,
        "expected >= 6 statically proven 0-BC loads/stores, got {}",
        cert.total_eliminated_bounds_checks()
    );
    assert!(
        cert.functions[0].proven_loads >= 2 && cert.functions[0].proven_stores >= 2,
        "json_structural_index must prove all loads and stores 0-BC: {:?}",
        cert.functions[0]
    );
    assert!(
        cert.functions[1].proven_loads >= 2,
        "json_structural_count must prove all loads 0-BC: {:?}",
        cert.functions[1]
    );

    let report = render_sys_lens_report(&module).expect("lens report must render");
    assert!(report.contains("json_structural_index"));
    assert!(report.contains("json_structural_count"));
}

#[test]
fn json_structural_parser_native_parity_all_edge_cases_and_1mib() {
    let src = fs::read_to_string("examples/sys/json_parser.noe")
        .expect("failed to read examples/sys/json_parser.noe");
    let module = parse_sys_noe(&src).expect("parse failed");
    verify_sys_module(&module).expect("verification failed");

    let so_path = tmp_so_path("parity");
    let artifacts =
        compile_shared_lib(&module, "noesis", &so_path).expect("native compilation failed");
    assert!(artifacts.eliminated_bounds_checks >= 6);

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

        let assert_parity = |label: &str, input: &[u8]| {
            let expected = rust_ref_json_structural_index(input);
            let mut tape = vec![0xDEAD_BEEFu32; input.len()];
            let got_len = fn_index(input.as_ptr(), input.len(), tape.as_mut_ptr(), tape.len());
            assert_eq!(
                got_len as usize,
                expected.len(),
                "[{label}] structural count mismatch (index): got {got_len}, expected {}",
                expected.len()
            );
            assert_eq!(
                &tape[..got_len as usize],
                expected.as_slice(),
                "[{label}] structural byte-offset tape mismatch"
            );

            let got_cnt = fn_count(input.as_ptr(), input.len());
            assert_eq!(
                got_cnt as usize,
                expected.len(),
                "[{label}] structural count mismatch (count kernel): got {got_cnt}, expected {}",
                expected.len()
            );
        };

        // 1. Core edge cases (short < 64 bytes)
        assert_parity("empty", b"");
        assert_parity("whitespace_short", b"   \t\r\n  ");
        assert_parity("whitespace_long_130", &[b' '; 130]);
        assert_parity("simple_obj", br#"{"a":1,"b":[2,3,{"c":4}]}"#);
        assert_parity("nested_empty", br#"[[[{}]],{"x":[],"y":{}}]"#);
        assert_parity("escaped_quote", br#""a\"b{c}""#);
        assert_parity("double_backslash_before_quote", br#""a\\"{""#);
        assert_parity("double_backslash_exact", br#""a\\"{"#);
        assert_parity("triple_backslash_before_quote", br#""a\\\"}""#);
        assert_parity("triple_backslash_exact", br#""a\\\"}"#);
        assert_parity("quad_backslash_before_quote", br#""a\\\\"[,]"#);
        assert_parity("truncated_escape_1", br#""abc\"#);
        assert_parity("truncated_escape_2", br#""abc\\"#);
        assert_parity("truncated_escape_in_obj", br#"{"k":"val\"#);
        assert_parity("all_structural_in_string", br#""{}[]:,\"{}[]:,""#);
        assert_parity("only_quotes", br#""""""""#);

        // 2. Undersized output tape guard safety check (`len(%0) > len(%1)` returns 0 safely)
        let sample = br#"{"a":1,"b":2}"#;
        let mut tiny_tape = [0xCAFE_BABEu32; 4];
        let guarded = fn_index(
            sample.as_ptr(),
            sample.len(),
            tiny_tape.as_mut_ptr(),
            tiny_tape.len(),
        );
        assert_eq!(guarded, 0);
        assert_eq!(tiny_tape, [0xCAFE_BABEu32; 4]);

        // 3. Exact chunk boundary stress tests (0..=132 bytes, all-structural worst case)
        for len in [
            0usize, 1, 2, 31, 32, 33, 62, 63, 64, 65, 66, 127, 128, 129, 257,
        ] {
            let dense: Vec<u8> = (0..len).map(|i| b"{}[]:,"[i % 6]).collect();
            assert_parity(&format!("dense_all_struct_len_{len}"), &dense);
        }

        // 4. Sliding escape/quote patterns across the 64-byte & 128-byte SIMD boundaries!
        let tricky_frags: &[(&str, &[u8])] = &[
            ("esc_quote", br#"{"k":"a\"b{c}","z":1}"#),
            ("double_bs", br#"{"k":"a\\","z":[1,2]}"#),
            ("triple_bs", br#"{"k":"a\\\"}","z":2}"#),
            ("quad_bs", br#"{"k":"a\\\\","z":{}}"#),
            ("trunc_bs", br#"{"k":"unterminated\"#),
        ];
        for (name, frag) in tricky_frags {
            for pad in 0usize..=70 {
                let mut payload = vec![b' '; pad];
                payload.extend_from_slice(frag);
                assert_parity(&format!("{name}_pad_{pad}"), &payload);
            }
        }

        // 5. Long contiguous backslash runs spanning 1 and 2 full 64-byte blocks!
        for bs_len in [1usize, 2, 3, 4, 62, 63, 64, 65, 66, 127, 128, 129] {
            for pre_pad in [0usize, 1, 31, 62, 63] {
                let mut payload = vec![b' '; pre_pad];
                payload.push(b'"');
                payload.extend(std::iter::repeat_n(b'\\', bs_len));
                payload.extend_from_slice(br#""{"a":[1,2]}""#);
                assert_parity(&format!("bs_run_{bs_len}_pre_{pre_pad}"), &payload);
            }
        }

        // 6. 1 MiB realistic nested API JSON payload parity check
        let payload_1mib = build_realistic_api_json(1024 * 1024);
        assert!(payload_1mib.len() >= 1024 * 1024 - 512);
        assert_parity("realistic_api_1mib", &payload_1mib);

        dlclose(handle);
    }

    let _ = fs::remove_file(&so_path);
}
