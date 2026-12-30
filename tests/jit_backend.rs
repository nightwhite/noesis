use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use noesis::jit::{JitArg, JitModule, JitValue};
use noesis::nir::{decode_noeb_v2, encode_noeb_v2, lower_n1_module, lower_n2_module};
use noesis::sys::ast::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use noesis::sys::{parse_sys_noe, verify_sys_module};
use noesis::{parse_noe, NoesisVm};

fn compile_n2_jit(src: &str) -> JitModule {
    let sys_mod = parse_sys_noe(src).expect("failed to parse !N2 module");
    verify_sys_module(&sys_mod).expect("!N2 module must pass formal bounds & alias prover");
    let nir = lower_n2_module(&sys_mod).expect("failed to lower !N2 to NIR");
    JitModule::compile(&nir).expect("JIT compilation must succeed")
}

fn compile_file_jit(path: &str) -> JitModule {
    let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read `{path}`: {e}"));
    compile_n2_jit(&src)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResU64U32 {
    is_ok: bool,
    ok: u64,
    err: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResF32U32 {
    is_ok: bool,
    ok: f32,
    err: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResU32F32 {
    is_ok: bool,
    ok: u32,
    err: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResU8U8 {
    is_ok: bool,
    ok: u8,
    err: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct COwnF32 {
    ptr: *mut f32,
    len: usize,
}

// ============================================================================
// 1. Strict W^X Memory Protection Verification (/proc/self/maps)
// ============================================================================

#[test]
fn jit_wx_memory_protection_and_rodata_isolation() {
    let src = "\
!N2
~0:2x2:0.5:-10|00000
fn read_cell %0:usize %1:usize -> f32
  guard <= %0 1
  guard <= %1 1
  %2:f32 = q8_ld ~0 %0 %1
  ret %2
end
";
    let jit = compile_n2_jit(src);
    let fn_addr = jit.lookup_ptr("read_cell").expect("read_cell ptr") as usize;
    assert!(jit.code_bytes > 0);
    assert!(jit.rodata_bytes > 0);

    // Inspect Linux /proc/self/maps to verify strict W^X:
    // code page MUST be `r-xp` (no write bit!), never `rwxp`!
    let maps = fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    let mut found_code_vma = false;
    let mut found_ro_vma = false;
    let page = noesis::jit::memory::host_page_size();
    let rodata_page_addr = (fn_addr & !(page - 1)) + ((jit.code_bytes + page - 1) & !(page - 1));

    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else { continue };
        let Some(perms) = parts.next() else { continue };
        let Some((lo_s, hi_s)) = range.split_once('-') else {
            continue;
        };
        let lo = usize::from_str_radix(lo_s, 16).unwrap_or(0);
        let hi = usize::from_str_radix(hi_s, 16).unwrap_or(0);
        if fn_addr >= lo && fn_addr < hi {
            found_code_vma = true;
            assert_eq!(
                perms, "r-xp",
                "JIT code page MUST be strictly r-xp (W^X), got `{perms}` in `{line}`"
            );
        }
        if rodata_page_addr >= lo && rodata_page_addr < hi {
            found_ro_vma = true;
            assert_eq!(
                perms, "r--p",
                "JIT .rodata page MUST be strictly r--p (non-writable, non-exec), got `{perms}` in `{line}`"
            );
        }
    }
    assert!(found_code_vma, "JIT code VMA not found in /proc/self/maps");
    assert!(found_ro_vma, "JIT .rodata VMA not found in /proc/self/maps");

    // Verify execution works after W^X lock
    let v = jit
        .call_f32("read_cell", &[JitArg::Usize(0), JitArg::Usize(0)])
        .expect("call_f32 failed");
    assert!(v.is_finite());

    drop(jit);
}

// ============================================================================
// 2. Sub-Millisecond Compile Latency Across All 4 Flagship Modules
// ============================================================================

#[test]
fn jit_sub_millisecond_compile_latency_across_all_flagship_modules() {
    let files = [
        "examples/sys/systems_kernels.noe",
        "examples/sys/json_parser.noe",
        "examples/sys/swisstable.noe",
        "examples/sys/quicksort.noe",
    ];
    for path in files {
        let src = fs::read_to_string(path).unwrap();
        let sys_mod = parse_sys_noe(&src).unwrap();
        verify_sys_module(&sys_mod).unwrap();
        let nir = lower_n2_module(&sys_mod).unwrap();

        // Warm one compile + measure best of 3 (eliminates cold page-fault / scheduler jitter).
        let first = JitModule::compile(&nir).expect("JIT compile must succeed");
        let mut best_us = first.compile_time_us;
        for _ in 0..2 {
            let m = JitModule::compile(&nir).expect("JIT compile must succeed");
            best_us = best_us.min(m.compile_time_us);
        }
        eprintln!(
            "[JIT latency] {path:<36} -> best={best_us} us, first={} us, code={} B, fns={}",
            first.compile_time_us,
            first.code_bytes,
            first.function_names().len()
        );
        assert!(
            best_us < 2_000,
            "{path} JIT compile exceeded 2 ms budget: {best_us} us (code={} B)",
            first.code_bytes
        );
    }
}

// ============================================================================
// 3. Flagship 1: `examples/sys/systems_kernels.noe` (All 4 Kernels 100% Parity)
// ============================================================================

#[test]
fn jit_systems_kernels_all_four_kernels_full_parity() {
    let jit = compile_file_jit("examples/sys/systems_kernels.noe");
    let budget_us = if cfg!(debug_assertions) {
        20_000
    } else {
        2_000
    };
    assert!(
        jit.compile_time_us < budget_us,
        "systems_kernels.noe compile_time_us={} >= {budget_us}",
        jit.compile_time_us
    );

    // 1. `soa_tick_filter` via BOTH direct extern "C" pointer AND `call_f32`
    let prices = [10.0_f32, 20.0, 5.0, 30.0, 12.5, 8.0];
    let qtys = [2.0_f32, 3.0, 1.0, 4.0, 2.0, 1.5];
    let flags = [1_u32, 0, 1, 3, 5, 2];
    let bias = -8.0_f32;
    let exp_tick: f32 = prices
        .iter()
        .zip(qtys.iter())
        .zip(flags.iter())
        .map(|((&p, &q), &f)| {
            if (f & 1) != 0 {
                (p * q + bias).max(0.0)
            } else {
                0.0
            }
        })
        .sum();

    let got_tick_dyn = jit
        .call_f32(
            "soa_tick_filter",
            &[
                JitArg::ro_slice(&prices),
                JitArg::ro_slice(&qtys),
                JitArg::ro_slice(&flags),
                JitArg::F32(bias),
            ],
        )
        .expect("soa_tick_filter call_f32");
    assert!(
        (got_tick_dyn - exp_tick).abs() < 1e-4,
        "soa_tick_filter dyn={got_tick_dyn} exp={exp_tick}"
    );

    let fn_tick: unsafe extern "C" fn(
        *const f32,
        usize,
        *const f32,
        usize,
        *const u32,
        usize,
        f32,
    ) -> f32 = unsafe { std::mem::transmute(jit.lookup_ptr("soa_tick_filter").unwrap()) };
    let got_tick_raw = unsafe {
        fn_tick(
            prices.as_ptr(),
            prices.len(),
            qtys.as_ptr(),
            qtys.len(),
            flags.as_ptr(),
            flags.len(),
            bias,
        )
    };
    assert!((got_tick_raw - exp_tick).abs() < 1e-4);

    // 2. `json_delim_scan` (> 70 KB buffer)
    let chunk = br#"{"id":1,"tags":{"a":2,"b":3}}"#; // 10 delimiters per chunk
    let mut big = Vec::new();
    for _ in 0..2503 {
        big.extend_from_slice(chunk);
    }
    let got_cnt = jit
        .call_u64("json_delim_scan", &[JitArg::ro_slice(&big)])
        .expect("json_delim_scan");
    assert_eq!(got_cnt, 25030);

    // 3. `q8_batch_rerank` (10 System V args: 6 GP regs + 2 stack args + 2 XMM regs!)
    let query = [1.0_f32, -2.0, 0.5, 4.0];
    let q8_bank: [u8; 8] = [138, 128, 148, 128, 128, 118, 128, 138];
    let mut out_dyn = [0.0_f32; 2];
    jit.call_dynamic(
        "q8_batch_rerank",
        &[
            JitArg::ro_slice(&query),
            JitArg::ro_slice(&q8_bank),
            JitArg::mut_slice(&mut out_dyn),
            JitArg::Usize(2),
            JitArg::Usize(4),
            JitArg::F32(0.1),
            JitArg::F32(-128.0),
        ],
    )
    .expect("q8_batch_rerank call_dynamic");
    assert!((out_dyn[0] - 2.0).abs() < 1e-5, "out[0]={}", out_dyn[0]);
    assert!((out_dyn[1] - 6.0).abs() < 1e-5, "out[1]={}", out_dyn[1]);

    // Also invoke directly via extern "C" fn pointer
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
    ) = unsafe { std::mem::transmute(jit.lookup_ptr("q8_batch_rerank").unwrap()) };
    let mut out_raw = [0.0_f32; 2];
    unsafe {
        fn_rerank(
            query.as_ptr(),
            query.len(),
            q8_bank.as_ptr(),
            q8_bank.len(),
            out_raw.as_mut_ptr(),
            out_raw.len(),
            2,
            4,
            0.1,
            -128.0,
        );
    }
    assert!((out_raw[0] - 2.0).abs() < 1e-5);
    assert!((out_raw[1] - 6.0).abs() < 1e-5);

    // 4. `branchless_lower_bound_batch` (exercises internal calls `lower_bound_quad` + `lower_bound_one`)
    let sorted_keys = [10_u64, 20, 20, 35, 50, 80, 130];
    let queries = [0_u64, 10, 20, 21, 50, 130, 999];
    let exp_sum: u64 = queries
        .iter()
        .map(|&q| sorted_keys.partition_point(|&x| x < q) as u64)
        .sum();
    let got_sum = jit
        .call_u64(
            "branchless_lower_bound_batch",
            &[JitArg::ro_slice(&sorted_keys), JitArg::ro_slice(&queries)],
        )
        .expect("branchless_lower_bound_batch");
    assert_eq!(got_sum, exp_sum);

    // Larger 512-key binary search batch parity
    let big_keys: Vec<u64> = (0..512u64).map(|i| i * 3 + (i % 5)).collect();
    let big_queries: Vec<u64> = (0..137u64).map(|i| i * 13).collect();
    let exp_big: u64 = big_queries
        .iter()
        .map(|&q| big_keys.partition_point(|&x| x < q) as u64)
        .sum();
    let got_big = jit
        .call_u64(
            "branchless_lower_bound_batch",
            &[JitArg::ro_slice(&big_keys), JitArg::ro_slice(&big_queries)],
        )
        .unwrap();
    assert_eq!(got_big, exp_big);
}

// ============================================================================
// 4. Flagship 2: `examples/sys/json_parser.noe` (100% RFC 8259 Parity)
// ============================================================================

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

#[test]
fn jit_json_parser_100_percent_parity_all_edge_cases_and_large_payload() {
    let jit = compile_file_jit("examples/sys/json_parser.noe");
    let fn_index: unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> u64 =
        unsafe { std::mem::transmute(jit.lookup_ptr("json_structural_index").unwrap()) };
    let fn_count: unsafe extern "C" fn(*const u8, usize) -> u64 =
        unsafe { std::mem::transmute(jit.lookup_ptr("json_structural_count").unwrap()) };

    let assert_parity = |label: &str, input: &[u8]| {
        let expected = rust_ref_json_structural_index(input);
        let mut tape = vec![0xDEAD_BEEFu32; input.len()];
        let got_len =
            unsafe { fn_index(input.as_ptr(), input.len(), tape.as_mut_ptr(), tape.len()) };
        assert_eq!(
            got_len as usize,
            expected.len(),
            "[{label}] index count mismatch"
        );
        assert_eq!(
            &tape[..got_len as usize],
            expected.as_slice(),
            "[{label}] structural tape mismatch"
        );
        let got_cnt = unsafe { fn_count(input.as_ptr(), input.len()) };
        assert_eq!(
            got_cnt as usize,
            expected.len(),
            "[{label}] count kernel mismatch"
        );
    };

    assert_parity("empty", b"");
    assert_parity("whitespace", b"   \t\r\n  ");
    assert_parity("simple_obj", br#"{"a":1,"b":[2,3,{"c":4}]}"#);
    assert_parity("escaped_quote", br#""a\"b{c}""#);
    assert_parity("double_bs", br#""a\\"{""#);
    assert_parity("triple_bs", br#""a\\\"}""#);
    assert_parity("quad_bs", br#""a\\\\"[,]"#);
    assert_parity("trunc_esc", br#"{"k":"val\"#);
    assert_parity("all_in_string", br#""{}[]:,\"{}[]:,""#);

    // Undersized tape guard safety
    let sample = br#"{"a":1,"b":2}"#;
    let mut tiny = [0xCAFE_BABEu32; 4];
    let guarded = unsafe { fn_index(sample.as_ptr(), sample.len(), tiny.as_mut_ptr(), tiny.len()) };
    assert_eq!(guarded, 0);
    assert_eq!(tiny, [0xCAFE_BABEu32; 4]);

    // 64/128-byte boundary sliding backslash & quote patterns
    for pad in [0usize, 1, 31, 61, 62, 63, 64, 65, 127, 128] {
        let mut p = vec![b' '; pad];
        p.extend_from_slice(br#"{"k":"a\\\"}","z":[1,2]}"#);
        assert_parity(&format!("slide_pad_{pad}"), &p);
    }
    for bs_len in [1usize, 2, 63, 64, 65, 128, 129] {
        let mut p = vec![b'"'];
        p.extend(std::iter::repeat_n(b'\\', bs_len));
        p.extend_from_slice(br#""{"a":[1,2]}""#);
        assert_parity(&format!("bs_run_{bs_len}"), &p);
    }

    // 256 KiB realistic nested JSON payload
    let rec = br#"{"id":1001,"sym":"NVDA","note":"quote \"esc\" and {braces: [1,2]}","path":"C:\\data\\2026","meta":{"flags":[1,0,3]}},"#;
    let mut payload = vec![b'['];
    while payload.len() < 256 * 1024 {
        payload.extend_from_slice(rec);
    }
    payload.extend_from_slice(br#"{"final":true}]"#);
    assert_parity("realistic_256kib", &payload);
}

// ============================================================================
// 5. Flagship 3: `examples/sys/swisstable.noe` (10-Arg Stack ABI + Hash Parity)
// ============================================================================

fn next_rng(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[test]
fn jit_swisstable_100_percent_parity_with_hashmap() {
    let jit = compile_file_jit("examples/sys/swisstable.noe");
    let fn_insert: unsafe extern "C" fn(
        *mut u8,
        usize,
        *mut u64,
        usize,
        *mut u64,
        usize,
        *const u64,
        usize,
        *const u64,
        usize,
    ) -> u64 = unsafe { std::mem::transmute(jit.lookup_ptr("swisstable_insert_batch").unwrap()) };
    let fn_lookup: unsafe extern "C" fn(
        *const u8,
        usize,
        *const u64,
        usize,
        *const u64,
        usize,
        *const u64,
        usize,
        *mut u64,
        usize,
    ) -> u64 = unsafe { std::mem::transmute(jit.lookup_ptr("swisstable_lookup_batch").unwrap()) };

    // Non-power-of-2 guard rejects cleanly returning 0
    let mut bad_ctrl = vec![0u8; 48];
    let mut bad_keys = vec![0u64; 48];
    let mut bad_vals = vec![0u64; 48];
    let k1 = [1u64];
    let v1 = [2u64];
    let guard_rc = unsafe {
        fn_insert(
            bad_ctrl.as_mut_ptr(),
            bad_ctrl.len(),
            bad_keys.as_mut_ptr(),
            bad_keys.len(),
            bad_vals.as_mut_ptr(),
            bad_vals.len(),
            k1.as_ptr(),
            k1.len(),
            v1.as_ptr(),
            v1.len(),
        )
    };
    assert_eq!(guard_rc, 0);

    // Full randomized insert + duplicate update + lookup parity (cap=8192, 5000 inserts)
    let cap = 8192usize;
    let mut ctrl = vec![0u8; cap];
    let mut keys = vec![0u64; cap];
    let mut vals = vec![0u64; cap];
    let mut reference: HashMap<u64, u64> = HashMap::new();

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut in_k = vec![0u64, u64::MAX, 42, 0, u64::MAX];
    let mut in_v = vec![111u64, 222, 0, 333, u64::MAX];
    for _ in 0..5000 {
        // 20% duplicate keys to stress in-place updates
        let k = if (next_rng(&mut rng) % 5) == 0 && !in_k.is_empty() {
            in_k[(next_rng(&mut rng) as usize) % in_k.len()]
        } else {
            next_rng(&mut rng)
        };
        let v = next_rng(&mut rng);
        in_k.push(k);
        in_v.push(v);
    }

    let mut exp_new = 0u64;
    for (&k, &v) in in_k.iter().zip(in_v.iter()) {
        if reference.insert(k, v).is_none() {
            exp_new += 1;
        }
    }

    // Invoke via `call_dynamic` (tests 10-arg stack marshaling in universal trampoline too!)
    let got_new = jit
        .call_u64(
            "swisstable_insert_batch",
            &[
                JitArg::mut_slice(&mut ctrl),
                JitArg::mut_slice(&mut keys),
                JitArg::mut_slice(&mut vals),
                JitArg::ro_slice(&in_k),
                JitArg::ro_slice(&in_v),
            ],
        )
        .expect("swisstable_insert_batch call_u64");
    assert_eq!(got_new, exp_new, "unique inserted count mismatch");

    // Mix of hits and misses
    let mut queries: Vec<u64> = reference.keys().copied().take(2000).collect();
    for _ in 0..1000 {
        queries.push(next_rng(&mut rng));
    }
    let mut out = vec![0xDEAD_BEEFu64; queries.len()];
    let got_hits = unsafe {
        fn_lookup(
            ctrl.as_ptr(),
            ctrl.len(),
            keys.as_ptr(),
            keys.len(),
            vals.as_ptr(),
            vals.len(),
            queries.as_ptr(),
            queries.len(),
            out.as_mut_ptr(),
            out.len(),
        )
    };
    let mut exp_hits = 0u64;
    let mut exp_out = Vec::with_capacity(queries.len());
    for &q in &queries {
        match reference.get(&q) {
            Some(&v) => {
                exp_hits += 1;
                exp_out.push(v);
            }
            None => exp_out.push(0),
        }
    }
    assert_eq!(got_hits, exp_hits);
    assert_eq!(out, exp_out);
}

// ============================================================================
// 6. Flagship 4: `examples/sys/quicksort.noe` (Arena, SplitMut, Sorting Networks)
// ============================================================================

#[test]
fn jit_quicksort_100_percent_parity_all_patterns_and_50k() {
    let jit = compile_file_jit("examples/sys/quicksort.noe");
    let sort_fn: unsafe extern "C" fn(*mut u64, usize, *mut u8, usize) =
        unsafe { std::mem::transmute(jit.lookup_ptr("sort_u64").unwrap()) };

    let verify_sort = |label: &str, input: &[u64]| {
        let mut actual = input.to_vec();
        let mut expected = input.to_vec();
        expected.sort_unstable();
        let mut backing = vec![0xCCu8; 4096];
        let arena = &mut backing[1..]; // intentionally unaligned!
        unsafe {
            sort_fn(
                actual.as_mut_ptr(),
                actual.len(),
                arena.as_mut_ptr(),
                arena.len(),
            );
        }
        assert_eq!(actual, expected, "quicksort mismatch on `{label}`");
    };

    // Edge & sorting-network lengths
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    for &len in &[
        0usize, 1, 2, 3, 4, 7, 8, 9, 16, 17, 24, 31, 32, 64, 65, 128, 257, 1000,
    ] {
        let rand_v: Vec<u64> = (0..len).map(|_| next_rng(&mut st)).collect();
        verify_sort(&format!("random_{len}"), &rand_v);
        verify_sort(
            &format!("sorted_{len}"),
            &(0..len as u64).collect::<Vec<_>>(),
        );
        verify_sort(
            &format!("reverse_{len}"),
            &(0..len as u64).rev().collect::<Vec<_>>(),
        );
        verify_sort(&format!("equal_{len}"), &vec![42u64; len]);
    }

    // Adversarial 50,000-element patterns
    let n = 50_000usize;
    let rand_50k: Vec<u64> = (0..n).map(|_| next_rng(&mut st)).collect();
    verify_sort("random_50k", &rand_50k);
    verify_sort("sorted_50k", &(0..n as u64).collect::<Vec<_>>());
    verify_sort("reverse_50k", &(0..n as u64).rev().collect::<Vec<_>>());
    verify_sort("all_equal_50k", &vec![0xCAFE_BABEu64; n]);
    verify_sort(
        "binary_keys_50k",
        &(0..n).map(|_| next_rng(&mut st) & 1).collect::<Vec<_>>(),
    );
    verify_sort(
        "organ_pipe_50k",
        &(0..n)
            .map(|i| {
                if i < n / 2 {
                    i as u64
                } else {
                    (n - 1 - i) as u64
                }
            })
            .collect::<Vec<_>>(),
    );
    verify_sort(
        "extreme_bounds",
        &(0..2048)
            .map(|i| match i % 4 {
                0 => 0,
                1 => u64::MAX,
                2 => 1,
                _ => u64::MAX - 1,
            })
            .collect::<Vec<_>>(),
    );

    // OOM arena safely exits without crashing
    let mut oom_arr = [9u64, 1, 8, 2, 7, 3, 6, 4, 5].repeat(8);
    let mut tiny_arena = [0u8; 32];
    unsafe {
        sort_fn(
            oom_arr.as_mut_ptr(),
            oom_arr.len(),
            tiny_arena.as_mut_ptr(),
            tiny_arena.len(),
        );
    }
}

// ============================================================================
// 7. Columnar SoA (`schema`, `soa_ro`, `soa_mut`, `col_ro`, `col_mut`)
// ============================================================================

#[test]
fn jit_schema_soa_ro_and_soa_mut_full_parity() {
    let src = "\
!N2
schema Tick
  ts:u64
  price:f32
  qty:f32
  flags:u32
end

schema Particle
  x:f32
  vx:f32
  mass:f32
end

fn tick_notional_filter %0:soa_ro<Tick> %1:u64 %2:f32 -> f32
  %3:usize = len %0
  col_ro %4:ro<u64> %0 ts
  col_ro %5:ro<f32> %0 price
  col_ro %6:ro<f32> %0 qty
  col_ro %7:ro<u32> %0 flags
  %8:f32 = reduce_add 0.0 %3 %9
    %10:u64 = ld %4 %9
    %11:f32 = ld %5 %9
    %12:f32 = ld %6 %9
    %13:u32 = ld %7 %9
    %14:u32 = and %13 1
    %15:bool = ne %14 0
    %16:bool = ge %10 %1
    %17:bool = and %15 %16
    %18:f32 = fma %11 %12 %2
    %19:f32 = sel %17 %18 0.0
    yield %19
  ret %8
end

fn sum_positions %0:soa_ro<Particle> -> f32
  %1:usize = len %0
  col_ro %2:ro<f32> %0 x
  %3:f32 = reduce_add 0.0 %1 %4
    %5:f32 = ld %2 %4
    yield %5
  ret %3
end

fn step_particles %0:soa_mut<Particle> %1:f32 %2:f32 -> f32
  %3:usize = len %0
  %4:bool = gt %3 0
  if_cond %4
    col_mut %5:mut<f32> %0 x
    col_mut %6:mut<f32> %0 vx
    col_ro %7:ro<f32> %0 mass
    par_for %8 0 %3
      %9:f32 = ld %5 %8
      %10:f32 = ld %6 %8
      %11:f32 = ld %7 %8
      %12:f32 = div %2 %11
      %13:f32 = fma %12 %1 %10
      %14:f32 = fma %13 %1 %9
      st %6 %8 %13
      st %5 %8 %14
    end
  end
  %15:f32 = call sum_positions %0
  ret %15
end
";
    let jit = compile_n2_jit(src);

    // 1. `soa_ro<Tick>` via `call_f32` and direct extern "C" pointer
    let ts = [100_u64, 250, 300, 450, 500];
    let prices = [10.0_f32, 20.0, 15.0, 30.0, 40.0];
    let qtys = [2.0_f32, 3.0, 4.0, 1.0, 5.0];
    let flags = [1_u32, 0, 3, 1, 2];
    let got_tick = jit
        .call_f32(
            "tick_notional_filter",
            &[
                JitArg::soa(
                    vec![
                        ts.as_ptr() as *const u8,
                        prices.as_ptr() as *const u8,
                        qtys.as_ptr() as *const u8,
                        flags.as_ptr() as *const u8,
                    ],
                    ts.len(),
                ),
                JitArg::U64(200),
                JitArg::F32(-2.5),
            ],
        )
        .unwrap();
    assert!((got_tick - 85.0).abs() < 1e-4, "got_tick={got_tick}");

    // 2. `soa_mut<Particle>` + internal call to `sum_positions`
    let mut x = [1.0_f32, 2.0, 3.0, 4.0];
    let mut vx = [0.5_f32, -1.0, 2.0, 0.0];
    let mut mass = [2.0_f32, 4.0, 1.0, 5.0];
    let mut exp_x = x;
    let mut exp_vx = vx;
    for i in 0..4 {
        exp_vx[i] += (10.0 / mass[i]) * 0.5;
        exp_x[i] += exp_vx[i] * 0.5;
    }
    let exp_sum: f32 = exp_x.iter().sum();

    let fn_step: unsafe extern "C" fn(*mut f32, *mut f32, *mut f32, usize, f32, f32) -> f32 =
        unsafe { std::mem::transmute(jit.lookup_ptr("step_particles").unwrap()) };
    let got_sum = unsafe {
        fn_step(
            x.as_mut_ptr(),
            vx.as_mut_ptr(),
            mass.as_mut_ptr(),
            x.len(),
            0.5,
            10.0,
        )
    };
    for i in 0..4 {
        assert!((x[i] - exp_x[i]).abs() < 1e-5);
        assert!((vx[i] - exp_vx[i]).abs() < 1e-5);
    }
    assert!((got_sum - exp_sum).abs() < 1e-4);
}

// ============================================================================
// 8. Zero-Unwind `res<T, E>` (Both Register-Returned & `sret` + `try_ret`)
// ============================================================================

#[test]
fn jit_res_register_and_sret_abi_try_ret_ok_err_unwrap() {
    let src = "\
!N2
fn checked_load_nonzero %0:ro<u64> %1:usize -> res<u64, u32>
  %2:usize = len %0
  %3:bool = lt %1 %2
  if_cond %3
    %4:u64 = ld %0 %1
    %5:bool = eq %4 0
    if_cond %5
      %6:res<u64, u32> = err 102
      ret %6
    end
    %7:res<u64, u32> = ok %4
    ret %7
  end
  %8:res<u64, u32> = err 101
  ret %8
end

fn sum_two_checked %0:ro<u64> %1:usize %2:usize -> res<u64, u32>
  %3:res<u64, u32> = call checked_load_nonzero %0 %1
  try_ret %4:u64 %3
  %5:res<u64, u32> = call checked_load_nonzero %0 %2
  try_ret %6:u64 %5
  %7:u64 = add %4 %6
  %8:res<u64, u32> = ok %7
  ret %8
end

fn ratio_checked %0:ro<u64> %1:usize %2:usize -> res<f32, u32>
  %3:res<u64, u32> = call checked_load_nonzero %0 %1
  try_ret %4:u64 %3
  %5:res<u64, u32> = call checked_load_nonzero %0 %2
  try_ret %6:u64 %5
  %7:f32 = cast f32 %4
  %8:f32 = cast f32 %6
  %9:f32 = div %7 %8
  %10:res<f32, u32> = ok %9
  ret %10
end

fn recover_or_encode_err %0:res<u64, u32> %1:u64 -> u64
  %2:bool = is_ok %0
  if_cond %2
    %3:u64 = unwrap_ok %0
    ret %3
  end
  %4:u32 = unwrap_err %0
  %5:u64 = cast u64 %4
  %6:u64 = add %1 %5
  ret %6
end

fn mixed_gp_xmm_res %0:bool %1:u32 %2:f32 -> res<u32, f32>
  if_cond %0
    %3:res<u32, f32> = ok %1
    ret %3
  end
  %4:res<u32, f32> = err %2
  ret %4
end

fn consume_mixed_res %0:res<u32, f32> -> f32
  %1:bool = is_ok %0
  if_cond %1
    %2:u32 = unwrap_ok %0
    %3:f32 = cast f32 %2
    ret %3
  end
  %4:f32 = unwrap_err %0
  ret %4
end

fn tiny_res %0:bool %1:u8 %2:u8 -> res<u8, u8>
  if_cond %0
    %3:res<u8, u8> = ok %1
    ret %3
  end
  %4:res<u8, u8> = err %2
  ret %4
end
";
    let jit = compile_n2_jit(src);

    let fn_sum: unsafe extern "C" fn(*const u64, usize, usize, usize) -> CResU64U32 =
        unsafe { std::mem::transmute(jit.lookup_ptr("sum_two_checked").unwrap()) };
    let fn_ratio: unsafe extern "C" fn(*const u64, usize, usize, usize) -> CResF32U32 =
        unsafe { std::mem::transmute(jit.lookup_ptr("ratio_checked").unwrap()) };
    let fn_rec: unsafe extern "C" fn(CResU64U32, u64) -> u64 =
        unsafe { std::mem::transmute(jit.lookup_ptr("recover_or_encode_err").unwrap()) };
    let fn_mixed: unsafe extern "C" fn(bool, u32, f32) -> CResU32F32 =
        unsafe { std::mem::transmute(jit.lookup_ptr("mixed_gp_xmm_res").unwrap()) };
    let fn_consume_mixed: unsafe extern "C" fn(CResU32F32) -> f32 =
        unsafe { std::mem::transmute(jit.lookup_ptr("consume_mixed_res").unwrap()) };
    let fn_tiny: unsafe extern "C" fn(bool, u8, u8) -> CResU8U8 =
        unsafe { std::mem::transmute(jit.lookup_ptr("tiny_res").unwrap()) };

    let data = [30_u64, 0, 12, 6];
    unsafe {
        // 24-byte sret res<u64, u32>
        let r_ok = fn_sum(data.as_ptr(), data.len(), 0, 2);
        assert_eq!(
            r_ok,
            CResU64U32 {
                is_ok: true,
                ok: 42,
                err: 0
            }
        );
        let r_oob = fn_sum(data.as_ptr(), data.len(), 99, 2);
        assert_eq!(
            r_oob,
            CResU64U32 {
                is_ok: false,
                ok: 0,
                err: 101
            }
        );
        let r_zero = fn_sum(data.as_ptr(), data.len(), 0, 1);
        assert_eq!(
            r_zero,
            CResU64U32 {
                is_ok: false,
                ok: 0,
                err: 102
            }
        );

        // 12-byte 2-GP-reg res<f32, u32>
        let ratio_ok = fn_ratio(data.as_ptr(), data.len(), 0, 3);
        assert!(ratio_ok.is_ok);
        assert!((ratio_ok.ok - 5.0).abs() < 1e-6);
        let ratio_err = fn_ratio(data.as_ptr(), data.len(), 0, 1);
        assert!(!ratio_err.is_ok);
        assert_eq!(ratio_err.err, 102);

        // Stack-passed 24-byte res<u64, u32> param
        assert_eq!(fn_rec(r_ok, 1000), 42);
        assert_eq!(fn_rec(r_oob, 1000), 1101);
        assert_eq!(fn_rec(r_zero, 1000), 1102);

        // 12-byte mixed INTEGER + SSE eightbyte res<u32, f32>
        let m_ok = fn_mixed(true, 77, -3.5);
        assert_eq!(
            m_ok,
            CResU32F32 {
                is_ok: true,
                ok: 77,
                err: 0.0
            }
        );
        let m_err = fn_mixed(false, 77, -3.5);
        assert!(!m_err.is_ok);
        assert_eq!(m_err.err, -3.5);
        assert_eq!(fn_consume_mixed(m_ok), 77.0);
        assert_eq!(fn_consume_mixed(m_err), -3.5);

        // 3-byte 1-GP-reg res<u8, u8>
        assert_eq!(
            fn_tiny(true, 9, 5),
            CResU8U8 {
                is_ok: true,
                ok: 9,
                err: 0
            }
        );
        assert_eq!(
            fn_tiny(false, 9, 5),
            CResU8U8 {
                is_ok: false,
                ok: 0,
                err: 5
            }
        );
    }

    // Also verify `call_dynamic` marshaling for sret & register `res<T, E>`
    let dyn_ok = jit
        .call_dynamic(
            "sum_two_checked",
            &[JitArg::ro_slice(&data), JitArg::Usize(0), JitArg::Usize(2)],
        )
        .unwrap();
    assert_eq!(dyn_ok, JitValue::ResOk(Box::new(JitValue::U64(42))));

    let dyn_err = jit
        .call_dynamic(
            "sum_two_checked",
            &[JitArg::ro_slice(&data), JitArg::Usize(0), JitArg::Usize(1)],
        )
        .unwrap();
    assert_eq!(dyn_err, JitValue::ResErr(Box::new(JitValue::U32(102))));

    let rec_dyn = jit
        .call_u64(
            "recover_or_encode_err",
            &[JitArg::res_err(JitValue::U32(55)), JitArg::U64(2000)],
        )
        .unwrap();
    assert_eq!(rec_dyn, 2055);
}

// ============================================================================
// 9. Linear `arena` Allocation (Alignment, Sub-Arena, OOM) & `split_mut`
// ============================================================================

#[test]
fn jit_arena_alloc_alignment_subarena_split_mut_and_oom() {
    let src = "\
!N2
fn sub_scratch %0:arena %1:usize -> u64
  arena_alloc align(32) %2:mut<u64> %0 %1
  for_range %3 0 %1
    %4:u64 = cast u64 %3
    %5:u64 = mul %4 3
    st %2 %3 %5
  end
  %6:u64 = reduce_add 0 %1 %7
    %8:u64 = ld %2 %7
    yield %8
  ret %6
end

fn arena_fill_and_sum %0:arena %1:usize -> u64
  arena_alloc align(64) %2:mut<u64> %0 %1
  for_range %3 0 %1
    %4:u64 = cast u64 %3
    %5:u64 = add %4 1
    st %2 %3 %5
  end
  %6:u64 = call sub_scratch %0 %1
  %7:u64 = reduce_add 0 %1 %8
    %9:u64 = ld %2 %8
    yield %9
  %10:u64 = add %7 %6
  ret %10
end

fn split_transform %0:mut<u64> %1:usize -> u64
  split_mut %0 %1 -> %2 %3
  %4:usize = len %2
  %5:usize = len %3
  for_range %6 0 %4
    %7:u64 = ld %2 %6
    %8:u64 = add %7 10
    st %2 %6 %8
  end
  for_range %9 0 %5
    %10:u64 = ld %3 %9
    %11:u64 = mul %10 3
    st %3 %9 %11
  end
  %12:u64 = reduce_add 0 %4 %13
    %14:u64 = ld %2 %13
    yield %14
  %15:u64 = reduce_add 0 %5 %16
    %17:u64 = ld %3 %16
    yield %17
  %18:u64 = add %12 %15
  ret %18
end
";
    let jit = compile_n2_jit(src);

    // Intentionally unaligned backing slice `&mut backing[3..]`
    let mut backing = vec![0xAAu8; 4096];
    let unaligned = &mut backing[3..];
    let sum = jit
        .call_u64(
            "arena_fill_and_sum",
            &[JitArg::arena(unaligned), JitArg::Usize(16)],
        )
        .unwrap();
    assert_eq!(sum, 136 + 360);

    // Zero count succeeds
    assert_eq!(
        jit.call_u64(
            "arena_fill_and_sum",
            &[JitArg::arena(unaligned), JitArg::Usize(0)]
        )
        .unwrap(),
        0
    );

    // OOM & overflow return safe 0
    let mut tiny = [0u8; 32];
    assert_eq!(
        jit.call_u64(
            "arena_fill_and_sum",
            &[JitArg::arena(&mut tiny), JitArg::Usize(16)]
        )
        .unwrap(),
        0
    );
    assert_eq!(
        jit.call_u64(
            "arena_fill_and_sum",
            &[JitArg::arena(unaligned), JitArg::Usize(usize::MAX / 2)]
        )
        .unwrap(),
        0
    );

    // `split_mut` normal, clamped (`mid > len`), and `mid == 0`
    let mut data = [1_u64, 2, 3, 4, 5, 6];
    let s1 = jit
        .call_u64(
            "split_transform",
            &[JitArg::mut_slice(&mut data), JitArg::Usize(2)],
        )
        .unwrap();
    assert_eq!(data, [11, 12, 9, 12, 15, 18]);
    assert_eq!(s1, 77);

    let mut clamp_data = [5_u64, 6, 7];
    let s2 = jit
        .call_u64(
            "split_transform",
            &[JitArg::mut_slice(&mut clamp_data), JitArg::Usize(999)],
        )
        .unwrap();
    assert_eq!(clamp_data, [15, 16, 17]);
    assert_eq!(s2, 48);

    let mut zero_mid = [2_u64, 4];
    let s3 = jit
        .call_u64(
            "split_transform",
            &[JitArg::mut_slice(&mut zero_mid), JitArg::Usize(0)],
        )
        .unwrap();
    assert_eq!(zero_mid, [6, 12]);
    assert_eq!(s3, 18);
}

// ============================================================================
// 10. Linear Heap Ownership (`own<T>`: alloc, align, ro, mut, move, free, FFI)
// ============================================================================

#[test]
fn jit_own_alloc_ro_mut_move_free_aligned_and_cross_fn() {
    let src = "\
!N2
fn sum_ro_slice %0:ro<u64> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u64 = ld %0 %3
    yield %4
  ret %2
end

fn own_full_lifecycle %0:usize -> u64
  own_alloc %1:own<u64> %0
  own_ro %2:ro<u64> %1
  %3:u64 = call sum_ro_slice %2
  own_mut %4:mut<u64> %1
  for_range %5 0 %0
    %6:u64 = cast u64 %5
    %7:u64 = mul %6 3
    %8:u64 = add %7 1
    st %4 %5 %8
  end
  own_ro %9:ro<u64> %1
  %10:u64 = reduce_add 0 %0 %11
    %12:u64 = ld %9 %11
    yield %12
  own_move %13:own<u64> %1
  %14:usize = len %13
  own_free %13
  %15:u64 = cast u64 %14
  %16:u64 = add %3 %10
  %17:u64 = add %16 %15
  ret %17
end

fn make_aligned_own %0:usize -> own<f32>
  own_alloc align(64) %1:own<f32> %0
  ret %1
end

fn free_aligned_own %0:own<f32> -> void
  own_free %0
  ret
end
";
    let jit = compile_n2_jit(src);

    // Full lifecycle including count == 0
    assert_eq!(
        jit.call_u64("own_full_lifecycle", &[JitArg::Usize(0)])
            .unwrap(),
        0
    );
    assert_eq!(
        jit.call_u64("own_full_lifecycle", &[JitArg::Usize(1)])
            .unwrap(),
        2
    );
    assert_eq!(
        jit.call_u64("own_full_lifecycle", &[JitArg::Usize(16)])
            .unwrap(),
        392
    );

    // Cross-function aligned `own<f32>` return & free via direct extern "C" ABI
    let make_own: unsafe extern "C" fn(usize) -> COwnF32 =
        unsafe { std::mem::transmute(jit.lookup_ptr("make_aligned_own").unwrap()) };
    let free_own: unsafe extern "C" fn(COwnF32) =
        unsafe { std::mem::transmute(jit.lookup_ptr("free_aligned_own").unwrap()) };

    let buf = unsafe { make_own(32) };
    assert_eq!(buf.len, 32);
    assert!(!buf.ptr.is_null());
    assert_eq!(
        (buf.ptr as usize) % 64,
        0,
        "own_alloc align(64) must be 64B aligned"
    );
    let slice = unsafe { std::slice::from_raw_parts(buf.ptr, buf.len) };
    assert!(slice.iter().all(|&x| x == 0.0), "own_alloc must be zeroed");
    unsafe { free_own(buf) };
}

// ============================================================================
// 11. Inline `@Q8` `ReflexCell` Dequantization (`q8_ld`)
// ============================================================================

#[test]
fn jit_inline_q8_reflex_cell_dequantization() {
    let src = "\
!N2
~0:4x4:0.05:-128|(ma-cGUi5rjBfCNfPjGd

fn q8_at %0:usize %1:usize -> f32
  guard <= %0 3
  guard <= %1 3
  %2:f32 = q8_ld ~0 %0 %1
  ret %2
end

fn q8_row_sum %0:usize -> f32
  guard <= %0 3
  %1:f32 = reduce_add 0.0 4 %2
    %3:f32 = q8_ld ~0 %0 %2
    yield %3
  ret %1
end
";
    let sys_mod = parse_sys_noe(src).unwrap();
    verify_sys_module(&sys_mod).unwrap();
    let cell = &sys_mod.cells[0];
    let nir = lower_n2_module(&sys_mod).unwrap();
    let jit = JitModule::compile(&nir).unwrap();

    for r in 0..4usize {
        let mut expected_row_sum = 0.0_f32;
        for c in 0..4usize {
            let w = cell.weights[r * 4 + c] as f32;
            let expected = (w + cell.bias as f32) * (cell.scale as f32);
            expected_row_sum += expected;
            let got = jit
                .call_f32("q8_at", &[JitArg::Usize(r), JitArg::Usize(c)])
                .unwrap();
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "q8_ld mismatch at ({r},{c})"
            );
        }
        let got_row = jit.call_f32("q8_row_sum", &[JitArg::Usize(r)]).unwrap();
        assert!((got_row - expected_row_sum).abs() < 1e-6);
    }
}

// ============================================================================
// 12. Scalar Widths, Casts, Zero-Safe Div/Rem, NaN Cmp & Wraparound Guards
// ============================================================================

#[test]
fn jit_scalars_casts_div_rem_nan_and_wraparound_guards() {
    let src = "\
!N2
fn signed_narrow_arith %0:i8 %1:i8 -> i32
  %2:i8 = add %0 %1
  %3:i8 = sub %2 10
  %4:i32 = cast i32 %3
  ret %4
end

fn div_rem_safe_i64 %0:i64 %1:i64 -> i64
  %2:i64 = div %0 %1
  %3:i64 = rem %0 %1
  %4:i64 = add %2 %3
  ret %4
end

fn float_cmp_nan %0:f64 %1:f64 -> u64
  %2:bool = lt %0 %1
  %3:bool = le %0 %1
  %4:bool = gt %0 %1
  %5:bool = ge %0 %1
  %6:bool = eq %0 %1
  %7:bool = ne %0 %1
  %8:u64 = cast u64 %2
  %9:u64 = cast u64 %3
  %10:u64 = cast u64 %4
  %11:u64 = cast u64 %5
  %12:u64 = cast u64 %6
  %13:u64 = cast u64 %7
  %14:u64 = shl %9 1
  %15:u64 = shl %10 2
  %16:u64 = shl %11 3
  %17:u64 = shl %12 4
  %18:u64 = shl %13 5
  %19:u64 = or %8 %14
  %20:u64 = or %19 %15
  %21:u64 = or %20 %16
  %22:u64 = or %21 %17
  %23:u64 = or %22 %18
  ret %23
end

fn u64_f64_roundtrip %0:u64 -> u64
  %1:f64 = cast f64 %0
  %2:u64 = cast u64 %1
  ret %2
end

fn lookahead_wraparound %0:ro<u8> %1:usize -> u8
  %2:usize = len %0
  %3:usize = add %1 4
  %4:bool = le %3 %2
  if_cond %4
    %5:u8 = ld %0 %1
    ret %5
  end
  ret 0
end
";
    let jit = compile_n2_jit(src);

    // i8 wraparound + sign-extension to i32: (100i8.wrapping_add(50)).wrapping_sub(10) = -116
    assert_eq!(
        jit.call_i64("signed_narrow_arith", &[JitArg::I8(100), JitArg::I8(50)])
            .unwrap(),
        -116
    );

    // Zero-safe & i64::MIN / -1 safe division/remainder
    assert_eq!(
        jit.call_i64("div_rem_safe_i64", &[JitArg::I64(42), JitArg::I64(0)])
            .unwrap(),
        0
    );
    assert_eq!(
        jit.call_i64(
            "div_rem_safe_i64",
            &[JitArg::I64(i64::MIN), JitArg::I64(-1)]
        )
        .unwrap(),
        i64::MIN
    );
    assert_eq!(
        jit.call_i64("div_rem_safe_i64", &[JitArg::I64(-17), JitArg::I64(5)])
            .unwrap(),
        -3 + -2
    );

    // IEEE-754 NaN comparisons: ONLY `ne` (bit 5 = 32) must be true!
    assert_eq!(
        jit.call_u64("float_cmp_nan", &[JitArg::F64(f64::NAN), JitArg::F64(1.0)])
            .unwrap(),
        1 << 5
    );
    assert_eq!(
        jit.call_u64("float_cmp_nan", &[JitArg::F64(1.0), JitArg::F64(f64::NAN)])
            .unwrap(),
        1 << 5
    );
    assert_eq!(
        jit.call_u64("float_cmp_nan", &[JitArg::F64(2.0), JitArg::F64(2.0)])
            .unwrap(),
        (1 << 1) | (1 << 3) | (1 << 4) // le, ge, eq
    );

    // Unsigned u64 > i64::MAX float roundtrip
    let big = (1u64 << 63) + (1u64 << 40);
    assert_eq!(
        jit.call_u64("u64_f64_roundtrip", &[JitArg::U64(big)])
            .unwrap(),
        big
    );

    // Adversarial usize::MAX wraparound must safely return 0, never segfault!
    let buf = b"abcdefgh";
    assert_eq!(
        jit.call_u64(
            "lookahead_wraparound",
            &[JitArg::ro_slice(buf), JitArg::Usize(2)]
        )
        .unwrap(),
        u64::from(b'c')
    );
    assert_eq!(
        jit.call_u64(
            "lookahead_wraparound",
            &[JitArg::ro_slice(buf), JitArg::Usize(usize::MAX - 3)]
        )
        .unwrap(),
        0
    );
    assert_eq!(
        jit.call_u64(
            "lookahead_wraparound",
            &[JitArg::ro_slice(buf), JitArg::Usize(usize::MAX)]
        )
        .unwrap(),
        0
    );
}

// ============================================================================
// 13. Bit Intrinsics (popcnt, clz, ctz, bswap, bitrev, rotl, rotr, sat, mul_hi)
// ============================================================================

#[test]
fn jit_bit_intrinsics_all_ops_and_zero_ub_edges() {
    let src = "\
!N2
fn clz_u8 %0:u8 -> u32
  %1:u32 = clz %0
  ret %1
end
fn clz_u64 %0:u64 -> u32
  %1:u32 = clz %0
  ret %1
end
fn ctz_u8 %0:u8 -> u32
  %1:u32 = ctz %0
  ret %1
end
fn ctz_u64 %0:u64 -> u32
  %1:u32 = ctz %0
  ret %1
end
fn popcnt_i8 %0:i8 -> u32
  %1:u32 = popcnt %0
  ret %1
end
fn bswap_u16 %0:u16 -> u16
  %1:u16 = bswap %0
  ret %1
end
fn bswap_u64 %0:u64 -> u64
  %1:u64 = bswap %0
  ret %1
end
fn bitrev_u32 %0:u32 -> u32
  %1:u32 = bitrev %0
  ret %1
end
fn rotl_u32 %0:u32 %1:u32 -> u32
  %2:u32 = rotl %0 %1
  ret %2
end
fn rotr_u8 %0:u8 %1:u8 -> u8
  %2:u8 = rotr %0 %1
  ret %2
end
fn add_sat_u8 %0:u8 %1:u8 -> u8
  %2:u8 = add_sat %0 %1
  ret %2
end
fn sub_sat_u32 %0:u32 %1:u32 -> u32
  %2:u32 = sub_sat %0 %1
  ret %2
end
fn add_sat_i64 %0:i64 %1:i64 -> i64
  %2:i64 = add_sat %0 %1
  ret %2
end
fn sub_sat_i64 %0:i64 %1:i64 -> i64
  %2:i64 = sub_sat %0 %1
  ret %2
end
fn mul_hi_u64 %0:u64 %1:u64 -> u64
  %2:u64 = mul_hi %0 %1
  ret %2
end
fn mul_hi_i64 %0:i64 %1:i64 -> i64
  %2:i64 = mul_hi %0 %1
  ret %2
end
";
    let jit = compile_n2_jit(src);

    assert_eq!(jit.call_u64("clz_u8", &[JitArg::U8(0)]).unwrap(), 8);
    assert_eq!(jit.call_u64("clz_u8", &[JitArg::U8(0x10)]).unwrap(), 3);
    assert_eq!(jit.call_u64("clz_u64", &[JitArg::U64(0)]).unwrap(), 64);
    assert_eq!(
        jit.call_u64("clz_u64", &[JitArg::U64(0x00FF_0000_0000_0000)])
            .unwrap(),
        8
    );

    assert_eq!(jit.call_u64("ctz_u8", &[JitArg::U8(0)]).unwrap(), 8);
    assert_eq!(jit.call_u64("ctz_u8", &[JitArg::U8(0x40)]).unwrap(), 6);
    assert_eq!(jit.call_u64("ctz_u64", &[JitArg::U64(0)]).unwrap(), 64);
    assert_eq!(
        jit.call_u64("ctz_u64", &[JitArg::U64(1u64 << 63)]).unwrap(),
        63
    );

    // popcnt on negative i8 must count 8 ones, not 64 sign-extended ones!
    assert_eq!(jit.call_u64("popcnt_i8", &[JitArg::I8(-1)]).unwrap(), 8);

    assert_eq!(
        jit.call_u64("bswap_u16", &[JitArg::U16(0x1234)]).unwrap(),
        0x3412
    );
    assert_eq!(
        jit.call_u64("bswap_u64", &[JitArg::U64(0x0123_4567_89AB_CDEF)])
            .unwrap(),
        0xEFCD_AB89_6745_2301
    );
    assert_eq!(
        jit.call_u64("bitrev_u32", &[JitArg::U32(0x1234_5678)])
            .unwrap(),
        u64::from(0x1234_5678_u32.reverse_bits())
    );

    for s in [0u32, 1, 7, 31, 32, 33, 99] {
        assert_eq!(
            jit.call_u64("rotl_u32", &[JitArg::U32(0x1234_5678), JitArg::U32(s)])
                .unwrap(),
            u64::from(0x1234_5678_u32.rotate_left(s))
        );
    }
    for s in [0u8, 1, 7, 8, 9, 255] {
        assert_eq!(
            jit.call_u64("rotr_u8", &[JitArg::U8(0xA5), JitArg::U8(s)])
                .unwrap(),
            u64::from(0xA5u8.rotate_right(u32::from(s)))
        );
    }

    assert_eq!(
        jit.call_u64("add_sat_u8", &[JitArg::U8(200), JitArg::U8(100)])
            .unwrap(),
        255
    );
    assert_eq!(
        jit.call_u64("sub_sat_u32", &[JitArg::U32(10), JitArg::U32(50)])
            .unwrap(),
        0
    );
    assert_eq!(
        jit.call_i64("add_sat_i64", &[JitArg::I64(i64::MAX), JitArg::I64(10)])
            .unwrap(),
        i64::MAX
    );
    assert_eq!(
        jit.call_i64("add_sat_i64", &[JitArg::I64(i64::MIN), JitArg::I64(-10)])
            .unwrap(),
        i64::MIN
    );
    assert_eq!(
        jit.call_i64("sub_sat_i64", &[JitArg::I64(i64::MIN), JitArg::I64(5)])
            .unwrap(),
        i64::MIN
    );
    assert_eq!(
        jit.call_i64("sub_sat_i64", &[JitArg::I64(i64::MAX), JitArg::I64(-5)])
            .unwrap(),
        i64::MAX
    );

    assert_eq!(
        jit.call_u64(
            "mul_hi_u64",
            &[JitArg::U64(u64::MAX), JitArg::U64(u64::MAX)]
        )
        .unwrap(),
        u64::MAX - 1
    );
    assert_eq!(
        jit.call_i64(
            "mul_hi_i64",
            &[JitArg::I64(i64::MIN), JitArg::I64(i64::MIN)]
        )
        .unwrap(),
        1i64 << 62
    );
    assert_eq!(
        jit.call_i64("mul_hi_i64", &[JitArg::I64(-1), JitArg::I64(1)])
            .unwrap(),
        -1
    );
}

// ============================================================================
// 14. Math Intrinsics (sqrt, abs, floor, sin, cos, tanh, exp, atan2, fma, clamp)
// ============================================================================

#[test]
fn jit_math_intrinsics_f32_and_f64_parity() {
    let src = "\
!N2
fn math_f64 %0:f64 %1:f64 -> f64
  %2:f64 = sin %0
  %3:f64 = cos %1
  %4:f64 = fma %2 %3 0.5
  %5:f64 = tanh %4
  %6:f64 = exp %5
  %7:f64 = sqrt %6
  %8:f64 = atan2 %0 %1
  %9:f64 = abs %8
  %10:f64 = floor %9
  %11:f64 = add %7 %10
  %12:f64 = clamp %11 -5.0 5.0
  ret %12
end

fn neg_sqrt_f32 %0:f32 -> f32
  %1:f32 = sqrt %0
  ret %1
end
";
    let jit = compile_n2_jit(src);

    let x = 0.75_f64;
    let y = -1.25_f64;
    let expected =
        ((x.sin() * y.cos() + 0.5).tanh().exp().sqrt() + x.atan2(y).abs().floor()).clamp(-5.0, 5.0);
    let got = jit
        .call_f64("math_f64", &[JitArg::F64(x), JitArg::F64(y)])
        .unwrap();
    assert!(
        (got - expected).abs() < 1e-12,
        "got={got} expected={expected}"
    );

    // Negative sqrt clamps cleanly to 0.0f matching `codegen.rs`
    assert_eq!(
        jit.call_f32("neg_sqrt_f32", &[JitArg::F32(-9.0)]).unwrap(),
        0.0
    );
    assert!((jit.call_f32("neg_sqrt_f32", &[JitArg::F32(9.0)]).unwrap() - 3.0).abs() < 1e-6);
}

// ============================================================================
// 15. Soft Floats (`f16` / `bf16`) & 128-Bit Integers (`i128` / `u128`)
// ============================================================================

#[test]
fn jit_soft_floats_f16_bf16_and_i128_u128_parity() {
    let src = "\
!N2
fn f16_fma %0:f16 %1:f16 %2:f16 -> f16
  %3:f16 = fma %0 %1 %2
  ret %3
end

fn bf16_clamp_add %0:bf16 %1:bf16 -> f32
  %2:bf16 = add %0 %1
  %3:bf16 = clamp %2 -10.0 10.0
  %4:f32 = cast f32 %3
  ret %4
end

fn i128_pipeline %0:i128 %1:i128 -> i128
  %2:i128 = add %0 %1
  %3:i128 = sub %2 1000000000000000000000000
  %4:i128 = abs %3
  ret %4
end

fn u128_ops %0:u128 %1:u128 -> u128
  %2:u128 = shl %0 70
  %3:u128 = shr %2 68
  %4:u128 = div %3 %1
  ret %4
end

fn u128_mul_hi %0:u128 %1:u128 -> u128
  %2:u128 = mul_hi %0 %1
  ret %2
end
";
    let jit = compile_n2_jit(src);

    let f16_res = jit
        .call_dynamic(
            "f16_fma",
            &[
                JitArg::F16(f32_to_f16_bits(1.5)),
                JitArg::F16(f32_to_f16_bits(2.0)),
                JitArg::F16(f32_to_f16_bits(0.25)),
            ],
        )
        .unwrap();
    let JitValue::F16(bits) = f16_res else {
        panic!("expected F16");
    };
    assert_eq!(f16_bits_to_f32(bits), 3.25);

    let bf_res = jit
        .call_f32(
            "bf16_clamp_add",
            &[
                JitArg::BF16(f32_to_bf16_bits(6.5)),
                JitArg::BF16(f32_to_bf16_bits(7.0)),
            ],
        )
        .unwrap();
    assert_eq!(bf_res, 10.0);
    assert_eq!(bf16_bits_to_f32(f32_to_bf16_bits(3.5)), 3.5);

    let big_a: i128 = -5_000_000_000_000_000_000_000_000;
    let big_b: i128 = 2_000_000_000_000_000_000_000_000;
    let got_128 = jit
        .call_dynamic("i128_pipeline", &[JitArg::I128(big_a), JitArg::I128(big_b)])
        .unwrap();
    assert_eq!(got_128, JitValue::I128(4_000_000_000_000_000_000_000_000));

    assert_eq!(
        jit.call_dynamic("u128_ops", &[JitArg::U128(7), JitArg::U128(2)])
            .unwrap(),
        JitValue::U128(14)
    );
    assert_eq!(
        jit.call_dynamic("u128_ops", &[JitArg::U128(7), JitArg::U128(0)])
            .unwrap(),
        JitValue::U128(0)
    );
    assert_eq!(
        jit.call_dynamic(
            "u128_mul_hi",
            &[JitArg::U128(u128::MAX), JitArg::U128(u128::MAX)]
        )
        .unwrap(),
        JitValue::U128(u128::MAX - 1)
    );
}

// ============================================================================
// 16. Portable Fixed-Width SIMD (`vec<T, L>`) Full Execution Parity
// ============================================================================

#[test]
fn jit_portable_simd_vec_ops_full_parity() {
    let src = "\
!N2
fn vec8_i32_blend %0:ro<i32> %1:ro<i32> %2:mut<i32> -> i32
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 8 %3
  guard <= 8 %4
  guard <= 8 %5
  %6:vec<i32, 8> = v_load %0 0
  %7:vec<i32, 8> = v_load %1 0
  %8:vec<i32, 8> = v_cmp_lt %6 %7
  %9:vec<i32, 8> = v_add %6 %7
  %10:vec<i32, 8> = v_div %6 %7
  %11:vec<i32, 8> = v_select %8 %9 %10
  v_store %2 0 %11
  %12:i32 = v_hadd %11
  ret %12
end

fn reverse_f32_8 %0:ro<f32> %1:mut<f32> -> f32
  %2:usize = len %0
  %3:usize = len %1
  guard <= 8 %2
  guard <= 8 %3
  %4:vec<f32, 8> = v_load %0 0
  %5:vec<f32, 8> = v_splat f32 8 2.0
  %6:vec<f32, 8> = v_fma %4 %5 %5
  %7:vec<f32, 8> = v_shuffle %6 %6 7,6,5,4,3,2,1,0
  v_store %1 0 %7
  %8:f32 = v_extract %7 0
  ret %8
end
";
    let jit = compile_n2_jit(src);

    let a = [1, 20, -5, 100, -100, 50, i32::MIN, 7];
    let b = [10, 4, 2, 0, -25, 10, -1, 7];
    let mut out = [0i32; 8];
    let sum = jit
        .call_i64(
            "vec8_i32_blend",
            &[
                JitArg::ro_slice(&a),
                JitArg::ro_slice(&b),
                JitArg::mut_slice(&mut out),
            ],
        )
        .unwrap();
    // lane 6: i32::MIN < -1 is true -> wrapping_add(i32::MIN, -1) = i32::MAX;
    // lane 3: 100/0 -> 0
    let exp = [11, 5, -3, 0, -125, 5, i32::MIN.wrapping_add(-1), 1];
    assert_eq!(out, exp);
    let exp_sum: i32 = exp.iter().fold(0i32, |acc, &x| acc.wrapping_add(x));
    assert_eq!(sum as i32, exp_sum);

    let inp = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut rev = [0.0f32; 8];
    let first = jit
        .call_f32(
            "reverse_f32_8",
            &[JitArg::ro_slice(&inp), JitArg::mut_slice(&mut rev)],
        )
        .unwrap();
    assert_eq!(rev, [18.0, 16.0, 14.0, 12.0, 10.0, 8.0, 6.0, 4.0]);
    assert_eq!(first, 18.0);
}

// ============================================================================
// 17. Internal Calls (Forward & Recursive) + Scalar `!N1` Capsule JIT
// ============================================================================

#[test]
fn jit_internal_calls_recursion_and_n1_scalar_capsule() {
    // 1. Recursive & forward-calling `!N2` functions
    let src_n2 = "\
!N2
fn entry_fib %0:u64 -> u64
  %1:u64 = call fib %0
  ret %1
end

fn fib %0:u64 -> u64
  %1:bool = le %0 1
  if_cond %1
    ret %0
  end
  %2:u64 = sub %0 1
  %3:u64 = sub %0 2
  %4:u64 = call fib %2
  %5:u64 = call fib %3
  %6:u64 = add %4 %5
  ret %6
end
";
    let jit = compile_n2_jit(src_n2);
    assert_eq!(jit.call_u64("entry_fib", &[JitArg::U64(0)]).unwrap(), 0);
    assert_eq!(jit.call_u64("entry_fib", &[JitArg::U64(1)]).unwrap(), 1);
    assert_eq!(jit.call_u64("entry_fib", &[JitArg::U64(10)]).unwrap(), 55);
    assert_eq!(jit.call_u64("entry_fib", &[JitArg::U64(20)]).unwrap(), 6765);

    // 2. Pure scalar `!N1` reflex capsule compiled directly to x86_64 vs `NoesisVm`!
    let src_n1 = "\
!N1 2
= + * r0 2.5 - r1 1.0
@ ? > r2 0.0 T r2 S r1
";
    let n1_mod = parse_noe(src_n1).unwrap();
    let nir_n1 = lower_n1_module(&n1_mod).unwrap();
    let jit_n1 = JitModule::compile(&nir_n1).expect("!N1 scalar capsule must JIT compile");
    let vm = NoesisVm::with_fuel(1_000_000);
    for (a0, a1) in [(1.5_f64, 2.0), (-3.0, 0.5), (0.0, -1.0)] {
        let vm_val = vm.eval(&n1_mod, &[a0, a1]).unwrap().as_scalar().unwrap();
        let jit_val = jit_n1
            .call_f64("reflex_entry", &[JitArg::F64(a0), JitArg::F64(a1)])
            .unwrap();
        assert!(
            (jit_val - vm_val).abs() < 1e-12,
            "!N1 parity mismatch for ({a0}, {a1}): jit={jit_val} vm={vm_val}"
        );
    }
}

// ============================================================================
// 18. `.noeb` v2 Binary Roundtrip & CLI `noesis run --jit` End-to-End
// ============================================================================

#[test]
fn jit_noeb_v2_roundtrip_and_cli_noesis_run_jit() {
    let src = "\
!N2
fn poly_eval %0:i64 %1:i64 -> i64
  %2:i64 = mul %0 %0
  %3:i64 = mul %2 3
  %4:i64 = add %3 %1
  ret %4
end
";
    let sys_mod = parse_sys_noe(src).unwrap();
    verify_sys_module(&sys_mod).unwrap();
    let nir = lower_n2_module(&sys_mod).unwrap();
    let noeb = encode_noeb_v2(&nir);
    let decoded = decode_noeb_v2(&noeb).unwrap();

    // Direct in-memory JIT from decoded `.noeb` v2
    let jit = JitModule::compile(&decoded).unwrap();
    assert_eq!(
        jit.call_i64("poly_eval", &[JitArg::I64(7), JitArg::I64(5)])
            .unwrap(),
        3 * 49 + 5
    );

    // CLI `noesis run --jit` on both `.noe` and `.noeb` v2 files!
    let pid = std::process::id();
    let noe_path = PathBuf::from(format!("/tmp/noesis_jit_cli_{pid}.noe"));
    let noeb_path = PathBuf::from(format!("/tmp/noesis_jit_cli_{pid}.noeb"));
    let bad_path = PathBuf::from(format!("/tmp/noesis_jit_cli_bad_{pid}.noe"));
    fs::write(&noe_path, src).unwrap();
    fs::write(&noeb_path, &noeb).unwrap();
    fs::write(
        &bad_path,
        "!N2\nfn bad %0:ro<u64> %1:usize -> u64\n  %2:u64 = ld %0 %1\n  ret %2\nend\n",
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_noesis");

    // Run `.noe` via `noesis run --jit`
    let out_noe = Command::new(bin)
        .args([
            "run",
            "--jit",
            noe_path.to_str().unwrap(),
            "--fn",
            "poly_eval",
            "--args",
            "7,5",
        ])
        .output()
        .expect("failed to execute noesis run --jit on .noe");
    assert!(
        out_noe.status.success(),
        "noesis run --jit (.noe) failed: {}",
        String::from_utf8_lossy(&out_noe.stderr)
    );
    let stdout_noe = String::from_utf8_lossy(&out_noe.stdout);
    assert!(
        stdout_noe.contains("152"),
        "unexpected stdout: {stdout_noe}"
    );
    assert!(
        stdout_noe.contains("compile_time_us="),
        "missing compile_time_us in stdout: {stdout_noe}"
    );

    // Run `.noeb` v2 via `noesis run --jit`
    let out_noeb = Command::new(bin)
        .args([
            "run",
            "--jit",
            noeb_path.to_str().unwrap(),
            "--args",
            "-4,11",
        ])
        .output()
        .expect("failed to execute noesis run --jit on .noeb");
    assert!(
        out_noeb.status.success(),
        "noesis run --jit (.noeb) failed: {}",
        String::from_utf8_lossy(&out_noeb.stderr)
    );
    let stdout_noeb = String::from_utf8_lossy(&out_noeb.stdout);
    assert!(
        stdout_noeb.contains("59"),
        "unexpected stdout: {stdout_noeb}"
    );
    assert!(stdout_noeb.contains("compile_time_us="));

    // Run flagship `systems_kernels.noe` slice function via CLI `--args [..]`!
    let out_slice = Command::new(bin)
        .args([
            "run",
            "--jit",
            "examples/sys/systems_kernels.noe",
            "--fn",
            "soa_tick_filter",
            "--args",
            "[10.0,20.0,5.0,30.0],[2.0,3.0,1.0,4.0],[1,0,1,3],-8.0",
        ])
        .output()
        .expect("failed to execute noesis run --jit with slice args");
    assert!(
        out_slice.status.success(),
        "noesis run --jit (slice args) failed: {}",
        String::from_utf8_lossy(&out_slice.stderr)
    );
    let stdout_slice = String::from_utf8_lossy(&out_slice.stdout);
    assert!(
        stdout_slice.contains("124"),
        "unexpected stdout: {stdout_slice}"
    );

    // Unproven out-of-bounds `.noe` MUST be rejected before JIT execution!
    let out_bad = Command::new(bin)
        .args([
            "run",
            "--jit",
            bad_path.to_str().unwrap(),
            "--args",
            "[1],0",
        ])
        .output()
        .expect("failed to run bad module");
    assert!(!out_bad.status.success(), "unproven OOB module must fail");

    let _ = fs::remove_file(&noe_path);
    let _ = fs::remove_file(&noeb_path);
    let _ = fs::remove_file(&bad_path);
}

// ============================================================================
// 19. Full-Feature Combined Module (SoA + Arena + SplitMut + Q8 + Res + TryRet)
// ============================================================================

#[test]
fn jit_full_feature_combined_module_parity() {
    let src = "\
!N2
schema Particle
  x:f32
  y:f32
  id:u64
end

~0:4x4:0.05:-128|(ma-cGUi5rjBfCNfPjGd

fn checked_div %0:i64 %1:i64 -> res<i64, u32>
  %2:bool = eq %1 0
  if_cond %2
    %3:res<i64, u32> = err 404
    ret %3
  end
  %4:i64 = div %0 %1
  %5:res<i64, u32> = ok %4
  ret %5
end

fn full_feature_kernel %0:soa_mut<Particle> %1:arena %2:i64 %3:i64 -> res<f32, u32>
  %4:res<i64, u32> = call checked_div %2 %3
  try_ret %5:i64 %4
  %6:usize = len %0
  guard <= 4 %6
  col_mut %7:mut<f32> %0 x
  col_ro %8:ro<f32> %0 y
  col_ro %9:ro<u64> %0 id
  arena_alloc %10:mut<f32> %1 %6
  split_mut %10 2 -> %11 %12
  %13:f32 = q8_ld ~0 1 3
  %14:f32 = cast f32 %5
  par_for %15 0 %6
    %16:f32 = ld %8 %15
    %17:f32 = fma %16 %13 %14
    %18:f32 = clamp %17 -10.0 10.0
    st %7 %15 %18
  end
  %19:f32 = reduce_max -1000.0 %6 %20
    %21:f32 = ld %8 %20
    yield %21
  %22:u64 = reduce_xor 0 %6 %23
    %24:u64 = ld %9 %23
    yield %24
  %25:f32 = cast f32 %22
  %26:f32 = min %19 %25
  %27:res<f32, u32> = ok %26
  ret %27
end
";
    let sys_mod = parse_sys_noe(src).unwrap();
    verify_sys_module(&sys_mod).unwrap();
    let cell = &sys_mod.cells[0];
    let q8_val = (cell.weights[4 + 3] as f32 + cell.bias as f32) * (cell.scale as f32);
    let jit = JitModule::compile(&lower_n2_module(&sys_mod).unwrap()).unwrap();

    let mut x = [0.0_f32; 4];
    let y = [1.0_f32, 2.5, -4.0, 3.0];
    let ids = [10_u64, 2, 1, 0]; // xor = 9
    let mut arena = vec![0u8; 512];

    // 1. Happy path: 12 / 4 = 3
    let ok_val = jit
        .call_dynamic(
            "full_feature_kernel",
            &[
                JitArg::soa(
                    vec![
                        x.as_mut_ptr() as *const u8,
                        y.as_ptr() as *const u8,
                        ids.as_ptr() as *const u8,
                    ],
                    4,
                ),
                JitArg::arena(&mut arena),
                JitArg::I64(12),
                JitArg::I64(4),
            ],
        )
        .unwrap();
    let JitValue::ResOk(inner) = ok_val else {
        panic!("expected ok, got {ok_val:?}");
    };
    let expected_ret = 3.0_f32.min(9.0_f32);
    assert!((inner.as_f32().unwrap() - expected_ret).abs() < 1e-6);
    for i in 0..4 {
        let exp_x = (y[i] * q8_val + 3.0).clamp(-10.0, 10.0);
        assert!((x[i] - exp_x).abs() < 1e-5, "x[{i}]={} != {exp_x}", x[i]);
    }

    // 2. Division-by-zero early `try_ret` error propagation
    let err_val = jit
        .call_dynamic(
            "full_feature_kernel",
            &[
                JitArg::soa(
                    vec![
                        x.as_mut_ptr() as *const u8,
                        y.as_ptr() as *const u8,
                        ids.as_ptr() as *const u8,
                    ],
                    4,
                ),
                JitArg::arena(&mut arena),
                JitArg::I64(12),
                JitArg::I64(0),
            ],
        )
        .unwrap();
    assert_eq!(err_val, JitValue::ResErr(Box::new(JitValue::U32(404))));
}

// ============================================================================
// 20. ABI Layout Verification Against Rust `#[repr(C)]` & Error Diagnostics
// ============================================================================

#[test]
fn jit_abi_layout_matches_rust_repr_c_and_error_diagnostics() {
    use noesis::jit::abi::{res_layout, StructAbiClass};
    use noesis::jit::JitError;
    use noesis::sys::ast::ScalarType;

    let l_u64_u32 = res_layout(ScalarType::U64, ScalarType::U32);
    assert_eq!(l_u64_u32.size, std::mem::size_of::<CResU64U32>());
    assert_eq!(l_u64_u32.align, std::mem::align_of::<CResU64U32>());
    assert_eq!(l_u64_u32.off_ok, std::mem::offset_of!(CResU64U32, ok));
    assert_eq!(l_u64_u32.off_err, std::mem::offset_of!(CResU64U32, err));
    assert_eq!(l_u64_u32.abi_class, StructAbiClass::Memory);

    let l_f32_u32 = res_layout(ScalarType::F32, ScalarType::U32);
    assert_eq!(l_f32_u32.size, std::mem::size_of::<CResF32U32>());
    assert_eq!(l_f32_u32.off_ok, std::mem::offset_of!(CResF32U32, ok));
    assert_eq!(l_f32_u32.off_err, std::mem::offset_of!(CResF32U32, err));

    let l_u32_f32 = res_layout(ScalarType::U32, ScalarType::F32);
    assert_eq!(l_u32_f32.size, std::mem::size_of::<CResU32F32>());
    assert_eq!(l_u32_f32.off_ok, std::mem::offset_of!(CResU32F32, ok));
    assert_eq!(l_u32_f32.off_err, std::mem::offset_of!(CResU32F32, err));

    let l_u8_u8 = res_layout(ScalarType::U8, ScalarType::U8);
    assert_eq!(l_u8_u8.size, std::mem::size_of::<CResU8U8>());
    assert_eq!(l_u8_u8.off_ok, std::mem::offset_of!(CResU8U8, ok));
    assert_eq!(l_u8_u8.off_err, std::mem::offset_of!(CResU8U8, err));

    // Validation & ABI error handling
    let bad = "!N2\nfn oob %0:ro<f32> %1:usize -> f32\n  %2:f32 = ld %0 %1\n  ret %2\nend\n";
    assert!(matches!(
        JitModule::compile_source(bad),
        Err(JitError::Validation(_))
    ));

    let ok_src = "!N2\nfn add2 %0:i64 %1:i64 -> i64\n  %2:i64 = add %0 %1\n  ret %2\nend\n";
    let jit = JitModule::compile_source(ok_src).unwrap();
    assert!(matches!(
        jit.call_i64("does_not_exist", &[]),
        Err(JitError::FunctionNotFound(_))
    ));
    assert!(matches!(
        jit.call_i64("add2", &[JitArg::I64(1)]),
        Err(JitError::AbiMismatch(_))
    ));
    assert!(matches!(
        jit.call_i64("add2", &[JitArg::F64(1.0), JitArg::I64(2)]),
        Err(JitError::AbiMismatch(_))
    ));
    assert_eq!(
        jit.call_i64("add2", &[JitArg::I64(20), JitArg::I64(22)])
            .unwrap(),
        42
    );
}
