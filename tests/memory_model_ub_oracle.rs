use std::collections::{BTreeMap, HashMap};
use std::fs;

use noesis::core_lib::get_core_module;
use noesis::ir::ReflexCell;
use noesis::jit::{JitArg, JitModule};
use noesis::nir::{
    blake3_256, digest_to_hex, lower_n1_module, lower_n2_module, lower_source_to_nir, BlockId,
    NirBinOp, NirBlock, NirConst, NirDialect, NirFunction, NirInst, NirInterp, NirLoopHint,
    NirLoopKind, NirModule, NirOperand, NirParam, NirSchema, NirSchemaField, NirSlot,
    NirTerminator, NirType, SlotId, ValueId,
};
use noesis::parallel::MemOrder;
use noesis::parser::parse_noe;
use noesis::sys::ast::{CmpOp, ScalarType};
use noesis::sys::{
    parse_sys_noe, verify_sys_module, UTF8_ERR_OUT_OF_RANGE, UTF8_ERR_OVERLONG, UTF8_ERR_SURROGATE,
};
use noesis::ub_oracle::{
    AtomicRmwOp, ConcurrentOracleSession, InitState, OracleArg, OracleScalar, OracleValue, UbKind,
    UbOracle,
};
use noesis::NoesisVm;

fn load_sys_nir(path: &str) -> NirModule {
    let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
    let sys_mod = parse_sys_noe(&src).unwrap_or_else(|e| panic!("parse failed for {path}: {e}"));
    verify_sys_module(&sys_mod).unwrap_or_else(|e| panic!("prover failed for {path}: {e}"));
    lower_n2_module(&sys_mod).unwrap_or_else(|e| panic!("NIR lower failed for {path}: {e}"))
}

fn load_core_nir(name: &str) -> NirModule {
    let info = get_core_module(name).unwrap_or_else(|| panic!("missing core::{name}"));
    let sys_mod =
        parse_sys_noe(info.source).unwrap_or_else(|e| panic!("parse failed for core::{name}: {e}"));
    verify_sys_module(&sys_mod).unwrap_or_else(|e| panic!("prover failed for core::{name}: {e}"));
    lower_n2_module(&sys_mod).unwrap_or_else(|e| panic!("NIR lower failed for core::{name}: {e}"))
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn rust_ref_json_structural(bytes: &[u8]) -> Vec<u32> {
    let mut tape = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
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

// ============================================================================
// Group A: All 4 Flagship `examples/sys/*.noe` + `!N1` Reflex Zero-UB & Parity
// ============================================================================

#[test]
fn flagship_systems_kernels_zero_ub_and_jit_parity() {
    let nir = load_sys_nir("examples/sys/systems_kernels.noe");
    let oracle = UbOracle::new();
    let jit = JitModule::compile(&nir).expect("JIT compile of systems_kernels must succeed");

    // 1. `soa_tick_filter`
    let prices = [10.0_f32, 20.0, 5.0, 30.0, 12.5];
    let qtys = [2.0_f32, 3.0, 1.0, 4.0, 2.0];
    let flags = [1_u32, 0, 1, 3, 5];
    let neg_fee = -8.0_f32;
    let out1 = oracle
        .check_module_with_inputs(
            &nir,
            "soa_tick_filter",
            &[
                OracleArg::ro_slice(&prices),
                OracleArg::ro_slice(&qtys),
                OracleArg::ro_slice(&flags),
                OracleArg::f32(neg_fee),
            ],
        )
        .expect("eval soa_tick_filter");
    assert!(out1.report.is_clean(), "UB: {:?}", out1.report.ub_events);
    assert!(out1.report.loads_checked >= 15);
    let jit1 = jit
        .call_dynamic(
            "soa_tick_filter",
            &[
                JitArg::ro_slice(&prices),
                JitArg::ro_slice(&qtys),
                JitArg::ro_slice(&flags),
                JitArg::F32(neg_fee),
            ],
        )
        .expect("jit soa_tick_filter");
    assert!((out1.value.as_f32().unwrap() - jit1.as_f32().unwrap()).abs() < 1e-4);
    assert!((out1.value.as_f32().unwrap() - 141.0).abs() < 1e-4);

    // 2. `json_delim_scan`
    let payload = br#"{"id":1,"tags":{"a":2,"b":3},"nested":{"x":4,"y":5}}"#;
    let expected_delims = payload
        .iter()
        .filter(|&&b| matches!(b, b'{' | b'}' | b':' | b','))
        .count() as u64;
    let out2 = oracle
        .check_module_with_inputs(&nir, "json_delim_scan", &[OracleArg::ro_slice(payload)])
        .expect("eval json_delim_scan");
    assert!(out2.report.is_clean(), "UB: {:?}", out2.report.ub_events);
    assert_eq!(out2.value.as_u64(), Some(expected_delims));
    let jit2 = jit
        .call_dynamic("json_delim_scan", &[JitArg::ro_slice(payload)])
        .expect("jit json_delim_scan");
    assert_eq!(out2.value.as_u64(), jit2.as_u64());

    // 3. `q8_batch_rerank`
    let query = [1.0_f32, -2.0, 0.5, 4.0];
    let q8_bank: [u8; 8] = [138, 128, 148, 128, 128, 118, 128, 138];
    let out_init = [0.0_f32; 2];
    let out3 = oracle
        .check_module_with_inputs(
            &nir,
            "q8_batch_rerank",
            &[
                OracleArg::ro_slice(&query),
                OracleArg::ro_slice(&q8_bank),
                OracleArg::mut_slice(&out_init),
                OracleArg::usize(2),
                OracleArg::usize(4),
                OracleArg::f32(0.1),
                OracleArg::f32(-128.0),
            ],
        )
        .expect("eval q8_batch_rerank");
    assert!(out3.report.is_clean(), "UB: {:?}", out3.report.ub_events);
    assert_eq!(out3.report.stores_checked, 2);
    let scores: Vec<f32> = out3.output_slice(2).unwrap();
    let mut jit_scores = [0.0_f32; 2];
    jit.call_dynamic(
        "q8_batch_rerank",
        &[
            JitArg::ro_slice(&query),
            JitArg::ro_slice(&q8_bank),
            JitArg::mut_slice(&mut jit_scores),
            JitArg::Usize(2),
            JitArg::Usize(4),
            JitArg::F32(0.1),
            JitArg::F32(-128.0),
        ],
    )
    .expect("jit q8_batch_rerank");
    for i in 0..2 {
        assert!((scores[i] - jit_scores[i]).abs() < 1e-5);
    }
    assert!((scores[0] - 2.0).abs() < 1e-5);
    assert!((scores[1] - 6.0).abs() < 1e-5);

    // 4. `branchless_lower_bound_batch`
    let sorted = [10_u64, 20, 20, 35, 50, 80, 130];
    let queries = [0_u64, 10, 20, 21, 50, 130, 999];
    let expected_sum: u64 = queries
        .iter()
        .map(|&q| sorted.partition_point(|&x| x < q) as u64)
        .sum();
    let out4 = oracle
        .check_module_with_inputs(
            &nir,
            "branchless_lower_bound_batch",
            &[OracleArg::ro_slice(&sorted), OracleArg::ro_slice(&queries)],
        )
        .expect("eval branchless_lower_bound_batch");
    assert!(out4.report.is_clean(), "UB: {:?}", out4.report.ub_events);
    assert_eq!(out4.value.as_u64(), Some(expected_sum));
    let jit4 = jit
        .call_dynamic(
            "branchless_lower_bound_batch",
            &[JitArg::ro_slice(&sorted), JitArg::ro_slice(&queries)],
        )
        .expect("jit branchless_lower_bound_batch");
    assert_eq!(out4.value.as_u64(), jit4.as_u64());
}

#[test]
fn flagship_json_parser_zero_ub_and_jit_parity() {
    let nir = load_sys_nir("examples/sys/json_parser.noe");
    let oracle = UbOracle::new();
    let jit = JitModule::compile(&nir).expect("JIT compile json_parser");

    // Payload crossing 64-byte chunk boundary with backslash carry + nested quotes.
    let mut boundary_payload = String::from(r#"{"pad":""#);
    while boundary_payload.len() < 63 {
        boundary_payload.push('x');
    }
    boundary_payload.push('\\');
    boundary_payload.push('"');
    boundary_payload.push_str(r#"{[:,]}","arr":[1,2,3],"esc":"a\\","triple":"a\\\"}"}"#);

    let cases: [&[u8]; 4] = [
        b"",
        br#"{"a":1,"b":[2,3,{"c":"{[:,]}"}]}"#,
        br#""a\\\"}"{"k":[true,false,null]}"#,
        boundary_payload.as_bytes(),
    ];

    for input in cases {
        let expected = rust_ref_json_structural(input);
        let tape_init = vec![0xDEAD_BEEFu32; input.len().max(1)];
        let out_idx = oracle
            .check_module_with_inputs(
                &nir,
                "json_structural_index",
                &[OracleArg::ro_slice(input), OracleArg::mut_slice(&tape_init)],
            )
            .expect("eval json_structural_index");
        assert!(
            out_idx.report.is_clean(),
            "UB: {:?}",
            out_idx.report.ub_events
        );
        let n = out_idx.value.as_u64().unwrap() as usize;
        let got_tape: Vec<u32> = out_idx.output_slice(1).unwrap();
        assert_eq!(n, expected.len());
        assert_eq!(&got_tape[..n], expected.as_slice());

        let mut jit_tape = vec![0xDEAD_BEEFu32; input.len().max(1)];
        let jit_n = jit
            .call_dynamic(
                "json_structural_index",
                &[JitArg::ro_slice(input), JitArg::mut_slice(&mut jit_tape)],
            )
            .expect("jit json_structural_index")
            .as_u64()
            .unwrap() as usize;
        assert_eq!(n, jit_n);
        assert_eq!(&got_tape[..n], &jit_tape[..jit_n]);

        let out_cnt = oracle
            .check_module_with_inputs(&nir, "json_structural_count", &[OracleArg::ro_slice(input)])
            .expect("eval json_structural_count");
        assert!(
            out_cnt.report.is_clean(),
            "UB: {:?}",
            out_cnt.report.ub_events
        );
        assert_eq!(out_cnt.value.as_u64(), Some(expected.len() as u64));
    }

    // Undersized output buffer guard cleanly exits with 0 and 0 UB!
    let sample = br#"{"a":1,"b":2}"#;
    let tiny = [0xCAFEu32; 4];
    let guarded = oracle
        .check_module_with_inputs(
            &nir,
            "json_structural_index",
            &[OracleArg::ro_slice(sample), OracleArg::mut_slice(&tiny)],
        )
        .expect("eval guarded json");
    assert!(guarded.report.is_clean());
    assert_eq!(guarded.value.as_u64(), Some(0));
}

#[test]
fn flagship_swisstable_zero_ub_and_jit_parity() {
    let nir = load_sys_nir("examples/sys/swisstable.noe");
    let oracle = UbOracle::new();
    let jit = JitModule::compile(&nir).expect("JIT compile swisstable");

    let cap = 64usize;
    let ctrl_init = vec![0u8; cap];
    let keys_init = vec![0u64; cap];
    let vals_init = vec![0u64; cap];

    let mut seed = 0x1357_9BDF_2468_ACE1u64;
    let mut in_keys = Vec::new();
    let mut in_vals = Vec::new();
    let mut reference = HashMap::new();
    for i in 0..40usize {
        let k = if i % 6 == 0 && !in_keys.is_empty() {
            in_keys[i / 2] // duplicate overwrite
        } else {
            xorshift64(&mut seed)
        };
        let v = xorshift64(&mut seed) | 1;
        in_keys.push(k);
        in_vals.push(v);
        reference.insert(k, v);
    }

    let ins_out = oracle
        .check_module_with_inputs(
            &nir,
            "swisstable_insert_batch",
            &[
                OracleArg::mut_slice(&ctrl_init),
                OracleArg::mut_slice(&keys_init),
                OracleArg::mut_slice(&vals_init),
                OracleArg::ro_slice(&in_keys),
                OracleArg::ro_slice(&in_vals),
            ],
        )
        .expect("eval swisstable_insert_batch");
    assert!(
        ins_out.report.is_clean(),
        "UB: {:?}",
        ins_out.report.ub_events
    );
    assert_eq!(ins_out.value.as_u64(), Some(reference.len() as u64));

    let ctrl_final: Vec<u8> = ins_out.output_slice(0).unwrap();
    let keys_final: Vec<u64> = ins_out.output_slice(1).unwrap();
    let vals_final: Vec<u64> = ins_out.output_slice(2).unwrap();

    // Parity against Tier-1 JIT
    let mut jit_ctrl = vec![0u8; cap];
    let mut jit_keys = vec![0u64; cap];
    let mut jit_vals = vec![0u64; cap];
    let jit_ins = jit
        .call_dynamic(
            "swisstable_insert_batch",
            &[
                JitArg::mut_slice(&mut jit_ctrl),
                JitArg::mut_slice(&mut jit_keys),
                JitArg::mut_slice(&mut jit_vals),
                JitArg::ro_slice(&in_keys),
                JitArg::ro_slice(&in_vals),
            ],
        )
        .expect("jit swisstable_insert_batch");
    assert_eq!(ins_out.value.as_u64(), jit_ins.as_u64());
    assert_eq!(ctrl_final, jit_ctrl);
    assert_eq!(keys_final, jit_keys);
    assert_eq!(vals_final, jit_vals);

    // Lookup hits + misses
    let mut queries: Vec<u64> = reference.keys().copied().collect();
    queries.extend([0xDEAD_BEEF_u64, 0xCAFE_BABE_u64, 0, u64::MAX]);
    let out_buf = vec![0x9999u64; queries.len()];
    let lkp_out = oracle
        .check_module_with_inputs(
            &nir,
            "swisstable_lookup_batch",
            &[
                OracleArg::ro_slice(&ctrl_final),
                OracleArg::ro_slice(&keys_final),
                OracleArg::ro_slice(&vals_final),
                OracleArg::ro_slice(&queries),
                OracleArg::mut_slice(&out_buf),
            ],
        )
        .expect("eval swisstable_lookup_batch");
    assert!(
        lkp_out.report.is_clean(),
        "UB: {:?}",
        lkp_out.report.ub_events
    );
    let got_vals: Vec<u64> = lkp_out.output_slice(4).unwrap();
    let mut expected_hits = 0u64;
    for (i, &q) in queries.iter().enumerate() {
        match reference.get(&q) {
            Some(&v) => {
                assert_eq!(got_vals[i], v);
                expected_hits += 1;
            }
            None => assert_eq!(got_vals[i], 0),
        }
    }
    assert_eq!(lkp_out.value.as_u64(), Some(expected_hits));
}

#[test]
fn flagship_quicksort_zero_ub_and_jit_parity() {
    let nir = load_sys_nir("examples/sys/quicksort.noe");
    let oracle = UbOracle::new();
    let jit = JitModule::compile(&nir).expect("JIT compile quicksort");

    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let patterns: Vec<(&str, Vec<u64>)> = vec![
        ("empty", vec![]),
        ("small_7", (0..7).map(|_| xorshift64(&mut seed)).collect()),
        ("net_16", (0..16).map(|_| xorshift64(&mut seed)).collect()),
        (
            "random_129",
            (0..129).map(|_| xorshift64(&mut seed)).collect(),
        ),
        ("reverse_64", (0..64u64).rev().collect()),
        ("all_equal_40", vec![42u64; 40]),
        (
            "few_unique_80",
            (0..80).map(|_| xorshift64(&mut seed) % 5).collect(),
        ),
    ];

    for (label, input) in patterns {
        let mut expected = input.clone();
        expected.sort_unstable();

        // Pass intentionally unaligned arena base address (0x2000_0001) to test 64B align bumping!
        let out = oracle
            .check_module_with_inputs(
                &nir,
                "sort_u64",
                &[
                    OracleArg::mut_slice(&input),
                    OracleArg::arena_at(4096, 0x2000_0001),
                ],
            )
            .unwrap_or_else(|e| panic!("sort_u64 oracle failed on {label}: {e}"));
        assert!(
            out.report.is_clean(),
            "UB on quicksort pattern `{label}`: {:?}",
            out.report.ub_events
        );
        let sorted: Vec<u64> = out.output_slice(0).unwrap();
        assert_eq!(sorted, expected, "oracle mismatch on `{label}`");

        // Compare against Tier-1 JIT
        let mut jit_data = input.clone();
        let mut jit_arena = vec![0xCCu8; 4096];
        jit.call_dynamic(
            "sort_u64",
            &[
                JitArg::mut_slice(&mut jit_data),
                JitArg::arena(&mut jit_arena[1..]),
            ],
        )
        .expect("jit sort_u64");
        assert_eq!(sorted, jit_data, "JIT mismatch on `{label}`");
    }

    // Tiny OOM arena returns cleanly with 0 UB!
    let oom_input: Vec<u64> = (0..32u64).rev().collect();
    let oom_out = oracle
        .check_module_with_inputs(
            &nir,
            "sort_u64",
            &[OracleArg::mut_slice(&oom_input), OracleArg::arena(32)],
        )
        .expect("oom sort_u64");
    assert!(oom_out.report.is_clean());
}

#[test]
fn n1_reflex_capsule_and_q8_cell_zero_ub_parity() {
    // 1. `!N1` reflex capsule with @Q8 cell, vector ops, and generator loop
    let b85_2x2 = noesis::base85::encode(&[0, 1, 2, 3]);
    let n1_src = format!(
        "!N1 2\n\
~0:2x2:0.5:0.0|{b85_2x2}\n\
= V 2 r0 r1\n\
= W ~0 r2\n\
= G 3 + Z r3 * 0.25 i0\n\
@ + Z r4 / r0 0.0\n"
    );
    let n1_mod = parse_noe(&n1_src).expect("parse !N1");
    let nir_n1 = lower_n1_module(&n1_mod).expect("lower !N1");

    let oracle = UbOracle::new();
    let vm = NoesisVm::default();
    let ref_interp = NirInterp::default();
    let inputs = [1.5, -0.5];

    let (got, report) = oracle
        .eval_reflex(&nir_n1, &inputs)
        .expect("ub_oracle eval_reflex");
    let vm_val = vm.eval(&n1_mod, &inputs).expect("NoesisVm eval");
    let nir_val = ref_interp
        .eval_reflex(&nir_n1, &inputs)
        .expect("NirInterp eval");
    assert!(
        report.is_clean(),
        "UB in !N1 capsule: {:?}",
        report.ub_events
    );
    assert_eq!(got, vm_val);
    assert_eq!(got, nir_val);

    // 2. `!N2` inline `@Q8` table `q8_ld`
    let b85_2x3 = noesis::base85::encode(&[0, 1, 2, 3, 4, 5]);
    let n2_q8 = format!(
        "!N2\n\
~0:2x3:0.25:-2.0|{b85_2x3}\n\
fn read_cell %0:usize %1:usize -> f32\n\
  guard <= 2 2\n\
  %2:bool = lt %0 2\n\
  if_cond %2\n\
    %3:bool = lt %1 3\n\
    if_cond %3\n\
      %4:f32 = q8_ld ~0 %0 %1\n\
      ret %4\n\
    end\n\
  end\n\
  ret 0.0\n\
end\n"
    );
    let nir_q8 = lower_source_to_nir(&n2_q8).expect("lower !N2 q8");
    let jit = JitModule::compile(&nir_q8).expect("jit q8");
    let out = oracle
        .check_module_with_inputs(
            &nir_q8,
            "read_cell",
            &[OracleArg::usize(1), OracleArg::usize(2)],
        )
        .expect("eval read_cell");
    assert!(out.report.is_clean());
    let jit_val = jit
        .call_dynamic("read_cell", &[JitArg::Usize(1), JitArg::Usize(2)])
        .expect("jit read_cell");
    assert!((out.value.as_f32().unwrap() - jit_val.as_f32().unwrap()).abs() < 1e-6);
}

// ============================================================================
// Group B: All 9 `stdlib/core/*.noe` Modules Zero-UB & Exact Parity
// ============================================================================

#[test]
fn stdlib_core_arena_vec_zero_ub_and_parity() {
    let nir = load_core_nir("arena_vec");
    let oracle = UbOracle::new();

    // Test `arena_vec_build_reversed` (exercises arena_alloc align(64), push, reverse, try_ret!)
    let input = [10u64, 20, 30, 40, 50, 60];
    let out_init = [0u64; 6];
    let res = oracle
        .check_module_with_inputs(
            &nir,
            "arena_vec_build_reversed",
            &[
                OracleArg::arena(2048),
                OracleArg::ro_slice(&input),
                OracleArg::mut_slice(&out_init),
            ],
        )
        .expect("eval arena_vec_build_reversed");
    assert!(res.report.is_clean(), "UB: {:?}", res.report.ub_events);
    assert_eq!(res.value, OracleValue::ResOk(OracleScalar::Usize(6)));
    let reversed: Vec<u64> = res.output_slice(2).unwrap();
    assert_eq!(reversed, vec![60, 50, 40, 30, 20, 10]);

    // Test `arena_vec_binary_search` hit & miss
    let sorted = [5u64, 10, 20, 35, 50, 80];
    let meta = [sorted.len()];
    let hit = oracle
        .check_module_with_inputs(
            &nir,
            "arena_vec_binary_search",
            &[
                OracleArg::ro_slice(&sorted),
                OracleArg::ro_slice(&meta),
                OracleArg::u64(35),
            ],
        )
        .expect("eval binary_search hit");
    assert!(hit.report.is_clean());
    assert_eq!(hit.value, OracleValue::ResOk(OracleScalar::Usize(3)));

    let miss = oracle
        .check_module_with_inputs(
            &nir,
            "arena_vec_binary_search",
            &[
                OracleArg::ro_slice(&sorted),
                OracleArg::ro_slice(&meta),
                OracleArg::u64(36),
            ],
        )
        .expect("eval binary_search miss");
    assert!(miss.report.is_clean());
    assert_eq!(miss.value, OracleValue::ResErr(OracleScalar::U32(5)));
}

#[test]
fn stdlib_core_swisstable_zero_ub_and_parity() {
    let nir = load_core_nir("swisstable");
    let oracle = UbOracle::new();

    let cap = 16usize;
    let mut ctrl = vec![0u8; cap];
    let mut keys = vec![0u64; cap];
    let mut vals = vec![0u64; cap];

    for (i, k) in [0u64, u64::MAX, 7, 42, 1024].iter().enumerate() {
        let v = (i as u64) * 100 + 11;
        let out = oracle
            .check_module_with_inputs(
                &nir,
                "swisstable_insert",
                &[
                    OracleArg::mut_slice(&ctrl),
                    OracleArg::mut_slice(&keys),
                    OracleArg::mut_slice(&vals),
                    OracleArg::u64(*k),
                    OracleArg::u64(v),
                ],
            )
            .expect("eval core swisstable_insert");
        assert!(out.report.is_clean(), "UB: {:?}", out.report.ub_events);
        assert_eq!(out.value, OracleValue::ResOk(OracleScalar::U64(1)));
        ctrl = out.output_slice(0).unwrap();
        keys = out.output_slice(1).unwrap();
        vals = out.output_slice(2).unwrap();
    }

    let got = oracle
        .check_module_with_inputs(
            &nir,
            "swisstable_lookup",
            &[
                OracleArg::ro_slice(&ctrl),
                OracleArg::ro_slice(&keys),
                OracleArg::ro_slice(&vals),
                OracleArg::u64(u64::MAX),
            ],
        )
        .expect("eval core swisstable_lookup");
    assert!(got.report.is_clean());
    assert_eq!(got.value, OracleValue::ResOk(OracleScalar::U64(111)));

    let has = oracle
        .check_module_with_inputs(
            &nir,
            "swisstable_contains",
            &[
                OracleArg::ro_slice(&ctrl),
                OracleArg::ro_slice(&keys),
                OracleArg::u64(99999),
            ],
        )
        .expect("eval core swisstable_contains");
    assert!(has.report.is_clean());
    assert_eq!(has.value.as_bool(), Some(false));
}

#[test]
fn stdlib_core_btree_zero_ub_and_parity() {
    let nir = load_core_nir("btree");
    let oracle = UbOracle::new();

    let mut l_keys = vec![0u64; 8];
    let mut l_vals = vec![0u64; 8];
    let mut l_len = vec![0usize; 1];
    let mut reference = BTreeMap::new();

    for &(k, v) in &[
        (50u64, 500u64),
        (10, 100),
        (70, 700),
        (30, 300),
        (20, 200),
        (60, 600),
        (40, 400),
        (80, 800),
    ] {
        let out = oracle
            .check_module_with_inputs(
                &nir,
                "btree_node_insert",
                &[
                    OracleArg::mut_slice(&l_keys),
                    OracleArg::mut_slice(&l_vals),
                    OracleArg::mut_slice(&l_len),
                    OracleArg::u64(k),
                    OracleArg::u64(v),
                ],
            )
            .expect("eval btree_node_insert");
        assert!(out.report.is_clean(), "UB: {:?}", out.report.ub_events);
        assert!(out.value.is_res_ok());
        l_keys = out.output_slice(0).unwrap();
        l_vals = out.output_slice(1).unwrap();
        l_len = out.output_slice(2).unwrap();
        reference.insert(k, v);
    }

    // Split full 8-key node into left (4) + right (4) using `split_mut`!
    let r_keys = vec![0u64; 8];
    let r_vals = vec![0u64; 8];
    let r_len = vec![0usize; 1];
    let split_out = oracle
        .check_module_with_inputs(
            &nir,
            "btree_node_split",
            &[
                OracleArg::mut_slice(&l_keys),
                OracleArg::mut_slice(&l_vals),
                OracleArg::mut_slice(&l_len),
                OracleArg::mut_slice(&r_keys),
                OracleArg::mut_slice(&r_vals),
                OracleArg::mut_slice(&r_len),
            ],
        )
        .expect("eval btree_node_split");
    assert!(
        split_out.report.is_clean(),
        "UB: {:?}",
        split_out.report.ub_events
    );
    let new_l_len: Vec<usize> = split_out.output_slice(2).unwrap();
    let new_r_keys: Vec<u64> = split_out.output_slice(3).unwrap();
    let new_r_len: Vec<usize> = split_out.output_slice(5).unwrap();
    assert_eq!(new_l_len[0], 4);
    assert_eq!(new_r_len[0], 4);
    assert_eq!(
        split_out.value,
        OracleValue::ResOk(OracleScalar::U64(new_r_keys[0]))
    );
    assert_eq!(new_r_keys[0], 50);

    // Range sum check
    let sorted_keys: Vec<u64> = reference.keys().copied().collect();
    let sorted_vals: Vec<u64> = reference.values().copied().collect();
    let rsum = oracle
        .check_module_with_inputs(
            &nir,
            "btree_range_sum",
            &[
                OracleArg::ro_slice(&sorted_keys),
                OracleArg::ro_slice(&sorted_vals),
                OracleArg::usize(sorted_keys.len()),
                OracleArg::u64(20),
                OracleArg::u64(60),
            ],
        )
        .expect("eval btree_range_sum");
    assert!(rsum.report.is_clean());
    assert_eq!(rsum.value.as_u64(), Some(200 + 300 + 400 + 500 + 600));
}

#[test]
fn stdlib_core_sort_zero_ub_and_parity() {
    let nir = load_core_nir("sort");
    let oracle = UbOracle::new();

    let mut seed = 0xDEAD_BEEF_1234_5678u64;
    let data: Vec<u64> = (0..97).map(|_| xorshift64(&mut seed)).collect();
    let mut expected = data.clone();
    expected.sort_unstable();

    let out = oracle
        .check_module_with_inputs(
            &nir,
            "sort_u64",
            &[OracleArg::mut_slice(&data), OracleArg::arena(4096)],
        )
        .expect("eval core sort_u64");
    assert!(out.report.is_clean(), "UB: {:?}", out.report.ub_events);
    let sorted: Vec<u64> = out.output_slice(0).unwrap();
    assert_eq!(sorted, expected);

    let chk = oracle
        .check_module_with_inputs(&nir, "is_sorted", &[OracleArg::ro_slice(&sorted)])
        .expect("eval core is_sorted");
    assert!(chk.report.is_clean());
    assert_eq!(chk.value.as_bool(), Some(true));
}

#[test]
fn stdlib_core_json_tape_zero_ub_and_parity() {
    let nir = load_core_nir("json_tape");
    let oracle = UbOracle::new();

    let valid = br#"{"k":"v\"x","arr":[1,2,3]}"#;
    let expected = rust_ref_json_structural(valid);
    let tape_init = vec![0u32; valid.len()];
    let out = oracle
        .check_module_with_inputs(
            &nir,
            "json_tape_scan_checked",
            &[OracleArg::ro_slice(valid), OracleArg::mut_slice(&tape_init)],
        )
        .expect("eval json_tape_scan_checked");
    assert!(out.report.is_clean(), "UB: {:?}", out.report.ub_events);
    assert_eq!(
        out.value,
        OracleValue::ResOk(OracleScalar::U64(expected.len() as u64))
    );
    let got_tape: Vec<u32> = out.output_slice(1).unwrap();
    assert_eq!(&got_tape[..expected.len()], expected.as_slice());

    // Error path: unterminated string -> err 1 with 0 UB
    let bad = br#"{"k":"unterminated"#;
    let err_out = oracle
        .check_module_with_inputs(
            &nir,
            "json_tape_scan_checked",
            &[OracleArg::ro_slice(bad), OracleArg::mut_slice(&tape_init)],
        )
        .expect("eval bad json");
    assert!(err_out.report.is_clean());
    assert_eq!(err_out.value, OracleValue::ResErr(OracleScalar::U32(1)));
}

#[test]
fn stdlib_core_lz4_zero_ub_and_parity() {
    let nir = load_core_nir("lz4");
    let oracle = UbOracle::new();

    let payload: Vec<u8> = b"noesis-zero-ub-lz4-compress-test-"
        .iter()
        .copied()
        .cycle()
        .take(300)
        .collect();
    let max_out = oracle
        .check_module_with_inputs(
            &nir,
            "lz4_max_compressed_size",
            &[OracleArg::usize(payload.len())],
        )
        .expect("eval lz4_max_compressed_size");
    assert!(max_out.report.is_clean());
    let max_sz = max_out.value.as_usize().unwrap();

    let comp_init = vec![0u8; max_sz];
    let comp = oracle
        .check_module_with_inputs(
            &nir,
            "lz4_compress_block",
            &[
                OracleArg::ro_slice(&payload),
                OracleArg::mut_slice(&comp_init),
                OracleArg::arena(8192),
            ],
        )
        .expect("eval lz4_compress_block");
    assert!(comp.report.is_clean(), "UB: {:?}", comp.report.ub_events);
    let comp_len = comp.value.res_ok_scalar().unwrap().as_usize().unwrap();
    assert!(comp_len < payload.len() / 2, "expected >=2x compression");
    let compressed: Vec<u8> = comp.output_slice(1).unwrap();

    let dec_init = vec![0x55u8; payload.len()];
    let decomp = oracle
        .check_module_with_inputs(
            &nir,
            "lz4_decompress_block",
            &[
                OracleArg::ro_slice(&compressed[..comp_len]),
                OracleArg::mut_slice(&dec_init),
            ],
        )
        .expect("eval lz4_decompress_block");
    assert!(
        decomp.report.is_clean(),
        "UB: {:?}",
        decomp.report.ub_events
    );
    assert_eq!(
        decomp.value,
        OracleValue::ResOk(OracleScalar::Usize(payload.len() as u64))
    );
    let restored: Vec<u8> = decomp.output_slice(1).unwrap();
    assert_eq!(restored, payload);
}

#[test]
fn stdlib_core_blake3_zero_ub_and_parity() {
    let nir = load_core_nir("blake3");
    let oracle = UbOracle::new();

    for msg in [
        &b""[..],
        &b"abc"[..],
        &b"Noesis Formal Memory Model v1.0"[..],
    ] {
        let digest_init = [0u8; 32];
        let out = oracle
            .check_module_with_inputs(
                &nir,
                "blake3_hash_short",
                &[OracleArg::ro_slice(msg), OracleArg::mut_slice(&digest_init)],
            )
            .expect("eval blake3_hash_short");
        assert!(out.report.is_clean(), "UB: {:?}", out.report.ub_events);
        assert_eq!(out.value, OracleValue::ResOk(OracleScalar::Usize(32)));
        let got: Vec<u8> = out.output_slice(1).unwrap();
        let expected = blake3_256(msg);
        assert_eq!(got.as_slice(), expected.as_slice());
        if msg == b"abc" {
            assert_eq!(
                digest_to_hex(&expected),
                "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
            );
        }
    }
}

#[test]
fn stdlib_core_utf8_zero_ub_and_parity() {
    let nir = load_core_nir("utf8");
    let oracle = UbOracle::new();

    let text = "Hello Νόησις 中文 🦀!";
    let bytes = text.as_bytes();
    let v_out = oracle
        .check_module_with_inputs(&nir, "utf8_validate", &[OracleArg::ro_slice(bytes)])
        .expect("eval utf8_validate");
    assert!(v_out.report.is_clean(), "UB: {:?}", v_out.report.ub_events);
    assert_eq!(
        v_out.value,
        OracleValue::ResOk(OracleScalar::Usize(bytes.len() as u64))
    );

    let cp_out = oracle
        .check_module_with_inputs(&nir, "utf8_count_codepoints", &[OracleArg::ro_slice(bytes)])
        .expect("eval utf8_count_codepoints");
    assert!(cp_out.report.is_clean());
    assert_eq!(
        cp_out.value,
        OracleValue::ResOk(OracleScalar::Usize(text.chars().count() as u64))
    );

    // Invalid UTF-8 vectors return exact RFC 3629 error codes with 0 UB
    for (bad, exp_err) in [
        (&[0xC0u8, 0x80][..], UTF8_ERR_OVERLONG),
        (&[0xEDu8, 0xA0, 0x80][..], UTF8_ERR_SURROGATE),
        (&[0xF4u8, 0x90, 0x80, 0x80][..], UTF8_ERR_OUT_OF_RANGE),
    ] {
        let e = oracle
            .check_module_with_inputs(&nir, "utf8_validate", &[OracleArg::ro_slice(bad)])
            .expect("eval invalid utf8");
        assert!(e.report.is_clean());
        assert_eq!(e.value, OracleValue::ResErr(OracleScalar::U32(exp_err)));
    }
}

#[test]
fn stdlib_core_q8_tensor_zero_ub_and_parity() {
    let nir = load_core_nir("q8_tensor");
    let oracle = UbOracle::new();
    let jit = JitModule::compile(&nir).expect("JIT compile q8_tensor");

    let query = [1.0_f32, -0.5, 2.0, 0.25];
    let bank: [u8; 12] = [138, 128, 148, 128, 120, 128, 130, 128, 160, 128, 160, 128];
    let scores_init = [0.0_f32; 3];
    let out = oracle
        .check_module_with_inputs(
            &nir,
            "q8_batch_rerank_argmax",
            &[
                OracleArg::ro_slice(&query),
                OracleArg::ro_slice(&bank),
                OracleArg::mut_slice(&scores_init),
                OracleArg::usize(3),
                OracleArg::usize(4),
                OracleArg::f32(0.1),
                OracleArg::f32(-128.0),
            ],
        )
        .expect("eval q8_batch_rerank_argmax");
    assert!(out.report.is_clean(), "UB: {:?}", out.report.ub_events);
    let mut jit_scores = [0.0_f32; 3];
    let jit_arg = jit
        .call_dynamic(
            "q8_batch_rerank_argmax",
            &[
                JitArg::ro_slice(&query),
                JitArg::ro_slice(&bank),
                JitArg::mut_slice(&mut jit_scores),
                JitArg::Usize(3),
                JitArg::Usize(4),
                JitArg::F32(0.1),
                JitArg::F32(-128.0),
            ],
        )
        .expect("jit q8_batch_rerank_argmax");
    assert_eq!(out.value.res_ok_scalar().unwrap().as_usize(), Some(2));
    assert_eq!(
        format!("{jit_arg}"),
        format!(
            "ok({})",
            out.value.res_ok_scalar().unwrap().as_usize().unwrap()
        )
    );
    let scores: Vec<f32> = out.output_slice(2).unwrap();
    for i in 0..3 {
        assert!((scores[i] - jit_scores[i]).abs() < 1e-5);
    }
}

// ============================================================================
// Group C: SoA, `own<T>`, Scoped `split_mut`, Portable SIMD & Total Arithmetic
// ============================================================================

#[test]
fn soa_schemas_own_lifecycle_and_scoped_split_mut_zero_ub() {
    let src = "\
!N2
schema align(64) Particle
  x:f32
  vx:f32
end

fn step_particles %0:soa_mut<Particle> %1:f32 -> f32
  %2:usize = len %0
  col_mut %3:mut<f32> %0 x
  col_ro %4:ro<f32> %0 vx
  for_range %5 0 %2
    %6:f32 = ld %3 %5
    %7:f32 = ld %4 %5
    %8:f32 = fma %7 %1 %6
    st %3 %5 %8
  end
  %9:f32 = reduce_add 0.0 %2 %10
    %11:f32 = ld %3 %10
    yield %11
  ret %9
end

fn own_full_lifecycle %0:usize -> u64
  guard <= 4 %0
  own_alloc align(64) %1:own<u64> %0
  own_mut %2:mut<u64> %1
  for_range %3 0 %0
    %4:u64 = cast u64 %3
    %5:u64 = mul %4 10
    st %2 %3 %5
  end
  own_ro %6:ro<u64> %1
  %7:u64 = reduce_add 0 %0 %8
    %9:u64 = ld %6 %8
    yield %9
  own_move %10:own<u64> %1
  own_free %10
  ret %7
end

fn scoped_split_then_read %0:mut<u64> -> u64
  %1:usize = len %0
  guard <= 2 %1
  for_range %2 1 %1
    split_mut %0 %2 -> %3 %4
    %5:u64 = ld %4 0
    %6:u64 = add %5 1
    st %4 0 %6
  end
  %7:u64 = ld %0 1
  ret %7
end
";
    let sys_mod = parse_sys_noe(src).expect("parse");
    verify_sys_module(&sys_mod).expect("verify");
    let nir = lower_n2_module(&sys_mod).expect("lower");
    let oracle = UbOracle::new();

    // 1. SoA aligned table mutation
    let xs = [1.0_f32, 2.0, 3.0, 4.0];
    let vxs = [0.5_f32, 1.0, 1.5, 2.0];
    let mut x_bytes = Vec::new();
    let mut vx_bytes = Vec::new();
    for &v in &xs {
        x_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &vxs {
        vx_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let soa_out = oracle
        .check_module_with_inputs(
            &nir,
            "step_particles",
            &[
                OracleArg::SoaMut {
                    schema: "Particle".to_string(),
                    cols: vec![
                        ("x".to_string(), ScalarType::F32, x_bytes),
                        ("vx".to_string(), ScalarType::F32, vx_bytes),
                    ],
                    len: 4,
                    col_addrs: None,
                },
                OracleArg::f32(2.0),
            ],
        )
        .expect("eval step_particles");
    assert!(
        soa_out.report.is_clean(),
        "UB: {:?}",
        soa_out.report.ub_events
    );
    let new_xs: Vec<f32> = soa_out.output_soa_col(0, "x").unwrap();
    assert_eq!(new_xs, vec![2.0, 4.0, 6.0, 8.0]);
    assert!((soa_out.value.as_f32().unwrap() - 20.0).abs() < 1e-5);

    // 2. Full `own<T>` lifecycle (write before read -> 0 UB, 0 leaks!)
    let own_out = oracle
        .check_module_with_inputs(&nir, "own_full_lifecycle", &[OracleArg::usize(6)])
        .expect("eval own_full_lifecycle");
    assert!(
        own_out.report.is_clean(),
        "UB: {:?}",
        own_out.report.ub_events
    );
    assert_eq!(own_out.report.allocs_created, 1);
    assert_eq!(own_out.report.allocs_freed, 1);
    assert_eq!(own_out.report.allocs_live_at_exit, 0);
    assert_eq!(own_out.value.as_u64(), Some(150));

    // 3. Loop-scoped `split_mut` restoring parent cleanly after loop exit!
    let arr = [10u64, 20, 30, 40];
    let sp_out = oracle
        .check_module_with_inputs(
            &nir,
            "scoped_split_then_read",
            &[OracleArg::mut_slice(&arr)],
        )
        .expect("eval scoped_split_then_read");
    assert!(
        sp_out.report.is_clean(),
        "UB: {:?}",
        sp_out.report.ub_events
    );
    assert_eq!(sp_out.value.as_u64(), Some(21));
    assert_eq!(sp_out.output_slice::<u64>(0).unwrap(), vec![10, 21, 31, 41]);
}

#[test]
fn portable_simd_and_total_arithmetic_zero_ub_parity() {
    let src = "\
!N2
fn simd_kernel %0:ro<f32> %1:ro<f32> %2:mut<f32> -> f32
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 4 %3
  guard <= 4 %4
  guard <= 4 %5
  %6:vec<f32, 4> = v_load %0 0
  %7:vec<f32, 4> = v_load %1 0
  %8:vec<f32, 4> = v_splat f32 4 2.0
  %9:vec<f32, 4> = v_fma %6 %8 %7
  %10:vec<i32, 4> = v_cmp_gt %9 %7
  %11:vec<f32, 4> = v_select %10 %9 %7
  %12:vec<f32, 4> = v_shuffle %11 %7 0,1,2,3
  v_store %2 0 %12
  %13:f32 = v_hadd %12
  %14:f32 = v_extract %12 1
  %15:f32 = add %13 %14
  ret %15
end

fn total_arith_edge_cases %0:i32 %1:i32 -> i32
  %2:i32 = div %0 %1
  %3:i32 = rem %0 %1
  %4:i32 = shl %0 99
  %5:i32 = clz 0
  %6:i32 = ctz 0
  %7:i32 = add_sat %2 %3
  %8:i32 = add %7 %4
  %9:i32 = add %8 %5
  %10:i32 = add %9 %6
  ret %10
end
";
    let sys_mod = parse_sys_noe(src).expect("parse simd+total");
    verify_sys_module(&sys_mod).expect("verify simd+total");
    let nir = lower_n2_module(&sys_mod).expect("lower simd+total");
    let oracle = UbOracle::new();

    let a = [1.0_f32, -3.0, 2.5, 4.0];
    let b = [0.5_f32, 10.0, 1.0, -2.0];
    let out_init = [0.0_f32; 4];
    let s_out = oracle
        .check_module_with_inputs(
            &nir,
            "simd_kernel",
            &[
                OracleArg::ro_slice(&a),
                OracleArg::ro_slice(&b),
                OracleArg::mut_slice(&out_init),
            ],
        )
        .expect("eval simd_kernel");
    assert!(s_out.report.is_clean(), "UB: {:?}", s_out.report.ub_events);
    assert!(s_out.report.simd_ops_checked >= 8);
    // fma = [2.5, 4.0, 6.0, 6.0]; cmp_gt vs b = [true, false, true, true]
    // select = [2.5, 10.0, 6.0, 6.0]; hadd = 24.5; extract[1] = 10.0 => 34.5
    assert_eq!(
        s_out.output_slice::<f32>(2).unwrap(),
        vec![2.5, 10.0, 6.0, 6.0]
    );
    assert!((s_out.value.as_f32().unwrap() - 34.5).abs() < 1e-5);

    // Total arithmetic: div by 0, INT_MIN / -1, overshift, clz(0)=32, ctz(0)=32 => 0 UB!
    let jit = JitModule::compile(&nir).expect("jit total_arith");
    for &(x, y) in &[(42i32, 0i32), (i32::MIN, -1i32), (7i32, 3i32)] {
        let t_out = oracle
            .check_module_with_inputs(
                &nir,
                "total_arith_edge_cases",
                &[OracleArg::i32(x), OracleArg::i32(y)],
            )
            .expect("eval total_arith");
        assert!(
            t_out.report.is_clean(),
            "UB on ({x}, {y}): {:?}",
            t_out.report.ub_events
        );
        let j_out = jit
            .call_dynamic("total_arith_edge_cases", &[JitArg::I32(x), JitArg::I32(y)])
            .expect("jit total_arith");
        assert_eq!(t_out.value.as_i64(), j_out.as_i64());
    }
}

// ============================================================================
// Group D: Deterministic Detection of EVERY Single `UbKind` on Adversarial NIR
// ============================================================================

fn single_fn_nir(func: NirFunction) -> NirModule {
    NirModule {
        dialect: NirDialect::SystemsN2,
        schemas: Vec::new(),
        cells: Vec::new(),
        extern_fns: Vec::new(),
        functions: vec![func],
        entry: Some(0),
    }
}

#[test]
fn ub_detects_out_of_bounds_scalar_and_simd_and_q8() {
    let oracle = UbOracle::new();

    // 1. Scalar `SliceLoad` OOB (idx == len)
    let mod_ld = single_fn_nir(NirFunction {
        name: "oob_ld".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::RoSlice(ScalarType::U64),
        }],
        ret_type: NirType::Scalar(ScalarType::U64),
        total_arith: false,
        value_types: vec![
            NirType::RoSlice(ScalarType::U64),
            NirType::Scalar(ScalarType::U64),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![NirInst::SliceLoad {
                dst: ValueId(1),
                slice: ValueId(0),
                index: NirOperand::Const(NirConst::Usize(4)),
            }],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(1)))),
        }],
        loop_hints: vec![],
    });
    let r1 = oracle
        .check_module_with_inputs(&mod_ld, "oob_ld", &[OracleArg::ro_slice(&[1u64, 2, 3, 4])])
        .expect("eval oob_ld");
    assert!(!r1.report.is_clean());
    assert_eq!(r1.report.ub_events[0].kind, UbKind::OutOfBounds);

    // 2. Scalar `SliceStore` OOB
    let mod_st = single_fn_nir(NirFunction {
        name: "oob_st".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::MutSlice(ScalarType::U32),
        }],
        ret_type: NirType::Void,
        total_arith: false,
        value_types: vec![NirType::MutSlice(ScalarType::U32)],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![NirInst::SliceStore {
                slice: ValueId(0),
                index: NirOperand::Const(NirConst::Usize(3)),
                value: NirOperand::Const(NirConst::U32(99)),
            }],
            terminator: NirTerminator::Return(None),
        }],
        loop_hints: vec![],
    });
    let r2 = oracle
        .check_module_with_inputs(&mod_st, "oob_st", &[OracleArg::mut_slice(&[1u32, 2])])
        .expect("eval oob_st");
    assert_eq!(r2.report.ub_events[0].kind, UbKind::OutOfBounds);

    // 3. SIMD `VLoad` tail OOB: `idx = 2, L = 4` on `len = 5` (`2 + 4 = 6 > 5`)!
    let mod_vld = single_fn_nir(NirFunction {
        name: "oob_vload".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::RoSlice(ScalarType::F32),
        }],
        ret_type: NirType::Scalar(ScalarType::F32),
        total_arith: false,
        value_types: vec![
            NirType::RoSlice(ScalarType::F32),
            NirType::Vec(ScalarType::F32, 4),
            NirType::Scalar(ScalarType::F32),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::VLoad {
                    dst: ValueId(1),
                    slice: ValueId(0),
                    index: NirOperand::Const(NirConst::Usize(2)),
                },
                NirInst::VExtract {
                    dst: ValueId(2),
                    vec: NirOperand::Value(ValueId(1)),
                    lane: 0,
                },
            ],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(2)))),
        }],
        loop_hints: vec![],
    });
    let r3 = oracle
        .check_module_with_inputs(
            &mod_vld,
            "oob_vload",
            &[OracleArg::ro_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0])],
        )
        .expect("eval oob_vload");
    assert_eq!(r3.report.ub_events[0].kind, UbKind::OutOfBounds);

    // 4. SIMD `VStore` tail OOB: `idx = 1, L = 4` on `len = 4` (`1 + 4 = 5 > 4`)!
    let mod_vst = single_fn_nir(NirFunction {
        name: "oob_vstore".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::MutSlice(ScalarType::I32),
        }],
        ret_type: NirType::Void,
        total_arith: false,
        value_types: vec![
            NirType::MutSlice(ScalarType::I32),
            NirType::Vec(ScalarType::I32, 4),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::VSplat {
                    dst: ValueId(1),
                    value: NirOperand::Const(NirConst::I32(7)),
                },
                NirInst::VStore {
                    slice: ValueId(0),
                    index: NirOperand::Const(NirConst::Usize(1)),
                    value: NirOperand::Value(ValueId(1)),
                },
            ],
            terminator: NirTerminator::Return(None),
        }],
        loop_hints: vec![],
    });
    let r4 = oracle
        .check_module_with_inputs(&mod_vst, "oob_vstore", &[OracleArg::mut_slice(&[0i32; 4])])
        .expect("eval oob_vstore");
    assert_eq!(r4.report.ub_events[0].kind, UbKind::OutOfBounds);

    // 5. `@Q8` `Q8Load` OOB
    let mod_q8 = NirModule {
        dialect: NirDialect::SystemsN2,
        schemas: vec![],
        cells: vec![ReflexCell {
            id: 0,
            rows: 2,
            cols: 2,
            scale: 1.0,
            bias: 0.0,
            weights: vec![1, 2, 3, 4],
        }],
        extern_fns: vec![],
        functions: vec![NirFunction {
            name: "oob_q8".to_string(),
            params: vec![],
            ret_type: NirType::Scalar(ScalarType::F32),
            total_arith: false,
            value_types: vec![NirType::Scalar(ScalarType::F32)],
            slots: vec![],
            blocks: vec![NirBlock {
                id: BlockId(0),
                insts: vec![NirInst::Q8Load {
                    dst: ValueId(0),
                    cell_id: 0,
                    row: NirOperand::Const(NirConst::Usize(2)),
                    col: NirOperand::Const(NirConst::Usize(0)),
                }],
                terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(0)))),
            }],
            loop_hints: vec![],
        }],
        entry: Some(0),
    };
    let r5 = oracle
        .check_module_with_inputs(&mod_q8, "oob_q8", &[])
        .expect("eval oob_q8");
    assert_eq!(r5.report.ub_events[0].kind, UbKind::OutOfBounds);
}

#[test]
fn ub_detects_uninitialized_read_arena_own_and_slot() {
    let oracle = UbOracle::new();

    // 1. Reading freshly `arena_alloc` bytes before writing!
    let mod_arena = single_fn_nir(NirFunction {
        name: "uninit_arena".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::Arena,
        }],
        ret_type: NirType::Scalar(ScalarType::U64),
        total_arith: false,
        value_types: vec![
            NirType::Arena,
            NirType::MutSlice(ScalarType::U64),
            NirType::Scalar(ScalarType::U64),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::ArenaAlloc {
                    dst: ValueId(1),
                    arena: ValueId(0),
                    count: NirOperand::Const(NirConst::Usize(8)),
                    align: Some(64),
                },
                NirInst::SliceLoad {
                    dst: ValueId(2),
                    slice: ValueId(1),
                    index: NirOperand::Const(NirConst::Usize(0)),
                },
            ],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(2)))),
        }],
        loop_hints: vec![],
    });
    let r1 = oracle
        .check_module_with_inputs(&mod_arena, "uninit_arena", &[OracleArg::arena(1024)])
        .expect("eval uninit_arena");
    assert_eq!(r1.report.ub_events[0].kind, UbKind::UninitializedRead);

    // 2. Reading freshly `own_alloc` bytes before writing (default strict mode)!
    let mod_own = single_fn_nir(NirFunction {
        name: "uninit_own".to_string(),
        params: vec![],
        ret_type: NirType::Scalar(ScalarType::U64),
        total_arith: false,
        value_types: vec![
            NirType::Own(ScalarType::U64),
            NirType::RoSlice(ScalarType::U64),
            NirType::Scalar(ScalarType::U64),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::OwnAlloc {
                    dst: ValueId(0),
                    count: NirOperand::Const(NirConst::Usize(4)),
                    align: None,
                },
                NirInst::OwnRo {
                    dst: ValueId(1),
                    owner: ValueId(0),
                },
                NirInst::SliceLoad {
                    dst: ValueId(2),
                    slice: ValueId(1),
                    index: NirOperand::Const(NirConst::Usize(0)),
                },
                NirInst::OwnFree { owner: ValueId(0) },
            ],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(2)))),
        }],
        loop_hints: vec![],
    });
    let r2 = oracle
        .check_module_with_inputs(&mod_own, "uninit_own", &[])
        .expect("eval uninit_own");
    assert_eq!(r2.report.ub_events[0].kind, UbKind::UninitializedRead);

    // With hardened `zero_init_own_alloc = true`, the exact same NIR passes cleanly with 0!
    let hardened = UbOracle::new().with_zero_init_own_alloc(true);
    let r2_hard = hardened
        .check_module_with_inputs(&mod_own, "uninit_own", &[])
        .expect("eval hardened own");
    assert!(r2_hard.report.is_clean());
    assert_eq!(r2_hard.value.as_u64(), Some(0));

    // 3. Reading uninitialized local stack slot
    let mod_slot = single_fn_nir(NirFunction {
        name: "uninit_slot".to_string(),
        params: vec![],
        ret_type: NirType::Scalar(ScalarType::I32),
        total_arith: false,
        value_types: vec![NirType::Scalar(ScalarType::I32)],
        slots: vec![NirSlot {
            id: SlotId(0),
            ty: NirType::Scalar(ScalarType::I32),
        }],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![NirInst::SlotLoad {
                dst: ValueId(0),
                slot: SlotId(0),
            }],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(0)))),
        }],
        loop_hints: vec![],
    });
    let r3 = oracle
        .check_module_with_inputs(&mod_slot, "uninit_slot", &[])
        .expect("eval uninit_slot");
    assert_eq!(r3.report.ub_events[0].kind, UbKind::UninitializedRead);
}

#[test]
fn ub_detects_use_after_free_and_use_after_move() {
    let oracle = UbOracle::new();

    // 1. Dangling borrow load after `own_free`
    let mod_uaf = single_fn_nir(NirFunction {
        name: "uaf_borrow".to_string(),
        params: vec![],
        ret_type: NirType::Scalar(ScalarType::U64),
        total_arith: false,
        value_types: vec![
            NirType::Own(ScalarType::U64),
            NirType::MutSlice(ScalarType::U64),
            NirType::Scalar(ScalarType::U64),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::OwnAlloc {
                    dst: ValueId(0),
                    count: NirOperand::Const(NirConst::Usize(4)),
                    align: None,
                },
                NirInst::OwnMut {
                    dst: ValueId(1),
                    owner: ValueId(0),
                },
                NirInst::SliceStore {
                    slice: ValueId(1),
                    index: NirOperand::Const(NirConst::Usize(0)),
                    value: NirOperand::Const(NirConst::U64(1234)),
                },
                NirInst::OwnFree { owner: ValueId(0) },
                NirInst::SliceLoad {
                    dst: ValueId(2),
                    slice: ValueId(1),
                    index: NirOperand::Const(NirConst::Usize(0)),
                },
            ],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(2)))),
        }],
        loop_hints: vec![],
    });
    let r1 = oracle
        .check_module_with_inputs(&mod_uaf, "uaf_borrow", &[])
        .expect("eval uaf_borrow");
    assert_eq!(r1.report.ub_events[0].kind, UbKind::UseAfterFree);

    // 2. Borrow after `own_move` (use-after-move)
    let mod_uam = single_fn_nir(NirFunction {
        name: "uam_owner".to_string(),
        params: vec![],
        ret_type: NirType::Void,
        total_arith: false,
        value_types: vec![
            NirType::Own(ScalarType::U64),
            NirType::Own(ScalarType::U64),
            NirType::RoSlice(ScalarType::U64),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::OwnAlloc {
                    dst: ValueId(0),
                    count: NirOperand::Const(NirConst::Usize(2)),
                    align: None,
                },
                NirInst::OwnMove {
                    dst: ValueId(1),
                    src: ValueId(0),
                },
                NirInst::OwnRo {
                    dst: ValueId(2),
                    owner: ValueId(0),
                },
                NirInst::OwnFree { owner: ValueId(1) },
            ],
            terminator: NirTerminator::Return(None),
        }],
        loop_hints: vec![],
    });
    let r2 = oracle
        .check_module_with_inputs(&mod_uam, "uam_owner", &[])
        .expect("eval uam_owner");
    assert_eq!(r2.report.ub_events[0].kind, UbKind::UseAfterFree);
}

#[test]
fn ub_detects_double_free() {
    let oracle = UbOracle::new();

    let mod_df = single_fn_nir(NirFunction {
        name: "double_free".to_string(),
        params: vec![],
        ret_type: NirType::Void,
        total_arith: false,
        value_types: vec![NirType::Own(ScalarType::U64)],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::OwnAlloc {
                    dst: ValueId(0),
                    count: NirOperand::Const(NirConst::Usize(4)),
                    align: None,
                },
                NirInst::OwnFree { owner: ValueId(0) },
                NirInst::OwnFree { owner: ValueId(0) },
            ],
            terminator: NirTerminator::Return(None),
        }],
        loop_hints: vec![],
    });
    let res = oracle
        .check_module_with_inputs(&mod_df, "double_free", &[])
        .expect("eval double_free");
    assert_eq!(res.report.ub_events[0].kind, UbKind::DoubleFree);
}

#[test]
fn ub_detects_memory_leak() {
    let oracle = UbOracle::new();

    let mod_leak = single_fn_nir(NirFunction {
        name: "leak_own".to_string(),
        params: vec![],
        ret_type: NirType::Void,
        total_arith: false,
        value_types: vec![NirType::Own(ScalarType::F32)],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![NirInst::OwnAlloc {
                dst: ValueId(0),
                count: NirOperand::Const(NirConst::Usize(16)),
                align: Some(64),
            }],
            terminator: NirTerminator::Return(None),
        }],
        loop_hints: vec![],
    });
    let res = oracle
        .check_module_with_inputs(&mod_leak, "leak_own", &[])
        .expect("eval leak_own");
    assert!(!res.report.is_clean());
    assert_eq!(res.report.allocs_created, 1);
    assert_eq!(res.report.allocs_freed, 0);
    assert_eq!(res.report.allocs_live_at_exit, 1);
    assert_eq!(res.report.ub_events[0].kind, UbKind::MemoryLeak);
}

#[test]
fn ub_detects_aliasing_violation_split_parent_call_and_stacked_borrows() {
    let oracle = UbOracle::new();

    // 1. Touching parent `%0` after `split_mut %0 2 -> %1 %2`!
    let mod_split = single_fn_nir(NirFunction {
        name: "touch_split_parent".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::MutSlice(ScalarType::U64),
        }],
        ret_type: NirType::Scalar(ScalarType::U64),
        total_arith: false,
        value_types: vec![
            NirType::MutSlice(ScalarType::U64),
            NirType::MutSlice(ScalarType::U64),
            NirType::MutSlice(ScalarType::U64),
            NirType::Scalar(ScalarType::U64),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::SplitMut {
                    src: ValueId(0),
                    mid: NirOperand::Const(NirConst::Usize(2)),
                    left: ValueId(1),
                    right: ValueId(2),
                },
                NirInst::SliceStore {
                    slice: ValueId(1),
                    index: NirOperand::Const(NirConst::Usize(0)),
                    value: NirOperand::Const(NirConst::U64(42)),
                },
                NirInst::SliceLoad {
                    dst: ValueId(3),
                    slice: ValueId(0),
                    index: NirOperand::Const(NirConst::Usize(0)),
                },
            ],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(3)))),
        }],
        loop_hints: vec![],
    });
    let r1 = oracle
        .check_module_with_inputs(
            &mod_split,
            "touch_split_parent",
            &[OracleArg::mut_slice(&[1u64, 2, 3, 4])],
        )
        .expect("eval touch_split_parent");
    assert_eq!(r1.report.ub_events[0].kind, UbKind::AliasingViolation);

    // 2. Passing overlapping `mut<T>` + `ro<T>` to a callee (`call callee %0 %0`)
    let mod_call_alias = NirModule {
        dialect: NirDialect::SystemsN2,
        schemas: vec![],
        cells: vec![],
        extern_fns: vec![],
        functions: vec![
            NirFunction {
                name: "callee".to_string(),
                params: vec![
                    NirParam {
                        value: ValueId(0),
                        ty: NirType::MutSlice(ScalarType::U64),
                    },
                    NirParam {
                        value: ValueId(1),
                        ty: NirType::RoSlice(ScalarType::U64),
                    },
                ],
                ret_type: NirType::Scalar(ScalarType::U64),
                total_arith: false,
                value_types: vec![
                    NirType::MutSlice(ScalarType::U64),
                    NirType::RoSlice(ScalarType::U64),
                    NirType::Scalar(ScalarType::U64),
                ],
                slots: vec![],
                blocks: vec![NirBlock {
                    id: BlockId(0),
                    insts: vec![NirInst::SliceLoad {
                        dst: ValueId(2),
                        slice: ValueId(1),
                        index: NirOperand::Const(NirConst::Usize(0)),
                    }],
                    terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(2)))),
                }],
                loop_hints: vec![],
            },
            NirFunction {
                name: "caller".to_string(),
                params: vec![NirParam {
                    value: ValueId(0),
                    ty: NirType::MutSlice(ScalarType::U64),
                }],
                ret_type: NirType::Scalar(ScalarType::U64),
                total_arith: false,
                value_types: vec![
                    NirType::MutSlice(ScalarType::U64),
                    NirType::Scalar(ScalarType::U64),
                ],
                slots: vec![],
                blocks: vec![NirBlock {
                    id: BlockId(0),
                    insts: vec![NirInst::Call {
                        dst: Some(ValueId(1)),
                        callee: "callee".to_string(),
                        args: vec![NirOperand::Value(ValueId(0)), NirOperand::Value(ValueId(0))],
                    }],
                    terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(1)))),
                }],
                loop_hints: vec![],
            },
        ],
        entry: Some(1),
    };
    let r2 = oracle
        .check_module_with_inputs(
            &mod_call_alias,
            "caller",
            &[OracleArg::mut_slice(&[10u64, 20])],
        )
        .expect("eval call alias");
    assert_eq!(r2.report.ub_events[0].kind, UbKind::AliasingViolation);

    // 3. Entry-boundary aliased caller slices (`OracleArg::AliasedSlice`)
    let r3 = oracle
        .check_module_with_inputs(
            &mod_call_alias,
            "callee",
            &[
                OracleArg::mut_slice(&[10u64, 20]),
                OracleArg::AliasedSlice {
                    existing_arg_index: 0,
                    is_mut: false,
                },
            ],
        )
        .expect("eval entry alias");
    assert_eq!(r3.report.ub_events[0].kind, UbKind::AliasingViolation);

    // 4. Stacked Borrows revocation: `own_ro %r1` -> `own_mut %m1` -> write `%m1` -> read `%r1`!
    let mod_sb = single_fn_nir(NirFunction {
        name: "stacked_borrows_conflict".to_string(),
        params: vec![],
        ret_type: NirType::Scalar(ScalarType::U64),
        total_arith: false,
        value_types: vec![
            NirType::Own(ScalarType::U64),
            NirType::MutSlice(ScalarType::U64),
            NirType::RoSlice(ScalarType::U64),
            NirType::MutSlice(ScalarType::U64),
            NirType::Scalar(ScalarType::U64),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::OwnAlloc {
                    dst: ValueId(0),
                    count: NirOperand::Const(NirConst::Usize(2)),
                    align: None,
                },
                NirInst::OwnMut {
                    dst: ValueId(1),
                    owner: ValueId(0),
                },
                NirInst::SliceStore {
                    slice: ValueId(1),
                    index: NirOperand::Const(NirConst::Usize(0)),
                    value: NirOperand::Const(NirConst::U64(1)),
                },
                NirInst::OwnRo {
                    dst: ValueId(2),
                    owner: ValueId(0),
                },
                NirInst::OwnMut {
                    dst: ValueId(3),
                    owner: ValueId(0),
                },
                NirInst::SliceStore {
                    slice: ValueId(3),
                    index: NirOperand::Const(NirConst::Usize(0)),
                    value: NirOperand::Const(NirConst::U64(2)),
                },
                // Reading revoked `%v2` (`own_ro`) after `%v3` (`own_mut`) popped it!
                NirInst::SliceLoad {
                    dst: ValueId(4),
                    slice: ValueId(2),
                    index: NirOperand::Const(NirConst::Usize(0)),
                },
                NirInst::OwnFree { owner: ValueId(0) },
            ],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(4)))),
        }],
        loop_hints: vec![],
    });
    let r4 = oracle
        .check_module_with_inputs(&mod_sb, "stacked_borrows_conflict", &[])
        .expect("eval stacked_borrows_conflict");
    assert_eq!(r4.report.ub_events[0].kind, UbKind::AliasingViolation);
}

#[test]
fn ub_detects_readonly_write_slice_vstore_split_and_soa() {
    let oracle = UbOracle::new();

    // 1. Scalar `SliceStore` into `ro<u64>`
    let mod_ro_st = single_fn_nir(NirFunction {
        name: "ro_store".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::RoSlice(ScalarType::U64),
        }],
        ret_type: NirType::Void,
        total_arith: false,
        value_types: vec![NirType::RoSlice(ScalarType::U64)],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![NirInst::SliceStore {
                slice: ValueId(0),
                index: NirOperand::Const(NirConst::Usize(0)),
                value: NirOperand::Const(NirConst::U64(99)),
            }],
            terminator: NirTerminator::Return(None),
        }],
        loop_hints: vec![],
    });
    let r1 = oracle
        .check_module_with_inputs(&mod_ro_st, "ro_store", &[OracleArg::ro_slice(&[1u64, 2])])
        .expect("eval ro_store");
    assert_eq!(r1.report.ub_events[0].kind, UbKind::ReadOnlyWrite);

    // 2. SIMD `VStore` into `ro<f32>`
    let mod_ro_vst = single_fn_nir(NirFunction {
        name: "ro_vstore".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::RoSlice(ScalarType::F32),
        }],
        ret_type: NirType::Void,
        total_arith: false,
        value_types: vec![
            NirType::RoSlice(ScalarType::F32),
            NirType::Vec(ScalarType::F32, 4),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                NirInst::VSplat {
                    dst: ValueId(1),
                    value: NirOperand::Const(NirConst::F32(1.0)),
                },
                NirInst::VStore {
                    slice: ValueId(0),
                    index: NirOperand::Const(NirConst::Usize(0)),
                    value: NirOperand::Value(ValueId(1)),
                },
            ],
            terminator: NirTerminator::Return(None),
        }],
        loop_hints: vec![],
    });
    let r2 = oracle
        .check_module_with_inputs(
            &mod_ro_vst,
            "ro_vstore",
            &[OracleArg::ro_slice(&[0.0f32; 4])],
        )
        .expect("eval ro_vstore");
    assert_eq!(r2.report.ub_events[0].kind, UbKind::ReadOnlyWrite);

    // 3. `SplitMut` on `ro<u64>`
    let mod_ro_split = single_fn_nir(NirFunction {
        name: "ro_split".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::RoSlice(ScalarType::U64),
        }],
        ret_type: NirType::Void,
        total_arith: false,
        value_types: vec![
            NirType::RoSlice(ScalarType::U64),
            NirType::MutSlice(ScalarType::U64),
            NirType::MutSlice(ScalarType::U64),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![NirInst::SplitMut {
                src: ValueId(0),
                mid: NirOperand::Const(NirConst::Usize(1)),
                left: ValueId(1),
                right: ValueId(2),
            }],
            terminator: NirTerminator::Return(None),
        }],
        loop_hints: vec![],
    });
    let r3 = oracle
        .check_module_with_inputs(
            &mod_ro_split,
            "ro_split",
            &[OracleArg::ro_slice(&[1u64, 2])],
        )
        .expect("eval ro_split");
    assert_eq!(r3.report.ub_events[0].kind, UbKind::ReadOnlyWrite);

    // 4. `ColMut` on `soa_ro<Row>`
    let mod_soa_ro = NirModule {
        dialect: NirDialect::SystemsN2,
        schemas: vec![NirSchema {
            name: "Row".to_string(),
            align: None,
            fields: vec![NirSchemaField {
                name: "x".to_string(),
                ty: ScalarType::U64,
            }],
        }],
        cells: vec![],
        extern_fns: vec![],
        functions: vec![NirFunction {
            name: "bad_col_mut".to_string(),
            params: vec![NirParam {
                value: ValueId(0),
                ty: NirType::SoaRo("Row".to_string()),
            }],
            ret_type: NirType::Void,
            total_arith: false,
            value_types: vec![
                NirType::SoaRo("Row".to_string()),
                NirType::MutSlice(ScalarType::U64),
            ],
            slots: vec![],
            blocks: vec![NirBlock {
                id: BlockId(0),
                insts: vec![NirInst::ColMut {
                    dst: ValueId(1),
                    table: ValueId(0),
                    field: "x".to_string(),
                }],
                terminator: NirTerminator::Return(None),
            }],
            loop_hints: vec![],
        }],
        entry: Some(0),
    };
    let r4 = oracle
        .check_module_with_inputs(
            &mod_soa_ro,
            "bad_col_mut",
            &[OracleArg::SoaRo {
                schema: "Row".to_string(),
                cols: vec![(
                    "x".to_string(),
                    ScalarType::U64,
                    1u64.to_le_bytes().to_vec(),
                )],
                len: 1,
                col_addrs: None,
            }],
        )
        .expect("eval bad_col_mut");
    assert_eq!(r4.report.ub_events[0].kind, UbKind::ReadOnlyWrite);
}

#[test]
fn ub_detects_misaligned_access_natural_and_explicit_align() {
    let oracle = UbOracle::new();

    // 1. Natural alignment violation: `u64` at odd address `0x1000_0002` (not 8-byte aligned)
    let mod_ld = single_fn_nir(NirFunction {
        name: "load_u64".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::RoSlice(ScalarType::U64),
        }],
        ret_type: NirType::Scalar(ScalarType::U64),
        total_arith: false,
        value_types: vec![
            NirType::RoSlice(ScalarType::U64),
            NirType::Scalar(ScalarType::U64),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![NirInst::SliceLoad {
                dst: ValueId(1),
                slice: ValueId(0),
                index: NirOperand::Const(NirConst::Usize(0)),
            }],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(1)))),
        }],
        loop_hints: vec![],
    });
    let r1 = oracle
        .check_module_with_inputs(
            &mod_ld,
            "load_u64",
            &[OracleArg::ro_slice_aligned(&[42u64], 8, Some(0x1000_0002))],
        )
        .expect("eval misaligned natural");
    assert_eq!(r1.report.ub_events[0].kind, UbKind::MisalignedAccess);

    // 2. Explicit `align(64)` contract violation (32-byte aligned address `0x1000_0020`)
    let r2 = oracle
        .check_module_with_inputs(
            &mod_ld,
            "load_u64",
            &[OracleArg::ro_slice_aligned(&[42u64], 64, Some(0x1000_0020))],
        )
        .expect("eval misaligned align(64)");
    assert_eq!(r2.report.ub_events[0].kind, UbKind::MisalignedAccess);

    // 3. Explicit `schema align(64)` column misaligned at `0x1000_0010` (16B aligned)
    let src = "\
!N2
schema align(64) AlignedRow
  v:f32
end
fn read_row %0:soa_ro<AlignedRow> -> f32
  %1:usize = len %0
  guard <= 1 %1
  col_ro %2:ro<f32> %0 v
  %3:f32 = ld %2 0
  ret %3
end
";
    let nir = lower_source_to_nir(src).expect("lower aligned schema");
    let r3 = oracle
        .check_module_with_inputs(
            &nir,
            "read_row",
            &[OracleArg::SoaRo {
                schema: "AlignedRow".to_string(),
                cols: vec![(
                    "v".to_string(),
                    ScalarType::F32,
                    3.5_f32.to_le_bytes().to_vec(),
                )],
                len: 1,
                col_addrs: Some(vec![0x1000_0010]),
            }],
        )
        .expect("eval misaligned schema");
    assert_eq!(r3.report.ub_events[0].kind, UbKind::MisalignedAccess);
}

#[test]
fn ub_detects_invalid_bool_byte() {
    let oracle = UbOracle::new();

    let mod_bool = single_fn_nir(NirFunction {
        name: "load_bool".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::RoSlice(ScalarType::Bool),
        }],
        ret_type: NirType::Scalar(ScalarType::Bool),
        total_arith: false,
        value_types: vec![
            NirType::RoSlice(ScalarType::Bool),
            NirType::Scalar(ScalarType::Bool),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![NirInst::SliceLoad {
                dst: ValueId(1),
                slice: ValueId(0),
                index: NirOperand::Const(NirConst::Usize(0)),
            }],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(1)))),
        }],
        loop_hints: vec![],
    });

    // Valid bytes 0x00 and 0x01 succeed cleanly
    for &valid in &[0u8, 1u8] {
        let ok = oracle
            .check_module_with_inputs(
                &mod_bool,
                "load_bool",
                &[OracleArg::RawSlice {
                    elem: ScalarType::Bool,
                    states: vec![InitState::Init(valid)],
                    is_mut: false,
                    required_align: 1,
                    base_addr: None,
                }],
            )
            .expect("eval valid bool");
        assert!(ok.report.is_clean());
        assert_eq!(ok.value.as_bool(), Some(valid == 1));
    }

    // Corrupt bytes 0x02 and 0xFF MUST trigger `UbKind::InvalidBool`!
    for &corrupt in &[2u8, 0xFFu8] {
        let bad = oracle
            .check_module_with_inputs(
                &mod_bool,
                "load_bool",
                &[OracleArg::RawSlice {
                    elem: ScalarType::Bool,
                    states: vec![InitState::Init(corrupt)],
                    is_mut: false,
                    required_align: 1,
                    base_addr: None,
                }],
            )
            .expect("eval corrupt bool");
        assert!(!bad.report.is_clean());
        assert_eq!(bad.report.ub_events[0].kind, UbKind::InvalidBool);
    }
}

// ============================================================================
// Group E: Vector-Clock Concurrency & Atomic Ordering Data-Race Detection
// ============================================================================

#[test]
fn vector_clock_catches_unsynchronized_races_and_relaxed_publication() {
    // 1. Unsynchronized Write-Write race
    {
        let mut s = ConcurrentOracleSession::new();
        let main = s.main_thread();
        let (_aid, buf) = s.create_shared_buffer(&[0u64; 4]);
        let t1 = s.fork(main);
        let t2 = s.fork(main);
        s.thread_store(t1, buf, 1, 100u64);
        s.thread_store(t2, buf, 1, 200u64);
        assert!(s.report.has_ub(UbKind::DataRace));
    }

    // 2. Unsynchronized Read-After-Write race
    {
        let mut s = ConcurrentOracleSession::new();
        let main = s.main_thread();
        let (_aid, buf) = s.create_shared_buffer(&[0u64; 4]);
        let t1 = s.fork(main);
        let t2 = s.fork(main);
        s.thread_store(t1, buf, 2, 777u64);
        let _ = s.thread_load::<u64>(t2, buf, 2);
        assert!(s.report.has_ub(UbKind::DataRace));
    }

    // 3. Unsynchronized Write-After-Read race
    {
        let mut s = ConcurrentOracleSession::new();
        let main = s.main_thread();
        let (_aid, buf) = s.create_shared_buffer(&[55u64; 4]);
        let t1 = s.fork(main);
        let t2 = s.fork(main);
        let _ = s.thread_load::<u64>(t1, buf, 0);
        s.thread_store(t2, buf, 0, 99u64);
        assert!(s.report.has_ub(UbKind::DataRace));
    }

    // 4. `Relaxed` atomic store + `Relaxed` atomic load does NOT synchronize payload!
    {
        let mut s = ConcurrentOracleSession::new();
        let main = s.main_thread();
        let (_aid, payload) = s.create_shared_buffer(&[0u64; 1]);
        let flag = s.create_atomic(0);
        let producer = s.fork(main);
        let consumer = s.fork(main);

        s.thread_store(producer, payload, 0, 0xCAFE_BABEu64);
        s.atomic_store(producer, flag, 1, MemOrder::Relaxed);

        assert_eq!(s.atomic_load(consumer, flag, MemOrder::Relaxed), Some(1));
        let _ = s.thread_load::<u64>(consumer, payload, 0);
        assert!(
            s.report.has_ub(UbKind::DataRace),
            "Relaxed store/load must NOT establish happens-before"
        );
    }

    // 5. `AcqRel` store + `Relaxed` load STILL races (missing acquire side!)
    {
        let mut s = ConcurrentOracleSession::new();
        let main = s.main_thread();
        let (_aid, payload) = s.create_shared_buffer(&[0u64; 1]);
        let flag = s.create_atomic(0);
        let producer = s.fork(main);
        let consumer = s.fork(main);

        s.thread_store(producer, payload, 0, 42u64);
        s.atomic_store(producer, flag, 1, MemOrder::AcqRel);

        assert_eq!(s.atomic_load(consumer, flag, MemOrder::Relaxed), Some(1));
        let _ = s.thread_load::<u64>(consumer, payload, 0);
        assert!(
            s.report.has_ub(UbKind::DataRace),
            "Relaxed load must NOT acquire release clock"
        );
    }
}

#[test]
fn vector_clock_accepts_acq_rel_seq_cst_release_sequence_and_split_mut() {
    // 1. `AcqRel` Release-Acquire publication -> 0 UB!
    {
        let mut s = ConcurrentOracleSession::new();
        let main = s.main_thread();
        let (_aid, payload) = s.create_shared_buffer(&[0u64; 2]);
        let ready = s.create_atomic(0);
        let producer = s.fork(main);
        let consumer = s.fork(main);

        s.thread_store(producer, payload, 0, 12345u64);
        s.thread_store(producer, payload, 1, 67890u64);
        s.atomic_store(producer, ready, 1, MemOrder::AcqRel);

        assert_eq!(s.atomic_load(consumer, ready, MemOrder::AcqRel), Some(1));
        assert_eq!(s.thread_load::<u64>(consumer, payload, 0), Some(12345));
        assert_eq!(s.thread_load::<u64>(consumer, payload, 1), Some(67890));
        s.join(main, producer);
        s.join(main, consumer);
        assert!(s.report.is_clean(), "UB: {:?}", s.report.ub_events);
        assert_eq!(s.report.atomic_ops_checked, 2);
    }

    // 2. `SeqCst` CAS handoff -> 0 UB!
    {
        let mut s = ConcurrentOracleSession::new();
        let main = s.main_thread();
        let (_aid, payload) = s.create_shared_buffer(&[0u64; 1]);
        let lock = s.create_atomic(0);
        let t1 = s.fork(main);
        let t2 = s.fork(main);

        s.thread_store(t1, payload, 0, 999u64);
        assert_eq!(s.atomic_cas(t1, lock, 0, 1, MemOrder::SeqCst), Some(Ok(0)));
        assert_eq!(s.atomic_cas(t2, lock, 1, 2, MemOrder::SeqCst), Some(Ok(1)));
        assert_eq!(s.thread_load::<u64>(t2, payload, 0), Some(999));
        s.thread_store(t2, payload, 0, 1000u64);
        s.join(main, t1);
        s.join(main, t2);
        assert_eq!(s.thread_load::<u64>(main, payload, 0), Some(1000));
        assert!(s.report.is_clean(), "UB: {:?}", s.report.ub_events);
    }

    // 3. C++20/Rust Release Sequence (`AcqRel` store -> `Relaxed` RMW -> `AcqRel` load) -> 0 UB!
    {
        let mut s = ConcurrentOracleSession::new();
        let main = s.main_thread();
        let (_aid, payload) = s.create_shared_buffer(&[0u64; 1]);
        let seq = s.create_atomic(0);
        let t1 = s.fork(main);
        let t2 = s.fork(main);
        let t3 = s.fork(main);

        s.thread_store(t1, payload, 0, 0xABCDu64);
        s.atomic_store(t1, seq, 1, MemOrder::AcqRel);
        assert_eq!(
            s.atomic_rmw(t2, seq, AtomicRmwOp::Add, 1, MemOrder::Relaxed),
            Some(1)
        );
        assert_eq!(s.atomic_load(t3, seq, MemOrder::AcqRel), Some(2));
        assert_eq!(s.thread_load::<u64>(t3, payload, 0), Some(0xABCD));
        assert!(s.report.is_clean(), "UB: {:?}", s.report.ub_events);
    }

    // 4. Disjoint `split_mut` halves mutated concurrently across threads + join -> 0 UB!
    {
        let mut s = ConcurrentOracleSession::new();
        let main = s.main_thread();
        let (_aid, buf) = s.create_shared_buffer(&[1u64, 2, 3, 4]);
        let (left, right) = s.split_mut(buf, 8, 2).expect("split_mut");
        let t1 = s.fork(main);
        let t2 = s.fork(main);
        s.thread_store(t1, left, 0, 10u64);
        s.thread_store(t1, left, 1, 20u64);
        s.thread_store(t2, right, 0, 30u64);
        s.thread_store(t2, right, 1, 40u64);
        s.join(main, t1);
        s.join(main, t2);
        assert!(s.report.is_clean(), "UB: {:?}", s.report.ub_events);
    }
}

#[test]
fn nir_par_for_automatic_race_detection_clean_vs_racy() {
    let oracle = UbOracle::new();

    // 1. Clean injective `par_for` writing disjoint `out[i] = in[i] * 2` -> 0 UB!
    let clean_src = "\
!N2
fn par_double %0:ro<u64> %1:mut<u64> -> void
  %2:usize = len %0
  %3:usize = len %1
  guard <= %2 %3
  par_for %4 0 %2
    %5:u64 = ld %0 %4
    %6:u64 = mul %5 2
    st %1 %4 %6
  end
  ret
end
";
    let clean_nir = lower_source_to_nir(clean_src).expect("lower par_double");
    let inp = [1u64, 2, 3, 4, 5, 6, 7, 8];
    let out_init = [0u64; 8];
    let clean_res = oracle
        .check_module_with_inputs(
            &clean_nir,
            "par_double",
            &[OracleArg::ro_slice(&inp), OracleArg::mut_slice(&out_init)],
        )
        .expect("eval clean par_for");
    assert!(
        clean_res.report.is_clean(),
        "clean par_for had unexpected UB: {:?}",
        clean_res.report.ub_events
    );
    assert_eq!(
        clean_res.output_slice::<u64>(1).unwrap(),
        vec![2, 4, 6, 8, 10, 12, 14, 16]
    );

    // 2. Adversarial hand-crafted racy `par_for` where EVERY parallel iteration writes `out[0]`!
    let racy_nir = single_fn_nir(NirFunction {
        name: "racy_par_for".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::MutSlice(ScalarType::U64),
        }],
        ret_type: NirType::Void,
        total_arith: false,
        value_types: vec![
            NirType::MutSlice(ScalarType::U64), // v0: slice
            NirType::Scalar(ScalarType::Usize), // v1: iv
            NirType::Scalar(ScalarType::Bool),  // v2: cond
            NirType::Scalar(ScalarType::Usize), // v3: iv_cur
            NirType::Scalar(ScalarType::Usize), // v4: iv_next
        ],
        slots: vec![NirSlot {
            id: SlotId(0),
            ty: NirType::Scalar(ScalarType::Usize),
        }],
        blocks: vec![
            NirBlock {
                id: BlockId(0),
                insts: vec![NirInst::SlotStore {
                    slot: SlotId(0),
                    value: NirOperand::Const(NirConst::Usize(0)),
                }],
                terminator: NirTerminator::Jump(BlockId(1)),
            },
            NirBlock {
                id: BlockId(1),
                insts: vec![
                    NirInst::SlotLoad {
                        dst: ValueId(1),
                        slot: SlotId(0),
                    },
                    NirInst::Cmp {
                        dst: ValueId(2),
                        op: CmpOp::Lt,
                        lhs: NirOperand::Value(ValueId(1)),
                        rhs: NirOperand::Const(NirConst::Usize(4)),
                    },
                ],
                terminator: NirTerminator::CondBranch {
                    cond: NirOperand::Value(ValueId(2)),
                    then_bb: BlockId(2),
                    else_bb: BlockId(4),
                },
            },
            NirBlock {
                id: BlockId(2),
                insts: vec![NirInst::SliceStore {
                    slice: ValueId(0),
                    index: NirOperand::Const(NirConst::Usize(0)), // DATA RACE across iterations!
                    value: NirOperand::Const(NirConst::U64(1)),
                }],
                terminator: NirTerminator::Jump(BlockId(3)),
            },
            NirBlock {
                id: BlockId(3),
                insts: vec![
                    NirInst::SlotLoad {
                        dst: ValueId(3),
                        slot: SlotId(0),
                    },
                    NirInst::BinOp {
                        dst: ValueId(4),
                        op: NirBinOp::Add,
                        lhs: NirOperand::Value(ValueId(3)),
                        rhs: NirOperand::Const(NirConst::Usize(1)),
                    },
                    NirInst::SlotStore {
                        slot: SlotId(0),
                        value: NirOperand::Value(ValueId(4)),
                    },
                ],
                terminator: NirTerminator::Jump(BlockId(1)),
            },
            NirBlock {
                id: BlockId(4),
                insts: vec![],
                terminator: NirTerminator::Return(None),
            },
        ],
        loop_hints: vec![NirLoopHint {
            header: BlockId(1),
            latch: BlockId(3),
            exit: BlockId(4),
            kind: NirLoopKind::ForRange { parallel: true },
        }],
    });
    let racy_res = oracle
        .check_module_with_inputs(
            &racy_nir,
            "racy_par_for",
            &[OracleArg::mut_slice(&[0u64; 4])],
        )
        .expect("eval racy_par_for");
    assert!(!racy_res.report.is_clean());
    assert_eq!(racy_res.report.ub_events[0].kind, UbKind::DataRace);
}

// ============================================================================
// Group F: Normative `docs/MEMORY_MODEL.md` Completeness Verification
// ============================================================================

#[test]
fn docs_memory_model_normative_completeness() {
    let spec = fs::read_to_string("docs/MEMORY_MODEL.md")
        .expect("docs/MEMORY_MODEL.md must exist at repository root");
    assert!(
        spec.len() >= 10_000,
        "expected comprehensive normative memory model specification (>=10KB), got {} bytes",
        spec.len()
    );

    let required_sections_and_concepts = [
        "Abstract Machine",
        "InitState",
        "Uninit",
        "ProvenanceTag",
        "SplitParent",
        "noalias",
        "ro<T>",
        "mut<T>",
        "own<T>",
        "soa_ro",
        "soa_mut",
        "arena_alloc",
        "split_mut",
        "align(16|32|64)",
        "relaxed",
        "acq_rel",
        "seq_cst",
        "Happens-Before",
        "Vector Clock",
        "E3007",
        "E3008",
        "!N2 trusted",
        "volatile_ld",
        "OutOfBounds",
        "UninitializedRead",
        "UseAfterFree",
        "DoubleFree",
        "MemoryLeak",
        "AliasingViolation",
        "ReadOnlyWrite",
        "MisalignedAccess",
        "InvalidBool",
        "DataRace",
    ];
    for needle in required_sections_and_concepts {
        assert!(
            spec.contains(needle),
            "docs/MEMORY_MODEL.md missing required normative specification element `{needle}`"
        );
    }
}

// ============================================================================
// Group G: Extended Numerics (`i128`/`u128`/`f16`/`bf16`), Early-Exit `own<T>`,
//          Sub-Arena Disjointness & Multi-UB Accumulation
// ============================================================================

#[test]
fn numeric_types_i128_u128_f16_bf16_mul_hi_and_bit_ops_zero_ub_parity() {
    let src = "\
!N2
fn wide_and_bits %0:u128 %1:u128 -> u128
  %2:u128 = mul_hi %0 %1
  %3:u128 = rotl %2 7
  %4:u128 = rotr %3 7
  %5:u128 = bswap %4
  %6:u128 = bswap %5
  %7:u128 = bitrev %6
  %8:u128 = bitrev %7
  %9:u128 = add_sat %8 10
  ret %9
end

fn soft_float_roundtrip %0:f32 -> f32
  %1:f16 = cast f16 %0
  %2:f16 = add %1 %1
  %3:f32 = cast f32 %2
  %4:bf16 = cast bf16 %3
  %5:f32 = cast f32 %4
  ret %5
end
";
    let sys_mod = parse_sys_noe(src).expect("parse wide_and_bits");
    verify_sys_module(&sys_mod).expect("verify wide_and_bits");
    let nir = lower_n2_module(&sys_mod).expect("lower wide_and_bits");
    let oracle = UbOracle::new();
    let jit = JitModule::compile(&nir).expect("jit wide_and_bits");

    let a: u128 = (1u128 << 100) + 1234567;
    let b: u128 = (1u128 << 40) + 89;
    let out1 = oracle
        .check_module_with_inputs(
            &nir,
            "wide_and_bits",
            &[OracleArg::u128(a), OracleArg::u128(b)],
        )
        .expect("eval wide_and_bits");
    assert!(out1.report.is_clean(), "UB: {:?}", out1.report.ub_events);
    let jit1 = jit
        .call_dynamic("wide_and_bits", &[JitArg::U128(a), JitArg::U128(b)])
        .expect("jit wide_and_bits");
    assert_eq!(format!("{:?}", out1.value), format!("Scalar({jit1:?})"));

    let out2 = oracle
        .check_module_with_inputs(&nir, "soft_float_roundtrip", &[OracleArg::f32(1.5)])
        .expect("eval soft_float_roundtrip");
    assert!(out2.report.is_clean());
    assert!((out2.value.as_f32().unwrap() - 3.0).abs() < 1e-3);
}

#[test]
fn own_early_exit_guard_cleanup_and_own_return_zero_leaks() {
    let src = "\
!N2
fn guard_after_own %0:usize -> u64
  own_alloc %1:own<u64> 4
  guard <= 10 %0
  own_mut %2:mut<u64> %1
  st %2 0 77
  %3:u64 = ld %2 0
  own_free %1
  ret %3
end

fn make_owned %0:usize -> own<u64>
  guard <= 1 %0
  own_alloc align(64) %1:own<u64> %0
  own_mut %2:mut<u64> %1
  for_range %3 0 %0
    %4:u64 = cast u64 %3
    st %2 %3 %4
  end
  ret %1
end
";
    let nir = lower_source_to_nir(src).expect("lower own_early_exit");
    let oracle = UbOracle::new();

    // Failing guard (`5 < 10`) cleans up frame-local live `own<T>` -> 0 leaks, 0 UB!
    let early = oracle
        .check_module_with_inputs(&nir, "guard_after_own", &[OracleArg::usize(5)])
        .expect("eval guard_after_own early exit");
    assert!(early.report.is_clean(), "UB: {:?}", early.report.ub_events);
    assert_eq!(early.report.allocs_created, 1);
    assert_eq!(early.report.allocs_freed, 1);
    assert_eq!(early.report.allocs_live_at_exit, 0);
    assert_eq!(early.value.as_u64(), Some(0));

    // Returning `own<T>` transfers ownership to caller -> 0 leaks, 0 UB!
    let ret_own = oracle
        .check_module_with_inputs(&nir, "make_owned", &[OracleArg::usize(4)])
        .expect("eval make_owned");
    assert!(
        ret_own.report.is_clean(),
        "UB: {:?}",
        ret_own.report.ub_events
    );
    assert_eq!(ret_own.report.allocs_live_at_exit, 0);
    match ret_own.value {
        OracleValue::Own { len, bytes, .. } => {
            assert_eq!(len, 4);
            let vals: Vec<u64> = bytes
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(vals, vec![0, 1, 2, 3]);
        }
        other => panic!("expected OracleValue::Own, got {other:?}"),
    }
}

#[test]
fn arena_subcall_disjointness_and_scratch_preservation() {
    let src = "\
!N2
fn sub_scratch %0:arena %1:usize -> u64
  arena_alloc %2:mut<u64> %0 %1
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
  arena_alloc %2:mut<u64> %0 %1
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
";
    let sys_mod = parse_sys_noe(src).expect("parse arena_subcall");
    verify_sys_module(&sys_mod).expect("verify arena_subcall");
    let nir = lower_n2_module(&sys_mod).expect("lower arena_subcall");
    let oracle = UbOracle::new();

    // Unaligned arena base `0x3000_0001` tests 64B alignment across caller + callee sub-arena!
    let out = oracle
        .check_module_with_inputs(
            &nir,
            "arena_fill_and_sum",
            &[OracleArg::arena_at(4096, 0x3000_0001), OracleArg::usize(16)],
        )
        .expect("eval arena_fill_and_sum");
    assert!(out.report.is_clean(), "UB: {:?}", out.report.ub_events);
    assert_eq!(out.value.as_u64(), Some(136 + 360));
}

#[test]
fn ub_detects_simd_lane_oob_and_multi_ub_collection() {
    let cfg = noesis::ub_oracle::UbOracleConfig {
        stop_on_first_ub: false,
        ..Default::default()
    };
    let oracle = UbOracle::with_config(cfg);

    let bad_mod = single_fn_nir(NirFunction {
        name: "multi_ub".to_string(),
        params: vec![NirParam {
            value: ValueId(0),
            ty: NirType::RoSlice(ScalarType::U32),
        }],
        ret_type: NirType::Scalar(ScalarType::U32),
        total_arith: false,
        value_types: vec![
            NirType::RoSlice(ScalarType::U32),
            NirType::Vec(ScalarType::U32, 4),
            NirType::Scalar(ScalarType::U32),
            NirType::Vec(ScalarType::U32, 4),
        ],
        slots: vec![],
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts: vec![
                // UB #1: ReadOnlyWrite on ro<u32>
                NirInst::SliceStore {
                    slice: ValueId(0),
                    index: NirOperand::Const(NirConst::Usize(0)),
                    value: NirOperand::Const(NirConst::U32(1)),
                },
                NirInst::VSplat {
                    dst: ValueId(1),
                    value: NirOperand::Const(NirConst::U32(5)),
                },
                // UB #2: VExtract lane 7 >= 4 (OutOfBounds)
                NirInst::VExtract {
                    dst: ValueId(2),
                    vec: NirOperand::Value(ValueId(1)),
                    lane: 7,
                },
                // UB #3: VShuffle index 9 >= 8 (OutOfBounds)
                NirInst::VShuffle {
                    dst: ValueId(3),
                    lhs: NirOperand::Value(ValueId(1)),
                    rhs: NirOperand::Value(ValueId(1)),
                    indices: vec![0, 1, 2, 9],
                },
            ],
            terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(2)))),
        }],
        loop_hints: vec![],
    });
    let res = oracle
        .check_module_with_inputs(&bad_mod, "multi_ub", &[OracleArg::ro_slice(&[10u32, 20])])
        .expect("eval multi_ub");
    assert_eq!(res.report.ub_events.len(), 3);
    assert_eq!(res.report.ub_events[0].kind, UbKind::ReadOnlyWrite);
    assert_eq!(res.report.ub_events[1].kind, UbKind::OutOfBounds);
    assert_eq!(res.report.ub_events[2].kind, UbKind::OutOfBounds);
}
