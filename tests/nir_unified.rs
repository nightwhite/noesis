use std::fs;
use std::path::PathBuf;
use std::process::Command;

use noesis::nir::{
    blake3_256, decode_noeb_v2, digest_to_hex, encode_noeb_v2, load_nir_bytes, lower_n1_module,
    lower_n2_module, lower_source_to_nir, render_nir_lens_report, Blake3Hasher, BlockId,
    NirDialect, NirInst, NirInterp, NirLoopKind, NirTerminator, NOEB_V2_MAGIC,
};
use noesis::sys::{parse_sys_noe, verify_sys_module};
use noesis::{decode_binary, encode_binary, parse_noe, NoesisVm, Value};

fn noesis_bin() -> &'static str {
    env!("CARGO_BIN_EXE_noesis")
}

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "noesis_nir_unified_{}_{tag}.{ext}",
        std::process::id()
    ))
}

fn blake3_pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

// ---------------------------------------------------------------------------
// 1. Official Pure-Rust BLAKE3-256 Test Vectors
// ---------------------------------------------------------------------------

#[test]
fn blake3_official_test_vectors_empty_abc_and_multi_chunk() {
    // Standard empty & "abc" vectors
    assert_eq!(
        digest_to_hex(&blake3_256(b"")),
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    assert_eq!(
        digest_to_hex(&blake3_256(b"abc")),
        "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    );

    // Official BLAKE3-team/BLAKE3 test_vectors.json cases across block (64B)
    // and chunk/Merkle-tree (>1024B) boundaries
    let official_cases: &[(usize, &str)] = &[
        (
            0,
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        ),
        (
            1,
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
        ),
        (
            3,
            "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f",
        ),
        (
            63,
            "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b",
        ),
        (
            64,
            "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
        ),
        (
            65,
            "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
        ),
        (
            128,
            "f17e570564b26578c33bb7f44643f539624b05df1a76c81f30acd548c44b45ef",
        ),
        (
            1023,
            "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11",
        ),
        (
            1024,
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
        ),
        (
            1025,
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
        ),
        (
            2048,
            "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
        ),
        (
            2049,
            "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030",
        ),
        (
            3072,
            "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2",
        ),
        (
            4096,
            "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969",
        ),
        (
            8192,
            "aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63",
        ),
        (
            16384,
            "f875d6646de28985646f34ee13be9a576fd515f76b5b0a26bb324735041ddde4",
        ),
        (
            31744,
            "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47",
        ),
        (
            102400,
            "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085",
        ),
    ];

    for &(len, expected) in official_cases {
        let data = blake3_pattern(len);
        assert_eq!(
            digest_to_hex(&blake3_256(&data)),
            expected,
            "BLAKE3 mismatch on official vector len={len}"
        );
    }

    // Incremental streaming must match one-shot across irregular chunk sizes
    let large = blake3_pattern(5121);
    let expected_5121 = "628bd2cb2004694adaab7bbd778a25df25c47b9d4155a55f8fbd79f2fe154cff";
    assert_eq!(digest_to_hex(&blake3_256(&large)), expected_5121);
    for step in [1usize, 7, 63, 64, 1000, 1024] {
        let mut hasher = Blake3Hasher::new();
        for chunk in large.chunks(step) {
            hasher.update(chunk);
        }
        assert_eq!(
            digest_to_hex(&hasher.finalize()),
            expected_5121,
            "incremental BLAKE3 mismatch with step={step}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. !N1 & !N2 Lowering + Lossless .noeb v2 Roundtrips Across ALL Examples
// ---------------------------------------------------------------------------

#[test]
fn lower_all_n1_examples_and_lossless_noeb_v2_roundtrip() {
    let n1_files = [
        "examples/dex_pen_spin.noe",
        "examples/dex_pen_spin_thick.noe",
        "examples/reflex_classifier.noe",
    ];

    for path in n1_files {
        let src = fs::read_to_string(path).expect("example file must exist");
        let n1 = parse_noe(&src).expect("!N1 example must parse");
        let nir = lower_n1_module(&n1).expect("!N1 lowering must succeed");
        nir.validate().expect("lowered !N1 NIR must validate");
        assert_eq!(nir.dialect, NirDialect::ReflexN1);
        assert_eq!(nir.functions.len(), 1);
        assert_eq!(nir.cells, n1.cells);

        let encoded = encode_noeb_v2(&nir);
        assert!(encoded.starts_with(NOEB_V2_MAGIC));
        assert_eq!(&encoded[4..36], &nir.structural_hash());

        let decoded = decode_noeb_v2(&encoded).expect(".noeb v2 decode must succeed");
        assert_eq!(nir, decoded, "lossless roundtrip failed for {path}");
        assert_eq!(
            nir.structural_hash(),
            decoded.structural_hash(),
            "structural hash changed across roundtrip for {path}"
        );
    }
}

#[test]
fn lower_all_four_n2_sys_examples_and_lossless_noeb_v2_roundtrip() {
    let sys_files = [
        ("examples/sys/systems_kernels.noe", 6usize),
        ("examples/sys/json_parser.noe", 2usize),
        ("examples/sys/swisstable.noe", 2usize),
        ("examples/sys/quicksort.noe", 10usize),
    ];

    for (path, min_fns) in sys_files {
        let src = fs::read_to_string(path).expect("!N2 example must exist");
        let sys_mod = parse_sys_noe(&src).expect("!N2 example must parse");
        verify_sys_module(&sys_mod).expect("!N2 example must verify");
        let nir = lower_n2_module(&sys_mod).expect("!N2 lowering must succeed");
        nir.validate().expect("lowered !N2 NIR must validate");
        assert_eq!(nir.dialect, NirDialect::SystemsN2);
        assert!(
            nir.functions.len() >= min_fns,
            "expected >= {min_fns} functions in {path}, got {}",
            nir.functions.len()
        );
        assert!(
            nir.total_blocks() > nir.functions.len(),
            "expected structured control flow lowered into multiple CFG blocks in {path}"
        );

        let encoded = encode_noeb_v2(&nir);
        assert!(encoded.starts_with(NOEB_V2_MAGIC));
        assert!(
            encoded.len() < src.len(),
            "expected .noeb v2 ({}) smaller than .noe ASCII ({}) for {path}",
            encoded.len(),
            src.len()
        );

        let decoded = decode_noeb_v2(&encoded).expect(".noeb v2 decode must succeed");
        assert_eq!(nir, decoded, "lossless roundtrip failed for {path}");
        assert_eq!(nir.structural_hash(), decoded.structural_hash());
    }
}

#[test]
fn lower_n2_schemas_soa_res_try_ret_arena_split_q8_and_all_reductions() {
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

    let sys_mod = parse_sys_noe(src).expect("full-feature !N2 module must parse");
    verify_sys_module(&sys_mod).expect("full-feature !N2 module must verify");
    let nir = lower_n2_module(&sys_mod).expect("full-feature !N2 lowering must succeed");
    nir.validate().expect("full-feature NIR must validate");

    assert_eq!(nir.schemas.len(), 1);
    assert_eq!(nir.schemas[0].name, "Particle");
    assert_eq!(nir.cells.len(), 1);
    assert_eq!(nir.cells[0].id, 0);

    let kernel = nir.function("full_feature_kernel").unwrap();
    assert!(kernel
        .loop_hints
        .iter()
        .any(|h| matches!(h.kind, NirLoopKind::ForRange { parallel: true })));
    assert!(kernel
        .loop_hints
        .iter()
        .any(|h| matches!(h.kind, NirLoopKind::Reduce { .. })));

    let encoded = encode_noeb_v2(&nir);
    let decoded = decode_noeb_v2(&encoded).expect("full-feature .noeb v2 decode must succeed");
    assert_eq!(nir, decoded);
    assert_eq!(nir.structural_hash(), decoded.structural_hash());
}

// ---------------------------------------------------------------------------
// 3. 100% Numerical Parity Across All 256 Rollouts on dex_pen_spin.noe
// ---------------------------------------------------------------------------

#[test]
fn dex_pen_spin_nir_interp_256_rollouts_100pct_parity_with_noesis_vm() {
    let src = fs::read_to_string("examples/dex_pen_spin.noe").unwrap();
    let n1_mod = parse_noe(&src).unwrap();
    let nir_raw = lower_n1_module(&n1_mod).unwrap();

    // Execute AFTER full .noeb v2 binary round-trip to test end-to-end isomorphism!
    let encoded = encode_noeb_v2(&nir_raw);
    let nir = decode_noeb_v2(&encoded).unwrap();
    assert_eq!(nir_raw, nir);

    let vm = NoesisVm::default();
    let interp = NirInterp::default();

    // Exact same deterministic RNG sequence as tests/pen_spin_parity.rs
    let mut state: u64 = 0x5EED_2026_1229;
    let mut next_u01 = || -> f64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    for rollout in 0..256 {
        let x = (next_u01() - 0.5) * 0.03;
        let y = (next_u01() - 0.5) * 0.03;
        let z = 0.35 + next_u01() * 0.30;
        let yaw = (next_u01() * 2.0 - 1.0) * std::f64::consts::PI;
        let pitch = (next_u01() * 2.0 - 1.0) * (10.0_f64.to_radians());

        let eye = [
            0.25 * (4.0 * x).tanh(),
            0.25 * (4.0 * y).tanh(),
            0.25 * (4.0 * z).tanh(),
            pitch.cos() * yaw.cos(),
            pitch.cos() * yaw.sin(),
            pitch.sin(),
        ];

        let (vm_val, vm_trace) = vm.eval_traced(&n1_mod, &eye).unwrap();
        let (nir_val, nir_stats) = interp.eval_reflex_traced(&nir, &eye).unwrap();

        assert_eq!(
            vm_val.behavioral_digest(),
            nir_val.behavioral_digest(),
            "behavioral digest mismatch at rollout {rollout}"
        );

        let vm_seq = vm_val.as_seq().unwrap();
        let nir_seq = nir_val.as_seq().unwrap();
        assert_eq!(vm_seq.len(), 48);
        assert_eq!(nir_seq.len(), 48);
        for (t, (r_vm, r_nir)) in vm_seq.iter().zip(nir_seq.iter()).enumerate() {
            assert_eq!(r_vm.len(), 22);
            assert_eq!(r_nir.len(), 22);
            for (j, (&a, &b)) in r_vm.iter().zip(r_nir.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "bit-exact mismatch at rollout={rollout} tick={t} joint={j}: vm={a} nir={b}"
                );
            }
        }
        assert_eq!(nir_stats.cells[0].row_hits, vm_trace.cells[0].row_hits);
        assert_eq!(nir_stats.cells[0].row_hits, vec![6; 8]);
    }
}

#[test]
fn nir_interp_matches_vm_on_classifier_thick_pen_select_nested_gen_and_total_arith() {
    let vm = NoesisVm::default();
    let interp = NirInterp::default();

    // 1. dex_pen_spin_thick.noe
    let thick_mod =
        parse_noe(&fs::read_to_string("examples/dex_pen_spin_thick.noe").unwrap()).unwrap();
    let thick_nir = decode_noeb_v2(&encode_noeb_v2(&lower_n1_module(&thick_mod).unwrap())).unwrap();
    let eye = [0.01, -0.02, 0.21, 0.7, -0.7, 0.05];
    assert_eq!(
        vm.eval(&thick_mod, &eye).unwrap(),
        interp.eval_reflex(&thick_nir, &eye).unwrap()
    );

    // 2. reflex_classifier.noe
    let cls_mod =
        parse_noe(&fs::read_to_string("examples/reflex_classifier.noe").unwrap()).unwrap();
    let cls_nir = decode_noeb_v2(&encode_noeb_v2(&lower_n1_module(&cls_mod).unwrap())).unwrap();
    let cls_in = [-0.8, 0.9, 0.2, 0.1];
    assert_eq!(vm.eval(&cls_mod, &cls_in).unwrap(), Value::Scalar(1.0));
    assert_eq!(
        vm.eval(&cls_mod, &cls_in).unwrap(),
        interp.eval_reflex(&cls_nir, &cls_in).unwrap()
    );

    // 3. Nested 2D generator + lazy Select + Dot + VecIndex + Sum + Clamp + Total arithmetic
    let complex_src = "\
!N1 3
= V 3 r0 r1 r2
= + D r3 r3 Z * r3 2
= ? > r0 0 K r1 5 -5 + X r3 1 P -2 0.5
= + / r0 0 + Q -100 + E 99999 M r2 0
@ G 3 G 4 + + * i0 10 i1 ? < i1 2 r4 r5
";
    let c_mod = parse_noe(complex_src).unwrap();
    let c_nir = decode_noeb_v2(&encode_noeb_v2(&lower_n1_module(&c_mod).unwrap())).unwrap();
    for inputs in [[1.5, 9.0, -3.0], [-2.0, -10.0, 4.5], [0.0, 0.0, 0.0]] {
        let v_vm = vm.eval(&c_mod, &inputs).unwrap();
        let v_nir = interp.eval_reflex(&c_nir, &inputs).unwrap();
        assert_eq!(v_vm, v_nir, "mismatch for inputs {inputs:?}");
    }

    // 4. Deterministic fuel cap aborts cleanly
    let low_fuel = NirInterp::with_fuel(5);
    let err = low_fuel
        .eval_reflex(&c_nir, &[1.0, 2.0, 3.0])
        .expect_err("must hit fuel cap");
    assert!(err.to_string().contains("fuel limit exceeded"));
}

// ---------------------------------------------------------------------------
// 4. Structural Hash Invariance & Sensitivity
// ---------------------------------------------------------------------------

#[test]
fn structural_hash_is_invariant_to_comments_and_whitespace() {
    // !N1 invariance
    let n1_a = fs::read_to_string("examples/reflex_classifier.noe").unwrap();
    let n1_b = format!(
        "// Leading comment\n\n  // Another comment\n{}\n\n// Trailing comment\n",
        n1_a.replace('\n', "\n   \n// mid comment\n  ")
    );
    let nir_n1_a = lower_source_to_nir(&n1_a).unwrap();
    let nir_n1_b = lower_source_to_nir(&n1_b).unwrap();
    assert_eq!(nir_n1_a, nir_n1_b);
    assert_eq!(nir_n1_a.structural_hash(), nir_n1_b.structural_hash());

    // !N2 invariance
    let n2_a = "\
!N2
fn add_two %0:f32 %1:f32 -> f32
  %2:f32 = add %0 %1
  ret %2
end
";
    let n2_b = "\
// Header doc comment

  !N2

// Function comment
  fn   add_two   %0:f32   %1:f32   ->   f32
      // Body comment
      %2:f32   =   add   %0   %1

      ret   %2
  end
// EOF comment
";
    let nir_n2_a = lower_source_to_nir(n2_a).unwrap();
    let nir_n2_b = lower_source_to_nir(n2_b).unwrap();
    assert_eq!(nir_n2_a, nir_n2_b);
    assert_eq!(nir_n2_a.structural_hash(), nir_n2_b.structural_hash());
}

#[test]
fn structural_hash_detects_weight_opcode_type_schema_and_loop_mutations() {
    // 1. Weight change: dex_pen_spin vs dex_pen_spin_thick (same topology, different weights)
    let base =
        lower_source_to_nir(&fs::read_to_string("examples/dex_pen_spin.noe").unwrap()).unwrap();
    let thick =
        lower_source_to_nir(&fs::read_to_string("examples/dex_pen_spin_thick.noe").unwrap())
            .unwrap();
    assert_ne!(base.structural_hash(), thick.structural_hash());

    // Single-bit weight mutation & scale/bias mutation
    let mut one_bit = base.clone();
    one_bit.cells[0].weights[0] ^= 0x01;
    assert_ne!(base.structural_hash(), one_bit.structural_hash());

    let mut scale_mut = base.clone();
    scale_mut.cells[0].scale += 1e-6;
    assert_ne!(base.structural_hash(), scale_mut.structural_hash());

    // 2. Opcode mutation (`add` vs `sub`)
    let op_add = lower_source_to_nir(
        "!N2\nfn f %0:i32 %1:i32 -> i32\n  %2:i32 = add %0 %1\n  ret %2\nend\n",
    )
    .unwrap();
    let op_sub = lower_source_to_nir(
        "!N2\nfn f %0:i32 %1:i32 -> i32\n  %2:i32 = sub %0 %1\n  ret %2\nend\n",
    )
    .unwrap();
    assert_ne!(op_add.structural_hash(), op_sub.structural_hash());

    // 3. Type mutation (`i32` vs `i64`)
    let ty_i64 = lower_source_to_nir(
        "!N2\nfn f %0:i64 %1:i64 -> i64\n  %2:i64 = add %0 %1\n  ret %2\nend\n",
    )
    .unwrap();
    assert_ne!(op_add.structural_hash(), ty_i64.structural_hash());

    // 4. Loop parallelism flag mutation (`for_range` vs `par_for`)
    let seq_loop = lower_source_to_nir(
        "!N2\nfn z %0:mut<f32> -> void\n  %1:usize = len %0\n  for_range %2 0 %1\n    st %0 %2 0.0\n  end\n  ret\nend\n",
    )
    .unwrap();
    let par_loop = lower_source_to_nir(
        "!N2\nfn z %0:mut<f32> -> void\n  %1:usize = len %0\n  par_for %2 0 %1\n    st %0 %2 0.0\n  end\n  ret\nend\n",
    )
    .unwrap();
    assert_ne!(seq_loop.structural_hash(), par_loop.structural_hash());
}

// ---------------------------------------------------------------------------
// 5. .noeb v2 Corruption, Truncation & Validator Rejection Tests
// ---------------------------------------------------------------------------

#[test]
fn noeb_v2_rejects_corrupted_bytes_hash_mismatch_truncation_and_v1_magic() {
    let nir =
        lower_source_to_nir(&fs::read_to_string("examples/dex_pen_spin.noe").unwrap()).unwrap();
    let valid = encode_noeb_v2(&nir);

    // 1. Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[3] = 0x01;
    let err = decode_noeb_v2(&bad_magic).unwrap_err();
    assert!(err.to_string().contains("magic"));

    // 2. Corrupted embedded hash byte
    let mut bad_hash = valid.clone();
    bad_hash[10] ^= 0x80;
    let err = decode_noeb_v2(&bad_hash).unwrap_err();
    assert!(err.to_string().contains("BLAKE3-256 integrity mismatch"));

    // 3. Corrupted payload bytes at start, middle, and end
    for idx in [36usize, valid.len() / 2, valid.len() - 1] {
        let mut flipped = valid.clone();
        flipped[idx] ^= 0x01;
        let err = decode_noeb_v2(&flipped).unwrap_err();
        assert!(
            err.to_string().contains("BLAKE3-256 integrity mismatch"),
            "byte flip at offset {idx} must be rejected"
        );
    }

    // 4. Truncation (1 byte short, header-only, too short)
    assert!(decode_noeb_v2(&valid[..valid.len() - 1]).is_err());
    assert!(decode_noeb_v2(&valid[..36]).is_err());
    assert!(decode_noeb_v2(&valid[..12]).is_err());

    // 5. Trailing garbage byte
    let mut trailing = valid.clone();
    trailing.push(0x00);
    assert!(decode_noeb_v2(&trailing).is_err());

    // 6. Legacy NOE\x01 capsule rejected by v2 decoder (must use v1 decoder or load_nir_bytes)
    let n1 = parse_noe(&fs::read_to_string("examples/dex_pen_spin.noe").unwrap()).unwrap();
    let v1_bytes = encode_binary(&n1);
    assert!(decode_noeb_v2(&v1_bytes).is_err());
    let loaded_via_unified = load_nir_bytes(&v1_bytes).unwrap();
    assert_eq!(loaded_via_unified.structural_hash(), nir.structural_hash());
}

#[test]
fn nir_validator_catches_malformed_cfg_ssa_and_cell_references() {
    let base =
        lower_source_to_nir(&fs::read_to_string("examples/dex_pen_spin.noe").unwrap()).unwrap();

    // Bad CFG block target
    let mut bad_cfg = base.clone();
    bad_cfg.functions[0].blocks[0].terminator = NirTerminator::Jump(BlockId(999));
    assert!(bad_cfg.validate().is_err());

    // Undefined reflex cell reference
    let mut bad_cell = base.clone();
    bad_cell.cells.clear();
    assert!(bad_cell.validate().is_err());

    // Duplicate SSA definition
    let mut bad_ssa = base.clone();
    let existing_inst = bad_ssa.functions[0].blocks[0]
        .insts
        .iter()
        .find(|i| !i.defined_values().is_empty())
        .cloned()
        .unwrap();
    bad_ssa.functions[0].blocks[0].insts.push(existing_inst);
    assert!(bad_ssa.validate().is_err());

    // Bad call callee
    let mut bad_call = lower_source_to_nir("!N2\nfn f %0:i32 -> i32\n  ret %0\nend\n").unwrap();
    bad_call.functions[0].blocks[0].insts.push(NirInst::Call {
        dst: None,
        callee: "does_not_exist".to_string(),
        args: Vec::new(),
    });
    assert!(bad_call.validate().is_err());
}

// ---------------------------------------------------------------------------
// 6. Compact Footprint & Lens Report Metrics
// ---------------------------------------------------------------------------

#[test]
fn noeb_v2_footprint_and_lens_certificate_metrics() {
    let pen_src = fs::read_to_string("examples/dex_pen_spin.noe").unwrap();
    let pen_nir = lower_source_to_nir(&pen_src).unwrap();
    let pen_v2 = encode_noeb_v2(&pen_nir);
    assert!(
        pen_v2.len() < 365,
        "expected dex_pen_spin .noeb v2 ({} B) < 365 B (even with 32B BLAKE3 + CFG/SSA)",
        pen_v2.len()
    );

    let sys_src = fs::read_to_string("examples/sys/systems_kernels.noe").unwrap();
    let sys_nir = lower_source_to_nir(&sys_src).unwrap();
    let sys_v2 = encode_noeb_v2(&sys_nir);
    assert!(
        sys_v2.len() * 2 < sys_src.len(),
        "expected systems_kernels .noeb v2 ({} B) >50% smaller than .noe ASCII ({} B)",
        sys_v2.len(),
        sys_src.len()
    );

    let report = render_nir_lens_report(&sys_nir);
    assert!(report.contains(&sys_nir.structural_hash_hex()));
    assert!(report.contains("systems-n2"));
    assert!(report.contains("soa_tick_filter"));
    assert!(report.contains("branchless_lower_bound_batch"));
}

// ---------------------------------------------------------------------------
// 7. End-to-End CLI Tests (`pack`, `unpack`, `check`, `lens`, `run`, `nir`)
// ---------------------------------------------------------------------------

#[test]
fn cli_v2_pack_unpack_check_lens_run_nir_and_v1_backward_compat() {
    let pen_v2_path = tmp_path("pen_v2", "noeb");
    let pen_v1_path = tmp_path("pen_v1", "noeb");
    let sys_v2_path = tmp_path("sys_v2", "noeb");
    let bad_v2_path = tmp_path("bad_v2", "noeb");

    // 1. Pack !N1 -> .noeb v2 (`NOE\x02`)
    let pack_v2 = Command::new(noesis_bin())
        .args([
            "pack",
            "examples/dex_pen_spin.noe",
            "-o",
            pen_v2_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pack_v2.status.success(),
        "pack v2 failed: {}",
        String::from_utf8_lossy(&pack_v2.stderr)
    );
    let pen_v2_bytes = fs::read(&pen_v2_path).unwrap();
    assert!(pen_v2_bytes.starts_with(NOEB_V2_MAGIC));

    // 2. `noesis nir --hash` matches between `.noe` and `.noeb` v2
    let hash_noe = Command::new(noesis_bin())
        .args(["nir", "examples/dex_pen_spin.noe", "--hash"])
        .output()
        .unwrap();
    assert!(hash_noe.status.success());
    let hash_v2 = Command::new(noesis_bin())
        .args(["nir", pen_v2_path.to_str().unwrap(), "--hash"])
        .output()
        .unwrap();
    assert!(hash_v2.status.success());
    let h_noe = String::from_utf8(hash_noe.stdout).unwrap();
    let h_v2 = String::from_utf8(hash_v2.stdout).unwrap();
    assert_eq!(h_noe.trim().len(), 64);
    assert_eq!(h_noe.trim(), h_v2.trim());

    // 3. `noesis nir` full dump, `check` (human & json), `lens`, `unpack` on `.noeb` v2
    let nir_dump = Command::new(noesis_bin())
        .args(["nir", pen_v2_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(nir_dump.status.success());
    let dump_str = String::from_utf8(nir_dump.stdout).unwrap();
    assert!(dump_str.contains("fn reflex_entry"));
    assert!(dump_str.contains("cell_lookup ~0"));

    let check_v2 = Command::new(noesis_bin())
        .args(["check", pen_v2_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(check_v2.status.success());
    assert!(String::from_utf8(check_v2.stdout)
        .unwrap()
        .contains(h_noe.trim()));

    let check_v2_json = Command::new(noesis_bin())
        .args(["check", pen_v2_path.to_str().unwrap(), "--diag", "json"])
        .output()
        .unwrap();
    assert!(check_v2_json.status.success());
    let json_out = String::from_utf8(check_v2_json.stdout).unwrap();
    assert!(json_out.contains("\"ok\":true"));
    assert!(json_out.contains(h_noe.trim()));

    let lens_v2 = Command::new(noesis_bin())
        .args(["lens", pen_v2_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(lens_v2.status.success());
    assert!(String::from_utf8(lens_v2.stdout)
        .unwrap()
        .contains("BLAKE3-256 Digest"));

    let unpack_v2 = Command::new(noesis_bin())
        .args(["unpack", pen_v2_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(unpack_v2.status.success());
    assert_eq!(String::from_utf8(unpack_v2.stdout).unwrap(), dump_str);

    // 4. `noesis run` on `.noeb` v2 matches `.noe` stdout identically!
    let run_noe = Command::new(noesis_bin())
        .args([
            "run",
            "examples/dex_pen_spin.noe",
            "--input",
            "0.0,0.0,0.2,1.0,0.0,0.0",
        ])
        .output()
        .unwrap();
    let run_v2 = Command::new(noesis_bin())
        .args([
            "run",
            pen_v2_path.to_str().unwrap(),
            "--input",
            "0.0,0.0,0.2,1.0,0.0,0.0",
        ])
        .output()
        .unwrap();
    assert!(run_noe.status.success());
    assert!(run_v2.status.success());
    assert_eq!(run_noe.stdout, run_v2.stdout);

    // 5. Pack !N2 `systems_kernels.noe` -> `.noeb` v2 & verify `check`/`lens`/`unpack`/`nir --hash`
    let pack_sys = Command::new(noesis_bin())
        .args([
            "pack",
            "examples/sys/systems_kernels.noe",
            "-o",
            sys_v2_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack_sys.status.success());
    let sys_h_noe = Command::new(noesis_bin())
        .args(["nir", "examples/sys/systems_kernels.noe", "--hash"])
        .output()
        .unwrap();
    let sys_h_v2 = Command::new(noesis_bin())
        .args(["nir", sys_v2_path.to_str().unwrap(), "--hash"])
        .output()
        .unwrap();
    assert!(sys_h_noe.status.success());
    assert!(sys_h_v2.status.success());
    assert_eq!(sys_h_noe.stdout, sys_h_v2.stdout);

    let check_sys_v2 = Command::new(noesis_bin())
        .args(["check", sys_v2_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(check_sys_v2.status.success());

    // 6. Corrupted `.noeb` v2 rejected by `check`, `unpack`, `nir`
    let mut corrupted = pen_v2_bytes.clone();
    corrupted[40] ^= 0xFF;
    fs::write(&bad_v2_path, &corrupted).unwrap();
    let check_bad = Command::new(noesis_bin())
        .args(["check", bad_v2_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!check_bad.status.success());
    let check_bad_json = Command::new(noesis_bin())
        .args(["check", bad_v2_path.to_str().unwrap(), "--diag", "json"])
        .output()
        .unwrap();
    assert!(!check_bad_json.status.success());
    assert!(String::from_utf8(check_bad_json.stdout)
        .unwrap()
        .contains("\"ok\":false"));

    // 7. 100% backward compatibility with legacy `NOE\x01` (`--v1`)
    let pack_v1 = Command::new(noesis_bin())
        .args([
            "pack",
            "examples/dex_pen_spin.noe",
            "--v1",
            "-o",
            pen_v1_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack_v1.status.success());
    let v1_bytes = fs::read(&pen_v1_path).unwrap();
    assert!(v1_bytes.starts_with(b"NOE\x01"));
    assert!(decode_binary(&v1_bytes).is_ok());

    let unpack_v1 = Command::new(noesis_bin())
        .args(["unpack", pen_v1_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(unpack_v1.status.success());
    assert!(String::from_utf8(unpack_v1.stdout)
        .unwrap()
        .starts_with("!N1 6"));

    let check_v1 = Command::new(noesis_bin())
        .args(["check", pen_v1_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(check_v1.status.success());

    let lens_v1 = Command::new(noesis_bin())
        .args(["lens", pen_v1_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(lens_v1.status.success());

    let hash_v1 = Command::new(noesis_bin())
        .args(["nir", pen_v1_path.to_str().unwrap(), "--hash"])
        .output()
        .unwrap();
    assert!(hash_v1.status.success());
    assert_eq!(
        String::from_utf8(hash_v1.stdout).unwrap().trim(),
        h_noe.trim()
    );

    let _ = fs::remove_file(&pen_v2_path);
    let _ = fs::remove_file(&pen_v1_path);
    let _ = fs::remove_file(&sys_v2_path);
    let _ = fs::remove_file(&bad_v2_path);
}

#[test]
fn noeb_v2_preserves_all_scalar_const_variants_and_high_value_ids_losslessly() {
    use noesis::nir::{NirBlock, NirConst, NirFunction, NirModule, NirOperand, NirType, ValueId};

    let consts = [
        NirConst::I8(-128),
        NirConst::I8(127),
        NirConst::I16(-32000),
        NirConst::I32(-1_000_000),
        NirConst::I64(i64::MIN),
        NirConst::I64(i64::MAX),
        NirConst::U8(255),
        NirConst::U16(65535),
        NirConst::U32(0xDEAD_BEEF),
        NirConst::U64(u64::MAX),
        NirConst::Usize(0),
        NirConst::Usize(31),
        NirConst::Usize(32),
        NirConst::Usize(1_000_000),
        NirConst::F32(0.0),
        NirConst::F32(-42.0),
        NirConst::F32(std::f32::consts::PI),
        NirConst::F64(0.0),
        NirConst::F64(-0.0),
        NirConst::F64(63.0),
        NirConst::F64(-128.0),
        NirConst::F64(18.299),
        NirConst::F64(-15.278875),
        NirConst::F64(std::f64::consts::PI),
        NirConst::Bool(false),
        NirConst::Bool(true),
    ];

    // Create > 130 SSA values to exercise both 1-byte (<128) and multi-byte (>=128) operand tags
    let mut value_types = Vec::new();
    let mut insts = Vec::new();
    for i in 0..140usize {
        let c = consts[i % consts.len()];
        let dst = ValueId(i as u32);
        value_types.push(c.ty());
        insts.push(NirInst::Copy {
            dst,
            src: NirOperand::Const(c),
        });
    }
    let last_val = ValueId(139);
    let func = NirFunction {
        name: "const_stress".to_string(),
        params: Vec::new(),
        ret_type: value_types[139].clone(),
        total_arith: false,
        value_types,
        slots: Vec::new(),
        blocks: vec![NirBlock {
            id: BlockId(0),
            insts,
            terminator: NirTerminator::Return(Some(NirOperand::Value(last_val))),
        }],
        loop_hints: Vec::new(),
    };
    let nir = NirModule {
        dialect: NirDialect::SystemsN2,
        schemas: Vec::new(),
        cells: Vec::new(),
        extern_fns: Vec::new(),
        functions: vec![func],
        entry: Some(0),
    };
    nir.validate().unwrap();

    let encoded = encode_noeb_v2(&nir);
    let decoded = decode_noeb_v2(&encoded).unwrap();
    assert_eq!(nir, decoded);
    assert_eq!(nir.structural_hash(), decoded.structural_hash());

    // Specifically verify -0.0 bit sign preservation across roundtrip
    if let (
        NirInst::Copy {
            src: NirOperand::Const(NirConst::F64(orig)),
            ..
        },
        NirInst::Copy {
            src: NirOperand::Const(NirConst::F64(roundtripped)),
            ..
        },
    ) = (
        &nir.functions[0].blocks[0].insts[18],
        &decoded.functions[0].blocks[0].insts[18],
    ) {
        assert_eq!(orig.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(orig.to_bits(), roundtripped.to_bits());
    } else {
        panic!("expected F64(-0.0) Copy at index 18");
    }

    // Confirm NirType::Void / ReflexDyn formatting doesn't panic
    assert_eq!(NirType::Void.display_name(), "void");
}

#[test]
fn nir_lazy_select_branch_accounting_and_n2_break_continue_cfg() {
    // 1. Lazy `?` in !N1 only executes the taken CFG branch!
    // If the false branch (`G 500 ...`) were evaluated eagerly, fuel=25 would fail.
    let lazy_src = "!N1 1\n@ ? r0 42 G 500 + i0 1";
    let n1_mod = parse_noe(lazy_src).unwrap();
    let nir = lower_n1_module(&n1_mod).unwrap();

    let interp = NirInterp::with_fuel(25);
    let (val, stats) = interp.eval_reflex_traced(&nir, &[1.0]).unwrap();
    assert_eq!(val, Value::Scalar(42.0));
    assert_eq!(stats.branch_true_hits, 1);
    assert_eq!(stats.branch_false_hits, 0);

    // 2. !N2 `for_range` & `while_lt` with `break_loop` and `continue_loop` lower cleanly
    let ctrl_src = "\
!N2
fn search_loop %0:ro<u64> %1:u64 -> u64
  %2:usize = len %0
  var %3:u64 = 0
  for_range %4 0 %2
    %5:u64 = ld %0 %4
    %6:bool = eq %5 0
    if_cond %6
      continue_loop
    end
    %7:bool = eq %5 %1
    if_cond %7
      set %3 = %5
      break_loop
    end
    %8:u64 = add %3 %5
    set %3 = %8
  end
  ret %3
end
";
    let sys_mod = parse_sys_noe(ctrl_src).unwrap();
    verify_sys_module(&sys_mod).unwrap();
    let nir_ctrl = lower_n2_module(&sys_mod).unwrap();
    nir_ctrl.validate().unwrap();
    let f = nir_ctrl.function("search_loop").unwrap();
    assert_eq!(f.loop_hints.len(), 1);
    let hint = f.loop_hints[0];
    // Verify both `continue_loop` (Jump(latch)) and `break_loop` (Jump(exit)) exist in CFG!
    let jumps_to_latch = f
        .blocks
        .iter()
        .filter(|b| b.terminator == NirTerminator::Jump(hint.latch))
        .count();
    let jumps_to_exit = f
        .blocks
        .iter()
        .filter(|b| b.terminator == NirTerminator::Jump(hint.exit))
        .count();
    assert!(
        jumps_to_latch >= 2,
        "expected continue_loop + fallthrough jumps to latch"
    );
    assert!(jumps_to_exit >= 1, "expected break_loop jump to exit");

    let rt = decode_noeb_v2(&encode_noeb_v2(&nir_ctrl)).unwrap();
    assert_eq!(nir_ctrl, rt);
}

#[test]
fn lower_n2_own_and_contracts_lossless_noeb_v2_roundtrip() {
    let src = "\
!N2
fn checked_get %0:ro<f32> %1:usize -> f32
  requires < %1 len(%0)
  %2:f32 = ld %0 %1
  ret %2
end

fn make_and_sum %0:usize -> f32
  guard <= 1 %0
  own_alloc %1:own<f32> %0
  own_mut %2:mut<f32> %1
  st %2 0 42.5
  own_move %3:own<f32> %1
  own_ro %4:ro<f32> %3
  %5:f32 = call checked_get %4 0
  own_free %3
  ret %5
end
";
    let sys_mod = parse_sys_noe(src).unwrap();
    let cert = verify_sys_module(&sys_mod).unwrap();
    assert!(cert.total_eliminated_bounds_checks() >= 2);

    let nir = lower_n2_module(&sys_mod).unwrap();
    nir.validate().unwrap();
    let bytes = encode_noeb_v2(&nir);
    let rt = decode_noeb_v2(&bytes).unwrap();
    assert_eq!(nir, rt);
    assert_eq!(nir.structural_hash(), rt.structural_hash());
}
