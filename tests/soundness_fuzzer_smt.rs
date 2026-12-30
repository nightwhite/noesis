use std::collections::BTreeMap;
use std::sync::OnceLock;

use noesis::model_fuzz::{
    detect_z3, emit_smtlib2, fourier_motzkin_check, validate_smtlib2_syntax, AdversarialMutation,
    AsanMode, DifferentialConfig, DifferentialOracle, FmResult, FuzzArg, N2ProgramKind,
    ProgramGenerator, SmtConstraint, SmtOracle, SmtProblem, SmtQuery, SysRefInterp,
};
use noesis::selfhost::{run_full_bootstrap, LoadedNoesisc};
use noesis::sys::parse_sys_noe;
use noesis::sys::prover::octagon::{OctTerm, OctVar};

struct SharedStage2(LoadedNoesisc);
// Safety: `LoadedNoesisc` only holds an immutable dlopen handle + pure C-ABI function pointer
// operating solely on caller-supplied buffers.
unsafe impl Send for SharedStage2 {}
unsafe impl Sync for SharedStage2 {}

fn shared_stage2() -> &'static LoadedNoesisc {
    static S2: OnceLock<SharedStage2> = OnceLock::new();
    &S2.get_or_init(|| {
        let (_report, stage2) = run_full_bootstrap()
            .expect("Stage-0 -> Stage-1 -> Stage-2 -> Stage-3 bootstrap failed");
        SharedStage2(stage2)
    })
    .0
}

// ============================================================================
// 1. 240+ Valid !N2 Fuzzed Programs Across ALL Backends (0 Divergences!)
// ============================================================================

#[test]
fn fuzz_240_valid_n2_programs_full_multi_backend_differential_parity() {
    let mut gen = ProgramGenerator::new(0x5EED_2026_0001);
    let programs = gen.generate_n2_batch(240);
    assert_eq!(programs.len(), 240);

    let oracle = DifferentialOracle::new(DifferentialConfig {
        llvm_batch_size: 48,
        run_llvm: true,
        run_egraph_opt: true,
    });
    let report = oracle.verify_n2_batch(&programs);

    assert!(
        report.mismatches.is_empty(),
        "Found {} backend mismatches:\n{}",
        report.mismatches.len(),
        report
            .mismatches
            .iter()
            .take(5)
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_eq!(report.programs_verified, 240);
    assert!(
        report.total_executions >= 700,
        "expected >= 700 concrete differential executions, got {}",
        report.total_executions
    );
    assert!(
        report.prover_eliminated_bounds_checks >= 150,
        "expected >= 150 statically eliminated bounds checks across fuzzed corpus, got {}",
        report.prover_eliminated_bounds_checks
    );
    assert!(
        report.egraph_rewrites_total >= 40,
        "expected E-Graph superoptimizer to fire >= 40 rewrites, got {}",
        report.egraph_rewrites_total
    );
    assert_eq!(report.llvm_batches_compiled, 5);
}

// ============================================================================
// 2-8. Per-Family Deep Multi-Backend Parity Tests
// ============================================================================

#[test]
fn fuzz_n2_scalar_arith_bitwise_and_egraph_identities_parity() {
    let mut gen = ProgramGenerator::new(0xA11C_E001);
    let progs: Vec<_> = (0..30)
        .map(|_| gen.generate_n2_of_kind(N2ProgramKind::ScalarArithBitwise))
        .collect();
    let oracle = DifferentialOracle::default();
    let rep = oracle.verify_n2_batch(&progs);
    assert!(
        rep.mismatches.is_empty(),
        "scalar/bitwise mismatches: {:?}",
        rep.mismatches
    );
    assert_eq!(rep.programs_verified, 30);
    assert!(rep.egraph_rewrites_total >= 15);
}

#[test]
fn fuzz_n2_slice_for_range_affine_and_2d_mul_checked_parity() {
    let mut gen = ProgramGenerator::new(0xA11C_E002);
    let progs: Vec<_> = (0..30)
        .map(|_| gen.generate_n2_of_kind(N2ProgramKind::ForRangeSliceLoop))
        .collect();
    let oracle = DifferentialOracle::default();
    let rep = oracle.verify_n2_batch(&progs);
    assert!(
        rep.mismatches.is_empty(),
        "for_range/2D slice mismatches: {:?}",
        rep.mismatches
    );
    assert_eq!(rep.programs_verified, 30);
    assert!(rep.prover_eliminated_bounds_checks >= 30);
}

#[test]
fn fuzz_n2_while_lt_break_continue_and_countdown_parity() {
    let mut gen = ProgramGenerator::new(0xA11C_E003);
    let progs: Vec<_> = (0..24)
        .map(|_| gen.generate_n2_of_kind(N2ProgramKind::WhileLtLoop))
        .collect();
    let oracle = DifferentialOracle::default();
    let rep = oracle.verify_n2_batch(&progs);
    assert!(
        rep.mismatches.is_empty(),
        "while_lt mismatches: {:?}",
        rep.mismatches
    );
    assert_eq!(rep.programs_verified, 24);
}

#[test]
fn fuzz_n2_reduce_kernels_add_max_min_xor_narrow_simd_parity() {
    let mut gen = ProgramGenerator::new(0xA11C_E004);
    let progs: Vec<_> = (0..24)
        .map(|_| gen.generate_n2_of_kind(N2ProgramKind::ReduceKernel))
        .collect();
    let oracle = DifferentialOracle::default();
    let rep = oracle.verify_n2_batch(&progs);
    assert!(
        rep.mismatches.is_empty(),
        "reduce kernel mismatches: {:?}",
        rep.mismatches
    );
    assert_eq!(rep.programs_verified, 24);
}

#[test]
fn fuzz_n2_arena_alloc_and_split_mut_disjoint_parity() {
    let mut gen = ProgramGenerator::new(0xA11C_E005);
    let progs: Vec<_> = (0..20)
        .map(|_| gen.generate_n2_of_kind(N2ProgramKind::ArenaAndSplitMut))
        .collect();
    let oracle = DifferentialOracle::default();
    let rep = oracle.verify_n2_batch(&progs);
    assert!(
        rep.mismatches.is_empty(),
        "arena/split_mut mismatches: {:?}",
        rep.mismatches
    );
    assert_eq!(rep.programs_verified, 20);
}

#[test]
fn fuzz_n2_res_algebraic_try_ret_and_own_linear_heap_parity() {
    let mut gen = ProgramGenerator::new(0xA11C_E006);
    let mut progs = Vec::new();
    for _ in 0..12 {
        progs.push(gen.generate_n2_of_kind(N2ProgramKind::ResAlgebraic));
        progs.push(gen.generate_n2_of_kind(N2ProgramKind::OwnLinearHeap));
    }
    let oracle = DifferentialOracle::default();
    let rep = oracle.verify_n2_batch(&progs);
    assert!(
        rep.mismatches.is_empty(),
        "res/own mismatches: {:?}",
        rep.mismatches
    );
    assert_eq!(rep.programs_verified, 24);
}

#[test]
fn fuzz_n2_contracts_requires_ensures_and_portable_simd_parity() {
    let mut gen = ProgramGenerator::new(0xA11C_E007);
    let mut progs = Vec::new();
    for _ in 0..12 {
        progs.push(gen.generate_n2_of_kind(N2ProgramKind::ContractsRequiresEnsures));
        progs.push(gen.generate_n2_of_kind(N2ProgramKind::PortableSimdVec));
    }
    let oracle = DifferentialOracle::default();
    let rep = oracle.verify_n2_batch(&progs);
    assert!(
        rep.mismatches.is_empty(),
        "contracts/SIMD mismatches: {:?}",
        rep.mismatches
    );
    assert_eq!(rep.programs_verified, 24);
}

// ============================================================================
// 9-10. 120+ Adversarial Mutated !N2 Programs (0 Unsound Accepts!)
// ============================================================================

#[test]
fn fuzz_120_adversarial_mutants_zero_unsound_accepts() {
    let mut gen = ProgramGenerator::new(0xBAD0_C0DE_0040);
    let mutants = gen.generate_adversarial_batch(120);
    assert_eq!(mutants.len(), 120);

    let oracle = DifferentialOracle::default();
    let report = oracle.verify_adversarial_mutants(&mutants);

    assert!(
        report.parse_failures.is_empty(),
        "Adversarial mutants must be syntactically valid !N2:\n{}",
        report.parse_failures.join("\n")
    );
    assert!(
        report.unsound_accepts.is_empty(),
        "CRITICAL: Prover unsoundly accepted {} adversarial mutants!\n{}",
        report.unsound_accepts.len(),
        report.unsound_accepts.join("\n")
    );
    assert_eq!(report.parsed_ok, 120);
    assert_eq!(report.rejected_by_prover, 120);
}

#[test]
fn adversarial_prover_rejects_every_individual_attack_class_deterministically() {
    let mut gen = ProgramGenerator::new(0xDEAD_BEEF_9999);
    let oracle = DifferentialOracle::default();

    for &attack in AdversarialMutation::ALL {
        let batch: Vec<_> = (0..5).map(|_| gen.generate_adversarial(attack)).collect();
        let rep = oracle.verify_adversarial_mutants(&batch);
        assert!(
            rep.parse_failures.is_empty(),
            "attack class {attack:?} had parse failures: {:?}",
            rep.parse_failures
        );
        assert!(
            rep.unsound_accepts.is_empty(),
            "attack class {attack:?} had UNSOUND ACCEPTS: {:?}",
            rep.unsound_accepts
        );
        assert_eq!(rep.rejected_by_prover, 5, "attack class {attack:?}");
    }
}

// ============================================================================
// 11. 120+ !N1 Reflex Capsules — 4-Way Bit-Exact Parity
// ============================================================================

#[test]
fn fuzz_120_n1_reflex_capsules_four_way_bit_exact_parity() {
    let mut gen = ProgramGenerator::new(0x1111_2222_3333);
    let capsules = gen.generate_n1_batch(120);
    assert_eq!(capsules.len(), 120);

    let oracle = DifferentialOracle::default();
    let report = oracle.verify_n1_batch(&capsules);

    assert!(
        report.mismatches.is_empty(),
        "Found {} !N1 bit-exact mismatches:\n{}",
        report.mismatches.len(),
        report
            .mismatches
            .iter()
            .take(5)
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_eq!(report.programs_verified, 120);
    assert_eq!(report.total_evaluations, 120 * 5);
    assert!(
        report.egraph_rewrites_total >= 100,
        "expected E-Graph to rewrite >= 100 !N1 identities, got {}",
        report.egraph_rewrites_total
    );
}

// ============================================================================
// 12-14. Real AddressSanitizer & UBSan Verification (LLVM IR & C11)
// ============================================================================

#[test]
fn asan_negative_control_traps_deliberate_llvm_ir_heap_overflow() {
    let oracle = DifferentialOracle::default();
    let trapped = oracle
        .verify_asan_catches_deliberate_oob()
        .expect("ASan negative-control harness build/run failed");
    assert!(
        trapped,
        "ASan negative control MUST trap deliberate 1-element LLVM IR heap-buffer-overflow!"
    );
}

#[test]
fn asan_direct_llvm_ir_zero_memory_errors_across_fuzzed_n2_programs() {
    let mut gen = ProgramGenerator::new(0xA5A1_0001);
    // Cover all memory-intensive & bounds-proven !N2 families under Direct LLVM 18 IR ASan!
    let mut progs = Vec::new();
    for kind in [
        N2ProgramKind::ForRangeSliceLoop,
        N2ProgramKind::WhileLtLoop,
        N2ProgramKind::ReduceKernel,
        N2ProgramKind::ArenaAndSplitMut,
        N2ProgramKind::ResAlgebraic,
        N2ProgramKind::OwnLinearHeap,
        N2ProgramKind::ContractsRequiresEnsures,
        N2ProgramKind::PortableSimdVec,
        N2ProgramKind::SelfHostSubset,
        N2ProgramKind::ScalarArithBitwise,
    ] {
        for _ in 0..5 {
            progs.push(gen.generate_n2_of_kind(kind));
        }
    }
    assert_eq!(progs.len(), 50);

    let oracle = DifferentialOracle::default();
    let rep = oracle
        .run_asan_ubsan_batch(&progs, AsanMode::DirectLlvmIrAsan)
        .expect("Direct LLVM 18 IR ASan run failed");

    assert_eq!(
        rep.sanitizer_errors, 0,
        "Direct LLVM 18 IR ASan reported memory errors!\nstderr:\n{}",
        rep.stderr
    );
    assert!(
        rep.value_mismatches.is_empty(),
        "Direct LLVM 18 IR ASan output mismatches: {:?}",
        rep.value_mismatches
    );
    assert_eq!(rep.programs_tested, 50);
    assert!(rep.executions_tested >= 150);
}

#[test]
fn asan_ubsan_c11_zero_memory_and_ub_errors_across_fuzzed_n2_programs() {
    let mut gen = ProgramGenerator::new(0xA5A1_0002);
    let candidates = gen.generate_n2_batch(60);
    let clean_progs: Vec<_> = candidates
        .into_iter()
        .filter(|p| p.asan_ubsan_clean)
        .take(50)
        .collect();
    assert!(
        clean_progs.len() >= 45,
        "expected >= 45 C11 ASan/UBSan clean programs, got {}",
        clean_progs.len()
    );

    let oracle = DifferentialOracle::default();
    let rep = oracle
        .run_asan_ubsan_batch(&clean_progs, AsanMode::C11AsanUbsan)
        .expect("C11 ASan/UBSan run failed");

    assert_eq!(
        rep.sanitizer_errors, 0,
        "C11 ASan/UBSan ({}) reported errors!\nstderr:\n{}",
        rep.compiler_used, rep.stderr
    );
    assert!(
        rep.value_mismatches.is_empty(),
        "C11 ASan/UBSan output mismatches: {:?}",
        rep.value_mismatches
    );
    assert!(rep.executions_tested >= 140);
}

// ============================================================================
// 15. Stage-2 Self-Hosted `noesisc` vs Stage-0 Direct LLVM Differential Parity
// ============================================================================

#[test]
fn stage2_selfhost_noesisc_vs_stage0_llvm_differential_parity_on_fuzzed_programs() {
    let stage2 = shared_stage2();
    let mut gen = ProgramGenerator::new(0x5E1F_B007);
    let progs = gen.generate_selfhost_batch(32);
    assert_eq!(progs.len(), 32);
    assert!(progs.iter().all(|p| p.selfhost_compatible));

    let oracle = DifferentialOracle::default();
    let report = oracle.verify_stage2_parity_batch(stage2, &progs);

    assert!(
        report.mismatches.is_empty(),
        "Stage-2 noesisc vs Stage-0 LLVM mismatches:\n{}",
        report
            .mismatches
            .iter()
            .take(5)
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_eq!(report.programs_verified, 32);
    assert!(report.total_executions >= 90);
    assert!(report.stage2_ir_bytes > 5_000);
}

// ============================================================================
// 16-19. SMT-LIB2 (`QF_LIA`/`QF_NIA`) & Fourier-Motzkin Cross-Verification
// ============================================================================

#[test]
fn smt_oracle_600_random_octagon_systems_zero_soundness_bugs() {
    let smt = SmtOracle::default();
    let report = smt.fuzz_random_systems(0x5017_0C7A_0600, 600);

    assert!(
        report.violations.is_empty(),
        "CRITICAL: SMT cross-verifier found {} OctagonDomain soundness bug(s)!\n{}",
        report.violations.len(),
        report
            .violations
            .iter()
            .take(3)
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n\n")
    );
    assert_eq!(report.total_problems, 600);
    assert_eq!(report.smtlib2_scripts_validated, 600);
    assert!(
        report.octagon_proven >= 100,
        "expected >= 100 proven queries in fuzz set, got {}",
        report.octagon_proven
    );
    assert!(
        report.octagon_refuted >= 100,
        "expected >= 100 refuted queries in fuzz set, got {}",
        report.octagon_refuted
    );
    assert!(
        report.witnesses_verified >= 50,
        "expected >= 50 concrete CounterexampleWitness models independently verified, got {}",
        report.witnesses_verified
    );
    assert!(
        report.fm_confirmed_unsat >= 50,
        "expected Fourier-Motzkin to independently confirm >= 50 UNSAT obligations, got {}",
        report.fm_confirmed_unsat
    );
}

#[test]
fn smt_oracle_integer_tightening_and_fourier_motzkin_consistency() {
    let smt = SmtOracle::default();
    let z3_avail = detect_z3().is_some();
    let mut report = Default::default();

    // 1. Real-SAT but Z-UNSAT (`x + y == 1` and `x == y` => `2x == 1`, no integer solution!)
    let x = OctVar::Reg(0);
    let y = OctVar::Reg(1);
    let p_z_unsat = SmtProblem {
        non_negative: false,
        vars: vec![x, y],
        constraints: vec![
            SmtConstraint::SumLe {
                a: x,
                b: y,
                bound: 1,
            },
            SmtConstraint::SumGe {
                a: x,
                b: y,
                bound: 1,
            },
            SmtConstraint::DiffEq {
                lhs: x,
                rhs: y,
                offset: 0,
            },
        ],
        query: SmtQuery::Unsat,
    };
    smt.verify_problem(0, &p_z_unsat, z3_avail, &mut report)
        .expect("Z-UNSAT parity problem must verify soundly");
    assert_eq!(report.octagon_unsat, 1);
    assert_eq!(report.fm_confirmed_unsat, 1);

    // 2. Transitive bounds chain: `a <= b, b + 4 <= c, c <= len` => `a + 3 < len`, NOT `a + 4 < len`
    let a = OctVar::Reg(0);
    let b = OctVar::Reg(1);
    let c = OctVar::Reg(2);
    let len = OctVar::SliceLen(0);
    let base_constraints = vec![
        SmtConstraint::DiffLe {
            lhs: a,
            rhs: b,
            offset: 0,
        },
        SmtConstraint::DiffLe {
            lhs: b,
            rhs: c,
            offset: -4,
        },
        SmtConstraint::DiffLe {
            lhs: c,
            rhs: len,
            offset: 0,
        },
    ];
    let p_proven = SmtProblem {
        non_negative: true,
        vars: vec![a, b, c, len],
        constraints: base_constraints.clone(),
        query: SmtQuery::Le {
            lhs: OctTerm::Var(a),
            rhs: OctTerm::Var(len),
            offset: -4,
        },
    };
    smt.verify_problem(1, &p_proven, z3_avail, &mut report)
        .expect("transitive chain proven case must verify soundly");

    let p_refuted = SmtProblem {
        non_negative: true,
        vars: vec![a, b, c, len],
        constraints: base_constraints,
        query: SmtQuery::Le {
            lhs: OctTerm::Var(a),
            rhs: OctTerm::Var(len),
            offset: -5,
        },
    };
    smt.verify_problem(2, &p_refuted, z3_avail, &mut report)
        .expect("transitive chain counterexample must verify soundly");
    assert_eq!(report.witnesses_verified, 1);

    // 3. Direct Fourier-Motzkin sanity on 3-var inconsistent vs consistent linear systems
    // `x - y <= -1`, `y - z <= -1`, `z - x <= 1` => `0 <= -1` (UNSAT)
    let fm_unsat = fourier_motzkin_check(
        3,
        &[
            (vec![1, -1, 0], -1),
            (vec![0, 1, -1], -1),
            (vec![-1, 0, 1], 1),
        ],
    );
    assert_eq!(fm_unsat, FmResult::Unsat);

    // Relax last bound to `z - x <= 2` => feasible (`x=0, y=1, z=2`)
    let fm_sat = fourier_motzkin_check(
        3,
        &[
            (vec![1, -1, 0], -1),
            (vec![0, 1, -1], -1),
            (vec![-1, 0, 1], 2),
        ],
    );
    assert_eq!(fm_sat, FmResult::RealSat);
}

#[test]
fn smt_oracle_smtlib2_emission_qf_lia_and_qf_nia_syntax_and_negatives() {
    let x = OctVar::Reg(0);
    let len = OctVar::SliceLen(0);

    let p_lia = SmtProblem {
        non_negative: false,
        vars: vec![x, len],
        constraints: vec![
            SmtConstraint::LowerBound(x, -5),
            SmtConstraint::DiffLe {
                lhs: x,
                rhs: len,
                offset: -1,
            },
        ],
        query: SmtQuery::Lt {
            lhs: OctTerm::Var(x),
            rhs: OctTerm::Var(len),
        },
    };
    let s_lia = emit_smtlib2(&p_lia);
    validate_smtlib2_syntax(&s_lia).expect("QF_LIA script must be syntactically valid");
    assert!(s_lia.contains("(set-logic QF_LIA)"));
    assert!(s_lia.contains("(declare-const v_reg_0 Int)"));
    assert!(s_lia.contains("(declare-const v_len_0 Int)"));
    assert!(s_lia.contains("(- 5)"));
    assert!(s_lia.contains("(assert (not (< v_reg_0 v_len_0)))"));
    assert!(s_lia.contains("(check-sat)"));

    let row = OctVar::Reg(0);
    let col = OctVar::Reg(1);
    let rows = OctVar::Reg(2);
    let stride = OctVar::Reg(3);
    let prod = OctVar::Reg(4);
    let p_nia = SmtProblem {
        non_negative: true,
        vars: vec![row, col, rows, stride, prod, len],
        constraints: vec![
            SmtConstraint::CheckedMul {
                prod,
                lhs: OctTerm::Var(rows),
                rhs: OctTerm::Var(stride),
            },
            SmtConstraint::DiffLe {
                lhs: prod,
                rhs: len,
                offset: 0,
            },
            SmtConstraint::DiffLe {
                lhs: row,
                rhs: rows,
                offset: -1,
            },
            SmtConstraint::DiffLe {
                lhs: col,
                rhs: stride,
                offset: -1,
            },
        ],
        query: SmtQuery::Bilinear2dLt {
            row: OctTerm::Var(row),
            stride: OctTerm::Var(stride),
            col: OctTerm::Var(col),
            offset: 0,
            upper: OctTerm::Var(len),
        },
    };
    let s_nia = emit_smtlib2(&p_nia);
    validate_smtlib2_syntax(&s_nia).expect("QF_NIA script must be syntactically valid");
    assert!(s_nia.contains("(set-logic QF_NIA)"));
    assert!(s_nia.contains("(= v_reg_4 (* v_reg_2 v_reg_3))"));

    // Verify syntax validator catches malformed scripts
    assert!(validate_smtlib2_syntax("(set-logic QF_LIA)\n(assert ()\n(check-sat)\n").is_err());
    assert!(validate_smtlib2_syntax("(assert (= x 1))\n").is_err());
}

#[test]
fn smt_oracle_200_random_lattice_operations_soundness() {
    let smt = SmtOracle::default();
    let report = smt.fuzz_lattice_soundness(0x1A77_1CE0_0200, 200);

    assert!(
        report.violations.is_empty(),
        "OctagonDomain lattice soundness violations:\n{}",
        report.violations.join("\n")
    );
    assert_eq!(report.total_cases, 200);
    assert!(report.join_models_checked >= 150);
    assert!(report.widen_models_checked >= 80);
    assert!(report.assign_models_checked >= 50);
    assert!(report.forget_models_checked >= 80);
    assert!(report.retain_models_checked >= 80);
    assert_eq!(report.subsumes_checked, 400);
}

// ============================================================================
// 20. Reference Interpreter Dynamic Safety Oracle Self-Test
// ============================================================================

#[test]
fn sys_ref_interp_detects_runtime_oob_and_leak_on_unverified_mutants() {
    let interp = SysRefInterp::default();

    // 1. Unverified off-by-one load must be caught dynamically by SysRefInterp
    let oob_src = "\
!N2
fn bad_oob %0:ro<u64> -> u64
  %1:usize = len %0
  %2:u64 = ld %0 %1
  ret %2
end
";
    let oob_mod = parse_sys_noe(oob_src).unwrap();
    let err = interp
        .eval(&oob_mod, "bad_oob", &[FuzzArg::RoU64(vec![10, 20, 30])])
        .expect_err("SysRefInterp MUST trap OOB slice load");
    assert!(
        err.contains("out-of-bounds"),
        "expected out-of-bounds error, got: {err}"
    );

    // 2. Unverified own<T> leak must be caught dynamically by SysRefInterp
    let leak_src = "\
!N2
fn bad_leak -> u64
  own_alloc %0:own<u64> 4
  ret 42
end
";
    let leak_mod = parse_sys_noe(leak_src).unwrap();
    let leak_err = interp
        .eval(&leak_mod, "bad_leak", &[])
        .expect_err("SysRefInterp MUST detect leaked own<T>");
    assert!(
        leak_err.contains("leaked"),
        "expected leak error, got: {leak_err}"
    );

    // 3. Direct mathematical verification of `satisfies_hypotheses` / `satisfies_query`
    let x = OctVar::Reg(0);
    let len = OctVar::SliceLen(0);
    let prob = SmtProblem {
        non_negative: true,
        vars: vec![x, len],
        constraints: vec![SmtConstraint::DiffLe {
            lhs: x,
            rhs: len,
            offset: 0,
        }],
        query: SmtQuery::Lt {
            lhs: OctTerm::Var(x),
            rhs: OctTerm::Var(len),
        },
    };
    let mut cex = BTreeMap::new();
    cex.insert(x, 5);
    cex.insert(len, 5);
    assert!(prob.satisfies_hypotheses(&cex));
    assert!(!prob.satisfies_query(&cex));
}

// ============================================================================
// 21. Regression Test for Fuzzer-Discovered !N1 Tier-1 JIT total_arith Bugs
// ============================================================================

#[test]
fn n1_jit_total_arith_regression_neg_zero_pow_inf_exp_clamp_and_swapped_clamp() {
    use noesis::model_fuzz::GeneratedN1Program;

    let cases = vec![
        // 1. Negative zero canonicalization: `0.0 * -2.5` must yield `+0.0` (0x0000_0000_0000_0000)
        GeneratedN1Program {
            seed: 1,
            in_arity: 2,
            source: "!N1 2\n@ * r0 -2.5\n".to_string(),
            test_inputs: vec![vec![0.0, 0.0], vec![1.5, -2.0]],
        },
        // 2. Power overflow `0.0 ^ -0.5` = +Inf -> sanitized to `1e150` across all 4 engines
        GeneratedN1Program {
            seed: 2,
            in_arity: 2,
            source: "!N1 2\n@ P r0 r1\n".to_string(),
            test_inputs: vec![vec![0.0, -0.5], vec![-2.0, 0.5], vec![2.0, 10.0]],
        },
        // 3. Total `E` clamps input to `[-80, 80]` instead of overflowing to +Inf/0.0
        GeneratedN1Program {
            seed: 3,
            in_arity: 1,
            source: "!N1 1\n@ E r0\n".to_string(),
            test_inputs: vec![vec![100.0], vec![-100.0], vec![0.0]],
        },
        // 4. Total `K` (clamp) handles inverted bounds `lo > hi` identically to NoesisVm/NirInterp
        GeneratedN1Program {
            seed: 4,
            in_arity: 1,
            source: "!N1 1\n@ K r0 5.0 -5.0\n".to_string(),
            test_inputs: vec![vec![-10.0], vec![0.0], vec![10.0]],
        },
    ];

    let oracle = DifferentialOracle::default();
    let report = oracle.verify_n1_batch(&cases);
    assert!(
        report.mismatches.is_empty(),
        "!N1 total_arith JIT regression failed:\n{}",
        report
            .mismatches
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_eq!(report.programs_verified, 4);
    assert_eq!(report.total_evaluations, 11);
}
