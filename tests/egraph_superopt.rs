use std::fs;

use noesis::nir::{
    analyze_function_ranges, decode_noeb_v2, encode_noeb_v2, lower_n1_module, lower_n2_module,
    optimize_nir_module, saturate_egraph, BlockId, ConstKey, CostModel, EGraph, ENode, Interval,
    NarrowLaneType, NirBinOp, NirBlock, NirConst, NirDialect, NirFunction, NirInst, NirInterp,
    NirModule, NirOperand, NirParam, NirTerminator, NirType, NirUnaryOp, OptConfig, ValueId,
    NOEB_V2_MAGIC,
};
use noesis::sys::{parse_sys_noe, verify_sys_module, CmpOp, ScalarType};
use noesis::{parse_noe, NoesisVm, Value};

fn lower_n2(src: &str) -> NirModule {
    let sys_mod = parse_sys_noe(src).expect("!N2 source must parse");
    verify_sys_module(&sys_mod).expect("!N2 source must verify");
    let nir = lower_n2_module(&sys_mod).expect("!N2 lowering must succeed");
    nir.validate().expect("lowered NIR must validate");
    nir
}

fn count_inst_matching(module: &NirModule, pred: impl Fn(&NirInst) -> bool) -> usize {
    module
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.insts.iter())
        .filter(|inst| pred(inst))
        .count()
}

// ---------------------------------------------------------------------------
// 1. E-Graph Core Mechanics: Union-Find, Hash-Consing, Congruence Closure
// ---------------------------------------------------------------------------

#[test]
fn egraph_union_find_hash_consing_and_congruence_closure() {
    let mut eg = EGraph::new();
    let i64_ty = NirType::Scalar(ScalarType::I64);
    let f64_ty = NirType::Scalar(ScalarType::F64);

    let a = eg.add(ENode::Opaque(ValueId(0)), i64_ty.clone());
    let b = eg.add(ENode::Opaque(ValueId(1)), i64_ty.clone());
    let c = eg.add(ENode::Opaque(ValueId(2)), i64_ty.clone());
    let d = eg.add(ENode::Opaque(ValueId(3)), i64_ty.clone());
    let f_val = eg.add(ENode::Opaque(ValueId(4)), f64_ty);

    // Hash-consing CSE: adding an identical expression returns the exact same e-class Id.
    let add_ac_1 = eg.add(ENode::BinOp(NirBinOp::Add, a, c), i64_ty.clone());
    let add_ac_2 = eg.add(ENode::BinOp(NirBinOp::Add, a, c), i64_ty.clone());
    assert_eq!(add_ac_1, add_ac_2);

    let add_bc = eg.add(ENode::BinOp(NirBinOp::Add, b, c), i64_ty.clone());
    let mul_1 = eg.add(ENode::BinOp(NirBinOp::Mul, add_ac_1, d), i64_ty.clone());
    let mul_2 = eg.add(ENode::BinOp(NirBinOp::Mul, add_bc, d), i64_ty.clone());
    assert_ne!(eg.find(add_ac_1), eg.find(add_bc));
    assert_ne!(eg.find(mul_1), eg.find(mul_2));

    // Type safety: union must reject mismatched NIR types.
    assert!(!eg.union(a, f_val));
    assert_ne!(eg.find(a), eg.find(f_val));

    // Merging `a == b` must transitively propagate via congruence closure `rebuild()`:
    // `add(a, c) == add(b, c)` AND `mul(add(a, c), d) == mul(add(b, c), d)`!
    assert!(eg.union(a, b));
    eg.rebuild();

    assert_eq!(eg.find(a), eg.find(b));
    assert_eq!(eg.find(add_ac_1), eg.find(add_bc));
    assert_eq!(eg.find(mul_1), eg.find(mul_2));
}

// ---------------------------------------------------------------------------
// 2. Bounded Equality Saturation (`max_iters` & `max_nodes`)
// ---------------------------------------------------------------------------

#[test]
fn egraph_bounded_saturation_respects_max_iters_and_max_nodes() {
    let i64_ty = NirType::Scalar(ScalarType::I64);
    let build_eg = || {
        let mut eg = EGraph::new();
        let x = eg.add(ENode::Opaque(ValueId(0)), i64_ty.clone());
        let y = eg.add(ENode::Opaque(ValueId(1)), i64_ty.clone());
        let c1 = eg.add_const(NirConst::I64(8));
        let m = eg.add(ENode::BinOp(NirBinOp::Mul, x, c1), i64_ty.clone());
        let _s = eg.add(ENode::BinOp(NirBinOp::Add, m, y), i64_ty.clone());
        eg
    };

    // Zero iterations: no rewrites performed.
    let mut eg0 = build_eg();
    let cfg0 = OptConfig {
        max_iters: 0,
        max_nodes: 1024,
        ..OptConfig::default()
    };
    let st0 = saturate_egraph(&mut eg0, &cfg0, false);
    assert_eq!(st0.iters, 0);
    assert_eq!(st0.rewrites, 0);

    // Tight node cap: saturation terminates safely without exceeding budget.
    let mut eg_cap = build_eg();
    let cap_limit = eg_cap.total_nodes() + 1;
    let cfg_cap = OptConfig {
        max_iters: 50,
        max_nodes: cap_limit,
        ..OptConfig::default()
    };
    let st_cap = saturate_egraph(&mut eg_cap, &cfg_cap, false);
    assert!(
        eg_cap.total_nodes() <= cap_limit + 2,
        "node count {} grew far beyond cap {}",
        eg_cap.total_nodes(),
        cap_limit
    );
    assert!(st_cap.iters <= 50);

    // Normal saturation converges cleanly in few iterations and selects `shl(x, 3)`.
    let mut eg_full = build_eg();
    let st_full = saturate_egraph(&mut eg_full, &OptConfig::default(), false);
    assert!(st_full.strength_reductions >= 1);
    assert!(st_full.iters < OptConfig::default().max_iters);
}

// ---------------------------------------------------------------------------
// 3. Algebraic Identities (Integers & Bools)
// ---------------------------------------------------------------------------

#[test]
fn egraph_algebraic_identities_for_integers_and_bools() {
    let src = "\
!N2
fn alg_identities %0:i64 %1:bool -> i64
  %2:i64 = add %0 0
  %3:i64 = sub %2 0
  %4:i64 = mul %3 1
  %5:i64 = and %4 %4
  %6:i64 = or %5 %5
  %7:i64 = xor %6 0
  %8:i64 = neg %7
  %9:i64 = neg %8
  %10:i64 = min %9 %9
  %11:i64 = max %10 %10
  %12:i64 = sub %0 %0
  %13:i64 = mul %0 0
  %14:i64 = xor %0 %0
  %15:i64 = add %11 %12
  %16:i64 = add %15 %13
  %17:i64 = add %16 %14
  %18:bool = not %1
  %19:bool = not %18
  %20:i64 = sel %19 %17 %17
  ret %20
end
";
    let nir = lower_n2(src);
    let (opt, report) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    // Everything collapses directly to `ret %0` with ZERO instructions!
    assert_eq!(opt.functions[0].total_insts(), 0);
    assert_eq!(
        opt.functions[0].blocks[0].terminator,
        NirTerminator::Return(Some(NirOperand::Value(ValueId(0))))
    );
    assert!(report.total_egraph_rewrites >= 10);
}

// ---------------------------------------------------------------------------
// 4. IEEE-754 Float Safety vs `fast_math`
// ---------------------------------------------------------------------------

#[test]
fn egraph_respects_ieee754_float_safety_and_enables_fast_math_when_opted_in() {
    let src = "\
!N2
fn float_identities %0:f32 -> f32
  %1:f32 = sub %0 0.0
  %2:f32 = mul %1 1.0
  %3:f32 = neg %2
  %4:f32 = neg %3
  %5:f32 = mul %4 0.0
  %6:f32 = sub %4 %4
  %7:f32 = add %5 %6
  ret %7
end
";
    let nir = lower_n2(src);

    // Strict IEEE-754 mode (`fast_math: false`, default):
    // `sub(x, 0.0)`, `mul(x, 1.0)`, `neg(neg(x))` collapse safely to `%0`,
    // whereas `mul(%0, 0.0)` and `sub(%0, %0)` MUST stay (NaN / Inf / -0.0 safety)!
    let strict_cfg = OptConfig {
        fast_math: false,
        ..OptConfig::default()
    };
    let (strict_opt, _) = optimize_nir_module(&nir, &strict_cfg).unwrap();
    strict_opt.validate().unwrap();
    assert!(
        strict_opt.functions[0].total_insts() > 0,
        "strict IEEE-754 mode must not fold `x * 0.0` or `x - x`"
    );
    assert!(
        strict_opt.functions[0].total_insts() < nir.functions[0].total_insts(),
        "strict IEEE-754 mode must still eliminate `x - 0.0`, `x * 1.0`, `neg(neg(x))`"
    );

    // Fast-math mode (`fast_math: true`):
    // `mul(%0, 0.0) -> 0.0`, `sub(%0, %0) -> 0.0`, `0.0 + 0.0 -> 0.0` -> `ret 0.0f32`!
    let (fast_opt, _) = optimize_nir_module(&nir, &OptConfig::fast_math()).unwrap();
    fast_opt.validate().unwrap();
    assert_eq!(fast_opt.functions[0].total_insts(), 0);
    assert_eq!(
        fast_opt.functions[0].blocks[0].terminator,
        NirTerminator::Return(Some(NirOperand::Const(NirConst::F32(0.0))))
    );
}

// ---------------------------------------------------------------------------
// 5. Constant Folding (Ints, Floats, Bools, Cmp, Cast, Clamp)
// ---------------------------------------------------------------------------

#[test]
fn egraph_constant_folding_across_ints_floats_bools_cmp_cast_and_branches() {
    let src = "\
!N2
fn fold_all -> i64
  %0:i64 = add 10 32
  %1:i64 = mul %0 2
  %2:bool = gt %1 50
  %3:i64 = cast i64 %2
  %4:f64 = cast f64 %1
  %5:f64 = add %4 0.5
  %6:f64 = clamp %5 0.0 100.0
  %7:i64 = cast i64 %6
  %8:i64 = add %7 %3
  if_cond %2
    ret %8
  end
  ret 0
end
";
    let nir = lower_n2(src);
    let (opt, report) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    // `((10 + 32) * 2) = 84`, `84 > 50` is `true` -> `1`, `84.5 -> 84`, `84 + 1 = 85`,
    // and `if_cond true` folds into unconditional `Jump(then_bb)` returning `85i64`!
    assert!(report.total_const_folds >= 5);
    assert!(matches!(
        opt.functions[0].blocks[0].terminator,
        NirTerminator::Jump(_)
    ));
    let ret_val = opt.functions[0]
        .blocks
        .iter()
        .find_map(|b| match b.terminator {
            NirTerminator::Return(Some(NirOperand::Const(NirConst::I64(85)))) => Some(85),
            _ => None,
        });
    assert_eq!(ret_val, Some(85));
}

// ---------------------------------------------------------------------------
// 6. Cost-Guided FMA Fusion (`!N2` Only; Never Alters `!N1` `total_arith`)
// ---------------------------------------------------------------------------

#[test]
fn egraph_cost_guided_fma_fusion_n2_only_preserves_n1_total_arith() {
    let n2_src = "\
!N2
fn poly_fma %0:f32 %1:f32 %2:f32 %3:f32 -> f32
  %4:f32 = mul %0 %1
  %5:f32 = add %4 %2
  %6:f32 = mul %5 %1
  %7:f32 = add %3 %6
  %8:f32 = mul %7 %0
  %9:f32 = sub %8 2.5
  ret %9
end
";
    let nir_n2 = lower_n2(n2_src);
    assert_eq!(
        count_inst_matching(&nir_n2, |i| matches!(i, NirInst::Fma { .. })),
        0
    );

    let (opt_n2, report_n2) = optimize_nir_module(&nir_n2, &OptConfig::default()).unwrap();
    opt_n2.validate().unwrap();
    let fma_count = count_inst_matching(&opt_n2, |i| matches!(i, NirInst::Fma { .. }));
    assert_eq!(
        fma_count, 3,
        "expected 3 fused FMAs (mul+add, add+mul, mul-const), got:\n{opt_n2}"
    );
    assert!(report_n2.total_fma_fusions >= 3);
    assert_eq!(opt_n2.functions[0].total_insts(), 3);

    // Verify `!N1` (`total_arith == true`) NEVER fuses to FMA and preserves bit-exact parity.
    let n1_mod = parse_noe("!N1 3\n@ + * r0 r1 r2").unwrap();
    let nir_n1 = lower_n1_module(&n1_mod).unwrap();
    assert!(nir_n1.functions[0].total_arith);
    let (opt_n1, report_n1) = optimize_nir_module(&nir_n1, &OptConfig::default()).unwrap();
    opt_n1.validate().unwrap();
    assert_eq!(report_n1.total_fma_fusions, 0);
    assert_eq!(
        count_inst_matching(&opt_n1, |i| matches!(i, NirInst::Fma { .. })),
        0
    );

    let vm = NoesisVm::default();
    let interp = NirInterp::default();
    let inputs = [1.000_000_1_f64, 1.333_333_333_333_333_3, -1.333_333_3];
    let v_vm = vm.eval(&n1_mod, &inputs).unwrap();
    let v_nir = interp.eval_reflex(&opt_n1, &inputs).unwrap();
    assert_eq!(v_vm, v_nir);
}

// ---------------------------------------------------------------------------
// 7. Bitmask & Shift Strength Reduction (Unsigned vs Signed Soundness)
// ---------------------------------------------------------------------------

#[test]
fn egraph_bitmask_and_shift_strength_reduction_respects_signedness() {
    let src = "\
!N2
fn strength_reduce %0:u64 %1:i64 -> u64
  %2:u64 = mul %0 8
  %3:u64 = div %2 32
  %4:u64 = rem %3 64
  %5:i64 = mul %1 16
  %6:i64 = div %5 4
  %7:i64 = rem %6 8
  %8:u64 = cast u64 %7
  %9:u64 = add %4 %8
  ret %9
end
";
    let nir = lower_n2(src);
    let (opt, report) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    assert!(report.total_strength_reductions >= 4);

    // Unsigned mul/div/rem by powers of 2 -> shl, shr, and
    let shls = count_inst_matching(&opt, |i| {
        matches!(
            i,
            NirInst::BinOp {
                op: NirBinOp::Shl,
                ..
            }
        )
    });
    let shrs = count_inst_matching(&opt, |i| {
        matches!(
            i,
            NirInst::BinOp {
                op: NirBinOp::Shr,
                ..
            }
        )
    });
    let ands = count_inst_matching(&opt, |i| {
        matches!(
            i,
            NirInst::BinOp {
                op: NirBinOp::And,
                rhs: NirOperand::Const(NirConst::U64(63)),
                ..
            }
        )
    });
    assert_eq!(shls, 2, "expected both u64*8 and i64*16 reduced to shl");
    assert_eq!(shrs, 1, "expected unsigned u64/32 reduced to shr");
    assert_eq!(ands, 1, "expected unsigned u64%64 reduced to and(_, 63)");

    // Signed i64 div/rem MUST remain div/rem (negative rounding differs from arithmetic shift/mask!)
    let divs = count_inst_matching(&opt, |i| {
        matches!(
            i,
            NirInst::BinOp {
                op: NirBinOp::Div,
                ..
            }
        )
    });
    let rems = count_inst_matching(&opt, |i| {
        matches!(
            i,
            NirInst::BinOp {
                op: NirBinOp::Rem,
                ..
            }
        )
    });
    assert_eq!(divs, 1, "signed i64 div must NOT be reduced to shr");
    assert_eq!(rems, 1, "signed i64 rem must NOT be reduced to and");
}

// ---------------------------------------------------------------------------
// 8. Branchless `Select` Canonicalization
// ---------------------------------------------------------------------------

#[test]
fn egraph_branchless_select_canonicalization() {
    let src = "\
!N2
fn select_canon %0:bool %1:i64 %2:i64 -> i64
  %3:i64 = sel true %1 %2
  %4:i64 = sel false %1 %3
  %5:i64 = sel %0 %4 %4
  %6:bool = sel %0 true false
  %7:bool = not %6
  %8:i64 = sel %7 %2 %5
  %9:i64 = sel %0 %8 %2
  ret %9
end
";
    let nir = lower_n2(src);
    let (opt, report) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    // `sel(true, %1, %2) -> %1`, `sel(false, %1, %1) -> %1`, `sel(%0, %1, %1) -> %1`,
    // `sel(%0, true, false) -> %0`, `sel(not(%0), %2, %1) -> sel(%0, %1, %2)`,
    // `sel(%0, sel(%0, %1, %2), %2) -> sel(%0, %1, %2)`!
    // Total result: ONE single `sel %0, %1, %2` instruction!
    assert_eq!(
        opt.functions[0].total_insts(),
        1,
        "expected collapse to a single Select instruction, got:\n{opt}"
    );
    assert!(matches!(
        opt.functions[0].blocks[0].insts[0],
        NirInst::Select {
            cond: NirOperand::Value(ValueId(0)),
            on_true: NirOperand::Value(ValueId(1)),
            on_false: NirOperand::Value(ValueId(2)),
            ..
        }
    ));
    assert!(report.total_egraph_rewrites >= 5);
}

// ---------------------------------------------------------------------------
// 9. Automatic CSE & Effect-Barrier Soundness
// ---------------------------------------------------------------------------

#[test]
fn egraph_automatic_cse_and_effect_barrier_soundness() {
    let src = "\
!N2
fn cse_and_barriers %0:mut<u64> %1:u64 %2:u64 -> u64
  %3:usize = len %0
  guard <= 4 %3
  %4:u64 = add %1 %2
  %5:u64 = add %2 %1
  %6:u64 = mul %1 8
  %7:u64 = shl %1 3
  %8:u64 = ld %0 0
  %9:u64 = ld %0 0
  st %0 0 %4
  %10:u64 = ld %0 0
  %11:u64 = add %4 %5
  %12:u64 = add %6 %7
  %13:u64 = add %8 %9
  %14:u64 = add %11 %12
  %15:u64 = add %14 %13
  %16:u64 = add %15 %10
  ret %16
end
";
    let nir = lower_n2(src);
    let (opt, report) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    // 1. `%8 = ld %0 0` and `%9 = ld %0 0` before `st` are CSE'd into ONE load.
    // 2. `%10 = ld %0 0` AFTER `st %0 0 %4` MUST NOT be CSE'd with `%8` (barrier respected!).
    let loads = count_inst_matching(&opt, |i| matches!(i, NirInst::SliceLoad { .. }));
    assert_eq!(
        loads, 2,
        "expected 1 pre-store CSE'd load + 1 post-store load, got {loads}:\n{opt}"
    );

    // 3. `add %1 %2` and `add %2 %1` merge via commutativity CSE; `mul %1 8` and `shl %1 3`
    //    merge via post-rewrite hash-consing CSE!
    let shls = count_inst_matching(&opt, |i| {
        matches!(
            i,
            NirInst::BinOp {
                op: NirBinOp::Shl,
                ..
            }
        )
    });
    assert_eq!(shls, 1, "mul(%1, 8) and shl(%1, 3) must CSE into one shl");
    assert!(report.total_cse_eliminated >= 2);
}

// ---------------------------------------------------------------------------
// 10. Value-Range Propagation (Bitmask, Clamp, GuardLe, GuardPow2, Loop Widening)
// ---------------------------------------------------------------------------

#[test]
fn range_propagation_tracks_bitmasks_clamps_guards_and_loop_widening() {
    let src = "\
!N2
fn range_kernel %0:u64 %1:usize %2:i64 -> u64
  guard <= %1 100
  guard_pow2 %1
  %3:u64 = and %0 15
  %4:i64 = clamp %2 10 50
  %5:bool = lt %3 100
  %6:u64 = cast u64 %5
  %7:u64 = add %3 %6
  var %8:u64 = 0
  for_range %9 0 %1
    %10:u64 = add %8 1
    set %8 = %10
  end
  %11:u64 = add %7 %8
  ret %11
end
";
    let nir = lower_n2(src);
    let ranges = analyze_function_ranges(&nir.functions[0]);

    // Param %1 refined by `guard <= %1 100` AND `guard_pow2 %1` -> [1, 100] & pow2!
    let p1 = ranges.get_value(ValueId(1)).unwrap();
    assert_eq!(p1, Interval::new(1, 100));
    assert!(ranges.pow2_values.contains(&ValueId(1)));

    // `%3 = and %0 15` -> [0, 15]
    let v_and = nir.functions[0].blocks[0]
        .insts
        .iter()
        .find_map(|i| match *i {
            NirInst::BinOp {
                dst,
                op: NirBinOp::And,
                ..
            } => Some(dst),
            _ => None,
        })
        .unwrap();
    assert_eq!(ranges.get_value(v_and), Some(Interval::new(0, 15)));

    // `%4 = clamp %2 10 50` -> [10, 50]
    let v_clamp = nir.functions[0].blocks[0]
        .insts
        .iter()
        .find_map(|i| match *i {
            NirInst::Clamp { dst, .. } => Some(dst),
            _ => None,
        })
        .unwrap();
    assert_eq!(ranges.get_value(v_clamp), Some(Interval::new(10, 50)));

    // `%5 = cmp.lt %3 100` is statically proven ALWAYS TRUE `[1, 1]` because `[0, 15] < 100`!
    let v_cmp = nir.functions[0].blocks[0]
        .insts
        .iter()
        .find_map(|i| match *i {
            NirInst::Cmp { dst, .. } => Some(dst),
            _ => None,
        })
        .unwrap();
    assert_eq!(ranges.get_value(v_cmp), Some(Interval::point(1)));

    // `%7 = add [0, 15] [1, 1]` -> `[1, 16]`
    let v_add = nir.functions[0].blocks[0]
        .insts
        .iter()
        .find_map(|i| match *i {
            NirInst::BinOp {
                dst,
                op: NirBinOp::Add,
                ..
            } => Some(dst),
            _ => None,
        })
        .unwrap();
    assert_eq!(ranges.get_value(v_add), Some(Interval::new(1, 16)));

    // Loop slot widening terminates with sound non-negative bounds for `$s0` (`var %8`)!
    assert!(!ranges.slot_ranges.is_empty());
    for iv in ranges.slot_ranges.values() {
        assert!(iv.min >= 0);
    }
}

// ---------------------------------------------------------------------------
// 11. Narrow-Lane SIMD Strip-Mining Plan (`u8` 64-wide & `u16` 32-wide)
// ---------------------------------------------------------------------------

#[test]
fn narrow_simd_strip_mining_detects_u8_64wide_and_u16_32wide_and_skips_unbounded() {
    let src = "\
!N2
fn count_matches_u8 %0:ro<u8> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u8 = ld %0 %3
    %5:bool = eq %4 44
    %6:u64 = sel %5 1 0
    yield %6
  ret %2
end

fn sum_bytes_u16 %0:ro<u8> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u8 = ld %0 %3
    %5:u64 = cast u64 %4
    yield %5
  ret %2
end

fn sum_masked_u16 %0:ro<u64> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u64 = ld %0 %3
    %5:u64 = and %4 63
    yield %5
  ret %2
end

fn sum_unbounded %0:ro<u64> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u64 = ld %0 %3
    yield %4
  ret %2
end
";
    let nir = lower_n2(src);
    let (opt, report) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    // 1. `count_matches_u8`: yield in [0, 1] -> u8, 64-wide AVX-512, 255 blocks
    let p_u8 = &report.functions[0].narrow_simd_plans;
    assert_eq!(p_u8.len(), 1);
    assert_eq!(p_u8[0].lane_type, NarrowLaneType::U8);
    assert_eq!(p_u8[0].simd_lanes_512, 64);
    assert_eq!(p_u8[0].simd_lanes_256, 32);
    assert_eq!(p_u8[0].yield_range, Interval::new(0, 1));
    assert_eq!(p_u8[0].max_strip_mine_blocks, 255);

    // 2. `sum_bytes_u16`: yield in [0, 255] -> u16, 32-wide AVX-512, 257 blocks
    let p_u16 = &report.functions[1].narrow_simd_plans;
    assert_eq!(p_u16.len(), 1);
    assert_eq!(p_u16[0].lane_type, NarrowLaneType::U16);
    assert_eq!(p_u16[0].simd_lanes_512, 32);
    assert_eq!(p_u16[0].yield_range, Interval::new(0, 255));
    assert_eq!(p_u16[0].max_strip_mine_blocks, 65535 / 255);

    // 3. `sum_masked_u16`: `x & 63` -> yield in [0, 63] -> u16, 32-wide AVX-512, 1040 blocks
    let p_mask = &report.functions[2].narrow_simd_plans;
    assert_eq!(p_mask.len(), 1);
    assert_eq!(p_mask[0].lane_type, NarrowLaneType::U16);
    assert_eq!(p_mask[0].yield_range, Interval::new(0, 63));
    assert_eq!(p_mask[0].max_strip_mine_blocks, 65535 / 63);

    // 4. `sum_unbounded`: full u64 range -> no narrow strip-mining plan
    assert!(report.functions[3].narrow_simd_plans.is_empty());
}

// ---------------------------------------------------------------------------
// 12. DCE Removes Dead Pure Code & Preserves Every Effectful Instruction
// ---------------------------------------------------------------------------

#[test]
fn dce_removes_dead_pure_chains_and_preserves_all_effectful_ops() {
    let src = "\
!N2
fn side_effect_sink %0:usize -> void
  ret
end

fn dce_test %0:mut<u64> %1:arena %2:usize -> usize
  requires >= len(%0) 4
  ensures >= ret 0
  %3:usize = len %0
  guard <= 4 %3
  %4:usize = add %2 10
  %5:usize = mul %4 3
  %6:u64 = ld %0 1
  %7:u64 = cast u64 %5
  %13:u64 = xor %7 %6
  prefetch %0 2
  %14:u64 = cast u64 %2
  st %0 0 %14
  call side_effect_sink %2
  arena_alloc %8:mut<u64> %1 2
  split_mut %8 1 -> %9 %10
  own_alloc %11:own<u64> 4
  own_ro %12:ro<u64> %11
  own_free %11
  ret %2
end
";
    let nir = lower_n2(src);
    let (opt, report) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    let f = &opt.functions[1];
    // Dead pure instructions (`%4`, `%5`, `%6`, `%7`, `%13`) must be completely eliminated.
    assert!(
        report.functions[1].dce_eliminated > 0 || f.total_insts() < nir.functions[1].total_insts()
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(
            i,
            NirInst::BinOp { .. } | NirInst::SliceLoad { .. }
        )),
        0,
        "dead pure BinOp and SliceLoad must be eliminated:\n{opt}"
    );

    // Every effectful/contract/ownership op must be preserved!
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::Requires(_))),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::Ensures(_))),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::GuardLe { .. })),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::Prefetch { .. })),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::SliceStore { .. })),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::Call { .. })),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::ArenaAlloc { .. })),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::SplitMut { .. })),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::OwnAlloc { .. })),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::OwnRo { .. })),
        1
    );
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::OwnFree { .. })),
        1
    );
    assert_eq!(
        f.blocks[0].terminator,
        NirTerminator::Return(Some(NirOperand::Value(ValueId(2))))
    );
}

// ---------------------------------------------------------------------------
// 13. Redundant Guard Elimination (Same Block, Dominated Blocks, Non-Dom Sibling)
// ---------------------------------------------------------------------------

#[test]
fn redundant_guard_elimination_dom_tree_scoped() {
    // Construct a CFG directly to test both dominated duplicates and non-dominating sibling guards.
    let func = NirFunction {
        name: "guard_dom_test".to_string(),
        params: vec![
            NirParam {
                value: ValueId(0),
                ty: NirType::Scalar(ScalarType::Usize),
            },
            NirParam {
                value: ValueId(1),
                ty: NirType::Scalar(ScalarType::Usize),
            },
            NirParam {
                value: ValueId(2),
                ty: NirType::Scalar(ScalarType::Bool),
            },
        ],
        ret_type: NirType::Scalar(ScalarType::Usize),
        total_arith: false,
        value_types: vec![
            NirType::Scalar(ScalarType::Usize),
            NirType::Scalar(ScalarType::Usize),
            NirType::Scalar(ScalarType::Bool),
        ],
        slots: Vec::new(),
        blocks: vec![
            // bb0 (entry): guard_le %0, %1 (kept), duplicate guard_le %0, %1 (eliminated),
            // guard_pow2 %1 (kept), trivial guard_le 4, 8 (eliminated), trivial guard_pow2 16 (eliminated)
            NirBlock {
                id: BlockId(0),
                insts: vec![
                    NirInst::GuardLe {
                        lhs: NirOperand::Value(ValueId(0)),
                        rhs: NirOperand::Value(ValueId(1)),
                    },
                    NirInst::GuardLe {
                        lhs: NirOperand::Value(ValueId(0)),
                        rhs: NirOperand::Value(ValueId(1)),
                    },
                    NirInst::GuardPow2 {
                        op: NirOperand::Value(ValueId(1)),
                    },
                    NirInst::GuardLe {
                        lhs: NirOperand::Const(NirConst::Usize(4)),
                        rhs: NirOperand::Const(NirConst::Usize(8)),
                    },
                    NirInst::GuardPow2 {
                        op: NirOperand::Const(NirConst::Usize(16)),
                    },
                ],
                terminator: NirTerminator::CondBranch {
                    cond: NirOperand::Value(ValueId(2)),
                    then_bb: BlockId(1),
                    else_bb: BlockId(2),
                },
            },
            // bb1 (then): dominated duplicate guard_le %0, %1 & guard_pow2 %1 (both eliminated!),
            // plus branch-local guard_le 1, %0 (kept!)
            NirBlock {
                id: BlockId(1),
                insts: vec![
                    NirInst::GuardLe {
                        lhs: NirOperand::Value(ValueId(0)),
                        rhs: NirOperand::Value(ValueId(1)),
                    },
                    NirInst::GuardPow2 {
                        op: NirOperand::Value(ValueId(1)),
                    },
                    NirInst::GuardLe {
                        lhs: NirOperand::Const(NirConst::Usize(1)),
                        rhs: NirOperand::Value(ValueId(0)),
                    },
                ],
                terminator: NirTerminator::Jump(BlockId(3)),
            },
            // bb2 (else): NOT dominated by bb1, so `guard_le 1, %0` MUST BE KEPT!
            NirBlock {
                id: BlockId(2),
                insts: vec![NirInst::GuardLe {
                    lhs: NirOperand::Const(NirConst::Usize(1)),
                    rhs: NirOperand::Value(ValueId(0)),
                }],
                terminator: NirTerminator::Jump(BlockId(3)),
            },
            // bb3 (merge): NOT dominated by bb1 or bb2, so `guard_le 1, %0` is kept,
            // while dominated `guard_pow2 %1` is eliminated!
            NirBlock {
                id: BlockId(3),
                insts: vec![
                    NirInst::GuardPow2 {
                        op: NirOperand::Value(ValueId(1)),
                    },
                    NirInst::GuardLe {
                        lhs: NirOperand::Const(NirConst::Usize(1)),
                        rhs: NirOperand::Value(ValueId(0)),
                    },
                ],
                terminator: NirTerminator::Return(Some(NirOperand::Value(ValueId(0)))),
            },
        ],
        loop_hints: Vec::new(),
    };

    let module = NirModule {
        dialect: NirDialect::SystemsN2,
        schemas: Vec::new(),
        cells: Vec::new(),
        extern_fns: Vec::new(),
        functions: vec![func],
        entry: Some(0),
    };
    module.validate().unwrap();

    let (opt, report) = optimize_nir_module(&module, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    // 6 redundant/trivial guards eliminated: 3 in bb0 + 2 in bb1 + 1 in bb3!
    assert_eq!(report.total_guards_eliminated, 6);
    // 5 guards remain: 2 in bb0 (`%0<=%1`, `pow2(%1)`) + 1 each in bb1, bb2, bb3 (`1<=%0`).
    assert_eq!(opt.functions[0].blocks[0].insts.len(), 2);
    assert_eq!(opt.functions[0].blocks[1].insts.len(), 1);
    assert_eq!(opt.functions[0].blocks[2].insts.len(), 1);
    assert_eq!(opt.functions[0].blocks[3].insts.len(), 1);
}

// ---------------------------------------------------------------------------
// 14. LICM Hoisting (`Len`, Invariant `ColRo`, Pure ALU Out of Loops)
// ---------------------------------------------------------------------------

#[test]
fn licm_hoists_len_col_ro_and_pure_alu_into_preheader() {
    let src = "\
!N2
schema Vec2
  x:f32
  y:f32
end

fn licm_kernel %0:soa_ro<Vec2> %1:mut<f32> %2:f32 %3:f32 -> void
  %4:usize = len %0
  %5:usize = len %1
  guard <= %4 %5
  for_range %6 0 %4
    %7:usize = len %0
    col_ro %8:ro<f32> %0 x
    %9:f32 = add %2 %3
    %10:f32 = mul %9 2.0
    %11:f32 = cast f32 %7
    %12:f32 = add %10 %11
    %13:f32 = ld %8 %6
    %14:f32 = add %13 %12
    st %1 %6 %14
  end
  ret
end
";
    let nir = lower_n2(src);
    let loop_hint = nir.functions[0].loop_hints[0];
    let preheader_before = nir.functions[0].blocks[0].insts.len();

    let (opt, report) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    // `len %0`, `col_ro %0.x`, `add %2 %3`, `mul %9 2.0`, `cast f32 %7`, `add %10 %11`
    // MUST ALL be hoisted out of the loop body into preheader `bb0`, AND hoisted `len %0`
    // then CSEs with existing `%4 = len %0` in `bb0`!
    assert!(
        report.total_licm_hoisted >= 5,
        "expected >= 5 loop-invariant instructions hoisted, got {}:\n{opt}",
        report.total_licm_hoisted
    );
    assert!(opt.functions[0].blocks[0].insts.len() > preheader_before);

    // Inside the loop body (`bb2`, successor of `header`), NO `Len` and NO `ColRo` remain!
    let header_bb = loop_hint.header.0 as usize;
    let body_bb = match opt.functions[0].blocks[header_bb].terminator {
        NirTerminator::CondBranch { then_bb, .. } => then_bb.0 as usize,
        _ => panic!("expected CondBranch at loop header"),
    };
    let body_insts = &opt.functions[0].blocks[body_bb].insts;
    assert!(
        !body_insts
            .iter()
            .any(|i| matches!(i, NirInst::Len { .. } | NirInst::ColRo { .. })),
        "Len and ColRo must be hoisted out of loop body, got:\n{opt}"
    );
    // Loop-variant `SliceLoad` and `SliceStore` MUST stay in the loop body!
    assert!(body_insts
        .iter()
        .any(|i| matches!(i, NirInst::SliceLoad { .. })));
    assert!(body_insts
        .iter()
        .any(|i| matches!(i, NirInst::SliceStore { .. })));
}

// ---------------------------------------------------------------------------
// 15. Auto-SoA Layout Analysis, Bandwidth Savings & Safe Dead `ColRo` Pruning
// ---------------------------------------------------------------------------

#[test]
fn auto_soa_analysis_computes_bandwidth_savings_and_prunes_dead_col_ro() {
    let src = "\
!N2
schema Particle
  x:f32
  y:f32
  z:f32
  vx:f32
  vy:f32
  vz:f32
  id:u64
  tag:u32
end

fn sum_xy_hot %0:soa_ro<Particle> -> f32
  %1:usize = len %0
  col_ro %2:ro<f32> %0 x
  col_ro %3:ro<f32> %0 y
  col_ro %4:ro<f32> %0 z
  col_ro %5:ro<u64> %0 id
  %6:f32 = reduce_add 0.0 %1 %7
    %8:f32 = ld %2 %7
    %9:f32 = ld %3 %7
    %10:f32 = add %8 %9
    yield %10
  ret %6
end
";
    let nir = lower_n2(src);
    assert_eq!(
        count_inst_matching(&nir, |i| matches!(i, NirInst::ColRo { .. })),
        4
    );

    let (opt, report) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();

    // Dead `col_ro z` and `col_ro id` MUST be safely pruned!
    assert_eq!(report.total_dead_col_ro_pruned, 2);
    assert_eq!(
        count_inst_matching(&opt, |i| matches!(i, NirInst::ColRo { .. })),
        2
    );

    assert_eq!(report.soa_reports.len(), 1);
    let soa = &report.soa_reports[0];
    assert_eq!(soa.schema_name, "Particle");
    assert_eq!(soa.total_columns, 8);
    assert_eq!(soa.hot_columns, 2);
    assert_eq!(soa.cold_columns, 6);
    assert!((soa.hot_column_ratio - 0.25).abs() < 1e-9);
    assert!((soa.cold_column_ratio - 0.75).abs() < 1e-9);
    // C-ABI AoS stride: 6*f32 (24B) + u64 (8B, aligned at 24) + u32 (4B at 32) + 4B tail pad = 40B
    assert_eq!(soa.aos_stride_bytes, 40);
    // SoA hot columns: x(4B) + y(4B) = 8B => 80% cache-line bandwidth savings (5.0x multiplier)!
    assert_eq!(soa.soa_hot_bytes_per_elem, 8);
    assert!((soa.cache_line_bandwidth_savings - 0.80).abs() < 1e-9);
    assert!((soa.bandwidth_multiplier - 5.0).abs() < 1e-9);
    assert_eq!(soa.dead_col_ro_pruned, 2);

    // Hot columns must have in-loop load counts recorded!
    let col_x = soa.columns.iter().find(|c| c.field_name == "x").unwrap();
    assert!(col_x.is_hot);
    assert_eq!(col_x.loads_in_loops, 1);
    let col_id = soa.columns.iter().find(|c| c.field_name == "id").unwrap();
    assert!(!col_id.is_hot);
    assert_eq!(col_id.ro_projections, 0);
}

// ---------------------------------------------------------------------------
// 16. End-to-End Semantic Parity on `examples/dex_pen_spin.noe` (256 Rollouts!)
// ---------------------------------------------------------------------------

#[test]
fn dex_pen_spin_e2e_optimized_noeb_v2_256_rollouts_bit_exact_parity() {
    let src = fs::read_to_string("examples/dex_pen_spin.noe").unwrap();
    let n1_mod = parse_noe(&src).unwrap();
    let nir_raw = lower_n1_module(&n1_mod).unwrap();

    let (nir_opt, report) = optimize_nir_module(&nir_raw, &OptConfig::default()).unwrap();
    nir_opt.validate().unwrap();
    assert_eq!(report.total_fma_fusions, 0);

    // Lossless `.noeb` v2 roundtrip AFTER optimization!
    let encoded = encode_noeb_v2(&nir_opt);
    assert!(encoded.starts_with(NOEB_V2_MAGIC));
    let nir_decoded = decode_noeb_v2(&encoded).unwrap();
    assert_eq!(nir_opt, nir_decoded);
    assert_eq!(nir_opt.structural_hash(), nir_decoded.structural_hash());

    let vm = NoesisVm::default();
    let interp = NirInterp::default();

    // Exact same deterministic RNG sequence as tests/pen_spin_parity.rs & tests/nir_unified.rs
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
        let (nir_val, nir_stats) = interp.eval_reflex_traced(&nir_decoded, &eye).unwrap();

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

    // Also verify `dex_pen_spin_thick.noe` and `reflex_classifier.noe` parity after optimization!
    let thick_mod =
        parse_noe(&fs::read_to_string("examples/dex_pen_spin_thick.noe").unwrap()).unwrap();
    let (thick_opt, _) =
        optimize_nir_module(&lower_n1_module(&thick_mod).unwrap(), &OptConfig::default()).unwrap();
    let thick_dec = decode_noeb_v2(&encode_noeb_v2(&thick_opt)).unwrap();
    let eye = [0.01, -0.02, 0.21, 0.7, -0.7, 0.05];
    assert_eq!(
        vm.eval(&thick_mod, &eye).unwrap(),
        interp.eval_reflex(&thick_dec, &eye).unwrap()
    );

    let cls_mod =
        parse_noe(&fs::read_to_string("examples/reflex_classifier.noe").unwrap()).unwrap();
    let (cls_opt, _) =
        optimize_nir_module(&lower_n1_module(&cls_mod).unwrap(), &OptConfig::default()).unwrap();
    let cls_dec = decode_noeb_v2(&encode_noeb_v2(&cls_opt)).unwrap();
    let cls_in = [-0.8, 0.9, 0.2, 0.1];
    assert_eq!(
        vm.eval(&cls_mod, &cls_in).unwrap(),
        interp.eval_reflex(&cls_dec, &cls_in).unwrap()
    );
    assert_eq!(
        interp.eval_reflex(&cls_dec, &cls_in).unwrap(),
        Value::Scalar(1.0)
    );
}

// ---------------------------------------------------------------------------
// 17. End-to-End Optimization on ALL 4 `examples/sys/*.noe` Benchmark Modules
// ---------------------------------------------------------------------------

#[test]
fn all_four_sys_examples_optimize_validate_roundtrip_and_show_real_gains() {
    let sys_files = [
        "examples/sys/systems_kernels.noe",
        "examples/sys/json_parser.noe",
        "examples/sys/swisstable.noe",
        "examples/sys/quicksort.noe",
    ];

    let cfg = OptConfig::default();

    for path in sys_files {
        let src = fs::read_to_string(path).expect("example file must exist");
        let nir_raw = lower_n2(&src);

        let (opt1, report1) = optimize_nir_module(&nir_raw, &cfg)
            .unwrap_or_else(|e| panic!("optimization failed for {path}: {e}"));
        opt1.validate()
            .unwrap_or_else(|e| panic!("post-opt validate failed for {path}: {e}"));

        // Determinism: running the optimizer a second time from the same input yields
        // the exact same BLAKE3-256 structural hash!
        let (opt2, _) = optimize_nir_module(&nir_raw, &cfg).unwrap();
        assert_eq!(
            opt1.structural_hash(),
            opt2.structural_hash(),
            "optimizer must be 100% deterministic on {path}"
        );

        // Lossless `.noeb` v2 binary roundtrip!
        let raw_bytes = encode_noeb_v2(&nir_raw);
        let opt_bytes = encode_noeb_v2(&opt1);
        assert!(opt_bytes.starts_with(NOEB_V2_MAGIC));
        let decoded = decode_noeb_v2(&opt_bytes)
            .unwrap_or_else(|e| panic!(".noeb v2 decode failed for {path}: {e}"));
        assert_eq!(
            opt1, decoded,
            "lossless .noeb v2 roundtrip failed for {path}"
        );
        assert_eq!(opt1.structural_hash(), decoded.structural_hash());

        // Real instruction count reduction on EVERY flagship benchmark module!
        assert!(
            report1.total_insts_after < report1.total_insts_before,
            "expected instruction reduction on {path}, got {} -> {}\n{}",
            report1.total_insts_before,
            report1.total_insts_after,
            report1.render_summary()
        );
        assert!(
            opt_bytes.len() <= raw_bytes.len(),
            "expected optimized .noeb v2 ({}) <= raw ({}) on {path}",
            opt_bytes.len(),
            raw_bytes.len()
        );

        // Module-specific real optimization verifications:
        if path.ends_with("systems_kernels.noe") {
            // `q8_batch_rerank` fuses `add(cur_acc, mul(%19, %20))` -> FMA!
            assert!(
                report1.total_fma_fusions >= 1,
                "expected FMA fusion in systems_kernels.noe:\n{}",
                report1.render_summary()
            );
            // `branchless_lower_bound_batch` strength-reduces `mul %7 4 -> shl %7 2`
            // and simplifies `add %8 0 -> %8`!
            assert!(
                report1.total_strength_reductions >= 1,
                "expected shift strength reduction in systems_kernels.noe:\n{}",
                report1.render_summary()
            );
            // `json_delim_scan` emits a 64-wide u8 NarrowSimdPlan!
            let delim_plan = report1
                .narrow_simd_plans
                .iter()
                .find(|p| p.function == "json_delim_scan")
                .expect("expected NarrowSimdPlan on json_delim_scan");
            assert_eq!(delim_plan.lane_type, NarrowLaneType::U8);
            assert_eq!(delim_plan.simd_lanes_512, 64);
            assert_eq!(delim_plan.yield_range, Interval::new(0, 1));
        }

        if path.ends_with("json_parser.noe") {
            // `mul %9 64 -> shl %9 6` and `mul %7 64 -> shl %7 6` + SlotLoad CSE!
            assert!(
                report1.total_strength_reductions >= 2,
                "expected >= 2 shift reductions in json_parser.noe:\n{}",
                report1.render_summary()
            );
            assert!(
                report1.total_cse_eliminated >= 5,
                "expected CSE eliminations in json_parser.noe:\n{}",
                report1.render_summary()
            );
        }

        if path.ends_with("swisstable.noe") || path.ends_with("quicksort.noe") {
            assert!(
                report1.total_cse_eliminated > 0 || report1.total_egraph_rewrites > 0,
                "expected CSE or e-graph rewrites in {path}:\n{}",
                report1.render_summary()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 18. Cost Model Sensitivity (Custom CostModel Changes Extraction Choice)
// ---------------------------------------------------------------------------

#[test]
fn egraph_custom_cost_model_steers_extraction() {
    let f32_ty = NirType::Scalar(ScalarType::F32);
    let mut eg = EGraph::new();
    let a = eg.add(ENode::Opaque(ValueId(0)), f32_ty.clone());
    let b = eg.add(ENode::Opaque(ValueId(1)), f32_ty.clone());
    let c = eg.add(ENode::Opaque(ValueId(2)), f32_ty.clone());
    let mul = eg.add(ENode::BinOp(NirBinOp::Mul, a, b), f32_ty.clone());
    let root = eg.add(ENode::BinOp(NirBinOp::Add, mul, c), f32_ty);

    let st = saturate_egraph(&mut eg, &OptConfig::default(), false);
    assert!(st.fma_fusions >= 1);

    // Default hardware cost model: `fma` (5) < `mul` (5) + `add` (2) = 7 -> selects FMA!
    let default_tbl = eg.extract_all(&CostModel::default());
    assert!(matches!(
        default_tbl.best_node(&eg, root),
        Some(ENode::Fma(_, _, _))
    ));

    // Penalized FMA cost model (e.g. target without HW FMA): `fma` (100) > `mul + add` (7) -> selects Add!
    let no_fma_cost = CostModel {
        fma_cost: 100,
        ..CostModel::default()
    };
    let alt_tbl = eg.extract_all(&no_fma_cost);
    assert!(matches!(
        alt_tbl.best_node(&eg, root),
        Some(ENode::BinOp(NirBinOp::Add, _, _))
    ));
}

// ---------------------------------------------------------------------------
// 19. Comparison Negation & Reflexive Simplification
// ---------------------------------------------------------------------------

#[test]
fn egraph_comparison_negation_and_reflexive_identities() {
    let mut eg = EGraph::new();
    let i64_ty = NirType::Scalar(ScalarType::I64);
    let bool_ty = NirType::Scalar(ScalarType::Bool);

    let x = eg.add(ENode::Opaque(ValueId(0)), i64_ty.clone());
    let y = eg.add(ENode::Opaque(ValueId(1)), i64_ty);

    let eq_xx = eg.add(ENode::Cmp(CmpOp::Eq, x, x), bool_ty.clone());
    let lt_xx = eg.add(ENode::Cmp(CmpOp::Lt, x, x), bool_ty.clone());
    let lt_xy = eg.add(ENode::Cmp(CmpOp::Lt, x, y), bool_ty.clone());
    let not_lt = eg.add(ENode::UnaryOp(NirUnaryOp::Not, lt_xy), bool_ty);

    saturate_egraph(&mut eg, &OptConfig::default(), false);
    let tbl = eg.extract_all(&CostModel::default());

    assert_eq!(
        tbl.best_node(&eg, eq_xx),
        Some(&ENode::Const(ConstKey::Bool(true)))
    );
    assert_eq!(
        tbl.best_node(&eg, lt_xx),
        Some(&ENode::Const(ConstKey::Bool(false)))
    );
    // `not(lt(x, y))` -> `ge(x, y)` (cost 2 vs cost 4 for `not(lt(x, y))`)!
    assert!(matches!(
        tbl.best_node(&eg, not_lt),
        Some(ENode::Cmp(CmpOp::Ge, _, _))
    ));
}

// ---------------------------------------------------------------------------
// 20. Nested-Loop Multi-Level LICM, Idempotence & Optimization Telemetry
// ---------------------------------------------------------------------------

#[test]
fn nested_loop_licm_idempotence_and_report_summary_across_all_examples() {
    // Nested loop with invariant computation in inner loop that should hoist out of BOTH loops!
    let nested_src = "\
!N2
fn nested_licm %0:mut<u64> %1:usize %2:u64 %3:u64 -> void
  %4:usize = len %0
  %5:usize = mul_checked %1 %1
  guard <= %5 %4
  for_range %6 0 %1
    %7:usize = mul %6 %1
    for_range %8 0 %1
      %9:u64 = add %2 %3
      %10:u64 = mul %9 4
      %11:usize = add %7 %8
      st %0 %11 %10
    end
  end
  ret
end
";
    let nir = lower_n2(nested_src);
    let (opt, rep) = optimize_nir_module(&nir, &OptConfig::default()).unwrap();
    opt.validate().unwrap();
    // `%9 = add %2 %3` and `%10 = shl %9 2` hoist out of inner loop AND outer loop into bb0!
    assert!(
        rep.total_licm_hoisted >= 4,
        "got:\n{}\n{opt}",
        rep.render_summary()
    );
    assert!(rep.render_summary().contains("NIR OptReport:"));

    // Verify idempotence (`optimize(optimize(m)) == optimize(m)`) and print stats across all examples!
    let all_n2 = [
        "examples/sys/systems_kernels.noe",
        "examples/sys/json_parser.noe",
        "examples/sys/swisstable.noe",
        "examples/sys/quicksort.noe",
    ];
    let cfg = OptConfig::default();
    for path in all_n2 {
        let src = fs::read_to_string(path).unwrap();
        let raw = lower_n2(&src);
        let (opt1, rep1) = optimize_nir_module(&raw, &cfg).unwrap();
        let (opt2, rep2) = optimize_nir_module(&opt1, &cfg).unwrap();
        assert!(!rep1.render_summary().is_empty());
        assert_eq!(
            opt1.total_insts(),
            opt2.total_insts(),
            "second optimization pass should stabilize inst count on {path} (rep2: {})",
            rep2.render_summary()
        );
        assert_eq!(
            opt1.structural_hash(),
            opt2.structural_hash(),
            "optimizer must be idempotent on {path}"
        );
    }

    let pen_src = fs::read_to_string("examples/dex_pen_spin.noe").unwrap();
    let pen_raw = lower_n1_module(&parse_noe(&pen_src).unwrap()).unwrap();
    let (pen_opt1, pen_rep1) = optimize_nir_module(&pen_raw, &cfg).unwrap();
    let (pen_opt2, _) = optimize_nir_module(&pen_opt1, &cfg).unwrap();
    assert!(!pen_rep1.render_summary().is_empty());
    assert_eq!(pen_opt1.structural_hash(), pen_opt2.structural_hash());
}
