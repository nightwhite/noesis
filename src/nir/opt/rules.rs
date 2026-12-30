//! Algebraic, Constant-Folding, and Hardware-Aware E-Graph Rewrite Rules over `NIR`.
//!
//! All rewrite rules strictly preserve:
//! - Static `NirType` (never collapses a `ReflexVec` into a scalar constant)
//! - `!N1` `total_arith` bit-exact semantics (sanitized `f64`, zero FMA reassociation on `!N1`)
//! - Strict IEEE-754 float safety (NaN, Inf, `-0.0`) unless `config.fast_math` is enabled

use crate::ir::sanitize_f64;
use crate::nir::ir::{NirBinOp, NirType, NirUnaryOp};
use crate::nir::opt::egraph::{ConstKey, EGraph, ENode, Id};
use crate::nir::opt::OptConfig;
use crate::sys::ast::{CmpOp, ScalarType};

/// Summary telemetry returned by [`saturate_egraph`].
#[derive(Debug, Clone, Default)]
pub struct SaturationStats {
    pub iters: usize,
    pub rewrites: usize,
    pub fma_fusions: usize,
    pub strength_reductions: usize,
    pub const_folds: usize,
    pub peak_nodes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuleKind {
    Algebraic,
    ConstFold,
    FmaFusion,
    StrengthReduction,
    SelectCanon,
    Commutativity,
}

enum RewriteAction {
    /// Union `target` directly with an already-existing e-class `rhs`.
    UnionExisting { target: Id, rhs: Id, kind: RuleKind },
    /// Add `node` (with optional helper const nodes) and union with `target`.
    AddNode {
        target: Id,
        node: ENode,
        ty: NirType,
        kind: RuleKind,
    },
    /// Add a constant `c` and union with `target`.
    AddConst {
        target: Id,
        val: ConstKey,
        kind: RuleKind,
    },
    /// Strength-reduce binary op with an immediate constant operand `BinOp(op, x, Const(c))`.
    AddBinConst {
        target: Id,
        op: NirBinOp,
        lhs: Id,
        rhs_const: ConstKey,
        ty: NirType,
        kind: RuleKind,
    },
    /// Fuse `sub(mul(a, b), Const(c)) -> fma(a, b, Const(-c))`.
    AddFmaWithConst {
        target: Id,
        a: Id,
        b: Id,
        c_const: ConstKey,
        ty: NirType,
        kind: RuleKind,
    },
}

/// Runs bounded equality saturation on `eg` using `config.max_iters` and `config.max_nodes`.
pub fn saturate_egraph(eg: &mut EGraph, config: &OptConfig, total_arith: bool) -> SaturationStats {
    let mut stats = SaturationStats {
        peak_nodes: eg.total_nodes(),
        ..SaturationStats::default()
    };

    if config.max_iters == 0 || eg.total_nodes() >= config.max_nodes {
        return stats;
    }

    for iter in 0..config.max_iters {
        if eg.total_nodes() >= config.max_nodes {
            break;
        }
        stats.iters = iter + 1;

        // Read phase: match all rewrite rules over the immutable e-graph snapshot.
        let actions = collect_rewrites(eg, config, total_arith);

        // Apply phase: apply matches within node budget.
        let mut changed = false;
        for action in actions {
            if eg.total_nodes() >= config.max_nodes {
                break;
            }
            let (applied, kind) = match action {
                RewriteAction::UnionExisting { target, rhs, kind } => (eg.union(target, rhs), kind),
                RewriteAction::AddNode {
                    target,
                    node,
                    ty,
                    kind,
                } => {
                    let nid = eg.add(node, ty);
                    (eg.union(target, nid), kind)
                }
                RewriteAction::AddConst { target, val, kind } => {
                    let cid = eg.add(ENode::Const(val), val.nir_type());
                    (eg.union(target, cid), kind)
                }
                RewriteAction::AddBinConst {
                    target,
                    op,
                    lhs,
                    rhs_const,
                    ty,
                    kind,
                } => {
                    let cid = eg.add(ENode::Const(rhs_const), rhs_const.nir_type());
                    let nid = eg.add(ENode::BinOp(op, lhs, cid), ty);
                    (eg.union(target, nid), kind)
                }
                RewriteAction::AddFmaWithConst {
                    target,
                    a,
                    b,
                    c_const,
                    ty,
                    kind,
                } => {
                    let cid = eg.add(ENode::Const(c_const), c_const.nir_type());
                    let nid = eg.add(ENode::Fma(a, b, cid), ty);
                    (eg.union(target, nid), kind)
                }
            };

            if applied {
                changed = true;
                match kind {
                    RuleKind::Commutativity => {}
                    RuleKind::FmaFusion => {
                        stats.rewrites += 1;
                        stats.fma_fusions += 1;
                    }
                    RuleKind::StrengthReduction => {
                        stats.rewrites += 1;
                        stats.strength_reductions += 1;
                    }
                    RuleKind::ConstFold => {
                        stats.rewrites += 1;
                        stats.const_folds += 1;
                    }
                    RuleKind::Algebraic | RuleKind::SelectCanon => {
                        stats.rewrites += 1;
                    }
                }
            }
        }

        eg.rebuild();
        stats.peak_nodes = stats.peak_nodes.max(eg.total_nodes());

        if !changed {
            break;
        }
    }

    stats
}

fn collect_rewrites(eg: &EGraph, config: &OptConfig, total_arith: bool) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    let class_ids = eg.live_class_ids();

    for cid in class_ids {
        let ec = eg.class(cid);
        let ty = ec.ty.clone();
        let scalar_ty = match &ty {
            NirType::Scalar(s) => Some(*s),
            _ => None,
        };
        let is_int = scalar_ty.is_some_and(ScalarType::is_integer);
        let is_bool = scalar_ty == Some(ScalarType::Bool);
        let is_float = scalar_ty.is_some_and(ScalarType::is_float);
        let float_fast = is_float && (total_arith || config.fast_math);

        for node in &ec.nodes {
            match node {
                ENode::BinOp(op, a, b) => {
                    let a = eg.find(*a);
                    let b = eg.find(*b);
                    let ca = eg.class_const(a);
                    let cb = eg.class_const(b);

                    // 1. Constant folding for scalar BinOp
                    if let (Some(st), Some(ka), Some(kb)) = (scalar_ty, ca, cb) {
                        if let Some(folded) = fold_binop(*op, st, ka, kb, total_arith) {
                            actions.push(RewriteAction::AddConst {
                                target: cid,
                                val: folded,
                                kind: RuleKind::ConstFold,
                            });
                            continue;
                        }
                    }

                    // 2. Commutativity (enables symmetric CSE and FMA / identity matching)
                    if a != b
                        && matches!(
                            op,
                            NirBinOp::Add
                                | NirBinOp::Mul
                                | NirBinOp::And
                                | NirBinOp::Or
                                | NirBinOp::Xor
                                | NirBinOp::Min
                                | NirBinOp::Max
                        )
                    {
                        actions.push(RewriteAction::AddNode {
                            target: cid,
                            node: ENode::BinOp(*op, b, a),
                            ty: ty.clone(),
                            kind: RuleKind::Commutativity,
                        });
                    }

                    // 3. Algebraic identities & hardware strength reductions
                    match op {
                        NirBinOp::Add => {
                            // x + 0 -> x (integers always; floats if total_arith || fast_math;
                            // also ReflexVec + 0.0 -> ReflexVec in total_arith)
                            let allow_add_zero = is_int
                                || float_fast
                                || (total_arith && matches!(ty, NirType::ReflexVec));
                            if allow_add_zero {
                                if cb.is_some_and(ConstKey::is_pos_zero) && eg.class_ty(a) == &ty {
                                    actions.push(RewriteAction::UnionExisting {
                                        target: cid,
                                        rhs: a,
                                        kind: RuleKind::Algebraic,
                                    });
                                }
                                if ca.is_some_and(ConstKey::is_pos_zero) && eg.class_ty(b) == &ty {
                                    actions.push(RewriteAction::UnionExisting {
                                        target: cid,
                                        rhs: b,
                                        kind: RuleKind::Algebraic,
                                    });
                                }
                            }

                            // (x - y) + y -> x (exact for integers; fast_math for floats)
                            if is_int || (is_float && config.fast_math && !total_arith) {
                                for n in &eg.class(a).nodes {
                                    if let ENode::BinOp(NirBinOp::Sub, x, y) = *n {
                                        if eg.find(y) == b && eg.class_ty(x) == &ty {
                                            actions.push(RewriteAction::UnionExisting {
                                                target: cid,
                                                rhs: eg.find(x),
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                }
                            }

                            // FMA fusion: add(mul(x, y), b) -> fma(x, y, b) and add(a, mul(x, y)) -> fma(x, y, a)
                            // Strictly gated to !total_arith && config.enable_fma on f32/f64!
                            if !total_arith && config.enable_fma && is_float {
                                for n in &eg.class(a).nodes {
                                    if let ENode::BinOp(NirBinOp::Mul, x, y) = *n {
                                        actions.push(RewriteAction::AddNode {
                                            target: cid,
                                            node: ENode::Fma(eg.find(x), eg.find(y), b),
                                            ty: ty.clone(),
                                            kind: RuleKind::FmaFusion,
                                        });
                                    }
                                }
                                for n in &eg.class(b).nodes {
                                    if let ENode::BinOp(NirBinOp::Mul, x, y) = *n {
                                        actions.push(RewriteAction::AddNode {
                                            target: cid,
                                            node: ENode::Fma(eg.find(x), eg.find(y), a),
                                            ty: ty.clone(),
                                            kind: RuleKind::FmaFusion,
                                        });
                                    }
                                }
                            }
                        }

                        NirBinOp::Sub => {
                            // x - 0 -> x (exact for integers AND IEEE-754 floats when rhs is +0.0!)
                            let allow_sub_zero = is_int
                                || is_float
                                || (total_arith && matches!(ty, NirType::ReflexVec));
                            if allow_sub_zero
                                && cb.is_some_and(ConstKey::is_pos_zero)
                                && eg.class_ty(a) == &ty
                            {
                                actions.push(RewriteAction::UnionExisting {
                                    target: cid,
                                    rhs: a,
                                    kind: RuleKind::Algebraic,
                                });
                            }

                            // x - x -> 0 (integers always; scalar floats if total_arith || fast_math)
                            if a == b {
                                if let Some(st) = scalar_ty {
                                    if is_int || float_fast {
                                        actions.push(RewriteAction::AddConst {
                                            target: cid,
                                            val: ConstKey::zero(st),
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                }
                            }

                            // (x + y) - y -> x, (y + x) - y -> x
                            if is_int || (is_float && config.fast_math && !total_arith) {
                                for n in &eg.class(a).nodes {
                                    if let ENode::BinOp(NirBinOp::Add, x, y) = *n {
                                        let fx = eg.find(x);
                                        let fy = eg.find(y);
                                        if fy == b && eg.class_ty(fx) == &ty {
                                            actions.push(RewriteAction::UnionExisting {
                                                target: cid,
                                                rhs: fx,
                                                kind: RuleKind::Algebraic,
                                            });
                                        } else if fx == b && eg.class_ty(fy) == &ty {
                                            actions.push(RewriteAction::UnionExisting {
                                                target: cid,
                                                rhs: fy,
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                }
                            }

                            // FMA fusion with negated constant: sub(mul(x, y), C) -> fma(x, y, -C)
                            if !total_arith && config.enable_fma && is_float {
                                if let Some(neg_c) = cb.and_then(negate_float_const) {
                                    for n in &eg.class(a).nodes {
                                        if let ENode::BinOp(NirBinOp::Mul, x, y) = *n {
                                            actions.push(RewriteAction::AddFmaWithConst {
                                                target: cid,
                                                a: eg.find(x),
                                                b: eg.find(y),
                                                c_const: neg_c,
                                                ty: ty.clone(),
                                                kind: RuleKind::FmaFusion,
                                            });
                                        }
                                    }
                                }
                            }
                        }

                        NirBinOp::Mul => {
                            // x * 1 -> x, 1 * x -> x
                            let allow_mul_one = is_int
                                || is_float
                                || (total_arith && matches!(ty, NirType::ReflexVec));
                            if allow_mul_one {
                                if cb.is_some_and(ConstKey::is_one) && eg.class_ty(a) == &ty {
                                    actions.push(RewriteAction::UnionExisting {
                                        target: cid,
                                        rhs: a,
                                        kind: RuleKind::Algebraic,
                                    });
                                }
                                if ca.is_some_and(ConstKey::is_one) && eg.class_ty(b) == &ty {
                                    actions.push(RewriteAction::UnionExisting {
                                        target: cid,
                                        rhs: b,
                                        kind: RuleKind::Algebraic,
                                    });
                                }
                            }

                            // x * 0 -> 0, 0 * x -> 0 (integers always; scalar floats if total_arith || fast_math)
                            if let Some(st) = scalar_ty {
                                if (is_int || float_fast)
                                    && (cb.is_some_and(ConstKey::is_zero)
                                        || ca.is_some_and(ConstKey::is_zero))
                                {
                                    actions.push(RewriteAction::AddConst {
                                        target: cid,
                                        val: ConstKey::zero(st),
                                        kind: RuleKind::Algebraic,
                                    });
                                }
                            }

                            // x * (-1) -> neg(x) (signed integers & floats)
                            if let Some(st) = scalar_ty {
                                if ConstKey::is_signed_int(st) || is_float {
                                    if cb.is_some_and(ConstKey::is_neg_one) && eg.class_ty(a) == &ty
                                    {
                                        actions.push(RewriteAction::AddNode {
                                            target: cid,
                                            node: ENode::UnaryOp(NirUnaryOp::Neg, a),
                                            ty: ty.clone(),
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    if ca.is_some_and(ConstKey::is_neg_one) && eg.class_ty(b) == &ty
                                    {
                                        actions.push(RewriteAction::AddNode {
                                            target: cid,
                                            node: ENode::UnaryOp(NirUnaryOp::Neg, b),
                                            ty: ty.clone(),
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                }
                            }

                            // Strength reduction: mul(x, 2^k) -> shl(x, k)
                            if let Some(st) = scalar_ty {
                                if is_int {
                                    if let Some(k) = cb.and_then(ConstKey::power_of_two_shift) {
                                        if let Some(k_const) = ConstKey::from_int(st, i128::from(k))
                                        {
                                            actions.push(RewriteAction::AddBinConst {
                                                target: cid,
                                                op: NirBinOp::Shl,
                                                lhs: a,
                                                rhs_const: k_const,
                                                ty: ty.clone(),
                                                kind: RuleKind::StrengthReduction,
                                            });
                                        }
                                    }
                                    if let Some(k) = ca.and_then(ConstKey::power_of_two_shift) {
                                        if let Some(k_const) = ConstKey::from_int(st, i128::from(k))
                                        {
                                            actions.push(RewriteAction::AddBinConst {
                                                target: cid,
                                                op: NirBinOp::Shl,
                                                lhs: b,
                                                rhs_const: k_const,
                                                ty: ty.clone(),
                                                kind: RuleKind::StrengthReduction,
                                            });
                                        }
                                    }
                                }
                            }
                        }

                        NirBinOp::Div => {
                            // x / 1 -> x
                            if cb.is_some_and(ConstKey::is_one) && eg.class_ty(a) == &ty {
                                actions.push(RewriteAction::UnionExisting {
                                    target: cid,
                                    rhs: a,
                                    kind: RuleKind::Algebraic,
                                });
                            }
                            // Unsigned strength reduction: div(x, 2^k) -> shr(x, k)
                            if let Some(st) = scalar_ty {
                                if ConstKey::is_unsigned_int(st) {
                                    if let Some(k) = cb.and_then(ConstKey::power_of_two_shift) {
                                        if let Some(k_const) = ConstKey::from_int(st, i128::from(k))
                                        {
                                            actions.push(RewriteAction::AddBinConst {
                                                target: cid,
                                                op: NirBinOp::Shr,
                                                lhs: a,
                                                rhs_const: k_const,
                                                ty: ty.clone(),
                                                kind: RuleKind::StrengthReduction,
                                            });
                                        }
                                    }
                                }
                            }
                        }

                        NirBinOp::Rem => {
                            if let Some(st) = scalar_ty {
                                // Integer x % 1 -> 0
                                if is_int && cb.is_some_and(ConstKey::is_one) {
                                    actions.push(RewriteAction::AddConst {
                                        target: cid,
                                        val: ConstKey::zero(st),
                                        kind: RuleKind::Algebraic,
                                    });
                                }
                                // Unsigned strength reduction: rem(x, 2^k) -> and(x, 2^k - 1)
                                if ConstKey::is_unsigned_int(st) {
                                    if let Some(k) = cb.and_then(ConstKey::power_of_two_shift) {
                                        let mask = (1_i128 << k) - 1;
                                        if let Some(mask_const) = ConstKey::from_int(st, mask) {
                                            actions.push(RewriteAction::AddBinConst {
                                                target: cid,
                                                op: NirBinOp::And,
                                                lhs: a,
                                                rhs_const: mask_const,
                                                ty: ty.clone(),
                                                kind: RuleKind::StrengthReduction,
                                            });
                                        }
                                    }
                                }
                            }
                        }

                        NirBinOp::And => {
                            if let Some(st) = scalar_ty {
                                if is_int || is_bool {
                                    // x & x -> x
                                    if a == b {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: a,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    // x & 0 -> 0, 0 & x -> 0
                                    if cb.is_some_and(ConstKey::is_zero)
                                        || ca.is_some_and(ConstKey::is_zero)
                                    {
                                        actions.push(RewriteAction::AddConst {
                                            target: cid,
                                            val: ConstKey::zero(st),
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    // x & ALL_ONES -> x
                                    if cb.is_some_and(ConstKey::is_all_ones) {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: a,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    if ca.is_some_and(ConstKey::is_all_ones) {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: b,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    // x & (~x) -> 0
                                    if is_not_of(eg, b, a) || is_not_of(eg, a, b) {
                                        actions.push(RewriteAction::AddConst {
                                            target: cid,
                                            val: ConstKey::zero(st),
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    // (x & c1) & c2 -> x & (c1 & c2)
                                    if let Some(kb) = cb {
                                        for n in &eg.class(a).nodes {
                                            if let ENode::BinOp(NirBinOp::And, x, y) = *n {
                                                if let Some(ky) = eg.class_const(y) {
                                                    if let Some(merged) = fold_binop(
                                                        NirBinOp::And,
                                                        st,
                                                        ky,
                                                        kb,
                                                        total_arith,
                                                    ) {
                                                        actions.push(RewriteAction::AddBinConst {
                                                            target: cid,
                                                            op: NirBinOp::And,
                                                            lhs: eg.find(x),
                                                            rhs_const: merged,
                                                            ty: ty.clone(),
                                                            kind: RuleKind::Algebraic,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        NirBinOp::Or => {
                            if let Some(st) = scalar_ty {
                                if is_int || is_bool {
                                    // x | x -> x
                                    if a == b {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: a,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    // x | 0 -> x, 0 | x -> x
                                    if cb.is_some_and(ConstKey::is_zero) {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: a,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    if ca.is_some_and(ConstKey::is_zero) {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: b,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    // x | ALL_ONES -> ALL_ONES
                                    if cb.is_some_and(ConstKey::is_all_ones)
                                        || ca.is_some_and(ConstKey::is_all_ones)
                                    {
                                        if let Some(ones) = ConstKey::all_ones(st) {
                                            actions.push(RewriteAction::AddConst {
                                                target: cid,
                                                val: ones,
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                    // x | (~x) -> ALL_ONES
                                    if is_not_of(eg, b, a) || is_not_of(eg, a, b) {
                                        if let Some(ones) = ConstKey::all_ones(st) {
                                            actions.push(RewriteAction::AddConst {
                                                target: cid,
                                                val: ones,
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                }
                            }
                        }

                        NirBinOp::Xor => {
                            if let Some(st) = scalar_ty {
                                if is_int || is_bool {
                                    // x ^ x -> 0
                                    if a == b {
                                        actions.push(RewriteAction::AddConst {
                                            target: cid,
                                            val: ConstKey::zero(st),
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    // x ^ 0 -> x, 0 ^ x -> x
                                    if cb.is_some_and(ConstKey::is_zero) {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: a,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    if ca.is_some_and(ConstKey::is_zero) {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: b,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    // x ^ (~x) -> ALL_ONES
                                    if is_not_of(eg, b, a) || is_not_of(eg, a, b) {
                                        if let Some(ones) = ConstKey::all_ones(st) {
                                            actions.push(RewriteAction::AddConst {
                                                target: cid,
                                                val: ones,
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                }
                            }
                        }

                        NirBinOp::Shl | NirBinOp::Shr => {
                            if let Some(st) = scalar_ty {
                                if is_int {
                                    // x << 0 -> x, x >> 0 -> x
                                    if cb.is_some_and(ConstKey::is_zero) {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: a,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                    // 0 << k -> 0, 0 >> k -> 0 (for valid shift amount)
                                    if let (Some(ka), Some(kb), Some(w)) =
                                        (ca, cb, ConstKey::int_bit_width(st))
                                    {
                                        if ka.is_zero()
                                            && kb
                                                .as_i128()
                                                .is_some_and(|v| v >= 0 && v < i128::from(w))
                                        {
                                            actions.push(RewriteAction::AddConst {
                                                target: cid,
                                                val: ConstKey::zero(st),
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                    // Combine nested shifts: (x << k1) << k2 -> x << (k1 + k2)
                                    if let (Some(kb), Some(w)) = (
                                        cb.and_then(ConstKey::as_i128),
                                        ConstKey::int_bit_width(st),
                                    ) {
                                        if kb >= 0
                                            && kb < i128::from(w)
                                            && (*op == NirBinOp::Shl
                                                || ConstKey::is_unsigned_int(st))
                                        {
                                            for n in &eg.class(a).nodes {
                                                if let ENode::BinOp(inner_op, x, y) = *n {
                                                    if inner_op == *op {
                                                        if let Some(k1) = eg
                                                            .class_const(y)
                                                            .and_then(ConstKey::as_i128)
                                                        {
                                                            if k1 >= 0 && k1 + kb < i128::from(w) {
                                                                if let Some(sum_c) =
                                                                    ConstKey::from_int(st, k1 + kb)
                                                                {
                                                                    actions.push(
                                                                        RewriteAction::AddBinConst {
                                                                            target: cid,
                                                                            op: *op,
                                                                            lhs: eg.find(x),
                                                                            rhs_const: sum_c,
                                                                            ty: ty.clone(),
                                                                            kind: RuleKind::Algebraic,
                                                                        },
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        NirBinOp::Min | NirBinOp::Max => {
                            // min(x, x) -> x, max(x, x) -> x
                            if a == b && eg.class_ty(a) == &ty {
                                actions.push(RewriteAction::UnionExisting {
                                    target: cid,
                                    rhs: a,
                                    kind: RuleKind::Algebraic,
                                });
                            }
                        }

                        _ => {}
                    }
                }

                ENode::UnaryOp(op, a) => {
                    let a = eg.find(*a);
                    let ca = eg.class_const(a);

                    // 1. Constant folding
                    if let (Some(st), Some(ka)) = (scalar_ty, ca) {
                        if let Some(folded) = fold_unary(*op, st, ka, total_arith) {
                            actions.push(RewriteAction::AddConst {
                                target: cid,
                                val: folded,
                                kind: RuleKind::ConstFold,
                            });
                            continue;
                        }
                    }

                    // 2. Involutions & idempotence
                    match op {
                        NirUnaryOp::Not => {
                            // !!x -> x
                            for n in &eg.class(a).nodes {
                                match *n {
                                    ENode::UnaryOp(NirUnaryOp::Not, x) => {
                                        let fx = eg.find(x);
                                        if eg.class_ty(fx) == &ty {
                                            actions.push(RewriteAction::UnionExisting {
                                                target: cid,
                                                rhs: fx,
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                    ENode::Cmp(cmp_op, lhs, rhs) => {
                                        // not(cmp(lhs, rhs)) -> inv_cmp(lhs, rhs)
                                        // Safe for integers/bools always; floats if total_arith || fast_math
                                        let op_ty = eg.class_ty(lhs);
                                        let can_invert = match op_ty {
                                            NirType::Scalar(s) => {
                                                s.is_integer()
                                                    || *s == ScalarType::Bool
                                                    || (s.is_float()
                                                        && (total_arith || config.fast_math))
                                            }
                                            _ => false,
                                        };
                                        if can_invert {
                                            actions.push(RewriteAction::AddNode {
                                                target: cid,
                                                node: ENode::Cmp(
                                                    invert_cmp(cmp_op),
                                                    eg.find(lhs),
                                                    eg.find(rhs),
                                                ),
                                                ty: ty.clone(),
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        NirUnaryOp::Neg => {
                            // neg(neg(x)) -> x (exact for signed ints and IEEE-754 floats!)
                            for n in &eg.class(a).nodes {
                                if let ENode::UnaryOp(NirUnaryOp::Neg, x) = *n {
                                    let fx = eg.find(x);
                                    if eg.class_ty(fx) == &ty {
                                        actions.push(RewriteAction::UnionExisting {
                                            target: cid,
                                            rhs: fx,
                                            kind: RuleKind::Algebraic,
                                        });
                                    }
                                }
                            }
                        }
                        NirUnaryOp::Abs => {
                            // abs(abs(x)) -> abs(x), abs(neg(x)) -> abs(x)
                            for n in &eg.class(a).nodes {
                                match *n {
                                    ENode::UnaryOp(NirUnaryOp::Abs, _) => {
                                        if eg.class_ty(a) == &ty {
                                            actions.push(RewriteAction::UnionExisting {
                                                target: cid,
                                                rhs: a,
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                    ENode::UnaryOp(NirUnaryOp::Neg, x) => {
                                        let fx = eg.find(x);
                                        if eg.class_ty(fx) == &ty {
                                            actions.push(RewriteAction::AddNode {
                                                target: cid,
                                                node: ENode::UnaryOp(NirUnaryOp::Abs, fx),
                                                ty: ty.clone(),
                                                kind: RuleKind::Algebraic,
                                            });
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }

                ENode::Fma(a, b, c) => {
                    let a = eg.find(*a);
                    let b = eg.find(*b);
                    let c = eg.find(*c);
                    let ca = eg.class_const(a);
                    let cb = eg.class_const(b);
                    let cc = eg.class_const(c);

                    if let (Some(st), Some(ka), Some(kb), Some(kc)) = (scalar_ty, ca, cb, cc) {
                        if let Some(folded) = fold_fma(st, ka, kb, kc) {
                            actions.push(RewriteAction::AddConst {
                                target: cid,
                                val: folded,
                                kind: RuleKind::ConstFold,
                            });
                            continue;
                        }
                    }

                    if is_float && config.fast_math && !total_arith {
                        if ca.is_some_and(ConstKey::is_zero) || cb.is_some_and(ConstKey::is_zero) {
                            actions.push(RewriteAction::UnionExisting {
                                target: cid,
                                rhs: c,
                                kind: RuleKind::Algebraic,
                            });
                        }
                        if cc.is_some_and(ConstKey::is_zero) {
                            actions.push(RewriteAction::AddNode {
                                target: cid,
                                node: ENode::BinOp(NirBinOp::Mul, a, b),
                                ty: ty.clone(),
                                kind: RuleKind::Algebraic,
                            });
                        }
                    }
                    if is_float {
                        if ca.is_some_and(ConstKey::is_one) {
                            actions.push(RewriteAction::AddNode {
                                target: cid,
                                node: ENode::BinOp(NirBinOp::Add, b, c),
                                ty: ty.clone(),
                                kind: RuleKind::Algebraic,
                            });
                        }
                        if cb.is_some_and(ConstKey::is_one) {
                            actions.push(RewriteAction::AddNode {
                                target: cid,
                                node: ENode::BinOp(NirBinOp::Add, a, c),
                                ty: ty.clone(),
                                kind: RuleKind::Algebraic,
                            });
                        }
                    }
                }

                ENode::Clamp(x, lo, hi) => {
                    let x = eg.find(*x);
                    let lo = eg.find(*lo);
                    let hi = eg.find(*hi);
                    if let (Some(st), Some(kx), Some(klo), Some(khi)) = (
                        scalar_ty,
                        eg.class_const(x),
                        eg.class_const(lo),
                        eg.class_const(hi),
                    ) {
                        if let Some(folded) = fold_clamp(st, kx, klo, khi, total_arith) {
                            actions.push(RewriteAction::AddConst {
                                target: cid,
                                val: folded,
                                kind: RuleKind::ConstFold,
                            });
                            continue;
                        }
                    }
                    if lo == hi && (is_int || float_fast) && eg.class_ty(lo) == &ty {
                        actions.push(RewriteAction::UnionExisting {
                            target: cid,
                            rhs: lo,
                            kind: RuleKind::Algebraic,
                        });
                    }
                }

                ENode::Cmp(op, a, b) => {
                    let a = eg.find(*a);
                    let b = eg.find(*b);
                    let ca = eg.class_const(a);
                    let cb = eg.class_const(b);

                    // 1. Constant folding
                    if let (Some(ka), Some(kb)) = (ca, cb) {
                        if let Some(res) = fold_cmp(*op, ka, kb) {
                            actions.push(RewriteAction::AddConst {
                                target: cid,
                                val: ConstKey::Bool(res),
                                kind: RuleKind::ConstFold,
                            });
                            continue;
                        }
                    }

                    // 2. Reflexive comparison simplification (`x == x -> true`, `x < x -> false`)
                    let op_ty = eg.class_ty(a);
                    let reflexive_ok = match op_ty {
                        NirType::Scalar(s) => {
                            s.is_integer()
                                || *s == ScalarType::Bool
                                || (s.is_float() && (total_arith || config.fast_math))
                        }
                        _ => false,
                    };
                    if a == b && reflexive_ok {
                        let res = matches!(op, CmpOp::Eq | CmpOp::Le | CmpOp::Ge);
                        actions.push(RewriteAction::AddConst {
                            target: cid,
                            val: ConstKey::Bool(res),
                            kind: RuleKind::Algebraic,
                        });
                    }

                    // 3. Boolean comparison canonicalization: `eq(c, true) -> c`, `eq(c, false) -> !c`, etc.
                    if *op_ty == NirType::Scalar(ScalarType::Bool) {
                        match (*op, cb.and_then(ConstKey::as_bool)) {
                            (CmpOp::Eq, Some(true)) | (CmpOp::Ne, Some(false)) => {
                                actions.push(RewriteAction::UnionExisting {
                                    target: cid,
                                    rhs: a,
                                    kind: RuleKind::Algebraic,
                                });
                            }
                            (CmpOp::Eq, Some(false)) | (CmpOp::Ne, Some(true)) => {
                                actions.push(RewriteAction::AddNode {
                                    target: cid,
                                    node: ENode::UnaryOp(NirUnaryOp::Not, a),
                                    ty: ty.clone(),
                                    kind: RuleKind::Algebraic,
                                });
                            }
                            _ => {}
                        }
                        match (*op, ca.and_then(ConstKey::as_bool)) {
                            (CmpOp::Eq, Some(true)) | (CmpOp::Ne, Some(false)) => {
                                actions.push(RewriteAction::UnionExisting {
                                    target: cid,
                                    rhs: b,
                                    kind: RuleKind::Algebraic,
                                });
                            }
                            (CmpOp::Eq, Some(false)) | (CmpOp::Ne, Some(true)) => {
                                actions.push(RewriteAction::AddNode {
                                    target: cid,
                                    node: ENode::UnaryOp(NirUnaryOp::Not, b),
                                    ty: ty.clone(),
                                    kind: RuleKind::Algebraic,
                                });
                            }
                            _ => {}
                        }
                    }
                }

                ENode::Select(c, t, f) => {
                    let c = eg.find(*c);
                    let t = eg.find(*t);
                    let f = eg.find(*f);

                    // sel(true, a, b) -> a ; sel(false, a, b) -> b
                    if let Some(b_val) = eg.class_const(c).and_then(ConstKey::as_bool) {
                        let chosen = if b_val { t } else { f };
                        if eg.class_ty(chosen) == &ty {
                            actions.push(RewriteAction::UnionExisting {
                                target: cid,
                                rhs: chosen,
                                kind: RuleKind::SelectCanon,
                            });
                        }
                    }

                    // sel(c, x, x) -> x
                    if t == f && eg.class_ty(t) == &ty {
                        actions.push(RewriteAction::UnionExisting {
                            target: cid,
                            rhs: t,
                            kind: RuleKind::SelectCanon,
                        });
                    }

                    // sel(not(c), a, b) -> sel(c, b, a)
                    for n in &eg.class(c).nodes {
                        if let ENode::UnaryOp(NirUnaryOp::Not, inner_c) = *n {
                            actions.push(RewriteAction::AddNode {
                                target: cid,
                                node: ENode::Select(eg.find(inner_c), f, t),
                                ty: ty.clone(),
                                kind: RuleKind::SelectCanon,
                            });
                        }
                    }

                    // sel(c, true, false) -> c ; sel(c, false, true) -> not(c)
                    if is_bool {
                        match (
                            eg.class_const(t).and_then(ConstKey::as_bool),
                            eg.class_const(f).and_then(ConstKey::as_bool),
                        ) {
                            (Some(true), Some(false)) => {
                                actions.push(RewriteAction::UnionExisting {
                                    target: cid,
                                    rhs: c,
                                    kind: RuleKind::SelectCanon,
                                });
                            }
                            (Some(false), Some(true)) => {
                                actions.push(RewriteAction::AddNode {
                                    target: cid,
                                    node: ENode::UnaryOp(NirUnaryOp::Not, c),
                                    ty: ty.clone(),
                                    kind: RuleKind::SelectCanon,
                                });
                            }
                            _ => {}
                        }
                    }

                    // Nested redundant select elimination:
                    // sel(c, a, sel(c, _, b)) -> sel(c, a, b)
                    for n in &eg.class(f).nodes {
                        if let ENode::Select(c2, _, b2) = *n {
                            if eg.find(c2) == c {
                                actions.push(RewriteAction::AddNode {
                                    target: cid,
                                    node: ENode::Select(c, t, eg.find(b2)),
                                    ty: ty.clone(),
                                    kind: RuleKind::SelectCanon,
                                });
                            }
                        }
                    }
                    // sel(c, sel(c, a, _), b) -> sel(c, a, b)
                    for n in &eg.class(t).nodes {
                        if let ENode::Select(c2, a2, _) = *n {
                            if eg.find(c2) == c {
                                actions.push(RewriteAction::AddNode {
                                    target: cid,
                                    node: ENode::Select(c, eg.find(a2), f),
                                    ty: ty.clone(),
                                    kind: RuleKind::SelectCanon,
                                });
                            }
                        }
                    }
                }

                ENode::Cast(target_ty, a) => {
                    let a = eg.find(*a);
                    // Identity cast: cast(T, x: T) -> x
                    if eg.class_ty(a) == target_ty {
                        actions.push(RewriteAction::UnionExisting {
                            target: cid,
                            rhs: a,
                            kind: RuleKind::Algebraic,
                        });
                    }
                    // Constant cast folding
                    if let (NirType::Scalar(dst_s), Some(ka)) = (target_ty, eg.class_const(a)) {
                        if let Some(folded) = fold_cast(ka, *dst_s, total_arith) {
                            actions.push(RewriteAction::AddConst {
                                target: cid,
                                val: folded,
                                kind: RuleKind::ConstFold,
                            });
                        }
                    }
                }

                _ => {}
            }
        }
    }

    actions
}

fn is_not_of(eg: &EGraph, candidate: Id, x: Id) -> bool {
    let target_x = eg.find(x);
    eg.class(candidate)
        .nodes
        .iter()
        .any(|n| matches!(*n, ENode::UnaryOp(NirUnaryOp::Not, inner) if eg.find(inner) == target_x))
}

fn invert_cmp(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::Ne,
        CmpOp::Ne => CmpOp::Eq,
        CmpOp::Lt => CmpOp::Ge,
        CmpOp::Le => CmpOp::Gt,
        CmpOp::Gt => CmpOp::Le,
        CmpOp::Ge => CmpOp::Lt,
    }
}

fn negate_float_const(k: ConstKey) -> Option<ConstKey> {
    match k {
        ConstKey::F32(bits) => {
            let v = -f32::from_bits(bits);
            v.is_finite().then_some(ConstKey::F32(v.to_bits()))
        }
        ConstKey::F64(bits) => {
            let v = -f64::from_bits(bits);
            v.is_finite().then_some(ConstKey::F64(v.to_bits()))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Exact Constant Folding Evaluators
// ---------------------------------------------------------------------------

macro_rules! fold_signed {
    ($t:ty, $variant:ident, $bits:expr, $op:expr, $x:expr, $y:expr) => {{
        let r: $t = match $op {
            NirBinOp::Add => $x.wrapping_add($y),
            NirBinOp::Sub => $x.wrapping_sub($y),
            NirBinOp::Mul => $x.wrapping_mul($y),
            NirBinOp::Div => {
                if $y == 0 || ($x == <$t>::MIN && $y == -1) {
                    return None;
                }
                $x / $y
            }
            NirBinOp::Rem => {
                if $y == 0 || ($x == <$t>::MIN && $y == -1) {
                    return None;
                }
                $x % $y
            }
            NirBinOp::Min => $x.min($y),
            NirBinOp::Max => $x.max($y),
            NirBinOp::And => $x & $y,
            NirBinOp::Or => $x | $y,
            NirBinOp::Xor => $x ^ $y,
            NirBinOp::Shl => {
                if $y < 0 || ($y as u32) >= $bits {
                    return None;
                }
                $x.wrapping_shl($y as u32)
            }
            NirBinOp::Shr => {
                if $y < 0 || ($y as u32) >= $bits {
                    return None;
                }
                $x.wrapping_shr($y as u32)
            }
            _ => return None,
        };
        Some(ConstKey::$variant(r))
    }};
}

macro_rules! fold_unsigned {
    ($t:ty, $variant:ident, $bits:expr, $op:expr, $x:expr, $y:expr) => {{
        let r: $t = match $op {
            NirBinOp::Add => $x.wrapping_add($y),
            NirBinOp::Sub => $x.wrapping_sub($y),
            NirBinOp::Mul => $x.wrapping_mul($y),
            NirBinOp::Div => {
                if $y == 0 {
                    return None;
                }
                $x / $y
            }
            NirBinOp::Rem => {
                if $y == 0 {
                    return None;
                }
                $x % $y
            }
            NirBinOp::Min => $x.min($y),
            NirBinOp::Max => $x.max($y),
            NirBinOp::And => $x & $y,
            NirBinOp::Or => $x | $y,
            NirBinOp::Xor => $x ^ $y,
            NirBinOp::Shl => {
                if ($y as u32) >= $bits {
                    return None;
                }
                $x.wrapping_shl($y as u32)
            }
            NirBinOp::Shr => {
                if ($y as u32) >= $bits {
                    return None;
                }
                $x.wrapping_shr($y as u32)
            }
            _ => return None,
        };
        Some(ConstKey::$variant(r))
    }};
}

fn fold_binop(
    op: NirBinOp,
    ty: ScalarType,
    a: ConstKey,
    b: ConstKey,
    total_arith: bool,
) -> Option<ConstKey> {
    match (ty, a, b) {
        (ScalarType::Bool, ConstKey::Bool(x), ConstKey::Bool(y)) => {
            let r = match op {
                NirBinOp::And | NirBinOp::Min => x && y,
                NirBinOp::Or | NirBinOp::Max => x || y,
                NirBinOp::Xor => x ^ y,
                _ => return None,
            };
            Some(ConstKey::Bool(r))
        }
        (ScalarType::I8, ConstKey::I8(x), ConstKey::I8(y)) => {
            fold_signed!(i8, I8, 8, op, x, y)
        }
        (ScalarType::I16, ConstKey::I16(x), ConstKey::I16(y)) => {
            fold_signed!(i16, I16, 16, op, x, y)
        }
        (ScalarType::I32, ConstKey::I32(x), ConstKey::I32(y)) => {
            fold_signed!(i32, I32, 32, op, x, y)
        }
        (ScalarType::I64, ConstKey::I64(x), ConstKey::I64(y)) => {
            fold_signed!(i64, I64, 64, op, x, y)
        }
        (ScalarType::U8, ConstKey::U8(x), ConstKey::U8(y)) => {
            fold_unsigned!(u8, U8, 8, op, x, y)
        }
        (ScalarType::U16, ConstKey::U16(x), ConstKey::U16(y)) => {
            fold_unsigned!(u16, U16, 16, op, x, y)
        }
        (ScalarType::U32, ConstKey::U32(x), ConstKey::U32(y)) => {
            fold_unsigned!(u32, U32, 32, op, x, y)
        }
        (ScalarType::U64, ConstKey::U64(x), ConstKey::U64(y)) => {
            fold_unsigned!(u64, U64, 64, op, x, y)
        }
        (ScalarType::Usize, ConstKey::Usize(x), ConstKey::Usize(y)) => {
            fold_unsigned!(u64, Usize, 64, op, x, y)
        }
        (ScalarType::F32, ConstKey::F32(xb), ConstKey::F32(yb)) => {
            let x = f32::from_bits(xb);
            let y = f32::from_bits(yb);
            let r = match op {
                NirBinOp::Add => x + y,
                NirBinOp::Sub => x - y,
                NirBinOp::Mul => x * y,
                NirBinOp::Div if y != 0.0 => x / y,
                NirBinOp::Rem if y != 0.0 => x % y,
                NirBinOp::Min => x.min(y),
                NirBinOp::Max => x.max(y),
                NirBinOp::Atan2 => x.atan2(y),
                NirBinOp::Pow => x.powf(y),
                _ => return None,
            };
            r.is_finite().then_some(ConstKey::F32(r.to_bits()))
        }
        (ScalarType::F64, ConstKey::F64(xb), ConstKey::F64(yb)) => {
            let mut x = f64::from_bits(xb);
            let mut y = f64::from_bits(yb);
            if total_arith {
                x = sanitize_f64(x);
                y = sanitize_f64(y);
            }
            let raw = match op {
                NirBinOp::Add => x + y,
                NirBinOp::Sub => x - y,
                NirBinOp::Mul => x * y,
                NirBinOp::Div => {
                    if total_arith && y == 0.0 {
                        0.0
                    } else if y != 0.0 {
                        x / y
                    } else {
                        return None;
                    }
                }
                NirBinOp::Rem => {
                    if total_arith && y == 0.0 {
                        0.0
                    } else if y != 0.0 {
                        x % y
                    } else {
                        return None;
                    }
                }
                NirBinOp::EuclidMod => {
                    let m = y.abs();
                    if m == 0.0 {
                        0.0
                    } else {
                        let r = x.rem_euclid(m);
                        if r >= m {
                            0.0
                        } else {
                            r
                        }
                    }
                }
                NirBinOp::Pow => {
                    if total_arith && x < 0.0 && y.fract() != 0.0 {
                        0.0
                    } else {
                        x.powf(y)
                    }
                }
                NirBinOp::Min => x.min(y),
                NirBinOp::Max => x.max(y),
                NirBinOp::Atan2 => x.atan2(y),
                NirBinOp::GtFloat => {
                    if x > y {
                        1.0
                    } else {
                        0.0
                    }
                }
                NirBinOp::LtFloat => {
                    if x < y {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => return None,
            };
            if total_arith {
                Some(ConstKey::F64(sanitize_f64(raw).to_bits()))
            } else {
                raw.is_finite().then_some(ConstKey::F64(raw.to_bits()))
            }
        }
        _ => None,
    }
}

fn fold_unary(op: NirUnaryOp, ty: ScalarType, a: ConstKey, total_arith: bool) -> Option<ConstKey> {
    match (ty, a) {
        (ScalarType::Bool, ConstKey::Bool(b)) => match op {
            NirUnaryOp::Not => Some(ConstKey::Bool(!b)),
            _ => None,
        },
        (ScalarType::I8, ConstKey::I8(v)) => match op {
            NirUnaryOp::Neg => Some(ConstKey::I8(v.wrapping_neg())),
            NirUnaryOp::Abs if v != i8::MIN => Some(ConstKey::I8(v.abs())),
            NirUnaryOp::Not => Some(ConstKey::I8(!v)),
            NirUnaryOp::Popcnt => Some(ConstKey::I8(v.count_ones() as i8)),
            _ => None,
        },
        (ScalarType::I16, ConstKey::I16(v)) => match op {
            NirUnaryOp::Neg => Some(ConstKey::I16(v.wrapping_neg())),
            NirUnaryOp::Abs if v != i16::MIN => Some(ConstKey::I16(v.abs())),
            NirUnaryOp::Not => Some(ConstKey::I16(!v)),
            NirUnaryOp::Popcnt => Some(ConstKey::I16(v.count_ones() as i16)),
            _ => None,
        },
        (ScalarType::I32, ConstKey::I32(v)) => match op {
            NirUnaryOp::Neg => Some(ConstKey::I32(v.wrapping_neg())),
            NirUnaryOp::Abs if v != i32::MIN => Some(ConstKey::I32(v.abs())),
            NirUnaryOp::Not => Some(ConstKey::I32(!v)),
            NirUnaryOp::Popcnt => Some(ConstKey::I32(v.count_ones() as i32)),
            _ => None,
        },
        (ScalarType::I64, ConstKey::I64(v)) => match op {
            NirUnaryOp::Neg => Some(ConstKey::I64(v.wrapping_neg())),
            NirUnaryOp::Abs if v != i64::MIN => Some(ConstKey::I64(v.abs())),
            NirUnaryOp::Not => Some(ConstKey::I64(!v)),
            NirUnaryOp::Popcnt => Some(ConstKey::I64(i64::from(v.count_ones()))),
            _ => None,
        },
        (ScalarType::U8, ConstKey::U8(v)) => match op {
            NirUnaryOp::Not => Some(ConstKey::U8(!v)),
            NirUnaryOp::Popcnt => Some(ConstKey::U8(v.count_ones() as u8)),
            _ => None,
        },
        (ScalarType::U16, ConstKey::U16(v)) => match op {
            NirUnaryOp::Not => Some(ConstKey::U16(!v)),
            NirUnaryOp::Popcnt => Some(ConstKey::U16(v.count_ones() as u16)),
            _ => None,
        },
        (ScalarType::U32, ConstKey::U32(v)) => match op {
            NirUnaryOp::Not => Some(ConstKey::U32(!v)),
            NirUnaryOp::Popcnt => Some(ConstKey::U32(v.count_ones())),
            _ => None,
        },
        (ScalarType::U64, ConstKey::U64(v)) => match op {
            NirUnaryOp::Not => Some(ConstKey::U64(!v)),
            NirUnaryOp::Popcnt => Some(ConstKey::U64(u64::from(v.count_ones()))),
            _ => None,
        },
        (ScalarType::Usize, ConstKey::Usize(v)) => match op {
            NirUnaryOp::Not => Some(ConstKey::Usize(!v)),
            NirUnaryOp::Popcnt => Some(ConstKey::Usize(u64::from(v.count_ones()))),
            _ => None,
        },
        (ScalarType::F32, ConstKey::F32(bits)) => {
            let x = f32::from_bits(bits);
            let r = match op {
                NirUnaryOp::Neg => -x,
                NirUnaryOp::Abs => x.abs(),
                NirUnaryOp::Sqrt => x.sqrt(),
                NirUnaryOp::Sin => x.sin(),
                NirUnaryOp::Cos => x.cos(),
                NirUnaryOp::Tanh => x.tanh(),
                NirUnaryOp::Exp => x.exp(),
                NirUnaryOp::Floor => x.floor(),
                _ => return None,
            };
            r.is_finite().then_some(ConstKey::F32(r.to_bits()))
        }
        (ScalarType::F64, ConstKey::F64(bits)) => {
            let mut x = f64::from_bits(bits);
            if total_arith {
                x = sanitize_f64(x);
            }
            let raw = match op {
                NirUnaryOp::Neg => -x,
                NirUnaryOp::Abs => x.abs(),
                NirUnaryOp::Sqrt => {
                    if total_arith {
                        x.max(0.0).sqrt()
                    } else {
                        x.sqrt()
                    }
                }
                NirUnaryOp::Sin => x.sin(),
                NirUnaryOp::Cos => x.cos(),
                NirUnaryOp::Tanh => x.tanh(),
                NirUnaryOp::Exp => {
                    if total_arith {
                        x.clamp(-80.0, 80.0).exp()
                    } else {
                        x.exp()
                    }
                }
                NirUnaryOp::Floor => x.floor(),
                _ => return None,
            };
            if total_arith {
                Some(ConstKey::F64(sanitize_f64(raw).to_bits()))
            } else {
                raw.is_finite().then_some(ConstKey::F64(raw.to_bits()))
            }
        }
        _ => None,
    }
}

fn fold_fma(ty: ScalarType, a: ConstKey, b: ConstKey, c: ConstKey) -> Option<ConstKey> {
    match (ty, a, b, c) {
        (ScalarType::F32, ConstKey::F32(ab), ConstKey::F32(bb), ConstKey::F32(cb)) => {
            let r = f32::from_bits(ab).mul_add(f32::from_bits(bb), f32::from_bits(cb));
            r.is_finite().then_some(ConstKey::F32(r.to_bits()))
        }
        (ScalarType::F64, ConstKey::F64(ab), ConstKey::F64(bb), ConstKey::F64(cb)) => {
            let r = f64::from_bits(ab).mul_add(f64::from_bits(bb), f64::from_bits(cb));
            r.is_finite().then_some(ConstKey::F64(r.to_bits()))
        }
        _ => None,
    }
}

fn fold_clamp(
    ty: ScalarType,
    x: ConstKey,
    lo: ConstKey,
    hi: ConstKey,
    total_arith: bool,
) -> Option<ConstKey> {
    match (ty, x, lo, hi) {
        (ScalarType::F32, ConstKey::F32(xb), ConstKey::F32(lb), ConstKey::F32(hb)) => {
            let xv = f32::from_bits(xb);
            let lv = f32::from_bits(lb);
            let hv = f32::from_bits(hb);
            let (min_b, max_b) = if lv <= hv { (lv, hv) } else { (hv, lv) };
            let r = xv.clamp(min_b, max_b);
            r.is_finite().then_some(ConstKey::F32(r.to_bits()))
        }
        (ScalarType::F64, ConstKey::F64(xb), ConstKey::F64(lb), ConstKey::F64(hb)) => {
            let mut xv = f64::from_bits(xb);
            let mut lv = f64::from_bits(lb);
            let mut hv = f64::from_bits(hb);
            if total_arith {
                xv = sanitize_f64(xv);
                lv = sanitize_f64(lv);
                hv = sanitize_f64(hv);
            }
            let (min_b, max_b) = if lv <= hv { (lv, hv) } else { (hv, lv) };
            let r = xv.clamp(min_b, max_b);
            if total_arith {
                Some(ConstKey::F64(sanitize_f64(r).to_bits()))
            } else {
                r.is_finite().then_some(ConstKey::F64(r.to_bits()))
            }
        }
        _ => {
            let xv = x.as_i128()?;
            let lv = lo.as_i128()?;
            let hv = hi.as_i128()?;
            let (min_b, max_b) = if lv <= hv { (lv, hv) } else { (hv, lv) };
            ConstKey::from_int(ty, xv.clamp(min_b, max_b))
        }
    }
}

fn fold_cmp(op: CmpOp, a: ConstKey, b: ConstKey) -> Option<bool> {
    if a.scalar_type() != b.scalar_type() {
        return None;
    }
    match (a, b) {
        (ConstKey::F32(xb), ConstKey::F32(yb)) => {
            let x = f32::from_bits(xb);
            let y = f32::from_bits(yb);
            Some(match op {
                CmpOp::Eq => x == y,
                CmpOp::Ne => x != y,
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
            })
        }
        (ConstKey::F64(xb), ConstKey::F64(yb)) => {
            let x = f64::from_bits(xb);
            let y = f64::from_bits(yb);
            Some(match op {
                CmpOp::Eq => x == y,
                CmpOp::Ne => x != y,
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
            })
        }
        _ => {
            let x = a.as_i128()?;
            let y = b.as_i128()?;
            Some(match op {
                CmpOp::Eq => x == y,
                CmpOp::Ne => x != y,
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
            })
        }
    }
}

fn fold_cast(src: ConstKey, dst: ScalarType, total_arith: bool) -> Option<ConstKey> {
    match src {
        ConstKey::F32(bits) => {
            let x = f32::from_bits(bits);
            if !x.is_finite() {
                return None;
            }
            Some(match dst {
                ScalarType::F32 => ConstKey::F32(bits),
                ScalarType::F64 => {
                    let d = f64::from(x);
                    ConstKey::F64(if total_arith {
                        sanitize_f64(d).to_bits()
                    } else {
                        d.to_bits()
                    })
                }
                ScalarType::I8 => ConstKey::I8(x as i8),
                ScalarType::I16 => ConstKey::I16(x as i16),
                ScalarType::I32 => ConstKey::I32(x as i32),
                ScalarType::I64 => ConstKey::I64(x as i64),
                ScalarType::I128 => ConstKey::I128(x as i128),
                ScalarType::U8 => ConstKey::U8(x as u8),
                ScalarType::U16 => ConstKey::U16(x as u16),
                ScalarType::U32 => ConstKey::U32(x as u32),
                ScalarType::U64 => ConstKey::U64(x as u64),
                ScalarType::U128 => ConstKey::U128(x as u128),
                ScalarType::Usize => ConstKey::Usize(x as u64),
                ScalarType::Bool => ConstKey::Bool(x != 0.0),
                ScalarType::F16 | ScalarType::BF16 => return None,
            })
        }
        ConstKey::F64(bits) => {
            let x = if total_arith {
                sanitize_f64(f64::from_bits(bits))
            } else {
                f64::from_bits(bits)
            };
            if !x.is_finite() {
                return None;
            }
            Some(match dst {
                ScalarType::F32 => {
                    let f = x as f32;
                    if !f.is_finite() {
                        return None;
                    }
                    ConstKey::F32(f.to_bits())
                }
                ScalarType::F64 => ConstKey::F64(x.to_bits()),
                ScalarType::I8 => ConstKey::I8(x as i8),
                ScalarType::I16 => ConstKey::I16(x as i16),
                ScalarType::I32 => ConstKey::I32(x as i32),
                ScalarType::I64 => ConstKey::I64(x as i64),
                ScalarType::I128 => ConstKey::I128(x as i128),
                ScalarType::U8 => ConstKey::U8(x as u8),
                ScalarType::U16 => ConstKey::U16(x as u16),
                ScalarType::U32 => ConstKey::U32(x as u32),
                ScalarType::U64 => ConstKey::U64(x as u64),
                ScalarType::U128 => ConstKey::U128(x as u128),
                ScalarType::Usize => ConstKey::Usize(x as u64),
                ScalarType::Bool => ConstKey::Bool(x != 0.0),
                ScalarType::F16 | ScalarType::BF16 => return None,
            })
        }
        ConstKey::F16(_) | ConstKey::BF16(_) => None,
        other => {
            let v = other.as_i128()?;
            match dst {
                ScalarType::F32 => {
                    let f = v as f32;
                    f.is_finite().then_some(ConstKey::F32(f.to_bits()))
                }
                ScalarType::F64 => {
                    let d = v as f64;
                    let d = if total_arith { sanitize_f64(d) } else { d };
                    d.is_finite().then_some(ConstKey::F64(d.to_bits()))
                }
                ScalarType::F16 | ScalarType::BF16 => None,
                int_or_bool => ConstKey::from_int(int_or_bool, v),
            }
        }
    }
}
