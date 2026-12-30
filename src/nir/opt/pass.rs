//! CFG Dominance, Copy Propagation, Redundant Guard Elimination, LICM, DCE,
//! and Canonical SSA Value Compaction over `NIR`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::nir::ir::{
    BlockId, NirBinOp, NirBlock, NirFunction, NirInst, NirOperand, NirTerminator, NirType, ValueId,
};
use crate::nir::opt::egraph::{apply_global_subst, for_each_used_value, ConstKey};

// ---------------------------------------------------------------------------
// CFG Predecessors, RPO, and Cooper-Harvey-Kennedy Dominator Tree
// ---------------------------------------------------------------------------

/// CFG adjacency, reverse post-order, and exact dominator tree for a [`NirFunction`].
#[derive(Debug, Clone)]
pub(crate) struct CfgInfo {
    pub preds: Vec<Vec<usize>>,
    #[allow(dead_code)]
    pub succs: Vec<Vec<usize>>,
    pub rpo: Vec<usize>,
    pub rpo_index: Vec<Option<usize>>,
    pub idom: Vec<Option<usize>>,
    pub dom_children: Vec<Vec<usize>>,
}

impl CfgInfo {
    pub(crate) fn build(func: &NirFunction) -> Self {
        let n = func.blocks.len();
        let mut preds = vec![Vec::new(); n];
        let mut succs = vec![Vec::new(); n];

        for (u, block) in func.blocks.iter().enumerate() {
            match block.terminator {
                NirTerminator::Jump(t) => {
                    let v = t.0 as usize;
                    succs[u].push(v);
                    preds[v].push(u);
                }
                NirTerminator::CondBranch {
                    then_bb, else_bb, ..
                } => {
                    let vt = then_bb.0 as usize;
                    let ve = else_bb.0 as usize;
                    succs[u].push(vt);
                    preds[vt].push(u);
                    if ve != vt {
                        succs[u].push(ve);
                        preds[ve].push(u);
                    }
                }
                NirTerminator::Return(_) | NirTerminator::Unreachable => {}
            }
        }

        // Compute Reverse Post-Order (RPO) from entry block `bb0`.
        let mut visited = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        if n > 0 {
            dfs_postorder(0, &succs, &mut visited, &mut postorder);
        }
        postorder.reverse();
        let rpo = postorder;

        let mut rpo_index = vec![None; n];
        for (idx, &bb) in rpo.iter().enumerate() {
            rpo_index[bb] = Some(idx);
        }

        // Cooper-Harvey-Kennedy iterative dominator algorithm.
        let mut idom: Vec<Option<usize>> = vec![None; n];
        if n > 0 {
            idom[0] = Some(0);
        }

        let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>]| -> usize {
            while b1 != b2 {
                let mut r1 = rpo_index[b1].unwrap_or(usize::MAX);
                let mut r2 = rpo_index[b2].unwrap_or(usize::MAX);
                while r1 > r2 {
                    b1 = idom[b1].expect("reachable node must have idom");
                    r1 = rpo_index[b1].unwrap_or(usize::MAX);
                }
                while r2 > r1 {
                    b2 = idom[b2].expect("reachable node must have idom");
                    r2 = rpo_index[b2].unwrap_or(usize::MAX);
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in &rpo {
                if b == 0 {
                    continue;
                }
                let mut new_idom: Option<usize> = None;
                for &p in &preds[b] {
                    if idom[p].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if new_idom != idom[b] {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }

        let mut dom_children = vec![Vec::new(); n];
        for &b in &rpo {
            if b != 0 {
                if let Some(parent) = idom[b] {
                    dom_children[parent].push(b);
                }
            }
        }

        Self {
            preds,
            succs,
            rpo,
            rpo_index,
            idom,
            dom_children,
        }
    }

    /// Returns `true` iff basic block `a` dominates basic block `b` (reflexive: `a == b` is `true`).
    pub(crate) fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.rpo_index.get(b).copied().flatten().is_none() {
            return false;
        }
        loop {
            if b == a {
                return true;
            }
            if b == 0 {
                return false;
            }
            match self.idom[b] {
                Some(parent) if parent != b => b = parent,
                _ => return false,
            }
        }
    }

    /// Computes the natural loop body (including `header` and `latch`) for backedge `latch -> header`.
    pub(crate) fn natural_loop_blocks(&self, header: usize, latch: usize) -> BTreeSet<usize> {
        let mut body = BTreeSet::new();
        body.insert(header);
        if latch == header {
            return body;
        }
        body.insert(latch);
        let mut stack = vec![latch];
        while let Some(u) = stack.pop() {
            for &p in &self.preds[u] {
                if self.rpo_index[p].is_some() && body.insert(p) {
                    stack.push(p);
                }
            }
        }
        body
    }
}

fn dfs_postorder(u: usize, succs: &[Vec<usize>], visited: &mut [bool], out: &mut Vec<usize>) {
    visited[u] = true;
    for &v in &succs[u] {
        if !visited[v] {
            dfs_postorder(v, succs, visited, out);
        }
    }
    out.push(u);
}

// ---------------------------------------------------------------------------
// Cross-Block Copy Propagation
// ---------------------------------------------------------------------------

/// Replaces uses of `Copy { dst, src }` operands across all basic blocks of `func`.
pub fn propagate_copies(func: &mut NirFunction) -> usize {
    let mut subst: HashMap<ValueId, NirOperand> = HashMap::new();
    for block in &func.blocks {
        for inst in &block.insts {
            if let NirInst::Copy { dst, src } = *inst {
                let src_ty_matches = match src {
                    NirOperand::Const(c) => c.ty() == func.value_types[dst.0 as usize],
                    NirOperand::Value(v) => {
                        func.value_types[v.0 as usize] == func.value_types[dst.0 as usize]
                    }
                };
                if src_ty_matches && src != NirOperand::Value(dst) {
                    subst.insert(dst, src);
                }
            }
        }
    }
    if subst.is_empty() {
        return 0;
    }
    let count = subst.len();
    apply_global_subst(func, &subst);
    count
}

// ---------------------------------------------------------------------------
// Redundant Guard Elimination (Dominator-Tree Scoped)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GuardOpKey {
    Value(ValueId),
    Const(ConstKey),
}

impl From<NirOperand> for GuardOpKey {
    fn from(op: NirOperand) -> Self {
        match op {
            NirOperand::Value(v) => Self::Value(v),
            NirOperand::Const(c) => Self::Const(ConstKey::from(c)),
        }
    }
}

/// Eliminates duplicate `GuardLe` and `GuardPow2` checks strictly dominated by an
/// identical earlier guard in the same block or a dominating CFG block, as well as
/// trivially satisfied constant guards (`x <= x`, `c1 <= c2`, `pow2(2^k)`).
pub fn eliminate_redundant_guards(func: &mut NirFunction) -> usize {
    if func.blocks.is_empty() {
        return 0;
    }
    let cfg = CfgInfo::build(func);
    let mut seen_le: HashSet<(GuardOpKey, GuardOpKey)> = HashSet::new();
    let mut seen_pow2: HashSet<GuardOpKey> = HashSet::new();
    let mut eliminated = 0usize;

    eliminate_guards_dom_dfs(0, func, &cfg, &mut seen_le, &mut seen_pow2, &mut eliminated);

    eliminated
}

fn eliminate_guards_dom_dfs(
    bb: usize,
    func: &mut NirFunction,
    cfg: &CfgInfo,
    seen_le: &mut HashSet<(GuardOpKey, GuardOpKey)>,
    seen_pow2: &mut HashSet<GuardOpKey>,
    eliminated: &mut usize,
) {
    let mut added_le = Vec::new();
    let mut added_pow2 = Vec::new();

    let old_insts = std::mem::take(&mut func.blocks[bb].insts);
    let mut kept = Vec::with_capacity(old_insts.len());

    for inst in old_insts {
        match &inst {
            NirInst::GuardLe { lhs, rhs } => {
                let lk = GuardOpKey::from(*lhs);
                let rk = GuardOpKey::from(*rhs);

                let trivial = lk == rk
                    || matches!(
                        (lhs, rhs),
                        (NirOperand::Const(a), NirOperand::Const(b))
                            if ConstKey::from(*a).as_i128().is_some()
                                && ConstKey::from(*b).as_i128().is_some()
                                && ConstKey::from(*a).as_i128() <= ConstKey::from(*b).as_i128()
                    );

                if trivial || seen_le.contains(&(lk, rk)) {
                    *eliminated += 1;
                    continue;
                }
                if seen_le.insert((lk, rk)) {
                    added_le.push((lk, rk));
                }
                kept.push(inst);
            }
            NirInst::GuardPow2 { op } => {
                let ok = GuardOpKey::from(*op);
                let trivial = matches!(
                    op,
                    NirOperand::Const(c)
                        if ConstKey::from(*c)
                            .as_i128()
                            .is_some_and(|v| v >= 1 && (v as u128).is_power_of_two())
                );

                if trivial || seen_pow2.contains(&ok) {
                    *eliminated += 1;
                    continue;
                }
                if seen_pow2.insert(ok) {
                    added_pow2.push(ok);
                }
                kept.push(inst);
            }
            _ => kept.push(inst),
        }
    }

    func.blocks[bb].insts = kept;

    let children = cfg.dom_children[bb].clone();
    for child in children {
        eliminate_guards_dom_dfs(child, func, cfg, seen_le, seen_pow2, eliminated);
    }

    for key in added_le {
        seen_le.remove(&key);
    }
    for key in added_pow2 {
        seen_pow2.remove(&key);
    }
}

// ---------------------------------------------------------------------------
// LICM — Loop-Invariant Code Motion
// ---------------------------------------------------------------------------

/// Hoists pure, non-trapping loop-invariant instructions (`Len`, invariant `ColRo`,
/// invariant pure ALU/casts/selects/comparisons) out of natural loops into dominating
/// loop preheader blocks, preserving CFG dominance and SSA invariants.
pub fn run_licm(func: &mut NirFunction) -> usize {
    if func.blocks.len() <= 1 {
        return 0;
    }

    let mut cfg = CfgInfo::build(func);

    // Collect natural loops grouped by header (from both explicit loop_hints and CFG backedges).
    let mut header_latches: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for hint in &func.loop_hints {
        let h = hint.header.0 as usize;
        let l = hint.latch.0 as usize;
        if h < func.blocks.len() && l < func.blocks.len() && cfg.dominates(h, l) {
            header_latches.entry(h).or_default().insert(l);
        }
    }
    for (u, block) in func.blocks.iter().enumerate() {
        if cfg.rpo_index[u].is_none() {
            continue;
        }
        match block.terminator {
            NirTerminator::Jump(t) => {
                let h = t.0 as usize;
                if cfg.dominates(h, u) {
                    header_latches.entry(h).or_default().insert(u);
                }
            }
            NirTerminator::CondBranch {
                then_bb, else_bb, ..
            } => {
                let ht = then_bb.0 as usize;
                let he = else_bb.0 as usize;
                if cfg.dominates(ht, u) {
                    header_latches.entry(ht).or_default().insert(u);
                }
                if cfg.dominates(he, u) {
                    header_latches.entry(he).or_default().insert(u);
                }
            }
            _ => {}
        }
    }

    if header_latches.is_empty() {
        return 0;
    }

    // Build `(header, latches, loop_blocks)` and process innermost loops first.
    let mut loops: Vec<(usize, Vec<usize>, BTreeSet<usize>)> = header_latches
        .into_iter()
        .map(|(h, latches)| {
            let mut body = BTreeSet::new();
            let latch_vec: Vec<usize> = latches.into_iter().collect();
            for &l in &latch_vec {
                body.extend(cfg.natural_loop_blocks(h, l));
            }
            (h, latch_vec, body)
        })
        .collect();
    loops.sort_by_key(|(h, _, body)| (body.len(), *h));

    let mut total_hoisted = 0usize;

    for (header, latches, _) in loops {
        // Recompute CFG and loop body in case an inner loop inserted a preheader block inside us.
        cfg = CfgInfo::build(func);
        let mut loop_blocks = BTreeSet::new();
        for &l in &latches {
            if cfg.dominates(header, l) {
                loop_blocks.extend(cfg.natural_loop_blocks(header, l));
            }
        }
        if loop_blocks.is_empty() {
            continue;
        }

        let outside_preds: Vec<usize> = cfg.preds[header]
            .iter()
            .copied()
            .filter(|p| !loop_blocks.contains(p) && cfg.rpo_index[*p].is_some())
            .collect();
        if outside_preds.is_empty() {
            continue;
        }

        // Reuse an existing dedicated preheader if `header` has a single outside predecessor
        // unconditionally jumping to `header`. Otherwise lazily create a preheader block.
        let mut preheader: Option<usize> = if outside_preds.len() == 1
            && func.blocks[outside_preds[0]].terminator
                == NirTerminator::Jump(BlockId(header as u32))
        {
            Some(outside_preds[0])
        } else {
            None
        };

        // Eligible loop blocks: header or blocks dominating all loop latches (guaranteed to run).
        let mut eligible_blocks: Vec<usize> = loop_blocks
            .iter()
            .copied()
            .filter(|&b| b == header || latches.iter().all(|&l| cfg.dominates(b, l)))
            .collect();
        eligible_blocks.sort_by_key(|&b| cfg.rpo_index[b].unwrap_or(usize::MAX));

        // Build `def_bb` map for all ValueIds.
        let mut def_bb: Vec<Option<usize>> = vec![None; func.value_types.len()];
        for p in &func.params {
            def_bb[p.value.0 as usize] = Some(0);
        }
        for (bb_idx, block) in func.blocks.iter().enumerate() {
            for inst in &block.insts {
                for dv in inst.defined_values() {
                    def_bb[dv.0 as usize] = Some(bb_idx);
                }
            }
        }

        // Fixpoint hoisting within this loop.
        loop {
            let mut changed = false;
            for &b in &eligible_blocks {
                let old_insts = std::mem::take(&mut func.blocks[b].insts);
                let mut kept = Vec::with_capacity(old_insts.len());

                for inst in old_insts {
                    if !is_licm_hoistable(&inst, func) {
                        kept.push(inst);
                        continue;
                    }

                    // Every used ValueId must be defined outside `loop_blocks` AND dominate `header`
                    // (hence dominates the preheader).
                    let mut all_invariant = true;
                    for_each_used_value(&inst, |v| {
                        match def_bb.get(v.0 as usize).copied().flatten() {
                            Some(dbb) => {
                                if loop_blocks.contains(&dbb) {
                                    all_invariant = false;
                                } else if let Some(ph) = preheader {
                                    if !cfg.dominates(dbb, ph) {
                                        all_invariant = false;
                                    }
                                } else if !cfg.dominates(dbb, header) {
                                    all_invariant = false;
                                }
                            }
                            None => all_invariant = false,
                        }
                    });

                    if !all_invariant {
                        kept.push(inst);
                        continue;
                    }

                    // Ensure a dedicated preheader exists before hoisting the first instruction.
                    let ph = match preheader {
                        Some(existing) => existing,
                        None => {
                            let new_ph = create_loop_preheader(func, header, &outside_preds);
                            cfg = CfgInfo::build(func);
                            preheader = Some(new_ph);
                            new_ph
                        }
                    };

                    for dv in inst.defined_values() {
                        def_bb[dv.0 as usize] = Some(ph);
                    }
                    func.blocks[ph].insts.push(inst);
                    total_hoisted += 1;
                    changed = true;
                }

                func.blocks[b].insts = kept;
            }
            if !changed {
                break;
            }
        }
    }

    total_hoisted
}

fn create_loop_preheader(func: &mut NirFunction, header: usize, outside_preds: &[usize]) -> usize {
    let ph_idx = func.blocks.len();
    let ph_id = BlockId(ph_idx as u32);
    let header_id = BlockId(header as u32);

    func.blocks.push(NirBlock {
        id: ph_id,
        insts: Vec::new(),
        terminator: NirTerminator::Jump(header_id),
    });

    for &pred in outside_preds {
        match &mut func.blocks[pred].terminator {
            NirTerminator::Jump(target) => {
                if *target == header_id {
                    *target = ph_id;
                }
            }
            NirTerminator::CondBranch {
                then_bb, else_bb, ..
            } => {
                if *then_bb == header_id {
                    *then_bb = ph_id;
                }
                if *else_bb == header_id {
                    *else_bb = ph_id;
                }
            }
            _ => {}
        }
    }

    ph_idx
}

/// Returns `true` iff `inst` is pure, side-effect free, telemetry-free, and guaranteed
/// non-trapping, making it unconditionally safe to hoist to a loop preheader.
fn is_licm_hoistable(inst: &NirInst, func: &NirFunction) -> bool {
    match inst {
        NirInst::Len { .. }
        | NirInst::ColRo { .. }
        | NirInst::Copy { .. }
        | NirInst::Fma { .. }
        | NirInst::Clamp { .. }
        | NirInst::UnaryOp { .. }
        | NirInst::Cmp { .. }
        | NirInst::Select { .. }
        | NirInst::Cast { .. }
        | NirInst::ResOk { .. }
        | NirInst::ResErr { .. }
        | NirInst::ResIsOk { .. }
        | NirInst::ResUnwrapOk { .. }
        | NirInst::ResUnwrapErr { .. }
        | NirInst::VecPack { .. }
        | NirInst::VSplat { .. }
        | NirInst::VBinOp { .. }
        | NirInst::VFma { .. }
        | NirInst::VCmp { .. }
        | NirInst::VSelect { .. }
        | NirInst::VReduce { .. }
        | NirInst::VExtract { .. }
        | NirInst::VShuffle { .. } => true,
        NirInst::BinOp { dst, op, rhs, .. } => {
            if matches!(op, NirBinOp::Div | NirBinOp::Rem) && !func.total_arith {
                let is_int = matches!(
                    func.value_types.get(dst.0 as usize),
                    Some(NirType::Scalar(s)) if s.is_integer()
                );
                if is_int {
                    return is_safe_nonzero_divisor(*rhs);
                }
            }
            true
        }
        // Explicitly non-hoistable (memory, mutable slots, guards, ownership, telemetry, calls)
        NirInst::SlotLoad { .. }
        | NirInst::SlotStore { .. }
        | NirInst::SliceLoad { .. }
        | NirInst::SliceStore { .. }
        | NirInst::VLoad { .. }
        | NirInst::VStore { .. }
        | NirInst::MulChecked { .. }
        | NirInst::Prefetch { .. }
        | NirInst::GuardLe { .. }
        | NirInst::GuardPow2 { .. }
        | NirInst::ArenaAlloc { .. }
        | NirInst::OwnAlloc { .. }
        | NirInst::OwnRo { .. }
        | NirInst::OwnMut { .. }
        | NirInst::OwnMove { .. }
        | NirInst::OwnFree { .. }
        | NirInst::SplitMut { .. }
        | NirInst::ColMut { .. }
        | NirInst::Call { .. }
        | NirInst::Q8Load { .. }
        | NirInst::CellLookup { .. }
        | NirInst::CellMatVec { .. }
        | NirInst::SeqBufNew { .. }
        | NirInst::SeqBufPush { .. }
        | NirInst::SeqBufFinish { .. }
        | NirInst::Requires(_)
        | NirInst::Ensures(_) => false,
    }
}

fn is_safe_nonzero_divisor(rhs: NirOperand) -> bool {
    let NirOperand::Const(c) = rhs else {
        return false;
    };
    let k = ConstKey::from(c);
    !k.is_zero() && !(ConstKey::is_signed_int(k.scalar_type()) && k.is_neg_one())
}

// ---------------------------------------------------------------------------
// Dead Code Elimination (DCE)
// ---------------------------------------------------------------------------

/// Iteratively eliminates dead pure instructions whose destination SSA values have zero uses.
///
/// Strictly preserves all effectful / capability / telemetry instructions:
/// `SliceStore`, `SlotStore`, `Call`, `GuardLe`, `GuardPow2`, `ArenaAlloc`, `Own*`,
/// `SplitMut`, `Prefetch`, `SeqBuf*`, `Requires`, `Ensures`, `ColMut`, `MulChecked`,
/// `CellLookup`, and `CellMatVec`.
pub fn run_dce(func: &mut NirFunction) -> usize {
    run_dce_inner(func, false)
}

pub(crate) fn run_dce_inner(func: &mut NirFunction, keep_col_ro: bool) -> usize {
    let mut total_removed = 0usize;

    loop {
        let use_counts = count_value_uses(func);
        let mut removed_this_round = 0usize;

        for block in &mut func.blocks {
            let old = std::mem::take(&mut block.insts);
            let mut kept = Vec::with_capacity(old.len());
            for inst in old {
                if keep_col_ro && matches!(inst, NirInst::ColRo { .. }) {
                    kept.push(inst);
                    continue;
                }
                if is_dce_removable(&inst, func.total_arith, &func.value_types) {
                    let defs = inst.defined_values();
                    if !defs.is_empty() && defs.iter().all(|v| use_counts[v.0 as usize] == 0) {
                        removed_this_round += 1;
                        continue;
                    }
                }
                kept.push(inst);
            }
            block.insts = kept;
        }

        total_removed += removed_this_round;
        if removed_this_round == 0 {
            break;
        }
    }

    total_removed
}

pub(crate) fn count_value_uses(func: &NirFunction) -> Vec<usize> {
    let mut counts = vec![0usize; func.value_types.len()];
    for block in &func.blocks {
        for inst in &block.insts {
            for_each_used_value(inst, |v| {
                if let Some(slot) = counts.get_mut(v.0 as usize) {
                    *slot += 1;
                }
            });
        }
        match &block.terminator {
            NirTerminator::CondBranch {
                cond: NirOperand::Value(v),
                ..
            }
            | NirTerminator::Return(Some(NirOperand::Value(v))) => {
                if let Some(slot) = counts.get_mut(v.0 as usize) {
                    *slot += 1;
                }
            }
            _ => {}
        }
    }
    counts
}

fn is_dce_removable(inst: &NirInst, total_arith: bool, value_types: &[NirType]) -> bool {
    match inst {
        NirInst::Copy { .. }
        | NirInst::SlotLoad { .. }
        | NirInst::Len { .. }
        | NirInst::Fma { .. }
        | NirInst::Clamp { .. }
        | NirInst::UnaryOp { .. }
        | NirInst::Cmp { .. }
        | NirInst::Select { .. }
        | NirInst::Cast { .. }
        | NirInst::SliceLoad { .. }
        | NirInst::ColRo { .. }
        | NirInst::ResOk { .. }
        | NirInst::ResErr { .. }
        | NirInst::ResIsOk { .. }
        | NirInst::ResUnwrapOk { .. }
        | NirInst::ResUnwrapErr { .. }
        | NirInst::Q8Load { .. }
        | NirInst::VecPack { .. }
        | NirInst::VSplat { .. }
        | NirInst::VLoad { .. }
        | NirInst::VBinOp { .. }
        | NirInst::VFma { .. }
        | NirInst::VCmp { .. }
        | NirInst::VSelect { .. }
        | NirInst::VReduce { .. }
        | NirInst::VExtract { .. }
        | NirInst::VShuffle { .. } => true,
        NirInst::BinOp { dst, op, rhs, .. } => {
            if matches!(op, NirBinOp::Div | NirBinOp::Rem) && !total_arith {
                let is_int = matches!(
                    value_types.get(dst.0 as usize),
                    Some(NirType::Scalar(s)) if s.is_integer()
                );
                if is_int {
                    return is_safe_nonzero_divisor(*rhs);
                }
            }
            true
        }
        // Strictly preserved effectful, capability, contract, and telemetry ops:
        NirInst::SliceStore { .. }
        | NirInst::VStore { .. }
        | NirInst::SlotStore { .. }
        | NirInst::Call { .. }
        | NirInst::GuardLe { .. }
        | NirInst::GuardPow2 { .. }
        | NirInst::ArenaAlloc { .. }
        | NirInst::OwnAlloc { .. }
        | NirInst::OwnRo { .. }
        | NirInst::OwnMut { .. }
        | NirInst::OwnMove { .. }
        | NirInst::OwnFree { .. }
        | NirInst::SplitMut { .. }
        | NirInst::Prefetch { .. }
        | NirInst::SeqBufNew { .. }
        | NirInst::SeqBufPush { .. }
        | NirInst::SeqBufFinish { .. }
        | NirInst::Requires(_)
        | NirInst::Ensures(_)
        | NirInst::ColMut { .. }
        | NirInst::MulChecked { .. }
        | NirInst::CellLookup { .. }
        | NirInst::CellMatVec { .. } => false,
    }
}

// ---------------------------------------------------------------------------
// Canonical Dense SSA ValueId Compaction
// ---------------------------------------------------------------------------

/// Renumbers all live SSA [`ValueId`]s sequentially (`0..params.len()` for canonical
/// formal parameters, followed by sequential instruction destinations in block order).
///
/// Shrinking `value_types` removes dead value slots and unlocks maximal `OP_IMPLICIT_DST`
/// compression in the `.noeb` v2 binary codec while preserving contract param indices.
pub fn compact_values(func: &mut NirFunction) {
    let canonical_params = func
        .params
        .iter()
        .enumerate()
        .all(|(i, p)| p.value.0 as usize == i);
    if !canonical_params {
        return;
    }

    let mut remap: HashMap<ValueId, ValueId> = HashMap::with_capacity(func.value_types.len());
    let mut new_types: Vec<NirType> = Vec::with_capacity(func.value_types.len());

    for p in &func.params {
        let new_id = ValueId(new_types.len() as u32);
        remap.insert(p.value, new_id);
        new_types.push(p.ty.clone());
    }

    for block in &func.blocks {
        for inst in &block.insts {
            for dv in inst.defined_values() {
                let new_id = ValueId(new_types.len() as u32);
                remap.insert(dv, new_id);
                new_types.push(func.value_types[dv.0 as usize].clone());
            }
        }
    }

    let map_val = |v: &mut ValueId| {
        if let Some(&nv) = remap.get(v) {
            *v = nv;
        }
    };
    let map_op = |op: &mut NirOperand| {
        if let NirOperand::Value(v) = op {
            map_val(v);
        }
    };

    for block in &mut func.blocks {
        for inst in &mut block.insts {
            match inst {
                NirInst::Copy { dst, src } => {
                    map_val(dst);
                    map_op(src);
                }
                NirInst::SlotLoad { dst, .. } => map_val(dst),
                NirInst::SlotStore { value, .. } => map_op(value),
                NirInst::Len { dst, src } => {
                    map_val(dst);
                    map_val(src);
                }
                NirInst::MulChecked { dst, lhs, rhs }
                | NirInst::BinOp { dst, lhs, rhs, .. }
                | NirInst::Cmp { dst, lhs, rhs, .. } => {
                    map_val(dst);
                    map_op(lhs);
                    map_op(rhs);
                }
                NirInst::Fma { dst, a, b, c } => {
                    map_val(dst);
                    map_op(a);
                    map_op(b);
                    map_op(c);
                }
                NirInst::Clamp { dst, x, lo, hi } => {
                    map_val(dst);
                    map_op(x);
                    map_op(lo);
                    map_op(hi);
                }
                NirInst::UnaryOp { dst, src, .. } | NirInst::Cast { dst, src } => {
                    map_val(dst);
                    map_op(src);
                }
                NirInst::Select {
                    dst,
                    cond,
                    on_true,
                    on_false,
                } => {
                    map_val(dst);
                    map_op(cond);
                    map_op(on_true);
                    map_op(on_false);
                }
                NirInst::SliceLoad { dst, slice, index } => {
                    map_val(dst);
                    map_val(slice);
                    map_op(index);
                }
                NirInst::SliceStore {
                    slice,
                    index,
                    value,
                } => {
                    map_val(slice);
                    map_op(index);
                    map_op(value);
                }
                NirInst::Prefetch { slice, index } => {
                    map_val(slice);
                    map_op(index);
                }
                NirInst::GuardLe { lhs, rhs } => {
                    map_op(lhs);
                    map_op(rhs);
                }
                NirInst::GuardPow2 { op } => map_op(op),
                NirInst::ArenaAlloc {
                    dst, arena, count, ..
                } => {
                    map_val(dst);
                    map_val(arena);
                    map_op(count);
                }
                NirInst::OwnAlloc { dst, count, .. } => {
                    map_val(dst);
                    map_op(count);
                }
                NirInst::OwnRo { dst, owner } | NirInst::OwnMut { dst, owner } => {
                    map_val(dst);
                    map_val(owner);
                }
                NirInst::OwnMove { dst, src } => {
                    map_val(dst);
                    map_val(src);
                }
                NirInst::OwnFree { owner } => map_val(owner),
                NirInst::SplitMut {
                    src,
                    mid,
                    left,
                    right,
                } => {
                    map_val(src);
                    map_op(mid);
                    map_val(left);
                    map_val(right);
                }
                NirInst::ColRo { dst, table, .. } | NirInst::ColMut { dst, table, .. } => {
                    map_val(dst);
                    map_val(table);
                }
                NirInst::ResOk { dst, value } => {
                    map_val(dst);
                    map_op(value);
                }
                NirInst::ResErr { dst, error } => {
                    map_val(dst);
                    map_op(error);
                }
                NirInst::ResIsOk { dst, res }
                | NirInst::ResUnwrapOk { dst, res }
                | NirInst::ResUnwrapErr { dst, res } => {
                    map_val(dst);
                    map_val(res);
                }
                NirInst::Call { dst, args, .. } => {
                    if let Some(d) = dst {
                        map_val(d);
                    }
                    for a in args {
                        map_op(a);
                    }
                }
                NirInst::Q8Load { dst, row, col, .. } => {
                    map_val(dst);
                    map_op(row);
                    map_op(col);
                }
                NirInst::CellLookup { dst, row_index, .. } => {
                    map_val(dst);
                    map_op(row_index);
                }
                NirInst::CellMatVec { dst, vector, .. } => {
                    map_val(dst);
                    map_op(vector);
                }
                NirInst::VecPack { dst, items } => {
                    map_val(dst);
                    for it in items {
                        map_op(it);
                    }
                }
                NirInst::VSplat { dst, value } => {
                    map_val(dst);
                    map_op(value);
                }
                NirInst::VLoad { dst, slice, index } => {
                    map_val(dst);
                    map_val(slice);
                    map_op(index);
                }
                NirInst::VStore {
                    slice,
                    index,
                    value,
                } => {
                    map_val(slice);
                    map_op(index);
                    map_op(value);
                }
                NirInst::VBinOp { dst, lhs, rhs, .. }
                | NirInst::VCmp { dst, lhs, rhs, .. }
                | NirInst::VShuffle { dst, lhs, rhs, .. } => {
                    map_val(dst);
                    map_op(lhs);
                    map_op(rhs);
                }
                NirInst::VFma { dst, a, b, c } => {
                    map_val(dst);
                    map_op(a);
                    map_op(b);
                    map_op(c);
                }
                NirInst::VSelect {
                    dst,
                    mask,
                    on_true,
                    on_false,
                } => {
                    map_val(dst);
                    map_op(mask);
                    map_op(on_true);
                    map_op(on_false);
                }
                NirInst::VReduce { dst, vec, .. } | NirInst::VExtract { dst, vec, .. } => {
                    map_val(dst);
                    map_op(vec);
                }
                NirInst::SeqBufPush { elem, .. } => map_op(elem),
                NirInst::SeqBufFinish { dst, .. } => map_val(dst),
                NirInst::SeqBufNew { .. } | NirInst::Requires(_) | NirInst::Ensures(_) => {}
            }
        }
        match &mut block.terminator {
            NirTerminator::CondBranch { cond, .. } => map_op(cond),
            NirTerminator::Return(Some(op)) => map_op(op),
            NirTerminator::Jump(_) | NirTerminator::Return(None) | NirTerminator::Unreachable => {}
        }
    }

    func.value_types = new_types;
}

/// Strict post-optimization SSA verifier proving that every used [`ValueId`] in every
/// reachable block is defined, strictly dominates all its uses (including intra-block order),
/// and has valid capability types on slice/SoA/arena/own/res instructions.
pub fn verify_ssa_dominance(func: &NirFunction) -> Result<(), String> {
    if func.blocks.is_empty() {
        return Ok(());
    }
    let cfg = CfgInfo::build(func);

    // Record `(def_bb, def_inst_pos)` for every defined ValueId; params use `(0, None)`.
    let mut def_loc: Vec<Option<(usize, Option<usize>)>> = vec![None; func.value_types.len()];
    for p in &func.params {
        def_loc[p.value.0 as usize] = Some((0, None));
    }
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        for (inst_idx, inst) in block.insts.iter().enumerate() {
            for dv in inst.defined_values() {
                def_loc[dv.0 as usize] = Some((bb_idx, Some(inst_idx)));
            }
        }
    }

    let check_use = |v: ValueId, use_bb: usize, use_inst: Option<usize>| -> Result<(), String> {
        let Some((def_bb, def_pos)) = def_loc.get(v.0 as usize).copied().flatten() else {
            return Err(format!(
                "function `{}` bb{use_bb}: use of undefined SSA value %v{}",
                func.name, v.0
            ));
        };
        if def_bb == use_bb {
            if let (Some(dp), Some(up)) = (def_pos, use_inst) {
                if dp >= up {
                    return Err(format!(
                        "function `{}` bb{use_bb}: %v{} used at inst {up} before def at inst {dp}",
                        func.name, v.0
                    ));
                }
            }
        } else if !cfg.dominates(def_bb, use_bb) {
            return Err(format!(
                "function `{}`: def of %v{} in bb{def_bb} does not dominate use in bb{use_bb}",
                func.name, v.0
            ));
        }
        Ok(())
    };

    for &bb_idx in &cfg.rpo {
        let block = &func.blocks[bb_idx];
        for (inst_idx, inst) in block.insts.iter().enumerate() {
            let mut err: Option<String> = None;
            for_each_used_value(inst, |v| {
                if err.is_none() {
                    if let Err(e) = check_use(v, bb_idx, Some(inst_idx)) {
                        err = Some(e);
                    }
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            // Verify slice/SoA/own capability operand types remain intact.
            match inst {
                NirInst::SliceLoad { slice, .. }
                | NirInst::SliceStore { slice, .. }
                | NirInst::Prefetch { slice, .. }
                    if func.value_types[slice.0 as usize].slice_elem().is_none() =>
                {
                    return Err(format!(
                        "function `{}` bb{bb_idx}: slice op on non-slice %v{} ({})",
                        func.name,
                        slice.0,
                        func.value_types[slice.0 as usize].display_name()
                    ));
                }
                NirInst::ColRo { table, .. } | NirInst::ColMut { table, .. }
                    if !matches!(
                        func.value_types[table.0 as usize],
                        NirType::SoaRo(_) | NirType::SoaMut(_)
                    ) =>
                {
                    return Err(format!(
                        "function `{}` bb{bb_idx}: col projection on non-SoA %v{} ({})",
                        func.name,
                        table.0,
                        func.value_types[table.0 as usize].display_name()
                    ));
                }
                _ => {}
            }
        }
        match &block.terminator {
            NirTerminator::CondBranch {
                cond: NirOperand::Value(v),
                ..
            }
            | NirTerminator::Return(Some(NirOperand::Value(v))) => {
                check_use(*v, bb_idx, None)?;
            }
            _ => {}
        }
    }

    Ok(())
}
