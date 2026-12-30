//! Abstract Interval Value-Range Propagation & Narrow-Lane SIMD Strip-Mining Analysis over `NIR`.
//!
//! Propagates sound integer/boolean intervals `[min, max]` (`i128`) over the explicit
//! `NirFunction` CFG (including mutable `NirSlot` loop-carried state with threshold widening
//! for guaranteed termination), refining intervals across `And` bitmasks, `Clamp`, `Cmp`/`Bool`,
//! `Cast`, `Add`/`Sub`/`Mul`/`Div`/`Rem`/`Shl`/`Shr`/`Min`/`Max`/`Popcnt`, `Select`,
//! `GuardLe`, `GuardPow2`, and `CondBranch` edges.
//!
//! Uses proven per-iteration yield intervals on `NirLoopKind::Reduce` loops to emit
//! [`NarrowSimdPlan`] descriptors for 64-wide `u8` (AVX-512) or 32-wide `u16` strip-mining.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::nir::ir::{
    BlockId, NirBinOp, NirConst, NirFunction, NirInst, NirLoopKind, NirOperand, NirTerminator,
    NirType, NirUnaryOp, SlotId, ValueId,
};
use crate::sys::ast::{CmpOp, ReduceKind, ScalarType};

/// Closed integer interval `[min, max]` in `i128`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Interval {
    pub min: i128,
    pub max: i128,
}

impl Interval {
    pub fn new(min: i128, max: i128) -> Self {
        debug_assert!(min <= max, "invalid interval [{min}, {max}]");
        Self { min, max }
    }

    pub fn point(v: i128) -> Self {
        Self { min: v, max: v }
    }

    /// Full representable range of an integral or boolean [`ScalarType`].
    pub fn for_scalar_type(ty: ScalarType) -> Option<Self> {
        Some(match ty {
            ScalarType::Bool => Self::new(0, 1),
            ScalarType::U8 => Self::new(0, i128::from(u8::MAX)),
            ScalarType::U16 => Self::new(0, i128::from(u16::MAX)),
            ScalarType::U32 => Self::new(0, i128::from(u32::MAX)),
            ScalarType::U64 | ScalarType::Usize => Self::new(0, i128::from(u64::MAX)),
            ScalarType::U128 => Self::new(0, i128::MAX),
            ScalarType::I8 => Self::new(i128::from(i8::MIN), i128::from(i8::MAX)),
            ScalarType::I16 => Self::new(i128::from(i16::MIN), i128::from(i16::MAX)),
            ScalarType::I32 => Self::new(i128::from(i32::MIN), i128::from(i32::MAX)),
            ScalarType::I64 => Self::new(i128::from(i64::MIN), i128::from(i64::MAX)),
            ScalarType::I128 => Self::new(i128::MIN, i128::MAX),
            ScalarType::F16 | ScalarType::BF16 | ScalarType::F32 | ScalarType::F64 => return None,
        })
    }

    pub fn for_nir_type(ty: &NirType) -> Option<Self> {
        match ty {
            NirType::Scalar(s) => Self::for_scalar_type(*s),
            _ => None,
        }
    }

    pub fn from_const(c: NirConst) -> Option<Self> {
        let v = match c {
            NirConst::I8(v) => i128::from(v),
            NirConst::I16(v) => i128::from(v),
            NirConst::I32(v) => i128::from(v),
            NirConst::I64(v) => i128::from(v),
            NirConst::I128(v) => v,
            NirConst::U8(v) => i128::from(v),
            NirConst::U16(v) => i128::from(v),
            NirConst::U32(v) => i128::from(v),
            NirConst::U64(v) | NirConst::Usize(v) => i128::from(v),
            NirConst::U128(v) => i128::try_from(v).ok()?,
            NirConst::Bool(b) => i128::from(b),
            NirConst::F16(_) | NirConst::BF16(_) | NirConst::F32(_) | NirConst::F64(_) => {
                return None
            }
        };
        Some(Self::point(v))
    }

    /// Least upper bound (convex hull) of two intervals.
    pub fn join(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Greatest lower bound (intersection) of two intervals; `None` if disjoint.
    pub fn intersect(self, other: Self) -> Option<Self> {
        let lo = self.min.max(other.min);
        let hi = self.max.min(other.max);
        (lo <= hi).then_some(Self { min: lo, max: hi })
    }

    /// Threshold widening operator guaranteeing finite ascending chain termination at loops.
    pub fn widen(self, next: Self, ty_bounds: Self) -> Self {
        const UPPER_THRESHOLDS: [i128; 4] = [1, 255, 65_535, u32::MAX as i128];
        const LOWER_THRESHOLDS: [i128; 2] = [0, i32::MIN as i128];

        let new_min = if next.min < self.min {
            LOWER_THRESHOLDS
                .iter()
                .copied()
                .find(|&t| t <= next.min && t >= ty_bounds.min)
                .unwrap_or(ty_bounds.min)
        } else {
            self.min
        };

        let new_max = if next.max > self.max {
            UPPER_THRESHOLDS
                .iter()
                .copied()
                .find(|&t| t >= next.max && t <= ty_bounds.max)
                .unwrap_or(ty_bounds.max)
        } else {
            self.max
        };

        Self::new(new_min.max(ty_bounds.min), new_max.min(ty_bounds.max))
    }

    pub fn is_within(self, lo: i128, hi: i128) -> bool {
        self.min >= lo && self.max <= hi
    }

    pub fn contains(self, v: i128) -> bool {
        v >= self.min && v <= self.max
    }
}

/// Narrow unsigned lane type selected for SIMD strip-mining.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NarrowLaneType {
    /// 8-bit unsigned accumulator lane (`u8`): 64 lanes per AVX-512 vector, 32 per AVX2.
    U8,
    /// 16-bit unsigned accumulator lane (`u16`): 32 lanes per AVX-512 vector, 16 per AVX2.
    U16,
}

impl NarrowLaneType {
    pub fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::U16 => "u16",
        }
    }
}

/// Vectorization strip-mining plan emitted for a `NirLoopKind::Reduce` loop whose
/// per-iteration yield is statically proven bounded in `[0, 1]` or `[0, 255]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NarrowSimdPlan {
    pub function: String,
    pub header: BlockId,
    pub latch: BlockId,
    pub exit: BlockId,
    pub acc_type: ScalarType,
    pub yield_range: Interval,
    pub lane_type: NarrowLaneType,
    /// Number of parallel lanes per 512-bit vector register (`64` for `u8`, `32` for `u16`).
    pub simd_lanes_512: usize,
    /// Number of parallel lanes per 256-bit vector register (`32` for `u8`, `16` for `u16`).
    pub simd_lanes_256: usize,
    /// Maximum inner strip-mine vector steps guaranteed free of narrow-lane overflow before widening.
    pub max_strip_mine_blocks: usize,
}

/// Complete value-range & SIMD strip-mining analysis output for a [`NirFunction`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueRangeMap {
    pub value_ranges: BTreeMap<ValueId, Interval>,
    pub slot_ranges: BTreeMap<SlotId, Interval>,
    pub pow2_values: BTreeSet<ValueId>,
    pub narrow_simd_plans: Vec<NarrowSimdPlan>,
}

impl ValueRangeMap {
    pub fn get_value(&self, v: ValueId) -> Option<Interval> {
        self.value_ranges.get(&v).copied()
    }

    pub fn get_slot(&self, s: SlotId) -> Option<Interval> {
        self.slot_ranges.get(&s).copied()
    }

    pub fn get_operand(&self, op: NirOperand) -> Option<Interval> {
        match op {
            NirOperand::Const(c) => Interval::from_const(c),
            NirOperand::Value(v) => self.get_value(v),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct AbstractState {
    vals: HashMap<ValueId, Interval>,
    slots: HashMap<SlotId, Interval>,
    pow2: BTreeSet<ValueId>,
}

impl AbstractState {
    fn get_op(&self, op: NirOperand, value_types: &[NirType]) -> Option<Interval> {
        match op {
            NirOperand::Const(c) => Interval::from_const(c),
            NirOperand::Value(v) => self.vals.get(&v).copied().or_else(|| {
                value_types
                    .get(v.0 as usize)
                    .and_then(Interval::for_nir_type)
            }),
        }
    }

    /// Joins `incoming` into `self`, applying widening at loop headers when `widen` is true.
    /// Returns `true` if `self` changed.
    fn merge_from(
        &mut self,
        incoming: &AbstractState,
        func: &NirFunction,
        widen: bool,
        force_top: bool,
    ) -> bool {
        let mut changed = false;

        for (&slot, &in_iv) in &incoming.slots {
            let ty_bounds = Interval::for_nir_type(&func.slots[slot.0 as usize].ty);
            let next_iv = match self.slots.get(&slot).copied() {
                None => in_iv,
                Some(prev_iv) => {
                    let joined = prev_iv.join(in_iv);
                    if joined == prev_iv {
                        prev_iv
                    } else if force_top {
                        ty_bounds.unwrap_or(joined)
                    } else if widen {
                        if let Some(tb) = ty_bounds {
                            prev_iv.widen(joined, tb)
                        } else {
                            joined
                        }
                    } else {
                        joined
                    }
                }
            };
            if self.slots.get(&slot).copied() != Some(next_iv) {
                self.slots.insert(slot, next_iv);
                changed = true;
            }
        }

        for (&vid, &in_iv) in &incoming.vals {
            let ty_bounds = Interval::for_nir_type(&func.value_types[vid.0 as usize]);
            let next_iv = match self.vals.get(&vid).copied() {
                None => in_iv,
                Some(prev_iv) => {
                    let joined = prev_iv.join(in_iv);
                    if joined == prev_iv {
                        prev_iv
                    } else if force_top {
                        ty_bounds.unwrap_or(joined)
                    } else if widen {
                        if let Some(tb) = ty_bounds {
                            prev_iv.widen(joined, tb)
                        } else {
                            joined
                        }
                    } else {
                        joined
                    }
                }
            };
            if self.vals.get(&vid).copied() != Some(next_iv) {
                self.vals.insert(vid, next_iv);
                changed = true;
            }
        }

        // Intersection of pow2 proofs across control-flow merges (only preserved if true on all paths).
        let before_pow2 = self.pow2.len();
        if self.pow2.is_empty() && incoming.pow2.is_empty() {
            // nothing
        } else if !self.vals.is_empty() {
            self.pow2.retain(|v| incoming.pow2.contains(v));
            if self.pow2.len() != before_pow2 {
                changed = true;
            }
        }

        changed
    }
}

/// Runs CFG interval value-range propagation with loop widening over `func` and
/// emits [`NarrowSimdPlan`] records for eligible `Reduce` loops.
pub fn analyze_function_ranges(func: &NirFunction) -> ValueRangeMap {
    let n_blocks = func.blocks.len();
    if n_blocks == 0 {
        return ValueRangeMap {
            value_ranges: BTreeMap::new(),
            slot_ranges: BTreeMap::new(),
            pow2_values: BTreeSet::new(),
            narrow_simd_plans: Vec::new(),
        };
    }

    // Identify loop headers from hints plus backedges.
    let mut is_loop_header = vec![false; n_blocks];
    for h in &func.loop_hints {
        if (h.header.0 as usize) < n_blocks {
            is_loop_header[h.header.0 as usize] = true;
        }
    }
    // Also mark any block with a backedge `u >= target` as a potential loop header.
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        match block.terminator {
            NirTerminator::Jump(t) if (t.0 as usize) <= bb_idx => {
                is_loop_header[t.0 as usize] = true;
            }
            NirTerminator::CondBranch {
                then_bb, else_bb, ..
            } => {
                if (then_bb.0 as usize) <= bb_idx {
                    is_loop_header[then_bb.0 as usize] = true;
                }
                if (else_bb.0 as usize) <= bb_idx {
                    is_loop_header[else_bb.0 as usize] = true;
                }
            }
            _ => {}
        }
    }

    // Record defining block of every ValueId (params defined at bb0).
    let mut def_bb: Vec<usize> = vec![0; func.value_types.len()];
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        for inst in &block.insts {
            for dv in inst.defined_values() {
                def_bb[dv.0 as usize] = bb_idx;
            }
        }
    }

    // Initialize entry state with formal parameter type bounds.
    let mut entry_state = AbstractState::default();
    for p in &func.params {
        if let Some(iv) = Interval::for_nir_type(&p.ty) {
            entry_state.vals.insert(p.value, iv);
        }
    }

    let mut in_states: Vec<Option<AbstractState>> = vec![None; n_blocks];
    let mut out_states: Vec<Option<AbstractState>> = vec![None; n_blocks];
    let mut visit_counts = vec![0usize; n_blocks];
    let mut in_queue = vec![false; n_blocks];
    let mut queue = VecDeque::new();

    in_states[0] = Some(entry_state);
    queue.push_back(0usize);
    in_queue[0] = true;

    // Record `Cmp` definitions for edge-sensitive branch condition refinement.
    let mut cmp_defs: HashMap<ValueId, (CmpOp, NirOperand, NirOperand)> = HashMap::new();
    for block in &func.blocks {
        for inst in &block.insts {
            if let NirInst::Cmp { dst, op, lhs, rhs } = *inst {
                cmp_defs.insert(dst, (op, lhs, rhs));
            }
        }
    }

    const MAX_VISITS_BEFORE_TOP: usize = 8;

    while let Some(bb_idx) = queue.pop_front() {
        in_queue[bb_idx] = false;
        visit_counts[bb_idx] += 1;

        let Some(mut state) = in_states[bb_idx].clone() else {
            continue;
        };

        let block = &func.blocks[bb_idx];
        for inst in &block.insts {
            transfer_inst(inst, &mut state, func);
        }

        out_states[bb_idx] = Some(state.clone());

        // Propagate along outgoing CFG edges with branch refinement.
        let mut edges: Vec<(usize, AbstractState)> = Vec::new();
        match block.terminator {
            NirTerminator::Jump(t) => {
                edges.push((t.0 as usize, state));
            }
            NirTerminator::CondBranch {
                cond,
                then_bb,
                else_bb,
            } => {
                let mut then_st = state.clone();
                let mut else_st = state;
                refine_branch_states(cond, &cmp_defs, &mut then_st, &mut else_st, func);
                edges.push((then_bb.0 as usize, then_st));
                edges.push((else_bb.0 as usize, else_st));
            }
            NirTerminator::Return(_) | NirTerminator::Unreachable => {}
        }

        for (succ, edge_state) in edges {
            let widen = is_loop_header[succ] && visit_counts[succ] >= 2;
            let force_top = visit_counts[succ] >= MAX_VISITS_BEFORE_TOP;
            let changed = match &mut in_states[succ] {
                None => {
                    in_states[succ] = Some(edge_state);
                    true
                }
                Some(existing) => existing.merge_from(&edge_state, func, widen, force_top),
            };
            if changed && !in_queue[succ] {
                queue.push_back(succ);
                in_queue[succ] = true;
            }
        }
    }

    // Build summary ValueRangeMap using each value's post-guard defining-block state.
    let mut value_ranges = BTreeMap::new();
    let mut pow2_values = BTreeSet::new();
    for vid_idx in 0..func.value_types.len() {
        let vid = ValueId(vid_idx as u32);
        let dbb = def_bb[vid_idx];
        if let Some(st) = out_states.get(dbb).and_then(|s| s.as_ref()) {
            if let Some(&iv) = st.vals.get(&vid) {
                value_ranges.insert(vid, iv);
            }
            if st.pow2.contains(&vid) {
                pow2_values.insert(vid);
            }
        } else if let Some(iv) = Interval::for_nir_type(&func.value_types[vid_idx]) {
            value_ranges.insert(vid, iv);
        }
    }

    // Aggregate slot ranges across all reachable blocks.
    let mut slot_ranges: BTreeMap<SlotId, Interval> = BTreeMap::new();
    for st in out_states.iter().flatten() {
        for (&sid, &iv) in &st.slots {
            slot_ranges
                .entry(sid)
                .and_modify(|cur| *cur = cur.join(iv))
                .or_insert(iv);
        }
    }

    // Detect narrow-lane SIMD strip-mining plans on all `Reduce` loops.
    let narrow_simd_plans = detect_narrow_simd_plans(func, &out_states, &value_ranges);

    ValueRangeMap {
        value_ranges,
        slot_ranges,
        pow2_values,
        narrow_simd_plans,
    }
}

fn transfer_inst(inst: &NirInst, state: &mut AbstractState, func: &NirFunction) {
    let vtypes = &func.value_types;
    match *inst {
        NirInst::Copy { dst, src } => {
            if let Some(iv) = state.get_op(src, vtypes) {
                state.vals.insert(dst, iv);
            }
            if let NirOperand::Value(v) = src {
                if state.pow2.contains(&v) {
                    state.pow2.insert(dst);
                }
            } else if let NirOperand::Const(c) = src {
                if is_const_pow2(c) {
                    state.pow2.insert(dst);
                }
            }
        }
        NirInst::SlotLoad { dst, slot } => {
            let iv = state
                .slots
                .get(&slot)
                .copied()
                .or_else(|| Interval::for_nir_type(&vtypes[dst.0 as usize]));
            if let Some(iv) = iv {
                state.vals.insert(dst, iv);
            }
        }
        NirInst::SlotStore { slot, value } => {
            if let Some(iv) = state.get_op(value, vtypes) {
                state.slots.insert(slot, iv);
            } else if let Some(tb) = Interval::for_nir_type(&func.slots[slot.0 as usize].ty) {
                state.slots.insert(slot, tb);
            }
        }
        NirInst::Len { dst, .. } => {
            if let Some(tb) = Interval::for_nir_type(&vtypes[dst.0 as usize]) {
                state.vals.insert(dst, tb);
            }
        }
        NirInst::MulChecked { dst, lhs, rhs } => {
            let ty_b = Interval::for_nir_type(&vtypes[dst.0 as usize]);
            if let Some(tb) = ty_b {
                let iv = match (state.get_op(lhs, vtypes), state.get_op(rhs, vtypes)) {
                    (Some(a), Some(b)) => transfer_mul(a, b, tb),
                    _ => tb,
                };
                state.vals.insert(dst, iv);
            }
        }
        NirInst::BinOp { dst, op, lhs, rhs } => {
            let NirType::Scalar(st) = vtypes[dst.0 as usize] else {
                return;
            };
            let Some(tb) = Interval::for_scalar_type(st) else {
                return;
            };
            let iv = match (state.get_op(lhs, vtypes), state.get_op(rhs, vtypes)) {
                (Some(a), Some(b)) => transfer_binop(op, st, a, b, tb),
                _ => tb,
            };
            state.vals.insert(dst, iv);
        }
        NirInst::UnaryOp { dst, op, src } => {
            let NirType::Scalar(st) = vtypes[dst.0 as usize] else {
                return;
            };
            let Some(tb) = Interval::for_scalar_type(st) else {
                return;
            };
            let iv = match state.get_op(src, vtypes) {
                Some(a) => transfer_unary(op, st, a, tb),
                None => tb,
            };
            state.vals.insert(dst, iv);
        }
        NirInst::Clamp { dst, x, lo, hi } => {
            let NirType::Scalar(st) = vtypes[dst.0 as usize] else {
                return;
            };
            let Some(tb) = Interval::for_scalar_type(st) else {
                return;
            };
            let iv = match (
                state.get_op(x, vtypes),
                state.get_op(lo, vtypes),
                state.get_op(hi, vtypes),
            ) {
                (Some(xv), Some(lov), Some(hiv)) => {
                    if lov.max <= hiv.min {
                        let lo_bound = xv.min.max(lov.min).min(hiv.max);
                        let hi_bound = xv.max.min(hiv.max).max(lov.min);
                        Interval::new(lo_bound.min(hi_bound), lo_bound.max(hi_bound))
                            .intersect(tb)
                            .unwrap_or(tb)
                    } else {
                        let lo_bound = lov.min.min(hiv.min);
                        let hi_bound = lov.max.max(hiv.max);
                        Interval::new(lo_bound, hi_bound)
                            .intersect(tb)
                            .unwrap_or(tb)
                    }
                }
                _ => tb,
            };
            state.vals.insert(dst, iv);
        }
        NirInst::Cmp { dst, op, lhs, rhs } => {
            let iv = match (state.get_op(lhs, vtypes), state.get_op(rhs, vtypes)) {
                (Some(a), Some(b)) => transfer_cmp(op, a, b),
                _ => Interval::new(0, 1),
            };
            state.vals.insert(dst, iv);
        }
        NirInst::Select {
            dst,
            cond,
            on_true,
            on_false,
        } => {
            let Some(tb) = Interval::for_nir_type(&vtypes[dst.0 as usize]) else {
                return;
            };
            let iv = match (
                state.get_op(cond, vtypes),
                state.get_op(on_true, vtypes),
                state.get_op(on_false, vtypes),
            ) {
                (Some(c), Some(t), Some(f)) => {
                    if c == Interval::point(1) {
                        t
                    } else if c == Interval::point(0) {
                        f
                    } else {
                        t.join(f)
                    }
                }
                (_, Some(t), Some(f)) => t.join(f),
                _ => tb,
            };
            state.vals.insert(dst, iv.intersect(tb).unwrap_or(tb));
        }
        NirInst::Cast { dst, src } => {
            let NirType::Scalar(dst_s) = vtypes[dst.0 as usize] else {
                return;
            };
            let Some(tb) = Interval::for_scalar_type(dst_s) else {
                return;
            };
            let iv = match state.get_op(src, vtypes) {
                Some(a) if dst_s == ScalarType::Bool => {
                    if a == Interval::point(0) {
                        Interval::point(0)
                    } else if a.min > 0 || a.max < 0 {
                        Interval::point(1)
                    } else {
                        Interval::new(0, 1)
                    }
                }
                Some(a) if a.is_within(tb.min, tb.max) => a,
                _ => tb,
            };
            state.vals.insert(dst, iv);
        }
        NirInst::SliceLoad { dst, .. }
        | NirInst::ResUnwrapOk { dst, .. }
        | NirInst::ResUnwrapErr { dst, .. } => {
            if let Some(tb) = Interval::for_nir_type(&vtypes[dst.0 as usize]) {
                state.vals.insert(dst, tb);
            }
        }
        NirInst::ResIsOk { dst, .. } => {
            state.vals.insert(dst, Interval::new(0, 1));
        }
        NirInst::Call { dst: Some(dst), .. } => {
            if let Some(tb) = Interval::for_nir_type(&vtypes[dst.0 as usize]) {
                state.vals.insert(dst, tb);
            }
        }
        NirInst::GuardLe { lhs, rhs } => {
            // `lhs <= rhs` refines `lhs.max <= rhs.max` and `rhs.min >= lhs.min`
            if let (Some(a), Some(b)) = (state.get_op(lhs, vtypes), state.get_op(rhs, vtypes)) {
                if let NirOperand::Value(lv) = lhs {
                    if let Some(refined) = a.intersect(Interval::new(a.min, b.max)) {
                        state.vals.insert(lv, refined);
                    }
                }
                if let NirOperand::Value(rv) = rhs {
                    if let Some(refined) = b.intersect(Interval::new(a.min, b.max)) {
                        state.vals.insert(rv, refined);
                    }
                }
            }
        }
        NirInst::GuardPow2 { op } => {
            // Power of 2 is strictly >= 1.
            if let NirOperand::Value(v) = op {
                state.pow2.insert(v);
                if let Some(cur) = state.get_op(op, vtypes) {
                    if cur.max >= 1 {
                        state.vals.insert(v, Interval::new(cur.min.max(1), cur.max));
                    }
                }
            }
        }
        _ => {}
    }
}

fn refine_branch_states(
    cond: NirOperand,
    cmp_defs: &HashMap<ValueId, (CmpOp, NirOperand, NirOperand)>,
    then_st: &mut AbstractState,
    else_st: &mut AbstractState,
    func: &NirFunction,
) {
    let NirOperand::Value(cv) = cond else {
        return;
    };
    then_st.vals.insert(cv, Interval::point(1));
    else_st.vals.insert(cv, Interval::point(0));

    let Some(&(op, lhs, rhs)) = cmp_defs.get(&cv) else {
        return;
    };
    refine_cmp_edge(op, lhs, rhs, then_st, &func.value_types);
    let inv = match op {
        CmpOp::Eq => CmpOp::Ne,
        CmpOp::Ne => CmpOp::Eq,
        CmpOp::Lt => CmpOp::Ge,
        CmpOp::Le => CmpOp::Gt,
        CmpOp::Gt => CmpOp::Le,
        CmpOp::Ge => CmpOp::Lt,
    };
    refine_cmp_edge(inv, lhs, rhs, else_st, &func.value_types);
}

fn refine_cmp_edge(
    op: CmpOp,
    lhs: NirOperand,
    rhs: NirOperand,
    st: &mut AbstractState,
    vtypes: &[NirType],
) {
    let (Some(a), Some(b)) = (st.get_op(lhs, vtypes), st.get_op(rhs, vtypes)) else {
        return;
    };
    match op {
        CmpOp::Lt => {
            if let (NirOperand::Value(lv), Some(hi)) = (lhs, b.max.checked_sub(1)) {
                if a.min <= hi {
                    st.vals.insert(lv, Interval::new(a.min, a.max.min(hi)));
                }
            }
            if let (NirOperand::Value(rv), Some(lo)) = (rhs, a.min.checked_add(1)) {
                if lo <= b.max {
                    st.vals.insert(rv, Interval::new(b.min.max(lo), b.max));
                }
            }
        }
        CmpOp::Le => {
            if let NirOperand::Value(lv) = lhs {
                if a.min <= b.max {
                    st.vals.insert(lv, Interval::new(a.min, a.max.min(b.max)));
                }
            }
            if let NirOperand::Value(rv) = rhs {
                if a.min <= b.max {
                    st.vals.insert(rv, Interval::new(b.min.max(a.min), b.max));
                }
            }
        }
        CmpOp::Gt => refine_cmp_edge(CmpOp::Lt, rhs, lhs, st, vtypes),
        CmpOp::Ge => refine_cmp_edge(CmpOp::Le, rhs, lhs, st, vtypes),
        CmpOp::Eq => {
            if let Some(inter) = a.intersect(b) {
                if let NirOperand::Value(lv) = lhs {
                    st.vals.insert(lv, inter);
                }
                if let NirOperand::Value(rv) = rhs {
                    st.vals.insert(rv, inter);
                }
            }
        }
        CmpOp::Ne => {}
    }
}

fn transfer_binop(
    op: NirBinOp,
    st: ScalarType,
    a: Interval,
    b: Interval,
    tb: Interval,
) -> Interval {
    match op {
        NirBinOp::Add => {
            if let (Some(lo), Some(hi)) = (a.min.checked_add(b.min), a.max.checked_add(b.max)) {
                let iv = Interval::new(lo, hi);
                if iv.is_within(tb.min, tb.max) {
                    return iv;
                }
            }
            tb
        }
        NirBinOp::Sub => {
            if let (Some(lo), Some(hi)) = (a.min.checked_sub(b.max), a.max.checked_sub(b.min)) {
                let iv = Interval::new(lo, hi);
                if iv.is_within(tb.min, tb.max) {
                    return iv;
                }
            }
            tb
        }
        NirBinOp::Mul => transfer_mul(a, b, tb),
        NirBinOp::Div => {
            if b.min > 0 {
                let c1 = a.min / b.min;
                let c2 = a.min / b.max;
                let c3 = a.max / b.min;
                let c4 = a.max / b.max;
                let lo = c1.min(c2).min(c3).min(c4);
                let hi = c1.max(c2).max(c3).max(c4);
                let iv = Interval::new(lo, hi);
                if iv.is_within(tb.min, tb.max) {
                    return iv;
                }
            }
            tb
        }
        NirBinOp::Rem => {
            if a.min >= 0 && b.min > 0 {
                let hi = (b.max - 1).min(a.max);
                if hi >= 0 {
                    return Interval::new(0, hi).intersect(tb).unwrap_or(tb);
                }
            }
            tb
        }
        NirBinOp::Min => Interval::new(a.min.min(b.min), a.max.min(b.max)),
        NirBinOp::Max => Interval::new(a.min.max(b.min), a.max.max(b.max)),
        NirBinOp::And => {
            // Bitmask theorem:
            // - If both non-negative: `a & b in [0, min(a.max, b.max)]`.
            // - If one side is non-negative (e.g. `x & M` with `M >= 0`): sign bit is cleared,
            //   so `x & M in [0, M.max]` even when `x` may be negative!
            if a.min >= 0 && b.min >= 0 {
                Interval::new(0, a.max.min(b.max))
            } else if b.min >= 0 {
                Interval::new(0, b.max).intersect(tb).unwrap_or(tb)
            } else if a.min >= 0 {
                Interval::new(0, a.max).intersect(tb).unwrap_or(tb)
            } else {
                tb
            }
        }
        NirBinOp::Or => {
            if a.min >= 0 && b.min >= 0 {
                let hi = bit_cover_upper(a.max | b.max).min(tb.max);
                let lo = a.min.max(b.min);
                if lo <= hi {
                    return Interval::new(lo, hi);
                }
            }
            tb
        }
        NirBinOp::Xor => {
            if a.min >= 0 && b.min >= 0 {
                let hi = bit_cover_upper(a.max | b.max).min(tb.max);
                return Interval::new(0, hi);
            }
            tb
        }
        NirBinOp::Shl => {
            let width = scalar_int_bits(st).unwrap_or(64);
            if a.min >= 0 && b.min >= 0 && b.max < i128::from(width) {
                let lo = a.min.checked_shl(b.min as u32);
                let hi = a.max.checked_shl(b.max as u32);
                if let (Some(lo), Some(hi)) = (lo, hi) {
                    if lo <= hi && Interval::new(lo, hi).is_within(tb.min, tb.max) {
                        return Interval::new(lo, hi);
                    }
                }
            }
            tb
        }
        NirBinOp::Shr => {
            let width = scalar_int_bits(st).unwrap_or(64);
            if a.min >= 0 && b.min >= 0 && b.max < i128::from(width) {
                let lo = a.min >> (b.max as u32);
                let hi = a.max >> (b.min as u32);
                if lo <= hi {
                    return Interval::new(lo, hi).intersect(tb).unwrap_or(tb);
                }
            }
            tb
        }
        _ => tb,
    }
}

fn transfer_mul(a: Interval, b: Interval, tb: Interval) -> Interval {
    let corners = [
        a.min.checked_mul(b.min),
        a.min.checked_mul(b.max),
        a.max.checked_mul(b.min),
        a.max.checked_mul(b.max),
    ];
    let (Some(c0), Some(c1), Some(c2), Some(c3)) = (corners[0], corners[1], corners[2], corners[3])
    else {
        return tb;
    };
    let lo = c0.min(c1).min(c2).min(c3);
    let hi = c0.max(c1).max(c2).max(c3);
    let iv = Interval::new(lo, hi);
    if iv.is_within(tb.min, tb.max) {
        iv
    } else {
        tb
    }
}

fn transfer_unary(op: NirUnaryOp, st: ScalarType, a: Interval, tb: Interval) -> Interval {
    match op {
        NirUnaryOp::Not => {
            if st == ScalarType::Bool {
                Interval::new(1 - a.max.min(1), 1 - a.min.max(0))
            } else {
                tb
            }
        }
        NirUnaryOp::Neg => {
            if let (Some(lo), Some(hi)) = (a.max.checked_neg(), a.min.checked_neg()) {
                let iv = Interval::new(lo, hi);
                if iv.is_within(tb.min, tb.max) {
                    return iv;
                }
            }
            tb
        }
        NirUnaryOp::Abs => {
            if let (Some(abs_min), Some(abs_max)) = (a.min.checked_abs(), a.max.checked_abs()) {
                let max_abs = abs_min.max(abs_max);
                let min_abs = if a.contains(0) {
                    0
                } else {
                    abs_min.min(abs_max)
                };
                let iv = Interval::new(min_abs, max_abs);
                if iv.is_within(tb.min, tb.max) {
                    return iv;
                }
            }
            tb
        }
        NirUnaryOp::Popcnt => {
            let bits = i128::from(scalar_int_bits(st).unwrap_or(64));
            Interval::new(0, bits).intersect(tb).unwrap_or(tb)
        }
        _ => tb,
    }
}

fn transfer_cmp(op: CmpOp, a: Interval, b: Interval) -> Interval {
    let always_true = match op {
        CmpOp::Eq => a.min == a.max && a == b,
        CmpOp::Ne => a.max < b.min || b.max < a.min,
        CmpOp::Lt => a.max < b.min,
        CmpOp::Le => a.max <= b.min,
        CmpOp::Gt => a.min > b.max,
        CmpOp::Ge => a.min >= b.max,
    };
    if always_true {
        return Interval::point(1);
    }
    let always_false = match op {
        CmpOp::Eq => a.max < b.min || b.max < a.min,
        CmpOp::Ne => a.min == a.max && a == b,
        CmpOp::Lt => a.min >= b.max,
        CmpOp::Le => a.min > b.max,
        CmpOp::Gt => a.max <= b.min,
        CmpOp::Ge => a.max < b.min,
    };
    if always_false {
        return Interval::point(0);
    }
    Interval::new(0, 1)
}

fn bit_cover_upper(v: i128) -> i128 {
    if v <= 0 {
        return 0;
    }
    let u = v as u128;
    let bits = 128 - u.leading_zeros();
    if bits >= 127 {
        i128::MAX
    } else {
        ((1_u128 << bits) - 1) as i128
    }
}

fn scalar_int_bits(st: ScalarType) -> Option<u32> {
    Some(match st {
        ScalarType::Bool => 1,
        ScalarType::I8 | ScalarType::U8 => 8,
        ScalarType::I16 | ScalarType::U16 => 16,
        ScalarType::I32 | ScalarType::U32 => 32,
        ScalarType::I64 | ScalarType::U64 | ScalarType::Usize => 64,
        ScalarType::I128 | ScalarType::U128 => 128,
        ScalarType::F16 | ScalarType::BF16 | ScalarType::F32 | ScalarType::F64 => return None,
    })
}

fn is_const_pow2(c: NirConst) -> bool {
    Interval::from_const(c).is_some_and(|iv| iv.min >= 1 && (iv.min as u128).is_power_of_two())
}

// ---------------------------------------------------------------------------
// Narrow-Lane SIMD Strip-Mining Planner over `NirLoopKind::Reduce`
// ---------------------------------------------------------------------------

fn detect_narrow_simd_plans(
    func: &NirFunction,
    out_states: &[Option<AbstractState>],
    summary_ranges: &BTreeMap<ValueId, Interval>,
) -> Vec<NarrowSimdPlan> {
    let mut plans = Vec::new();

    for hint in &func.loop_hints {
        let NirLoopKind::Reduce {
            kind: ReduceKind::Add,
            acc_type,
        } = hint.kind
        else {
            continue;
        };

        // Narrow-lane strip-mining accelerates wider integer accumulators (32/64-bit).
        if !matches!(
            acc_type,
            ScalarType::U32
                | ScalarType::U64
                | ScalarType::Usize
                | ScalarType::I32
                | ScalarType::I64
        ) {
            continue;
        }

        let Some(yield_op) =
            find_reduce_yield_operand(func, hint.header, hint.latch, hint.exit, acc_type)
        else {
            continue;
        };

        let latch_state = out_states
            .get(hint.latch.0 as usize)
            .and_then(|s| s.as_ref());
        let yield_range = match yield_op {
            NirOperand::Const(c) => Interval::from_const(c),
            NirOperand::Value(v) => latch_state
                .and_then(|st| st.vals.get(&v).copied())
                .or_else(|| summary_ranges.get(&v).copied()),
        };

        let Some(yr) = yield_range else {
            continue;
        };

        // Yield must be non-negative and tightly bounded to fit in narrow unsigned lanes.
        if yr.min < 0 || yr.max <= 0 || yr.max > 255 {
            continue;
        }

        let (lane_type, simd_lanes_512, simd_lanes_256, max_strip_mine_blocks) = if yr.max <= 1 {
            // [0, 1] per iteration -> 64-wide u8 AVX-512 strip-mining (up to 255 steps before widening)
            (NarrowLaneType::U8, 64, 32, 255)
        } else {
            // [0, 255] per iteration -> 32-wide u16 AVX-512 strip-mining before widening
            let max_blocks = (usize::from(u16::MAX)) / (yr.max as usize);
            (NarrowLaneType::U16, 32, 16, max_blocks)
        };

        plans.push(NarrowSimdPlan {
            function: func.name.clone(),
            header: hint.header,
            latch: hint.latch,
            exit: hint.exit,
            acc_type,
            yield_range: yr,
            lane_type,
            simd_lanes_512,
            simd_lanes_256,
            max_strip_mine_blocks,
        });
    }

    plans
}

/// Identifies the per-iteration yield operand added into the reduction accumulator in `latch`.
fn find_reduce_yield_operand(
    func: &NirFunction,
    header: BlockId,
    latch: BlockId,
    exit: BlockId,
    acc_type: ScalarType,
) -> Option<NirOperand> {
    let header_bb = func.blocks.get(header.0 as usize)?;
    let latch_bb = func.blocks.get(latch.0 as usize)?;
    let exit_bb = func.blocks.get(exit.0 as usize)?;

    // Induction variable slot is loaded in header; accumulator slot is loaded in exit.
    let mut header_slots: HashSet<SlotId> = HashSet::new();
    for inst in &header_bb.insts {
        if let NirInst::SlotLoad { slot, .. } = *inst {
            header_slots.insert(slot);
        }
    }

    let mut candidate_acc_slots: Vec<SlotId> = Vec::new();
    for inst in &exit_bb.insts {
        if let NirInst::SlotLoad { slot, .. } = *inst {
            if func.slots[slot.0 as usize].ty == NirType::Scalar(acc_type)
                && !header_slots.contains(&slot)
            {
                candidate_acc_slots.push(slot);
            }
        }
    }

    // Map ValueIds loaded from candidate accumulator slots inside `latch`.
    let mut slot_loads_in_latch: HashMap<ValueId, SlotId> = HashMap::new();
    let mut add_defs_in_latch: HashMap<ValueId, (NirOperand, NirOperand)> = HashMap::new();
    let mut stored_to_slot: Vec<(SlotId, NirOperand)> = Vec::new();

    for inst in &latch_bb.insts {
        match *inst {
            NirInst::SlotLoad { dst, slot } => {
                slot_loads_in_latch.insert(dst, slot);
            }
            NirInst::BinOp {
                dst,
                op: NirBinOp::Add,
                lhs,
                rhs,
            } => {
                add_defs_in_latch.insert(dst, (lhs, rhs));
            }
            NirInst::SlotStore { slot, value } => {
                stored_to_slot.push((slot, value));
            }
            _ => {}
        }
    }

    for (slot, val) in stored_to_slot {
        let is_acc = if !candidate_acc_slots.is_empty() {
            candidate_acc_slots.contains(&slot)
        } else {
            func.slots[slot.0 as usize].ty == NirType::Scalar(acc_type)
                && !header_slots.contains(&slot)
        };
        if !is_acc {
            continue;
        }
        let NirOperand::Value(next_acc) = val else {
            continue;
        };
        let Some(&(lhs, rhs)) = add_defs_in_latch.get(&next_acc) else {
            continue;
        };
        let lhs_is_acc =
            matches!(lhs, NirOperand::Value(v) if slot_loads_in_latch.get(&v) == Some(&slot));
        let rhs_is_acc =
            matches!(rhs, NirOperand::Value(v) if slot_loads_in_latch.get(&v) == Some(&slot));
        if lhs_is_acc {
            return Some(rhs);
        }
        if rhs_is_acc {
            return Some(lhs);
        }
    }

    None
}
