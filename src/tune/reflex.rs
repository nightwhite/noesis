//! Inline `@Q8` & `@Q4` Reflex Cell Parameterization, Straight-Through Estimator
//! (STE), Re-Quantization, and Lossless `.noe` / `.noeb` v2 Emission.
//!
//! Bridges continuous shadow-weight optimization (AutoDiff / CMA-ES) and Noesis's
//! ultra-compact inline quantized parameter tables (`ReflexCell` `@Q8` and
//! 4-bit nibble-packed `Q4ReflexCell` `@Q4`).

use std::collections::{HashMap, HashSet, VecDeque};

use crate::base85;
use crate::ir::{sanitize_f64, BinaryOp, Expr, Module, ReflexCell, UnaryOp};
use crate::nir::codec::encode_noeb_v2;
use crate::nir::ir::{
    BlockId, NirBinOp, NirConst, NirDialect, NirFunction, NirInst, NirLoopHint, NirLoopKind,
    NirModule, NirOperand, NirTerminator, NirUnaryOp, SlotId, ValueId,
};
use crate::parser::emit_noe;
use crate::sys::ast::CmpOp;
use crate::tune::dual::Dual64;

/// Quantization regime used for inline Reflex Cells during optimization & commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantMode {
    /// Optimize full-precision `f64` shadow weights, then commit optimal affine `@Q8` (`0..=255`).
    #[default]
    ShadowQ8,
    /// Quantization-Aware Training using Straight-Through Estimator over `@Q8` (`0..=255`).
    SteQ8,
    /// Optimize full-precision `f64` shadow weights, then commit optimal affine `@Q4` (`0..=15`).
    ShadowQ4,
    /// Quantization-Aware Training using Straight-Through Estimator over `@Q4` (`0..=15`).
    SteQ4,
}

impl QuantMode {
    /// Returns `true` if Straight-Through Estimator fake-quantization is enabled during forward eval.
    #[inline]
    pub const fn is_ste(self) -> bool {
        matches!(self, Self::SteQ8 | Self::SteQ4)
    }

    /// Returns `true` if the commit target uses 4-bit (`@Q4`) quantization levels.
    #[inline]
    pub const fn is_q4(self) -> bool {
        matches!(self, Self::ShadowQ4 | Self::SteQ4)
    }

    /// Maximum integer quantization code (`255` for `@Q8`, `15` for `@Q4`).
    #[inline]
    pub const fn qmax(self) -> u8 {
        if self.is_q4() {
            15
        } else {
            255
        }
    }
}

/// Computes optimal affine `(scale, bias)` mapping `q in 0..=qmax` to `[w_min, w_max]`
/// under Noesis's dequantization law `w = (q + bias) * scale`.
pub fn compute_affine_params(weights: &[f64], qmax: u8) -> (f64, f64) {
    if weights.is_empty() || qmax == 0 {
        return (1.0, 0.0);
    }
    let mut w_min = f64::INFINITY;
    let mut w_max = f64::NEG_INFINITY;
    for &raw in weights {
        let w = sanitize_f64(raw);
        if w < w_min {
            w_min = w;
        }
        if w > w_max {
            w_max = w;
        }
    }
    let span = w_max - w_min;
    if span.abs() <= 1e-15 {
        if w_min == 0.0 {
            (1.0, 0.0)
        } else {
            (w_min.abs(), w_min.signum())
        }
    } else {
        let scale = sanitize_f64(span / f64::from(qmax));
        let bias = sanitize_f64(w_min / scale);
        (scale, bias)
    }
}

/// Dequantizes every element of an inline `@Q8` [`ReflexCell`] to `f64` shadow weights.
pub fn dequantize_q8_cell(cell: &ReflexCell) -> Vec<f64> {
    cell.weights
        .iter()
        .map(|&q| sanitize_f64((f64::from(q) + cell.bias) * cell.scale))
        .collect()
}

/// Quantizes continuous `f64` weights into optimal affine `@Q8` (`Vec<u8>`, `scale`, `bias`),
/// minimizing worst-case uniform quantization error (`<= span / 510`).
pub fn quantize_q8_weights(weights: &[f64]) -> (Vec<u8>, f64, f64) {
    if weights.is_empty() {
        return (Vec::new(), 1.0, 0.0);
    }
    let (scale, bias) = compute_affine_params(weights, 255);
    let q_weights: Vec<u8> = weights
        .iter()
        .map(|&raw| {
            let w = sanitize_f64(raw);
            if scale == 0.0 {
                0
            } else {
                ((w / scale) - bias).round().clamp(0.0, 255.0) as u8
            }
        })
        .collect();
    (q_weights, scale, bias)
}

/// Quantizes continuous `f64` weights into signed `i8` (`-128..=127`) with optimal affine
/// `(scale, signed_bias)` such that `(q_i8 as f64 + signed_bias) * scale == (q_u8 + bias) * scale`.
pub fn quantize_q8_signed(weights: &[f64]) -> (Vec<i8>, f64, f64) {
    let (u8_weights, scale, bias) = quantize_q8_weights(weights);
    let i8_weights = u8_weights
        .into_iter()
        .map(|q| (i16::from(q) - 128) as i8)
        .collect();
    (i8_weights, scale, sanitize_f64(bias + 128.0))
}

/// Converts a signed `i8` weight table + `(scale, signed_bias)` into Noesis's native
/// `u8`-backed [`ReflexCell`], preserving exact dequantized values.
pub fn reflex_cell_from_signed(
    id: u16,
    rows: u16,
    cols: u16,
    weights: &[i8],
    scale: f64,
    signed_bias: f64,
) -> Result<ReflexCell, String> {
    let expected = usize::from(rows) * usize::from(cols);
    if rows == 0 || cols == 0 {
        return Err(format!("reflex cell ~{id} dimensions must be non-zero"));
    }
    if weights.len() != expected {
        return Err(format!(
            "reflex cell ~{id} expects {expected} weights ({rows}x{cols}), got {}",
            weights.len()
        ));
    }
    let u8_weights = weights
        .iter()
        .map(|&q| (i16::from(q) + 128) as u8)
        .collect();
    Ok(ReflexCell {
        id,
        rows,
        cols,
        scale: sanitize_f64(scale),
        bias: sanitize_f64(signed_bias - 128.0),
        weights: u8_weights,
    })
}

/// Quantizes continuous `f64` shadow weights into an inline `@Q8` [`ReflexCell`].
pub fn quantize_q8_cell(
    id: u16,
    rows: u16,
    cols: u16,
    weights: &[f64],
) -> Result<ReflexCell, String> {
    let expected = usize::from(rows) * usize::from(cols);
    if rows == 0 || cols == 0 {
        return Err(format!("reflex cell ~{id} dimensions must be non-zero"));
    }
    if weights.len() != expected {
        return Err(format!(
            "reflex cell ~{id} expects {expected} weights ({rows}x{cols}), got {}",
            weights.len()
        ));
    }
    let (q_weights, scale, bias) = quantize_q8_weights(weights);
    Ok(ReflexCell {
        id,
        rows,
        cols,
        scale,
        bias,
        weights: q_weights,
    })
}

/// Re-quantizes an existing [`ReflexCell`] from updated continuous shadow weights under `mode`.
pub fn requantize_cell(
    cell: &ReflexCell,
    shadow_weights: &[f64],
    mode: QuantMode,
) -> Result<ReflexCell, String> {
    if mode.is_q4() {
        let q4 = Q4ReflexCell::from_f64(cell.id, cell.rows, cell.cols, shadow_weights)?;
        Ok(q4.to_q8_cell())
    } else {
        quantize_q8_cell(cell.id, cell.rows, cell.cols, shadow_weights)
    }
}

/// 4-bit nibble-packed quantized Reflex Cell (`@Q4`).
///
/// Stores two 4-bit quantized weights (`0..=15`) per byte:
/// - even index `2k` in low nibble (`byte & 0x0F`)
/// - odd index `2k + 1` in high nibble (`(byte >> 4) & 0x0F`)
///
/// Dequantization follows the exact Noesis affine law `w = (q4 + bias) * scale`,
/// cutting inline weight byte footprint in half compared to `@Q8`.
#[derive(Debug, Clone, PartialEq)]
pub struct Q4ReflexCell {
    pub id: u16,
    pub rows: u16,
    pub cols: u16,
    pub scale: f64,
    pub bias: f64,
    pub packed_weights: Vec<u8>,
}

impl Q4ReflexCell {
    /// Quantizes a continuous `f64` weight matrix (`rows * cols`) into a nibble-packed `@Q4` cell.
    pub fn from_f64(id: u16, rows: u16, cols: u16, weights: &[f64]) -> Result<Self, String> {
        let expected = usize::from(rows) * usize::from(cols);
        if rows == 0 || cols == 0 {
            return Err(format!("@Q4 reflex cell ~{id} dimensions must be non-zero"));
        }
        if weights.len() != expected {
            return Err(format!(
                "@Q4 reflex cell ~{id} expects {expected} weights ({rows}x{cols}), got {}",
                weights.len()
            ));
        }
        let (scale, bias) = compute_affine_params(weights, 15);
        let packed_len = expected.div_ceil(2);
        let mut packed_weights = vec![0u8; packed_len];
        for (idx, &raw) in weights.iter().enumerate() {
            let w = sanitize_f64(raw);
            let q4 = if scale == 0.0 {
                0u8
            } else {
                ((w / scale) - bias).round().clamp(0.0, 15.0) as u8
            };
            if idx % 2 == 0 {
                packed_weights[idx / 2] |= q4 & 0x0F;
            } else {
                packed_weights[idx / 2] |= (q4 & 0x0F) << 4;
            }
        }
        Ok(Self {
            id,
            rows,
            cols,
            scale,
            bias,
            packed_weights,
        })
    }

    /// Re-quantizes an existing `@Q8` [`ReflexCell`] down to 4-bit nibble-packed `@Q4`.
    pub fn from_q8(cell: &ReflexCell) -> Self {
        let f64_weights = dequantize_q8_cell(cell);
        Self::from_f64(cell.id, cell.rows, cell.cols, &f64_weights)
            .expect("valid ReflexCell always converts to Q4ReflexCell")
    }

    /// Total logical element count (`rows * cols`).
    #[inline]
    pub fn expected_len(&self) -> usize {
        usize::from(self.rows) * usize::from(self.cols)
    }

    /// Exact packed byte count (`ceil(rows * cols / 2)` — 2x smaller than `@Q8` for even sizes).
    #[inline]
    pub fn packed_byte_len(&self) -> usize {
        self.packed_weights.len()
    }

    /// Extracts the 4-bit quantized code (`0..=15`) at flat element index `idx`.
    #[inline]
    pub fn get_nibble(&self, idx: usize) -> u8 {
        let byte = self.packed_weights[idx / 2];
        if idx % 2 == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        }
    }

    /// Dequantizes all `rows * cols` elements into continuous `f64` values.
    pub fn to_f64(&self) -> Vec<f64> {
        let n = self.expected_len();
        (0..n)
            .map(|idx| sanitize_f64((f64::from(self.get_nibble(idx)) + self.bias) * self.scale))
            .collect()
    }

    /// Dequantizes row `row_idx` (wrapped modulo `rows`) into a `Vec<f64>` of length `cols`.
    pub fn decode_row(&self, row_idx: usize) -> Vec<f64> {
        if self.rows == 0 || self.cols == 0 {
            return Vec::new();
        }
        let r = row_idx % usize::from(self.rows);
        let cols = usize::from(self.cols);
        let start = r * cols;
        (start..start + cols)
            .map(|idx| sanitize_f64((f64::from(self.get_nibble(idx)) + self.bias) * self.scale))
            .collect()
    }

    /// Multiplies this `(rows x cols)` `@Q4` matrix by input vector `x`.
    pub fn mat_vec(&self, x: &[f64]) -> Vec<f64> {
        let rows = usize::from(self.rows);
        let cols = usize::from(self.cols);
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let start = r * cols;
            let mut acc = 0.0;
            for (c, &xv) in x.iter().take(cols).enumerate() {
                let w = (f64::from(self.get_nibble(start + c)) + self.bias) * self.scale;
                acc += w * xv;
            }
            out.push(sanitize_f64(acc));
        }
        out
    }

    /// Losslessly unpacks this `@Q4` cell into a runtime-compatible [`ReflexCell`]
    /// whose bytes hold exact `0..=15` codes and identical `(scale, bias)`, so `NirInterp`
    /// and `JitModule` execute bit-identical `@Q4` weights with zero extra rounding.
    pub fn to_q8_cell(&self) -> ReflexCell {
        let n = self.expected_len();
        let weights = (0..n).map(|idx| self.get_nibble(idx)).collect();
        ReflexCell {
            id: self.id,
            rows: self.rows,
            cols: self.cols,
            scale: self.scale,
            bias: self.bias,
            weights,
        }
    }

    /// Encodes the nibble-packed payload as compact RFC-1924 Base85 ASCII.
    pub fn encode_base85(&self) -> String {
        base85::encode(&self.packed_weights)
    }

    /// Decodes a Base85-encoded nibble-packed payload into a validated [`Q4ReflexCell`].
    pub fn decode_base85(
        id: u16,
        rows: u16,
        cols: u16,
        scale: f64,
        bias: f64,
        payload: &str,
    ) -> Result<Self, String> {
        if rows == 0 || cols == 0 {
            return Err(format!("@Q4 reflex cell ~{id} dimensions must be non-zero"));
        }
        let packed_weights = base85::decode(payload).map_err(|e| e.to_string())?;
        let expected_bytes = (usize::from(rows) * usize::from(cols)).div_ceil(2);
        if packed_weights.len() != expected_bytes {
            return Err(format!(
                "@Q4 reflex cell ~{id} ({rows}x{cols}) expects {expected_bytes} packed bytes, decoded {}",
                packed_weights.len()
            ));
        }
        Ok(Self {
            id,
            rows,
            cols,
            scale: sanitize_f64(scale),
            bias: sanitize_f64(bias),
            packed_weights,
        })
    }
}

/// Straight-Through Estimator (STE) fake-quantization for a single [`Dual64`] shadow weight.
///
/// - Primal value is snapped to the discrete affine grid `(round(w/scale - bias).clamp(0, qmax) + bias) * scale`.
/// - Tangent passes straight through (`w.dot`) within the representable grid range `[w_min, w_max]`,
///   and clips to `0.0` strictly outside the grid bounds.
#[inline]
pub fn ste_quantize_scalar(w: Dual64, scale: f64, bias: f64, qmax: u8) -> Dual64 {
    if scale == 0.0 || !scale.is_finite() {
        return Dual64::new(0.0, 0.0);
    }
    let qmax_f = f64::from(qmax);
    let q_unclamped = (w.val / scale) - bias;
    let q = q_unclamped.round().clamp(0.0, qmax_f);
    let val = sanitize_f64((q + bias) * scale);
    let lo = bias * scale;
    let hi = (qmax_f + bias) * scale;
    let (min_b, max_b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    let dot = if w.val >= min_b - 1e-12 && w.val <= max_b + 1e-12 {
        w.dot
    } else {
        0.0
    };
    Dual64::new(val, dot)
}

/// Applies dynamic affine Straight-Through Estimator fake-quantization across an entire
/// shadow weight slice of [`Dual64`] values (computing optimal `(scale, bias)` from the slice).
pub fn ste_fake_quantize_slice(shadow: &[Dual64], qmax: u8) -> Vec<Dual64> {
    if shadow.is_empty() {
        return Vec::new();
    }
    let primals: Vec<f64> = shadow.iter().map(|d| d.val).collect();
    let (scale, bias) = compute_affine_params(&primals, qmax);
    shadow
        .iter()
        .map(|&d| ste_quantize_scalar(d, scale, bias, qmax))
        .collect()
}

/// Applies primal-only dynamic affine fake-quantization to an `f64` shadow weight slice
/// (used with multi-tangent forward-mode STE where primal values snap to the grid while
/// parameter tangents remain identity `1.0`).
pub fn ste_fake_quantize_f64(shadow: &[f64], qmax: u8) -> Vec<f64> {
    if shadow.is_empty() {
        return Vec::new();
    }
    let (scale, bias) = compute_affine_params(shadow, qmax);
    let qmax_f = f64::from(qmax);
    shadow
        .iter()
        .map(|&raw| {
            let w = sanitize_f64(raw);
            if scale == 0.0 {
                0.0
            } else {
                let q = ((w / scale) - bias).round().clamp(0.0, qmax_f);
                sanitize_f64((q + bias) * scale)
            }
        })
        .collect()
}

/// Encodes any tuned [`NirModule`] (`!N1` or `!N2`) into a lossless, BLAKE3-verified
/// `.noeb` v2 (`NOE\x02`) binary capsule.
pub fn emit_tuned_noeb_v2(module: &NirModule) -> Vec<u8> {
    encode_noeb_v2(module)
}

/// Emits a tuned `!N1`-dialect [`NirModule`] back into canonical `.noe` ASCII source text
/// with updated `@Q8` Base85 payloads and updated scalar constants.
pub fn emit_tuned_n1_noe(module: &NirModule) -> Result<String, String> {
    let n1_mod = lift_nir_to_n1(module)?;
    Ok(emit_noe(&n1_mod))
}

/// Lifts a `!N1`-dialect [`NirModule`] (produced by [`crate::nir::lower_n1_module`])
/// back into a canonical [`crate::ir::Module`] suitable for [`crate::parser::emit_noe`].
pub fn lift_nir_to_n1(module: &NirModule) -> Result<Module, String> {
    if module.dialect != NirDialect::ReflexN1 {
        return Err(format!(
            "cannot emit !N1 .noe text from `{}` module (use emit_tuned_noeb_v2 for !N2 modules)",
            module.dialect.name()
        ));
    }
    let func = module
        .entry_function()
        .ok_or_else(|| "module has no entry function".to_string())?;
    let mut lifter = N1Lifter::new(func);
    let output = lifter.lift()?;
    Ok(Module {
        in_arity: func.params.len() as u16,
        cells: module.cells.clone(),
        bindings: lifter.bindings,
        output,
    })
}

struct N1Lifter<'a> {
    func: &'a NirFunction,
    in_arity: u16,
    bindings: Vec<Expr>,
    val_exprs: Vec<Option<Expr>>,
    use_counts: Vec<usize>,
    used_outside_def_block: Vec<bool>,
    select_conds: HashMap<ValueId, Expr>,
    slot_values: HashMap<SlotId, Expr>,
    seq_buf_pushed: HashMap<SlotId, Expr>,
    loop_hints_by_header: HashMap<BlockId, NirLoopHint>,
    back_edges: HashSet<(BlockId, BlockId)>,
}

enum LiftOutcome {
    Stopped(BlockId),
    Returned(Expr),
}

impl<'a> N1Lifter<'a> {
    fn new(func: &'a NirFunction) -> Self {
        let n_vals = func.value_types.len();
        let in_arity = func.params.len() as u16;
        let mut val_exprs = vec![None; n_vals];
        let mut def_block = vec![None; n_vals];
        for (idx, p) in func.params.iter().enumerate() {
            val_exprs[p.value.0 as usize] = Some(Expr::Reg(idx as u16));
            def_block[p.value.0 as usize] = Some(BlockId(0));
        }

        // First pass: record definition block for every SSA value
        for block in &func.blocks {
            for inst in &block.insts {
                for dst in inst.defined_values() {
                    def_block[dst.0 as usize] = Some(block.id);
                }
            }
        }

        // Second pass: count uses and cross-block uses
        let mut use_counts = vec![0usize; n_vals];
        let mut used_outside_def_block = vec![false; n_vals];
        let mut record_op = |op: &NirOperand, cur_bb: BlockId| {
            if let NirOperand::Value(v) = op {
                let idx = v.0 as usize;
                use_counts[idx] += 1;
                if def_block[idx] != Some(cur_bb) {
                    used_outside_def_block[idx] = true;
                }
            }
        };
        for block in &func.blocks {
            for inst in &block.insts {
                match inst {
                    NirInst::Copy { src, .. }
                    | NirInst::UnaryOp { src, .. }
                    | NirInst::Cast { src, .. } => record_op(src, block.id),
                    NirInst::SlotStore { value, .. } => record_op(value, block.id),
                    NirInst::BinOp { lhs, rhs, .. } | NirInst::Cmp { lhs, rhs, .. } => {
                        record_op(lhs, block.id);
                        record_op(rhs, block.id);
                    }
                    NirInst::Clamp { x, lo, hi, .. } => {
                        record_op(x, block.id);
                        record_op(lo, block.id);
                        record_op(hi, block.id);
                    }
                    NirInst::Select {
                        cond,
                        on_true,
                        on_false,
                        ..
                    } => {
                        record_op(cond, block.id);
                        record_op(on_true, block.id);
                        record_op(on_false, block.id);
                    }
                    NirInst::CellLookup { row_index, .. } => record_op(row_index, block.id),
                    NirInst::CellMatVec { vector, .. } => record_op(vector, block.id),
                    NirInst::VecPack { items, .. } => {
                        for item in items {
                            record_op(item, block.id);
                        }
                    }
                    NirInst::SeqBufPush { elem, .. } => record_op(elem, block.id),
                    _ => {}
                }
            }
            match &block.terminator {
                NirTerminator::CondBranch { cond, .. } => record_op(cond, block.id),
                NirTerminator::Return(Some(op)) => record_op(op, block.id),
                _ => {}
            }
        }

        let mut loop_hints_by_header = HashMap::new();
        let mut back_edges = HashSet::new();
        for &hint in &func.loop_hints {
            loop_hints_by_header.insert(hint.header, hint);
            back_edges.insert((hint.latch, hint.header));
        }

        Self {
            func,
            in_arity,
            bindings: Vec::new(),
            val_exprs,
            use_counts,
            used_outside_def_block,
            select_conds: HashMap::new(),
            slot_values: HashMap::new(),
            seq_buf_pushed: HashMap::new(),
            loop_hints_by_header,
            back_edges,
        }
    }

    fn lift(&mut self) -> Result<Expr, String> {
        match self.lift_region(BlockId(0), None, 0, None)? {
            LiftOutcome::Returned(expr) => Ok(expr),
            LiftOutcome::Stopped(bb) => Err(format!(
                "!N1 lifter stopped unexpectedly at bb{} without reaching Return",
                bb.0
            )),
        }
    }

    fn lift_operand(&self, op: NirOperand) -> Result<Expr, String> {
        match op {
            NirOperand::Const(NirConst::F64(v)) => Ok(Expr::Const(v)),
            NirOperand::Const(NirConst::F32(v)) => Ok(Expr::Const(f64::from(v))),
            NirOperand::Value(v) => self.val_exprs[v.0 as usize]
                .clone()
                .ok_or_else(|| format!("!N1 lifter missing expression for %v{}", v.0)),
            other => Err(format!(
                "!N1 lifter encountered unsupported operand `{}`",
                other.format_short()
            )),
        }
    }

    fn bind_or_store(&mut self, dst: ValueId, expr: Expr, loop_depth: u8, in_branch: bool) {
        let idx = dst.0 as usize;
        let is_trivial = matches!(expr, Expr::Const(_) | Expr::Reg(_) | Expr::LoopVar(_));
        if loop_depth == 0
            && !in_branch
            && !is_trivial
            && (self.use_counts[idx] > 1 || self.used_outside_def_block[idx])
        {
            let reg_id = self.in_arity + self.bindings.len() as u16;
            self.bindings.push(expr);
            self.val_exprs[idx] = Some(Expr::Reg(reg_id));
        } else {
            self.val_exprs[idx] = Some(expr);
        }
    }

    fn reachable_forward(&self, start: BlockId) -> HashSet<BlockId> {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);
        while let Some(bb) = queue.pop_front() {
            let block = &self.func.blocks[bb.0 as usize];
            let succs: Vec<BlockId> = match block.terminator {
                NirTerminator::Jump(t) => vec![t],
                NirTerminator::CondBranch {
                    then_bb, else_bb, ..
                } => vec![then_bb, else_bb],
                NirTerminator::Return(_) | NirTerminator::Unreachable => Vec::new(),
            };
            for s in succs {
                if self.back_edges.contains(&(bb, s)) {
                    continue;
                }
                if visited.insert(s) {
                    queue.push_back(s);
                }
            }
        }
        visited
    }

    fn find_select_merge(&self, then_bb: BlockId, else_bb: BlockId) -> Result<BlockId, String> {
        let from_else = self.reachable_forward(else_bb);
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        visited.insert(then_bb);
        queue.push_back(then_bb);
        while let Some(bb) = queue.pop_front() {
            if from_else.contains(&bb) {
                return Ok(bb);
            }
            let block = &self.func.blocks[bb.0 as usize];
            let succs: Vec<BlockId> = match block.terminator {
                NirTerminator::Jump(t) => vec![t],
                NirTerminator::CondBranch {
                    then_bb: t,
                    else_bb: e,
                    ..
                } => vec![t, e],
                NirTerminator::Return(_) | NirTerminator::Unreachable => Vec::new(),
            };
            for s in succs {
                if self.back_edges.contains(&(bb, s)) {
                    continue;
                }
                if visited.insert(s) {
                    queue.push_back(s);
                }
            }
        }
        Err(format!(
            "!N1 lifter could not find merge block for CondBranch(bb{}, bb{})",
            then_bb.0, else_bb.0
        ))
    }

    fn lift_region(
        &mut self,
        start_bb: BlockId,
        stop_bb: Option<BlockId>,
        loop_depth: u8,
        active_loop_iv: Option<ValueId>,
    ) -> Result<LiftOutcome, String> {
        let in_branch = stop_bb.is_some();
        let mut cur_bb = start_bb;
        loop {
            if Some(cur_bb) == stop_bb {
                return Ok(LiftOutcome::Stopped(cur_bb));
            }
            let block = &self.func.blocks[cur_bb.0 as usize];
            for inst in &block.insts {
                match inst {
                    NirInst::Copy { dst, src } => {
                        let e = self.lift_operand(*src)?;
                        self.bind_or_store(*dst, e, loop_depth, in_branch);
                    }
                    NirInst::UnaryOp { dst, op, src } => {
                        let a = self.lift_operand(*src)?;
                        let n1_op = nir_to_n1_unary(*op)?;
                        self.bind_or_store(
                            *dst,
                            Expr::Unary(n1_op, Box::new(a)),
                            loop_depth,
                            in_branch,
                        );
                    }
                    NirInst::BinOp { dst, op, lhs, rhs } => {
                        // Skip usize loop induction increment (`iv_next = iv_val + 1`)
                        if matches!(
                            self.func.value_types[dst.0 as usize],
                            crate::nir::ir::NirType::Scalar(crate::sys::ast::ScalarType::Usize)
                        ) {
                            continue;
                        }
                        let a = self.lift_operand(*lhs)?;
                        let b = self.lift_operand(*rhs)?;
                        let n1_op = nir_to_n1_binary(*op)?;
                        self.bind_or_store(
                            *dst,
                            Expr::Binary(n1_op, Box::new(a), Box::new(b)),
                            loop_depth,
                            in_branch,
                        );
                    }
                    NirInst::Clamp { dst, x, lo, hi } => {
                        let xe = self.lift_operand(*x)?;
                        let loe = self.lift_operand(*lo)?;
                        let hie = self.lift_operand(*hi)?;
                        self.bind_or_store(
                            *dst,
                            Expr::Clamp(Box::new(xe), Box::new(loe), Box::new(hie)),
                            loop_depth,
                            in_branch,
                        );
                    }
                    NirInst::Cmp { dst, op, lhs, rhs } => {
                        if *op == CmpOp::Gt && *rhs == NirOperand::Const(NirConst::F64(0.0)) {
                            let cond_e = self.lift_operand(*lhs)?;
                            self.select_conds.insert(*dst, cond_e);
                        }
                    }
                    NirInst::Cast { dst, src } => {
                        if let (Some(iv_id), NirOperand::Value(src_id)) = (active_loop_iv, src) {
                            if *src_id == iv_id {
                                self.val_exprs[dst.0 as usize] =
                                    Some(Expr::LoopVar(loop_depth.saturating_sub(1)));
                                continue;
                            }
                        }
                        let e = self.lift_operand(*src)?;
                        self.bind_or_store(*dst, e, loop_depth, in_branch);
                    }
                    NirInst::CellLookup {
                        dst,
                        cell_id,
                        row_index,
                    } => {
                        let idx = self.lift_operand(*row_index)?;
                        self.bind_or_store(
                            *dst,
                            Expr::Lookup {
                                cell_id: *cell_id,
                                index: Box::new(idx),
                            },
                            loop_depth,
                            in_branch,
                        );
                    }
                    NirInst::CellMatVec {
                        dst,
                        cell_id,
                        vector,
                    } => {
                        let v = self.lift_operand(*vector)?;
                        self.bind_or_store(
                            *dst,
                            Expr::MatVec {
                                cell_id: *cell_id,
                                vector: Box::new(v),
                            },
                            loop_depth,
                            in_branch,
                        );
                    }
                    NirInst::VecPack { dst, items } => {
                        let mut es = Vec::with_capacity(items.len());
                        for item in items {
                            es.push(self.lift_operand(*item)?);
                        }
                        self.bind_or_store(*dst, Expr::VecPack(es), loop_depth, in_branch);
                    }
                    NirInst::SlotStore { slot, value } => {
                        // Ignore loop counter initialization/step stores (`usize` slots)
                        if matches!(
                            self.func.slots[slot.0 as usize].ty,
                            crate::nir::ir::NirType::Scalar(crate::sys::ast::ScalarType::Usize)
                        ) {
                            continue;
                        }
                        let e = self.lift_operand(*value)?;
                        self.slot_values.insert(*slot, e);
                    }
                    NirInst::SlotLoad { dst, slot } => {
                        if let Some(e) = self.slot_values.get(slot).cloned() {
                            self.bind_or_store(*dst, e, loop_depth, in_branch);
                        }
                    }
                    NirInst::SeqBufNew { .. } => {}
                    NirInst::SeqBufPush { slot, elem } => {
                        let e = self.lift_operand(*elem)?;
                        self.seq_buf_pushed.insert(*slot, e);
                    }
                    NirInst::SeqBufFinish { dst, slot } => {
                        if let Some(e) = self.slot_values.get(slot).cloned() {
                            self.bind_or_store(*dst, e, loop_depth, in_branch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "!N1 lifter encountered unsupported NIR instruction `{other:?}`"
                        ));
                    }
                }
            }

            match block.terminator {
                NirTerminator::Jump(target) => {
                    if Some(target) == stop_bb {
                        return Ok(LiftOutcome::Stopped(target));
                    }
                    if let Some(&hint) = self.loop_hints_by_header.get(&target) {
                        let NirLoopKind::ReflexGenerate { count } = hint.kind else {
                            return Err(format!(
                                "!N1 lifter encountered non-ReflexGenerate loop hint at bb{}",
                                target.0
                            ));
                        };
                        let header_block = &self.func.blocks[target.0 as usize];
                        let iv_val = header_block.insts.iter().find_map(|inst| {
                            if let NirInst::SlotLoad { dst, .. } = inst {
                                Some(*dst)
                            } else {
                                None
                            }
                        });
                        let NirTerminator::CondBranch {
                            then_bb: body_bb,
                            else_bb: exit_bb,
                            ..
                        } = header_block.terminator
                        else {
                            return Err(format!(
                                "!N1 lifter expected CondBranch in loop header bb{}",
                                target.0
                            ));
                        };
                        let exit_block = &self.func.blocks[exit_bb.0 as usize];
                        let buf_slot = exit_block
                            .insts
                            .iter()
                            .find_map(|inst| {
                                if let NirInst::SeqBufFinish { slot, .. } = inst {
                                    Some(*slot)
                                } else {
                                    None
                                }
                            })
                            .ok_or_else(|| {
                                format!("!N1 lifter expected SeqBufFinish in exit bb{}", exit_bb.0)
                            })?;

                        self.lift_region(body_bb, Some(target), loop_depth + 1, iv_val)?;
                        let body_expr = self.seq_buf_pushed.remove(&buf_slot).ok_or_else(|| {
                            format!(
                                "!N1 lifter found no SeqBufPush for slot $s{} in loop",
                                buf_slot.0
                            )
                        })?;
                        let gen_expr = Expr::Generate {
                            count,
                            body: Box::new(body_expr),
                        };
                        self.slot_values.insert(buf_slot, gen_expr);
                        cur_bb = exit_bb;
                    } else {
                        cur_bb = target;
                    }
                }
                NirTerminator::CondBranch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let NirOperand::Value(cond_vid) = cond else {
                        return Err("!N1 lifter expected SSA bool in CondBranch".to_string());
                    };
                    let cond_expr = self.select_conds.get(&cond_vid).cloned().ok_or_else(|| {
                        format!(
                            "!N1 lifter missing select condition expression for %v{}",
                            cond_vid.0
                        )
                    })?;
                    let merge_bb = self.find_select_merge(then_bb, else_bb)?;
                    let merge_block = &self.func.blocks[merge_bb.0 as usize];
                    let merge_slot = merge_block
                        .insts
                        .iter()
                        .find_map(|inst| {
                            if let NirInst::SlotLoad { slot, .. } = inst {
                                Some(*slot)
                            } else {
                                None
                            }
                        })
                        .ok_or_else(|| {
                            format!("!N1 lifter expected SlotLoad in merge bb{}", merge_bb.0)
                        })?;

                    self.lift_region(then_bb, Some(merge_bb), loop_depth, active_loop_iv)?;
                    let then_expr = self.slot_values.remove(&merge_slot).ok_or_else(|| {
                        format!(
                            "!N1 lifter missing then-branch value for slot $s{}",
                            merge_slot.0
                        )
                    })?;
                    self.lift_region(else_bb, Some(merge_bb), loop_depth, active_loop_iv)?;
                    let else_expr = self.slot_values.remove(&merge_slot).ok_or_else(|| {
                        format!(
                            "!N1 lifter missing else-branch value for slot $s{}",
                            merge_slot.0
                        )
                    })?;

                    let sel_expr = Expr::Select(
                        Box::new(cond_expr),
                        Box::new(then_expr),
                        Box::new(else_expr),
                    );
                    self.slot_values.insert(merge_slot, sel_expr);
                    cur_bb = merge_bb;
                }
                NirTerminator::Return(Some(op)) => {
                    let out = self.lift_operand(op)?;
                    return Ok(LiftOutcome::Returned(out));
                }
                NirTerminator::Return(None) => {
                    return Ok(LiftOutcome::Returned(Expr::Const(0.0)));
                }
                NirTerminator::Unreachable => {
                    return Err(format!(
                        "!N1 lifter reached unreachable terminator in bb{}",
                        cur_bb.0
                    ));
                }
            }
        }
    }
}

fn nir_to_n1_unary(op: NirUnaryOp) -> Result<UnaryOp, String> {
    match op {
        NirUnaryOp::Neg => Ok(UnaryOp::Neg),
        NirUnaryOp::Abs => Ok(UnaryOp::Abs),
        NirUnaryOp::Sqrt => Ok(UnaryOp::Sqrt),
        NirUnaryOp::Tanh => Ok(UnaryOp::Tanh),
        NirUnaryOp::Sin => Ok(UnaryOp::Sin),
        NirUnaryOp::Cos => Ok(UnaryOp::Cos),
        NirUnaryOp::Exp => Ok(UnaryOp::Exp),
        NirUnaryOp::Floor => Ok(UnaryOp::Floor),
        NirUnaryOp::ArgMax => Ok(UnaryOp::ArgMax),
        NirUnaryOp::Sum => Ok(UnaryOp::Sum),
        other => Err(format!(
            "!N1 lifter does not support unary op `{}`",
            other.name()
        )),
    }
}

fn nir_to_n1_binary(op: NirBinOp) -> Result<BinaryOp, String> {
    match op {
        NirBinOp::Add => Ok(BinaryOp::Add),
        NirBinOp::Sub => Ok(BinaryOp::Sub),
        NirBinOp::Mul => Ok(BinaryOp::Mul),
        NirBinOp::Div => Ok(BinaryOp::Div),
        NirBinOp::EuclidMod => Ok(BinaryOp::Mod),
        NirBinOp::Pow => Ok(BinaryOp::Pow),
        NirBinOp::Atan2 => Ok(BinaryOp::Atan2),
        NirBinOp::GtFloat => Ok(BinaryOp::Gt),
        NirBinOp::LtFloat => Ok(BinaryOp::Lt),
        NirBinOp::Dot => Ok(BinaryOp::Dot),
        NirBinOp::VecIndex => Ok(BinaryOp::Index),
        other => Err(format!(
            "!N1 lifter does not support binary op `{}`",
            other.name()
        )),
    }
}
