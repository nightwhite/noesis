//! `NIR` Forward-Mode AutoDiff Pass (`NirDualEval`) & Adam Gradient Tuner (`tune_autodiff`).
//!
//! Extracts tunable continuous parameters ([`ParamSpec`]) from any `!N1` or `!N2`
//! [`NirModule`] — including inline `@Q8`/`@Q4` Reflex Cell shadow weights and
//! immediate `F32`/`F64` scalar constants — and computes exact forward-mode
//! directional derivatives, full Jacobians, and Adam gradient updates with
//! zero external dependencies.

use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

use crate::ir::{sanitize_f64, Value};
use crate::nir::ir::{
    BlockId, NirBinOp, NirConst, NirInst, NirModule, NirOperand, NirTerminator, NirType,
    NirUnaryOp, ValueId,
};
use crate::sys::ast::{CmpOp, ScalarType};
use crate::tune::dual::Dual64;
use crate::tune::reflex::{
    dequantize_q8_cell, requantize_cell, ste_fake_quantize_f64, ste_fake_quantize_slice, QuantMode,
};
use crate::tune::{TuneMethod, TuneResult};

/// Error returned by the Noesis tuning / differentiation subsystem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuneError(pub String);

impl fmt::Display for TuneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "noesis tune error: {}", self.0)
    }
}

impl std::error::Error for TuneError {}

impl From<String> for TuneError {
    fn from(s: String) -> Self {
        Self(s)
    }
}

/// Configuration controlling which continuous parameters are extracted from a [`NirModule`].
#[derive(Debug, Clone)]
pub struct ParamConfig {
    /// Extract inline `@Q8`/`@Q4` Reflex Cell weights (default: `true`).
    pub tune_cells: bool,
    /// Extract immediate `F32`/`F64` scalar constants in arithmetic/control ops (default: `true`).
    pub tune_constants: bool,
    /// Include float constants inside `Cmp` instructions (default: `false`, preserves `!N1` `?` semantics).
    pub tune_cmp_constants: bool,
    /// Include float constants inside `Clamp` bounds (`lo`/`hi`) (default: `false`, preserves safety limits).
    pub tune_clamp_bounds: bool,
    /// Optional allowlist of Reflex Cell IDs to tune (`None` = all cells).
    pub cell_ids: Option<Vec<u16>>,
    /// Optional function name to target (`None` = module entry function).
    pub function_name: Option<String>,
    /// Quantization mode used for forward eval (shadow vs STE) and commit (`@Q8` vs `@Q4`).
    pub quant_mode: QuantMode,
}

impl Default for ParamConfig {
    fn default() -> Self {
        Self {
            tune_cells: true,
            tune_constants: true,
            tune_cmp_constants: false,
            tune_clamp_bounds: false,
            cell_ids: None,
            function_name: None,
            quant_mode: QuantMode::ShadowQ8,
        }
    }
}

impl ParamConfig {
    /// Tunes only inline Reflex Cell weights (leaving all scalar constants fixed).
    pub fn cells_only() -> Self {
        Self {
            tune_cells: true,
            tune_constants: false,
            ..Self::default()
        }
    }

    /// Tunes only immediate float scalar constants (leaving Reflex Cells fixed).
    pub fn constants_only() -> Self {
        Self {
            tune_cells: false,
            tune_constants: true,
            ..Self::default()
        }
    }

    /// Tunes every Reflex Cell weight and every float constant (including `Clamp` & `Cmp`).
    pub fn all() -> Self {
        Self {
            tune_cells: true,
            tune_constants: true,
            tune_cmp_constants: true,
            tune_clamp_bounds: true,
            ..Self::default()
        }
    }
}

/// Identifies a single immediate float constant operand inside a [`NirModule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstSite {
    Inst {
        fn_idx: usize,
        bb_idx: usize,
        inst_idx: usize,
        operand_slot: u16,
    },
    TermReturn {
        fn_idx: usize,
        bb_idx: usize,
    },
}

/// Precision tag of a tunable scalar constant site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatConstKind {
    F32,
    F64,
}

/// Single tunable scalar parameter inside a [`NirModule`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ParamTarget {
    /// Element `(row, col)` (flat index `elem_idx = row * cols + col`) of Reflex Cell `cell_id`.
    CellWeight {
        cell_idx: usize,
        cell_id: u16,
        elem_idx: usize,
        row: u16,
        col: u16,
    },
    /// Immediate `F32` or `F64` constant at `site`.
    ScalarConst {
        site: ConstSite,
        kind: FloatConstKind,
    },
}

/// Flat continuous parameterization extracted from a [`NirModule`].
#[derive(Debug, Clone)]
pub struct ParamSpec {
    /// Target function index inside `NirModule::functions`.
    pub target_fn_idx: usize,
    /// Ordered parameter targets corresponding to indices `0..len()`.
    pub targets: Vec<ParamTarget>,
    /// Initial continuous values extracted from the source `NirModule`.
    pub initial_values: Vec<f64>,
    /// Tuned cell ranges `(cell_idx, start_in_theta, elem_count)`.
    pub cell_slices: Vec<(usize, usize, usize)>,
    /// Fast map from `cell_idx` -> `Some((start_in_theta, elem_count))`.
    cell_lookup: Vec<Option<(usize, usize)>>,
    /// Fast map from `ConstSite` -> parameter index in `theta`.
    const_lookup: HashMap<ConstSite, usize>,
    /// Quantization mode for forward STE / final commit.
    pub quant_mode: QuantMode,
}

impl ParamSpec {
    /// Extracts tunable parameters from `module` according to `config`.
    pub fn extract(module: &NirModule, config: &ParamConfig) -> Result<Self, TuneError> {
        let target_fn_idx = resolve_target_fn_idx(module, config.function_name.as_deref())?;
        let mut targets = Vec::new();
        let mut initial_values = Vec::new();
        let mut cell_slices = Vec::new();
        let mut cell_lookup = vec![None; module.cells.len()];
        let mut const_lookup = HashMap::new();

        if config.tune_cells {
            for (cell_idx, cell) in module.cells.iter().enumerate() {
                if let Some(ref allow) = config.cell_ids {
                    if !allow.contains(&cell.id) {
                        continue;
                    }
                }
                let start = targets.len();
                let weights = dequantize_q8_cell(cell);
                let cols = usize::from(cell.cols);
                for (elem_idx, w) in weights.into_iter().enumerate() {
                    let row = (elem_idx / cols) as u16;
                    let col = (elem_idx % cols) as u16;
                    targets.push(ParamTarget::CellWeight {
                        cell_idx,
                        cell_id: cell.id,
                        elem_idx,
                        row,
                        col,
                    });
                    initial_values.push(w);
                }
                let len = targets.len() - start;
                cell_slices.push((cell_idx, start, len));
                cell_lookup[cell_idx] = Some((start, len));
            }
        }

        if config.tune_constants {
            let func = &module.functions[target_fn_idx];
            for (bb_idx, block) in func.blocks.iter().enumerate() {
                for (inst_idx, inst) in block.insts.iter().enumerate() {
                    let mut maybe_push = |slot: u16, op: NirOperand| {
                        if let NirOperand::Const(c) = op {
                            let (kind, val) = match c {
                                NirConst::F64(v) => (FloatConstKind::F64, sanitize_f64(v)),
                                NirConst::F32(v) => {
                                    (FloatConstKind::F32, sanitize_f64(f64::from(v)))
                                }
                                _ => return,
                            };
                            let site = ConstSite::Inst {
                                fn_idx: target_fn_idx,
                                bb_idx,
                                inst_idx,
                                operand_slot: slot,
                            };
                            let param_idx = targets.len();
                            targets.push(ParamTarget::ScalarConst { site, kind });
                            initial_values.push(val);
                            const_lookup.insert(site, param_idx);
                        }
                    };

                    match inst {
                        NirInst::Copy { src, .. }
                        | NirInst::UnaryOp { src, .. }
                        | NirInst::Cast { src, .. } => maybe_push(0, *src),
                        NirInst::SlotStore { value, .. } => maybe_push(0, *value),
                        NirInst::BinOp { lhs, rhs, .. } => {
                            maybe_push(0, *lhs);
                            maybe_push(1, *rhs);
                        }
                        NirInst::Fma { a, b, c, .. } => {
                            maybe_push(0, *a);
                            maybe_push(1, *b);
                            maybe_push(2, *c);
                        }
                        NirInst::Clamp { x, lo, hi, .. } => {
                            maybe_push(0, *x);
                            if config.tune_clamp_bounds {
                                maybe_push(1, *lo);
                                maybe_push(2, *hi);
                            }
                        }
                        NirInst::Cmp { lhs, rhs, .. } => {
                            if config.tune_cmp_constants {
                                maybe_push(0, *lhs);
                                maybe_push(1, *rhs);
                            }
                        }
                        NirInst::Select {
                            on_true, on_false, ..
                        } => {
                            maybe_push(1, *on_true);
                            maybe_push(2, *on_false);
                        }
                        NirInst::CellLookup { row_index, .. } => maybe_push(0, *row_index),
                        NirInst::VecPack { items, .. } => {
                            for (i, item) in items.iter().enumerate() {
                                maybe_push(i as u16, *item);
                            }
                        }
                        NirInst::SeqBufPush { elem, .. } => maybe_push(0, *elem),
                        NirInst::Call { args, .. } => {
                            for (i, arg) in args.iter().enumerate() {
                                maybe_push(i as u16, *arg);
                            }
                        }
                        _ => {}
                    }
                }

                if let NirTerminator::Return(Some(NirOperand::Const(c))) = block.terminator {
                    let entry = match c {
                        NirConst::F64(v) => Some((FloatConstKind::F64, sanitize_f64(v))),
                        NirConst::F32(v) => Some((FloatConstKind::F32, sanitize_f64(f64::from(v)))),
                        _ => None,
                    };
                    if let Some((kind, val)) = entry {
                        let site = ConstSite::TermReturn {
                            fn_idx: target_fn_idx,
                            bb_idx,
                        };
                        let param_idx = targets.len();
                        targets.push(ParamTarget::ScalarConst { site, kind });
                        initial_values.push(val);
                        const_lookup.insert(site, param_idx);
                    }
                }
            }
        }

        Ok(Self {
            target_fn_idx,
            targets,
            initial_values,
            cell_slices,
            cell_lookup,
            const_lookup,
            quant_mode: config.quant_mode,
        })
    }

    /// Total number of tunable scalar parameters.
    #[inline]
    pub fn len(&self) -> usize {
        self.targets.len()
    }

    /// Returns `true` if no tunable parameters were extracted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    /// Number of tunable Reflex Cell weight parameters.
    pub fn cell_param_count(&self) -> usize {
        self.cell_slices.iter().map(|&(_, _, len)| len).sum()
    }

    /// Number of tunable scalar constant parameters.
    pub fn const_param_count(&self) -> usize {
        self.len() - self.cell_param_count()
    }

    /// Commits continuous parameters `theta` onto a cloned [`NirModule`], re-quantizing
    /// inline Reflex Cells with optimal affine `(scale, bias)` and updating scalar constants.
    pub fn apply_to_module(&self, base: &NirModule, theta: &[f64]) -> Result<NirModule, TuneError> {
        if theta.len() != self.len() {
            return Err(TuneError(format!(
                "parameter vector length mismatch: expected {}, got {}",
                self.len(),
                theta.len()
            )));
        }
        let mut out = base.clone();

        for &(cell_idx, start, len) in &self.cell_slices {
            let requant = requantize_cell(
                &out.cells[cell_idx],
                &theta[start..start + len],
                self.quant_mode,
            )
            .map_err(TuneError)?;
            out.cells[cell_idx] = requant;
        }

        for (param_idx, target) in self.targets.iter().enumerate() {
            if let ParamTarget::ScalarConst { site, kind } = target {
                let v = sanitize_f64(theta[param_idx]);
                let new_const = match kind {
                    FloatConstKind::F64 => NirConst::F64(v),
                    FloatConstKind::F32 => NirConst::F32(v as f32),
                };
                patch_const_site(&mut out, *site, new_const)?;
            }
        }

        out.validate().map_err(TuneError)?;
        Ok(out)
    }

    /// Returns the parameter index for a constant site if tunable.
    #[inline]
    fn const_param_idx(&self, site: ConstSite) -> Option<usize> {
        self.const_lookup.get(&site).copied()
    }

    /// Returns `(start_in_theta, len)` for `cell_idx` if that cell is tuned.
    #[inline]
    fn cell_range(&self, cell_idx: usize) -> Option<(usize, usize)> {
        self.cell_lookup.get(cell_idx).copied().flatten()
    }
}

fn resolve_target_fn_idx(module: &NirModule, fn_name: Option<&str>) -> Result<usize, TuneError> {
    if let Some(name) = fn_name {
        module
            .functions
            .iter()
            .position(|f| f.name == name)
            .ok_or_else(|| TuneError(format!("function `{name}` not found in NirModule")))
    } else if let Some(entry) = module.entry {
        if (entry as usize) < module.functions.len() {
            Ok(entry as usize)
        } else {
            Err(TuneError(format!(
                "entry function index {entry} out of bounds"
            )))
        }
    } else if !module.functions.is_empty() {
        Ok(0)
    } else {
        Err(TuneError("NirModule contains no functions".to_string()))
    }
}

fn patch_const_site(
    module: &mut NirModule,
    site: ConstSite,
    new_const: NirConst,
) -> Result<(), TuneError> {
    let op = NirOperand::Const(new_const);
    match site {
        ConstSite::Inst {
            fn_idx,
            bb_idx,
            inst_idx,
            operand_slot,
        } => {
            let inst = module
                .functions
                .get_mut(fn_idx)
                .and_then(|f| f.blocks.get_mut(bb_idx))
                .and_then(|b| b.insts.get_mut(inst_idx))
                .ok_or_else(|| TuneError(format!("invalid constant site `{site:?}`")))?;
            match (inst, operand_slot) {
                (NirInst::Copy { src, .. }, 0)
                | (NirInst::UnaryOp { src, .. }, 0)
                | (NirInst::Cast { src, .. }, 0) => *src = op,
                (NirInst::SlotStore { value, .. }, 0) => *value = op,
                (NirInst::BinOp { lhs, .. }, 0) | (NirInst::Cmp { lhs, .. }, 0) => *lhs = op,
                (NirInst::BinOp { rhs, .. }, 1) | (NirInst::Cmp { rhs, .. }, 1) => *rhs = op,
                (NirInst::Fma { a, .. }, 0) => *a = op,
                (NirInst::Fma { b, .. }, 1) => *b = op,
                (NirInst::Fma { c, .. }, 2) => *c = op,
                (NirInst::Clamp { x, .. }, 0) => *x = op,
                (NirInst::Clamp { lo, .. }, 1) => *lo = op,
                (NirInst::Clamp { hi, .. }, 2) => *hi = op,
                (NirInst::Select { on_true, .. }, 1) => *on_true = op,
                (NirInst::Select { on_false, .. }, 2) => *on_false = op,
                (NirInst::CellLookup { row_index, .. }, 0) => *row_index = op,
                (NirInst::VecPack { items, .. }, idx) => {
                    let slot = items
                        .get_mut(usize::from(idx))
                        .ok_or_else(|| TuneError("vec_pack operand slot out of bounds".into()))?;
                    *slot = op;
                }
                (NirInst::SeqBufPush { elem, .. }, 0) => *elem = op,
                (NirInst::Call { args, .. }, idx) => {
                    let slot = args
                        .get_mut(usize::from(idx))
                        .ok_or_else(|| TuneError("call operand slot out of bounds".into()))?;
                    *slot = op;
                }
                _ => {
                    return Err(TuneError(format!(
                        "cannot patch operand slot {operand_slot} at `{site:?}`"
                    )));
                }
            }
        }
        ConstSite::TermReturn { fn_idx, bb_idx } => {
            let term = &mut module
                .functions
                .get_mut(fn_idx)
                .and_then(|f| f.blocks.get_mut(bb_idx))
                .ok_or_else(|| TuneError(format!("invalid return site `{site:?}`")))?
                .terminator;
            *term = NirTerminator::Return(Some(op));
        }
    }
    Ok(())
}

/// Output value carrying exact forward-mode [`Dual64`] tangents.
#[derive(Debug, Clone, PartialEq)]
pub enum DualValue {
    Scalar(Dual64),
    Vec(Vec<Dual64>),
    Seq(Vec<Vec<Dual64>>),
}

impl DualValue {
    pub fn as_scalar(&self) -> Option<Dual64> {
        match self {
            Self::Scalar(d) => Some(*d),
            _ => None,
        }
    }

    pub fn as_vec(&self) -> Option<&[Dual64]> {
        match self {
            Self::Vec(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_seq(&self) -> Option<&[Vec<Dual64>]> {
        match self {
            Self::Seq(s) => Some(s),
            _ => None,
        }
    }

    /// Extracts the primal [`Value`].
    pub fn to_value(&self) -> Value {
        match self {
            Self::Scalar(d) => Value::Scalar(d.val),
            Self::Vec(v) => Value::Vec(v.iter().map(|d| d.val).collect()),
            Self::Seq(rows) => Value::Seq(
                rows.iter()
                    .map(|r| r.iter().map(|d| d.val).collect())
                    .collect(),
            ),
        }
    }

    /// Flattens all output elements into a 1D slice of [`Dual64`] in canonical row-major order.
    pub fn flatten(&self) -> Vec<Dual64> {
        match self {
            Self::Scalar(d) => vec![*d],
            Self::Vec(v) => v.clone(),
            Self::Seq(rows) => rows.iter().flat_map(|r| r.iter().copied()).collect(),
        }
    }

    /// Flattens primal values into a 1D `Vec<f64>`.
    pub fn flatten_primal(&self) -> Vec<f64> {
        match self {
            Self::Scalar(d) => vec![d.val],
            Self::Vec(v) => v.iter().map(|d| d.val).collect(),
            Self::Seq(rows) => rows.iter().flat_map(|r| r.iter().map(|d| d.val)).collect(),
        }
    }

    /// Flattens tangent values (`d_output / d_t`) into a 1D `Vec<f64>`.
    pub fn flatten_tangent(&self) -> Vec<f64> {
        match self {
            Self::Scalar(d) => vec![d.dot],
            Self::Vec(v) => v.iter().map(|d| d.dot).collect(),
            Self::Seq(rows) => rows.iter().flat_map(|r| r.iter().map(|d| d.dot)).collect(),
        }
    }
}

/// Flattens a primal [`Value`] into a 1D `Vec<f64>` in canonical row-major order.
pub fn flatten_value(val: &Value) -> Vec<f64> {
    match val {
        Value::Scalar(x) => vec![*x],
        Value::Vec(v) => v.clone(),
        Value::Seq(rows) => rows.iter().flat_map(|r| r.iter().copied()).collect(),
    }
}

/// Supervised dataset of `(inputs, flattened_target_outputs)` pairs for tuning.
#[derive(Debug, Clone)]
pub struct Dataset {
    pub samples: Vec<(Vec<f64>, Vec<f64>)>,
}

impl Dataset {
    /// Creates a dataset from `(inputs, target_outputs)` pairs.
    pub fn new(samples: Vec<(Vec<f64>, Vec<f64>)>) -> Self {
        Self { samples }
    }

    /// Creates a dataset from `(inputs, Value)` pairs by flattening each target [`Value`].
    pub fn from_values(samples: Vec<(Vec<f64>, Value)>) -> Self {
        Self {
            samples: samples
                .into_iter()
                .map(|(x, v)| (x, flatten_value(&v)))
                .collect(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// Forward-mode Automatic Differentiation evaluator for unified `NIR` (`!N1` and smooth `!N2`).
#[derive(Debug, Clone)]
pub struct NirDualEval {
    pub fuel_limit: u64,
}

impl Default for NirDualEval {
    fn default() -> Self {
        Self {
            fuel_limit: 2_000_000,
        }
    }
}

impl NirDualEval {
    pub fn with_fuel(fuel_limit: u64) -> Self {
        Self { fuel_limit }
    }

    /// Evaluates `module` along an arbitrary tangent direction `tangents` using exact [`Dual64`].
    pub fn eval_dual(
        &self,
        module: &NirModule,
        spec: &ParamSpec,
        theta: &[f64],
        tangents: &[f64],
        inputs: &[f64],
    ) -> Result<DualValue, TuneError> {
        if theta.len() != spec.len() || tangents.len() != spec.len() {
            return Err(TuneError(format!(
                "theta ({}) and tangents ({}) must match ParamSpec len ({})",
                theta.len(),
                tangents.len(),
                spec.len()
            )));
        }
        let shadow_cells = build_dual_cells(module, spec, theta, tangents);
        let mut steps = 0u64;
        self.exec_fn_dual(
            module,
            spec.target_fn_idx,
            spec,
            theta,
            tangents,
            &shadow_cells,
            inputs,
            &mut steps,
            0,
        )
    }

    /// Evaluates `module` with unit tangent along parameter `param_idx`, computing
    /// `(output, d_output / d_param_idx)` in one exact [`Dual64`] pass.
    pub fn eval_directional(
        &self,
        module: &NirModule,
        spec: &ParamSpec,
        theta: &[f64],
        param_idx: usize,
        inputs: &[f64],
    ) -> Result<DualValue, TuneError> {
        if param_idx >= spec.len() {
            return Err(TuneError(format!(
                "param_idx {param_idx} out of bounds (len={})",
                spec.len()
            )));
        }
        let mut tangents = vec![0.0; spec.len()];
        tangents[param_idx] = 1.0;
        self.eval_dual(module, spec, theta, &tangents, inputs)
    }

    /// Evaluates primal output using continuous shadow (or STE) weights & constants.
    pub fn eval_primal(
        &self,
        module: &NirModule,
        spec: &ParamSpec,
        theta: &[f64],
        inputs: &[f64],
    ) -> Result<Value, TuneError> {
        let zeros = vec![0.0; spec.len()];
        self.eval_dual(module, spec, theta, &zeros, inputs)
            .map(|dv| dv.to_value())
    }

    /// Evaluates a committed [`NirModule`] directly (`!N1` or smooth `!N2` scalar functions).
    pub fn eval_module(&self, module: &NirModule, inputs: &[f64]) -> Result<Value, TuneError> {
        let empty_cfg = ParamConfig {
            tune_cells: false,
            tune_constants: false,
            ..ParamConfig::default()
        };
        let spec = ParamSpec::extract(module, &empty_cfg)?;
        self.eval_primal(module, &spec, &[], inputs)
    }

    /// Computes both primal output and the full `[output_dim][num_params]` Jacobian in a
    /// single simultaneous forward-mode sweep over the NIR CFG, reusing [`Dual64`] local
    /// derivative rules for exact mathematical parity.
    pub fn eval_jacobian(
        &self,
        module: &NirModule,
        spec: &ParamSpec,
        theta: &[f64],
        inputs: &[f64],
    ) -> Result<(Value, Vec<Vec<f64>>), TuneError> {
        if theta.len() != spec.len() {
            return Err(TuneError(format!(
                "theta len ({}) must match ParamSpec len ({})",
                theta.len(),
                spec.len()
            )));
        }
        let n_params = spec.len();
        let shadow_cells = build_multi_cells(module, spec, theta);
        let mut steps = 0u64;
        let out = self.exec_fn_multi(
            module,
            spec.target_fn_idx,
            spec,
            theta,
            n_params,
            &shadow_cells,
            inputs,
            &mut steps,
            0,
        )?;
        Ok(out.into_value_and_jacobian(n_params))
    }

    /// Computes exact dataset MSE loss and exact gradient `d(MSE)/d(theta)` across all samples.
    pub fn eval_mse_and_grad(
        &self,
        module: &NirModule,
        spec: &ParamSpec,
        theta: &[f64],
        dataset: &Dataset,
    ) -> Result<(f64, Vec<f64>), TuneError> {
        if dataset.is_empty() {
            return Err(TuneError(
                "cannot evaluate MSE on empty dataset".to_string(),
            ));
        }
        let n_params = spec.len();
        let mut total_sq_err = 0.0;
        let mut total_elems = 0usize;
        let mut grad = vec![0.0; n_params];

        for (inputs, target) in &dataset.samples {
            let (val, jac) = self.eval_jacobian(module, spec, theta, inputs)?;
            let pred = flatten_value(&val);
            if pred.len() != target.len() {
                return Err(TuneError(format!(
                    "output dimension mismatch: module produced {}, target has {}",
                    pred.len(),
                    target.len()
                )));
            }
            for d in 0..pred.len() {
                let err = pred[d] - target[d];
                total_sq_err += err * err;
                let coeff = 2.0 * err;
                let j_row = &jac[d];
                for j in 0..n_params {
                    grad[j] += coeff * j_row[j];
                }
            }
            total_elems += pred.len();
        }

        let inv_n = 1.0 / (total_elems.max(1) as f64);
        let mse = sanitize_f64(total_sq_err * inv_n);
        for g in &mut grad {
            *g = sanitize_f64(*g * inv_n);
        }
        Ok((mse, grad))
    }

    /// Evaluates MSE loss of a committed [`NirModule`] directly on `dataset`.
    pub fn eval_module_mse(
        &self,
        module: &NirModule,
        dataset: &Dataset,
        fn_name: Option<&str>,
    ) -> Result<f64, TuneError> {
        if dataset.is_empty() {
            return Err(TuneError(
                "cannot evaluate MSE on empty dataset".to_string(),
            ));
        }
        let cfg = ParamConfig {
            tune_cells: false,
            tune_constants: false,
            function_name: fn_name.map(str::to_string),
            ..ParamConfig::default()
        };
        let spec = ParamSpec::extract(module, &cfg)?;
        let mut total_sq_err = 0.0;
        let mut total_elems = 0usize;
        for (inputs, target) in &dataset.samples {
            let val = self.eval_primal(module, &spec, &[], inputs)?;
            let pred = flatten_value(&val);
            if pred.len() != target.len() {
                return Err(TuneError(format!(
                    "output dimension mismatch: module produced {}, target has {}",
                    pred.len(),
                    target.len()
                )));
            }
            for (&p, &t) in pred.iter().zip(target.iter()) {
                let err = p - t;
                total_sq_err += err * err;
            }
            total_elems += pred.len();
        }
        Ok(sanitize_f64(total_sq_err / (total_elems.max(1) as f64)))
    }

    /// Computes mean loss and exact gradient `dL/dtheta` for an arbitrary user-provided
    /// differentiable [`Dual64`] loss closure `loss_fn(sample_idx, output_duals) -> Dual64`.
    pub fn eval_custom_loss_and_grad<F>(
        &self,
        module: &NirModule,
        spec: &ParamSpec,
        theta: &[f64],
        inputs_batch: &[Vec<f64>],
        loss_fn: &mut F,
    ) -> Result<(f64, Vec<f64>), TuneError>
    where
        F: FnMut(usize, &[Dual64]) -> Dual64,
    {
        if inputs_batch.is_empty() {
            return Err(TuneError("inputs_batch must be non-empty".to_string()));
        }
        let n_params = spec.len();
        let mut total_loss = 0.0;
        let mut grad = vec![0.0; n_params];

        for (sample_idx, inputs) in inputs_batch.iter().enumerate() {
            let (val, jac) = self.eval_jacobian(module, spec, theta, inputs)?;
            let pred = flatten_value(&val);
            let out_dim = pred.len();
            let mut dual_buf: Vec<Dual64> = pred.iter().map(|&v| Dual64::constant(v)).collect();
            let mut sample_loss = 0.0;

            for d in 0..out_dim {
                dual_buf[d].dot = 1.0;
                let res = loss_fn(sample_idx, &dual_buf);
                dual_buf[d].dot = 0.0;
                if d == 0 {
                    sample_loss = res.val;
                }
                let dloss_dy = res.dot;
                if dloss_dy != 0.0 {
                    let j_row = &jac[d];
                    for j in 0..n_params {
                        grad[j] += dloss_dy * j_row[j];
                    }
                }
            }
            total_loss += sample_loss;
        }

        let inv_n = 1.0 / (inputs_batch.len() as f64);
        let mean_loss = sanitize_f64(total_loss * inv_n);
        for g in &mut grad {
            *g = sanitize_f64(*g * inv_n);
        }
        Ok((mean_loss, grad))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_fn_dual(
        &self,
        module: &NirModule,
        fn_idx: usize,
        spec: &ParamSpec,
        theta: &[f64],
        tangents: &[f64],
        shadow_cells: &[Vec<Dual64>],
        inputs: &[f64],
        steps: &mut u64,
        depth: usize,
    ) -> Result<DualValue, TuneError> {
        let func = &module.functions[fn_idx];
        if inputs.len() != func.params.len() {
            return Err(TuneError(format!(
                "function `{}` expects {} scalar inputs, got {}",
                func.name,
                func.params.len(),
                inputs.len()
            )));
        }
        let mut arg_vals = Vec::with_capacity(inputs.len());
        for (param, &inp) in func.params.iter().zip(inputs.iter()) {
            let rv = match param.ty {
                NirType::Scalar(
                    ScalarType::Usize
                    | ScalarType::U8
                    | ScalarType::U16
                    | ScalarType::U32
                    | ScalarType::U64
                    | ScalarType::U128,
                ) => DualRt::Usize(inp.max(0.0) as u64),
                NirType::Scalar(ScalarType::Bool) => DualRt::Bool(inp != 0.0),
                NirType::Scalar(ScalarType::F32) => {
                    DualRt::Dual(Dual64::constant(f64::from(inp as f32)))
                }
                _ => DualRt::Dual(Dual64::constant(inp)),
            };
            arg_vals.push(rv);
        }
        self.exec_fn_dual_with_args(
            module,
            fn_idx,
            spec,
            theta,
            tangents,
            shadow_cells,
            &arg_vals,
            steps,
            depth,
        )?
        .into_dual_value()
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_fn_dual_with_args(
        &self,
        module: &NirModule,
        fn_idx: usize,
        spec: &ParamSpec,
        theta: &[f64],
        tangents: &[f64],
        shadow_cells: &[Vec<Dual64>],
        arg_vals: &[DualRt],
        steps: &mut u64,
        depth: usize,
    ) -> Result<DualRt, TuneError> {
        if depth > 32 {
            return Err(TuneError("call recursion depth limit (32) exceeded".into()));
        }
        let func = &module.functions[fn_idx];
        if arg_vals.len() != func.params.len() {
            return Err(TuneError(format!(
                "function `{}` expects {} args, got {}",
                func.name,
                func.params.len(),
                arg_vals.len()
            )));
        }

        let mut values: Vec<Option<DualRt>> = vec![None; func.value_types.len()];
        let mut slots: Vec<Option<DualRt>> = vec![None; func.slots.len()];
        for (param, arg) in func.params.iter().zip(arg_vals.iter()) {
            values[param.value.0 as usize] = Some(arg.clone());
        }

        let mut cur_bb = BlockId(0);
        let burn = |st: &mut u64, cost: u64| -> Result<(), TuneError> {
            *st = st.saturating_add(cost);
            if *st > self.fuel_limit {
                Err(TuneError(format!(
                    "autodiff fuel limit exceeded ({} > {})",
                    *st, self.fuel_limit
                )))
            } else {
                Ok(())
            }
        };

        loop {
            let bb_idx = cur_bb.0 as usize;
            let block = func
                .blocks
                .get(bb_idx)
                .ok_or_else(|| TuneError(format!("basic block bb{} out of bounds", cur_bb.0)))?;

            for (inst_idx, inst) in block.insts.iter().enumerate() {
                burn(steps, 1)?;
                let load_op = |slot: u16,
                               op: NirOperand,
                               vals: &[Option<DualRt>]|
                 -> Result<DualRt, TuneError> {
                    eval_dual_operand(
                        op,
                        ConstSite::Inst {
                            fn_idx,
                            bb_idx,
                            inst_idx,
                            operand_slot: slot,
                        },
                        spec,
                        theta,
                        tangents,
                        vals,
                    )
                };

                match inst {
                    NirInst::Copy { dst, src } => {
                        values[dst.0 as usize] = Some(load_op(0, *src, &values)?);
                    }
                    NirInst::SlotLoad { dst, slot } => {
                        let v = slots
                            .get(slot.0 as usize)
                            .and_then(|s| s.clone())
                            .ok_or_else(|| TuneError(format!("uninitialized slot $s{}", slot.0)))?;
                        values[dst.0 as usize] = Some(v);
                    }
                    NirInst::SlotStore { slot, value } => {
                        let v = load_op(0, *value, &values)?;
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .ok_or_else(|| TuneError(format!("slot $s{} out of bounds", slot.0)))?;
                        *entry = Some(v);
                    }
                    NirInst::UnaryOp { dst, op, src } => {
                        let v = load_op(0, *src, &values)?;
                        values[dst.0 as usize] = Some(eval_dual_unary(*op, v, func.total_arith)?);
                    }
                    NirInst::BinOp { dst, op, lhs, rhs } => {
                        let a = load_op(0, *lhs, &values)?;
                        let b = load_op(1, *rhs, &values)?;
                        values[dst.0 as usize] = Some(eval_dual_binary(*op, a, b)?);
                    }
                    NirInst::Fma { dst, a, b, c } => {
                        let av = load_op(0, *a, &values)?.as_dual()?;
                        let bv = load_op(1, *b, &values)?.as_dual()?;
                        let cv = load_op(2, *c, &values)?.as_dual()?;
                        values[dst.0 as usize] = Some(DualRt::Dual(av.fma(bv, cv)));
                    }
                    NirInst::Clamp { dst, x, lo, hi } => {
                        let xv = load_op(0, *x, &values)?.as_dual()?;
                        let lov = load_op(1, *lo, &values)?.as_dual()?;
                        let hiv = load_op(2, *hi, &values)?.as_dual()?;
                        values[dst.0 as usize] = Some(DualRt::Dual(xv.clamp(lov, hiv)));
                    }
                    NirInst::Cmp { dst, op, lhs, rhs } => {
                        let a = load_op(0, *lhs, &values)?;
                        let b = load_op(1, *rhs, &values)?;
                        values[dst.0 as usize] = Some(DualRt::Bool(eval_dual_cmp(*op, &a, &b)?));
                    }
                    NirInst::Select {
                        dst,
                        cond,
                        on_true,
                        on_false,
                    } => {
                        let c = load_op(0, *cond, &values)?.as_bool()?;
                        let tv = load_op(1, *on_true, &values)?;
                        let fv = load_op(2, *on_false, &values)?;
                        let chosen = match (tv, fv) {
                            (DualRt::Dual(a), DualRt::Dual(b)) => {
                                DualRt::Dual(Dual64::sel(c, a, b))
                            }
                            (a, b) => {
                                if c {
                                    a
                                } else {
                                    b
                                }
                            }
                        };
                        values[dst.0 as usize] = Some(chosen);
                    }
                    NirInst::Cast { dst, src } => {
                        let v = load_op(0, *src, &values)?;
                        values[dst.0 as usize] =
                            Some(eval_dual_cast(v, &func.value_types[dst.0 as usize])?);
                    }
                    NirInst::Q8Load {
                        dst,
                        cell_id,
                        row,
                        col,
                    } => {
                        let r = load_op(0, *row, &values)?.as_usize()?;
                        let c = load_op(1, *col, &values)?.as_usize()?;
                        let cell_pos = find_cell_pos(module, *cell_id)?;
                        let cell = &module.cells[cell_pos];
                        let rows = usize::from(cell.rows);
                        let cols = usize::from(cell.cols);
                        let w = shadow_cells[cell_pos][(r % rows) * cols + (c % cols)];
                        values[dst.0 as usize] = Some(DualRt::Dual(w));
                    }
                    NirInst::CellLookup {
                        dst,
                        cell_id,
                        row_index,
                    } => {
                        burn(steps, 1)?;
                        let idx_val = load_op(0, *row_index, &values)?.as_dual()?.val;
                        let cell_pos = find_cell_pos(module, *cell_id)?;
                        let cell = &module.cells[cell_pos];
                        let rows = usize::from(cell.rows);
                        let cols = usize::from(cell.cols);
                        let raw_idx = idx_val.floor() as isize;
                        let row = raw_idx.rem_euclid(rows as isize) as usize;
                        let start = row * cols;
                        values[dst.0 as usize] = Some(DualRt::Vec(
                            shadow_cells[cell_pos][start..start + cols].to_vec(),
                        ));
                    }
                    NirInst::CellMatVec {
                        dst,
                        cell_id,
                        vector,
                    } => {
                        burn(steps, 3)?;
                        let vec_val = load_op(0, *vector, &values)?;
                        let xs = vec_val.as_vec()?;
                        let cell_pos = find_cell_pos(module, *cell_id)?;
                        let cell = &module.cells[cell_pos];
                        let rows = usize::from(cell.rows);
                        let cols = usize::from(cell.cols);
                        let weights = &shadow_cells[cell_pos];
                        let mut out = Vec::with_capacity(rows);
                        for r in 0..rows {
                            let start = r * cols;
                            let mut acc = Dual64::zero();
                            for (c, &xv) in xs.iter().take(cols).enumerate() {
                                acc = acc.add(weights[start + c].mul(xv));
                            }
                            out.push(acc);
                        }
                        values[dst.0 as usize] = Some(DualRt::Vec(out));
                    }
                    NirInst::VecPack { dst, items } => {
                        let mut out = Vec::with_capacity(items.len());
                        for (i, item) in items.iter().enumerate() {
                            out.push(load_op(i as u16, *item, &values)?.as_dual()?);
                        }
                        values[dst.0 as usize] = Some(DualRt::Vec(out));
                    }
                    NirInst::SeqBufNew { slot, capacity } => {
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .ok_or_else(|| TuneError(format!("slot $s{} out of bounds", slot.0)))?;
                        *entry = Some(DualRt::SeqBuf {
                            scalars: Vec::with_capacity(usize::from(*capacity)),
                            vecs: Vec::new(),
                        });
                    }
                    NirInst::SeqBufPush { slot, elem } => {
                        let val = load_op(0, *elem, &values)?;
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .and_then(Option::as_mut)
                            .ok_or_else(|| {
                                TuneError(format!("uninitialized seq_buf slot $s{}", slot.0))
                            })?;
                        let DualRt::SeqBuf { scalars, vecs } = entry else {
                            return Err(TuneError(format!("slot $s{} is not a seq_buf", slot.0)));
                        };
                        match val {
                            DualRt::Dual(d) => scalars.push(d),
                            DualRt::Vec(v) => vecs.push(v),
                            _ => {
                                return Err(TuneError(
                                    "unsupported element type in seq_buf_push".into(),
                                ));
                            }
                        }
                    }
                    NirInst::SeqBufFinish { dst, slot } => {
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .and_then(Option::take)
                            .ok_or_else(|| {
                                TuneError(format!("uninitialized seq_buf slot $s{}", slot.0))
                            })?;
                        let DualRt::SeqBuf { scalars, vecs } = entry else {
                            return Err(TuneError(format!("slot $s{} is not a seq_buf", slot.0)));
                        };
                        let res = if !vecs.is_empty() {
                            DualRt::Seq(vecs)
                        } else {
                            DualRt::Vec(scalars)
                        };
                        values[dst.0 as usize] = Some(res);
                    }
                    NirInst::GuardLe { lhs, rhs } => {
                        let a = load_op(0, *lhs, &values)?;
                        let b = load_op(1, *rhs, &values)?;
                        if !eval_dual_cmp(CmpOp::Le, &a, &b)? {
                            return Ok(DualRt::Dual(Dual64::zero()));
                        }
                    }
                    NirInst::GuardPow2 { op } => {
                        let u = load_op(0, *op, &values)?.as_usize()?;
                        if u == 0 || !u.is_power_of_two() {
                            return Ok(DualRt::Dual(Dual64::zero()));
                        }
                    }
                    NirInst::Requires(_) | NirInst::Ensures(_) | NirInst::Prefetch { .. } => {}
                    NirInst::Call { dst, callee, args } => {
                        let callee_idx = module
                            .functions
                            .iter()
                            .position(|f| f.name == *callee)
                            .ok_or_else(|| TuneError(format!("callee `{callee}` not found")))?;
                        let mut arg_duals = Vec::with_capacity(args.len());
                        for (i, arg) in args.iter().enumerate() {
                            arg_duals.push(load_op(i as u16, *arg, &values)?);
                        }
                        let rv = self.exec_fn_dual_with_args(
                            module,
                            callee_idx,
                            spec,
                            theta,
                            tangents,
                            shadow_cells,
                            &arg_duals,
                            steps,
                            depth + 1,
                        )?;
                        if let Some(d) = dst {
                            values[d.0 as usize] = Some(rv);
                        }
                    }
                    other => {
                        return Err(TuneError(format!(
                            "instruction `{other:?}` is not supported in NirDualEval"
                        )));
                    }
                }
            }

            burn(steps, 1)?;
            match block.terminator {
                NirTerminator::Jump(target) => cur_bb = target,
                NirTerminator::CondBranch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let c = eval_dual_operand_plain(cond, &values)?.as_bool()?;
                    cur_bb = if c { then_bb } else { else_bb };
                }
                NirTerminator::Return(Some(op)) => {
                    return eval_dual_operand(
                        op,
                        ConstSite::TermReturn { fn_idx, bb_idx },
                        spec,
                        theta,
                        tangents,
                        &values,
                    );
                }
                NirTerminator::Return(None) => return Ok(DualRt::Dual(Dual64::zero())),
                NirTerminator::Unreachable => {
                    return Err(TuneError("reached unreachable terminator".into()));
                }
            }
        }
    }

    /// Simultaneous multi-tangent forward-mode pass computing primal output + all `P` parameter
    /// derivatives in a single CFG traversal (exact match to `P` independent `Dual64` sweeps).
    #[allow(clippy::too_many_arguments)]
    fn exec_fn_multi(
        &self,
        module: &NirModule,
        fn_idx: usize,
        spec: &ParamSpec,
        theta: &[f64],
        n_params: usize,
        shadow_cells: &[MultiCell],
        inputs: &[f64],
        steps: &mut u64,
        depth: usize,
    ) -> Result<MultiRt, TuneError> {
        if depth > 32 {
            return Err(TuneError("call recursion depth limit (32) exceeded".into()));
        }
        let func = &module.functions[fn_idx];
        if inputs.len() != func.params.len() {
            return Err(TuneError(format!(
                "function `{}` expects {} scalar inputs, got {}",
                func.name,
                func.params.len(),
                inputs.len()
            )));
        }

        let mut arg_vals = Vec::with_capacity(inputs.len());
        for (param, &inp) in func.params.iter().zip(inputs.iter()) {
            let rv = match param.ty {
                NirType::Scalar(
                    ScalarType::Usize
                    | ScalarType::U8
                    | ScalarType::U16
                    | ScalarType::U32
                    | ScalarType::U64
                    | ScalarType::U128,
                ) => MultiRt::Usize(inp.max(0.0) as u64),
                NirType::Scalar(ScalarType::Bool) => MultiRt::Bool(inp != 0.0),
                NirType::Scalar(ScalarType::F32) => {
                    MultiRt::Dual(MultiDual::constant(f64::from(inp as f32)))
                }
                _ => MultiRt::Dual(MultiDual::constant(inp)),
            };
            arg_vals.push(rv);
        }

        self.exec_fn_multi_with_args(
            module,
            fn_idx,
            spec,
            theta,
            n_params,
            shadow_cells,
            &arg_vals,
            steps,
            depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_fn_multi_with_args(
        &self,
        module: &NirModule,
        fn_idx: usize,
        spec: &ParamSpec,
        theta: &[f64],
        n_params: usize,
        shadow_cells: &[MultiCell],
        arg_vals: &[MultiRt],
        steps: &mut u64,
        depth: usize,
    ) -> Result<MultiRt, TuneError> {
        if depth > 32 {
            return Err(TuneError("call recursion depth limit (32) exceeded".into()));
        }
        let func = &module.functions[fn_idx];
        let mut values: Vec<Option<MultiRt>> = vec![None; func.value_types.len()];
        let mut slots: Vec<Option<MultiRt>> = vec![None; func.slots.len()];
        for (param, arg) in func.params.iter().zip(arg_vals.iter()) {
            values[param.value.0 as usize] = Some(arg.clone());
        }

        let mut cur_bb = BlockId(0);
        let burn = |st: &mut u64, cost: u64| -> Result<(), TuneError> {
            *st = st.saturating_add(cost);
            if *st > self.fuel_limit {
                Err(TuneError(format!(
                    "autodiff fuel limit exceeded ({} > {})",
                    *st, self.fuel_limit
                )))
            } else {
                Ok(())
            }
        };

        loop {
            let bb_idx = cur_bb.0 as usize;
            let block = func
                .blocks
                .get(bb_idx)
                .ok_or_else(|| TuneError(format!("basic block bb{} out of bounds", cur_bb.0)))?;

            for (inst_idx, inst) in block.insts.iter().enumerate() {
                burn(steps, 1)?;
                let load_op = |slot: u16,
                               op: NirOperand,
                               vals: &[Option<MultiRt>]|
                 -> Result<MultiRt, TuneError> {
                    eval_multi_operand(
                        op,
                        ConstSite::Inst {
                            fn_idx,
                            bb_idx,
                            inst_idx,
                            operand_slot: slot,
                        },
                        spec,
                        theta,
                        n_params,
                        vals,
                    )
                };

                match inst {
                    NirInst::Copy { dst, src } => {
                        values[dst.0 as usize] = Some(load_op(0, *src, &values)?);
                    }
                    NirInst::SlotLoad { dst, slot } => {
                        let v = slots
                            .get(slot.0 as usize)
                            .and_then(|s| s.clone())
                            .ok_or_else(|| TuneError(format!("uninitialized slot $s{}", slot.0)))?;
                        values[dst.0 as usize] = Some(v);
                    }
                    NirInst::SlotStore { slot, value } => {
                        let v = load_op(0, *value, &values)?;
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .ok_or_else(|| TuneError(format!("slot $s{} out of bounds", slot.0)))?;
                        *entry = Some(v);
                    }
                    NirInst::UnaryOp { dst, op, src } => {
                        let v = load_op(0, *src, &values)?;
                        values[dst.0 as usize] =
                            Some(eval_multi_unary(*op, v, func.total_arith, n_params)?);
                    }
                    NirInst::BinOp { dst, op, lhs, rhs } => {
                        let a = load_op(0, *lhs, &values)?;
                        let b = load_op(1, *rhs, &values)?;
                        values[dst.0 as usize] = Some(eval_multi_binary(*op, a, b, n_params)?);
                    }
                    NirInst::Fma { dst, a, b, c } => {
                        let av = load_op(0, *a, &values)?.as_dual()?;
                        let bv = load_op(1, *b, &values)?.as_dual()?;
                        let cv = load_op(2, *c, &values)?.as_dual()?;
                        values[dst.0 as usize] =
                            Some(MultiRt::Dual(MultiDual::fma(&av, &bv, &cv, n_params)));
                    }
                    NirInst::Clamp { dst, x, lo, hi } => {
                        let xv = load_op(0, *x, &values)?.as_dual()?;
                        let lov = load_op(1, *lo, &values)?.as_dual()?;
                        let hiv = load_op(2, *hi, &values)?.as_dual()?;
                        values[dst.0 as usize] =
                            Some(MultiRt::Dual(MultiDual::clamp(&xv, &lov, &hiv, n_params)));
                    }
                    NirInst::Cmp { dst, op, lhs, rhs } => {
                        let a = load_op(0, *lhs, &values)?;
                        let b = load_op(1, *rhs, &values)?;
                        values[dst.0 as usize] = Some(MultiRt::Bool(eval_multi_cmp(*op, &a, &b)?));
                    }
                    NirInst::Select {
                        dst,
                        cond,
                        on_true,
                        on_false,
                    } => {
                        let c = load_op(0, *cond, &values)?.as_bool()?;
                        let tv = load_op(1, *on_true, &values)?;
                        let fv = load_op(2, *on_false, &values)?;
                        values[dst.0 as usize] = Some(if c { tv } else { fv });
                    }
                    NirInst::Cast { dst, src } => {
                        let v = load_op(0, *src, &values)?;
                        values[dst.0 as usize] =
                            Some(eval_multi_cast(v, &func.value_types[dst.0 as usize])?);
                    }
                    NirInst::Q8Load {
                        dst,
                        cell_id,
                        row,
                        col,
                    } => {
                        let r = load_op(0, *row, &values)?.as_usize()?;
                        let c = load_op(1, *col, &values)?.as_usize()?;
                        let cell_pos = find_cell_pos(module, *cell_id)?;
                        let cell = &module.cells[cell_pos];
                        let rows = usize::from(cell.rows);
                        let cols = usize::from(cell.cols);
                        let idx = (r % rows) * cols + (c % cols);
                        let mc = &shadow_cells[cell_pos];
                        let w = mc.element_dual(idx, n_params);
                        values[dst.0 as usize] = Some(MultiRt::Dual(w));
                    }
                    NirInst::CellLookup {
                        dst,
                        cell_id,
                        row_index,
                    } => {
                        burn(steps, 1)?;
                        let idx_val = load_op(0, *row_index, &values)?.as_dual()?.val;
                        let cell_pos = find_cell_pos(module, *cell_id)?;
                        let cell = &module.cells[cell_pos];
                        let rows = usize::from(cell.rows);
                        let cols = usize::from(cell.cols);
                        let raw_idx = idx_val.floor() as isize;
                        let row = raw_idx.rem_euclid(rows as isize) as usize;
                        let start = row * cols;
                        let mc = &shadow_cells[cell_pos];
                        let mut out = Vec::with_capacity(cols);
                        for c in 0..cols {
                            out.push(mc.element_dual(start + c, n_params));
                        }
                        values[dst.0 as usize] = Some(MultiRt::Vec(out));
                    }
                    NirInst::CellMatVec {
                        dst,
                        cell_id,
                        vector,
                    } => {
                        burn(steps, 3)?;
                        let vec_val = load_op(0, *vector, &values)?;
                        let xs = vec_val.as_vec()?;
                        let cell_pos = find_cell_pos(module, *cell_id)?;
                        let cell = &module.cells[cell_pos];
                        let rows = usize::from(cell.rows);
                        let cols = usize::from(cell.cols);
                        let mc = &shadow_cells[cell_pos];
                        let mut out = Vec::with_capacity(rows);
                        for r in 0..rows {
                            let start = r * cols;
                            let mut val = 0.0;
                            let mut grad = if mc.param_start.is_some()
                                || xs.iter().take(cols).any(|x| !x.grad.is_empty())
                            {
                                vec![0.0; n_params]
                            } else {
                                Vec::new()
                            };
                            for (c, xv) in xs.iter().take(cols).enumerate() {
                                let w = mc.weights[start + c];
                                val = w.mul_add(xv.val, val);
                                if let Some(p_start) = mc.param_start {
                                    grad[p_start + start + c] += xv.val;
                                }
                                if !xv.grad.is_empty() && w != 0.0 {
                                    for (g_out, &g_in) in grad.iter_mut().zip(xv.grad.iter()) {
                                        *g_out = w.mul_add(g_in, *g_out);
                                    }
                                }
                            }
                            let val = sanitize_f64(val);
                            for g in &mut grad {
                                *g = sanitize_f64(*g);
                            }
                            out.push(MultiDual { val, grad });
                        }
                        values[dst.0 as usize] = Some(MultiRt::Vec(out));
                    }
                    NirInst::VecPack { dst, items } => {
                        let mut out = Vec::with_capacity(items.len());
                        for (i, item) in items.iter().enumerate() {
                            out.push(load_op(i as u16, *item, &values)?.as_dual()?);
                        }
                        values[dst.0 as usize] = Some(MultiRt::Vec(out));
                    }
                    NirInst::SeqBufNew { slot, capacity } => {
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .ok_or_else(|| TuneError(format!("slot $s{} out of bounds", slot.0)))?;
                        *entry = Some(MultiRt::SeqBuf {
                            scalars: Vec::with_capacity(usize::from(*capacity)),
                            vecs: Vec::new(),
                        });
                    }
                    NirInst::SeqBufPush { slot, elem } => {
                        let val = load_op(0, *elem, &values)?;
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .and_then(Option::as_mut)
                            .ok_or_else(|| {
                                TuneError(format!("uninitialized seq_buf slot $s{}", slot.0))
                            })?;
                        let MultiRt::SeqBuf { scalars, vecs } = entry else {
                            return Err(TuneError(format!("slot $s{} is not a seq_buf", slot.0)));
                        };
                        match val {
                            MultiRt::Dual(d) => scalars.push(d),
                            MultiRt::Vec(v) => vecs.push(v),
                            _ => {
                                return Err(TuneError(
                                    "unsupported element type in seq_buf_push".into(),
                                ));
                            }
                        }
                    }
                    NirInst::SeqBufFinish { dst, slot } => {
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .and_then(Option::take)
                            .ok_or_else(|| {
                                TuneError(format!("uninitialized seq_buf slot $s{}", slot.0))
                            })?;
                        let MultiRt::SeqBuf { scalars, vecs } = entry else {
                            return Err(TuneError(format!("slot $s{} is not a seq_buf", slot.0)));
                        };
                        let res = if !vecs.is_empty() {
                            MultiRt::Seq(vecs)
                        } else {
                            MultiRt::Vec(scalars)
                        };
                        values[dst.0 as usize] = Some(res);
                    }
                    NirInst::GuardLe { lhs, rhs } => {
                        let a = load_op(0, *lhs, &values)?;
                        let b = load_op(1, *rhs, &values)?;
                        if !eval_multi_cmp(CmpOp::Le, &a, &b)? {
                            return Ok(MultiRt::Dual(MultiDual::constant(0.0)));
                        }
                    }
                    NirInst::GuardPow2 { op } => {
                        let u = load_op(0, *op, &values)?.as_usize()?;
                        if u == 0 || !u.is_power_of_two() {
                            return Ok(MultiRt::Dual(MultiDual::constant(0.0)));
                        }
                    }
                    NirInst::Requires(_) | NirInst::Ensures(_) | NirInst::Prefetch { .. } => {}
                    NirInst::Call { dst, callee, args } => {
                        let callee_idx = module
                            .functions
                            .iter()
                            .position(|f| f.name == *callee)
                            .ok_or_else(|| TuneError(format!("callee `{callee}` not found")))?;
                        let mut cargs = Vec::with_capacity(args.len());
                        for (i, a) in args.iter().enumerate() {
                            cargs.push(load_op(i as u16, *a, &values)?);
                        }
                        let rv = self.exec_fn_multi_with_args(
                            module,
                            callee_idx,
                            spec,
                            theta,
                            n_params,
                            shadow_cells,
                            &cargs,
                            steps,
                            depth + 1,
                        )?;
                        if let Some(d) = dst {
                            values[d.0 as usize] = Some(rv);
                        }
                    }
                    other => {
                        return Err(TuneError(format!(
                            "instruction `{other:?}` is not supported in NirDualEval"
                        )));
                    }
                }
            }

            burn(steps, 1)?;
            match block.terminator {
                NirTerminator::Jump(target) => cur_bb = target,
                NirTerminator::CondBranch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let c = eval_multi_operand_plain(cond, &values)?.as_bool()?;
                    cur_bb = if c { then_bb } else { else_bb };
                }
                NirTerminator::Return(Some(op)) => {
                    return eval_multi_operand(
                        op,
                        ConstSite::TermReturn { fn_idx, bb_idx },
                        spec,
                        theta,
                        n_params,
                        &values,
                    );
                }
                NirTerminator::Return(None) => return Ok(MultiRt::Dual(MultiDual::constant(0.0))),
                NirTerminator::Unreachable => {
                    return Err(TuneError("reached unreachable terminator".into()));
                }
            }
        }
    }
}

/// Configuration for the forward-mode AutoDiff Adam optimizer.
#[derive(Debug, Clone)]
pub struct AutoDiffConfig {
    /// Maximum Adam optimization steps (default: `300`).
    pub max_steps: usize,
    /// Peak learning rate (default: `0.05`).
    pub learning_rate: f64,
    /// Minimum cosine-annealed learning rate (default: `1e-4`).
    pub min_lr: f64,
    /// Adam first-moment decay `beta1` (default: `0.9`).
    pub beta1: f64,
    /// Adam second-moment decay `beta2` (default: `0.999`).
    pub beta2: f64,
    /// Adam numerical stability epsilon (default: `1e-8`).
    pub eps: f64,
    /// Global L2 gradient norm clipping threshold (`<= 0` disables clipping, default: `10.0`).
    pub grad_clip_norm: f64,
    /// Optional L2 weight decay coefficient (default: `0.0`).
    pub weight_decay: f64,
    /// Early-stopping target loss threshold (default: `1e-6`).
    pub target_loss: f64,
    /// Stop early if shadow loss fails to improve for `patience` consecutive steps (`0` = disabled).
    pub patience: usize,
    /// Fuel limit per NIR evaluation (default: `2_000_000`).
    pub fuel_limit: u64,
    /// Deterministic seed used only when breaking exact zero-gradient symmetry on zero-initialized cells.
    pub seed: u64,
    /// Parameter extraction & quantization settings.
    pub param_config: ParamConfig,
}

impl Default for AutoDiffConfig {
    fn default() -> Self {
        Self {
            max_steps: 300,
            learning_rate: 0.05,
            min_lr: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            grad_clip_norm: 10.0,
            weight_decay: 0.0,
            target_loss: 1e-6,
            patience: 60,
            fuel_limit: 2_000_000,
            seed: 0xA070_D1FF_2026_0001,
            param_config: ParamConfig::default(),
        }
    }
}

/// Optimizes a [`NirModule`] against a supervised [`Dataset`] (MSE loss) using
/// forward-mode AutoDiff + Adam with cosine LR schedule, gradient clipping, and early stopping.
pub fn tune_autodiff(
    module: &NirModule,
    dataset: &Dataset,
    config: &AutoDiffConfig,
) -> Result<TuneResult, TuneError> {
    let t0 = Instant::now();
    let spec = ParamSpec::extract(module, &config.param_config)?;
    if spec.is_empty() {
        return Err(TuneError(
            "no tunable parameters found in module for AutoDiff".into(),
        ));
    }
    let eval = NirDualEval::with_fuel(config.fuel_limit);
    let initial_loss = eval.eval_module_mse(
        module,
        dataset,
        config.param_config.function_name.as_deref(),
    )?;

    let mut eval_count = dataset.len();
    let (best_theta, opt_evals) = run_adam_loop(&spec, config, &mut |theta| {
        eval_count += dataset.len();
        eval.eval_mse_and_grad(module, &spec, theta, dataset)
    })?;
    let _ = opt_evals;

    let tuned_module = spec.apply_to_module(module, &best_theta)?;
    let final_loss = eval.eval_module_mse(
        &tuned_module,
        dataset,
        config.param_config.function_name.as_deref(),
    )?;
    eval_count += dataset.len();

    Ok(TuneResult {
        tuned_module,
        initial_loss,
        final_loss,
        evals: eval_count,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        method: TuneMethod::AutoDiff,
        tuned_params: best_theta,
    })
}

/// Optimizes a [`NirModule`] against an arbitrary differentiable [`Dual64`] loss closure
/// `loss_fn(sample_idx, output_duals) -> Dual64` using forward-mode AutoDiff + Adam.
pub fn tune_autodiff_loss<F>(
    module: &NirModule,
    inputs_batch: &[Vec<f64>],
    mut loss_fn: F,
    config: &AutoDiffConfig,
) -> Result<TuneResult, TuneError>
where
    F: FnMut(usize, &[Dual64]) -> Dual64,
{
    let t0 = Instant::now();
    let spec = ParamSpec::extract(module, &config.param_config)?;
    if spec.is_empty() {
        return Err(TuneError(
            "no tunable parameters found in module for AutoDiff".into(),
        ));
    }
    let eval = NirDualEval::with_fuel(config.fuel_limit);

    let eval_committed_loss = |m: &NirModule, lf: &mut F| -> Result<f64, TuneError> {
        let cfg = ParamConfig {
            tune_cells: false,
            tune_constants: false,
            function_name: config.param_config.function_name.clone(),
            ..ParamConfig::default()
        };
        let empty_spec = ParamSpec::extract(m, &cfg)?;
        let mut sum = 0.0;
        for (idx, inputs) in inputs_batch.iter().enumerate() {
            let val = eval.eval_primal(m, &empty_spec, &[], inputs)?;
            let duals: Vec<Dual64> = flatten_value(&val)
                .into_iter()
                .map(Dual64::constant)
                .collect();
            sum += lf(idx, &duals).val;
        }
        Ok(sanitize_f64(sum / (inputs_batch.len().max(1) as f64)))
    };

    let initial_loss = eval_committed_loss(module, &mut loss_fn)?;
    let mut eval_count = inputs_batch.len();

    let (best_theta, _) = run_adam_loop(&spec, config, &mut |theta| {
        eval_count += inputs_batch.len();
        eval.eval_custom_loss_and_grad(module, &spec, theta, inputs_batch, &mut loss_fn)
    })?;

    let tuned_module = spec.apply_to_module(module, &best_theta)?;
    let final_loss = eval_committed_loss(&tuned_module, &mut loss_fn)?;
    eval_count += inputs_batch.len();

    Ok(TuneResult {
        tuned_module,
        initial_loss,
        final_loss,
        evals: eval_count,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        method: TuneMethod::AutoDiff,
        tuned_params: best_theta,
    })
}

/// Core Adam optimization loop with cosine LR annealing, L2 gradient clipping,
/// symmetry-breaking zero-cell guard, and patience-based early stopping.
pub(crate) fn run_adam_loop<G>(
    spec: &ParamSpec,
    config: &AutoDiffConfig,
    loss_and_grad: &mut G,
) -> Result<(Vec<f64>, usize), TuneError>
where
    G: FnMut(&[f64]) -> Result<(f64, Vec<f64>), TuneError>,
{
    let n = spec.len();
    let mut theta = spec.initial_values.clone();
    let mut m = vec![0.0; n];
    let mut v = vec![0.0; n];

    let (mut cur_loss, mut grad) = loss_and_grad(&theta)?;
    let mut steps_used = 1usize;

    // Symmetry breaking for multi-layer zero-initialized Reflex Cells (e.g. W1 * tanh(W0 * x) == 0)
    let init_gnorm = l2_norm(&grad);
    if init_gnorm < 1e-12 && !spec.cell_slices.is_empty() {
        let all_cell_zero = spec
            .cell_slices
            .iter()
            .all(|&(_, s, l)| theta[s..s + l].iter().all(|&x| x.abs() < 1e-12));
        if all_cell_zero {
            let mut candidate = theta.clone();
            let mut rng = config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            for &(_, start, len) in &spec.cell_slices {
                for x in &mut candidate[start..start + len] {
                    rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut z = rng;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    let u = (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                    *x = (u * 2.0 - 1.0) * 0.1;
                }
            }
            let (cand_loss, cand_grad) = loss_and_grad(&candidate)?;
            steps_used += 1;
            if l2_norm(&cand_grad) > 1e-12 {
                theta = candidate;
                cur_loss = cand_loss;
                grad = cand_grad;
            }
        }
    }

    let mut best_loss = cur_loss;
    let mut best_theta = theta.clone();
    let mut stale_steps = 0usize;

    let max_steps = config.max_steps.max(1);
    for step in 1..=max_steps {
        if cur_loss <= config.target_loss {
            break;
        }
        let gnorm = l2_norm(&grad);
        if gnorm < 1e-15 {
            break;
        }

        // Cosine learning rate schedule
        let progress = ((step - 1) as f64) / (max_steps as f64);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        let lr = config.min_lr + (config.learning_rate - config.min_lr) * cosine;

        // Global L2 gradient norm clipping
        let clip_scale = if config.grad_clip_norm > 0.0 && gnorm > config.grad_clip_norm {
            config.grad_clip_norm / gnorm
        } else {
            1.0
        };

        let b1_corr = 1.0 - config.beta1.powi(step as i32);
        let b2_corr = 1.0 - config.beta2.powi(step as i32);

        for i in 0..n {
            let mut g = grad[i] * clip_scale;
            if config.weight_decay > 0.0 {
                g += config.weight_decay * theta[i];
            }
            m[i] = config.beta1 * m[i] + (1.0 - config.beta1) * g;
            v[i] = config.beta2 * v[i] + (1.0 - config.beta2) * g * g;
            let m_hat = m[i] / b1_corr;
            let v_hat = v[i] / b2_corr;
            let delta = lr * m_hat / (v_hat.sqrt() + config.eps);
            theta[i] = sanitize_f64(theta[i] - delta);
        }

        let (next_loss, next_grad) = loss_and_grad(&theta)?;
        steps_used += 1;
        cur_loss = next_loss;
        grad = next_grad;

        if cur_loss + 1e-12 < best_loss {
            best_loss = cur_loss;
            best_theta.clone_from(&theta);
            stale_steps = 0;
        } else {
            stale_steps += 1;
            if config.patience > 0 && stale_steps >= config.patience {
                break;
            }
        }
    }

    Ok((best_theta, steps_used))
}

#[inline]
pub(crate) fn l2_norm(xs: &[f64]) -> f64 {
    xs.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

// ============================================================================
// Internal Dual64 runtime helpers
// ============================================================================

#[derive(Debug, Clone)]
enum DualRt {
    Dual(Dual64),
    Usize(u64),
    Bool(bool),
    Vec(Vec<Dual64>),
    Seq(Vec<Vec<Dual64>>),
    SeqBuf {
        scalars: Vec<Dual64>,
        vecs: Vec<Vec<Dual64>>,
    },
}

impl DualRt {
    fn as_dual(&self) -> Result<Dual64, TuneError> {
        match self {
            Self::Dual(d) => Ok(*d),
            Self::Usize(u) => Ok(Dual64::constant(*u as f64)),
            _ => Err(TuneError(format!(
                "expected Dual64 scalar, found `{self:?}`"
            ))),
        }
    }

    fn as_bool(&self) -> Result<bool, TuneError> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err(TuneError(format!("expected bool, found `{self:?}`"))),
        }
    }

    fn as_usize(&self) -> Result<usize, TuneError> {
        match self {
            Self::Usize(u) => Ok(*u as usize),
            Self::Dual(d) => Ok(d.val.max(0.0) as usize),
            _ => Err(TuneError(format!("expected usize, found `{self:?}`"))),
        }
    }

    fn as_vec(&self) -> Result<&[Dual64], TuneError> {
        match self {
            Self::Vec(v) => Ok(v),
            _ => Err(TuneError(format!("expected Dual64 Vec, found `{self:?}`"))),
        }
    }

    fn into_dual_value(self) -> Result<DualValue, TuneError> {
        match self {
            Self::Dual(d) => Ok(DualValue::Scalar(d)),
            Self::Vec(v) => Ok(DualValue::Vec(v)),
            Self::Seq(s) => Ok(DualValue::Seq(s)),
            Self::Usize(u) => Ok(DualValue::Scalar(Dual64::constant(u as f64))),
            Self::Bool(b) => Ok(DualValue::Scalar(Dual64::constant(if b {
                1.0
            } else {
                0.0
            }))),
            other => Err(TuneError(format!(
                "cannot convert `{other:?}` into DualValue"
            ))),
        }
    }
}

fn build_dual_cells(
    module: &NirModule,
    spec: &ParamSpec,
    theta: &[f64],
    tangents: &[f64],
) -> Vec<Vec<Dual64>> {
    module
        .cells
        .iter()
        .enumerate()
        .map(|(cell_idx, cell)| {
            if let Some((start, len)) = spec.cell_range(cell_idx) {
                let raw: Vec<Dual64> = (0..len)
                    .map(|k| Dual64::new(theta[start + k], tangents[start + k]))
                    .collect();
                if spec.quant_mode.is_ste() {
                    ste_fake_quantize_slice(&raw, spec.quant_mode.qmax())
                } else {
                    raw
                }
            } else {
                dequantize_q8_cell(cell)
                    .into_iter()
                    .map(Dual64::constant)
                    .collect()
            }
        })
        .collect()
}

fn find_cell_pos(module: &NirModule, cell_id: u16) -> Result<usize, TuneError> {
    module
        .cells
        .iter()
        .position(|c| c.id == cell_id)
        .ok_or_else(|| TuneError(format!("reflex cell ~{cell_id} not found")))
}

fn eval_dual_operand_plain(op: NirOperand, values: &[Option<DualRt>]) -> Result<DualRt, TuneError> {
    match op {
        NirOperand::Value(ValueId(id)) => values
            .get(id as usize)
            .and_then(|v| v.clone())
            .ok_or_else(|| TuneError(format!("uninitialized SSA value %v{id}"))),
        NirOperand::Const(c) => Ok(const_to_dual_rt(c)),
    }
}

fn eval_dual_operand(
    op: NirOperand,
    site: ConstSite,
    spec: &ParamSpec,
    theta: &[f64],
    tangents: &[f64],
    values: &[Option<DualRt>],
) -> Result<DualRt, TuneError> {
    match op {
        NirOperand::Value(ValueId(id)) => values
            .get(id as usize)
            .and_then(|v| v.clone())
            .ok_or_else(|| TuneError(format!("uninitialized SSA value %v{id}"))),
        NirOperand::Const(c) => {
            if let Some(p_idx) = spec.const_param_idx(site) {
                Ok(DualRt::Dual(Dual64::new(theta[p_idx], tangents[p_idx])))
            } else {
                Ok(const_to_dual_rt(c))
            }
        }
    }
}

fn const_to_dual_rt(c: NirConst) -> DualRt {
    match c {
        NirConst::F64(v) => DualRt::Dual(Dual64::constant(v)),
        NirConst::F32(v) => DualRt::Dual(Dual64::constant(f64::from(v))),
        NirConst::F16(bits) => DualRt::Dual(Dual64::constant(f64::from(
            crate::sys::ast::f16_bits_to_f32(bits),
        ))),
        NirConst::BF16(bits) => DualRt::Dual(Dual64::constant(f64::from(
            crate::sys::ast::bf16_bits_to_f32(bits),
        ))),
        NirConst::Usize(v) => DualRt::Usize(v),
        NirConst::Bool(b) => DualRt::Bool(b),
        NirConst::I8(v) => DualRt::Dual(Dual64::constant(f64::from(v))),
        NirConst::I16(v) => DualRt::Dual(Dual64::constant(f64::from(v))),
        NirConst::I32(v) => DualRt::Dual(Dual64::constant(f64::from(v))),
        NirConst::I64(v) => DualRt::Dual(Dual64::constant(v as f64)),
        NirConst::I128(v) => DualRt::Dual(Dual64::constant(v as f64)),
        NirConst::U8(v) => DualRt::Usize(u64::from(v)),
        NirConst::U16(v) => DualRt::Usize(u64::from(v)),
        NirConst::U32(v) => DualRt::Usize(u64::from(v)),
        NirConst::U64(v) => DualRt::Usize(v),
        NirConst::U128(v) => DualRt::Usize(v as u64),
    }
}

fn apply_dual_unary_scalar(op: NirUnaryOp, d: Dual64, total_arith: bool) -> Dual64 {
    match op {
        NirUnaryOp::Neg => d.neg(),
        NirUnaryOp::Abs => d.abs(),
        NirUnaryOp::Sqrt => d.sqrt(),
        NirUnaryOp::Tanh => d.tanh(),
        NirUnaryOp::Sin => d.sin(),
        NirUnaryOp::Cos => d.cos(),
        NirUnaryOp::Exp => {
            if total_arith {
                d.exp_total()
            } else {
                d.exp()
            }
        }
        NirUnaryOp::Floor => d.floor(),
        _ => d,
    }
}

fn eval_dual_unary(op: NirUnaryOp, val: DualRt, total_arith: bool) -> Result<DualRt, TuneError> {
    match (op, val) {
        (NirUnaryOp::ArgMax, DualRt::Vec(xs)) => {
            let mut best_idx = 0usize;
            let mut best_val = f64::NEG_INFINITY;
            for (idx, d) in xs.iter().enumerate() {
                if d.val > best_val {
                    best_val = d.val;
                    best_idx = idx;
                }
            }
            Ok(DualRt::Dual(Dual64::constant(best_idx as f64)))
        }
        (NirUnaryOp::Sum, DualRt::Vec(xs)) => {
            let mut acc = Dual64::zero();
            for d in xs {
                acc = acc.add(d);
            }
            Ok(DualRt::Dual(acc))
        }
        (NirUnaryOp::Not, DualRt::Bool(b)) => Ok(DualRt::Bool(!b)),
        (NirUnaryOp::Popcnt, DualRt::Usize(u)) => Ok(DualRt::Usize(u64::from(u.count_ones()))),
        (NirUnaryOp::Clz, DualRt::Usize(u)) => Ok(DualRt::Usize(u64::from(u.leading_zeros()))),
        (NirUnaryOp::Ctz, DualRt::Usize(u)) => Ok(DualRt::Usize(u64::from(u.trailing_zeros()))),
        (NirUnaryOp::Bswap, DualRt::Usize(u)) => Ok(DualRt::Usize(u.swap_bytes())),
        (NirUnaryOp::Bitrev, DualRt::Usize(u)) => Ok(DualRt::Usize(u.reverse_bits())),
        (_, DualRt::Dual(d)) => Ok(DualRt::Dual(apply_dual_unary_scalar(op, d, total_arith))),
        (_, DualRt::Vec(xs)) => Ok(DualRt::Vec(
            xs.into_iter()
                .map(|d| apply_dual_unary_scalar(op, d, total_arith))
                .collect(),
        )),
        _ => Err(TuneError(format!(
            "unsupported unary op `{}` for DualRt",
            op.name()
        ))),
    }
}

fn eval_usize_binop(op: NirBinOp, a: u64, b: u64) -> Result<u64, TuneError> {
    Ok(match op {
        NirBinOp::Add => a.wrapping_add(b),
        NirBinOp::Sub => a.wrapping_sub(b),
        NirBinOp::Mul => a.wrapping_mul(b),
        NirBinOp::Div => a.checked_div(b).unwrap_or(0),
        NirBinOp::Rem => a.checked_rem(b).unwrap_or(0),
        NirBinOp::Min => a.min(b),
        NirBinOp::Max => a.max(b),
        NirBinOp::And => a & b,
        NirBinOp::Or => a | b,
        NirBinOp::Xor => a ^ b,
        NirBinOp::Shl => a.wrapping_shl(b as u32),
        NirBinOp::Shr => a.wrapping_shr(b as u32),
        NirBinOp::Rotl => a.rotate_left(b as u32),
        NirBinOp::Rotr => a.rotate_right(b as u32),
        NirBinOp::AddSat => a.saturating_add(b),
        NirBinOp::SubSat => a.saturating_sub(b),
        NirBinOp::MulHi => ((u128::from(a) * u128::from(b)) >> 64) as u64,
        _ => {
            return Err(TuneError(format!(
                "unsupported usize binary op `{}`",
                op.name()
            )));
        }
    })
}

fn apply_dual_binary_scalar(op: NirBinOp, a: Dual64, b: Dual64) -> Dual64 {
    match op {
        NirBinOp::Add => a.add(b),
        NirBinOp::Sub => a.sub(b),
        NirBinOp::Mul => a.mul(b),
        NirBinOp::Div => a.div(b),
        NirBinOp::Rem => a.rem(b),
        NirBinOp::EuclidMod => a.euclid_mod(b),
        NirBinOp::Pow => a.pow(b),
        NirBinOp::Min => a.min(b),
        NirBinOp::Max => a.max(b),
        NirBinOp::Atan2 => a.atan2(b),
        NirBinOp::GtFloat => Dual64::constant(if a.val > b.val { 1.0 } else { 0.0 }),
        NirBinOp::LtFloat => Dual64::constant(if a.val < b.val { 1.0 } else { 0.0 }),
        _ => Dual64::zero(),
    }
}

fn eval_dual_binary(op: NirBinOp, lhs: DualRt, rhs: DualRt) -> Result<DualRt, TuneError> {
    if let (DualRt::Usize(a), DualRt::Usize(b)) = (&lhs, &rhs) {
        return Ok(DualRt::Usize(eval_usize_binop(op, *a, *b)?));
    }
    if matches!(op, NirBinOp::Dot) {
        let a = lhs.as_vec()?;
        let b = rhs.as_vec()?;
        let mut acc = Dual64::zero();
        for (&x, &y) in a.iter().zip(b.iter()) {
            acc = acc.add(x.mul(y));
        }
        return Ok(DualRt::Dual(acc));
    }
    if matches!(op, NirBinOp::VecIndex) {
        let xs = lhs.as_vec()?;
        let idx = rhs.as_dual()?.val;
        if xs.is_empty() {
            return Ok(DualRt::Dual(Dual64::zero()));
        }
        let i = (idx.floor() as isize).rem_euclid(xs.len() as isize) as usize;
        return Ok(DualRt::Dual(xs[i]));
    }
    match (lhs, rhs) {
        (DualRt::Dual(a), DualRt::Dual(b)) => Ok(DualRt::Dual(apply_dual_binary_scalar(op, a, b))),
        (DualRt::Vec(xs), DualRt::Dual(b)) => Ok(DualRt::Vec(
            xs.into_iter()
                .map(|a| apply_dual_binary_scalar(op, a, b))
                .collect(),
        )),
        (DualRt::Dual(a), DualRt::Vec(ys)) => Ok(DualRt::Vec(
            ys.into_iter()
                .map(|b| apply_dual_binary_scalar(op, a, b))
                .collect(),
        )),
        (DualRt::Vec(xs), DualRt::Vec(ys)) => Ok(DualRt::Vec(
            xs.into_iter()
                .zip(ys)
                .map(|(a, b)| apply_dual_binary_scalar(op, a, b))
                .collect(),
        )),
        _ => Err(TuneError(format!(
            "binary op `{}` operand rank/type mismatch",
            op.name()
        ))),
    }
}

fn eval_cmp_f64(op: CmpOp, a: f64, b: f64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

fn eval_cmp_u64(op: CmpOp, a: u64, b: u64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

fn eval_cmp_bool(op: CmpOp, a: bool, b: bool) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => !a && b,
        CmpOp::Le => !a || b,
        CmpOp::Gt => a && !b,
        CmpOp::Ge => a || !b,
    }
}

fn eval_dual_cmp(op: CmpOp, lhs: &DualRt, rhs: &DualRt) -> Result<bool, TuneError> {
    match (lhs, rhs) {
        (DualRt::Usize(a), DualRt::Usize(b)) => Ok(eval_cmp_u64(op, *a, *b)),
        (DualRt::Dual(a), DualRt::Dual(b)) => Ok(eval_cmp_f64(op, a.val, b.val)),
        (DualRt::Bool(a), DualRt::Bool(b)) => Ok(eval_cmp_bool(op, *a, *b)),
        (DualRt::Usize(a), DualRt::Dual(b)) => Ok(eval_cmp_f64(op, *a as f64, b.val)),
        (DualRt::Dual(a), DualRt::Usize(b)) => Ok(eval_cmp_f64(op, a.val, *b as f64)),
        _ => Err(TuneError(
            "comparison operands must be compatible scalars".into(),
        )),
    }
}

fn eval_dual_cast(val: DualRt, target: &NirType) -> Result<DualRt, TuneError> {
    match (val, target) {
        (DualRt::Usize(u), NirType::Scalar(s)) if s.is_float() => {
            Ok(DualRt::Dual(Dual64::constant(u as f64)))
        }
        (DualRt::Dual(d), NirType::Scalar(s)) if s.is_unsigned() => {
            Ok(DualRt::Usize(d.val.max(0.0) as u64))
        }
        (DualRt::Dual(d), NirType::Scalar(s)) if s.is_float() || s.is_signed_int() => {
            Ok(DualRt::Dual(d))
        }
        (DualRt::Bool(b), NirType::Scalar(s)) if s.is_unsigned() => Ok(DualRt::Usize(u64::from(b))),
        (DualRt::Bool(b), NirType::Scalar(s)) if s.is_float() => {
            Ok(DualRt::Dual(Dual64::constant(if b { 1.0 } else { 0.0 })))
        }
        (DualRt::Usize(u), NirType::Scalar(s)) if s.is_unsigned() => Ok(DualRt::Usize(u)),
        (v, _) => Err(TuneError(format!(
            "unsupported cast from `{v:?}` to `{}`",
            target.display_name()
        ))),
    }
}

// ============================================================================
// High-speed simultaneous multi-tangent forward-mode engine (exact Dual64 rules)
// ============================================================================

#[derive(Debug, Clone)]
struct MultiDual {
    val: f64,
    /// Empty when all parameter derivatives are identically zero (zero-allocation fast path).
    grad: Vec<f64>,
}

impl MultiDual {
    #[inline]
    fn constant(v: f64) -> Self {
        Self {
            val: sanitize_f64(v),
            grad: Vec::new(),
        }
    }

    #[inline]
    fn unit_param(v: f64, param_idx: usize, n_params: usize) -> Self {
        let mut grad = vec![0.0; n_params];
        grad[param_idx] = 1.0;
        Self {
            val: sanitize_f64(v),
            grad,
        }
    }

    fn apply_unary(op: NirUnaryOp, a: &Self, total_arith: bool) -> Self {
        let d = apply_dual_unary_scalar(op, Dual64::new(a.val, 1.0), total_arith);
        if a.grad.is_empty() || d.dot == 0.0 {
            return Self::constant(d.val);
        }
        let grad = a.grad.iter().map(|&g| sanitize_f64(d.dot * g)).collect();
        Self { val: d.val, grad }
    }

    fn apply_binary(op: NirBinOp, a: &Self, b: &Self, n_params: usize) -> Self {
        if a.grad.is_empty() && b.grad.is_empty() {
            let res =
                apply_dual_binary_scalar(op, Dual64::constant(a.val), Dual64::constant(b.val));
            return Self::constant(res.val);
        }
        let da_res = apply_dual_binary_scalar(op, Dual64::new(a.val, 1.0), Dual64::constant(b.val));
        let db_res = apply_dual_binary_scalar(op, Dual64::constant(a.val), Dual64::new(b.val, 1.0));
        let val = da_res.val;
        let da = da_res.dot;
        let db = db_res.dot;
        combine_linear_2(val, da, &a.grad, db, &b.grad, n_params)
    }

    fn fma(a: &Self, b: &Self, c: &Self, n_params: usize) -> Self {
        if a.grad.is_empty() && b.grad.is_empty() && c.grad.is_empty() {
            return Self::constant(
                Dual64::constant(a.val)
                    .fma(Dual64::constant(b.val), Dual64::constant(c.val))
                    .val,
            );
        }
        let da = Dual64::new(a.val, 1.0).fma(Dual64::constant(b.val), Dual64::constant(c.val));
        let db = Dual64::constant(a.val).fma(Dual64::new(b.val, 1.0), Dual64::constant(c.val));
        let dc = Dual64::constant(a.val).fma(Dual64::constant(b.val), Dual64::new(c.val, 1.0));
        combine_linear_3(
            da.val, da.dot, &a.grad, db.dot, &b.grad, dc.dot, &c.grad, n_params,
        )
    }

    fn clamp(x: &Self, lo: &Self, hi: &Self, n_params: usize) -> Self {
        if x.grad.is_empty() && lo.grad.is_empty() && hi.grad.is_empty() {
            return Self::constant(
                Dual64::constant(x.val)
                    .clamp(Dual64::constant(lo.val), Dual64::constant(hi.val))
                    .val,
            );
        }
        let dx = Dual64::new(x.val, 1.0).clamp(Dual64::constant(lo.val), Dual64::constant(hi.val));
        let dlo = Dual64::constant(x.val).clamp(Dual64::new(lo.val, 1.0), Dual64::constant(hi.val));
        let dhi = Dual64::constant(x.val).clamp(Dual64::constant(lo.val), Dual64::new(hi.val, 1.0));
        combine_linear_3(
            dx.val, dx.dot, &x.grad, dlo.dot, &lo.grad, dhi.dot, &hi.grad, n_params,
        )
    }

    fn grad_dense(&self, n_params: usize) -> Vec<f64> {
        if self.grad.is_empty() {
            vec![0.0; n_params]
        } else {
            self.grad.clone()
        }
    }
}

fn combine_linear_2(
    val: f64,
    da: f64,
    ga: &[f64],
    db: f64,
    gb: &[f64],
    n_params: usize,
) -> MultiDual {
    let use_a = !ga.is_empty() && da != 0.0;
    let use_b = !gb.is_empty() && db != 0.0;
    if !use_a && !use_b {
        return MultiDual::constant(val);
    }
    let mut grad = vec![0.0; n_params];
    if use_a && use_b {
        for i in 0..n_params {
            grad[i] = sanitize_f64(da.mul_add(ga[i], db * gb[i]));
        }
    } else if use_a {
        for i in 0..n_params {
            grad[i] = sanitize_f64(da * ga[i]);
        }
    } else {
        for i in 0..n_params {
            grad[i] = sanitize_f64(db * gb[i]);
        }
    }
    MultiDual { val, grad }
}

#[allow(clippy::too_many_arguments)]
fn combine_linear_3(
    val: f64,
    da: f64,
    ga: &[f64],
    db: f64,
    gb: &[f64],
    dc: f64,
    gc: &[f64],
    n_params: usize,
) -> MultiDual {
    let use_a = !ga.is_empty() && da != 0.0;
    let use_b = !gb.is_empty() && db != 0.0;
    let use_c = !gc.is_empty() && dc != 0.0;
    if !use_a && !use_b && !use_c {
        return MultiDual::constant(val);
    }
    let mut grad = vec![0.0; n_params];
    if use_a {
        for i in 0..n_params {
            grad[i] += da * ga[i];
        }
    }
    if use_b {
        for i in 0..n_params {
            grad[i] += db * gb[i];
        }
    }
    if use_c {
        for i in 0..n_params {
            grad[i] += dc * gc[i];
        }
    }
    for g in &mut grad {
        *g = sanitize_f64(*g);
    }
    MultiDual { val, grad }
}

struct MultiCell {
    weights: Vec<f64>,
    param_start: Option<usize>,
}

impl MultiCell {
    fn element_dual(&self, elem_idx: usize, n_params: usize) -> MultiDual {
        let w = self.weights[elem_idx];
        if let Some(p_start) = self.param_start {
            MultiDual::unit_param(w, p_start + elem_idx, n_params)
        } else {
            MultiDual::constant(w)
        }
    }
}

fn build_multi_cells(module: &NirModule, spec: &ParamSpec, theta: &[f64]) -> Vec<MultiCell> {
    module
        .cells
        .iter()
        .enumerate()
        .map(|(cell_idx, cell)| {
            if let Some((start, len)) = spec.cell_range(cell_idx) {
                let raw = &theta[start..start + len];
                let weights = if spec.quant_mode.is_ste() {
                    ste_fake_quantize_f64(raw, spec.quant_mode.qmax())
                } else {
                    raw.iter().map(|&w| sanitize_f64(w)).collect()
                };
                MultiCell {
                    weights,
                    param_start: Some(start),
                }
            } else {
                MultiCell {
                    weights: dequantize_q8_cell(cell),
                    param_start: None,
                }
            }
        })
        .collect()
}

#[derive(Debug, Clone)]
enum MultiRt {
    Dual(MultiDual),
    Usize(u64),
    Bool(bool),
    Vec(Vec<MultiDual>),
    Seq(Vec<Vec<MultiDual>>),
    SeqBuf {
        scalars: Vec<MultiDual>,
        vecs: Vec<Vec<MultiDual>>,
    },
}

impl MultiRt {
    fn as_dual(&self) -> Result<MultiDual, TuneError> {
        match self {
            Self::Dual(d) => Ok(d.clone()),
            Self::Usize(u) => Ok(MultiDual::constant(*u as f64)),
            _ => Err(TuneError(format!(
                "expected MultiDual scalar, found `{self:?}`"
            ))),
        }
    }

    fn as_bool(&self) -> Result<bool, TuneError> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err(TuneError(format!("expected bool, found `{self:?}`"))),
        }
    }

    fn as_usize(&self) -> Result<usize, TuneError> {
        match self {
            Self::Usize(u) => Ok(*u as usize),
            Self::Dual(d) => Ok(d.val.max(0.0) as usize),
            _ => Err(TuneError(format!("expected usize, found `{self:?}`"))),
        }
    }

    fn as_vec(&self) -> Result<&[MultiDual], TuneError> {
        match self {
            Self::Vec(v) => Ok(v),
            _ => Err(TuneError(format!(
                "expected MultiDual Vec, found `{self:?}`"
            ))),
        }
    }

    fn into_value_and_jacobian(self, n_params: usize) -> (Value, Vec<Vec<f64>>) {
        match self {
            Self::Dual(d) => (Value::Scalar(d.val), vec![d.grad_dense(n_params)]),
            Self::Vec(v) => {
                let vals = v.iter().map(|d| d.val).collect();
                let jac = v.iter().map(|d| d.grad_dense(n_params)).collect();
                (Value::Vec(vals), jac)
            }
            Self::Seq(rows) => {
                let vals = rows
                    .iter()
                    .map(|r| r.iter().map(|d| d.val).collect())
                    .collect();
                let jac = rows
                    .iter()
                    .flat_map(|r| r.iter().map(|d| d.grad_dense(n_params)))
                    .collect();
                (Value::Seq(vals), jac)
            }
            Self::Usize(u) => (Value::Scalar(u as f64), vec![vec![0.0; n_params]]),
            Self::Bool(b) => (
                Value::Scalar(if b { 1.0 } else { 0.0 }),
                vec![vec![0.0; n_params]],
            ),
            Self::SeqBuf { .. } => (Value::Scalar(0.0), vec![vec![0.0; n_params]]),
        }
    }
}

fn const_to_multi_rt(c: NirConst) -> MultiRt {
    match c {
        NirConst::F64(v) => MultiRt::Dual(MultiDual::constant(v)),
        NirConst::F32(v) => MultiRt::Dual(MultiDual::constant(f64::from(v))),
        NirConst::F16(bits) => MultiRt::Dual(MultiDual::constant(f64::from(
            crate::sys::ast::f16_bits_to_f32(bits),
        ))),
        NirConst::BF16(bits) => MultiRt::Dual(MultiDual::constant(f64::from(
            crate::sys::ast::bf16_bits_to_f32(bits),
        ))),
        NirConst::Usize(v) => MultiRt::Usize(v),
        NirConst::Bool(b) => MultiRt::Bool(b),
        NirConst::I8(v) => MultiRt::Dual(MultiDual::constant(f64::from(v))),
        NirConst::I16(v) => MultiRt::Dual(MultiDual::constant(f64::from(v))),
        NirConst::I32(v) => MultiRt::Dual(MultiDual::constant(f64::from(v))),
        NirConst::I64(v) => MultiRt::Dual(MultiDual::constant(v as f64)),
        NirConst::I128(v) => MultiRt::Dual(MultiDual::constant(v as f64)),
        NirConst::U8(v) => MultiRt::Usize(u64::from(v)),
        NirConst::U16(v) => MultiRt::Usize(u64::from(v)),
        NirConst::U32(v) => MultiRt::Usize(u64::from(v)),
        NirConst::U64(v) => MultiRt::Usize(v),
        NirConst::U128(v) => MultiRt::Usize(v as u64),
    }
}

fn eval_multi_operand_plain(
    op: NirOperand,
    values: &[Option<MultiRt>],
) -> Result<MultiRt, TuneError> {
    match op {
        NirOperand::Value(ValueId(id)) => values
            .get(id as usize)
            .and_then(|v| v.clone())
            .ok_or_else(|| TuneError(format!("uninitialized SSA value %v{id}"))),
        NirOperand::Const(c) => Ok(const_to_multi_rt(c)),
    }
}

fn eval_multi_operand(
    op: NirOperand,
    site: ConstSite,
    spec: &ParamSpec,
    theta: &[f64],
    n_params: usize,
    values: &[Option<MultiRt>],
) -> Result<MultiRt, TuneError> {
    match op {
        NirOperand::Value(ValueId(id)) => values
            .get(id as usize)
            .and_then(|v| v.clone())
            .ok_or_else(|| TuneError(format!("uninitialized SSA value %v{id}"))),
        NirOperand::Const(c) => {
            if let Some(p_idx) = spec.const_param_idx(site) {
                Ok(MultiRt::Dual(MultiDual::unit_param(
                    theta[p_idx],
                    p_idx,
                    n_params,
                )))
            } else {
                Ok(const_to_multi_rt(c))
            }
        }
    }
}

fn eval_multi_unary(
    op: NirUnaryOp,
    val: MultiRt,
    total_arith: bool,
    n_params: usize,
) -> Result<MultiRt, TuneError> {
    match (op, val) {
        (NirUnaryOp::ArgMax, MultiRt::Vec(xs)) => {
            let mut best_idx = 0usize;
            let mut best_val = f64::NEG_INFINITY;
            for (idx, d) in xs.iter().enumerate() {
                if d.val > best_val {
                    best_val = d.val;
                    best_idx = idx;
                }
            }
            Ok(MultiRt::Dual(MultiDual::constant(best_idx as f64)))
        }
        (NirUnaryOp::Sum, MultiRt::Vec(xs)) => {
            let mut val = 0.0;
            let any_grad = xs.iter().any(|x| !x.grad.is_empty());
            let mut grad = if any_grad {
                vec![0.0; n_params]
            } else {
                Vec::new()
            };
            for x in xs {
                val += x.val;
                if !x.grad.is_empty() {
                    for (g_out, &g_in) in grad.iter_mut().zip(x.grad.iter()) {
                        *g_out += g_in;
                    }
                }
            }
            val = sanitize_f64(val);
            for g in &mut grad {
                *g = sanitize_f64(*g);
            }
            Ok(MultiRt::Dual(MultiDual { val, grad }))
        }
        (NirUnaryOp::Not, MultiRt::Bool(b)) => Ok(MultiRt::Bool(!b)),
        (NirUnaryOp::Popcnt, MultiRt::Usize(u)) => Ok(MultiRt::Usize(u64::from(u.count_ones()))),
        (NirUnaryOp::Clz, MultiRt::Usize(u)) => Ok(MultiRt::Usize(u64::from(u.leading_zeros()))),
        (NirUnaryOp::Ctz, MultiRt::Usize(u)) => Ok(MultiRt::Usize(u64::from(u.trailing_zeros()))),
        (NirUnaryOp::Bswap, MultiRt::Usize(u)) => Ok(MultiRt::Usize(u.swap_bytes())),
        (NirUnaryOp::Bitrev, MultiRt::Usize(u)) => Ok(MultiRt::Usize(u.reverse_bits())),
        (_, MultiRt::Dual(d)) => Ok(MultiRt::Dual(MultiDual::apply_unary(op, &d, total_arith))),
        (_, MultiRt::Vec(xs)) => Ok(MultiRt::Vec(
            xs.iter()
                .map(|d| MultiDual::apply_unary(op, d, total_arith))
                .collect(),
        )),
        _ => Err(TuneError(format!(
            "unsupported unary op `{}` for MultiRt",
            op.name()
        ))),
    }
}

fn eval_multi_binary(
    op: NirBinOp,
    lhs: MultiRt,
    rhs: MultiRt,
    n_params: usize,
) -> Result<MultiRt, TuneError> {
    if let (MultiRt::Usize(a), MultiRt::Usize(b)) = (&lhs, &rhs) {
        return Ok(MultiRt::Usize(eval_usize_binop(op, *a, *b)?));
    }
    if matches!(op, NirBinOp::Dot) {
        let a = lhs.as_vec()?;
        let b = rhs.as_vec()?;
        let mut acc = MultiDual::constant(0.0);
        for (x, y) in a.iter().zip(b.iter()) {
            let prod = MultiDual::apply_binary(NirBinOp::Mul, x, y, n_params);
            acc = MultiDual::apply_binary(NirBinOp::Add, &acc, &prod, n_params);
        }
        return Ok(MultiRt::Dual(acc));
    }
    if matches!(op, NirBinOp::VecIndex) {
        let xs = lhs.as_vec()?;
        let idx = rhs.as_dual()?.val;
        if xs.is_empty() {
            return Ok(MultiRt::Dual(MultiDual::constant(0.0)));
        }
        let i = (idx.floor() as isize).rem_euclid(xs.len() as isize) as usize;
        return Ok(MultiRt::Dual(xs[i].clone()));
    }
    match (lhs, rhs) {
        (MultiRt::Dual(a), MultiRt::Dual(b)) => {
            Ok(MultiRt::Dual(MultiDual::apply_binary(op, &a, &b, n_params)))
        }
        (MultiRt::Vec(xs), MultiRt::Dual(b)) => Ok(MultiRt::Vec(
            xs.iter()
                .map(|a| MultiDual::apply_binary(op, a, &b, n_params))
                .collect(),
        )),
        (MultiRt::Dual(a), MultiRt::Vec(ys)) => Ok(MultiRt::Vec(
            ys.iter()
                .map(|b| MultiDual::apply_binary(op, &a, b, n_params))
                .collect(),
        )),
        (MultiRt::Vec(xs), MultiRt::Vec(ys)) => Ok(MultiRt::Vec(
            xs.iter()
                .zip(ys.iter())
                .map(|(a, b)| MultiDual::apply_binary(op, a, b, n_params))
                .collect(),
        )),
        _ => Err(TuneError(format!(
            "binary op `{}` operand rank/type mismatch",
            op.name()
        ))),
    }
}

fn eval_multi_cmp(op: CmpOp, lhs: &MultiRt, rhs: &MultiRt) -> Result<bool, TuneError> {
    match (lhs, rhs) {
        (MultiRt::Usize(a), MultiRt::Usize(b)) => Ok(eval_cmp_u64(op, *a, *b)),
        (MultiRt::Dual(a), MultiRt::Dual(b)) => Ok(eval_cmp_f64(op, a.val, b.val)),
        (MultiRt::Bool(a), MultiRt::Bool(b)) => Ok(eval_cmp_bool(op, *a, *b)),
        (MultiRt::Usize(a), MultiRt::Dual(b)) => Ok(eval_cmp_f64(op, *a as f64, b.val)),
        (MultiRt::Dual(a), MultiRt::Usize(b)) => Ok(eval_cmp_f64(op, a.val, *b as f64)),
        _ => Err(TuneError(
            "comparison operands must be compatible scalars".into(),
        )),
    }
}

fn eval_multi_cast(val: MultiRt, target: &NirType) -> Result<MultiRt, TuneError> {
    match (val, target) {
        (MultiRt::Usize(u), NirType::Scalar(s)) if s.is_float() => {
            Ok(MultiRt::Dual(MultiDual::constant(u as f64)))
        }
        (MultiRt::Dual(d), NirType::Scalar(s)) if s.is_unsigned() => {
            Ok(MultiRt::Usize(d.val.max(0.0) as u64))
        }
        (MultiRt::Dual(d), NirType::Scalar(s)) if s.is_float() || s.is_signed_int() => {
            Ok(MultiRt::Dual(d))
        }
        (MultiRt::Bool(b), NirType::Scalar(s)) if s.is_unsigned() => {
            Ok(MultiRt::Usize(u64::from(b)))
        }
        (MultiRt::Bool(b), NirType::Scalar(s)) if s.is_float() => {
            Ok(MultiRt::Dual(MultiDual::constant(if b {
                1.0
            } else {
                0.0
            })))
        }
        (MultiRt::Usize(u), NirType::Scalar(s)) if s.is_unsigned() => Ok(MultiRt::Usize(u)),
        (v, _) => Err(TuneError(format!(
            "unsupported cast from `{v:?}` to `{}`",
            target.display_name()
        ))),
    }
}
