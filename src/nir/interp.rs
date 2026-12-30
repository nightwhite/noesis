//! Deterministic, fuel-metered `NIR` Reference Evaluator.
//!
//! Executes lowered `!N1` reflex `NirModule` capsules directly over their explicit
//! CFG/SSA basic blocks, preserving 100% bit-exact numerical parity with
//! [`crate::vm::NoesisVm`] (total arithmetic sanitization, broadcasting, lazy CFG
//! branching, inline `@Q8` Reflex Cells, and nested sequence generators).

use std::fmt;

use crate::ir::{sanitize_f64, Value};
use crate::nir::ir::{
    BlockId, NirBinOp, NirConst, NirInst, NirModule, NirOperand, NirTerminator, NirType,
    NirUnaryOp, ValueId,
};
use crate::sys::ast::{CmpOp, ScalarType};

/// Runtime error from [`NirInterp`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NirInterpError(pub String);

impl fmt::Display for NirInterpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "noesis nir interp error: {}", self.0)
    }
}

impl std::error::Error for NirInterpError {}

/// Per-cell execution telemetry recorded by [`NirInterp`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NirCellStats {
    pub cell_id: u16,
    pub row_hits: Vec<u64>,
    pub matvec_calls: u64,
}

/// Execution telemetry emitted by [`NirInterp::eval_reflex_traced`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NirExecStats {
    pub steps_executed: u64,
    pub fuel_limit: u64,
    pub blocks_visited: u64,
    pub branch_true_hits: u64,
    pub branch_false_hits: u64,
    pub cells: Vec<NirCellStats>,
}

/// Deterministic, fuel-metered reference interpreter for unified `NIR`.
pub struct NirInterp {
    pub fuel_limit: u64,
}

impl Default for NirInterp {
    fn default() -> Self {
        Self {
            fuel_limit: 1_000_000,
        }
    }
}

impl NirInterp {
    pub fn with_fuel(fuel_limit: u64) -> Self {
        Self { fuel_limit }
    }

    /// Evaluates a `!N1`-lowered [`NirModule`] capsule on `inputs`, returning its [`Value`].
    pub fn eval_reflex(&self, module: &NirModule, inputs: &[f64]) -> Result<Value, NirInterpError> {
        self.eval_reflex_traced(module, inputs).map(|(v, _)| v)
    }

    /// Evaluates a `!N1`-lowered [`NirModule`] capsule and returns `(Value, NirExecStats)`.
    pub fn eval_reflex_traced(
        &self,
        module: &NirModule,
        inputs: &[f64],
    ) -> Result<(Value, NirExecStats), NirInterpError> {
        let func = module
            .entry_function()
            .ok_or_else(|| NirInterpError("module has no entry function".to_string()))?;

        if inputs.len() != func.params.len() {
            return Err(NirInterpError(format!(
                "expected {} scalar inputs, got {}",
                func.params.len(),
                inputs.len()
            )));
        }

        let mut values: Vec<Option<RtVal>> = vec![None; func.value_types.len()];
        let mut slots: Vec<Option<RtVal>> = vec![None; func.slots.len()];
        for (param, &input) in func.params.iter().zip(inputs.iter()) {
            let v = if func.total_arith {
                sanitize_f64(input)
            } else {
                input
            };
            values[param.value.0 as usize] = Some(RtVal::F64(v));
        }

        let mut cell_stats: Vec<NirCellStats> = module
            .cells
            .iter()
            .map(|c| NirCellStats {
                cell_id: c.id,
                row_hits: vec![0; usize::from(c.rows)],
                matvec_calls: 0,
            })
            .collect();

        let mut cur_bb = BlockId(0);
        let mut steps_executed: u64 = 0;
        let mut blocks_visited: u64 = 0;
        let mut branch_true_hits: u64 = 0;
        let mut branch_false_hits: u64 = 0;

        let burn = |steps: &mut u64, cost: u64| -> Result<(), NirInterpError> {
            *steps = steps.saturating_add(cost);
            if *steps > self.fuel_limit {
                Err(NirInterpError(format!(
                    "fuel limit exceeded ({} > {})",
                    *steps, self.fuel_limit
                )))
            } else {
                Ok(())
            }
        };

        loop {
            let block = func.blocks.get(cur_bb.0 as usize).ok_or_else(|| {
                NirInterpError(format!("basic block bb{} out of bounds", cur_bb.0))
            })?;
            blocks_visited += 1;

            for inst in &block.insts {
                burn(&mut steps_executed, 1)?;
                match inst {
                    NirInst::Copy { dst, src } => {
                        let mut v = eval_operand(*src, &values, func.total_arith)?;
                        if func.total_arith {
                            if let RtVal::F64(x) = v {
                                v = RtVal::F64(sanitize_f64(x));
                            }
                        }
                        values[dst.0 as usize] = Some(v);
                    }
                    NirInst::SlotLoad { dst, slot } => {
                        let v = slots
                            .get(slot.0 as usize)
                            .and_then(|s| s.clone())
                            .ok_or_else(|| {
                                NirInterpError(format!("uninitialized slot $s{}", slot.0))
                            })?;
                        values[dst.0 as usize] = Some(v);
                    }
                    NirInst::SlotStore { slot, value } => {
                        let v = eval_operand(*value, &values, func.total_arith)?;
                        let entry = slots.get_mut(slot.0 as usize).ok_or_else(|| {
                            NirInterpError(format!("slot $s{} out of bounds", slot.0))
                        })?;
                        *entry = Some(v);
                    }
                    NirInst::UnaryOp { dst, op, src } => {
                        let v = eval_operand(*src, &values, func.total_arith)?;
                        let res = eval_unary(*op, v, func.total_arith)?;
                        values[dst.0 as usize] = Some(res);
                    }
                    NirInst::BinOp { dst, op, lhs, rhs } => {
                        let a = eval_operand(*lhs, &values, func.total_arith)?;
                        let b = eval_operand(*rhs, &values, func.total_arith)?;
                        let res = eval_binary(*op, a, b, func.total_arith)?;
                        values[dst.0 as usize] = Some(res);
                    }
                    NirInst::Clamp { dst, x, lo, hi } => {
                        let xv = eval_operand(*x, &values, func.total_arith)?
                            .as_f64()
                            .ok_or_else(|| {
                                NirInterpError("clamp expects scalar operand".to_string())
                            })?;
                        let lov = eval_operand(*lo, &values, func.total_arith)?
                            .as_f64()
                            .ok_or_else(|| {
                                NirInterpError("clamp expects scalar lower bound".to_string())
                            })?;
                        let hiv = eval_operand(*hi, &values, func.total_arith)?
                            .as_f64()
                            .ok_or_else(|| {
                                NirInterpError("clamp expects scalar upper bound".to_string())
                            })?;
                        let (min_b, max_b) = if lov <= hiv { (lov, hiv) } else { (hiv, lov) };
                        let out = if func.total_arith {
                            sanitize_f64(xv.clamp(min_b, max_b))
                        } else {
                            xv.clamp(min_b, max_b)
                        };
                        values[dst.0 as usize] = Some(RtVal::F64(out));
                    }
                    NirInst::Cmp { dst, op, lhs, rhs } => {
                        let a = eval_operand(*lhs, &values, func.total_arith)?;
                        let b = eval_operand(*rhs, &values, func.total_arith)?;
                        let cond = eval_cmp(*op, a, b)?;
                        values[dst.0 as usize] = Some(RtVal::Bool(cond));
                    }
                    NirInst::Select {
                        dst,
                        cond,
                        on_true,
                        on_false,
                    } => {
                        let c = eval_operand(*cond, &values, func.total_arith)?
                            .as_bool()
                            .ok_or_else(|| {
                                NirInterpError("select expects bool condition".to_string())
                            })?;
                        let chosen = if c {
                            eval_operand(*on_true, &values, func.total_arith)?
                        } else {
                            eval_operand(*on_false, &values, func.total_arith)?
                        };
                        values[dst.0 as usize] = Some(chosen);
                    }
                    NirInst::Cast { dst, src } => {
                        let v = eval_operand(*src, &values, func.total_arith)?;
                        let target_ty = &func.value_types[dst.0 as usize];
                        let casted = eval_cast(v, target_ty, func.total_arith)?;
                        values[dst.0 as usize] = Some(casted);
                    }
                    NirInst::CellLookup {
                        dst,
                        cell_id,
                        row_index,
                    } => {
                        burn(&mut steps_executed, 1)?;
                        let idx_val = eval_operand(*row_index, &values, func.total_arith)?
                            .as_f64()
                            .ok_or_else(|| {
                                NirInterpError("cell_lookup expects scalar row index".to_string())
                            })?;
                        let cell_pos = module
                            .cells
                            .iter()
                            .position(|c| c.id == *cell_id)
                            .ok_or_else(|| {
                                NirInterpError(format!("reflex cell ~{cell_id} not found"))
                            })?;
                        let cell = &module.cells[cell_pos];
                        let rows = usize::from(cell.rows);
                        let raw_idx = idx_val.floor() as isize;
                        let row = raw_idx.rem_euclid(rows as isize) as usize;
                        cell_stats[cell_pos].row_hits[row] += 1;
                        values[dst.0 as usize] = Some(RtVal::Vec(cell.decode_row(row)));
                    }
                    NirInst::CellMatVec {
                        dst,
                        cell_id,
                        vector,
                    } => {
                        burn(&mut steps_executed, 3)?;
                        let vec_val = eval_operand(*vector, &values, func.total_arith)?;
                        let xs = vec_val.as_vec().ok_or_else(|| {
                            NirInterpError("cell_matvec expects 1D vector operand".to_string())
                        })?;
                        let cell_pos = module
                            .cells
                            .iter()
                            .position(|c| c.id == *cell_id)
                            .ok_or_else(|| {
                                NirInterpError(format!("reflex cell ~{cell_id} not found"))
                            })?;
                        cell_stats[cell_pos].matvec_calls += 1;
                        values[dst.0 as usize] =
                            Some(RtVal::Vec(module.cells[cell_pos].mat_vec(xs)));
                    }
                    NirInst::VecPack { dst, items } => {
                        let mut out = Vec::with_capacity(items.len());
                        for item in items {
                            let s = eval_operand(*item, &values, func.total_arith)?
                                .as_f64()
                                .ok_or_else(|| {
                                    NirInterpError("vec_pack items must be scalars".to_string())
                                })?;
                            out.push(s);
                        }
                        values[dst.0 as usize] = Some(RtVal::Vec(out));
                    }
                    NirInst::SeqBufNew { slot, capacity } => {
                        let entry = slots.get_mut(slot.0 as usize).ok_or_else(|| {
                            NirInterpError(format!("slot $s{} out of bounds", slot.0))
                        })?;
                        *entry = Some(RtVal::SeqBuf {
                            scalars: Vec::with_capacity(usize::from(*capacity)),
                            vecs: Vec::new(),
                        });
                    }
                    NirInst::SeqBufPush { slot, elem } => {
                        let val = eval_operand(*elem, &values, func.total_arith)?;
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .and_then(Option::as_mut)
                            .ok_or_else(|| {
                                NirInterpError(format!("uninitialized seq_buf slot $s{}", slot.0))
                            })?;
                        let RtVal::SeqBuf { scalars, vecs } = entry else {
                            return Err(NirInterpError(format!(
                                "slot $s{} is not a seq_buf",
                                slot.0
                            )));
                        };
                        match val {
                            RtVal::F64(s) => {
                                if !vecs.is_empty() {
                                    return Err(NirInterpError(
                                        "inconsistent element type inside generator".to_string(),
                                    ));
                                }
                                scalars.push(s);
                            }
                            RtVal::Vec(v) => {
                                if !scalars.is_empty() {
                                    return Err(NirInterpError(
                                        "inconsistent element type inside generator".to_string(),
                                    ));
                                }
                                vecs.push(v);
                            }
                            RtVal::Seq(_) => {
                                return Err(NirInterpError(
                                    "nested Seq above rank-2 is not supported".to_string(),
                                ));
                            }
                            _ => {
                                return Err(NirInterpError(
                                    "unsupported element type in seq_buf_push".to_string(),
                                ));
                            }
                        }
                    }
                    NirInst::SeqBufFinish { dst, slot } => {
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .and_then(Option::take)
                            .ok_or_else(|| {
                                NirInterpError(format!("uninitialized seq_buf slot $s{}", slot.0))
                            })?;
                        let RtVal::SeqBuf { scalars, vecs } = entry else {
                            return Err(NirInterpError(format!(
                                "slot $s{} is not a seq_buf",
                                slot.0
                            )));
                        };
                        let result = if !vecs.is_empty() {
                            RtVal::Seq(vecs)
                        } else {
                            RtVal::Vec(scalars)
                        };
                        values[dst.0 as usize] = Some(result);
                    }
                    other => {
                        return Err(NirInterpError(format!(
                            "instruction `{other:?}` is not supported in reflex evaluator"
                        )));
                    }
                }
            }

            burn(&mut steps_executed, 1)?;
            match &block.terminator {
                NirTerminator::Jump(target) => {
                    cur_bb = *target;
                }
                NirTerminator::CondBranch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let c = eval_operand(*cond, &values, func.total_arith)?
                        .as_bool()
                        .ok_or_else(|| {
                            NirInterpError("cond_branch condition must be bool".to_string())
                        })?;
                    if c {
                        branch_true_hits += 1;
                        cur_bb = *then_bb;
                    } else {
                        branch_false_hits += 1;
                        cur_bb = *else_bb;
                    }
                }
                NirTerminator::Return(Some(op)) => {
                    let rv = eval_operand(*op, &values, func.total_arith)?;
                    let val = rv.into_value()?;
                    let stats = NirExecStats {
                        steps_executed,
                        fuel_limit: self.fuel_limit,
                        blocks_visited,
                        branch_true_hits,
                        branch_false_hits,
                        cells: cell_stats,
                    };
                    return Ok((val, stats));
                }
                NirTerminator::Return(None) => {
                    let stats = NirExecStats {
                        steps_executed,
                        fuel_limit: self.fuel_limit,
                        blocks_visited,
                        branch_true_hits,
                        branch_false_hits,
                        cells: cell_stats,
                    };
                    return Ok((Value::Scalar(0.0), stats));
                }
                NirTerminator::Unreachable => {
                    return Err(NirInterpError("reached unreachable terminator".to_string()));
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
enum RtVal {
    F64(f64),
    Usize(u64),
    Bool(bool),
    Vec(Vec<f64>),
    Seq(Vec<Vec<f64>>),
    SeqBuf {
        scalars: Vec<f64>,
        vecs: Vec<Vec<f64>>,
    },
}

impl RtVal {
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(x) => Some(*x),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_vec(&self) -> Option<&[f64]> {
        match self {
            Self::Vec(v) => Some(v),
            _ => None,
        }
    }

    fn into_value(self) -> Result<Value, NirInterpError> {
        match self {
            Self::F64(x) => Ok(Value::Scalar(x)),
            Self::Vec(xs) => Ok(Value::Vec(xs)),
            Self::Seq(rows) => Ok(Value::Seq(rows)),
            other => Err(NirInterpError(format!(
                "cannot convert `{other:?}` into reflex Value"
            ))),
        }
    }
}

fn eval_operand(
    op: NirOperand,
    values: &[Option<RtVal>],
    total_arith: bool,
) -> Result<RtVal, NirInterpError> {
    match op {
        NirOperand::Value(ValueId(id)) => values
            .get(id as usize)
            .and_then(|v| v.clone())
            .ok_or_else(|| NirInterpError(format!("uninitialized SSA value %v{id}"))),
        NirOperand::Const(c) => Ok(match c {
            NirConst::F64(v) => RtVal::F64(if total_arith { sanitize_f64(v) } else { v }),
            NirConst::F32(v) => {
                let d = f64::from(v);
                RtVal::F64(if total_arith { sanitize_f64(d) } else { d })
            }
            NirConst::F16(bits) => {
                let d = f64::from(crate::sys::ast::f16_bits_to_f32(bits));
                RtVal::F64(if total_arith { sanitize_f64(d) } else { d })
            }
            NirConst::BF16(bits) => {
                let d = f64::from(crate::sys::ast::bf16_bits_to_f32(bits));
                RtVal::F64(if total_arith { sanitize_f64(d) } else { d })
            }
            NirConst::Usize(v) => RtVal::Usize(v),
            NirConst::Bool(b) => RtVal::Bool(b),
            NirConst::I8(v) => RtVal::F64(f64::from(v)),
            NirConst::I16(v) => RtVal::F64(f64::from(v)),
            NirConst::I32(v) => RtVal::F64(f64::from(v)),
            NirConst::I64(v) => RtVal::F64(v as f64),
            NirConst::I128(v) => RtVal::F64(v as f64),
            NirConst::U8(v) => RtVal::Usize(u64::from(v)),
            NirConst::U16(v) => RtVal::Usize(u64::from(v)),
            NirConst::U32(v) => RtVal::Usize(u64::from(v)),
            NirConst::U64(v) => RtVal::Usize(v),
            NirConst::U128(v) => RtVal::Usize(v as u64),
        }),
    }
}

fn eval_unary(op: NirUnaryOp, val: RtVal, total_arith: bool) -> Result<RtVal, NirInterpError> {
    let apply_f64 = |x: f64| -> f64 {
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
            NirUnaryOp::Tanh => x.tanh(),
            NirUnaryOp::Sin => x.sin(),
            NirUnaryOp::Cos => x.cos(),
            NirUnaryOp::Exp => {
                if total_arith {
                    x.clamp(-80.0, 80.0).exp()
                } else {
                    x.exp()
                }
            }
            NirUnaryOp::Floor => x.floor(),
            NirUnaryOp::ArgMax
            | NirUnaryOp::Sum
            | NirUnaryOp::Not
            | NirUnaryOp::Popcnt
            | NirUnaryOp::Clz
            | NirUnaryOp::Ctz
            | NirUnaryOp::Bswap
            | NirUnaryOp::Bitrev => x,
        };
        if total_arith {
            sanitize_f64(raw)
        } else {
            raw
        }
    };

    match (op, val) {
        (NirUnaryOp::ArgMax, RtVal::Vec(xs)) => {
            let mut best_idx = 0usize;
            let mut best_val = f64::NEG_INFINITY;
            for (idx, &v) in xs.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
            }
            Ok(RtVal::F64(best_idx as f64))
        }
        (NirUnaryOp::ArgMax, _) => Err(NirInterpError("argmax expects Vec operand".to_string())),
        (NirUnaryOp::Sum, RtVal::Vec(xs)) => {
            let s: f64 = xs.iter().copied().sum();
            Ok(RtVal::F64(if total_arith { sanitize_f64(s) } else { s }))
        }
        (NirUnaryOp::Sum, _) => Err(NirInterpError("sum expects Vec operand".to_string())),
        (NirUnaryOp::Not, RtVal::Bool(b)) => Ok(RtVal::Bool(!b)),
        (NirUnaryOp::Popcnt, RtVal::Usize(u)) => Ok(RtVal::Usize(u64::from(u.count_ones()))),
        (NirUnaryOp::Clz, RtVal::Usize(u)) => Ok(RtVal::Usize(u64::from(u.leading_zeros()))),
        (NirUnaryOp::Ctz, RtVal::Usize(u)) => Ok(RtVal::Usize(u64::from(u.trailing_zeros()))),
        (NirUnaryOp::Bswap, RtVal::Usize(u)) => Ok(RtVal::Usize(u.swap_bytes())),
        (NirUnaryOp::Bitrev, RtVal::Usize(u)) => Ok(RtVal::Usize(u.reverse_bits())),
        (_, RtVal::F64(x)) => Ok(RtVal::F64(apply_f64(x))),
        (_, RtVal::Vec(xs)) => Ok(RtVal::Vec(xs.into_iter().map(apply_f64).collect())),
        _ => Err(NirInterpError(format!(
            "unsupported unary op `{}` for runtime value",
            op.name()
        ))),
    }
}

fn eval_binary(
    op: NirBinOp,
    lhs: RtVal,
    rhs: RtVal,
    total_arith: bool,
) -> Result<RtVal, NirInterpError> {
    // Integer induction-variable arithmetic (`usize`)
    if let (RtVal::Usize(a), RtVal::Usize(b)) = (&lhs, &rhs) {
        let out = match op {
            NirBinOp::Add => a.wrapping_add(*b),
            NirBinOp::Sub => a.wrapping_sub(*b),
            NirBinOp::Mul => a.wrapping_mul(*b),
            NirBinOp::Div => {
                if *b == 0 {
                    0
                } else {
                    a / b
                }
            }
            NirBinOp::Rem => {
                if *b == 0 {
                    0
                } else {
                    a % b
                }
            }
            NirBinOp::Min => (*a).min(*b),
            NirBinOp::Max => (*a).max(*b),
            NirBinOp::And => a & b,
            NirBinOp::Or => a | b,
            NirBinOp::Xor => a ^ b,
            NirBinOp::Shl => a.wrapping_shl(*b as u32),
            NirBinOp::Shr => a.wrapping_shr(*b as u32),
            NirBinOp::Rotl => a.rotate_left(*b as u32),
            NirBinOp::Rotr => a.rotate_right(*b as u32),
            NirBinOp::AddSat => a.saturating_add(*b),
            NirBinOp::SubSat => a.saturating_sub(*b),
            NirBinOp::MulHi => ((u128::from(*a) * u128::from(*b)) >> 64) as u64,
            _ => {
                return Err(NirInterpError(format!(
                    "unsupported usize binary op `{}`",
                    op.name()
                )));
            }
        };
        return Ok(RtVal::Usize(out));
    }

    if matches!(op, NirBinOp::Dot) {
        let a = lhs
            .as_vec()
            .ok_or_else(|| NirInterpError("dot expects Vec lhs".to_string()))?;
        let b = rhs
            .as_vec()
            .ok_or_else(|| NirInterpError("dot expects Vec rhs".to_string()))?;
        let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        return Ok(RtVal::F64(if total_arith {
            sanitize_f64(dot)
        } else {
            dot
        }));
    }

    if matches!(op, NirBinOp::VecIndex) {
        let xs = lhs
            .as_vec()
            .ok_or_else(|| NirInterpError("vec_index expects Vec lhs".to_string()))?;
        let idx = rhs
            .as_f64()
            .ok_or_else(|| NirInterpError("vec_index expects Scalar rhs".to_string()))?;
        if xs.is_empty() {
            return Ok(RtVal::F64(0.0));
        }
        let i = (idx.floor() as isize).rem_euclid(xs.len() as isize) as usize;
        return Ok(RtVal::F64(xs[i]));
    }

    let apply = |a: f64, b: f64| -> f64 {
        let raw = match op {
            NirBinOp::Add => a + b,
            NirBinOp::Sub => a - b,
            NirBinOp::Mul => a * b,
            NirBinOp::Div => {
                if total_arith && b == 0.0 {
                    0.0
                } else {
                    a / b
                }
            }
            NirBinOp::Rem => {
                if total_arith && b == 0.0 {
                    0.0
                } else {
                    a % b
                }
            }
            NirBinOp::EuclidMod => {
                let m = b.abs();
                if m == 0.0 {
                    0.0
                } else {
                    let r = a.rem_euclid(m);
                    if r >= m {
                        0.0
                    } else {
                        r
                    }
                }
            }
            NirBinOp::Pow => {
                if total_arith && a < 0.0 && b.fract() != 0.0 {
                    0.0
                } else {
                    a.powf(b)
                }
            }
            NirBinOp::Min => a.min(b),
            NirBinOp::Max => a.max(b),
            NirBinOp::Atan2 => a.atan2(b),
            NirBinOp::GtFloat => {
                if a > b {
                    1.0
                } else {
                    0.0
                }
            }
            NirBinOp::LtFloat => {
                if a < b {
                    1.0
                } else {
                    0.0
                }
            }
            NirBinOp::And
            | NirBinOp::Or
            | NirBinOp::Xor
            | NirBinOp::Shl
            | NirBinOp::Shr
            | NirBinOp::Rotl
            | NirBinOp::Rotr
            | NirBinOp::AddSat
            | NirBinOp::SubSat
            | NirBinOp::MulHi
            | NirBinOp::Dot
            | NirBinOp::VecIndex => 0.0,
        };
        if total_arith {
            sanitize_f64(raw)
        } else {
            raw
        }
    };

    match (lhs, rhs) {
        (RtVal::F64(a), RtVal::F64(b)) => Ok(RtVal::F64(apply(a, b))),
        (RtVal::Vec(xs), RtVal::F64(b)) => {
            Ok(RtVal::Vec(xs.into_iter().map(|a| apply(a, b)).collect()))
        }
        (RtVal::F64(a), RtVal::Vec(ys)) => {
            Ok(RtVal::Vec(ys.into_iter().map(|b| apply(a, b)).collect()))
        }
        (RtVal::Vec(xs), RtVal::Vec(ys)) => Ok(RtVal::Vec(
            xs.into_iter().zip(ys).map(|(a, b)| apply(a, b)).collect(),
        )),
        _ => Err(NirInterpError(format!(
            "binary op `{}` operand rank/type mismatch",
            op.name()
        ))),
    }
}

fn eval_cmp(op: CmpOp, lhs: RtVal, rhs: RtVal) -> Result<bool, NirInterpError> {
    match (lhs, rhs) {
        (RtVal::Usize(a), RtVal::Usize(b)) => Ok(match op {
            CmpOp::Eq => a == b,
            CmpOp::Ne => a != b,
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
        }),
        (RtVal::F64(a), RtVal::F64(b)) => Ok(match op {
            CmpOp::Eq => a == b,
            CmpOp::Ne => a != b,
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
        }),
        (RtVal::Bool(a), RtVal::Bool(b)) => Ok(match op {
            CmpOp::Eq => a == b,
            CmpOp::Ne => a != b,
            CmpOp::Lt => !a && b,
            CmpOp::Le => !a || b,
            CmpOp::Gt => a && !b,
            CmpOp::Ge => a || !b,
        }),
        _ => Err(NirInterpError(
            "comparison operands must be matching scalar types".to_string(),
        )),
    }
}

fn eval_cast(val: RtVal, target: &NirType, total_arith: bool) -> Result<RtVal, NirInterpError> {
    match (val, target) {
        (RtVal::Usize(u), NirType::Scalar(ScalarType::F64 | ScalarType::F32)) => {
            let f = u as f64;
            Ok(RtVal::F64(if total_arith { sanitize_f64(f) } else { f }))
        }
        (RtVal::F64(x), NirType::Scalar(ScalarType::Usize)) => Ok(RtVal::Usize(x as u64)),
        (RtVal::F64(x), NirType::Scalar(ScalarType::F64 | ScalarType::F32)) => {
            Ok(RtVal::F64(if total_arith { sanitize_f64(x) } else { x }))
        }
        (RtVal::Bool(b), NirType::Scalar(ScalarType::Usize)) => Ok(RtVal::Usize(u64::from(b))),
        (RtVal::Bool(b), NirType::Scalar(ScalarType::F64 | ScalarType::F32)) => {
            Ok(RtVal::F64(if b { 1.0 } else { 0.0 }))
        }
        (v, _) => Err(NirInterpError(format!(
            "unsupported cast from `{v:?}` to `{}`",
            target.display_name()
        ))),
    }
}
