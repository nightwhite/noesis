//! Deterministic, fuel-metered Noesis Virtual Machine + Heuristic Learning Telemetry.
//!
//! Designed specifically for inner-loop Agentic Program Synthesis:
//! - 100% total arithmetic (zero panics, zero NaNs, zero undefined behavior on random mutations).
//! - Hard deterministic fuel budget.
//! - Built-in execution telemetry (`ExecTrace`) exposing register value bounds,
//!   branch entropy, Reflex Cell row-hit histograms, and behavioral digests.

use crate::ir::{sanitize_f64, BinaryOp, Expr, Module, UnaryOp, Value};

#[derive(Debug, Clone, PartialEq)]
pub struct VmError(pub String);

impl std::fmt::Display for VmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "noesis vm error: {}", self.0)
    }
}

impl std::error::Error for VmError {}

/// Telemetry statistics for a single SSA register (`r0..rK`).
#[derive(Debug, Clone, PartialEq)]
pub struct RegTelemetry {
    pub reg: u16,
    pub kind: &'static str,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub l2_norm: f64,
}

/// Telemetry statistics for an inline `@Q8` Reflex Cell (`~<id>`).
#[derive(Debug, Clone, PartialEq)]
pub struct CellTelemetry {
    pub cell_id: u16,
    pub rows: u16,
    pub cols: u16,
    pub row_hits: Vec<u64>,
    pub matvec_calls: u64,
}

/// Machine-readable execution trace emitted for upstream Coding Agents during
/// Heuristic Learning (HL) search iterations.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecTrace {
    pub fuel_used: u64,
    pub fuel_limit: u64,
    pub static_fuel_bound: u64,
    pub topology_digest: u64,
    pub behavioral_digest: u64,
    pub branch_true_hits: u64,
    pub branch_false_hits: u64,
    pub registers: Vec<RegTelemetry>,
    pub cells: Vec<CellTelemetry>,
}

impl ExecTrace {
    /// Formats telemetry as compact single-object JSON for direct ingestion by Coding Agents.
    pub fn to_json(&self) -> String {
        let mut regs_json = Vec::with_capacity(self.registers.len());
        for r in &self.registers {
            regs_json.push(format!(
                "{{\"reg\":\"r{}\",\"kind\":\"{}\",\"min\":{:.6},\"max\":{:.6},\"mean\":{:.6},\"l2\":{:.6}}}",
                r.reg, r.kind, r.min, r.max, r.mean, r.l2_norm
            ));
        }
        let mut cells_json = Vec::with_capacity(self.cells.len());
        for c in &self.cells {
            let hits: Vec<String> = c.row_hits.iter().map(u64::to_string).collect();
            cells_json.push(format!(
                "{{\"cell\":\"~{}\",\"shape\":[{},{}],\"row_hits\":[{}],\"matvec_calls\":{}}}",
                c.cell_id,
                c.rows,
                c.cols,
                hits.join(","),
                c.matvec_calls
            ));
        }
        format!(
            "{{\"fuel_used\":{},\"fuel_limit\":{},\"static_fuel_bound\":{},\"topology_digest\":\"0x{:016x}\",\"behavioral_digest\":\"0x{:016x}\",\"branch_hits\":[{},{}],\"registers\":[{}],\"cells\":[{}]}}",
            self.fuel_used,
            self.fuel_limit,
            self.static_fuel_bound,
            self.topology_digest,
            self.behavioral_digest,
            self.branch_true_hits,
            self.branch_false_hits,
            regs_json.join(","),
            cells_json.join(",")
        )
    }
}

pub struct NoesisVm {
    pub fuel_limit: u64,
}

impl Default for NoesisVm {
    fn default() -> Self {
        Self {
            fuel_limit: 1_000_000,
        }
    }
}

impl NoesisVm {
    pub fn with_fuel(fuel_limit: u64) -> Self {
        Self { fuel_limit }
    }

    /// Executes a `Module` on `inputs` (`f64` slice of length `module.in_arity`),
    /// returning both the deterministic `Value` and `ExecTrace` telemetry.
    pub fn eval_traced(
        &self,
        module: &Module,
        inputs: &[f64],
    ) -> Result<(Value, ExecTrace), VmError> {
        if inputs.len() != usize::from(module.in_arity) {
            return Err(VmError(format!(
                "expected {} scalar inputs, got {}",
                module.in_arity,
                inputs.len()
            )));
        }

        let mut regs: Vec<Value> = Vec::with_capacity(inputs.len() + module.bindings.len());
        for &v in inputs {
            regs.push(Value::Scalar(sanitize_f64(v)));
        }

        let mut ctx = EvalCtx {
            module,
            regs,
            loop_vars: [0.0; 8],
            active_loop_depth: 0,
            fuel_used: 0,
            fuel_limit: self.fuel_limit,
            branch_true: 0,
            branch_false: 0,
            cell_stats: module
                .cells
                .iter()
                .map(|c| CellTelemetry {
                    cell_id: c.id,
                    rows: c.rows,
                    cols: c.cols,
                    row_hits: vec![0; usize::from(c.rows)],
                    matvec_calls: 0,
                })
                .collect(),
        };

        for binding in &module.bindings {
            let val = ctx.eval_expr(binding)?;
            ctx.regs.push(val);
        }

        let output = ctx.eval_expr(&module.output)?;
        let behavioral_digest = output.behavioral_digest();

        let reg_telemetry = ctx
            .regs
            .iter()
            .enumerate()
            .map(|(idx, val)| summarize_value(idx as u16, val))
            .collect();

        let trace = ExecTrace {
            fuel_used: ctx.fuel_used,
            fuel_limit: ctx.fuel_limit,
            static_fuel_bound: module.static_fuel_bound(),
            topology_digest: module.topology_digest(),
            behavioral_digest,
            branch_true_hits: ctx.branch_true,
            branch_false_hits: ctx.branch_false,
            registers: reg_telemetry,
            cells: ctx.cell_stats,
        };

        Ok((output, trace))
    }

    /// Fast execution entry point without formatting telemetry strings.
    pub fn eval(&self, module: &Module, inputs: &[f64]) -> Result<Value, VmError> {
        self.eval_traced(module, inputs).map(|(v, _)| v)
    }
}

struct EvalCtx<'a> {
    module: &'a Module,
    regs: Vec<Value>,
    loop_vars: [f64; 8],
    active_loop_depth: u8,
    fuel_used: u64,
    fuel_limit: u64,
    branch_true: u64,
    branch_false: u64,
    cell_stats: Vec<CellTelemetry>,
}

impl<'a> EvalCtx<'a> {
    #[inline]
    fn burn(&mut self, cost: u64) -> Result<(), VmError> {
        self.fuel_used = self.fuel_used.saturating_add(cost);
        if self.fuel_used > self.fuel_limit {
            Err(VmError(format!(
                "fuel limit exceeded ({} > {})",
                self.fuel_used, self.fuel_limit
            )))
        } else {
            Ok(())
        }
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<Value, VmError> {
        self.burn(1)?;
        match expr {
            Expr::Const(v) => Ok(Value::Scalar(sanitize_f64(*v))),
            Expr::Reg(r) => self
                .regs
                .get(usize::from(*r))
                .cloned()
                .ok_or_else(|| VmError(format!("register r{r} out of bounds"))),
            Expr::LoopVar(d) => Ok(Value::Scalar(self.loop_vars[usize::from(*d)])),
            Expr::Unary(op, arg) => {
                let v = self.eval_expr(arg)?;
                eval_unary(*op, v)
            }
            Expr::Binary(op, lhs, rhs) => {
                let a = self.eval_expr(lhs)?;
                let b = self.eval_expr(rhs)?;
                eval_binary(*op, a, b)
            }
            Expr::Clamp(x, lo, hi) => {
                let xv = self
                    .eval_expr(x)?
                    .as_scalar()
                    .ok_or_else(|| VmError("`K` (clamp) expects scalar operands".to_string()))?;
                let lov = self
                    .eval_expr(lo)?
                    .as_scalar()
                    .ok_or_else(|| VmError("`K` (clamp) expects scalar lower bound".to_string()))?;
                let hiv = self
                    .eval_expr(hi)?
                    .as_scalar()
                    .ok_or_else(|| VmError("`K` (clamp) expects scalar upper bound".to_string()))?;
                let (min_b, max_b) = if lov <= hiv { (lov, hiv) } else { (hiv, lov) };
                Ok(Value::Scalar(sanitize_f64(xv.clamp(min_b, max_b))))
            }
            Expr::Select(cond, t_expr, f_expr) => {
                let c = self.eval_expr(cond)?.as_scalar().ok_or_else(|| {
                    VmError("`?` (select) condition must evaluate to scalar".to_string())
                })?;
                if c > 0.0 {
                    self.branch_true += 1;
                    self.eval_expr(t_expr)
                } else {
                    self.branch_false += 1;
                    self.eval_expr(f_expr)
                }
            }
            Expr::Lookup { cell_id, index } => {
                self.burn(1)?;
                let idx_val = self.eval_expr(index)?.as_scalar().ok_or_else(|| {
                    VmError("`L` (lookup) row index must evaluate to scalar".to_string())
                })?;
                let cell_pos = self
                    .module
                    .cells
                    .iter()
                    .position(|c| c.id == *cell_id)
                    .ok_or_else(|| VmError(format!("reflex cell ~{cell_id} not found")))?;
                let cell = &self.module.cells[cell_pos];
                let rows = usize::from(cell.rows);
                let raw_idx = idx_val.floor() as isize;
                let row = raw_idx.rem_euclid(rows as isize) as usize;
                self.cell_stats[cell_pos].row_hits[row] += 1;
                Ok(Value::Vec(cell.decode_row(row)))
            }
            Expr::MatVec { cell_id, vector } => {
                self.burn(3)?;
                let vec_val = self.eval_expr(vector)?;
                let xs = vec_val.as_vec().ok_or_else(|| {
                    VmError("`W` (matvec) expects a 1D vector operand".to_string())
                })?;
                let cell_pos = self
                    .module
                    .cells
                    .iter()
                    .position(|c| c.id == *cell_id)
                    .ok_or_else(|| VmError(format!("reflex cell ~{cell_id} not found")))?;
                self.cell_stats[cell_pos].matvec_calls += 1;
                Ok(Value::Vec(self.module.cells[cell_pos].mat_vec(xs)))
            }
            Expr::VecPack(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let s = self.eval_expr(item)?.as_scalar().ok_or_else(|| {
                        VmError("`V` (vecpack) elements must be scalars".to_string())
                    })?;
                    out.push(s);
                }
                Ok(Value::Vec(out))
            }
            Expr::Generate { count, body } => {
                let n = usize::from(*count);
                let mut scalars: Vec<f64> = Vec::new();
                let mut vecs: Vec<Vec<f64>> = Vec::new();
                let slot = self.active_loop_depth;
                let prev = self.loop_vars[usize::from(slot)];
                self.active_loop_depth += 1;

                let res: Result<(), VmError> = (|| {
                    for i in 0..n {
                        self.loop_vars[usize::from(slot)] = i as f64;
                        match self.eval_expr(body)? {
                            Value::Scalar(s) => {
                                if !vecs.is_empty() {
                                    return Err(VmError(
                                        "inconsistent element type inside `G` generator"
                                            .to_string(),
                                    ));
                                }
                                scalars.push(s);
                            }
                            Value::Vec(v) => {
                                if !scalars.is_empty() {
                                    return Err(VmError(
                                        "inconsistent element type inside `G` generator"
                                            .to_string(),
                                    ));
                                }
                                vecs.push(v);
                            }
                            Value::Seq(_) => {
                                return Err(VmError(
                                    "nested `Seq` output above rank-2 is not supported in v1"
                                        .to_string(),
                                ));
                            }
                        }
                    }
                    Ok(())
                })();

                self.active_loop_depth -= 1;
                self.loop_vars[usize::from(slot)] = prev;
                res?;

                if !vecs.is_empty() {
                    Ok(Value::Seq(vecs))
                } else {
                    Ok(Value::Vec(scalars))
                }
            }
        }
    }
}

fn eval_unary(op: UnaryOp, val: Value) -> Result<Value, VmError> {
    let apply_scalar = |x: f64| -> f64 {
        sanitize_f64(match op {
            UnaryOp::Neg => -x,
            UnaryOp::Abs => x.abs(),
            UnaryOp::Sqrt => x.max(0.0).sqrt(),
            UnaryOp::Tanh => x.tanh(),
            UnaryOp::Sin => x.sin(),
            UnaryOp::Cos => x.cos(),
            UnaryOp::Exp => x.clamp(-80.0, 80.0).exp(),
            UnaryOp::Floor => x.floor(),
            UnaryOp::ArgMax | UnaryOp::Sum => x,
        })
    };

    match (op, val) {
        (UnaryOp::ArgMax, Value::Vec(xs)) => {
            let mut best_idx = 0usize;
            let mut best_val = f64::NEG_INFINITY;
            for (idx, &v) in xs.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
            }
            Ok(Value::Scalar(best_idx as f64))
        }
        (UnaryOp::ArgMax, _) => Err(VmError("`R` (argmax) expects a Vec operand".to_string())),
        (UnaryOp::Sum, Value::Vec(xs)) => {
            let s: f64 = xs.iter().copied().sum();
            Ok(Value::Scalar(sanitize_f64(s)))
        }
        (UnaryOp::Sum, _) => Err(VmError("`Z` (sum) expects a Vec operand".to_string())),
        (_, Value::Scalar(x)) => Ok(Value::Scalar(apply_scalar(x))),
        (_, Value::Vec(xs)) => Ok(Value::Vec(xs.into_iter().map(apply_scalar).collect())),
        (_, Value::Seq(_)) => Err(VmError(
            "unary op not supported directly on Seq".to_string(),
        )),
    }
}

fn eval_binary(op: BinaryOp, lhs: Value, rhs: Value) -> Result<Value, VmError> {
    if matches!(op, BinaryOp::Dot) {
        let a = lhs
            .as_vec()
            .ok_or_else(|| VmError("`D` (dot) expects Vec lhs".to_string()))?;
        let b = rhs
            .as_vec()
            .ok_or_else(|| VmError("`D` (dot) expects Vec rhs".to_string()))?;
        let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        return Ok(Value::Scalar(sanitize_f64(dot)));
    }
    if matches!(op, BinaryOp::Index) {
        let xs = lhs
            .as_vec()
            .ok_or_else(|| VmError("`X` (index) expects Vec lhs".to_string()))?;
        let idx = rhs
            .as_scalar()
            .ok_or_else(|| VmError("`X` (index) expects Scalar rhs".to_string()))?;
        if xs.is_empty() {
            return Ok(Value::Scalar(0.0));
        }
        let i = (idx.floor() as isize).rem_euclid(xs.len() as isize) as usize;
        return Ok(Value::Scalar(xs[i]));
    }

    let apply = |a: f64, b: f64| -> f64 {
        sanitize_f64(match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => {
                if b == 0.0 {
                    0.0
                } else {
                    a / b
                }
            }
            BinaryOp::Mod => {
                let m = b.abs();
                if m == 0.0 {
                    0.0
                } else {
                    let r = a.rem_euclid(m);
                    // Guard IEEE-754 negative-epsilon edge case where rem_euclid returns `m`
                    if r >= m {
                        0.0
                    } else {
                        r
                    }
                }
            }
            BinaryOp::Pow => {
                if a < 0.0 && b.fract() != 0.0 {
                    0.0
                } else {
                    a.powf(b)
                }
            }
            BinaryOp::Atan2 => a.atan2(b),
            BinaryOp::Gt => {
                if a > b {
                    1.0
                } else {
                    0.0
                }
            }
            BinaryOp::Lt => {
                if a < b {
                    1.0
                } else {
                    0.0
                }
            }
            BinaryOp::Dot | BinaryOp::Index => 0.0,
        })
    };

    match (lhs, rhs) {
        (Value::Scalar(a), Value::Scalar(b)) => Ok(Value::Scalar(apply(a, b))),
        (Value::Vec(xs), Value::Scalar(b)) => {
            Ok(Value::Vec(xs.into_iter().map(|a| apply(a, b)).collect()))
        }
        (Value::Scalar(a), Value::Vec(ys)) => {
            Ok(Value::Vec(ys.into_iter().map(|b| apply(a, b)).collect()))
        }
        (Value::Vec(xs), Value::Vec(ys)) => Ok(Value::Vec(
            xs.into_iter().zip(ys).map(|(a, b)| apply(a, b)).collect(),
        )),
        _ => Err(VmError("binary op rank mismatch on Seq".to_string())),
    }
}

fn summarize_value(reg: u16, val: &Value) -> RegTelemetry {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut sum = 0.0;
    let mut sq_sum = 0.0;
    let mut count = 0usize;

    let kind = match val {
        Value::Scalar(x) => {
            min = *x;
            max = *x;
            sum = *x;
            sq_sum = x * x;
            count = 1;
            "scalar"
        }
        Value::Vec(xs) => {
            for &x in xs {
                min = min.min(x);
                max = max.max(x);
                sum += x;
                sq_sum += x * x;
            }
            count = xs.len();
            "vec"
        }
        Value::Seq(rows) => {
            for r in rows {
                for &x in r {
                    min = min.min(x);
                    max = max.max(x);
                    sum += x;
                    sq_sum += x * x;
                    count += 1;
                }
            }
            "seq"
        }
    };

    if count == 0 {
        RegTelemetry {
            reg,
            kind,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            l2_norm: 0.0,
        }
    } else {
        RegTelemetry {
            reg,
            kind,
            min,
            max,
            mean: sum / (count as f64),
            l2_norm: sq_sum.sqrt(),
        }
    }
}
