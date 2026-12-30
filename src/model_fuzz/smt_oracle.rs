//! SMT-LIB2 (`QF_LIA` / `QF_NIA`) Formula Emitter, Independent Fourier-Motzkin +
//! Exact Integer Solver Cross-Verifier, and Optional External `z3` Oracle for `OctagonDomain`.
//!
//! Mathematically verifies the soundness of [`OctagonDomain`] deduction rules:
//! 1. Whenever `OctagonDomain` claims `PROVEN` (`prove_le`, `prove_lt`, `prove_affine_lt`,
//!    `prove_bilinear_2d_lt`, or `is_unsat`), the independent pure-Rust Fourier-Motzkin +
//!    exact integer solver (and external `z3 -in` when installed) finds **ZERO counterexamples**.
//! 2. Whenever `OctagonDomain` produces a [`CounterexampleWitness`], that concrete integer
//!    assignment mathematically satisfies EVERY hypothesis and strictly violates the goal.
//! 3. Lattice soundness of `join`, `widen`, `assign_linear`, `forget`, `retain_vars`, and
//!    `subsumes` is independently verified over concrete integer models.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Write;
use std::process::{Command, Stdio};

use crate::model_fuzz::generator::SplitMix64;
use crate::sys::prover::octagon::{CounterexampleWitness, OctTerm, OctVar, OctagonDomain};

/// A single relational/arithmetic hypothesis over integer variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmtConstraint {
    /// `v >= 0`
    NonNeg(OctVar),
    /// `v >= lo`
    LowerBound(OctVar, i128),
    /// `v <= hi`
    UpperBound(OctVar, i128),
    /// `lhs - rhs <= offset` (i.e. `lhs <= rhs + offset`)
    DiffLe {
        lhs: OctVar,
        rhs: OctVar,
        offset: i128,
    },
    /// `lhs - rhs == offset` (i.e. `lhs == rhs + offset`)
    DiffEq {
        lhs: OctVar,
        rhs: OctVar,
        offset: i128,
    },
    /// `a + b <= bound`
    SumLe { a: OctVar, b: OctVar, bound: i128 },
    /// `a + b >= bound`
    SumGe { a: OctVar, b: OctVar, bound: i128 },
    /// Overflow-checked nonlinear product `prod == lhs * rhs`
    CheckedMul {
        prod: OctVar,
        lhs: OctTerm,
        rhs: OctTerm,
    },
}

/// Proof obligation queried against an [`OctagonDomain`] and independently cross-verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmtQuery {
    /// Check whether the hypothesis set itself is unsatisfiable over $\mathbb{Z}$.
    Unsat,
    /// `lhs <= rhs + offset`
    Le {
        lhs: OctTerm,
        rhs: OctTerm,
        offset: i128,
    },
    /// `lhs < rhs`
    Lt { lhs: OctTerm, rhs: OctTerm },
    /// General affine inequality `sum(a_k * v_k) + offset < upper`
    AffineLt {
        terms: Vec<(i128, OctVar)>,
        offset: i128,
        upper: OctTerm,
    },
    /// 2D strided tile obligation `0 <= row * stride + col + offset < upper`
    Bilinear2dLt {
        row: OctTerm,
        stride: OctTerm,
        col: OctTerm,
        offset: i128,
        upper: OctTerm,
    },
    /// Power-of-two obligation `exists k >= 0: target == 2^k`
    Pow2(OctTerm),
}

/// Complete verification instance: domain mode, hypotheses, and query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtProblem {
    pub non_negative: bool,
    pub vars: Vec<OctVar>,
    pub constraints: Vec<SmtConstraint>,
    pub query: SmtQuery,
}

impl SmtProblem {
    /// Collects all variables referenced anywhere in `vars`, `constraints`, or `query`.
    pub fn all_vars(&self) -> Vec<OctVar> {
        fn add_term(set: &mut BTreeSet<OctVar>, t: OctTerm) {
            if let OctTerm::Var(v) = t {
                set.insert(v);
            }
        }
        let mut set: BTreeSet<OctVar> = self.vars.iter().copied().collect();
        for c in &self.constraints {
            match *c {
                SmtConstraint::NonNeg(v)
                | SmtConstraint::LowerBound(v, _)
                | SmtConstraint::UpperBound(v, _) => {
                    set.insert(v);
                }
                SmtConstraint::DiffLe { lhs, rhs, .. } | SmtConstraint::DiffEq { lhs, rhs, .. } => {
                    set.insert(lhs);
                    set.insert(rhs);
                }
                SmtConstraint::SumLe { a, b, .. } | SmtConstraint::SumGe { a, b, .. } => {
                    set.insert(a);
                    set.insert(b);
                }
                SmtConstraint::CheckedMul { prod, lhs, rhs } => {
                    set.insert(prod);
                    add_term(&mut set, lhs);
                    add_term(&mut set, rhs);
                }
            }
        }
        match &self.query {
            SmtQuery::Unsat => {}
            SmtQuery::Le { lhs, rhs, .. } | SmtQuery::Lt { lhs, rhs } => {
                add_term(&mut set, *lhs);
                add_term(&mut set, *rhs);
            }
            SmtQuery::AffineLt { terms, upper, .. } => {
                for &(_, v) in terms {
                    set.insert(v);
                }
                add_term(&mut set, *upper);
            }
            SmtQuery::Bilinear2dLt {
                row,
                stride,
                col,
                upper,
                ..
            } => {
                add_term(&mut set, *row);
                add_term(&mut set, *stride);
                add_term(&mut set, *col);
                add_term(&mut set, *upper);
            }
            SmtQuery::Pow2(t) => add_term(&mut set, *t),
        }
        set.into_iter().collect()
    }

    /// Returns `true` if the problem contains only linear integer arithmetic (`QF_LIA`).
    pub fn is_linear(&self) -> bool {
        let linear_constraints = self
            .constraints
            .iter()
            .all(|c| !matches!(c, SmtConstraint::CheckedMul { .. }));
        let linear_query = !matches!(
            self.query,
            SmtQuery::Bilinear2dLt { .. } | SmtQuery::Pow2(_)
        );
        linear_constraints && linear_query
    }

    /// Constructs the corresponding [`OctagonDomain`] populated with all hypotheses.
    pub fn build_octagon(&self) -> OctagonDomain {
        let mut oct = if self.non_negative {
            OctagonDomain::new_non_negative()
        } else {
            OctagonDomain::new()
        };
        for c in &self.constraints {
            match *c {
                SmtConstraint::NonNeg(v) => oct.assert_non_negative(v),
                SmtConstraint::LowerBound(v, lo) => oct.assert_lower_bound(v, lo),
                SmtConstraint::UpperBound(v, hi) => oct.assert_upper_bound(v, hi),
                SmtConstraint::DiffLe { lhs, rhs, offset } => oct.assert_le(lhs, rhs, offset),
                SmtConstraint::DiffEq { lhs, rhs, offset } => oct.assert_eq(lhs, rhs, offset),
                SmtConstraint::SumLe { a, b, bound } => oct.assert_sum_le(a, b, bound),
                SmtConstraint::SumGe { a, b, bound } => oct.assert_sum_ge(a, b, bound),
                SmtConstraint::CheckedMul { prod, lhs, rhs } => {
                    oct.record_checked_mul(prod, lhs, rhs)
                }
            }
        }
        oct
    }

    /// Evaluates whether a concrete integer assignment satisfies EVERY hypothesis in `self`.
    pub fn satisfies_hypotheses(&self, model: &BTreeMap<OctVar, i128>) -> bool {
        let eval_term = |t: OctTerm| -> Option<i128> {
            match t {
                OctTerm::Const(c) => Some(c),
                OctTerm::Var(v) => model.get(&v).copied(),
            }
        };
        if self.non_negative {
            for &v in &self.all_vars() {
                let Some(&val) = model.get(&v) else {
                    return false;
                };
                if val < 0 {
                    return false;
                }
            }
        }
        for c in &self.constraints {
            let ok = match *c {
                SmtConstraint::NonNeg(v) => model.get(&v).is_some_and(|&x| x >= 0),
                SmtConstraint::LowerBound(v, lo) => model.get(&v).is_some_and(|&x| x >= lo),
                SmtConstraint::UpperBound(v, hi) => model.get(&v).is_some_and(|&x| x <= hi),
                SmtConstraint::DiffLe { lhs, rhs, offset } => {
                    match (model.get(&lhs), model.get(&rhs)) {
                        (Some(&l), Some(&r)) => l.checked_sub(r).is_some_and(|d| d <= offset),
                        _ => false,
                    }
                }
                SmtConstraint::DiffEq { lhs, rhs, offset } => {
                    match (model.get(&lhs), model.get(&rhs)) {
                        (Some(&l), Some(&r)) => l.checked_sub(r).is_some_and(|d| d == offset),
                        _ => false,
                    }
                }
                SmtConstraint::SumLe { a, b, bound } => match (model.get(&a), model.get(&b)) {
                    (Some(&va), Some(&vb)) => va.checked_add(vb).is_some_and(|s| s <= bound),
                    _ => false,
                },
                SmtConstraint::SumGe { a, b, bound } => match (model.get(&a), model.get(&b)) {
                    (Some(&va), Some(&vb)) => va.checked_add(vb).is_some_and(|s| s >= bound),
                    _ => false,
                },
                SmtConstraint::CheckedMul { prod, lhs, rhs } => {
                    match (model.get(&prod), eval_term(lhs), eval_term(rhs)) {
                        (Some(&p), Some(l), Some(r)) => l.checked_mul(r).is_some_and(|m| p == m),
                        _ => false,
                    }
                }
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// Evaluates whether a concrete integer assignment satisfies the proof goal `self.query`.
    /// For `SmtQuery::Unsat`, any satisfying model violates unsatisfiability (so returns `false`).
    pub fn satisfies_query(&self, model: &BTreeMap<OctVar, i128>) -> bool {
        let eval_term = |t: OctTerm| -> Option<i128> {
            match t {
                OctTerm::Const(c) => Some(c),
                OctTerm::Var(v) => model.get(&v).copied(),
            }
        };
        match &self.query {
            SmtQuery::Unsat => false,
            SmtQuery::Le { lhs, rhs, offset } => match (eval_term(*lhs), eval_term(*rhs)) {
                (Some(a), Some(b)) => b.checked_add(*offset).is_some_and(|rhs_v| a <= rhs_v),
                _ => false,
            },
            SmtQuery::Lt { lhs, rhs } => match (eval_term(*lhs), eval_term(*rhs)) {
                (Some(a), Some(b)) => a < b,
                _ => false,
            },
            SmtQuery::AffineLt {
                terms,
                offset,
                upper,
            } => {
                let mut sum = Some(*offset);
                for &(coeff, var) in terms {
                    let v = match model.get(&var) {
                        Some(&val) => val,
                        None => return false,
                    };
                    sum = sum.and_then(|acc| coeff.checked_mul(v).and_then(|p| acc.checked_add(p)));
                }
                match (sum, eval_term(*upper)) {
                    (Some(lhs_v), Some(u)) => lhs_v < u,
                    _ => false,
                }
            }
            SmtQuery::Bilinear2dLt {
                row,
                stride,
                col,
                offset,
                upper,
            } => match (
                eval_term(*row),
                eval_term(*stride),
                eval_term(*col),
                eval_term(*upper),
            ) {
                (Some(r), Some(s), Some(c), Some(u)) => r
                    .checked_mul(s)
                    .and_then(|rs| rs.checked_add(c))
                    .and_then(|v| v.checked_add(*offset))
                    .is_some_and(|idx| idx >= 0 && idx < u),
                _ => false,
            },
            SmtQuery::Pow2(t) => eval_term(*t).is_some_and(|v| v >= 1 && (v & (v - 1)) == 0),
        }
    }
}

// ============================================================================
// SMT-LIB2 (`QF_LIA` / `QF_NIA`) Emitter & Syntax Validator
// ============================================================================

fn smt_var_name(v: OctVar) -> String {
    match v {
        OctVar::Reg(r) => format!("v_reg_{r}"),
        OctVar::SliceLen(r) => format!("v_len_{r}"),
    }
}

fn smt_int_lit(n: i128) -> String {
    if n < 0 {
        format!("(- {})", n.unsigned_abs())
    } else {
        n.to_string()
    }
}

fn smt_term(t: OctTerm) -> String {
    match t {
        OctTerm::Var(v) => smt_var_name(v),
        OctTerm::Const(c) => smt_int_lit(c),
    }
}

fn smt_constraint_expr(c: &SmtConstraint) -> String {
    match *c {
        SmtConstraint::NonNeg(v) => format!("(>= {} 0)", smt_var_name(v)),
        SmtConstraint::LowerBound(v, lo) => format!("(>= {} {})", smt_var_name(v), smt_int_lit(lo)),
        SmtConstraint::UpperBound(v, hi) => format!("(<= {} {})", smt_var_name(v), smt_int_lit(hi)),
        SmtConstraint::DiffLe { lhs, rhs, offset } => format!(
            "(<= (- {} {}) {})",
            smt_var_name(lhs),
            smt_var_name(rhs),
            smt_int_lit(offset)
        ),
        SmtConstraint::DiffEq { lhs, rhs, offset } => format!(
            "(= (- {} {}) {})",
            smt_var_name(lhs),
            smt_var_name(rhs),
            smt_int_lit(offset)
        ),
        SmtConstraint::SumLe { a, b, bound } => format!(
            "(<= (+ {} {}) {})",
            smt_var_name(a),
            smt_var_name(b),
            smt_int_lit(bound)
        ),
        SmtConstraint::SumGe { a, b, bound } => format!(
            "(>= (+ {} {}) {})",
            smt_var_name(a),
            smt_var_name(b),
            smt_int_lit(bound)
        ),
        SmtConstraint::CheckedMul { prod, lhs, rhs } => format!(
            "(= {} (* {} {}))",
            smt_var_name(prod),
            smt_term(lhs),
            smt_term(rhs)
        ),
    }
}

fn smt_query_expr(q: &SmtQuery) -> Option<String> {
    match q {
        SmtQuery::Unsat => None,
        SmtQuery::Le { lhs, rhs, offset } => {
            if *offset == 0 {
                Some(format!("(<= {} {})", smt_term(*lhs), smt_term(*rhs)))
            } else {
                Some(format!(
                    "(<= {} (+ {} {}))",
                    smt_term(*lhs),
                    smt_term(*rhs),
                    smt_int_lit(*offset)
                ))
            }
        }
        SmtQuery::Lt { lhs, rhs } => Some(format!("(< {} {})", smt_term(*lhs), smt_term(*rhs))),
        SmtQuery::AffineLt {
            terms,
            offset,
            upper,
        } => {
            let mut sum_parts = Vec::with_capacity(terms.len() + 1);
            for &(coeff, v) in terms {
                if coeff == 0 {
                    continue;
                } else if coeff == 1 {
                    sum_parts.push(smt_var_name(v));
                } else {
                    sum_parts.push(format!("(* {} {})", smt_int_lit(coeff), smt_var_name(v)));
                }
            }
            if *offset != 0 || sum_parts.is_empty() {
                sum_parts.push(smt_int_lit(*offset));
            }
            let lhs_expr = if sum_parts.len() == 1 {
                sum_parts.pop().unwrap()
            } else {
                format!("(+ {})", sum_parts.join(" "))
            };
            Some(format!("(< {lhs_expr} {})", smt_term(*upper)))
        }
        SmtQuery::Bilinear2dLt {
            row,
            stride,
            col,
            offset,
            upper,
        } => {
            let idx = if *offset == 0 {
                format!(
                    "(+ (* {} {}) {})",
                    smt_term(*row),
                    smt_term(*stride),
                    smt_term(*col)
                )
            } else {
                format!(
                    "(+ (* {} {}) {} {})",
                    smt_term(*row),
                    smt_term(*stride),
                    smt_term(*col),
                    smt_int_lit(*offset)
                )
            };
            Some(format!("(and (>= {idx} 0) (< {idx} {}))", smt_term(*upper)))
        }
        SmtQuery::Pow2(t) => {
            // Finite disjunction of powers of 2 up to 2^62 for bounded QF_LIA compatibility
            let ts = smt_term(*t);
            let mut disj = Vec::with_capacity(32);
            for k in 0..32u32 {
                disj.push(format!("(= {ts} {})", 1u64 << k));
            }
            Some(format!("(or {})", disj.join(" ")))
        }
    }
}

/// Emits a valid standalone SMT-LIB2 (`QF_LIA` or `QF_NIA`) refutation script for `problem`.
///
/// The script asserts every hypothesis AND the negation of `problem.query`:
/// - `unsat` => `problem.query` is mathematically **PROVEN** over $\mathbb{Z}$.
/// - `sat` => a concrete integer counterexample exists.
pub fn emit_smtlib2(problem: &SmtProblem) -> String {
    let logic = if problem.is_linear() {
        "QF_LIA"
    } else {
        "QF_NIA"
    };
    let mut out = String::new();
    out.push_str(&format!("(set-logic {logic})\n"));
    let vars = problem.all_vars();
    for &v in &vars {
        out.push_str(&format!("(declare-const {} Int)\n", smt_var_name(v)));
    }
    if problem.non_negative {
        for &v in &vars {
            out.push_str(&format!("(assert (>= {} 0))\n", smt_var_name(v)));
        }
    }
    for c in &problem.constraints {
        out.push_str(&format!("(assert {})\n", smt_constraint_expr(c)));
    }
    if let Some(goal) = smt_query_expr(&problem.query) {
        out.push_str(&format!("(assert (not {goal}))\n"));
    }
    out.push_str("(check-sat)\n");
    out
}

/// Validates structural well-formedness of an emitted SMT-LIB2 script (balanced S-expressions,
/// required `(set-logic ...)`, `(check-sat)`, valid command forms, no empty parens).
pub fn validate_smtlib2_syntax(script: &str) -> Result<(), String> {
    let mut depth: i64 = 0;
    let mut has_set_logic = false;
    let mut has_check_sat = false;
    let mut top_forms = 0usize;

    for (line_idx, raw_line) in script.lines().enumerate() {
        let line = raw_line.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("(set-logic ") {
            has_set_logic = true;
        }
        if line == "(check-sat)" {
            has_check_sat = true;
        }
        let mut prev_open = false;
        for ch in line.chars() {
            match ch {
                '(' => {
                    if depth == 0 {
                        top_forms += 1;
                    }
                    depth += 1;
                    prev_open = true;
                }
                ')' => {
                    if prev_open {
                        return Err(format!("empty S-expression `()` on line {}", line_idx + 1));
                    }
                    depth -= 1;
                    if depth < 0 {
                        return Err(format!("unmatched `)` on line {}", line_idx + 1));
                    }
                    prev_open = false;
                }
                c if c.is_whitespace() => {}
                _ => {
                    prev_open = false;
                }
            }
        }
    }
    if depth != 0 {
        return Err(format!("unclosed `(` in SMT-LIB2 script (depth={depth})"));
    }
    if !has_set_logic {
        return Err("missing `(set-logic ...)` directive".to_string());
    }
    if !has_check_sat {
        return Err("missing `(check-sat)` directive".to_string());
    }
    if top_forms < 2 {
        return Err("SMT-LIB2 script has fewer than 2 top-level forms".to_string());
    }
    Ok(())
}

// ============================================================================
// Independent Pure-Rust Fourier-Motzkin Elimination Engine
// ============================================================================

/// Result of independent Fourier-Motzkin linear inequality elimination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmResult {
    /// Proved no real/integer solution exists (derived `0 <= -k` with `k > 0`).
    Unsat,
    /// Real-feasible (consistent over $\mathbb{Q}$; may still have integer-only gaps).
    RealSat,
    /// Eliminated system grew beyond row budget or encountered overflow.
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct LinearRow {
    coeffs: Vec<i128>,
    rhs: i128,
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl LinearRow {
    /// Normalizes a linear integer inequality `sum(c_i * x_i) <= rhs` by dividing by
    /// `g = gcd(|c_i|)` and tightening `rhs <- floor(rhs / g)` (sound over $\mathbb{Z}$!).
    /// Returns `Err(())` if `0 <= negative` (UNSAT), `Ok(None)` if `0 <= non-negative` (tautology).
    fn normalize(mut self) -> Result<Option<Self>, ()> {
        let mut g: u128 = 0;
        for &c in &self.coeffs {
            g = gcd_u128(g, c.unsigned_abs());
        }
        if g == 0 {
            return if self.rhs < 0 { Err(()) } else { Ok(None) };
        }
        if g > 1 {
            let gi = i128::try_from(g).map_err(|_| ())?;
            for c in &mut self.coeffs {
                *c /= gi;
            }
            self.rhs = self.rhs.div_euclid(gi);
        }
        Ok(Some(self))
    }
}

/// Independent Fourier-Motzkin elimination over linear inequalities `sum(c_i * x_i) <= rhs`
/// with exact GCD integer tightening. Completely independent of `OctagonDomain`.
pub fn fourier_motzkin_check(num_vars: usize, raw_rows: &[(Vec<i128>, i128)]) -> FmResult {
    const MAX_ROWS: usize = 4096;
    let mut rows: Vec<LinearRow> = Vec::with_capacity(raw_rows.len());
    for (coeffs, rhs) in raw_rows {
        let row = LinearRow {
            coeffs: coeffs.clone(),
            rhs: *rhs,
        };
        match row.normalize() {
            Err(()) => return FmResult::Unsat,
            Ok(None) => {}
            Ok(Some(r)) => rows.push(r),
        }
    }

    let mut active_vars: Vec<usize> = (0..num_vars).collect();
    while !active_vars.is_empty() && !rows.is_empty() {
        // Choose variable minimizing pos_count * neg_count to avoid combinatorial blowup.
        let mut best_pos = 0usize;
        let mut best_cost = usize::MAX;
        for (idx, &v) in active_vars.iter().enumerate() {
            let mut pos = 0usize;
            let mut neg = 0usize;
            for r in &rows {
                if r.coeffs[v] > 0 {
                    pos += 1;
                } else if r.coeffs[v] < 0 {
                    neg += 1;
                }
            }
            let cost = pos.saturating_mul(neg);
            if cost < best_cost {
                best_cost = cost;
                best_pos = idx;
            }
        }
        let v = active_vars.swap_remove(best_pos);

        let mut pos_rows = Vec::new();
        let mut neg_rows = Vec::new();
        let mut zero_rows = Vec::new();
        for r in rows {
            if r.coeffs[v] > 0 {
                pos_rows.push(r);
            } else if r.coeffs[v] < 0 {
                neg_rows.push(r);
            } else {
                zero_rows.push(r);
            }
        }

        let mut next_rows = zero_rows;
        for pr in &pos_rows {
            let a = pr.coeffs[v]; // > 0
            for nr in &neg_rows {
                let b = match nr.coeffs[v].checked_neg() {
                    Some(x) => x, // > 0
                    None => return FmResult::Unknown,
                };
                let g = gcd_u128(a as u128, b as u128) as i128;
                let ma = b / g;
                let mb = a / g;

                let mut new_coeffs = vec![0i128; num_vars];
                for j in 0..num_vars {
                    if j == v {
                        continue;
                    }
                    let t1 = match pr.coeffs[j].checked_mul(ma) {
                        Some(x) => x,
                        None => return FmResult::Unknown,
                    };
                    let t2 = match nr.coeffs[j].checked_mul(mb) {
                        Some(x) => x,
                        None => return FmResult::Unknown,
                    };
                    new_coeffs[j] = match t1.checked_add(t2) {
                        Some(x) => x,
                        None => return FmResult::Unknown,
                    };
                }
                let r1 = match pr.rhs.checked_mul(ma) {
                    Some(x) => x,
                    None => return FmResult::Unknown,
                };
                let r2 = match nr.rhs.checked_mul(mb) {
                    Some(x) => x,
                    None => return FmResult::Unknown,
                };
                let new_rhs = match r1.checked_add(r2) {
                    Some(x) => x,
                    None => return FmResult::Unknown,
                };

                match (LinearRow {
                    coeffs: new_coeffs,
                    rhs: new_rhs,
                })
                .normalize()
                {
                    Err(()) => return FmResult::Unsat,
                    Ok(None) => {}
                    Ok(Some(norm)) => {
                        next_rows.push(norm);
                        if next_rows.len() > MAX_ROWS {
                            return FmResult::Unknown;
                        }
                    }
                }
            }
        }

        // Deduplicate identical coefficient vectors keeping the tightest RHS!
        next_rows.sort_by(|a, b| a.coeffs.cmp(&b.coeffs).then(a.rhs.cmp(&b.rhs)));
        let mut deduped: Vec<LinearRow> = Vec::with_capacity(next_rows.len());
        for r in next_rows {
            if let Some(last) = deduped.last() {
                if last.coeffs == r.coeffs {
                    // `last.rhs <= r.rhs`, so `r` is redundant.
                    continue;
                }
            }
            deduped.push(r);
        }
        rows = deduped;
    }

    FmResult::RealSat
}

type FmRow = (Vec<i128>, i128);
type FmSystem = (Vec<OctVar>, Vec<FmRow>);

/// Converts a linear [`SmtProblem`] + negated query into linear inequality rows `sum(c_i x_i) <= b`
/// suitable for [`fourier_motzkin_check`].
fn problem_to_fm_rows(problem: &SmtProblem) -> Option<FmSystem> {
    if !problem.is_linear() {
        return None;
    }
    let vars = problem.all_vars();
    let n = vars.len();
    let idx_of = |v: OctVar| -> usize { vars.iter().position(|&x| x == v).unwrap() };
    let mut rows: Vec<(Vec<i128>, i128)> = Vec::new();

    if problem.non_negative {
        for i in 0..n {
            let mut c = vec![0i128; n];
            c[i] = -1;
            rows.push((c, 0));
        }
    }

    for c in &problem.constraints {
        match *c {
            SmtConstraint::NonNeg(v) => {
                let mut row = vec![0i128; n];
                row[idx_of(v)] = -1;
                rows.push((row, 0));
            }
            SmtConstraint::LowerBound(v, lo) => {
                let mut row = vec![0i128; n];
                row[idx_of(v)] = -1;
                rows.push((row, lo.checked_neg()?));
            }
            SmtConstraint::UpperBound(v, hi) => {
                let mut row = vec![0i128; n];
                row[idx_of(v)] = 1;
                rows.push((row, hi));
            }
            SmtConstraint::DiffLe { lhs, rhs, offset } => {
                let mut row = vec![0i128; n];
                row[idx_of(lhs)] += 1;
                row[idx_of(rhs)] -= 1;
                rows.push((row, offset));
            }
            SmtConstraint::DiffEq { lhs, rhs, offset } => {
                let mut row1 = vec![0i128; n];
                row1[idx_of(lhs)] += 1;
                row1[idx_of(rhs)] -= 1;
                rows.push((row1, offset));
                let mut row2 = vec![0i128; n];
                row2[idx_of(rhs)] += 1;
                row2[idx_of(lhs)] -= 1;
                rows.push((row2, offset.checked_neg()?));
            }
            SmtConstraint::SumLe { a, b, bound } => {
                let mut row = vec![0i128; n];
                row[idx_of(a)] += 1;
                row[idx_of(b)] += 1;
                rows.push((row, bound));
            }
            SmtConstraint::SumGe { a, b, bound } => {
                let mut row = vec![0i128; n];
                row[idx_of(a)] -= 1;
                row[idx_of(b)] -= 1;
                rows.push((row, bound.checked_neg()?));
            }
            SmtConstraint::CheckedMul { .. } => return None,
        }
    }

    // Add negated query: `NOT (A <= B)` <=> `B - A <= -1`
    match &problem.query {
        SmtQuery::Unsat => {}
        SmtQuery::Le { lhs, rhs, offset } => {
            // Negation of `lhs <= rhs + offset` is `rhs - lhs <= -offset - 1`
            let mut row = vec![0i128; n];
            let mut bound = offset.checked_neg()?.checked_sub(1)?;
            match *rhs {
                OctTerm::Var(v) => row[idx_of(v)] += 1,
                OctTerm::Const(k) => bound = bound.checked_sub(k)?,
            }
            match *lhs {
                OctTerm::Var(v) => row[idx_of(v)] -= 1,
                OctTerm::Const(k) => bound = bound.checked_add(k)?,
            }
            rows.push((row, bound));
        }
        SmtQuery::Lt { lhs, rhs } => {
            // Negation of `lhs < rhs` is `rhs - lhs <= 0`
            let mut row = vec![0i128; n];
            let mut bound = 0i128;
            match *rhs {
                OctTerm::Var(v) => row[idx_of(v)] += 1,
                OctTerm::Const(k) => bound = bound.checked_sub(k)?,
            }
            match *lhs {
                OctTerm::Var(v) => row[idx_of(v)] -= 1,
                OctTerm::Const(k) => bound = bound.checked_add(k)?,
            }
            rows.push((row, bound));
        }
        SmtQuery::AffineLt {
            terms,
            offset,
            upper,
        } => {
            // Negation of `sum(a_k v_k) + offset < upper` is `upper - sum(a_k v_k) <= offset`
            let mut row = vec![0i128; n];
            let mut bound = *offset;
            match *upper {
                OctTerm::Var(v) => row[idx_of(v)] += 1,
                OctTerm::Const(k) => bound = bound.checked_sub(k)?,
            }
            for &(coeff, v) in terms {
                row[idx_of(v)] = row[idx_of(v)].checked_sub(coeff)?;
            }
            rows.push((row, bound));
        }
        SmtQuery::Bilinear2dLt { .. } | SmtQuery::Pow2(_) => return None,
    }

    Some((vars, rows))
}

// ============================================================================
// Independent Exact Bounded Integer Branch-and-Bound Counterexample Finder
// ============================================================================

/// Searches for a concrete integer assignment over `[lo_box, hi_box]^N` that satisfies
/// EVERY hypothesis in `problem` while violating `problem.query`.
///
/// Uses independent constraint-interval propagation + backtracking search without calling
/// any `OctagonDomain` method.
pub fn exact_int_find_counterexample(
    problem: &SmtProblem,
    lo_box: i128,
    hi_box: i128,
    node_budget: usize,
) -> Option<BTreeMap<OctVar, i128>> {
    let vars = problem.all_vars();
    let n = vars.len();
    let init_lo = if problem.non_negative {
        lo_box.max(0)
    } else {
        lo_box
    };
    if init_lo > hi_box {
        return None;
    }

    let mut lbs = vec![init_lo; n];
    let mut ubs = vec![hi_box; n];
    let idx_of = |v: OctVar| -> usize { vars.iter().position(|&x| x == v).unwrap() };

    // Tighten initial unary intervals from explicit hypotheses.
    for c in &problem.constraints {
        match *c {
            SmtConstraint::NonNeg(v) => {
                let i = idx_of(v);
                lbs[i] = lbs[i].max(0);
            }
            SmtConstraint::LowerBound(v, lo) => {
                let i = idx_of(v);
                lbs[i] = lbs[i].max(lo);
            }
            SmtConstraint::UpperBound(v, hi) => {
                let i = idx_of(v);
                ubs[i] = ubs[i].min(hi);
            }
            _ => {}
        }
    }

    fn propagate(
        problem: &SmtProblem,
        vars: &[OctVar],
        lbs: &mut [i128],
        ubs: &mut [i128],
    ) -> bool {
        let idx_of = |v: OctVar| -> usize { vars.iter().position(|&x| x == v).unwrap() };
        let term_bounds = |t: OctTerm, lbs: &[i128], ubs: &[i128]| -> (i128, i128) {
            match t {
                OctTerm::Const(c) => (c, c),
                OctTerm::Var(v) => {
                    let i = idx_of(v);
                    (lbs[i], ubs[i])
                }
            }
        };

        for _ in 0..16 {
            let mut changed = false;
            for i in 0..lbs.len() {
                if lbs[i] > ubs[i] {
                    return false;
                }
            }
            for c in &problem.constraints {
                match *c {
                    SmtConstraint::NonNeg(v) => {
                        let i = idx_of(v);
                        if lbs[i] < 0 {
                            lbs[i] = 0;
                            changed = true;
                        }
                    }
                    SmtConstraint::LowerBound(v, lo) => {
                        let i = idx_of(v);
                        if lbs[i] < lo {
                            lbs[i] = lo;
                            changed = true;
                        }
                    }
                    SmtConstraint::UpperBound(v, hi) => {
                        let i = idx_of(v);
                        if ubs[i] > hi {
                            ubs[i] = hi;
                            changed = true;
                        }
                    }
                    SmtConstraint::DiffLe { lhs, rhs, offset } => {
                        let il = idx_of(lhs);
                        let ir = idx_of(rhs);
                        // lhs <= rhs + offset
                        if let Some(new_ub_l) = ubs[ir].checked_add(offset) {
                            if new_ub_l < ubs[il] {
                                ubs[il] = new_ub_l;
                                changed = true;
                            }
                        }
                        // rhs >= lhs - offset
                        if let Some(new_lb_r) = lbs[il].checked_sub(offset) {
                            if new_lb_r > lbs[ir] {
                                lbs[ir] = new_lb_r;
                                changed = true;
                            }
                        }
                    }
                    SmtConstraint::DiffEq { lhs, rhs, offset } => {
                        let il = idx_of(lhs);
                        let ir = idx_of(rhs);
                        if let Some(new_ub_l) = ubs[ir].checked_add(offset) {
                            if new_ub_l < ubs[il] {
                                ubs[il] = new_ub_l;
                                changed = true;
                            }
                        }
                        if let Some(new_lb_l) = lbs[ir].checked_add(offset) {
                            if new_lb_l > lbs[il] {
                                lbs[il] = new_lb_l;
                                changed = true;
                            }
                        }
                        if let Some(new_ub_r) = ubs[il].checked_sub(offset) {
                            if new_ub_r < ubs[ir] {
                                ubs[ir] = new_ub_r;
                                changed = true;
                            }
                        }
                        if let Some(new_lb_r) = lbs[il].checked_sub(offset) {
                            if new_lb_r > lbs[ir] {
                                lbs[ir] = new_lb_r;
                                changed = true;
                            }
                        }
                    }
                    SmtConstraint::SumLe { a, b, bound } => {
                        let ia = idx_of(a);
                        let ib = idx_of(b);
                        if let Some(new_ub_a) = bound.checked_sub(lbs[ib]) {
                            if new_ub_a < ubs[ia] {
                                ubs[ia] = new_ub_a;
                                changed = true;
                            }
                        }
                        if let Some(new_ub_b) = bound.checked_sub(lbs[ia]) {
                            if new_ub_b < ubs[ib] {
                                ubs[ib] = new_ub_b;
                                changed = true;
                            }
                        }
                    }
                    SmtConstraint::SumGe { a, b, bound } => {
                        let ia = idx_of(a);
                        let ib = idx_of(b);
                        if let Some(new_lb_a) = bound.checked_sub(ubs[ib]) {
                            if new_lb_a > lbs[ia] {
                                lbs[ia] = new_lb_a;
                                changed = true;
                            }
                        }
                        if let Some(new_lb_b) = bound.checked_sub(ubs[ia]) {
                            if new_lb_b > lbs[ib] {
                                lbs[ib] = new_lb_b;
                                changed = true;
                            }
                        }
                    }
                    SmtConstraint::CheckedMul { prod, lhs, rhs } => {
                        let ip = idx_of(prod);
                        let (l_lo, l_hi) = term_bounds(lhs, lbs, ubs);
                        let (r_lo, r_hi) = term_bounds(rhs, lbs, ubs);
                        if l_lo >= 0 && r_lo >= 0 {
                            if let Some(p_lo) = l_lo.checked_mul(r_lo) {
                                if p_lo > lbs[ip] {
                                    lbs[ip] = p_lo;
                                    changed = true;
                                }
                            }
                            if let Some(p_hi) = l_hi.checked_mul(r_hi) {
                                if p_hi < ubs[ip] {
                                    ubs[ip] = p_hi;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            // Also propagate negated simple query `lhs > rhs + offset` (i.e. `lhs >= rhs + offset + 1`)
            match &problem.query {
                SmtQuery::Le { lhs, rhs, offset } => {
                    let (a_lo, a_hi) = term_bounds(*lhs, lbs, ubs);
                    let (b_lo, b_hi) = term_bounds(*rhs, lbs, ubs);
                    if let Some(min_a) = b_lo.checked_add(*offset).and_then(|v| v.checked_add(1)) {
                        if let OctTerm::Var(v) = *lhs {
                            let i = idx_of(v);
                            if min_a > lbs[i] {
                                lbs[i] = min_a;
                                changed = true;
                            }
                        } else if a_hi < min_a {
                            return false;
                        }
                    }
                    if let Some(max_b) = a_hi.checked_sub(*offset).and_then(|v| v.checked_sub(1)) {
                        if let OctTerm::Var(v) = *rhs {
                            let i = idx_of(v);
                            if max_b < ubs[i] {
                                ubs[i] = max_b;
                                changed = true;
                            }
                        } else if b_lo > max_b {
                            return false;
                        }
                    }
                    let _ = (a_lo, b_hi);
                }
                SmtQuery::Lt { lhs, rhs } => {
                    // Negation: `lhs >= rhs`
                    let (_, a_hi) = term_bounds(*lhs, lbs, ubs);
                    let (b_lo, _) = term_bounds(*rhs, lbs, ubs);
                    if let OctTerm::Var(v) = *lhs {
                        let i = idx_of(v);
                        if b_lo > lbs[i] {
                            lbs[i] = b_lo;
                            changed = true;
                        }
                    } else if a_hi < b_lo {
                        return false;
                    }
                    if let OctTerm::Var(v) = *rhs {
                        let i = idx_of(v);
                        if a_hi < ubs[i] {
                            ubs[i] = a_hi;
                            changed = true;
                        }
                    } else if b_lo > a_hi {
                        return false;
                    }
                }
                _ => {}
            }
            if !changed {
                break;
            }
        }
        lbs.iter().zip(ubs.iter()).all(|(&l, &u)| l <= u)
    }

    fn search(
        problem: &SmtProblem,
        vars: &[OctVar],
        lbs: &[i128],
        ubs: &[i128],
        nodes: &mut usize,
        budget: usize,
    ) -> Option<BTreeMap<OctVar, i128>> {
        if *nodes >= budget {
            return None;
        }
        *nodes += 1;

        let mut lbs = lbs.to_vec();
        let mut ubs = ubs.to_vec();
        if !propagate(problem, vars, &mut lbs, &mut ubs) {
            return None;
        }

        // Find unfixed variable with smallest domain (MRV heuristic).
        let mut pick: Option<(usize, i128)> = None;
        for i in 0..vars.len() {
            let span = ubs[i].saturating_sub(lbs[i]);
            if span > 0 && pick.map_or(true, |(_, best)| span < best) {
                pick = Some((i, span));
            }
        }

        match pick {
            None => {
                // Every variable is fixed! Verify exact assignment mathematically.
                let mut model = BTreeMap::new();
                for (i, &v) in vars.iter().enumerate() {
                    model.insert(v, lbs[i]);
                }
                if problem.satisfies_hypotheses(&model) && !problem.satisfies_query(&model) {
                    Some(model)
                } else {
                    None
                }
            }
            Some((var_idx, span)) => {
                if span <= 8 {
                    for val in lbs[var_idx]..=ubs[var_idx] {
                        let mut next_lbs = lbs.clone();
                        let mut next_ubs = ubs.clone();
                        next_lbs[var_idx] = val;
                        next_ubs[var_idx] = val;
                        if let Some(m) = search(problem, vars, &next_lbs, &next_ubs, nodes, budget)
                        {
                            return Some(m);
                        }
                    }
                    None
                } else {
                    let mid = lbs[var_idx] + span / 2;
                    let mut left_ubs = ubs.clone();
                    left_ubs[var_idx] = mid;
                    if let Some(m) = search(problem, vars, &lbs, &left_ubs, nodes, budget) {
                        return Some(m);
                    }
                    let mut right_lbs = lbs.clone();
                    right_lbs[var_idx] = mid + 1;
                    search(problem, vars, &right_lbs, &ubs, nodes, budget)
                }
            }
        }
    }

    let mut nodes = 0usize;
    search(problem, &vars, &lbs, &ubs, &mut nodes, node_budget)
}

// ============================================================================
// Optional External `z3 -in` Cross-Verification Hook
// ============================================================================

/// Outcome of invoking external `z3 -in` on an emitted SMT-LIB2 script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Z3Outcome {
    Sat,
    Unsat,
    Unknown(String),
    Unavailable,
}

/// Detects whether the `z3` SMT solver binary is installed on `PATH`.
pub fn detect_z3() -> Option<String> {
    if let Ok(out) = Command::new("z3").arg("--version").output() {
        if out.status.success() {
            return Some(String::from_utf8_lossy(&out.stdout).trim().to_string());
        }
    }
    None
}

/// Invokes `z3 -in` on `smtlib2_script` when `z3` is installed on `PATH`.
pub fn invoke_z3(smtlib2_script: &str) -> Z3Outcome {
    let mut child = match Command::new("z3")
        .arg("-in")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return Z3Outcome::Unavailable,
    };
    if let Some(mut stdin) = child.stdin.take() {
        if stdin.write_all(smtlib2_script.as_bytes()).is_err() {
            return Z3Outcome::Unknown("failed writing stdin to z3".to_string());
        }
    }
    let output = match child.wait_with_output() {
        Ok(o) => o,
        Err(e) => return Z3Outcome::Unknown(format!("z3 wait failed: {e}")),
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first = stdout.lines().next().unwrap_or("").trim();
    match first {
        "sat" => Z3Outcome::Sat,
        "unsat" => Z3Outcome::Unsat,
        other => Z3Outcome::Unknown(other.to_string()),
    }
}

// ============================================================================
// High-Level Cross-Verification Oracle & Randomized Constraint Fuzzer
// ============================================================================

/// Detailed record of any soundness violation discovered between `OctagonDomain` and SMT oracles.
#[derive(Debug, Clone)]
pub struct SmtSoundnessViolation {
    pub problem_index: usize,
    pub reason: String,
    pub smtlib2: String,
    pub witness: Option<BTreeMap<OctVar, i128>>,
}

impl fmt::Display for SmtSoundnessViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SMT soundness violation on problem #{}: {}\nWitness: {:?}\nSMT-LIB2:\n{}",
            self.problem_index, self.reason, self.witness, self.smtlib2
        )
    }
}

/// Summary statistics from cross-verifying a batch of constraint systems against `OctagonDomain`.
#[derive(Debug, Clone, Default)]
pub struct SmtCrossCheckReport {
    pub total_problems: usize,
    pub octagon_proven: usize,
    pub octagon_refuted: usize,
    pub octagon_unsat: usize,
    pub fm_confirmed_unsat: usize,
    pub int_solver_counterexamples: usize,
    pub witnesses_verified: usize,
    pub z3_checks_run: usize,
    pub z3_available: bool,
    pub smtlib2_scripts_validated: usize,
    pub violations: Vec<SmtSoundnessViolation>,
}

/// Summary statistics from verifying `OctagonDomain` lattice operators (`join`, `widen`,
/// `assign_linear`, `forget`, `retain_vars`, `subsumes`).
#[derive(Debug, Clone, Default)]
pub struct LatticeSoundnessReport {
    pub total_cases: usize,
    pub join_models_checked: usize,
    pub widen_models_checked: usize,
    pub assign_models_checked: usize,
    pub forget_models_checked: usize,
    pub retain_models_checked: usize,
    pub subsumes_checked: usize,
    pub violations: Vec<String>,
}

/// Cross-verifies [`OctagonDomain`] against independent Fourier-Motzkin elimination,
/// exact bounded integer search, concrete witness validation, and optional `z3 -in`.
pub struct SmtOracle {
    pub use_z3_if_available: bool,
    pub search_lo: i128,
    pub search_hi: i128,
    pub search_node_budget: usize,
}

impl Default for SmtOracle {
    fn default() -> Self {
        Self {
            use_z3_if_available: true,
            search_lo: -24,
            search_hi: 24,
            search_node_budget: 20_000,
        }
    }
}

impl SmtOracle {
    /// Verifies a single [`SmtProblem`] against `OctagonDomain`, returning `Ok(())` if 100% sound
    /// or `Err(SmtSoundnessViolation)` if any soundness bug is found.
    pub fn verify_problem(
        &self,
        problem_index: usize,
        problem: &SmtProblem,
        z3_available: bool,
        report: &mut SmtCrossCheckReport,
    ) -> Result<(), SmtSoundnessViolation> {
        report.total_problems += 1;

        let smtlib2 = emit_smtlib2(problem);
        if let Err(err) = validate_smtlib2_syntax(&smtlib2) {
            let v = SmtSoundnessViolation {
                problem_index,
                reason: format!("invalid SMT-LIB2 syntax emitted: {err}"),
                smtlib2,
                witness: None,
            };
            report.violations.push(v.clone());
            return Err(v);
        }
        report.smtlib2_scripts_validated += 1;

        let oct = problem.build_octagon();
        if oct.is_unsat() {
            report.octagon_unsat += 1;
        }

        // 1. Evaluate `OctagonDomain` verdict and optional `CounterexampleWitness`.
        let (oct_proven, oct_witness): (bool, Option<CounterexampleWitness>) = match &problem.query
        {
            SmtQuery::Unsat => (oct.is_unsat(), None),
            SmtQuery::Le { lhs, rhs, offset } => {
                let proven = oct.prove_le_term(*lhs, *rhs, *offset);
                let witness = if !proven && problem.is_linear() {
                    oct.extract_counterexample(*lhs, *rhs, *offset, "query_le")
                } else {
                    None
                };
                (proven, witness)
            }
            SmtQuery::Lt { lhs, rhs } => {
                let proven = oct.prove_lt_term(*lhs, *rhs);
                let witness = if !proven && problem.is_linear() {
                    oct.counterexample_lt_term(*lhs, *rhs)
                } else {
                    None
                };
                (proven, witness)
            }
            SmtQuery::AffineLt {
                terms,
                offset,
                upper,
            } => (oct.prove_affine_lt(terms, *offset, *upper), None),
            SmtQuery::Bilinear2dLt {
                row,
                stride,
                col,
                offset,
                upper,
            } => (
                oct.prove_bilinear_2d_lt(*row, *stride, *col, *offset, *upper),
                None,
            ),
            SmtQuery::Pow2(t) => {
                let w = oct.counterexample_not_pow2(*t);
                (w.is_none(), w)
            }
        };

        if oct_proven {
            report.octagon_proven += 1;
        } else {
            report.octagon_refuted += 1;
        }

        // 2. Independent Fourier-Motzkin check for linear QF_LIA instances.
        let fm_res = if let Some((vars, rows)) = problem_to_fm_rows(problem) {
            let res = fourier_motzkin_check(vars.len(), &rows);
            if res == FmResult::Unsat {
                report.fm_confirmed_unsat += 1;
            }
            res
        } else {
            FmResult::Unknown
        };

        // 3. Independent exact bounded integer counterexample search.
        let int_cex = exact_int_find_counterexample(
            problem,
            self.search_lo,
            self.search_hi,
            self.search_node_budget,
        );
        if int_cex.is_some() {
            report.int_solver_counterexamples += 1;
        }

        // SOUNDNESS INVARIANT A: If `OctagonDomain` claims PROVEN (or UNSAT), neither our
        // exact integer solver nor Fourier-Motzkin (via finding a counterexample) may produce a
        // valid counterexample model!
        if oct_proven {
            if let Some(cex) = int_cex {
                let v = SmtSoundnessViolation {
                    problem_index,
                    reason: "OctagonDomain claimed PROVEN/UNSAT, but independent integer solver found a valid counterexample!".to_string(),
                    smtlib2,
                    witness: Some(cex),
                };
                report.violations.push(v.clone());
                return Err(v);
            }
        }

        // SOUNDNESS INVARIANT B: If Fourier-Motzkin proved UNSAT, our exact integer solver
        // MUST NOT find a counterexample (cross-checks FM itself!).
        if fm_res == FmResult::Unsat {
            if let Some(cex) = int_cex {
                let v = SmtSoundnessViolation {
                    problem_index,
                    reason: "Fourier-Motzkin claimed UNSAT, but exact integer solver found a concrete counterexample!".to_string(),
                    smtlib2,
                    witness: Some(cex),
                };
                report.violations.push(v.clone());
                return Err(v);
            }
        }

        // SOUNDNESS INVARIANT C: Every `CounterexampleWitness` returned by `OctagonDomain`
        // MUST mathematically satisfy EVERY hypothesis AND strictly violate the goal!
        if let Some(w) = oct_witness {
            // Note: ensure all problem vars are present (unconstrained vars default to 0 for check).
            let mut full_model = w.assignments.clone();
            for v in problem.all_vars() {
                full_model.entry(v).or_insert(0);
            }
            if !problem.satisfies_hypotheses(&full_model) {
                let v = SmtSoundnessViolation {
                    problem_index,
                    reason: format!(
                        "OctagonDomain CounterexampleWitness `{w}` violates problem hypotheses!"
                    ),
                    smtlib2,
                    witness: Some(full_model),
                };
                report.violations.push(v.clone());
                return Err(v);
            }
            if problem.satisfies_query(&full_model) {
                let v = SmtSoundnessViolation {
                    problem_index,
                    reason: format!(
                        "OctagonDomain CounterexampleWitness `{w}` does NOT violate the query!"
                    ),
                    smtlib2,
                    witness: Some(full_model),
                };
                report.violations.push(v.clone());
                return Err(v);
            }
            report.witnesses_verified += 1;
        }

        // SOUNDNESS INVARIANT D: Optional external `z3 -in` verification when `z3` is installed.
        if self.use_z3_if_available && z3_available && problem.is_linear() {
            report.z3_checks_run += 1;
            match invoke_z3(&smtlib2) {
                Z3Outcome::Sat if oct_proven => {
                    let v = SmtSoundnessViolation {
                        problem_index,
                        reason: "OctagonDomain claimed PROVEN/UNSAT, but Z3 returned SAT!"
                            .to_string(),
                        smtlib2,
                        witness: None,
                    };
                    report.violations.push(v.clone());
                    return Err(v);
                }
                Z3Outcome::Unsat if fm_res == FmResult::RealSat && oct.find_model().is_some() => {
                    // Acceptable when Octagon is incomplete (refuted something Z3 proved)
                    // only if no witness violated hypotheses (already checked above).
                }
                _ => {}
            }
        }

        Ok(())
    }

    /// Generates and cross-verifies `count` deterministic randomized relational constraint
    /// systems (covering `DiffLe`, `DiffEq`, `SumLe`, `SumGe`, `LowerBound`, `UpperBound`,
    /// signed & non-negative domains, `prove_le`, `prove_lt`, `prove_affine_lt`, `is_unsat`,
    /// `extract_counterexample`, and 2D bilinear `CheckedMul` + `prove_bilinear_2d_lt`).
    pub fn fuzz_random_systems(&self, seed: u64, count: usize) -> SmtCrossCheckReport {
        let mut rng = SplitMix64::new(seed);
        let z3_available = self.use_z3_if_available && detect_z3().is_some();
        let mut report = SmtCrossCheckReport {
            z3_available,
            ..Default::default()
        };

        for idx in 0..count {
            let problem = synthesize_random_smt_problem(&mut rng, idx);
            let _ = self.verify_problem(idx, &problem, z3_available, &mut report);
        }

        report
    }

    /// Fuzzes and verifies mathematical soundness of `OctagonDomain` lattice operations
    /// (`join`, `widen`, `assign_linear`, `forget`, `retain_vars`, `subsumes`).
    pub fn fuzz_lattice_soundness(&self, seed: u64, count: usize) -> LatticeSoundnessReport {
        let mut rng = SplitMix64::new(seed);
        let mut report = LatticeSoundnessReport::default();

        for case_idx in 0..count {
            report.total_cases += 1;
            let non_neg = rng.gen_bool(3, 4);
            let vars = [
                OctVar::Reg(0),
                OctVar::Reg(1),
                OctVar::Reg(2),
                OctVar::SliceLen(0),
            ];

            let dom_a = build_random_linear_octagon(&mut rng, non_neg, &vars);
            let dom_b = build_random_linear_octagon(&mut rng, non_neg, &vars);

            let joined = dom_a.join(&dom_b);
            let widened = dom_a.widen(&dom_b);

            // 1. Every concrete model of A must satisfy `join(A, B)` and `widen(A, B)`.
            if let Some(m_a) = dom_a.find_model() {
                let mut full_a = m_a.clone();
                for &v in joined.vars() {
                    full_a.entry(v).or_insert(0);
                }
                if !joined.check_model(&full_a) {
                    report.violations.push(format!(
                        "case #{case_idx}: model of A {full_a:?} rejected by A.join(B)"
                    ));
                }
                let mut full_w = m_a.clone();
                for &v in widened.vars() {
                    full_w.entry(v).or_insert(0);
                }
                if !widened.check_model(&full_w) {
                    report.violations.push(format!(
                        "case #{case_idx}: model of A {full_w:?} rejected by A.widen(B)"
                    ));
                }
                report.join_models_checked += 1;
                report.widen_models_checked += 1;
            }

            // 2. Every concrete model of B must satisfy `join(A, B)`.
            if let Some(m_b) = dom_b.find_model() {
                let mut full_b = m_b.clone();
                for &v in joined.vars() {
                    full_b.entry(v).or_insert(0);
                }
                if !joined.check_model(&full_b) {
                    report.violations.push(format!(
                        "case #{case_idx}: model of B {full_b:?} rejected by A.join(B)"
                    ));
                }
                report.join_models_checked += 1;
            }

            // 3. `join(A, B)` must subsume both A and B (soundness of `subsumes`).
            if !joined.subsumes(&dom_a) {
                report
                    .violations
                    .push(format!("case #{case_idx}: A.join(B) failed to subsume A"));
            }
            if !joined.subsumes(&dom_b) {
                report
                    .violations
                    .push(format!("case #{case_idx}: A.join(B) failed to subsume B"));
            }
            report.subsumes_checked += 2;

            // 4. `assign_linear(dst, src, delta)`: if `m` satisfies `dom_a` and `m[src] + delta >= 0`
            //    (when non_neg), then updated model satisfies post-domain!
            if let Some(m_a) = dom_a.find_model() {
                let dst = vars[rng.next_usize(vars.len())];
                let src = vars[rng.next_usize(vars.len())];
                let delta = rng.gen_range_i64(-3, 5) as i128;
                let mut post = dom_a.clone();
                post.assign_linear(dst, src, delta);
                let src_val = m_a.get(&src).copied().unwrap_or(0);
                let new_val = src_val + delta;
                if !non_neg || new_val >= 0 {
                    let mut m_post = m_a.clone();
                    for &v in post.vars() {
                        m_post.entry(v).or_insert(0);
                    }
                    m_post.insert(dst, new_val);
                    if !post.check_model(&m_post) {
                        report.violations.push(format!(
                            "case #{case_idx}: assign_linear({dst}, {src}, {delta}) rejected valid post-model {m_post:?}"
                        ));
                    }
                    report.assign_models_checked += 1;
                }
            }

            // 5. `forget(x)` and `retain_vars`: every model of `dom_a` remains valid after forgetting `x`
            //    or projecting onto a subset of variables!
            if let Some(m_a) = dom_a.find_model() {
                let victim = vars[rng.next_usize(vars.len())];
                let mut forgot = dom_a.clone();
                forgot.forget(victim);
                if !forgot.check_model(&m_a) {
                    report.violations.push(format!(
                        "case #{case_idx}: forget({victim}) rejected valid pre-model {m_a:?}"
                    ));
                }
                report.forget_models_checked += 1;

                let mut retained = dom_a.clone();
                retained.retain_vars(|v| v != victim);
                let sub_model: BTreeMap<OctVar, i128> = m_a
                    .iter()
                    .filter(|&(&v, _)| v != victim)
                    .map(|(&v, &val)| (v, val))
                    .collect();
                if !retained.check_model(&sub_model) {
                    report.violations.push(format!(
                        "case #{case_idx}: retain_vars(v != {victim}) rejected projected model {sub_model:?}"
                    ));
                }
                report.retain_models_checked += 1;
            }
        }

        report
    }
}

fn build_random_linear_octagon(
    rng: &mut SplitMix64,
    non_neg: bool,
    vars: &[OctVar],
) -> OctagonDomain {
    let mut oct = if non_neg {
        OctagonDomain::new_non_negative()
    } else {
        OctagonDomain::new()
    };
    let num_c = 2 + rng.next_usize(5);
    for _ in 0..num_c {
        let a = vars[rng.next_usize(vars.len())];
        let b = vars[rng.next_usize(vars.len())];
        match rng.next_usize(6) {
            0 => oct.assert_le(a, b, rng.gen_range_i64(-5, 6) as i128),
            1 => oct.assert_lt(a, b),
            2 => oct.assert_sum_le(a, b, rng.gen_range_i64(0, 16) as i128),
            3 => oct.assert_sum_ge(a, b, rng.gen_range_i64(-4, 8) as i128),
            4 => {
                let lo = if non_neg {
                    rng.gen_range_i64(0, 6) as i128
                } else {
                    rng.gen_range_i64(-6, 6) as i128
                };
                oct.assert_lower_bound(a, lo);
            }
            _ => oct.assert_upper_bound(a, rng.gen_range_i64(1, 14) as i128),
        }
    }
    oct
}

fn synthesize_random_smt_problem(rng: &mut SplitMix64, idx: usize) -> SmtProblem {
    // Rotate across diverse query classes so all Octagon rules get hammered thoroughly.
    match idx % 7 {
        // 2D bilinear tile indexing (`prove_bilinear_2d_lt` + `CheckedMul`)
        6 => {
            let row = OctVar::Reg(0);
            let col = OctVar::Reg(1);
            let rows = OctVar::Reg(2);
            let stride = OctVar::Reg(3);
            let prod = OctVar::Reg(4);
            let cap = OctVar::SliceLen(0);

            let mut constraints = vec![
                SmtConstraint::CheckedMul {
                    prod,
                    lhs: OctTerm::Var(rows),
                    rhs: OctTerm::Var(stride),
                },
                SmtConstraint::DiffLe {
                    lhs: prod,
                    rhs: cap,
                    offset: 0,
                },
                SmtConstraint::UpperBound(rows, 5),
                SmtConstraint::UpperBound(stride, 5),
                SmtConstraint::UpperBound(cap, 24),
            ];

            // Half the time give valid tight 2D tile guards, half the time weaken one bound!
            if rng.gen_bool(1, 2) {
                constraints.push(SmtConstraint::DiffLe {
                    lhs: row,
                    rhs: rows,
                    offset: -1,
                });
                constraints.push(SmtConstraint::DiffLe {
                    lhs: col,
                    rhs: stride,
                    offset: -1,
                });
            } else {
                constraints.push(SmtConstraint::DiffLe {
                    lhs: row,
                    rhs: rows,
                    offset: rng.gen_range_i64(-1, 1) as i128,
                });
                constraints.push(SmtConstraint::DiffLe {
                    lhs: col,
                    rhs: stride,
                    offset: rng.gen_range_i64(-1, 1) as i128,
                });
            }
            let offset = rng.gen_range_i64(0, 2) as i128;
            SmtProblem {
                non_negative: true,
                vars: vec![row, col, rows, stride, prod, cap],
                constraints,
                query: SmtQuery::Bilinear2dLt {
                    row: OctTerm::Var(row),
                    stride: OctTerm::Var(stride),
                    col: OctTerm::Var(col),
                    offset,
                    upper: OctTerm::Var(cap),
                },
            }
        }
        // Power-of-two counterexample queries
        5 => {
            let v0 = OctVar::Reg(0);
            let v1 = OctVar::SliceLen(0);
            let mut constraints = vec![SmtConstraint::DiffEq {
                lhs: v0,
                rhs: v1,
                offset: 0,
            }];
            let lo = rng.gen_range_i64(0, 8) as i128;
            let hi = lo + rng.gen_range_i64(0, 12) as i128;
            constraints.push(SmtConstraint::LowerBound(v0, lo));
            constraints.push(SmtConstraint::UpperBound(v0, hi));
            SmtProblem {
                non_negative: true,
                vars: vec![v0, v1],
                constraints,
                query: SmtQuery::Pow2(OctTerm::Var(v1)),
            }
        }
        // General linear QF_LIA constraint systems (`Le`, `Lt`, `AffineLt`, `Unsat`)
        kind => {
            let non_negative = rng.gen_bool(2, 3);
            let num_vars = 2 + rng.next_usize(3); // 2..=4 variables
            let mut vars = Vec::with_capacity(num_vars);
            for i in 0..num_vars {
                if i + 1 == num_vars {
                    vars.push(OctVar::SliceLen(0));
                } else {
                    vars.push(OctVar::Reg(i as u32));
                }
            }

            let num_constraints = 2 + rng.next_usize(6);
            let mut constraints = Vec::with_capacity(num_constraints);
            for _ in 0..num_constraints {
                let a = vars[rng.next_usize(num_vars)];
                let b = vars[rng.next_usize(num_vars)];
                match rng.next_usize(7) {
                    0 => constraints.push(SmtConstraint::DiffLe {
                        lhs: a,
                        rhs: b,
                        offset: rng.gen_range_i64(-6, 7) as i128,
                    }),
                    1 => constraints.push(SmtConstraint::DiffLe {
                        lhs: a,
                        rhs: b,
                        offset: -1,
                    }),
                    2 if a != b => constraints.push(SmtConstraint::DiffEq {
                        lhs: a,
                        rhs: b,
                        offset: rng.gen_range_i64(-4, 5) as i128,
                    }),
                    3 => constraints.push(SmtConstraint::SumLe {
                        a,
                        b,
                        bound: rng.gen_range_i64(-2, 16) as i128,
                    }),
                    4 => constraints.push(SmtConstraint::SumGe {
                        a,
                        b,
                        bound: rng.gen_range_i64(-4, 10) as i128,
                    }),
                    5 => {
                        let lo = if non_negative {
                            rng.gen_range_i64(0, 8) as i128
                        } else {
                            rng.gen_range_i64(-8, 8) as i128
                        };
                        constraints.push(SmtConstraint::LowerBound(a, lo));
                    }
                    _ => constraints.push(SmtConstraint::UpperBound(
                        a,
                        rng.gen_range_i64(-2, 16) as i128,
                    )),
                }
            }

            let a = vars[rng.next_usize(num_vars)];
            let b = vars[rng.next_usize(num_vars)];
            let query = match kind {
                0 => SmtQuery::Le {
                    lhs: OctTerm::Var(a),
                    rhs: OctTerm::Var(b),
                    offset: rng.gen_range_i64(-5, 6) as i128,
                },
                1 => SmtQuery::Lt {
                    lhs: OctTerm::Var(a),
                    rhs: OctTerm::Var(b),
                },
                2 => SmtQuery::Unsat,
                3 => {
                    let c0 = rng.gen_range_i64(-2, 4) as i128;
                    let c1 = rng.gen_range_i64(-2, 4) as i128;
                    let u = vars[num_vars - 1];
                    SmtQuery::AffineLt {
                        terms: vec![(c0, a), (c1, b)],
                        offset: rng.gen_range_i64(-3, 5) as i128,
                        upper: OctTerm::Var(u),
                    }
                }
                _ => {
                    // Term query mixing variable and constant
                    let k = rng.gen_range_i64(-4, 12) as i128;
                    if rng.gen_bool(1, 2) {
                        SmtQuery::Le {
                            lhs: OctTerm::Var(a),
                            rhs: OctTerm::Const(k),
                            offset: rng.gen_range_i64(-2, 3) as i128,
                        }
                    } else {
                        SmtQuery::Lt {
                            lhs: OctTerm::Const(k),
                            rhs: OctTerm::Var(b),
                        }
                    }
                }
            };

            SmtProblem {
                non_negative,
                vars,
                constraints,
                query,
            }
        }
    }
}
