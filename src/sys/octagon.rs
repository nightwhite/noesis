//! Relational Octagon Abstract Domain & Presburger/Affine Linear Bounds Solver.
//!
//! Implements Antoine Miné's (2006) $2N \times 2N$ Difference-Bound Matrix (DBM) Octagon
//! abstract domain with integer ($\mathbb{Z}$) tight closure (Bagnara-Hill-Zaffanella 2008),
//! overflow-safe `i128` arithmetic, incremental $O(N^2)$ constraint propagation, full
//! Floyd-Warshall strong closure, lattice `join` / `widen` operators, 2D affine & strided
//! tile linear inequality proving, and exact backtrack-free concrete counterexample
//! witness extraction when a proof obligation fails.
//!
//! ## Variable Encoding
//! Each variable $v_i$ ($i \in \{0, \dots, N-1\}$) maps to two signed DBM nodes:
//! - Positive node $2i$ representing $+v_i$
//! - Negative node $2i + 1$ representing $-v_i$
//! - Bar involution $\bar{k} = k \oplus 1$
//!
//! Matrix entry $M[a, b] = c$ encodes the linear inequality $v'_b - v'_a \le c$:
//! - $M[2j, 2i] = c$ and $M[2i+1, 2j+1] = c$: $v_i - v_j \le c$ (i.e. $v_i \le v_j + c$)
//! - $M[2i+1, 2j] = c$ and $M[2j+1, 2i] = c$: $v_i + v_j \le c$
//! - $M[2i, 2j+1] = c$ and $M[2j, 2i+1] = c$: $-v_i - v_j \le c$ (i.e. $v_i + v_j \ge -c$)
//! - $M[2i+1, 2i] = 2u$: $2v_i \le 2u \iff v_i \le u$
//! - $M[2i, 2i+1] = -2l$: $-2v_i \le -2l \iff v_i \ge l$

use std::collections::{BTreeMap, HashMap};
use std::fmt;

/// Variable tracked inside an [`OctagonDomain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OctVar {
    /// SSA scalar register `%r` (e.g. `usize` index or bound).
    Reg(u32),
    /// Length of a slice, SoA table, or owned buffer `len(%r)`.
    SliceLen(u32),
}

impl fmt::Display for OctVar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reg(r) => write!(f, "%{r}"),
            Self::SliceLen(r) => write!(f, "len(%{r})"),
        }
    }
}

/// Term appearing in affine/bilinear queries: either a symbolic [`OctVar`] or integer constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OctTerm {
    Var(OctVar),
    Const(i128),
}

impl fmt::Display for OctTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Var(v) => write!(f, "{v}"),
            Self::Const(c) => write!(f, "{c}"),
        }
    }
}

/// Concrete violating integer assignment extracted when an Octagon proof fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CounterexampleWitness {
    pub goal: String,
    pub assignments: BTreeMap<OctVar, i128>,
}

impl CounterexampleWitness {
    /// Converts the concrete witness assignments into a deterministic `String -> i128`
    /// map keyed by canonical variable names (e.g. `"%1"`, `"len(%0)"`).
    pub fn to_string_map(&self) -> BTreeMap<String, i128> {
        self.assignments
            .iter()
            .map(|(var, &val)| (var.to_string(), val))
            .collect()
    }
}

impl fmt::Display for CounterexampleWitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "counterexample violating `{}`: ", self.goal)?;
        if self.assignments.is_empty() {
            return write!(f, "(unconstrained)");
        }
        for (idx, (var, val)) in self.assignments.iter().enumerate() {
            if idx > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{var} = {val}")?;
        }
        Ok(())
    }
}

/// Overflow-safe signed integer upper bound with $+\infty$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Bound(i128);

impl Bound {
    const INF: Self = Self(i128::MAX);
    const ZERO: Self = Self(0);
    const MAX_FINITE: i128 = i128::MAX / 4;
    const MIN_FINITE: i128 = i128::MIN / 4;

    #[inline]
    fn fin(v: i128) -> Self {
        if v > Self::MAX_FINITE {
            Self::INF
        } else if v < Self::MIN_FINITE {
            Self(Self::MIN_FINITE)
        } else {
            Self(v)
        }
    }

    #[inline]
    fn is_inf(self) -> bool {
        self.0 == Self::INF.0
    }

    #[inline]
    fn is_neg(self) -> bool {
        self.0 < 0
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        if self.is_inf() || rhs.is_inf() {
            Self::INF
        } else {
            match self.0.checked_add(rhs.0) {
                Some(sum) => Self::fin(sum),
                None => {
                    if self.0 > 0 {
                        Self::INF
                    } else {
                        Self(Self::MIN_FINITE)
                    }
                }
            }
        }
    }

    #[inline]
    fn min(self, rhs: Self) -> Self {
        Self(self.0.min(rhs.0))
    }

    #[inline]
    fn max(self, rhs: Self) -> Self {
        Self(self.0.max(rhs.0))
    }

    #[inline]
    fn div2_floor(self) -> Self {
        if self.is_inf() {
            Self::INF
        } else {
            Self(self.0.div_euclid(2))
        }
    }

    #[inline]
    fn tighten_even(self) -> Self {
        if self.is_inf() {
            Self::INF
        } else {
            Self(self.0.div_euclid(2) * 2)
        }
    }

    #[inline]
    fn as_finite(self) -> Option<i128> {
        if self.is_inf() {
            None
        } else {
            Some(self.0)
        }
    }
}

#[inline]
fn bar(idx: usize) -> usize {
    idx ^ 1
}

/// Recorded overflow-checked product `prod == lhs * rhs` used for 2D/strided affine proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CheckedProd {
    prod: OctVar,
    lhs: OctTerm,
    rhs: OctTerm,
}

/// Relational $\mathbb{Z}$-Octagon Abstract Domain with 2D/strided affine reasoning
/// and concrete counterexample witness extraction.
#[derive(Debug, Clone)]
pub struct OctagonDomain {
    vars: Vec<OctVar>,
    var_to_idx: HashMap<OctVar, usize>,
    /// Row-major $(2N) \times (2N)$ DBM matrix.
    mat: Vec<Bound>,
    unsat: bool,
    /// When true, every newly allocated variable automatically gets $v \ge 0$ (`usize` domain).
    non_negative_default: bool,
    /// Overflow-checked multiplicative products `prod == lhs * rhs`.
    checked_prods: Vec<CheckedProd>,
}

impl Default for OctagonDomain {
    fn default() -> Self {
        Self::new()
    }
}

impl OctagonDomain {
    /// Creates an empty signed $\mathbb{Z}$-Octagon domain.
    pub fn new() -> Self {
        Self {
            vars: Vec::new(),
            var_to_idx: HashMap::new(),
            mat: Vec::new(),
            unsat: false,
            non_negative_default: false,
            checked_prods: Vec::new(),
        }
    }

    /// Creates an empty non-negative (`usize`) $\mathbb{Z}$-Octagon domain where every
    /// newly registered variable automatically carries $v \ge 0$.
    pub fn new_non_negative() -> Self {
        Self {
            vars: Vec::new(),
            var_to_idx: HashMap::new(),
            mat: Vec::new(),
            unsat: false,
            non_negative_default: true,
            checked_prods: Vec::new(),
        }
    }

    /// Marks the domain as bottom (unsatisfiable / unreachable branch).
    pub fn set_unsat(&mut self) {
        self.unsat = true;
    }

    /// Returns `true` iff the constraint system has no integer solution.
    pub fn is_unsat(&self) -> bool {
        self.unsat
    }

    /// Number of tracked variables $N$.
    pub fn num_vars(&self) -> usize {
        self.vars.len()
    }

    /// Returns the list of variables currently tracked in this octagon.
    pub fn vars(&self) -> &[OctVar] {
        &self.vars
    }

    #[inline]
    fn dim(&self) -> usize {
        self.vars.len() * 2
    }

    #[inline]
    fn get(&self, a: usize, b: usize) -> Bound {
        let d = self.dim();
        self.mat[a * d + b]
    }

    #[inline]
    fn set(&mut self, a: usize, b: usize, val: Bound) {
        let d = self.dim();
        self.mat[a * d + b] = val;
    }

    /// Allocates `var` if not already present, preserving tight closure in $O(N)$ time.
    fn ensure_var(&mut self, var: OctVar) -> usize {
        if let Some(&idx) = self.var_to_idx.get(&var) {
            return idx;
        }
        let old_n = self.vars.len();
        let old_d = old_n * 2;
        let new_n = old_n + 1;
        let new_d = new_n * 2;

        let mut new_mat = vec![Bound::INF; new_d * new_d];
        for r in 0..old_d {
            let old_row = r * old_d;
            let new_row = r * new_d;
            new_mat[new_row..new_row + old_d].copy_from_slice(&self.mat[old_row..old_row + old_d]);
        }

        let p = old_d;
        let n = old_d + 1;
        new_mat[p * new_d + p] = Bound::ZERO;
        new_mat[n * new_d + n] = Bound::ZERO;

        if self.non_negative_default {
            // -2v <= 0 (i.e. v >= 0)
            new_mat[p * new_d + n] = Bound::ZERO;
            // Maintain strong closure with existing variables that have finite unary bounds:
            // M[p, b] = min(Inf, floor(M[p, n]/2) + floor(M[bar(b), b]/2)) = floor(M[bar(b), b]/2)
            // M[a, n] = min(Inf, floor(M[a, bar(a)]/2) + floor(M[p, n]/2)) = floor(M[a, bar(a)]/2)
            for b in 0..old_d {
                let hb = new_mat[bar(b) * new_d + b].div2_floor();
                if !hb.is_inf() {
                    new_mat[p * new_d + b] = hb;
                    new_mat[bar(b) * new_d + n] = hb;
                }
            }
        }

        self.vars.push(var);
        self.var_to_idx.insert(var, old_n);
        self.mat = new_mat;
        old_n
    }

    /// Adds a single raw constraint $v'_q - v'_p \le c$ (and its coherent mirror)
    /// and incrementally restores tight $\mathbb{Z}$-closure.
    fn add_raw_constraint(&mut self, p: usize, q: usize, raw_c: Bound) {
        if self.unsat || raw_c.is_inf() {
            return;
        }
        if p == q {
            if raw_c.is_neg() {
                self.unsat = true;
            }
            return;
        }

        let c = if p == bar(q) {
            raw_c.tighten_even()
        } else {
            raw_c
        };

        if c >= self.get(p, q) {
            return;
        }
        if self.get(q, p).add(c).is_neg() {
            self.unsat = true;
            return;
        }

        let d = self.dim();
        let p2 = bar(q);
        let q2 = bar(p);

        self.set(p, q, c);
        self.set(p2, q2, c);

        // Incremental shortest-path closure through (p, q)
        let srcs1: Vec<usize> = (0..d).filter(|&a| !self.get(a, p).is_inf()).collect();
        let dsts1: Vec<usize> = (0..d).filter(|&b| !self.get(q, b).is_inf()).collect();
        for &a in &srcs1 {
            let ap = self.get(a, p).add(c);
            let row = a * d;
            for &b in &dsts1 {
                let cand = ap.add(self.mat[q * d + b]);
                if cand < self.mat[row + b] {
                    self.mat[row + b] = cand;
                }
            }
        }

        // Incremental shortest-path closure through coherent mirror (bar(q), bar(p))
        if p2 != p || q2 != q {
            let srcs2: Vec<usize> = (0..d).filter(|&a| !self.get(a, p2).is_inf()).collect();
            let dsts2: Vec<usize> = (0..d).filter(|&b| !self.get(q2, b).is_inf()).collect();
            for &a in &srcs2 {
                let ap = self.get(a, p2).add(c);
                let row = a * d;
                for &b in &dsts2 {
                    let cand = ap.add(self.mat[q2 * d + b]);
                    if cand < self.mat[row + b] {
                        self.mat[row + b] = cand;
                    }
                }
            }
        }

        self.tighten_and_strengthen();
    }

    /// Runs full Floyd-Warshall shortest-path closure followed by $\mathbb{Z}$-tightening
    /// and strengthening (Bagnara-Hill-Zaffanella 2008).
    pub fn close(&mut self) {
        if self.unsat {
            return;
        }
        let d = self.dim();
        for k in 0..d {
            let k_row = k * d;
            let srcs: Vec<usize> = (0..d).filter(|&a| !self.mat[a * d + k].is_inf()).collect();
            let dsts: Vec<usize> = (0..d).filter(|&b| !self.mat[k_row + b].is_inf()).collect();
            for &a in &srcs {
                let ak = self.mat[a * d + k];
                let a_row = a * d;
                for &b in &dsts {
                    let cand = ak.add(self.mat[k_row + b]);
                    if cand < self.mat[a_row + b] {
                        self.mat[a_row + b] = cand;
                    }
                }
            }
        }
        // Enforce coherence symmetry M[a, b] = min(M[a, b], M[bar(b), bar(a)])
        for a in 0..d {
            for b in 0..d {
                let m = self.mat[a * d + b].min(self.mat[bar(b) * d + bar(a)]);
                self.mat[a * d + b] = m;
                self.mat[bar(b) * d + bar(a)] = m;
            }
        }
        self.tighten_and_strengthen();
    }

    fn tighten_and_strengthen(&mut self) {
        if self.unsat {
            return;
        }
        let d = self.dim();
        // 1. Check negative diagonal cycles and normalize M[a, a] = 0
        for a in 0..d {
            let diag = self.mat[a * d + a];
            if diag.is_neg() {
                self.unsat = true;
                return;
            }
            self.mat[a * d + a] = Bound::ZERO;
        }

        // 2. Integer unary tightening: M[a, bar(a)] <- 2 * floor(M[a, bar(a)] / 2)
        for a in 0..d {
            let ba = bar(a);
            let t = self.mat[a * d + ba].tighten_even();
            self.mat[a * d + ba] = t;
        }

        // 3. Unary consistency check: M[2i, 2i+1] + M[2i+1, 2i] < 0 => UNSAT
        for i in 0..self.vars.len() {
            let p = 2 * i;
            let n = 2 * i + 1;
            if self.mat[p * d + n].add(self.mat[n * d + p]).is_neg() {
                self.unsat = true;
                return;
            }
        }

        // 4. Strong closure (strengthening):
        // M[a, b] <- min(M[a, b], floor(M[a, bar(a)]/2) + floor(M[bar(b), b]/2))
        let mut left_halves: Vec<(usize, Bound)> = Vec::new();
        let mut right_halves: Vec<(usize, Bound)> = Vec::new();
        for a in 0..d {
            let lh = self.mat[a * d + bar(a)].div2_floor();
            if !lh.is_inf() {
                left_halves.push((a, lh));
            }
            let rh = self.mat[bar(a) * d + a].div2_floor();
            if !rh.is_inf() {
                right_halves.push((a, rh));
            }
        }
        for &(a, lh) in &left_halves {
            let row = a * d;
            for &(b, rh) in &right_halves {
                let cand = lh.add(rh);
                if cand < self.mat[row + b] {
                    self.mat[row + b] = cand;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Core Constraint Assertions
    // -----------------------------------------------------------------------

    /// Asserts $x \le y + \text{offset}$ (equivalently $x - y \le \text{offset}$).
    pub fn assert_le(&mut self, x: OctVar, y: OctVar, offset: i128) {
        if self.unsat {
            return;
        }
        if x == y {
            if offset < 0 {
                self.unsat = true;
            }
            return;
        }
        let ix = self.ensure_var(x);
        let iy = self.ensure_var(y);
        // (+x) - (+y) <= offset  ==>  M[2*iy, 2*ix] <= offset
        self.add_raw_constraint(2 * iy, 2 * ix, Bound::fin(offset));
    }

    /// Asserts strict inequality $x < y$ (equivalently $x \le y - 1$).
    pub fn assert_lt(&mut self, x: OctVar, y: OctVar) {
        self.assert_le(x, y, -1);
    }

    /// Asserts $x = y + \text{offset}$.
    pub fn assert_eq(&mut self, x: OctVar, y: OctVar, offset: i128) {
        if self.unsat {
            return;
        }
        if x == y {
            if offset != 0 {
                self.unsat = true;
            }
            return;
        }
        self.assert_le(x, y, offset);
        if let Some(neg_off) = offset.checked_neg() {
            self.assert_le(y, x, neg_off);
        }
    }

    /// Asserts $x + y \le c$.
    pub fn assert_sum_le(&mut self, x: OctVar, y: OctVar, c: i128) {
        if self.unsat {
            return;
        }
        let ix = self.ensure_var(x);
        let iy = self.ensure_var(y);
        // (+y) - (-x) <= c  ==>  M[2*ix + 1, 2*iy] <= c
        self.add_raw_constraint(2 * ix + 1, 2 * iy, Bound::fin(c));
    }

    /// Asserts $x + y \ge c$ (equivalently $-x - y \le -c$).
    pub fn assert_sum_ge(&mut self, x: OctVar, y: OctVar, c: i128) {
        if self.unsat {
            return;
        }
        let Some(neg_c) = c.checked_neg() else {
            return;
        };
        let ix = self.ensure_var(x);
        let iy = self.ensure_var(y);
        // (-y) - (+x) <= -c  ==>  M[2*ix, 2*iy + 1] <= -c
        self.add_raw_constraint(2 * ix, 2 * iy + 1, Bound::fin(neg_c));
    }

    /// Asserts $x \ge lo$.
    pub fn assert_lower_bound(&mut self, x: OctVar, lo: i128) {
        if self.unsat {
            return;
        }
        let ix = self.ensure_var(x);
        // -2x <= -2*lo  ==>  M[2*ix, 2*ix + 1] <= -2*lo
        if let Some(b) = lo.checked_mul(-2) {
            self.add_raw_constraint(2 * ix, 2 * ix + 1, Bound::fin(b));
        }
    }

    /// Asserts $x \le hi$.
    pub fn assert_upper_bound(&mut self, x: OctVar, hi: i128) {
        if self.unsat {
            return;
        }
        let ix = self.ensure_var(x);
        // 2x <= 2*hi  ==>  M[2*ix + 1, 2*ix] <= 2*hi
        if let Some(b) = hi.checked_mul(2) {
            self.add_raw_constraint(2 * ix + 1, 2 * ix, Bound::fin(b));
        }
    }

    /// Asserts $lo \le x \le hi$.
    pub fn assert_const_range(&mut self, x: OctVar, lo: i128, hi: i128) {
        if self.unsat {
            return;
        }
        if lo > hi {
            self.unsat = true;
            return;
        }
        self.assert_lower_bound(x, lo);
        self.assert_upper_bound(x, hi);
    }

    /// Asserts $x \ge 0$.
    pub fn assert_non_negative(&mut self, x: OctVar) {
        self.assert_lower_bound(x, 0);
    }

    /// Asserts $a \le b + \text{offset}$ over general [`OctTerm`] operands.
    pub fn assert_le_term(&mut self, a: OctTerm, b: OctTerm, offset: i128) {
        if self.unsat {
            return;
        }
        match (a, b) {
            (OctTerm::Var(x), OctTerm::Var(y)) => self.assert_le(x, y, offset),
            (OctTerm::Const(c), OctTerm::Var(y)) => {
                // c <= y + offset  <=>  y >= c - offset
                if let Some(lo) = c.checked_sub(offset) {
                    self.assert_lower_bound(y, lo);
                }
            }
            (OctTerm::Var(x), OctTerm::Const(c)) => {
                // x <= c + offset
                if let Some(hi) = c.checked_add(offset) {
                    self.assert_upper_bound(x, hi);
                }
            }
            (OctTerm::Const(ca), OctTerm::Const(cb)) => {
                if let Some(rhs) = cb.checked_add(offset) {
                    if ca > rhs {
                        self.unsat = true;
                    }
                }
            }
        }
    }

    /// Asserts $a < b$ over general [`OctTerm`] operands.
    pub fn assert_lt_term(&mut self, a: OctTerm, b: OctTerm) {
        self.assert_le_term(a, b, -1);
    }

    /// Asserts $a = b + \text{offset}$ over general [`OctTerm`] operands.
    pub fn assert_eq_term(&mut self, a: OctTerm, b: OctTerm, offset: i128) {
        self.assert_le_term(a, b, offset);
        if let Some(neg_off) = offset.checked_neg() {
            self.assert_le_term(b, a, neg_off);
        }
    }

    /// Records an overflow-checked product `prod == lhs * rhs` for 2D/strided affine proofs.
    pub fn record_checked_mul(&mut self, prod: OctVar, lhs: OctTerm, rhs: OctTerm) {
        if self.unsat {
            return;
        }
        self.ensure_var(prod);
        if let OctTerm::Var(v) = lhs {
            self.ensure_var(v);
        }
        if let OctTerm::Var(v) = rhs {
            self.ensure_var(v);
        }
        let cp = CheckedProd { prod, lhs, rhs };
        if !self.checked_prods.contains(&cp) {
            self.checked_prods.push(cp);
        }
        // Also deduce unary bounds when both operands have finite bounds
        if let (Some(l_lo), Some(l_hi), Some(r_lo), Some(r_hi)) = (
            self.term_lower_bound(lhs),
            self.term_upper_bound(lhs),
            self.term_lower_bound(rhs),
            self.term_upper_bound(rhs),
        ) {
            if l_lo >= 0 && r_lo >= 0 {
                if let (Some(p_lo), Some(p_hi)) = (l_lo.checked_mul(r_lo), l_hi.checked_mul(r_hi)) {
                    self.assert_const_range(prod, p_lo, p_hi);
                }
            }
        }
    }

    /// Exact relational transfer function for `dst := src + delta` (handles both `dst == src`
    /// via exact $O(N)$ invertible DBM translation and `dst != src` via projection + equality).
    pub fn assign_linear(&mut self, dst: OctVar, src: OctVar, delta: i128) {
        if self.unsat {
            return;
        }
        if dst == src {
            if delta == 0 {
                return;
            }
            let i = self.ensure_var(dst);
            let p = 2 * i;
            let n = 2 * i + 1;
            let d = self.dim();
            let d_pos = Bound::fin(delta);
            let d_neg = Bound::fin(delta.saturating_neg());
            let d_2pos = Bound::fin(delta.saturating_mul(2));
            let d_2neg = Bound::fin(delta.saturating_neg().saturating_mul(2));

            // Remove stale checked_prods referencing the old value of `dst`
            self.checked_prods.retain(|cp| {
                cp.prod != dst && cp.lhs != OctTerm::Var(dst) && cp.rhs != OctTerm::Var(dst)
            });

            for j in 0..d {
                if j == p || j == n {
                    continue;
                }
                // M[j, p] (+x_new - v'_j = +x_old - v'_j + delta)
                let jp = self.mat[j * d + p].add(d_pos);
                self.mat[j * d + p] = jp;
                self.mat[n * d + bar(j)] = jp;

                // M[p, j] (v'_j - x_new = v'_j - x_old - delta)
                let pj = self.mat[p * d + j].add(d_neg);
                self.mat[p * d + j] = pj;
                self.mat[bar(j) * d + n] = pj;
            }
            // Unary bounds on x_new
            self.mat[n * d + p] = self.mat[n * d + p].add(d_2pos);
            self.mat[p * d + n] = self.mat[p * d + n].add(d_2neg);
            if self.non_negative_default {
                // Re-enforce x_new >= 0 if unsigned domain
                self.add_raw_constraint(p, n, Bound::ZERO);
            } else {
                self.tighten_and_strengthen();
            }
        } else {
            self.forget(dst);
            self.assert_eq(dst, src, delta);
        }
    }

    /// Projects out (forgets) all constraints mentioning `x` while preserving all
    /// transitive constraints among all other variables.
    pub fn forget(&mut self, x: OctVar) {
        self.checked_prods
            .retain(|cp| cp.prod != x && cp.lhs != OctTerm::Var(x) && cp.rhs != OctTerm::Var(x));
        if self.unsat {
            return;
        }
        let Some(&i) = self.var_to_idx.get(&x) else {
            return;
        };
        let p = 2 * i;
        let n = 2 * i + 1;
        let d = self.dim();
        for k in 0..d {
            self.mat[p * d + k] = Bound::INF;
            self.mat[n * d + k] = Bound::INF;
            self.mat[k * d + p] = Bound::INF;
            self.mat[k * d + n] = Bound::INF;
        }
        self.mat[p * d + p] = Bound::ZERO;
        self.mat[n * d + n] = Bound::ZERO;
        if self.non_negative_default {
            self.mat[p * d + n] = Bound::ZERO;
            for b in 0..d {
                if b == p || b == n {
                    continue;
                }
                let hb = self.mat[bar(b) * d + b].div2_floor();
                if !hb.is_inf() {
                    self.mat[p * d + b] = hb;
                    self.mat[bar(b) * d + n] = hb;
                }
            }
        }
    }

    /// Projects out all variables for which `keep(var)` is `false` and compacts the DBM.
    /// Because the DBM is tightly closed, this is 100% lossless for all surviving variables.
    pub fn retain_vars(&mut self, keep: impl Fn(OctVar) -> bool) {
        self.checked_prods.retain(|cp| {
            keep(cp.prod)
                && match cp.lhs {
                    OctTerm::Var(v) => keep(v),
                    OctTerm::Const(_) => true,
                }
                && match cp.rhs {
                    OctTerm::Var(v) => keep(v),
                    OctTerm::Const(_) => true,
                }
        });
        if self.unsat {
            return;
        }
        let kept_indices: Vec<usize> = self
            .vars
            .iter()
            .enumerate()
            .filter_map(|(idx, &v)| keep(v).then_some(idx))
            .collect();
        if kept_indices.len() == self.vars.len() {
            return;
        }
        let old_d = self.dim();
        let new_n = kept_indices.len();
        let new_d = new_n * 2;
        let mut new_vars = Vec::with_capacity(new_n);
        let mut new_map = HashMap::with_capacity(new_n);
        for (new_i, &old_i) in kept_indices.iter().enumerate() {
            let v = self.vars[old_i];
            new_vars.push(v);
            new_map.insert(v, new_i);
        }
        let mut new_mat = vec![Bound::INF; new_d * new_d];
        for (na, &oa) in kept_indices.iter().enumerate() {
            for (nb, &ob) in kept_indices.iter().enumerate() {
                for sa in 0..2 {
                    for sb in 0..2 {
                        new_mat[(2 * na + sa) * new_d + (2 * nb + sb)] =
                            self.mat[(2 * oa + sa) * old_d + (2 * ob + sb)];
                    }
                }
            }
        }
        self.vars = new_vars;
        self.var_to_idx = new_map;
        self.mat = new_mat;
    }

    // -----------------------------------------------------------------------
    // Lattice Operations: Join (Branch Merge), Widen (Loop Fixpoint), Subsumes
    // -----------------------------------------------------------------------

    /// Aligns two domains onto the union of their variables (without closing the result).
    fn aligned_pair(&self, other: &Self) -> (Vec<OctVar>, HashMap<OctVar, usize>, Self, Self) {
        let mut union_vars = self.vars.clone();
        for &v in &other.vars {
            if !self.var_to_idx.contains_key(&v) {
                union_vars.push(v);
            }
        }
        let non_neg = self.non_negative_default || other.non_negative_default;
        let expand = |src: &Self| -> Self {
            let mut out = src.clone();
            out.non_negative_default = non_neg;
            for &v in &union_vars {
                out.ensure_var(v);
            }
            // Reorder into canonical `union_vars` order
            let n = union_vars.len();
            let d = n * 2;
            let mut map = HashMap::with_capacity(n);
            let mut perm = Vec::with_capacity(n);
            for (new_i, &v) in union_vars.iter().enumerate() {
                map.insert(v, new_i);
                perm.push(out.var_to_idx[&v]);
            }
            let mut mat = vec![Bound::INF; d * d];
            for (na, &oa) in perm.iter().enumerate() {
                for (nb, &ob) in perm.iter().enumerate() {
                    for sa in 0..2 {
                        for sb in 0..2 {
                            mat[(2 * na + sa) * d + (2 * nb + sb)] =
                                out.mat[(2 * oa + sa) * d + (2 * ob + sb)];
                        }
                    }
                }
            }
            Self {
                vars: union_vars.clone(),
                var_to_idx: map,
                mat,
                unsat: src.unsat,
                non_negative_default: non_neg,
                checked_prods: src.checked_prods.clone(),
            }
        };

        let a = expand(self);
        let b = expand(other);
        let map = a.var_to_idx.clone();
        (union_vars, map, a, b)
    }

    /// Least upper bound ($\sqcup$) for control-flow branch merges (`if_cond` / `else_br`).
    pub fn join(&self, other: &Self) -> Self {
        if self.unsat {
            return other.clone();
        }
        if other.unsat {
            return self.clone();
        }
        let (union_vars, map, a, b) = self.aligned_pair(other);
        let mat: Vec<Bound> = a
            .mat
            .iter()
            .zip(b.mat.iter())
            .map(|(&x, &y)| x.max(y))
            .collect();
        let checked_prods: Vec<CheckedProd> = a
            .checked_prods
            .iter()
            .copied()
            .filter(|cp| b.checked_prods.contains(cp))
            .collect();
        let mut res = Self {
            vars: union_vars,
            var_to_idx: map,
            mat,
            unsat: false,
            non_negative_default: a.non_negative_default,
            checked_prods,
        };
        res.close();
        res
    }

    /// Standard Octagon widening ($\nabla$) guaranteeing finite ascending chains for
    /// loop fixpoint computation. Drops any bound that grew strictly weaker in `next`.
    pub fn widen(&self, next: &Self) -> Self {
        if self.unsat {
            return next.clone();
        }
        if next.unsat {
            return self.clone();
        }
        let (union_vars, map, a, b) = self.aligned_pair(next);
        let d = union_vars.len() * 2;
        let mut mat = vec![Bound::INF; d * d];
        for r in 0..d {
            for c in 0..d {
                let idx = r * d + c;
                if r == c {
                    mat[idx] = Bound::ZERO;
                } else if b.mat[idx] <= a.mat[idx] {
                    mat[idx] = a.mat[idx];
                } else if a.non_negative_default && r % 2 == 0 && c == r + 1 {
                    mat[idx] = Bound::ZERO;
                } else {
                    mat[idx] = Bound::INF;
                }
            }
        }
        let checked_prods: Vec<CheckedProd> = a
            .checked_prods
            .iter()
            .copied()
            .filter(|cp| b.checked_prods.contains(cp))
            .collect();
        // Note: Standard Miné widening intentionally avoids over-tightening unstable bounds,
        // keeping the matrix sound while preserving exact termination.
        Self {
            vars: union_vars,
            var_to_idx: map,
            mat,
            unsat: false,
            non_negative_default: a.non_negative_default,
            checked_prods,
        }
    }

    /// Returns `true` iff every integer state satisfying `other` also satisfies `self`
    /// (i.e., `other` $\sqsubseteq$ `self`, used as loop fixpoint convergence test).
    pub fn subsumes(&self, other: &Self) -> bool {
        if other.unsat {
            return true;
        }
        if self.unsat {
            return false;
        }
        let (_, _, a, b) = self.aligned_pair(other);
        // `b <= a` pointwise means every constraint of `a` is implied by `b`
        a.mat.iter().zip(b.mat.iter()).all(|(&ca, &cb)| cb <= ca)
    }

    // -----------------------------------------------------------------------
    // Queries & Proving
    // -----------------------------------------------------------------------

    /// Returns the tightest known constant lower bound on `x` (if finite).
    pub fn lower_bound(&self, x: OctVar) -> Option<i128> {
        if self.unsat {
            return None;
        }
        match self.var_to_idx.get(&x) {
            Some(&i) => {
                // -2x <= M[2i, 2i+1]  ==>  x >= -(M[2i, 2i+1] / 2)
                self.get(2 * i, 2 * i + 1)
                    .div2_floor()
                    .as_finite()
                    .and_then(|v| v.checked_neg())
            }
            None => self.non_negative_default.then_some(0),
        }
    }

    /// Returns the tightest known constant upper bound on `x` (if finite).
    pub fn upper_bound(&self, x: OctVar) -> Option<i128> {
        if self.unsat {
            return None;
        }
        let &i = self.var_to_idx.get(&x)?;
        self.get(2 * i + 1, 2 * i).div2_floor().as_finite()
    }

    fn term_lower_bound(&self, t: OctTerm) -> Option<i128> {
        match t {
            OctTerm::Const(c) => Some(c),
            OctTerm::Var(v) => self.lower_bound(v),
        }
    }

    fn term_upper_bound(&self, t: OctTerm) -> Option<i128> {
        match t {
            OctTerm::Const(c) => Some(c),
            OctTerm::Var(v) => self.upper_bound(v),
        }
    }

    /// Returns `true` iff this domain entails $x \le y + \text{offset}$ ($x - y \le \text{offset}$).
    pub fn prove_le(&self, x: OctVar, y: OctVar, offset: i128) -> bool {
        if self.unsat {
            return true;
        }
        if x == y {
            return 0 <= offset;
        }
        match (self.var_to_idx.get(&x), self.var_to_idx.get(&y)) {
            (Some(&ix), Some(&iy)) => self.get(2 * iy, 2 * ix) <= Bound::fin(offset),
            (Some(_), None) => {
                // If y >= 0 implicitly and x <= offset, then x - y <= x <= offset
                if self.non_negative_default {
                    self.upper_bound(x).is_some_and(|hi| hi <= offset)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Returns `true` iff this domain entails strict inequality $x < y$.
    pub fn prove_lt(&self, x: OctVar, y: OctVar) -> bool {
        self.prove_le(x, y, -1)
    }

    /// Returns `true` iff this domain entails $x \ge lo$.
    pub fn prove_ge_const(&self, x: OctVar, lo: i128) -> bool {
        if self.unsat {
            return true;
        }
        self.lower_bound(x).is_some_and(|l| l >= lo)
    }

    /// Returns `true` iff this domain entails $x \le hi$.
    pub fn prove_le_const(&self, x: OctVar, hi: i128) -> bool {
        if self.unsat {
            return true;
        }
        self.upper_bound(x).is_some_and(|u| u <= hi)
    }

    /// Returns `true` iff this domain entails $a \le b + \text{offset}$ over [`OctTerm`]s.
    pub fn prove_le_term(&self, a: OctTerm, b: OctTerm, offset: i128) -> bool {
        if self.unsat {
            return true;
        }
        match (a, b) {
            (OctTerm::Var(x), OctTerm::Var(y)) => self.prove_le(x, y, offset),
            (OctTerm::Const(c), OctTerm::Var(y)) => c
                .checked_sub(offset)
                .is_some_and(|lo| self.prove_ge_const(y, lo)),
            (OctTerm::Var(x), OctTerm::Const(c)) => c
                .checked_add(offset)
                .is_some_and(|hi| self.prove_le_const(x, hi)),
            (OctTerm::Const(ca), OctTerm::Const(cb)) => {
                cb.checked_add(offset).is_some_and(|rhs| ca <= rhs)
            }
        }
    }

    /// Returns `true` iff this domain entails $a < b$ over [`OctTerm`]s.
    pub fn prove_lt_term(&self, a: OctTerm, b: OctTerm) -> bool {
        self.prove_le_term(a, b, -1)
    }

    /// Returns `true` iff `x + k` is guaranteed not to overflow unsigned `usize` arithmetic,
    /// i.e. there exists a tracked `usize` variable `u` with $x + k \le u$, or a finite
    /// constant upper bound $x \le \text{usize::MAX} - k$.
    pub fn proves_add_no_overflow(&self, x: OctVar, k: u64) -> bool {
        if self.unsat || k == 0 {
            return true;
        }
        let k_i = i128::from(k);
        if let Some(hi) = self.upper_bound(x) {
            if let Some(sum) = hi.checked_add(k_i) {
                if sum <= i128::from(usize::MAX as u64) {
                    return true;
                }
            }
        }
        let Some(&ix) = self.var_to_idx.get(&x) else {
            return false;
        };
        let target = Bound::fin(-k_i);
        // Any tracked variable `u` is a runtime `usize <= usize::MAX`.
        // If `x - u <= -k`, then `x + k <= u <= usize::MAX`!
        for iu in 0..self.vars.len() {
            if iu != ix && self.get(2 * iu, 2 * ix) <= target {
                return true;
            }
        }
        false
    }

    /// Proves a general linear affine inequality $\sum_k a_k v_k + \text{offset} < \text{upper}$
    /// using the Octagon DBM (constant bounds, single-variable relational difference, two-variable
    /// sum bounds, and relational upper substitution).
    pub fn prove_affine_lt(&self, terms: &[(i128, OctVar)], offset: i128, upper: OctTerm) -> bool {
        if self.unsat {
            return true;
        }
        // Normalize and combine duplicate variables
        let mut combined: BTreeMap<OctVar, i128> = BTreeMap::new();
        for &(coeff, var) in terms {
            if coeff != 0 {
                let entry = combined.entry(var).or_insert(0);
                let Some(next) = entry.checked_add(coeff) else {
                    return false;
                };
                *entry = next;
            }
        }
        combined.retain(|_, c| *c != 0);

        // 0 terms: constant offset < upper
        if combined.is_empty() {
            return self.prove_lt_term(OctTerm::Const(offset), upper);
        }

        // 1 term: a * x + offset < upper
        if combined.len() == 1 {
            let (&x, &a) = combined.iter().next().unwrap();
            if a == 1 {
                if let Some(neg_off) = offset.checked_neg().and_then(|v| v.checked_sub(1)) {
                    if self.prove_le_term(OctTerm::Var(x), upper, neg_off) {
                        return true;
                    }
                }
            }
        }

        // 2 terms with unit positive coefficients: x + y + offset < upper
        if combined.len() == 2 {
            let mut it = combined.iter();
            let (&x, &ax) = it.next().unwrap();
            let (&y, &ay) = it.next().unwrap();
            if ax == 1 && ay == 1 {
                if let (Some(&ix), Some(&iy)) = (self.var_to_idx.get(&x), self.var_to_idx.get(&y)) {
                    if let Some(sum_hi) = self.get(2 * ix + 1, 2 * iy).as_finite() {
                        if let Some(lhs_hi) = sum_hi.checked_add(offset) {
                            if self.prove_lt_term(OctTerm::Const(lhs_hi), upper) {
                                return true;
                            }
                        }
                    }
                }
                // Check splitting through a constant upper bound on either x or y
                if let Some(y_hi) = self.upper_bound(y) {
                    if let Some(eff_off) = offset.checked_add(y_hi) {
                        if let Some(neg) = eff_off.checked_neg().and_then(|v| v.checked_sub(1)) {
                            if self.prove_le_term(OctTerm::Var(x), upper, neg) {
                                return true;
                            }
                        }
                    }
                }
                if let Some(x_hi) = self.upper_bound(x) {
                    if let Some(eff_off) = offset.checked_add(x_hi) {
                        if let Some(neg) = eff_off.checked_neg().and_then(|v| v.checked_sub(1)) {
                            if self.prove_le_term(OctTerm::Var(y), upper, neg) {
                                return true;
                            }
                        }
                    }
                }
            }
        }

        // General interval / constant-bound evaluation:
        // sum_{a > 0} a * hi(v) + sum_{a < 0} a * lo(v) + offset < lo(upper)
        let mut lhs_max = Some(offset);
        for (&v, &a) in &combined {
            let term_max = if a > 0 {
                self.upper_bound(v).and_then(|u| a.checked_mul(u))
            } else {
                self.lower_bound(v).and_then(|l| a.checked_mul(l))
            };
            lhs_max = lhs_max.and_then(|acc| term_max.and_then(|t| acc.checked_add(t)));
        }
        if let Some(max_val) = lhs_max {
            if self.prove_lt_term(OctTerm::Const(max_val), upper) {
                return true;
            }
        }

        // Strided constant-tile reduction: `S * i + b * j + c < upper` (S > 0, b >= 0)
        // If `0 <= b * j + c < S` and `i < I` and `S * I <= upper` (via checked_prods or const):
        if combined.len() == 2 {
            let entries: Vec<(OctVar, i128)> = combined.into_iter().collect();
            for [(row_v, stride_c), (col_v, col_c)] in
                [[entries[0], entries[1]], [entries[1], entries[0]]]
            {
                if stride_c > 0 && col_c >= 0 {
                    if let (Some(col_lo), Some(col_hi)) =
                        (self.lower_bound(col_v), self.upper_bound(col_v))
                    {
                        if let (Some(min_rem), Some(max_rem)) = (
                            col_c
                                .checked_mul(col_lo)
                                .and_then(|v| v.checked_add(offset)),
                            col_c
                                .checked_mul(col_hi)
                                .and_then(|v| v.checked_add(offset)),
                        ) {
                            if min_rem >= 0
                                && max_rem < stride_c
                                && self.prove_bilinear_2d_lt(
                                    OctTerm::Var(row_v),
                                    OctTerm::Const(stride_c),
                                    OctTerm::Const(max_rem),
                                    0,
                                    upper,
                                )
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }

        false
    }

    /// Proves 2D / strided affine tile indexing:
    /// `row * stride + col + offset < upper` (and `>= 0`), using the Octagon DBM
    /// and overflow-checked product bounds (`mul_checked`).
    pub fn prove_bilinear_2d_lt(
        &self,
        row: OctTerm,
        stride: OctTerm,
        col: OctTerm,
        offset: i128,
        upper: OctTerm,
    ) -> bool {
        if self.unsat {
            return true;
        }
        // Check `0 <= col + offset < stride`
        let col_non_neg = self
            .term_lower_bound(col)
            .and_then(|l| l.checked_add(offset))
            .is_some_and(|v| v >= 0);
        if !col_non_neg {
            return false;
        }
        let col_lt_stride = offset
            .checked_neg()
            .and_then(|v| v.checked_sub(1))
            .is_some_and(|off| self.prove_le_term(col, stride, off));
        if !col_lt_stride {
            return false;
        }

        // Case 1: Checked product `prod == A * B` with `prod <= upper`,
        // `stride <= B` and `row < A` (or symmetric `stride <= A` and `row < B`).
        for cp in &self.checked_prods {
            if !self.prove_le_term(OctTerm::Var(cp.prod), upper, 0) {
                continue;
            }
            if self.prove_le_term(stride, cp.rhs, 0) && self.prove_lt_term(row, cp.lhs) {
                return true;
            }
            if self.prove_le_term(stride, cp.lhs, 0) && self.prove_lt_term(row, cp.rhs) {
                return true;
            }
        }

        // Case 2: Finite constant bounds on `row`, `stride`, `col`:
        // `row_max * stride_max + col_max + offset < upper_min`
        if let (Some(r_lo), Some(r_hi), Some(s_lo), Some(s_hi), Some(c_hi)) = (
            self.term_lower_bound(row),
            self.term_upper_bound(row),
            self.term_lower_bound(stride),
            self.term_upper_bound(stride),
            self.term_upper_bound(col),
        ) {
            if r_lo >= 0 && s_lo >= 0 {
                if let Some(max_idx) = r_hi
                    .checked_mul(s_hi)
                    .and_then(|v| v.checked_add(c_hi))
                    .and_then(|v| v.checked_add(offset))
                {
                    if self.prove_lt_term(OctTerm::Const(max_idx), upper) {
                        return true;
                    }
                }
            }
        }

        false
    }

    // -----------------------------------------------------------------------
    // Concrete Integer Counterexample Witness Extraction
    // -----------------------------------------------------------------------

    /// Extracts a concrete integer model satisfying every constraint in this octagon.
    /// Returns `None` iff `self.is_unsat()`.
    pub fn find_model(&self) -> Option<BTreeMap<OctVar, i128>> {
        if self.unsat {
            return None;
        }
        let mut work = self.clone();
        work.close();
        if work.unsat {
            return None;
        }
        let mut model = BTreeMap::new();
        let vars = work.vars.clone();
        for v in vars {
            let lo = work.lower_bound(v);
            let hi = work.upper_bound(v);
            let chosen = match (lo, hi) {
                (Some(l), Some(h)) => {
                    if l > h {
                        return None;
                    }
                    if l <= 0 && 0 <= h {
                        0
                    } else if l > 0 {
                        l
                    } else {
                        h
                    }
                }
                (Some(l), None) => l.max(0),
                (None, Some(h)) => h.min(0),
                (None, None) => 0,
            };
            work.assert_const_range(v, chosen, chosen);
            if work.unsat {
                return None;
            }
            model.insert(v, chosen);
        }
        Some(model)
    }

    /// Checks whether a concrete integer assignment `model` satisfies every finite
    /// constraint in this Octagon domain (and non-negativity when `non_negative_default`).
    pub fn check_model(&self, model: &BTreeMap<OctVar, i128>) -> bool {
        if self.unsat {
            return false;
        }
        if self.non_negative_default && model.values().any(|&v| v < 0) {
            return false;
        }
        let n = self.vars.len();
        let d = n * 2;
        let mut node_vals = Vec::with_capacity(d);
        for &var in &self.vars {
            let Some(&val) = model.get(&var) else {
                return false;
            };
            let Some(neg_val) = val.checked_neg() else {
                return false;
            };
            node_vals.push(val);
            node_vals.push(neg_val);
        }
        for a in 0..d {
            for b in 0..d {
                if let Some(bound) = self.get(a, b).as_finite() {
                    let Some(diff) = node_vals[b].checked_sub(node_vals[a]) else {
                        return false;
                    };
                    if diff > bound {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Extracts a concrete integer model satisfying every constraint in this octagon,
    /// steering variables toward `preferred` values, `minimize` (tightest lower bound),
    /// or `maximize` (tightest finite upper bound) while remaining 100% sound.
    pub fn find_model_guided(
        &self,
        preferred: &[(OctVar, i128)],
        minimize: &[OctVar],
        maximize: &[OctVar],
    ) -> Option<BTreeMap<OctVar, i128>> {
        if self.unsat {
            return None;
        }
        let mut work = self.clone();
        for &(v, _) in preferred {
            work.ensure_var(v);
        }
        for &v in minimize {
            work.ensure_var(v);
        }
        for &v in maximize {
            work.ensure_var(v);
        }
        work.close();
        if work.unsat {
            return None;
        }

        let mut model = BTreeMap::new();
        let fix_var = |w: &mut OctagonDomain,
                       m: &mut BTreeMap<OctVar, i128>,
                       v: OctVar,
                       chosen: i128|
         -> bool {
            w.assert_const_range(v, chosen, chosen);
            if w.unsat {
                return false;
            }
            m.insert(v, chosen);
            true
        };

        for &(v, target) in preferred {
            if model.contains_key(&v) {
                continue;
            }
            let lo = work.lower_bound(v);
            let hi = work.upper_bound(v);
            let chosen = match (lo, hi) {
                (Some(l), Some(h)) => {
                    if l > h {
                        return None;
                    }
                    target.clamp(l, h)
                }
                (Some(l), None) => target.max(l),
                (None, Some(h)) => target.min(h),
                (None, None) => target,
            };
            if !fix_var(&mut work, &mut model, v, chosen) {
                return None;
            }
        }

        for &v in minimize {
            if model.contains_key(&v) {
                continue;
            }
            let lo = work.lower_bound(v);
            let hi = work.upper_bound(v);
            let chosen = match (lo, hi) {
                (Some(l), Some(h)) => {
                    if l > h {
                        return None;
                    }
                    l
                }
                (Some(l), None) => l,
                (None, Some(h)) => h.min(0),
                (None, None) => 0,
            };
            if !fix_var(&mut work, &mut model, v, chosen) {
                return None;
            }
        }

        for &v in maximize {
            if model.contains_key(&v) {
                continue;
            }
            let lo = work.lower_bound(v);
            let hi = work.upper_bound(v);
            let chosen = match (lo, hi) {
                (Some(l), Some(h)) => {
                    if l > h {
                        return None;
                    }
                    h
                }
                (Some(l), None) => l.max(0),
                (None, Some(h)) => h,
                (None, None) => 0,
            };
            if !fix_var(&mut work, &mut model, v, chosen) {
                return None;
            }
        }

        let remaining_vars = work.vars.clone();
        for v in remaining_vars {
            if model.contains_key(&v) {
                continue;
            }
            let lo = work.lower_bound(v);
            let hi = work.upper_bound(v);
            let chosen = match (lo, hi) {
                (Some(l), Some(h)) => {
                    if l > h {
                        return None;
                    }
                    if l <= 0 && 0 <= h {
                        0
                    } else if l > 0 {
                        l
                    } else {
                        h
                    }
                }
                (Some(l), None) => l.max(0),
                (None, Some(h)) => h.min(0),
                (None, None) => 0,
            };
            if !fix_var(&mut work, &mut model, v, chosen) {
                return None;
            }
        }

        Some(model)
    }

    /// Attempts to refute $x \le y + \text{offset}$ by asserting its negation
    /// ($y \le x - \text{offset} - 1$) and extracting a concrete integer assignment
    /// that satisfies the current domain while violating the goal.
    /// Returns `None` iff the goal is entailed (no counterexample exists).
    pub fn counterexample_le(
        &self,
        x: OctVar,
        y: OctVar,
        offset: i128,
    ) -> Option<CounterexampleWitness> {
        let goal = if offset == 0 {
            format!("{x} <= {y}")
        } else if offset == -1 {
            format!("{x} < {y}")
        } else if offset > 0 {
            format!("{x} <= {y} + {offset}")
        } else {
            format!("{x} + {} <= {y}", -offset)
        };
        self.counterexample_le_term(OctTerm::Var(x), OctTerm::Var(y), offset, goal)
    }

    /// Attempts to refute $x < y$ and return a concrete violating assignment.
    pub fn counterexample_lt(&self, x: OctVar, y: OctVar) -> Option<CounterexampleWitness> {
        self.counterexample_le(x, y, -1)
    }

    /// Primary entry point for extracting a concrete violating integer assignment for
    /// the target linear obligation $a \le b + \text{offset}$.
    pub fn extract_counterexample(
        &self,
        a: OctTerm,
        b: OctTerm,
        offset: i128,
        goal: impl Into<String>,
    ) -> Option<CounterexampleWitness> {
        self.counterexample_le_term(a, b, offset, goal.into())
    }

    /// Attempts to refute $a \le b + \text{offset}$ over [`OctTerm`]s and return a
    /// concrete violating integer assignment.
    pub fn counterexample_le_term(
        &self,
        a: OctTerm,
        b: OctTerm,
        offset: i128,
        goal: String,
    ) -> Option<CounterexampleWitness> {
        if self.unsat {
            return None;
        }
        let mut refuted = self.clone();
        if let OctTerm::Var(v) = a {
            refuted.ensure_var(v);
        }
        if let OctTerm::Var(v) = b {
            refuted.ensure_var(v);
        }
        // Negate `a <= b + offset`  ==>  `b + offset + 1 <= a`  ==>  `b <= a + (-offset - 1)`
        let neg_off = offset.checked_neg()?.checked_sub(1)?;
        refuted.assert_le_term(b, a, neg_off);
        let assignments = refuted.find_model()?;
        Some(CounterexampleWitness { goal, assignments })
    }

    /// Attempts to refute $a < b$ over [`OctTerm`]s and return a concrete violating assignment.
    pub fn counterexample_lt_term(&self, a: OctTerm, b: OctTerm) -> Option<CounterexampleWitness> {
        let goal = format!("{a} < {b}");
        self.counterexample_le_term(a, b, -1, goal)
    }

    /// Extracts a concrete non-power-of-two integer witness (such as `3` or `0`)
    /// satisfying all constraints in this Octagon while violating `pow2(target)`.
    pub fn counterexample_not_pow2(&self, target: OctTerm) -> Option<CounterexampleWitness> {
        fn is_pow2_val(v: i128) -> bool {
            v >= 1 && (v & (v - 1)) == 0
        }

        if self.unsat {
            return None;
        }
        match target {
            OctTerm::Const(c) => {
                if is_pow2_val(c) {
                    return None;
                }
                let assignments = self.find_model()?;
                Some(CounterexampleWitness {
                    goal: format!("pow2({c})"),
                    assignments,
                })
            }
            OctTerm::Var(v) => {
                let mut base = self.clone();
                base.ensure_var(v);
                base.close();
                if base.unsat {
                    return None;
                }
                let lo =
                    base.lower_bound(v)
                        .unwrap_or(if base.non_negative_default { 0 } else { -1 });
                let hi = base.upper_bound(v);

                // Prefer canonical small non-power-of-two values (`3`, then `0`),
                // then scan upward from `max(lo, 0)` within the feasible interval.
                let mut candidates: Vec<i128> = Vec::with_capacity(16);
                for &pref in &[3_i128, 0_i128, 5_i128, 6_i128] {
                    if !is_pow2_val(pref) && pref >= lo && hi.map_or(true, |h| pref <= h) {
                        candidates.push(pref);
                    }
                }
                let scan_start = lo.max(0);
                let scan_end = hi
                    .unwrap_or_else(|| scan_start.saturating_add(128))
                    .min(scan_start.saturating_add(128));
                for c in scan_start..=scan_end {
                    if !is_pow2_val(c) && !candidates.contains(&c) {
                        candidates.push(c);
                        if candidates.len() >= 16 {
                            break;
                        }
                    }
                }
                if !base.non_negative_default && lo < 0 && !candidates.contains(&lo) {
                    candidates.push(lo);
                }

                for cand_val in candidates {
                    let mut attempt = base.clone();
                    attempt.assert_const_range(v, cand_val, cand_val);
                    if let Some(assignments) = attempt.find_model() {
                        return Some(CounterexampleWitness {
                            goal: format!("pow2({v})"),
                            assignments,
                        });
                    }
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octagon_transitive_chain_and_counterexample() {
        let mut oct = OctagonDomain::new_non_negative();
        let a = OctVar::Reg(0);
        let b = OctVar::Reg(1);
        let c = OctVar::Reg(2);
        let len = OctVar::SliceLen(0);

        // a <= b, b + 4 <= c, c <= len(buf)
        oct.assert_le(a, b, 0);
        oct.assert_le(b, c, -4);
        oct.assert_le(c, len, 0);

        // Must prove a + 3 < len(buf)  (i.e. a <= len - 4)
        assert!(oct.prove_le(a, len, -4));
        assert!(oct.prove_lt(a, len));
        // Must NOT prove a + 4 < len(buf) (i.e. a <= len - 5)
        assert!(!oct.prove_le(a, len, -5));

        let witness = oct
            .counterexample_le(a, len, -5)
            .expect("must extract concrete counterexample");
        assert!(oct.check_model(&witness.assignments));
        let va = witness.assignments[&a];
        let vb = witness.assignments[&b];
        let vc = witness.assignments[&c];
        let vlen = witness.assignments[&len];
        assert!(va <= vb && vb + 4 <= vc && vc <= vlen);
        assert!(va + 4 >= vlen, "witness must violate a + 4 < len");
    }

    #[test]
    fn octagon_extract_counterexample_not_pow2_and_guided_model() {
        let mut oct = OctagonDomain::new_non_negative();
        let len = OctVar::SliceLen(0);
        let r = OctVar::Reg(2);
        oct.assert_eq(r, len, 0);
        oct.assert_lower_bound(r, 1);

        let w = oct
            .counterexample_not_pow2(OctTerm::Var(len))
            .expect("must find non-pow2 counterexample");
        assert!(oct.check_model(&w.assignments));
        assert_eq!(w.assignments[&len], 3);
        assert_eq!(w.assignments[&r], 3);

        // When lower bound is 4, `3` is infeasible so witness picks `5`
        oct.assert_lower_bound(r, 4);
        let w2 = oct
            .counterexample_not_pow2(OctTerm::Var(len))
            .expect("must find non-pow2 >= 4");
        assert!(oct.check_model(&w2.assignments));
        assert_eq!(w2.assignments[&len], 5);

        // Same-variable refutation `x < x` still includes `x` in witness
        let empty = OctagonDomain::new_non_negative();
        let x = OctVar::Reg(7);
        let wx = empty
            .extract_counterexample(OctTerm::Var(x), OctTerm::Var(x), -1, "%7 < %7")
            .expect("x < x must refute");
        assert!(wx.assignments.contains_key(&x));
        let smap = wx.to_string_map();
        assert_eq!(smap.get("%7"), Some(&0));
    }

    #[test]
    fn octagon_integer_tightening_detects_real_sat_int_unsat() {
        // x + y <= 1, -x - y <= -1 (x + y == 1), x == y  =>  2x == 1 (UNSAT over Z!)
        let mut oct = OctagonDomain::new();
        let x = OctVar::Reg(0);
        let y = OctVar::Reg(1);
        oct.assert_sum_le(x, y, 1);
        oct.assert_sum_ge(x, y, 1);
        oct.assert_eq(x, y, 0);
        assert!(oct.is_unsat());
    }

    #[test]
    fn octagon_self_assign_join_and_widen() {
        let mut oct = OctagonDomain::new_non_negative();
        let i = OctVar::Reg(0);
        let n = OctVar::Reg(1);
        oct.assert_const_range(i, 1, 1);
        oct.assert_lower_bound(n, 2);

        let mut step = oct.clone();
        step.assert_le(i, n, -2); // i + 1 < n
        step.assign_linear(i, i, 1); // i := i + 1
        assert!(step.prove_le(i, n, -1)); // i < n
        assert!(step.prove_ge_const(i, 2));

        let joined = oct.join(&step);
        assert!(joined.prove_ge_const(i, 1));
        assert!(joined.prove_le(i, n, -1));

        let widened = oct.widen(&joined);
        assert!(widened.prove_ge_const(i, 1));
        assert!(widened.prove_le(i, n, -1));
    }
}
