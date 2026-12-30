//! Compile-Time Type Checker, Linear Capability Alias Verifier, and Symbolic Bounds Prover.
//!
//! In Noesis `!N2`, there is NO `unsafe` keyword and ZERO runtime bounds checks on `ld`/`st`.
//! Every memory access must be mathematically discharged at compile time via:
//! - Transitive inequality chains (`0 <= idx < end <= min(...) <= len(%slice)`)
//! - Entry/branch guards (`guard <= %n %len`, `if_cond %lt_bool`, `while_lt %a %b`)
//! - 2D overflow-checked affine indexing (`r * C + c < R * C <= len(%slice)`)
//! - Inductive monotonic loop invariants & divide-and-conquer midpoint bounds
//!   (`lo < hi <= len` => `lo + ((hi - lo) >> 1) < hi <= len`, proving binary search 0-BC!)

use std::collections::{HashMap, HashSet, VecDeque};

use crate::ir::ReflexCell;
use crate::sys::ast::{
    is_valid_ident, BinAluOp, CmpOp, Function, Operand, Param, ReduceKind, Rhs, ScalarType,
    SchemaDef, Stmt, SysModule, SysType, UnaryAluOp,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofError {
    pub func: String,
    pub message: String,
}

impl std::fmt::Display for ProofError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "noesis safety/proof error in `fn {}`: {}",
            self.func, self.message
        )
    }
}

impl std::error::Error for ProofError {}

/// Formal verification summary produced for a single `!N2` function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnProofSummary {
    pub name: String,
    pub ssa_regs: usize,
    pub proven_loads: usize,
    pub proven_stores: usize,
    pub proven_q8_loads: usize,
    pub entry_guards: usize,
    pub simd_loops: usize,
    pub noalias_mut_slices: usize,
    pub arena_allocs: usize,
    pub slice_splits: usize,
    pub soa_projections: usize,
}

/// Module-wide formal proof certificate produced by `verify_sys_module`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofCertificate {
    pub functions: Vec<FnProofSummary>,
}

impl ProofCertificate {
    pub fn total_eliminated_bounds_checks(&self) -> usize {
        self.functions
            .iter()
            .map(|f| f.proven_loads + f.proven_stores + f.proven_q8_loads)
            .sum()
    }
}

pub fn verify_sys_module(module: &SysModule) -> Result<ProofCertificate, ProofError> {
    let mut schemas: HashMap<&str, &SchemaDef> = HashMap::new();
    for s in &module.schemas {
        if !is_valid_ident(&s.name) {
            return Err(ProofError {
                func: format!("schema {}", s.name),
                message: format!("invalid schema identifier `{}`", s.name),
            });
        }
        if schemas.contains_key(s.name.as_str()) {
            return Err(ProofError {
                func: format!("schema {}", s.name),
                message: format!("duplicate schema definition `{}`", s.name),
            });
        }
        if s.fields.is_empty() {
            return Err(ProofError {
                func: format!("schema {}", s.name),
                message: format!("schema `{}` must declare at least one field", s.name),
            });
        }
        let mut seen_fields = HashSet::new();
        for fld in &s.fields {
            if !is_valid_ident(&fld.name) {
                return Err(ProofError {
                    func: format!("schema {}", s.name),
                    message: format!("invalid field identifier `{}`", fld.name),
                });
            }
            if !seen_fields.insert(fld.name.as_str()) {
                return Err(ProofError {
                    func: format!("schema {}", s.name),
                    message: format!("duplicate field `{}` in schema `{}`", fld.name, s.name),
                });
            }
        }
        schemas.insert(s.name.as_str(), s);
    }

    let mut fn_sigs: HashMap<&str, (&[Param], &SysType)> = HashMap::new();
    for f in &module.functions {
        if fn_sigs.contains_key(f.name.as_str()) {
            return Err(ProofError {
                func: f.name.clone(),
                message: format!("duplicate function definition `{}`", f.name),
            });
        }
        for p in &f.params {
            match &p.ty {
                SysType::SoaRo(sname) | SysType::SoaMut(sname) => {
                    if !schemas.contains_key(sname.as_str()) {
                        return Err(ProofError {
                            func: f.name.clone(),
                            message: format!(
                                "undefined schema `{sname}` in parameter `%{}` (`{}`)",
                                p.reg,
                                p.ty.display_name()
                            ),
                        });
                    }
                }
                SysType::Void => {
                    return Err(ProofError {
                        func: f.name.clone(),
                        message: format!("parameter `%{}` cannot have type `void`", p.reg),
                    });
                }
                _ => {}
            }
        }
        if !matches!(
            f.ret_type,
            SysType::Void | SysType::Scalar(_) | SysType::Res(_, _)
        ) {
            return Err(ProofError {
                func: f.name.clone(),
                message: format!(
                    "returning slice/soa/arena type `{}` is forbidden (mutate caller `mut<T>`, `soa_mut<S>`, or `arena` instead)",
                    f.ret_type.display_name()
                ),
            });
        }
        fn_sigs.insert(f.name.as_str(), (&f.params, &f.ret_type));
    }

    let mut summaries = Vec::with_capacity(module.functions.len());
    for f in &module.functions {
        summaries.push(verify_function(f, &module.cells, &schemas, &fn_sigs)?);
    }

    Ok(ProofCertificate {
        functions: summaries,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Atom {
    Reg(u32),
    Const(u64),
    SliceLen(u32),
}

impl Atom {
    fn mentions_reg(self, r: u32) -> bool {
        matches!(self, Self::Reg(x) if x == r)
    }

    fn mentions_any(self, regs: &HashSet<u32>) -> bool {
        matches!(self, Self::Reg(x) if regs.contains(&x))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpFact {
    Lt(Atom, Atom),
    Le(Atom, Atom),
    Eq(Atom, Atom),
    Ne(Atom, Atom),
}

impl CmpFact {
    fn mentions_reg(self, r: u32) -> bool {
        match self {
            Self::Lt(a, b) | Self::Le(a, b) | Self::Eq(a, b) | Self::Ne(a, b) => {
                a.mentions_reg(r) || b.mentions_reg(r)
            }
        }
    }

    fn negate(self) -> Self {
        match self {
            Self::Lt(a, b) => Self::Le(b, a),
            Self::Le(a, b) => Self::Lt(b, a),
            Self::Eq(a, b) => Self::Ne(a, b),
            Self::Ne(a, b) => Self::Eq(a, b),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PairFact {
    lhs: Atom,
    rhs: Atom,
}

impl PairFact {
    fn mentions_reg(self, r: u32) -> bool {
        self.lhs.mentions_reg(r) || self.rhs.mentions_reg(r)
    }
}

#[derive(Debug, Clone, Default)]
struct ProofFacts {
    le_edges: Vec<(Atom, Atom)>,
    lt_edges: Vec<(Atom, Atom)>,
    bool_facts: HashMap<u32, CmpFact>,
    checked_muls: HashMap<u32, PairFact>,
    muls: HashMap<u32, PairFact>,
    adds: HashMap<u32, PairFact>,
    subs: HashMap<u32, PairFact>,
    /// Maps `%half_reg -> %diff_reg` when `%half = %diff >> k` (`k >= 1`) or `%diff / c` (`c >= 2`).
    halves: HashMap<u32, u32>,
    /// Atoms proven to be power-of-two (`x >= 1 && (x & (x - 1)) == 0`).
    pow2_atoms: HashSet<Atom>,
    /// Maps `%dst -> (base, k)` when `%dst = add base k` (`k >= 0`, including `const` copies with `k == 0`).
    direct_add_const: HashMap<u32, (Atom, u64)>,
    /// Maps `%limit -> (x, c)` when `%limit = sub x c` with `c >= 1` and `c <= x` (underflow-free).
    safe_sub_consts: HashMap<u32, (Atom, u64)>,
    /// `(base, k, upper)` recording `base + k <= upper` (`k >= 1`) from guarded comparisons.
    offset_le: Vec<(Atom, u64, Atom)>,
    /// `(base, k, upper)` recording `base + k < upper` (`k >= 1`) from guarded comparisons.
    offset_lt: Vec<(Atom, u64, Atom)>,
}

impl ProofFacts {
    fn add_le(&mut self, a: Atom, b: Atom) {
        if a != b && !self.le_edges.contains(&(a, b)) {
            self.le_edges.push((a, b));
        }
    }

    fn add_lt(&mut self, a: Atom, b: Atom) {
        if !self.lt_edges.contains(&(a, b)) {
            self.lt_edges.push((a, b));
        }
    }

    fn add_eq(&mut self, a: Atom, b: Atom) {
        self.add_le(a, b);
        self.add_le(b, a);
    }

    fn has_const_add_offset(&self, a: Atom) -> bool {
        self.decompose_add_const(a).iter().any(|&(_, k)| k >= 1)
    }

    /// Guarded `a <= b` (from `guard <=` or `if_cond` branch): also propagates Lookahead Offset
    /// facts when `a` decomposes to `base + k` (`k >= 1`) and `b` is not itself an `add_const`.
    fn add_le_guarded(&mut self, a: Atom, b: Atom) {
        self.add_le(a, b);
        if self.has_const_add_offset(b) {
            return;
        }
        for (base, k) in self.decompose_add_const(a) {
            if k >= 1 {
                self.add_lt(base, b);
                if !self.offset_le.contains(&(base, k, b)) {
                    self.offset_le.push((base, k, b));
                }
            }
        }
    }

    /// Guarded `a < b` (from `if_cond` or `while_lt`): also propagates Lookahead Offset facts
    /// when `a` decomposes to `base + k` (`k >= 1`) and `b` is not itself an `add_const`.
    fn add_lt_guarded(&mut self, a: Atom, b: Atom) {
        self.add_lt(a, b);
        if self.has_const_add_offset(b) {
            return;
        }
        for (base, k) in self.decompose_add_const(a) {
            if k >= 1 {
                self.add_lt(base, b);
                if !self.offset_lt.contains(&(base, k, b)) {
                    self.offset_lt.push((base, k, b));
                }
            }
        }
    }

    fn apply_cmp_fact(&mut self, fact: CmpFact) {
        match fact {
            CmpFact::Lt(a, b) => {
                if !self.has_const_add_offset(b) {
                    self.add_lt_guarded(a, b);
                }
            }
            CmpFact::Le(a, b) => {
                if !self.has_const_add_offset(b) {
                    self.add_le_guarded(a, b);
                }
            }
            CmpFact::Eq(a, b) => self.add_eq(a, b),
            CmpFact::Ne(a, b) => {
                if a == Atom::Const(0) {
                    self.add_lt(Atom::Const(0), b);
                } else if b == Atom::Const(0) {
                    self.add_lt(Atom::Const(0), a);
                }
            }
        }
    }

    fn decompose_add_const(&self, a: Atom) -> Vec<(Atom, u64)> {
        let mut out = vec![(a, 0)];
        let mut curr = a;
        let mut acc = 0u64;
        for _ in 0..16 {
            let Atom::Reg(r) = curr else {
                break;
            };
            let Some(&(parent, k)) = self.direct_add_const.get(&r) else {
                break;
            };
            let Some(next_acc) = acc.checked_add(k) else {
                break;
            };
            acc = next_acc;
            curr = parent;
            out.push((curr, acc));
        }
        out
    }

    fn is_pow2(&self, a: Atom) -> bool {
        if let Atom::Const(c) = a {
            return c >= 1 && (c & (c - 1)) == 0;
        }
        if self.pow2_atoms.contains(&a) {
            return true;
        }
        for &p in &self.pow2_atoms {
            if self.graph_prove_le(a, p) && self.graph_prove_le(p, a) {
                return true;
            }
        }
        false
    }

    /// Flow-sensitive invalidation whenever a mutable `var` register is reassigned.
    fn kill_reg(&mut self, r: u32) {
        self.le_edges
            .retain(|&(u, v)| !u.mentions_reg(r) && !v.mentions_reg(r));
        self.lt_edges
            .retain(|&(u, v)| !u.mentions_reg(r) && !v.mentions_reg(r));
        self.bool_facts.retain(|&k, f| k != r && !f.mentions_reg(r));
        self.checked_muls
            .retain(|&k, f| k != r && !f.mentions_reg(r));
        self.muls.retain(|&k, f| k != r && !f.mentions_reg(r));
        self.adds.retain(|&k, f| k != r && !f.mentions_reg(r));
        self.subs.retain(|&k, f| k != r && !f.mentions_reg(r));
        self.halves.retain(|&k, v| k != r && *v != r);
        self.pow2_atoms.retain(|a| !a.mentions_reg(r));
        self.direct_add_const
            .retain(|&k, (base, _)| k != r && !base.mentions_reg(r));
        self.safe_sub_consts
            .retain(|&k, (base, _)| k != r && !base.mentions_reg(r));
        self.offset_le
            .retain(|&(b, _, u)| !b.mentions_reg(r) && !u.mentions_reg(r));
        self.offset_lt
            .retain(|&(b, _, u)| !b.mentions_reg(r) && !u.mentions_reg(r));
    }

    fn kill_all(&mut self, regs: &HashSet<u32>) {
        for &r in regs {
            self.kill_reg(r);
        }
    }

    /// Collects all atoms `u` in the current graph for intersection queries (`sel`, `if_cond`, loops).
    fn all_atoms(&self) -> Vec<Atom> {
        let mut atoms = Vec::new();
        let mut push_unique = |a: Atom| {
            if !atoms.contains(&a) {
                atoms.push(a);
            }
        };
        for &(u, v) in self.le_edges.iter().chain(self.lt_edges.iter()) {
            push_unique(u);
            push_unique(v);
        }
        for &(b, _, u) in self.offset_le.iter().chain(self.offset_lt.iter()) {
            push_unique(b);
            push_unique(u);
        }
        for (&r, &(x, _)) in &self.safe_sub_consts {
            push_unique(Atom::Reg(r));
            push_unique(x);
        }
        for &p in &self.pow2_atoms {
            push_unique(p);
        }
        atoms
    }

    /// Layer 1 (pure inequality graph BFS): proves `start <= target` using only `le_edges`,
    /// `lt_edges`, unsigned non-negativity (`0 <= a`), and integer discreteness (`c - 1 < target`).
    fn graph_prove_le(&self, start: Atom, target: Atom) -> bool {
        if start == target || start == Atom::Const(0) {
            return true;
        }
        if let (Atom::Const(a), Atom::Const(b)) = (start, target) {
            if a <= b {
                return true;
            }
        }
        if let Atom::Const(c) = start {
            if c >= 1 && self.graph_prove_lt(Atom::Const(c - 1), target) {
                return true;
            }
        }
        for node in self.reachable_le(start) {
            if node == target {
                return true;
            }
            if let (Atom::Const(a), Atom::Const(b)) = (node, target) {
                if a <= b {
                    return true;
                }
            }
        }
        false
    }

    /// Layer 1 (pure inequality graph BFS): proves `start < upper` using only `le_edges`,
    /// `lt_edges`, and unsigned non-negativity (`0 <= u < v => 0 < v`).
    fn graph_prove_lt(&self, start: Atom, upper: Atom) -> bool {
        if let (Atom::Const(a), Atom::Const(b)) = (start, upper) {
            if a < b {
                return true;
            }
        }

        let mut visited: HashSet<(Atom, bool)> = HashSet::new();
        let mut q: VecDeque<(Atom, bool)> = VecDeque::new();
        visited.insert((start, false));
        q.push_back((start, false));

        let mut known_consts: Vec<u64> = Vec::new();
        for &(u, v) in self.le_edges.iter().chain(self.lt_edges.iter()) {
            if let Atom::Const(c) = u {
                known_consts.push(c);
            }
            if let Atom::Const(c) = v {
                known_consts.push(c);
            }
        }
        if let Atom::Const(c) = upper {
            known_consts.push(c);
        }
        known_consts.sort_unstable();
        known_consts.dedup();

        while let Some((curr, strict)) = q.pop_front() {
            if strict && curr == upper {
                return true;
            }

            for &(u, v) in &self.le_edges {
                if u == curr && visited.insert((v, strict)) {
                    q.push_back((v, strict));
                }
            }
            for &(u, v) in &self.lt_edges {
                if u == curr && visited.insert((v, true)) {
                    q.push_back((v, true));
                }
            }
            // Unsigned non-negativity tautology: `0 <= u` for every `usize` atom `u`,
            // so any strict edge `u < v` implies `0 < v`!
            if curr == Atom::Const(0) {
                for &(_, v) in &self.lt_edges {
                    if visited.insert((v, true)) {
                        q.push_back((v, true));
                    }
                }
            }
            if let Atom::Const(c1) = curr {
                for &c2 in &known_consts {
                    if c1 < c2 && visited.insert((Atom::Const(c2), true)) {
                        q.push_back((Atom::Const(c2), true));
                    } else if c1 == c2 && visited.insert((Atom::Const(c2), strict)) {
                        q.push_back((Atom::Const(c2), strict));
                    }
                }
            }
        }

        false
    }

    /// Layer 2: proves `start <= target` combining graph BFS with constant-offset affine facts.
    fn prove_le(&self, start: Atom, target: Atom) -> bool {
        if self.graph_prove_le(start, target) {
            return true;
        }
        for (base, c) in self.decompose_add_const(start) {
            if c == 1 && self.graph_prove_lt(base, target) {
                return true;
            }
            if c >= 1 {
                for &(b, k, u) in &self.offset_le {
                    if c <= k && self.graph_prove_le(base, b) && self.graph_prove_le(u, target) {
                        return true;
                    }
                }
                for &(b, k, u) in &self.offset_lt {
                    if c <= k.saturating_add(1)
                        && self.graph_prove_le(base, b)
                        && self.graph_prove_le(u, target)
                    {
                        return true;
                    }
                }
                for (&limit_reg, &(x, k)) in &self.safe_sub_consts {
                    if !self.graph_prove_le(x, target) {
                        continue;
                    }
                    if c <= k && self.graph_prove_le(base, Atom::Reg(limit_reg)) {
                        return true;
                    }
                    if c <= k.saturating_add(1) && self.graph_prove_lt(base, Atom::Reg(limit_reg)) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Layer 2: proves `start < upper` combining graph BFS, 2D affine proofs, lookahead offset
    /// bounds, and underflow-free subtraction limits (`i < len - K => i + c < len`).
    fn prove_lt(&self, start: Atom, upper: Atom) -> bool {
        if self.graph_prove_lt(start, upper) {
            return true;
        }

        if let Atom::Reg(idx_reg) = start {
            if let Some(&add_fact) = self.adds.get(&idx_reg) {
                if self.prove_affine_2d(add_fact.lhs, add_fact.rhs, upper)
                    || self.prove_affine_2d(add_fact.rhs, add_fact.lhs, upper)
                {
                    return true;
                }
            }
        }

        for (base, c) in self.decompose_add_const(start) {
            for &(b, k, u) in &self.offset_le {
                if c < k && self.graph_prove_le(base, b) && self.graph_prove_le(u, upper) {
                    return true;
                }
            }
            for &(b, k, u) in &self.offset_lt {
                if c <= k && self.graph_prove_le(base, b) && self.graph_prove_le(u, upper) {
                    return true;
                }
            }
            for (&limit_reg, &(x, k)) in &self.safe_sub_consts {
                if !self.graph_prove_le(x, upper) {
                    continue;
                }
                if c <= k && self.graph_prove_lt(base, Atom::Reg(limit_reg)) {
                    return true;
                }
                if c < k && self.graph_prove_le(base, Atom::Reg(limit_reg)) {
                    return true;
                }
            }
        }

        false
    }

    fn prove_affine_2d(&self, mul_term: Atom, col_term: Atom, upper: Atom) -> bool {
        let Atom::Reg(mul_reg) = mul_term else {
            return false;
        };
        let Some(&mul_fact) = self.muls.get(&mul_reg) else {
            return false;
        };

        for (row_atom, stride_atom) in [(mul_fact.lhs, mul_fact.rhs), (mul_fact.rhs, mul_fact.lhs)]
        {
            if !self.graph_prove_lt(col_term, stride_atom) {
                continue;
            }
            for (&prod_reg, cm) in &self.checked_muls {
                if !self.graph_prove_le(Atom::Reg(prod_reg), upper) {
                    continue;
                }
                if self.graph_prove_le(stride_atom, cm.rhs) && self.graph_prove_lt(row_atom, cm.lhs)
                {
                    return true;
                }
                if self.graph_prove_le(stride_atom, cm.lhs) && self.graph_prove_lt(row_atom, cm.rhs)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Divide-and-Conquer Midpoint Theorem:
    /// If `lo < hi` and `half = (hi - lo) >> k` (`k >= 1`) or `(hi - lo) / c` (`c >= 2`),
    /// then `mid = lo + half` strictly satisfies `mid < hi` (and `mid + 1 <= hi`!).
    fn try_record_midpoint(&mut self, mid_reg: u32, a: Atom, b: Atom) {
        for (base_atom, half_atom) in [(a, b), (b, a)] {
            let Atom::Reg(half_reg) = half_atom else {
                continue;
            };
            let Some(&diff_reg) = self.halves.get(&half_reg) else {
                continue;
            };
            let Some(&sub_fact) = self.subs.get(&diff_reg) else {
                continue;
            };
            // `sub_fact` is `hi - lo` where `sub_fact.rhs == base_atom` (`lo`)
            if sub_fact.rhs == base_atom && self.prove_lt(base_atom, sub_fact.lhs) {
                self.add_lt(Atom::Reg(mid_reg), sub_fact.lhs);
                self.add_le(base_atom, Atom::Reg(mid_reg));
            }
        }
    }

    fn reachable_le(&self, start: Atom) -> Vec<Atom> {
        let mut seen = Vec::new();
        let mut q = VecDeque::new();
        seen.push(start);
        q.push_back(start);
        while let Some(curr) = q.pop_front() {
            for &(u, v) in &self.le_edges {
                if u == curr && !seen.contains(&v) {
                    seen.push(v);
                    q.push_back(v);
                }
            }
            for &(u, v) in &self.lt_edges {
                if u == curr && !seen.contains(&v) {
                    seen.push(v);
                    q.push_back(v);
                }
            }
        }
        seen
    }
}

fn collect_mutated_regs(stmts: &[Stmt], out: &mut HashSet<u32>) {
    for s in stmts {
        match s {
            Stmt::Set { reg, .. } => {
                out.insert(*reg);
            }
            Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
                collect_mutated_regs(body, out);
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_mutated_regs(then_body, out);
                collect_mutated_regs(else_body, out);
            }
            _ => {}
        }
    }
}

struct SpanConservation {
    cursor_mid_pairs: Vec<(u32, u32)>,
    uppers: Vec<Atom>,
}

fn contains_loop_control(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Break | Stmt::Continue => true,
        Stmt::If {
            then_body,
            else_body,
            ..
        } => contains_loop_control(then_body) || contains_loop_control(else_body),
        _ => false,
    })
}

/// Verifies the Conservation-of-Span inductive invariant (`base_k + size <= U`, `1 <= size`)
/// for 1 or more lockstep cursors `base_k` sharing `size_reg` inside `while_lt <k>=1 %size_reg`.
fn detect_span_conservation(
    lhs: &Operand,
    rhs: &Operand,
    body: &[Stmt],
    mutated: &HashSet<u32>,
    pre_facts: &ProofFacts,
) -> Option<SpanConservation> {
    if contains_loop_control(body) {
        return None;
    }
    let &Operand::IntLit(k) = lhs else {
        return None;
    };
    if k < 1 {
        return None;
    }
    let &Operand::Reg(size_reg) = rhs else {
        return None;
    };
    if !pre_facts.prove_le(Atom::Const(1), Atom::Reg(size_reg)) {
        return None;
    }

    let uppers: Vec<Atom> = pre_facts
        .all_atoms()
        .into_iter()
        .filter(|u| !u.mentions_any(mutated) && pre_facts.prove_le(Atom::Reg(size_reg), *u))
        .collect();
    if uppers.is_empty() {
        return None;
    }

    let mut half_regs: HashSet<u32> = HashSet::new();
    let mut mid_for_base: HashMap<u32, u32> = HashMap::new();
    let mut next_for_base: HashMap<u32, u32> = HashMap::new();
    let mut next_sizes: HashSet<u32> = HashSet::new();
    let mut set_counts: HashMap<u32, usize> = HashMap::new();
    let mut set_targets: HashMap<u32, u32> = HashMap::new();
    let mut mutated_already: HashSet<u32> = HashSet::new();

    for stmt in body {
        match stmt {
            Stmt::Let { reg, rhs, .. } => match rhs {
                Rhs::BinOp(BinAluOp::Shr, Operand::Reg(sr), Operand::IntLit(sh))
                    if *sr == size_reg
                        && (1..64).contains(sh)
                        && !mutated_already.contains(&size_reg) =>
                {
                    half_regs.insert(*reg);
                }
                Rhs::BinOp(BinAluOp::Add, Operand::Reg(a), Operand::Reg(b)) => {
                    if half_regs.contains(b) && !mutated_already.contains(a) {
                        mid_for_base.insert(*a, *reg);
                    } else if half_regs.contains(a) && !mutated_already.contains(b) {
                        mid_for_base.insert(*b, *reg);
                    }
                }
                Rhs::Select(_, Operand::Reg(t), Operand::Reg(f)) => {
                    for (&base_r, &mid_r) in &mid_for_base {
                        if (*t == mid_r || *t == base_r) && (*f == mid_r || *f == base_r) {
                            next_for_base.insert(base_r, *reg);
                        }
                    }
                }
                Rhs::BinOp(BinAluOp::Sub, Operand::Reg(sr), Operand::Reg(hr))
                    if *sr == size_reg
                        && half_regs.contains(hr)
                        && !mutated_already.contains(&size_reg) =>
                {
                    next_sizes.insert(*reg);
                }
                Rhs::Load {
                    index: Operand::Reg(ir),
                    ..
                } if mutated_already.contains(ir) => {
                    return None;
                }
                _ => {}
            },
            Stmt::Set {
                reg,
                value: Operand::Reg(vr),
            } => {
                *set_counts.entry(*reg).or_insert(0) += 1;
                set_targets.insert(*reg, *vr);
                mutated_already.insert(*reg);
            }
            Stmt::Set { reg, .. } => {
                *set_counts.entry(*reg).or_insert(0) += 1;
                mutated_already.insert(*reg);
            }
            Stmt::ForRange { body: sub, .. } | Stmt::WhileLt { body: sub, .. } => {
                let mut inner_m = HashSet::new();
                collect_mutated_regs(sub, &mut inner_m);
                if inner_m.contains(&size_reg) {
                    return None;
                }
                for m in inner_m {
                    *set_counts.entry(m).or_insert(0) += 2;
                }
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                let mut inner_m = HashSet::new();
                collect_mutated_regs(then_body, &mut inner_m);
                collect_mutated_regs(else_body, &mut inner_m);
                if inner_m.contains(&size_reg) {
                    return None;
                }
                for m in inner_m {
                    *set_counts.entry(m).or_insert(0) += 2;
                }
            }
            _ => {}
        }
    }

    if set_counts.get(&size_reg) != Some(&1) {
        return None;
    }
    let ns_reg = *set_targets.get(&size_reg)?;
    if !next_sizes.contains(&ns_reg) {
        return None;
    }

    let mut proven_pairs = Vec::new();
    for &m in mutated {
        if m == size_reg {
            continue;
        }
        if set_counts.get(&m) == Some(&1) && pre_facts.prove_le(Atom::Reg(m), Atom::Const(0)) {
            if let (Some(&mid_r), Some(&nb_r), Some(&actual_target)) = (
                mid_for_base.get(&m),
                next_for_base.get(&m),
                set_targets.get(&m),
            ) {
                if nb_r == actual_target {
                    proven_pairs.push((m, mid_r));
                }
            }
        }
    }

    if proven_pairs.is_empty() {
        None
    } else {
        Some(SpanConservation {
            cursor_mid_pairs: proven_pairs,
            uppers,
        })
    }
}

fn max_sets_on_path(stmts: &[Stmt], reg: u32) -> usize {
    let mut count = 0usize;
    for s in stmts {
        match s {
            Stmt::Set { reg: r, .. } if *r == reg => count = count.saturating_add(1),
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                let t = max_sets_on_path(then_body, reg);
                let e = max_sets_on_path(else_body, reg);
                count = count.saturating_add(t.max(e));
            }
            Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
                let mut m = HashSet::new();
                collect_mutated_regs(body, &mut m);
                if m.contains(&reg) {
                    return usize::MAX;
                }
            }
            _ => {}
        }
    }
    count
}

fn check_lagging_body(
    stmts: &[Stmt],
    w: u32,
    le_j: &mut HashSet<u32>,
    le_j1: &mut HashSet<u32>,
    w_mutated: &mut bool,
) -> bool {
    for s in stmts {
        match s {
            Stmt::Let {
                reg,
                ty: SysType::Scalar(ScalarType::Usize),
                rhs,
            } => match rhs {
                Rhs::Const(Operand::Reg(r)) => {
                    if le_j.contains(r) {
                        le_j.insert(*reg);
                        le_j1.insert(*reg);
                    } else if le_j1.contains(r) {
                        le_j1.insert(*reg);
                    }
                }
                Rhs::BinOp(BinAluOp::Add, a, b) => {
                    let base = match (a, b) {
                        (Operand::Reg(r), Operand::IntLit(1))
                        | (Operand::IntLit(1), Operand::Reg(r)) => Some(*r),
                        _ => None,
                    };
                    if let Some(r) = base {
                        if le_j.contains(&r) && (r != w || !*w_mutated) {
                            le_j1.insert(*reg);
                        }
                    }
                }
                Rhs::BinOp(BinAluOp::Min, a, b) => {
                    let a_le_j = matches!(a, Operand::Reg(r) if le_j.contains(r));
                    let b_le_j = matches!(b, Operand::Reg(r) if le_j.contains(r));
                    let a_le_j1 = matches!(a, Operand::Reg(r) if le_j1.contains(r));
                    let b_le_j1 = matches!(b, Operand::Reg(r) if le_j1.contains(r));
                    if a_le_j || b_le_j {
                        le_j.insert(*reg);
                        le_j1.insert(*reg);
                    } else if a_le_j1 || b_le_j1 {
                        le_j1.insert(*reg);
                    }
                }
                Rhs::Select(_, a, b) => {
                    let a_le_j = matches!(a, Operand::Reg(r) if le_j.contains(r));
                    let b_le_j = matches!(b, Operand::Reg(r) if le_j.contains(r));
                    let a_le_j1 = matches!(a, Operand::Reg(r) if le_j1.contains(r));
                    let b_le_j1 = matches!(b, Operand::Reg(r) if le_j1.contains(r));
                    if a_le_j && b_le_j {
                        le_j.insert(*reg);
                        le_j1.insert(*reg);
                    } else if a_le_j1 && b_le_j1 {
                        le_j1.insert(*reg);
                    }
                }
                _ => {}
            },
            Stmt::Set { reg, value } => {
                if *reg == w {
                    let ok = matches!(value, Operand::Reg(v) if le_j1.contains(v));
                    if !ok {
                        return false;
                    }
                    *w_mutated = true;
                    le_j.remove(&w);
                } else {
                    le_j.remove(reg);
                    le_j1.remove(reg);
                }
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                let mut t_j = le_j.clone();
                let mut t_j1 = le_j1.clone();
                let mut t_mut = *w_mutated;
                if !check_lagging_body(then_body, w, &mut t_j, &mut t_j1, &mut t_mut) {
                    return false;
                }
                let mut e_j = le_j.clone();
                let mut e_j1 = le_j1.clone();
                let mut e_mut = *w_mutated;
                if !check_lagging_body(else_body, w, &mut e_j, &mut e_j1, &mut e_mut) {
                    return false;
                }
                if t_mut || e_mut {
                    *w_mutated = true;
                    le_j.remove(&w);
                }
                let mut branch_m = HashSet::new();
                collect_mutated_regs(then_body, &mut branch_m);
                collect_mutated_regs(else_body, &mut branch_m);
                for m in branch_m {
                    if m != w {
                        le_j.remove(&m);
                        le_j1.remove(&m);
                    }
                }
            }
            Stmt::ForRange { body: sub, .. } | Stmt::WhileLt { body: sub, .. } => {
                let mut inner_m = HashSet::new();
                collect_mutated_regs(sub, &mut inner_m);
                for m in inner_m {
                    le_j.remove(&m);
                    le_j1.remove(&m);
                }
            }
            _ => {}
        }
    }
    true
}

/// Detects mutable `usize` lagging cursors `w` in `for_range %idx_reg start end` that satisfy
/// `w <= start` before the loop and advance by at most `+1` per iteration (e.g., Lomuto
/// Quicksort partition, stream compaction, JSON unescaping), proving `w <= idx_reg` at loop head!
fn detect_lagging_cursors(
    idx_reg: u32,
    start_atom: Atom,
    body: &[Stmt],
    mutated: &HashSet<u32>,
    reg_types: &HashMap<u32, SysType>,
    pre_facts: &ProofFacts,
) -> Vec<u32> {
    let mut found = Vec::new();
    for &w in mutated {
        if reg_types.get(&w) != Some(&SysType::Scalar(ScalarType::Usize)) {
            continue;
        }
        if !pre_facts.prove_le(Atom::Reg(w), start_atom) {
            continue;
        }
        if max_sets_on_path(body, w) > 1 {
            continue;
        }
        let mut le_j: HashSet<u32> = [w, idx_reg].into_iter().collect();
        let mut le_j1: HashSet<u32> = [w, idx_reg].into_iter().collect();
        let mut w_mutated = false;
        if check_lagging_body(body, w, &mut le_j, &mut le_j1, &mut w_mutated) {
            found.push(w);
        }
    }
    found
}

#[derive(Clone, Default)]
struct LoopCandidates {
    le: HashMap<u32, Vec<Atom>>,
    lt: HashMap<u32, Vec<Atom>>,
    ge: HashMap<u32, Vec<Atom>>,
}

impl LoopCandidates {
    fn is_empty(&self) -> bool {
        self.le.is_empty() && self.lt.is_empty() && self.ge.is_empty()
    }

    fn seed(&self, facts: &mut ProofFacts) {
        for (&m, uppers) in &self.le {
            for &u in uppers {
                facts.add_le(Atom::Reg(m), u);
            }
        }
        for (&m, uppers) in &self.lt {
            for &u in uppers {
                facts.add_lt(Atom::Reg(m), u);
            }
        }
        for (&m, lowers) in &self.ge {
            for &l in lowers {
                facts.add_le(l, Atom::Reg(m));
            }
        }
    }

    fn prune(&mut self, check: &InvariantCheck) -> bool {
        let mut changed = false;
        for (&m, uppers) in self.le.iter_mut() {
            let before = uppers.len();
            uppers.retain(|&u| !check.failed_le.contains(&(m, u)));
            if uppers.len() != before {
                changed = true;
            }
        }
        self.le.retain(|_, v| !v.is_empty());

        for (&m, uppers) in self.lt.iter_mut() {
            let before = uppers.len();
            uppers.retain(|&u| !check.failed_lt.contains(&(m, u)));
            if uppers.len() != before {
                changed = true;
            }
        }
        self.lt.retain(|_, v| !v.is_empty());

        for (&m, lowers) in self.ge.iter_mut() {
            let before = lowers.len();
            lowers.retain(|&l| !check.failed_ge.contains(&(m, l)));
            if lowers.len() != before {
                changed = true;
            }
        }
        self.ge.retain(|_, v| !v.is_empty());
        changed
    }
}

#[derive(Clone, Default)]
struct InvariantCheck {
    cand_le: HashMap<u32, Vec<Atom>>,
    cand_lt: HashMap<u32, Vec<Atom>>,
    cand_ge: HashMap<u32, Vec<Atom>>,
    failed_le: HashSet<(u32, Atom)>,
    failed_lt: HashSet<(u32, Atom)>,
    failed_ge: HashSet<(u32, Atom)>,
}

impl InvariantCheck {
    fn new(cands: &LoopCandidates) -> Self {
        Self {
            cand_le: cands.le.clone(),
            cand_lt: cands.lt.clone(),
            cand_ge: cands.ge.clone(),
            failed_le: HashSet::new(),
            failed_lt: HashSet::new(),
            failed_ge: HashSet::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BlockFlow {
    always_returns: bool,
    always_exits: bool,
}

#[derive(Clone)]
struct FnVerifier<'a> {
    func_name: &'a str,
    ret_type: &'a SysType,
    cells: &'a [ReflexCell],
    schemas: &'a HashMap<&'a str, &'a SchemaDef>,
    fn_sigs: &'a HashMap<&'a str, (&'a [Param], &'a SysType)>,
    reg_types: HashMap<u32, SysType>,
    ever_defined_regs: HashSet<u32>,
    mutable_vars: HashSet<u32>,
    consumed_slices: HashSet<u32>,
    /// Active `(table_reg, field_name)` read-only column projections in the current lexical scope.
    soa_col_ro_borrows: HashSet<(u32, String)>,
    /// Active `(table_reg, field_name)` exclusive mutable column projections in the current lexical scope.
    soa_col_mut_borrows: HashSet<(u32, String)>,
    /// Maps projected slice registers (and their `split_mut` children) to their origin `(table_reg, field_name)`.
    slice_origin: HashMap<u32, (u32, String)>,
    scope_slice_stack: Vec<Vec<u32>>,
    loop_depth: usize,
    in_reduce: bool,
    summary: FnProofSummary,
    /// True during inductive loop fixed-point probing (defers `ld`/`st` errors until final pass).
    dry_run: bool,
    /// Active inductive invariant checks verified on every `set %r = val`.
    inv_checks: Vec<InvariantCheck>,
}

fn verify_function<'a>(
    func: &'a Function,
    cells: &'a [ReflexCell],
    schemas: &'a HashMap<&'a str, &'a SchemaDef>,
    fn_sigs: &'a HashMap<&'a str, (&'a [Param], &'a SysType)>,
) -> Result<FnProofSummary, ProofError> {
    let mut reg_types = HashMap::new();
    let mut ever_defined_regs = HashSet::new();
    let mut noalias_mut_slices = 0usize;

    for p in &func.params {
        if reg_types.insert(p.reg, p.ty.clone()).is_some() {
            return Err(ProofError {
                func: func.name.clone(),
                message: format!("duplicate parameter register `%{}`", p.reg),
            });
        }
        ever_defined_regs.insert(p.reg);
        if matches!(p.ty, SysType::MutSlice(_)) {
            noalias_mut_slices += 1;
        }
    }

    let mut verifier = FnVerifier {
        func_name: &func.name,
        ret_type: &func.ret_type,
        cells,
        schemas,
        fn_sigs,
        reg_types,
        ever_defined_regs,
        mutable_vars: HashSet::new(),
        consumed_slices: HashSet::new(),
        soa_col_ro_borrows: HashSet::new(),
        soa_col_mut_borrows: HashSet::new(),
        slice_origin: HashMap::new(),
        scope_slice_stack: Vec::new(),
        loop_depth: 0,
        in_reduce: false,
        summary: FnProofSummary {
            name: func.name.clone(),
            ssa_regs: func.params.len(),
            proven_loads: 0,
            proven_stores: 0,
            proven_q8_loads: 0,
            entry_guards: 0,
            simd_loops: 0,
            noalias_mut_slices,
            arena_allocs: 0,
            slice_splits: 0,
            soa_projections: 0,
        },
        dry_run: false,
        inv_checks: Vec::new(),
    };

    let mut facts = ProofFacts::default();
    let flow = verifier.verify_stmts(&func.body, &mut facts)?;
    if !matches!(func.ret_type, SysType::Void) && !flow.always_returns {
        return Err(ProofError {
            func: func.name.clone(),
            message: format!(
                "non-void function `{}` (`-> {}`) must end with `ret <val>`",
                func.name,
                func.ret_type.display_name()
            ),
        });
    }

    verifier.summary.ssa_regs = verifier.ever_defined_regs.len();
    Ok(verifier.summary)
}

impl<'a> FnVerifier<'a> {
    fn err(&self, msg: impl Into<String>) -> ProofError {
        ProofError {
            func: self.func_name.to_string(),
            message: msg.into(),
        }
    }

    fn check_slice_live(&self, slice_reg: u32) -> Result<(), ProofError> {
        if self.consumed_slices.contains(&slice_reg) {
            return Err(self.err(format!(
                "LINEAR ALIAS VIOLATION: slice `%{slice_reg}` was already consumed by `split_mut` and cannot be reused"
            )));
        }
        Ok(())
    }

    fn record_scoped_slice(&mut self, reg: u32) {
        if let Some(top) = self.scope_slice_stack.last_mut() {
            top.push(reg);
        }
    }

    fn verify_scoped_block(
        &mut self,
        stmts: &[Stmt],
        facts: &mut ProofFacts,
    ) -> Result<BlockFlow, ProofError> {
        let prev_consumed = self.consumed_slices.clone();
        let prev_col_ro = self.soa_col_ro_borrows.clone();
        let prev_col_mut = self.soa_col_mut_borrows.clone();
        self.scope_slice_stack.push(Vec::new());
        let res = self.verify_stmts(stmts, facts);
        let created_slices = self.scope_slice_stack.pop().unwrap_or_default();
        for sreg in created_slices {
            self.reg_types.remove(&sreg);
            self.slice_origin.remove(&sreg);
        }
        self.consumed_slices = prev_consumed;
        self.soa_col_ro_borrows = prev_col_ro;
        self.soa_col_mut_borrows = prev_col_mut;
        res
    }

    fn operand_scalar_type(
        &self,
        op: &Operand,
        expected: Option<ScalarType>,
    ) -> Result<ScalarType, ProofError> {
        match op {
            Operand::Reg(r) => {
                let ty = self
                    .reg_types
                    .get(r)
                    .ok_or_else(|| self.err(format!("use of undefined SSA register `%{r}`")))?;
                match ty {
                    SysType::Scalar(s) => {
                        if let Some(exp) = expected {
                            if *s != exp {
                                return Err(self.err(format!(
                                    "register `%{r}` has type `{}`, expected `{}`",
                                    s.name(),
                                    exp.name()
                                )));
                            }
                        }
                        Ok(*s)
                    }
                    other => Err(self.err(format!(
                        "register `%{r}` has non-scalar type `{}`, expected scalar",
                        other.display_name()
                    ))),
                }
            }
            Operand::BoolLit(_) => {
                if let Some(exp) = expected {
                    if exp != ScalarType::Bool {
                        return Err(self.err(format!(
                            "boolean literal used where `{}` was expected",
                            exp.name()
                        )));
                    }
                }
                Ok(ScalarType::Bool)
            }
            Operand::IntLit(v) => {
                if let Some(exp) = expected {
                    if !exp.is_integer() {
                        return Err(self.err(format!(
                            "integer literal `{v}` used where `{}` was expected (use explicit float or `cast`)",
                            exp.name()
                        )));
                    }
                    if matches!(
                        exp,
                        ScalarType::U8
                            | ScalarType::U16
                            | ScalarType::U32
                            | ScalarType::U64
                            | ScalarType::Usize
                    ) && *v < 0
                    {
                        return Err(self.err(format!(
                            "negative literal `{v}` invalid for unsigned type `{}`",
                            exp.name()
                        )));
                    }
                    Ok(exp)
                } else {
                    Ok(ScalarType::I64)
                }
            }
            Operand::FloatLit(_) => {
                if let Some(exp) = expected {
                    if !exp.is_float() {
                        return Err(self.err(format!(
                            "float literal used where `{}` was expected",
                            exp.name()
                        )));
                    }
                    Ok(exp)
                } else {
                    Ok(ScalarType::F64)
                }
            }
        }
    }

    fn operand_value_type(&self, op: &Operand, expected: &SysType) -> Result<(), ProofError> {
        match expected {
            SysType::Scalar(s) => {
                self.operand_scalar_type(op, Some(*s))?;
                Ok(())
            }
            SysType::Res(ok_ty, err_ty) => {
                let r = op.as_reg().ok_or_else(|| {
                    self.err(format!(
                        "expected `res<{}, {}>` register operand",
                        ok_ty.name(),
                        err_ty.name()
                    ))
                })?;
                let actual = self
                    .reg_types
                    .get(&r)
                    .ok_or_else(|| self.err(format!("use of undefined SSA register `%{r}`")))?;
                if actual != expected {
                    return Err(self.err(format!(
                        "register `%{r}` has type `{}`, expected `{}`",
                        actual.display_name(),
                        expected.display_name()
                    )));
                }
                Ok(())
            }
            other => Err(self.err(format!(
                "expected scalar or `res<T, E>` value type, got `{}`",
                other.display_name()
            ))),
        }
    }

    fn operand_to_usize_atom(&self, op: &Operand) -> Result<Atom, ProofError> {
        self.operand_scalar_type(op, Some(ScalarType::Usize))?;
        match op {
            Operand::Reg(r) => Ok(Atom::Reg(*r)),
            Operand::IntLit(v) if *v >= 0 => Ok(Atom::Const(*v as u64)),
            _ => Err(self.err("invalid `usize` bound operand")),
        }
    }

    fn collect_loop_candidates(
        &self,
        mutated: &HashSet<u32>,
        facts: &ProofFacts,
    ) -> LoopCandidates {
        let mut cands = LoopCandidates::default();
        let all_atoms = facts.all_atoms();

        for &m in mutated {
            if self.reg_types.get(&m) == Some(&SysType::Scalar(ScalarType::Usize)) {
                let mut uppers_le = Vec::new();
                let mut uppers_lt = Vec::new();
                let mut lowers_ge = Vec::new();
                for &u in &all_atoms {
                    if u.mentions_any(mutated) {
                        continue;
                    }
                    if facts.prove_lt(Atom::Reg(m), u) {
                        uppers_lt.push(u);
                    }
                    if facts.prove_le(Atom::Reg(m), u) {
                        uppers_le.push(u);
                    }
                    if u != Atom::Const(0) && facts.prove_le(u, Atom::Reg(m)) {
                        lowers_ge.push(u);
                    }
                }
                if !uppers_le.is_empty() {
                    cands.le.insert(m, uppers_le);
                }
                if !uppers_lt.is_empty() {
                    cands.lt.insert(m, uppers_lt);
                }
                if !lowers_ge.is_empty() {
                    cands.ge.insert(m, lowers_ge);
                }
            }
        }
        cands
    }

    fn verify_stmts(
        &mut self,
        stmts: &[Stmt],
        facts: &mut ProofFacts,
    ) -> Result<BlockFlow, ProofError> {
        let mut flow = BlockFlow::default();

        for stmt in stmts {
            match stmt {
                Stmt::GuardLe { lhs, rhs } => {
                    let a = self.operand_to_usize_atom(lhs)?;
                    let b = self.operand_to_usize_atom(rhs)?;
                    facts.add_le_guarded(a, b);
                    self.summary.entry_guards += 1;
                }
                Stmt::GuardPow2 { op } => {
                    let a = self.operand_to_usize_atom(op)?;
                    facts.pow2_atoms.insert(a);
                    facts.add_le(Atom::Const(1), a);
                    facts.add_lt(Atom::Const(0), a);
                    self.summary.entry_guards += 1;
                }
                Stmt::ArenaAlloc {
                    dst_reg,
                    elem_ty,
                    arena_reg,
                    count,
                } => {
                    if self.ever_defined_regs.contains(dst_reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{dst_reg}` assigned more than once"
                        )));
                    }
                    let arena_ty = self
                        .reg_types
                        .get(arena_reg)
                        .ok_or_else(|| self.err(format!("undefined arena `%{arena_reg}`")))?;
                    if *arena_ty != SysType::Arena {
                        return Err(self.err(format!(
                            "`arena_alloc` source `%{arena_reg}` has type `{}`, expected `arena`",
                            arena_ty.display_name()
                        )));
                    }
                    let count_atom = self.operand_to_usize_atom(count)?;
                    self.reg_types.insert(*dst_reg, SysType::MutSlice(*elem_ty));
                    self.ever_defined_regs.insert(*dst_reg);
                    self.record_scoped_slice(*dst_reg);
                    facts.add_eq(Atom::SliceLen(*dst_reg), count_atom);
                    self.summary.arena_allocs += 1;
                    self.summary.noalias_mut_slices += 1;
                    self.summary.entry_guards += 1;
                }
                Stmt::SplitMut {
                    src_reg,
                    mid,
                    left_reg,
                    right_reg,
                } => {
                    if self.ever_defined_regs.contains(left_reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{left_reg}` assigned more than once"
                        )));
                    }
                    if self.ever_defined_regs.contains(right_reg) || left_reg == right_reg {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{right_reg}` assigned more than once"
                        )));
                    }
                    self.check_slice_live(*src_reg)?;
                    let src_ty = self
                        .reg_types
                        .get(src_reg)
                        .ok_or_else(|| self.err(format!("undefined slice `%{src_reg}`")))?;
                    let elem_ty = match src_ty {
                        SysType::MutSlice(t) => *t,
                        SysType::RoSlice(_) => {
                            return Err(self.err(format!(
                                "cannot `split_mut` read-only slice `%{src_reg}` (`{}`)",
                                src_ty.display_name()
                            )));
                        }
                        other => {
                            return Err(self.err(format!(
                                "`split_mut` source `%{src_reg}` has type `{}`, expected `mut<T>`",
                                other.display_name()
                            )));
                        }
                    };
                    let mid_atom = self.operand_to_usize_atom(mid)?;

                    // Linear consumption: `%src` is unusable for the remainder of this scope.
                    self.consumed_slices.insert(*src_reg);
                    self.reg_types.insert(*left_reg, SysType::MutSlice(elem_ty));
                    self.reg_types
                        .insert(*right_reg, SysType::MutSlice(elem_ty));
                    self.ever_defined_regs.insert(*left_reg);
                    self.ever_defined_regs.insert(*right_reg);
                    self.record_scoped_slice(*left_reg);
                    self.record_scoped_slice(*right_reg);
                    if let Some(orig) = self.slice_origin.get(src_reg).cloned() {
                        self.slice_origin.insert(*left_reg, orig.clone());
                        self.slice_origin.insert(*right_reg, orig);
                    }

                    let src_len = Atom::SliceLen(*src_reg);
                    let left_len = Atom::SliceLen(*left_reg);
                    let right_len = Atom::SliceLen(*right_reg);

                    facts.add_le(left_len, mid_atom);
                    facts.add_le(left_len, src_len);
                    facts.add_le(right_len, src_len);
                    if facts.prove_le(mid_atom, src_len) {
                        facts.add_eq(left_len, mid_atom);
                    }
                    if facts.prove_lt(mid_atom, src_len) {
                        facts.add_le(Atom::Const(1), right_len);
                        facts.add_lt(Atom::Const(0), right_len);
                    }
                    if facts.prove_le(src_len, mid_atom) {
                        facts.add_eq(left_len, src_len);
                    }

                    self.summary.slice_splits += 1;
                    self.summary.noalias_mut_slices += 1;
                }
                Stmt::ColRo {
                    dst_reg,
                    elem_ty,
                    table_reg,
                    field,
                } => {
                    if self.ever_defined_regs.contains(dst_reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{dst_reg}` assigned more than once"
                        )));
                    }
                    let tbl_ty = self
                        .reg_types
                        .get(table_reg)
                        .ok_or_else(|| self.err(format!("undefined table `%{table_reg}`")))?
                        .clone();
                    let schema_name = match &tbl_ty {
                        SysType::SoaRo(s) | SysType::SoaMut(s) => s.as_str(),
                        other => {
                            return Err(self.err(format!(
                                "`col_ro` source `%{table_reg}` has type `{}`, expected `soa_ro<Schema>` or `soa_mut<Schema>`",
                                other.display_name()
                            )));
                        }
                    };
                    let schema = self.schemas.get(schema_name).ok_or_else(|| {
                        self.err(format!("undefined schema `{schema_name}` in `col_ro`"))
                    })?;
                    let sf = schema.field(field).ok_or_else(|| {
                        self.err(format!(
                            "schema `{schema_name}` has no field `{field}` in `col_ro`"
                        ))
                    })?;
                    if sf.ty != *elem_ty {
                        return Err(self.err(format!(
                            "field `{schema_name}.{field}` has type `{}`, cannot project as `ro<{}>`",
                            sf.ty.name(),
                            elem_ty.name()
                        )));
                    }
                    let col_key = (*table_reg, field.clone());
                    if self.soa_col_mut_borrows.contains(&col_key) {
                        return Err(self.err(format!(
                            "LINEAR ALIAS VIOLATION: column `{field}` of table `%{table_reg}` is already mutably projected via `col_mut` and cannot also be projected via `col_ro`"
                        )));
                    }
                    self.soa_col_ro_borrows.insert(col_key.clone());
                    self.reg_types.insert(*dst_reg, SysType::RoSlice(*elem_ty));
                    self.ever_defined_regs.insert(*dst_reg);
                    self.record_scoped_slice(*dst_reg);
                    self.slice_origin.insert(*dst_reg, col_key);
                    facts.add_eq(Atom::SliceLen(*dst_reg), Atom::SliceLen(*table_reg));
                    self.summary.soa_projections += 1;
                }
                Stmt::ColMut {
                    dst_reg,
                    elem_ty,
                    table_reg,
                    field,
                } => {
                    if self.in_reduce {
                        return Err(
                            self.err("`col_mut` is forbidden inside associative `reduce_*` body")
                        );
                    }
                    if self.ever_defined_regs.contains(dst_reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{dst_reg}` assigned more than once"
                        )));
                    }
                    let tbl_ty = self
                        .reg_types
                        .get(table_reg)
                        .ok_or_else(|| self.err(format!("undefined table `%{table_reg}`")))?
                        .clone();
                    let schema_name = match &tbl_ty {
                        SysType::SoaMut(s) => s.as_str(),
                        SysType::SoaRo(s) => {
                            return Err(self.err(format!(
                                "cannot mutate read-only slice/table `%{table_reg}` (`soa_ro<{s}>`) via `col_mut`"
                            )));
                        }
                        other => {
                            return Err(self.err(format!(
                                "`col_mut` source `%{table_reg}` has type `{}`, expected `soa_mut<Schema>`",
                                other.display_name()
                            )));
                        }
                    };
                    let schema = self.schemas.get(schema_name).ok_or_else(|| {
                        self.err(format!("undefined schema `{schema_name}` in `col_mut`"))
                    })?;
                    let sf = schema.field(field).ok_or_else(|| {
                        self.err(format!(
                            "schema `{schema_name}` has no field `{field}` in `col_mut`"
                        ))
                    })?;
                    if sf.ty != *elem_ty {
                        return Err(self.err(format!(
                            "field `{schema_name}.{field}` has type `{}`, cannot project as `mut<{}>`",
                            sf.ty.name(),
                            elem_ty.name()
                        )));
                    }
                    let col_key = (*table_reg, field.clone());
                    if self.soa_col_mut_borrows.contains(&col_key) {
                        return Err(self.err(format!(
                            "LINEAR ALIAS VIOLATION: column `{field}` of table `%{table_reg}` is already mutably projected via `col_mut`"
                        )));
                    }
                    if self.soa_col_ro_borrows.contains(&col_key) {
                        return Err(self.err(format!(
                            "LINEAR ALIAS VIOLATION: column `{field}` of table `%{table_reg}` is already projected via `col_ro` and cannot also be projected via `col_mut`"
                        )));
                    }
                    self.soa_col_mut_borrows.insert(col_key.clone());
                    self.reg_types.insert(*dst_reg, SysType::MutSlice(*elem_ty));
                    self.ever_defined_regs.insert(*dst_reg);
                    self.record_scoped_slice(*dst_reg);
                    self.slice_origin.insert(*dst_reg, col_key);
                    facts.add_eq(Atom::SliceLen(*dst_reg), Atom::SliceLen(*table_reg));
                    self.summary.soa_projections += 1;
                    self.summary.noalias_mut_slices += 1;
                }
                Stmt::TryRet {
                    dst_reg,
                    dst_ty,
                    res_reg,
                } => {
                    if self.in_reduce {
                        return Err(
                            self.err("`try_ret` is forbidden inside associative `reduce_*` body")
                        );
                    }
                    if self.ever_defined_regs.contains(dst_reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{dst_reg}` assigned more than once"
                        )));
                    }
                    let SysType::Res(_, fn_err_ty) = *self.ret_type else {
                        return Err(self.err(format!(
                            "`try_ret` is only valid inside a function returning `res<_, E>`, but function returns `{}`",
                            self.ret_type.display_name()
                        )));
                    };
                    let res_ty = self
                        .reg_types
                        .get(res_reg)
                        .ok_or_else(|| {
                            self.err(format!("use of undefined SSA register `%{res_reg}`"))
                        })?
                        .clone();
                    let SysType::Res(r_ok_ty, r_err_ty) = res_ty else {
                        return Err(self.err(format!(
                            "`try_ret` operand `%{res_reg}` has type `{}`, expected `res<T, E>`",
                            res_ty.display_name()
                        )));
                    };
                    if r_err_ty != fn_err_ty {
                        return Err(self.err(format!(
                            "`try_ret` error type mismatch: `%{res_reg}` has error type `{}`, but function returns error type `{}`",
                            r_err_ty.name(),
                            fn_err_ty.name()
                        )));
                    }
                    if r_ok_ty != *dst_ty {
                        return Err(self.err(format!(
                            "`try_ret` target `%{dst_reg}` has type `{}`, but `%{res_reg}` yields ok type `{}`",
                            dst_ty.name(),
                            r_ok_ty.name()
                        )));
                    }
                    self.reg_types.insert(*dst_reg, SysType::Scalar(*dst_ty));
                    self.ever_defined_regs.insert(*dst_reg);
                }
                Stmt::Break => {
                    if self.in_reduce {
                        return Err(self
                            .err("`break_loop` is forbidden inside associative `reduce_*` body"));
                    }
                    if self.loop_depth == 0 {
                        return Err(self
                            .err("`break_loop` can only appear inside `for_range` or `while_lt`"));
                    }
                    flow.always_exits = true;
                }
                Stmt::Continue => {
                    if self.in_reduce {
                        return Err(self.err(
                            "`continue_loop` is forbidden inside associative `reduce_*` body",
                        ));
                    }
                    if self.loop_depth == 0 {
                        return Err(self.err(
                            "`continue_loop` can only appear inside `for_range` or `while_lt`",
                        ));
                    }
                    flow.always_exits = true;
                }
                Stmt::Var { reg, ty, init } => {
                    if self.ever_defined_regs.contains(reg) {
                        return Err(
                            self.err(format!("register `%{reg}` already defined before `var`"))
                        );
                    }
                    self.operand_value_type(init, ty)?;
                    self.reg_types.insert(*reg, ty.clone());
                    self.ever_defined_regs.insert(*reg);
                    self.mutable_vars.insert(*reg);
                    if *ty == SysType::Scalar(ScalarType::Usize) {
                        let a = self.operand_to_usize_atom(init)?;
                        facts.add_eq(Atom::Reg(*reg), a);
                    }
                }
                Stmt::Set { reg, value } => {
                    if !self.mutable_vars.contains(reg) {
                        return Err(self.err(format!(
                            "cannot `set %{reg}`: register was not declared as mutable `var`"
                        )));
                    }
                    let var_ty = self.reg_types[reg].clone();
                    self.operand_value_type(value, &var_ty)?;
                    if var_ty == SysType::Scalar(ScalarType::Usize) {
                        let val_atom = self.operand_to_usize_atom(value)?;
                        for check in &mut self.inv_checks {
                            if let Some(uppers) = check.cand_le.get(reg) {
                                for &u in uppers {
                                    if !facts.prove_le(val_atom, u) {
                                        check.failed_le.insert((*reg, u));
                                    }
                                }
                            }
                            if let Some(uppers) = check.cand_lt.get(reg) {
                                for &u in uppers {
                                    if !facts.prove_lt(val_atom, u) {
                                        check.failed_lt.insert((*reg, u));
                                    }
                                }
                            }
                            if let Some(lowers) = check.cand_ge.get(reg) {
                                for &l in lowers {
                                    if !facts.prove_le(l, val_atom) {
                                        check.failed_ge.insert((*reg, l));
                                    }
                                }
                            }
                        }
                        // Capture any immutable bounds of `val_atom` BEFORE killing `reg`
                        let all_atoms = facts.all_atoms();
                        let inherited_uppers: Vec<Atom> = all_atoms
                            .iter()
                            .copied()
                            .filter(|u| !u.mentions_reg(*reg) && facts.prove_le(val_atom, *u))
                            .collect();
                        let inherited_strict: Vec<Atom> = all_atoms
                            .iter()
                            .copied()
                            .filter(|u| !u.mentions_reg(*reg) && facts.prove_lt(val_atom, *u))
                            .collect();
                        let inherited_lowers: Vec<Atom> = all_atoms
                            .iter()
                            .copied()
                            .filter(|l| {
                                !l.mentions_reg(*reg)
                                    && *l != Atom::Const(0)
                                    && facts.prove_le(*l, val_atom)
                            })
                            .collect();
                        let inherited_pow2 = facts.is_pow2(val_atom);
                        facts.kill_reg(*reg);
                        if !val_atom.mentions_reg(*reg) {
                            facts.add_eq(Atom::Reg(*reg), val_atom);
                        }
                        for u in inherited_uppers {
                            facts.add_le(Atom::Reg(*reg), u);
                        }
                        for u in inherited_strict {
                            facts.add_lt(Atom::Reg(*reg), u);
                        }
                        for l in inherited_lowers {
                            facts.add_le(l, Atom::Reg(*reg));
                        }
                        if inherited_pow2 {
                            facts.pow2_atoms.insert(Atom::Reg(*reg));
                        }
                    } else {
                        facts.kill_reg(*reg);
                    }
                }
                Stmt::Store {
                    slice_reg,
                    index,
                    value,
                } => {
                    self.check_slice_live(*slice_reg)?;
                    let slice_ty = self
                        .reg_types
                        .get(slice_reg)
                        .ok_or_else(|| self.err(format!("undefined slice `%{slice_reg}`")))?;
                    let elem_ty = match slice_ty {
                        SysType::MutSlice(t) => *t,
                        SysType::RoSlice(_) => {
                            return Err(self.err(format!(
                                "cannot mutate read-only slice `%{slice_reg}` (`{}`)",
                                slice_ty.display_name()
                            )))
                        }
                        _ => {
                            return Err(self.err(format!(
                                "`st` target `%{slice_reg}` is not a `mut<T>` slice"
                            )))
                        }
                    };
                    let idx_atom = self.operand_to_usize_atom(index)?;
                    self.operand_scalar_type(value, Some(elem_ty))?;

                    if !self.dry_run && !facts.prove_lt(idx_atom, Atom::SliceLen(*slice_reg)) {
                        return Err(self.err(format!(
                            "UNPROVEN BOUNDS on `st %{slice_reg} {:?}`: compiler could not prove `index < len(%{slice_reg})` (hint: clamp bound with `min`, `guard <=`, or `for_range`)",
                            index
                        )));
                    }
                    self.summary.proven_stores += 1;
                }
                Stmt::Prefetch { slice_reg, index } => {
                    self.check_slice_live(*slice_reg)?;
                    let sty = self
                        .reg_types
                        .get(slice_reg)
                        .ok_or_else(|| self.err(format!("undefined slice `%{slice_reg}`")))?;
                    if sty.slice_elem().is_none() {
                        return Err(
                            self.err(format!("`prefetch` target `%{slice_reg}` is not a slice"))
                        );
                    }
                    let _ = self.operand_to_usize_atom(index)?;
                }
                Stmt::ForRange {
                    idx_reg,
                    start,
                    end,
                    parallel,
                    body,
                } => {
                    if self.ever_defined_regs.contains(idx_reg) {
                        return Err(self.err(format!(
                            "SSA violation: loop register `%{idx_reg}` redefines an existing register"
                        )));
                    }
                    let start_atom = self.operand_to_usize_atom(start)?;
                    let end_atom = self.operand_to_usize_atom(end)?;

                    let mut mutated = HashSet::new();
                    collect_mutated_regs(body, &mut mutated);

                    // Snapshot immutable bounds of `start` and `end` (which are evaluated once at loop entry).
                    let all_atoms = facts.all_atoms();
                    let end_uppers: Vec<Atom> = all_atoms
                        .iter()
                        .copied()
                        .filter(|u| !u.mentions_any(&mutated) && facts.prove_le(end_atom, *u))
                        .collect();
                    let end_strict_uppers: Vec<Atom> = all_atoms
                        .iter()
                        .copied()
                        .filter(|u| !u.mentions_any(&mutated) && facts.prove_lt(end_atom, *u))
                        .collect();
                    let start_lowers: Vec<Atom> = all_atoms
                        .iter()
                        .copied()
                        .filter(|l| {
                            !l.mentions_any(&mutated)
                                && *l != Atom::Const(0)
                                && facts.prove_le(*l, start_atom)
                        })
                        .collect();
                    let start_le_end = facts.prove_le(start_atom, end_atom);

                    let lagging = detect_lagging_cursors(
                        *idx_reg,
                        start_atom,
                        body,
                        &mutated,
                        &self.reg_types,
                        facts,
                    );

                    self.reg_types
                        .insert(*idx_reg, SysType::Scalar(ScalarType::Usize));
                    self.ever_defined_regs.insert(*idx_reg);
                    if *parallel {
                        self.summary.simd_loops += 1;
                    }

                    let mut cands = self.collect_loop_candidates(&mutated, facts);

                    let seed_for_facts = |target_facts: &mut ProofFacts, c: &LoopCandidates| {
                        target_facts.kill_all(&mutated);
                        c.seed(target_facts);
                        if !end_atom.mentions_any(&mutated) {
                            target_facts.add_lt(Atom::Reg(*idx_reg), end_atom);
                        }
                        for &u in &end_uppers {
                            target_facts.add_lt(Atom::Reg(*idx_reg), u);
                        }
                        if !start_atom.mentions_any(&mutated) {
                            target_facts.add_le(start_atom, Atom::Reg(*idx_reg));
                        }
                        for &l in &start_lowers {
                            target_facts.add_le(l, Atom::Reg(*idx_reg));
                        }
                        for &w in &lagging {
                            target_facts.add_le(Atom::Reg(w), Atom::Reg(*idx_reg));
                        }
                    };

                    // Fixed-point refinement for mutable `usize` vars across `for_range`
                    loop {
                        if cands.is_empty() {
                            break;
                        }
                        let mut probe_facts = facts.clone();
                        seed_for_facts(&mut probe_facts, &cands);
                        let mut probe_verifier = self.clone();
                        probe_verifier.dry_run = true;
                        probe_verifier.inv_checks = vec![InvariantCheck::new(&cands)];
                        probe_verifier.loop_depth += 1;
                        probe_verifier.verify_scoped_block(body, &mut probe_facts)?;
                        let check = probe_verifier.inv_checks.pop().unwrap();
                        if !cands.prune(&check) {
                            break;
                        }
                    }

                    let mut inner_facts = facts.clone();
                    seed_for_facts(&mut inner_facts, &cands);
                    self.loop_depth += 1;
                    let res = self.verify_scoped_block(body, &mut inner_facts);
                    self.loop_depth -= 1;
                    self.reg_types.remove(idx_reg);
                    res?;

                    facts.kill_all(&mutated);
                    cands.seed(facts);
                    if start_le_end {
                        for &w in &lagging {
                            if !end_atom.mentions_any(&mutated) {
                                facts.add_le(Atom::Reg(w), end_atom);
                            }
                            for &u in &end_uppers {
                                facts.add_le(Atom::Reg(w), u);
                            }
                            for &v in &end_strict_uppers {
                                facts.add_lt(Atom::Reg(w), v);
                            }
                        }
                    }
                }
                Stmt::WhileLt { lhs, rhs, body } => {
                    let la_ty = match lhs {
                        Operand::Reg(r) => Some(self.operand_scalar_type(&Operand::Reg(*r), None)?),
                        _ => None,
                    };
                    let rb_ty = match rhs {
                        Operand::Reg(r) => Some(self.operand_scalar_type(&Operand::Reg(*r), None)?),
                        _ => None,
                    };
                    let common = la_ty.or(rb_ty).unwrap_or(ScalarType::Usize);
                    if !common.is_numeric() {
                        return Err(self.err("`while_lt` requires numeric operands"));
                    }
                    self.operand_scalar_type(lhs, Some(common))?;
                    self.operand_scalar_type(rhs, Some(common))?;

                    let mut mutated = HashSet::new();
                    collect_mutated_regs(body, &mut mutated);

                    // Check Conservation-of-Span invariant: `base + size <= U` with `1 <= size`
                    let span_inv = if common == ScalarType::Usize {
                        detect_span_conservation(lhs, rhs, body, &mutated, facts)
                    } else {
                        None
                    };

                    // Compute immutable strict `<`, non-strict `<=`, and lower `>=` bounds
                    // that hold before entering `while_lt`
                    let mut cands = if common == ScalarType::Usize {
                        self.collect_loop_candidates(&mutated, facts)
                    } else {
                        LoopCandidates::default()
                    };

                    let usize_cond = if common == ScalarType::Usize {
                        Some((
                            self.operand_to_usize_atom(lhs)?,
                            self.operand_to_usize_atom(rhs)?,
                        ))
                    } else {
                        None
                    };

                    let seed_while_facts = |target_facts: &mut ProofFacts, c: &LoopCandidates| {
                        target_facts.kill_all(&mutated);
                        c.seed(target_facts);
                        if let Some(ref sc) = span_inv {
                            for &(base_r, mid_r) in &sc.cursor_mid_pairs {
                                for &u in &sc.uppers {
                                    target_facts.add_lt(Atom::Reg(base_r), u);
                                    target_facts.add_lt(Atom::Reg(mid_r), u);
                                }
                            }
                        }
                        if let Some((la, ba)) = usize_cond {
                            target_facts.add_lt_guarded(la, ba);
                        }
                    };

                    // Fixed-point refinement: retain ONLY candidates inductively preserved
                    // across every `set` in the loop body (strict `<`, non-strict `<=`, lower `>=`)!
                    loop {
                        if cands.is_empty() {
                            break;
                        }
                        let mut probe_facts = facts.clone();
                        seed_while_facts(&mut probe_facts, &cands);
                        let mut probe_verifier = self.clone();
                        probe_verifier.dry_run = true;
                        probe_verifier.inv_checks = vec![InvariantCheck::new(&cands)];
                        probe_verifier.loop_depth += 1;
                        probe_verifier.verify_scoped_block(body, &mut probe_facts)?;
                        let check = probe_verifier.inv_checks.pop().unwrap();
                        if !cands.prune(&check) {
                            break;
                        }
                    }

                    // Final authoritative verification pass using ONLY proven inductive invariants!
                    let mut loop_facts = facts.clone();
                    seed_while_facts(&mut loop_facts, &cands);
                    self.loop_depth += 1;
                    let res = self.verify_scoped_block(body, &mut loop_facts);
                    self.loop_depth -= 1;
                    res?;

                    // After loop exit, all mutated vars lose transient facts except proven invariants
                    facts.kill_all(&mutated);
                    cands.seed(facts);
                    if let Some(ref sc) = span_inv {
                        for &(base_r, _) in &sc.cursor_mid_pairs {
                            for &u in &sc.uppers {
                                facts.add_lt(Atom::Reg(base_r), u);
                            }
                        }
                    }
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.operand_scalar_type(cond, Some(ScalarType::Bool))?;
                    let cond_fact = match cond {
                        Operand::Reg(cr) => facts.bool_facts.get(cr).copied(),
                        _ => None,
                    };
                    let pre_regs: HashSet<u32> = self.reg_types.keys().copied().collect();

                    let mut then_facts = facts.clone();
                    if let Some(f) = cond_fact {
                        then_facts.apply_cmp_fact(f);
                    }
                    let f1 = self.verify_scoped_block(then_body, &mut then_facts)?;

                    let mut else_facts = facts.clone();
                    if let Some(f) = cond_fact {
                        else_facts.apply_cmp_fact(f.negate());
                    }
                    let f2 = if !else_body.is_empty() {
                        self.verify_scoped_block(else_body, &mut else_facts)?
                    } else {
                        BlockFlow::default()
                    };

                    let mut then_mutated = HashSet::new();
                    collect_mutated_regs(then_body, &mut then_mutated);
                    let mut else_mutated = HashSet::new();
                    collect_mutated_regs(else_body, &mut else_mutated);

                    let atom_is_outer = |a: Atom, excl: &HashSet<u32>| -> bool {
                        match a {
                            Atom::Reg(r) => pre_regs.contains(&r) && !excl.contains(&r),
                            Atom::Const(_) | Atom::SliceLen(_) => true,
                        }
                    };

                    if f1.always_exits && !f2.always_exits {
                        // Fallthrough came exclusively through `else_body`
                        let outer_atoms: Vec<Atom> = facts
                            .all_atoms()
                            .into_iter()
                            .filter(|&a| atom_is_outer(a, &else_mutated))
                            .collect();
                        let mut saved_lt = Vec::new();
                        let mut saved_le = Vec::new();
                        let mut saved_ge = Vec::new();
                        for &m in &else_mutated {
                            if self.reg_types.get(&m) == Some(&SysType::Scalar(ScalarType::Usize)) {
                                for &u in &outer_atoms {
                                    if else_facts.prove_lt(Atom::Reg(m), u) {
                                        saved_lt.push((m, u));
                                    } else if else_facts.prove_le(Atom::Reg(m), u) {
                                        saved_le.push((m, u));
                                    }
                                    if u != Atom::Const(0) && else_facts.prove_le(u, Atom::Reg(m)) {
                                        saved_ge.push((u, m));
                                    }
                                }
                            }
                        }
                        facts.kill_all(&else_mutated);
                        if let Some(f) = cond_fact {
                            if else_mutated.iter().all(|&r| !f.mentions_reg(r)) {
                                facts.apply_cmp_fact(f.negate());
                            }
                        }
                        for (m, u) in saved_lt {
                            facts.add_lt(Atom::Reg(m), u);
                        }
                        for (m, u) in saved_le {
                            facts.add_le(Atom::Reg(m), u);
                        }
                        for (l, m) in saved_ge {
                            facts.add_le(l, Atom::Reg(m));
                        }
                    } else if !f1.always_exits && f2.always_exits {
                        // Fallthrough came exclusively through `then_body`
                        let outer_atoms: Vec<Atom> = facts
                            .all_atoms()
                            .into_iter()
                            .filter(|&a| atom_is_outer(a, &then_mutated))
                            .collect();
                        let mut saved_lt = Vec::new();
                        let mut saved_le = Vec::new();
                        let mut saved_ge = Vec::new();
                        for &m in &then_mutated {
                            if self.reg_types.get(&m) == Some(&SysType::Scalar(ScalarType::Usize)) {
                                for &u in &outer_atoms {
                                    if then_facts.prove_lt(Atom::Reg(m), u) {
                                        saved_lt.push((m, u));
                                    } else if then_facts.prove_le(Atom::Reg(m), u) {
                                        saved_le.push((m, u));
                                    }
                                    if u != Atom::Const(0) && then_facts.prove_le(u, Atom::Reg(m)) {
                                        saved_ge.push((u, m));
                                    }
                                }
                            }
                        }
                        facts.kill_all(&then_mutated);
                        if let Some(f) = cond_fact {
                            if then_mutated.iter().all(|&r| !f.mentions_reg(r)) {
                                facts.apply_cmp_fact(f);
                            }
                        }
                        for (m, u) in saved_lt {
                            facts.add_lt(Atom::Reg(m), u);
                        }
                        for (m, u) in saved_le {
                            facts.add_le(Atom::Reg(m), u);
                        }
                        for (l, m) in saved_ge {
                            facts.add_le(l, Atom::Reg(m));
                        }
                    } else {
                        let mut all_mutated = then_mutated;
                        all_mutated.extend(else_mutated);
                        if !f1.always_exits && !f2.always_exits {
                            // Join both branches by intersecting proven bounds on mutated `usize` vars
                            let outer_atoms: Vec<Atom> = facts
                                .all_atoms()
                                .into_iter()
                                .filter(|&a| atom_is_outer(a, &all_mutated))
                                .collect();
                            let mut join_lt = Vec::new();
                            let mut join_le = Vec::new();
                            let mut join_ge = Vec::new();
                            for &m in &all_mutated {
                                if self.reg_types.get(&m)
                                    == Some(&SysType::Scalar(ScalarType::Usize))
                                {
                                    for &u in &outer_atoms {
                                        if then_facts.prove_lt(Atom::Reg(m), u)
                                            && else_facts.prove_lt(Atom::Reg(m), u)
                                        {
                                            join_lt.push((m, u));
                                        } else if then_facts.prove_le(Atom::Reg(m), u)
                                            && else_facts.prove_le(Atom::Reg(m), u)
                                        {
                                            join_le.push((m, u));
                                        }
                                        if u != Atom::Const(0)
                                            && then_facts.prove_le(u, Atom::Reg(m))
                                            && else_facts.prove_le(u, Atom::Reg(m))
                                        {
                                            join_ge.push((u, m));
                                        }
                                    }
                                }
                            }
                            facts.kill_all(&all_mutated);
                            for (m, u) in join_lt {
                                facts.add_lt(Atom::Reg(m), u);
                            }
                            for (m, u) in join_le {
                                facts.add_le(Atom::Reg(m), u);
                            }
                            for (l, m) in join_ge {
                                facts.add_le(l, Atom::Reg(m));
                            }
                        } else {
                            facts.kill_all(&all_mutated);
                        }
                    }

                    if f1.always_returns && f2.always_returns {
                        flow.always_returns = true;
                        flow.always_exits = true;
                    } else if f1.always_exits && f2.always_exits {
                        flow.always_exits = true;
                    }
                }
                Stmt::Return(opt_op) => {
                    match (self.ret_type, opt_op) {
                        (SysType::Void, None) => {}
                        (SysType::Void, Some(_)) => {
                            return Err(self.err("`void` function cannot return a value"));
                        }
                        (SysType::Scalar(exp), Some(op)) => {
                            self.operand_scalar_type(op, Some(*exp))?;
                        }
                        (SysType::Res(_, _), Some(op)) => {
                            self.operand_value_type(op, self.ret_type)?;
                        }
                        (_, None) => {
                            return Err(self.err(format!(
                                "expected return operand of type `{}`",
                                self.ret_type.display_name()
                            )));
                        }
                        (other, _) => {
                            return Err(self.err(format!(
                                "returning slice/soa/arena type `{}` is forbidden (mutate caller `mut<T>`, `soa_mut<S>`, or `arena` instead)",
                                other.display_name()
                            )));
                        }
                    }
                    flow.always_returns = true;
                    flow.always_exits = true;
                }
                Stmt::Let { reg, ty, rhs } => {
                    if self.ever_defined_regs.contains(reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{reg}` assigned more than once"
                        )));
                    }
                    self.verify_rhs(*reg, ty, rhs, facts)?;
                    self.reg_types.insert(*reg, ty.clone());
                    self.ever_defined_regs.insert(*reg);
                }
            }
        }

        Ok(flow)
    }

    fn verify_rhs(
        &mut self,
        dst_reg: u32,
        dst_sys_ty: &SysType,
        rhs: &Rhs,
        facts: &mut ProofFacts,
    ) -> Result<(), ProofError> {
        match rhs {
            Rhs::Const(op) => {
                self.operand_value_type(op, dst_sys_ty)?;
                if *dst_sys_ty == SysType::Scalar(ScalarType::Usize) {
                    let a = self.operand_to_usize_atom(op)?;
                    facts.add_eq(Atom::Reg(dst_reg), a);
                    if let Atom::Reg(sr) = a {
                        facts.direct_add_const.insert(dst_reg, (Atom::Reg(sr), 0));
                    }
                }
                return Ok(());
            }
            Rhs::Ok(val_op) => {
                let SysType::Res(ok_ty, _) = *dst_sys_ty else {
                    return Err(self.err(format!(
                        "`ok` binding must have type `res<T, E>`, got `{}`",
                        dst_sys_ty.display_name()
                    )));
                };
                self.operand_scalar_type(val_op, Some(ok_ty))?;
                return Ok(());
            }
            Rhs::Err(err_op) => {
                let SysType::Res(_, err_ty) = *dst_sys_ty else {
                    return Err(self.err(format!(
                        "`err` binding must have type `res<T, E>`, got `{}`",
                        dst_sys_ty.display_name()
                    )));
                };
                self.operand_scalar_type(err_op, Some(err_ty))?;
                return Ok(());
            }
            Rhs::IsOk(res_reg) => {
                if *dst_sys_ty != SysType::Scalar(ScalarType::Bool) {
                    return Err(self.err("`is_ok` result must have type `:bool`"));
                }
                let rty = self.reg_types.get(res_reg).ok_or_else(|| {
                    self.err(format!("use of undefined SSA register `%{res_reg}`"))
                })?;
                if !matches!(rty, SysType::Res(_, _)) {
                    return Err(self.err(format!(
                        "`is_ok` operand `%{res_reg}` has type `{}`, expected `res<T, E>`",
                        rty.display_name()
                    )));
                }
                return Ok(());
            }
            Rhs::UnwrapOk(res_reg) => {
                let rty = self.reg_types.get(res_reg).ok_or_else(|| {
                    self.err(format!("use of undefined SSA register `%{res_reg}`"))
                })?;
                let SysType::Res(ok_ty, _) = *rty else {
                    return Err(self.err(format!(
                        "`unwrap_ok` operand `%{res_reg}` has type `{}`, expected `res<T, E>`",
                        rty.display_name()
                    )));
                };
                if *dst_sys_ty != SysType::Scalar(ok_ty) {
                    return Err(self.err(format!(
                        "`unwrap_ok %{res_reg}` yields `{}`, cannot bind to `{}`",
                        ok_ty.name(),
                        dst_sys_ty.display_name()
                    )));
                }
                return Ok(());
            }
            Rhs::UnwrapErr(res_reg) => {
                let rty = self.reg_types.get(res_reg).ok_or_else(|| {
                    self.err(format!("use of undefined SSA register `%{res_reg}`"))
                })?;
                let SysType::Res(_, err_ty) = *rty else {
                    return Err(self.err(format!(
                        "`unwrap_err` operand `%{res_reg}` has type `{}`, expected `res<T, E>`",
                        rty.display_name()
                    )));
                };
                if *dst_sys_ty != SysType::Scalar(err_ty) {
                    return Err(self.err(format!(
                        "`unwrap_err %{res_reg}` yields `{}`, cannot bind to `{}`",
                        err_ty.name(),
                        dst_sys_ty.display_name()
                    )));
                }
                return Ok(());
            }
            Rhs::Select(c, t_op, f_op) => {
                self.operand_scalar_type(c, Some(ScalarType::Bool))?;
                self.operand_value_type(t_op, dst_sys_ty)?;
                self.operand_value_type(f_op, dst_sys_ty)?;
                if *dst_sys_ty == SysType::Scalar(ScalarType::Usize) {
                    let ta = self.operand_to_usize_atom(t_op)?;
                    let fa = self.operand_to_usize_atom(f_op)?;
                    let all = facts.all_atoms();
                    for u in all {
                        if facts.prove_lt(ta, u) && facts.prove_lt(fa, u) {
                            facts.add_lt(Atom::Reg(dst_reg), u);
                        } else if facts.prove_le(ta, u) && facts.prove_le(fa, u) {
                            facts.add_le(Atom::Reg(dst_reg), u);
                        }
                        if u != Atom::Const(0) && facts.prove_le(u, ta) && facts.prove_le(u, fa) {
                            facts.add_le(u, Atom::Reg(dst_reg));
                        }
                    }
                }
                return Ok(());
            }
            Rhs::Call { callee, args } => {
                let &(params, ret_ty) = self
                    .fn_sigs
                    .get(callee.as_str())
                    .ok_or_else(|| self.err(format!("call to undefined function `{callee}`")))?;
                if ret_ty != dst_sys_ty {
                    return Err(self.err(format!(
                        "callee `{callee}` returns `{}`, expected `{}`",
                        ret_ty.display_name(),
                        dst_sys_ty.display_name()
                    )));
                }
                if args.len() != params.len() {
                    return Err(self.err(format!(
                        "callee `{callee}` expects {} args, got {}",
                        params.len(),
                        args.len()
                    )));
                }
                let mut mut_slice_regs = Vec::new();
                let mut ro_slice_regs = Vec::new();
                let mut mut_soa_regs = Vec::new();
                let mut ro_soa_regs = Vec::new();
                let mut arena_regs = Vec::new();
                for (arg, param) in args.iter().zip(params.iter()) {
                    match &param.ty {
                        SysType::Scalar(s) => {
                            self.operand_scalar_type(arg, Some(*s))?;
                        }
                        SysType::Res(_, _) => {
                            self.operand_value_type(arg, &param.ty)?;
                        }
                        SysType::RoSlice(elem) => {
                            let r = arg
                                .as_reg()
                                .ok_or_else(|| self.err("slice argument must be a register"))?;
                            self.check_slice_live(r)?;
                            let actual = self.reg_types.get(&r).ok_or_else(|| {
                                self.err(format!("undefined slice register `%{r}`"))
                            })?;
                            if actual.slice_elem() != Some(*elem) {
                                return Err(
                                    self.err(format!("slice type mismatch in call to `{callee}`"))
                                );
                            }
                            ro_slice_regs.push(r);
                        }
                        SysType::MutSlice(elem) => {
                            let r = arg.as_reg().ok_or_else(|| {
                                self.err("mutable slice argument must be a register")
                            })?;
                            self.check_slice_live(r)?;
                            let actual = self.reg_types.get(&r).ok_or_else(|| {
                                self.err(format!("undefined slice register `%{r}`"))
                            })?;
                            if *actual != SysType::MutSlice(*elem) {
                                return Err(self.err(format!(
                                    "expected `mut<{}>` in call to `{callee}`, got `{}`",
                                    elem.name(),
                                    actual.display_name()
                                )));
                            }
                            if mut_slice_regs.contains(&r) {
                                return Err(self.err(format!(
                                    "LINEAR ALIAS VIOLATION: mutable slice `%{r}` passed twice to `{callee}`"
                                )));
                            }
                            mut_slice_regs.push(r);
                        }
                        SysType::SoaRo(schema) => {
                            let r = arg
                                .as_reg()
                                .ok_or_else(|| self.err("SoA table argument must be a register"))?;
                            let actual = self.reg_types.get(&r).ok_or_else(|| {
                                self.err(format!("undefined table register `%{r}`"))
                            })?;
                            let matches_schema = match actual {
                                SysType::SoaRo(s) | SysType::SoaMut(s) => s == schema,
                                _ => false,
                            };
                            if !matches_schema {
                                return Err(self.err(format!(
                                    "expected `soa_ro<{schema}>` in call to `{callee}`, got `{}`",
                                    actual.display_name()
                                )));
                            }
                            if self.soa_col_mut_borrows.iter().any(|(t, _)| *t == r) {
                                return Err(self.err(format!(
                                    "LINEAR ALIAS VIOLATION: table `%{r}` has an active `col_mut` projection and cannot be passed as `soa_ro` to `{callee}`"
                                )));
                            }
                            ro_soa_regs.push(r);
                        }
                        SysType::SoaMut(schema) => {
                            let r = arg.as_reg().ok_or_else(|| {
                                self.err("mutable SoA table argument must be a register")
                            })?;
                            let actual = self.reg_types.get(&r).ok_or_else(|| {
                                self.err(format!("undefined table register `%{r}`"))
                            })?;
                            if *actual != SysType::SoaMut(schema.clone()) {
                                return Err(self.err(format!(
                                    "expected `soa_mut<{schema}>` in call to `{callee}`, got `{}`",
                                    actual.display_name()
                                )));
                            }
                            if self.soa_col_mut_borrows.iter().any(|(t, _)| *t == r)
                                || self.soa_col_ro_borrows.iter().any(|(t, _)| *t == r)
                            {
                                return Err(self.err(format!(
                                    "LINEAR ALIAS VIOLATION: table `%{r}` has active column projections and cannot be passed as `soa_mut` to `{callee}`"
                                )));
                            }
                            if mut_soa_regs.contains(&r) {
                                return Err(self.err(format!(
                                    "LINEAR ALIAS VIOLATION: mutable SoA table `%{r}` passed twice to `{callee}`"
                                )));
                            }
                            mut_soa_regs.push(r);
                        }
                        SysType::Arena => {
                            let r = arg
                                .as_reg()
                                .ok_or_else(|| self.err("arena argument must be a register"))?;
                            let actual = self.reg_types.get(&r).ok_or_else(|| {
                                self.err(format!("undefined arena register `%{r}`"))
                            })?;
                            if *actual != SysType::Arena {
                                return Err(self.err(format!(
                                    "expected `arena` in call to `{callee}`, got `{}`",
                                    actual.display_name()
                                )));
                            }
                            if arena_regs.contains(&r) {
                                return Err(self.err(format!(
                                    "LINEAR ALIAS VIOLATION: arena `%{r}` passed twice to `{callee}`"
                                )));
                            }
                            arena_regs.push(r);
                        }
                        SysType::Void => unreachable!(),
                    }
                }
                for mr in &mut_slice_regs {
                    if ro_slice_regs.contains(mr) {
                        return Err(self.err(format!(
                            "LINEAR ALIAS VIOLATION: slice `%{mr}` passed as both `mut` and `ro` to `{callee}`"
                        )));
                    }
                }
                for mt in &mut_soa_regs {
                    if ro_soa_regs.contains(mt) {
                        return Err(self.err(format!(
                            "LINEAR ALIAS VIOLATION: table `%{mt}` passed as both `soa_mut` and `soa_ro` to `{callee}`"
                        )));
                    }
                }
                for sreg in mut_slice_regs.iter().chain(ro_slice_regs.iter()) {
                    if let Some((orig_tbl, _)) = self.slice_origin.get(sreg) {
                        if mut_soa_regs.contains(orig_tbl) {
                            return Err(self.err(format!(
                                "LINEAR ALIAS VIOLATION: projected column `%{sreg}` aliases `soa_mut` table `%{orig_tbl}` in call to `{callee}`"
                            )));
                        }
                    }
                }
                for sreg in &mut_slice_regs {
                    if let Some((orig_tbl, _)) = self.slice_origin.get(sreg) {
                        if ro_soa_regs.contains(orig_tbl) {
                            return Err(self.err(format!(
                                "LINEAR ALIAS VIOLATION: mutable column `%{sreg}` aliases `soa_ro` table `%{orig_tbl}` in call to `{callee}`"
                            )));
                        }
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        let SysType::Scalar(dst_ty) = *dst_sys_ty else {
            return Err(self.err(format!(
                "scalar opcode cannot bind to non-scalar type `{}`",
                dst_sys_ty.display_name()
            )));
        };

        match rhs {
            Rhs::Const(_)
            | Rhs::Ok(_)
            | Rhs::Err(_)
            | Rhs::IsOk(_)
            | Rhs::UnwrapOk(_)
            | Rhs::UnwrapErr(_)
            | Rhs::Select(_, _, _)
            | Rhs::Call { .. } => unreachable!(),
            Rhs::Len(slice_reg) => {
                if dst_ty != ScalarType::Usize {
                    return Err(self.err("`len` result must be bound to `:usize`"));
                }
                self.check_slice_live(*slice_reg)?;
                let sty = self
                    .reg_types
                    .get(slice_reg)
                    .ok_or_else(|| self.err(format!("undefined register `%{slice_reg}`")))?;
                if !sty.has_len() {
                    return Err(self.err(format!(
                        "`len` operand `%{slice_reg}` is not a slice or SoA table"
                    )));
                }
                facts.add_eq(Atom::Reg(dst_reg), Atom::SliceLen(*slice_reg));
            }
            Rhs::MulChecked(a, b) => {
                if dst_ty != ScalarType::Usize {
                    return Err(self.err("`mul_checked` result must have type `usize`"));
                }
                let aa = self.operand_to_usize_atom(a)?;
                let ba = self.operand_to_usize_atom(b)?;
                facts
                    .checked_muls
                    .insert(dst_reg, PairFact { lhs: aa, rhs: ba });
                self.summary.entry_guards += 1;
            }
            Rhs::BinOp(op, a, b) => {
                match op {
                    BinAluOp::And | BinAluOp::Or | BinAluOp::Xor => {
                        if !dst_ty.is_integer() && dst_ty != ScalarType::Bool {
                            return Err(self
                                .err(format!("bitwise op incompatible with `{}`", dst_ty.name())));
                        }
                    }
                    BinAluOp::Shl | BinAluOp::Shr => {
                        if !dst_ty.is_integer() {
                            return Err(self.err("shift op requires integer type"));
                        }
                    }
                    BinAluOp::Atan2 => {
                        if !dst_ty.is_float() {
                            return Err(self.err("`atan2` requires `f32` or `f64`"));
                        }
                    }
                    _ => {
                        if !dst_ty.is_numeric() {
                            return Err(self.err(format!(
                                "arithmetic op incompatible with `{}`",
                                dst_ty.name()
                            )));
                        }
                    }
                }
                self.operand_scalar_type(a, Some(dst_ty))?;
                self.operand_scalar_type(b, Some(dst_ty))?;

                if dst_ty == ScalarType::Usize {
                    let aa = self.operand_to_usize_atom(a)?;
                    let ba = self.operand_to_usize_atom(b)?;
                    match op {
                        BinAluOp::Min => {
                            facts.add_le(Atom::Reg(dst_reg), aa);
                            facts.add_le(Atom::Reg(dst_reg), ba);
                        }
                        BinAluOp::Max => {
                            facts.add_le(aa, Atom::Reg(dst_reg));
                            facts.add_le(ba, Atom::Reg(dst_reg));
                            let all = facts.all_atoms();
                            for u in all {
                                if facts.prove_lt(aa, u) && facts.prove_lt(ba, u) {
                                    facts.add_lt(Atom::Reg(dst_reg), u);
                                } else if facts.prove_le(aa, u) && facts.prove_le(ba, u) {
                                    facts.add_le(Atom::Reg(dst_reg), u);
                                }
                            }
                        }
                        BinAluOp::Mul => {
                            facts.muls.insert(dst_reg, PairFact { lhs: aa, rhs: ba });
                        }
                        BinAluOp::Add => {
                            facts.adds.insert(dst_reg, PairFact { lhs: aa, rhs: ba });
                            if let (base, Atom::Const(k)) | (Atom::Const(k), base) = (aa, ba) {
                                if k == 0 {
                                    facts.add_eq(Atom::Reg(dst_reg), base);
                                } else {
                                    facts.direct_add_const.insert(dst_reg, (base, k));
                                }
                            }
                            // Check `x + 1 <= upper` (and `x < x + 1` no-overflow!) whenever `x < upper`!
                            if ba == Atom::Const(1) {
                                let uppers: Vec<Atom> = facts
                                    .all_atoms()
                                    .into_iter()
                                    .filter(|&u| facts.prove_lt(aa, u))
                                    .collect();
                                if !uppers.is_empty() {
                                    facts.add_lt(aa, Atom::Reg(dst_reg));
                                    facts.add_le(aa, Atom::Reg(dst_reg));
                                }
                                for u in uppers {
                                    facts.add_le(Atom::Reg(dst_reg), u);
                                }
                            } else if aa == Atom::Const(1) {
                                let uppers: Vec<Atom> = facts
                                    .all_atoms()
                                    .into_iter()
                                    .filter(|&u| facts.prove_lt(ba, u))
                                    .collect();
                                if !uppers.is_empty() {
                                    facts.add_lt(ba, Atom::Reg(dst_reg));
                                    facts.add_le(ba, Atom::Reg(dst_reg));
                                }
                                for u in uppers {
                                    facts.add_le(Atom::Reg(dst_reg), u);
                                }
                            }
                            // Check Divide-and-Conquer Midpoint Theorem (`lo + ((hi - lo) >> 1) < hi`)
                            facts.try_record_midpoint(dst_reg, aa, ba);
                        }
                        BinAluOp::Sub => {
                            facts.subs.insert(dst_reg, PairFact { lhs: aa, rhs: ba });
                            // Backward-Step Subtraction Theorem & Safe Limit Subtraction
                            if let Atom::Const(c) = ba {
                                if c == 0 {
                                    facts.add_eq(Atom::Reg(dst_reg), aa);
                                } else if (c == 1
                                    && (facts.prove_lt(Atom::Const(0), aa)
                                        || facts.prove_le(Atom::Const(1), aa)))
                                    || (c >= 2
                                        && (facts.prove_le(Atom::Const(c), aa)
                                            || facts.prove_lt(Atom::Const(c - 1), aa)))
                                {
                                    facts.add_lt(Atom::Reg(dst_reg), aa);
                                    facts.add_le(Atom::Reg(dst_reg), aa);
                                    facts.safe_sub_consts.insert(dst_reg, (aa, c));
                                    // For `y = x - 1` (with `0 < x`), any `a < x` satisfies `a <= y`!
                                    if c == 1 {
                                        let preds: Vec<Atom> = facts
                                            .all_atoms()
                                            .into_iter()
                                            .filter(|&a_atom| facts.prove_lt(a_atom, aa))
                                            .collect();
                                        for p in preds {
                                            facts.add_le(p, Atom::Reg(dst_reg));
                                        }
                                    }
                                }
                            } else if facts.prove_le(ba, aa) {
                                facts.add_le(Atom::Reg(dst_reg), aa);
                                if facts.prove_lt(Atom::Const(0), ba) {
                                    facts.add_lt(Atom::Reg(dst_reg), aa);
                                }
                            }
                        }
                        BinAluOp::Shr => {
                            facts.add_le(Atom::Reg(dst_reg), aa);
                            if let (Atom::Reg(src_r), Atom::Const(shift)) = (aa, ba) {
                                if shift == 0 {
                                    facts.add_eq(Atom::Reg(dst_reg), Atom::Reg(src_r));
                                } else if (1..64).contains(&shift) {
                                    facts.halves.insert(dst_reg, src_r);
                                }
                            }
                        }
                        BinAluOp::Div => {
                            facts.add_le(Atom::Reg(dst_reg), aa);
                            if let (Atom::Reg(src_r), Atom::Const(divisor)) = (aa, ba) {
                                if divisor >= 2 {
                                    facts.halves.insert(dst_reg, src_r);
                                }
                            }
                        }
                        BinAluOp::Rem => {
                            if let Atom::Const(c) = ba {
                                if c > 0 {
                                    facts.add_lt(Atom::Reg(dst_reg), Atom::Const(c));
                                }
                            } else if facts.prove_lt(Atom::Const(0), ba) {
                                facts.add_lt(Atom::Reg(dst_reg), ba);
                            }
                        }
                        BinAluOp::And => {
                            if let Atom::Const(mask) = ba {
                                facts.add_le(Atom::Reg(dst_reg), Atom::Const(mask));
                            }
                            if let Atom::Const(mask) = aa {
                                facts.add_le(Atom::Reg(dst_reg), Atom::Const(mask));
                            }
                            // Bitmask Bounds Theorem: when `cap` is proven power-of-2 (`>= 1`) and
                            // `mask = sub cap 1`, `and <any> mask` (or `and mask <any>`) satisfies
                            // `slot < cap`!
                            for mask_atom in [ba, aa] {
                                if let Atom::Reg(mask_reg) = mask_atom {
                                    if let Some(&sub_fact) = facts.subs.get(&mask_reg) {
                                        if sub_fact.rhs == Atom::Const(1)
                                            && facts.is_pow2(sub_fact.lhs)
                                        {
                                            facts.add_lt(Atom::Reg(dst_reg), sub_fact.lhs);
                                            facts.add_le(Atom::Reg(dst_reg), Atom::Reg(mask_reg));
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Rhs::Fma(a, b, c) => {
                if !dst_ty.is_float() {
                    return Err(self.err("`fma` requires `f32` or `f64`"));
                }
                self.operand_scalar_type(a, Some(dst_ty))?;
                self.operand_scalar_type(b, Some(dst_ty))?;
                self.operand_scalar_type(c, Some(dst_ty))?;
            }
            Rhs::Clamp(x, lo, hi) => {
                if !dst_ty.is_numeric() {
                    return Err(self.err("`clamp` requires numeric type"));
                }
                self.operand_scalar_type(x, Some(dst_ty))?;
                self.operand_scalar_type(lo, Some(dst_ty))?;
                self.operand_scalar_type(hi, Some(dst_ty))?;
                if dst_ty == ScalarType::Usize {
                    let loa = self.operand_to_usize_atom(lo)?;
                    let hia = self.operand_to_usize_atom(hi)?;
                    if facts.prove_le(loa, hia) {
                        facts.add_le(Atom::Reg(dst_reg), hia);
                    }
                }
            }
            Rhs::UnaryOp(uop, a) => match uop {
                UnaryAluOp::Not => {
                    if !dst_ty.is_integer() && dst_ty != ScalarType::Bool {
                        return Err(self.err("`not` requires integer or `bool`"));
                    }
                    self.operand_scalar_type(a, Some(dst_ty))?;
                    if dst_ty == ScalarType::Bool {
                        if let Operand::Reg(src_r) = a {
                            if let Some(&cf) = facts.bool_facts.get(src_r) {
                                facts.bool_facts.insert(dst_reg, cf.negate());
                            }
                        }
                    }
                }
                UnaryAluOp::Popcnt => {
                    if dst_ty != ScalarType::U32 && dst_ty != ScalarType::U64 {
                        return Err(self.err("`popcnt` result must be `u32` or `u64`"));
                    }
                    let src_t = self.operand_scalar_type(a, None)?;
                    if !src_t.is_integer() {
                        return Err(self.err("`popcnt` operand must be integer"));
                    }
                }
                UnaryAluOp::Sqrt
                | UnaryAluOp::Sin
                | UnaryAluOp::Cos
                | UnaryAluOp::Tanh
                | UnaryAluOp::Exp
                | UnaryAluOp::Floor => {
                    if !dst_ty.is_float() {
                        return Err(self.err("transcendental math op requires `f32` or `f64`"));
                    }
                    self.operand_scalar_type(a, Some(dst_ty))?;
                }
                UnaryAluOp::Neg | UnaryAluOp::Abs => {
                    if !dst_ty.is_numeric() {
                        return Err(self.err("`neg`/`abs` requires numeric type"));
                    }
                    self.operand_scalar_type(a, Some(dst_ty))?;
                }
            },
            Rhs::Cmp(cmp, a, b) => {
                if dst_ty != ScalarType::Bool {
                    return Err(self.err("comparison result must have type `:bool`"));
                }
                let ta = match a {
                    Operand::Reg(r) => Some(self.operand_scalar_type(&Operand::Reg(*r), None)?),
                    Operand::BoolLit(_) => Some(ScalarType::Bool),
                    _ => None,
                };
                let tb = match b {
                    Operand::Reg(r) => Some(self.operand_scalar_type(&Operand::Reg(*r), None)?),
                    Operand::BoolLit(_) => Some(ScalarType::Bool),
                    _ => None,
                };
                let common = ta.or(tb).unwrap_or(ScalarType::I64);
                self.operand_scalar_type(a, Some(common))?;
                self.operand_scalar_type(b, Some(common))?;

                if common == ScalarType::Usize {
                    let aa = self.operand_to_usize_atom(a)?;
                    let ba = self.operand_to_usize_atom(b)?;
                    match cmp {
                        CmpOp::Lt => {
                            facts.bool_facts.insert(dst_reg, CmpFact::Lt(aa, ba));
                        }
                        CmpOp::Le => {
                            facts.bool_facts.insert(dst_reg, CmpFact::Le(aa, ba));
                        }
                        CmpOp::Gt => {
                            facts.bool_facts.insert(dst_reg, CmpFact::Lt(ba, aa));
                        }
                        CmpOp::Ge => {
                            facts.bool_facts.insert(dst_reg, CmpFact::Le(ba, aa));
                        }
                        CmpOp::Eq => {
                            facts.bool_facts.insert(dst_reg, CmpFact::Eq(aa, ba));
                        }
                        CmpOp::Ne => {
                            facts.bool_facts.insert(dst_reg, CmpFact::Ne(aa, ba));
                        }
                    }
                }
            }
            Rhs::Cast(target, src) => {
                if *target != dst_ty {
                    return Err(self.err(format!(
                        "`cast {}` bound to mismatched register type `{}`",
                        target.name(),
                        dst_ty.name()
                    )));
                }
                let _src_ty = self.operand_scalar_type(src, None)?;
            }
            Rhs::Load { slice_reg, index } => {
                self.check_slice_live(*slice_reg)?;
                let sty = self
                    .reg_types
                    .get(slice_reg)
                    .ok_or_else(|| self.err(format!("undefined slice `%{slice_reg}`")))?;
                let elem_ty = sty.slice_elem().ok_or_else(|| {
                    self.err(format!("`ld` source `%{slice_reg}` is not a slice"))
                })?;
                if elem_ty != dst_ty {
                    return Err(self.err(format!(
                        "`ld %{slice_reg}` yields `{}`, cannot bind to `{}`",
                        elem_ty.name(),
                        dst_ty.name()
                    )));
                }
                let idx_atom = self.operand_to_usize_atom(index)?;
                if !self.dry_run && !facts.prove_lt(idx_atom, Atom::SliceLen(*slice_reg)) {
                    return Err(self.err(format!(
                        "UNPROVEN BOUNDS on `ld %{slice_reg} {:?}`: compiler could not prove `index < len(%{slice_reg})` (hint: clamp bound with `min`, `guard <=`, `guard_pow2`, `for_range`, or `while_lt`)",
                        index
                    )));
                }
                self.summary.proven_loads += 1;
            }
            Rhs::Q8Load { cell_id, row, col } => {
                if dst_ty != ScalarType::F32 {
                    return Err(self.err("`q8_ld` yields `f32`"));
                }
                let cell = self
                    .cells
                    .iter()
                    .find(|c| c.id == *cell_id)
                    .ok_or_else(|| self.err(format!("undefined reflex cell `~{cell_id}`")))?;
                let r_atom = self.operand_to_usize_atom(row)?;
                let c_atom = self.operand_to_usize_atom(col)?;
                if !self.dry_run {
                    if !facts.prove_lt(r_atom, Atom::Const(u64::from(cell.rows))) {
                        return Err(self.err(format!(
                            "UNPROVEN BOUNDS on `q8_ld ~{cell_id}` row: could not prove `row < {}`",
                            cell.rows
                        )));
                    }
                    if !facts.prove_lt(c_atom, Atom::Const(u64::from(cell.cols))) {
                        return Err(self.err(format!(
                            "UNPROVEN BOUNDS on `q8_ld ~{cell_id}` col: could not prove `col < {}`",
                            cell.cols
                        )));
                    }
                }
                self.summary.proven_q8_loads += 1;
            }
            Rhs::Reduce {
                kind,
                acc_type,
                init,
                count,
                idx_reg,
                body,
                yield_op,
            } => {
                if *acc_type != dst_ty || !dst_ty.is_numeric() {
                    return Err(self.err("`reduce_*` requires numeric accumulator type"));
                }
                if matches!(kind, ReduceKind::Xor) && !dst_ty.is_integer() {
                    return Err(self.err("`reduce_xor` requires integer accumulator type"));
                }
                if self.ever_defined_regs.contains(idx_reg) {
                    return Err(self.err(format!(
                        "SSA violation: reduce index `%{idx_reg}` redefines existing register"
                    )));
                }
                self.operand_scalar_type(init, Some(dst_ty))?;
                let count_atom = self.operand_to_usize_atom(count)?;

                self.reg_types
                    .insert(*idx_reg, SysType::Scalar(ScalarType::Usize));
                self.ever_defined_regs.insert(*idx_reg);
                let mut inner_facts = facts.clone();
                inner_facts.add_lt(Atom::Reg(*idx_reg), count_atom);
                let prev_in_reduce = self.in_reduce;
                let prev_loop_depth = self.loop_depth;
                self.in_reduce = true;
                self.loop_depth = 0;
                let res = self.verify_scoped_block(body, &mut inner_facts);
                self.in_reduce = prev_in_reduce;
                self.loop_depth = prev_loop_depth;
                res?;
                self.operand_scalar_type(yield_op, Some(dst_ty))?;
                self.reg_types.remove(idx_reg);
                self.summary.simd_loops += 1;
            }
        }
        Ok(())
    }
}
