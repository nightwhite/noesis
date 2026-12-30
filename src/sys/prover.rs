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
    BinAluOp, CmpOp, Function, Operand, ReduceKind, Rhs, ScalarType, Stmt, SysModule, SysType,
    UnaryAluOp,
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
    let mut fn_sigs: HashMap<&str, (&[crate::sys::ast::Param], SysType)> = HashMap::new();
    for f in &module.functions {
        if fn_sigs.contains_key(f.name.as_str()) {
            return Err(ProofError {
                func: f.name.clone(),
                message: format!("duplicate function definition `{}`", f.name),
            });
        }
        fn_sigs.insert(f.name.as_str(), (&f.params, f.ret_type));
    }

    let mut summaries = Vec::with_capacity(module.functions.len());
    for f in &module.functions {
        summaries.push(verify_function(f, &module.cells, &fn_sigs)?);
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
}

impl CmpFact {
    fn mentions_reg(self, r: u32) -> bool {
        match self {
            Self::Lt(a, b) | Self::Le(a, b) => a.mentions_reg(r) || b.mentions_reg(r),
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
    }

    fn kill_all(&mut self, regs: &HashSet<u32>) {
        for &r in regs {
            self.kill_reg(r);
        }
    }

    /// Collects all atoms `u` in the current graph for intersection queries (`sel`).
    fn all_atoms(&self) -> Vec<Atom> {
        let mut atoms = Vec::new();
        for &(u, v) in self.le_edges.iter().chain(self.lt_edges.iter()) {
            if !atoms.contains(&u) {
                atoms.push(u);
            }
            if !atoms.contains(&v) {
                atoms.push(v);
            }
        }
        atoms
    }

    fn prove_le(&self, start: Atom, target: Atom) -> bool {
        if start == target {
            return true;
        }
        if let (Atom::Const(a), Atom::Const(b)) = (start, target) {
            if a <= b {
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

    fn prove_lt(&self, start: Atom, upper: Atom) -> bool {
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

        if let Atom::Reg(idx_reg) = start {
            if let Some(&add_fact) = self.adds.get(&idx_reg) {
                if self.prove_affine_2d(add_fact.lhs, add_fact.rhs, upper)
                    || self.prove_affine_2d(add_fact.rhs, add_fact.lhs, upper)
                {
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
            if !self.prove_lt(col_term, stride_atom) {
                continue;
            }
            for (&prod_reg, cm) in &self.checked_muls {
                if !self.prove_le(Atom::Reg(prod_reg), upper) {
                    continue;
                }
                if self.prove_le(stride_atom, cm.rhs) && self.prove_lt(row_atom, cm.lhs) {
                    return true;
                }
                if self.prove_le(stride_atom, cm.lhs) && self.prove_lt(row_atom, cm.rhs) {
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

/// Verifies the Conservation-of-Span inductive invariant (`base_k + size <= U`, `1 <= size`)
/// for 1 or more lockstep cursors `base_k` sharing `size_reg` inside `while_lt <k>=1 %size_reg`.
fn detect_span_conservation(
    lhs: &Operand,
    rhs: &Operand,
    body: &[Stmt],
    mutated: &HashSet<u32>,
    pre_facts: &ProofFacts,
) -> Option<SpanConservation> {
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

#[derive(Clone)]
struct FnVerifier<'a> {
    func_name: &'a str,
    ret_type: SysType,
    cells: &'a [ReflexCell],
    fn_sigs: &'a HashMap<&'a str, (&'a [crate::sys::ast::Param], SysType)>,
    reg_types: HashMap<u32, SysType>,
    mutable_vars: HashSet<u32>,
    summary: FnProofSummary,
    /// When `Some`, tracks whether each `set %r = val` in a dry-run loop check
    /// preserved `val <= %r` (monotonic non-increasing invariant check).
    monotonic_failed: Option<HashSet<u32>>,
}

fn verify_function<'a>(
    func: &'a Function,
    cells: &'a [ReflexCell],
    fn_sigs: &'a HashMap<&'a str, (&'a [crate::sys::ast::Param], SysType)>,
) -> Result<FnProofSummary, ProofError> {
    let mut reg_types = HashMap::new();
    let mut noalias_mut_slices = 0usize;

    for p in &func.params {
        if reg_types.insert(p.reg, p.ty).is_some() {
            return Err(ProofError {
                func: func.name.clone(),
                message: format!("duplicate parameter register `%{}`", p.reg),
            });
        }
        if matches!(p.ty, SysType::MutSlice(_)) {
            noalias_mut_slices += 1;
        }
    }

    let mut verifier = FnVerifier {
        func_name: &func.name,
        ret_type: func.ret_type,
        cells,
        fn_sigs,
        reg_types,
        mutable_vars: HashSet::new(),
        summary: FnProofSummary {
            name: func.name.clone(),
            ssa_regs: func.params.len(),
            proven_loads: 0,
            proven_stores: 0,
            proven_q8_loads: 0,
            entry_guards: 0,
            simd_loops: 0,
            noalias_mut_slices,
        },
        monotonic_failed: None,
    };

    let mut facts = ProofFacts::default();
    let has_ret = verifier.verify_stmts(&func.body, &mut facts)?;
    if !matches!(func.ret_type, SysType::Void) && !has_ret {
        return Err(ProofError {
            func: func.name.clone(),
            message: format!(
                "non-void function `{}` (`-> {}`) must end with `ret <val>`",
                func.name,
                func.ret_type.display_name()
            ),
        });
    }

    verifier.summary.ssa_regs = verifier.reg_types.len();
    Ok(verifier.summary)
}

impl<'a> FnVerifier<'a> {
    fn err(&self, msg: impl Into<String>) -> ProofError {
        ProofError {
            func: self.func_name.to_string(),
            message: msg.into(),
        }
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
                    .copied()
                    .ok_or_else(|| self.err(format!("use of undefined SSA register `%{r}`")))?;
                match ty {
                    SysType::Scalar(s) => {
                        if let Some(exp) = expected {
                            if s != exp {
                                return Err(self.err(format!(
                                    "register `%{r}` has type `{}`, expected `{}`",
                                    s.name(),
                                    exp.name()
                                )));
                            }
                        }
                        Ok(s)
                    }
                    other => Err(self.err(format!(
                        "register `%{r}` is a slice (`{}`), expected scalar",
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

    fn operand_to_usize_atom(&self, op: &Operand) -> Result<Atom, ProofError> {
        self.operand_scalar_type(op, Some(ScalarType::Usize))?;
        match op {
            Operand::Reg(r) => Ok(Atom::Reg(*r)),
            Operand::IntLit(v) if *v >= 0 => Ok(Atom::Const(*v as u64)),
            _ => Err(self.err("invalid `usize` bound operand")),
        }
    }

    fn verify_stmts(&mut self, stmts: &[Stmt], facts: &mut ProofFacts) -> Result<bool, ProofError> {
        let mut saw_return = false;

        for stmt in stmts {
            match stmt {
                Stmt::GuardLe { lhs, rhs } => {
                    let a = self.operand_to_usize_atom(lhs)?;
                    let b = self.operand_to_usize_atom(rhs)?;
                    facts.add_le(a, b);
                    self.summary.entry_guards += 1;
                }
                Stmt::Var { reg, ty, init } => {
                    if self.reg_types.contains_key(reg) {
                        return Err(
                            self.err(format!("register `%{reg}` already defined before `var`"))
                        );
                    }
                    self.operand_scalar_type(init, Some(*ty))?;
                    self.reg_types.insert(*reg, SysType::Scalar(*ty));
                    self.mutable_vars.insert(*reg);
                    if *ty == ScalarType::Usize {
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
                    let SysType::Scalar(ty) = self.reg_types[reg] else {
                        unreachable!()
                    };
                    self.operand_scalar_type(value, Some(ty))?;
                    if ty == ScalarType::Usize {
                        let val_atom = self.operand_to_usize_atom(value)?;
                        if let Some(ref mut failed) = self.monotonic_failed {
                            if !facts.prove_le(val_atom, Atom::Reg(*reg)) {
                                failed.insert(*reg);
                            }
                        }
                        // Capture any immutable upper bounds of `val_atom` BEFORE killing `reg`
                        let inherited_uppers: Vec<Atom> = facts
                            .all_atoms()
                            .into_iter()
                            .filter(|u| !u.mentions_reg(*reg) && facts.prove_le(val_atom, *u))
                            .collect();
                        let inherited_strict: Vec<Atom> = facts
                            .all_atoms()
                            .into_iter()
                            .filter(|u| !u.mentions_reg(*reg) && facts.prove_lt(val_atom, *u))
                            .collect();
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
                    } else {
                        facts.kill_reg(*reg);
                    }
                }
                Stmt::Store {
                    slice_reg,
                    index,
                    value,
                } => {
                    let slice_ty = self
                        .reg_types
                        .get(slice_reg)
                        .copied()
                        .ok_or_else(|| self.err(format!("undefined slice `%{slice_reg}`")))?;
                    let elem_ty = match slice_ty {
                        SysType::MutSlice(t) => t,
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

                    if self.monotonic_failed.is_none()
                        && !facts.prove_lt(idx_atom, Atom::SliceLen(*slice_reg))
                    {
                        return Err(self.err(format!(
                            "UNPROVEN BOUNDS on `st %{slice_reg} {:?}`: compiler could not prove `index < len(%{slice_reg})` (hint: clamp bound with `min`, `guard <=`, or `for_range`)",
                            index
                        )));
                    }
                    self.summary.proven_stores += 1;
                }
                Stmt::Prefetch { slice_reg, index } => {
                    let sty = self
                        .reg_types
                        .get(slice_reg)
                        .copied()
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
                    if self.reg_types.contains_key(idx_reg) {
                        return Err(self.err(format!(
                            "SSA violation: loop register `%{idx_reg}` redefines an existing register"
                        )));
                    }
                    let _start_atom = self.operand_to_usize_atom(start)?;
                    let end_atom = self.operand_to_usize_atom(end)?;
                    self.reg_types
                        .insert(*idx_reg, SysType::Scalar(ScalarType::Usize));
                    if *parallel {
                        self.summary.simd_loops += 1;
                    }

                    let mut mutated = HashSet::new();
                    collect_mutated_regs(body, &mut mutated);
                    if let Some(ref mut failed) = self.monotonic_failed {
                        failed.extend(mutated.iter().copied());
                    }

                    let mut inner_facts = facts.clone();
                    inner_facts.kill_all(&mutated);
                    inner_facts.add_lt(Atom::Reg(*idx_reg), end_atom);
                    self.verify_stmts(body, &mut inner_facts)?;

                    facts.kill_all(&mutated);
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
                    if let Some(ref mut failed) = self.monotonic_failed {
                        failed.extend(mutated.iter().copied());
                    }

                    // Check Conservation-of-Span invariant: `base + size <= U` with `1 <= size`
                    let span_inv = if common == ScalarType::Usize {
                        detect_span_conservation(lhs, rhs, body, &mutated, facts)
                    } else {
                        None
                    };

                    // Compute immutable upper bounds `Reg(m) <= U` that hold before entering `while_lt`
                    let mut candidates: HashMap<u32, Vec<Atom>> = HashMap::new();
                    if common == ScalarType::Usize {
                        let all_atoms = facts.all_atoms();
                        for &m in &mutated {
                            if self.reg_types.get(&m) == Some(&SysType::Scalar(ScalarType::Usize)) {
                                let uppers: Vec<Atom> = all_atoms
                                    .iter()
                                    .copied()
                                    .filter(|u| {
                                        !u.mentions_any(&mutated)
                                            && facts.prove_le(Atom::Reg(m), *u)
                                    })
                                    .collect();
                                if !uppers.is_empty() {
                                    candidates.insert(m, uppers);
                                }
                            }
                        }
                    }

                    // Fixed-point refinement: retain ONLY candidates `m` that are inductively
                    // monotonically non-increasing (`new_val <= m`) across the loop body!
                    loop {
                        if candidates.is_empty() {
                            break;
                        }
                        let mut probe_facts = facts.clone();
                        probe_facts.kill_all(&mutated);
                        for (&m, uppers) in &candidates {
                            for &u in uppers {
                                probe_facts.add_le(Atom::Reg(m), u);
                            }
                        }
                        if let Some(ref sc) = span_inv {
                            for &(base_r, mid_r) in &sc.cursor_mid_pairs {
                                for &u in &sc.uppers {
                                    probe_facts.add_lt(Atom::Reg(base_r), u);
                                    probe_facts.add_lt(Atom::Reg(mid_r), u);
                                }
                            }
                        }
                        if common == ScalarType::Usize {
                            let la = self.operand_to_usize_atom(lhs)?;
                            let ba = self.operand_to_usize_atom(rhs)?;
                            probe_facts.add_lt(la, ba);
                        }
                        let mut probe_verifier = self.clone();
                        probe_verifier.monotonic_failed = Some(HashSet::new());
                        probe_verifier.verify_stmts(body, &mut probe_facts)?;
                        let failed = probe_verifier.monotonic_failed.unwrap();
                        let prev_len = candidates.len();
                        candidates.retain(|m, _| !failed.contains(m));
                        if candidates.len() == prev_len {
                            break;
                        }
                    }

                    // Final authoritative verification pass using ONLY proven inductive invariants!
                    let mut loop_facts = facts.clone();
                    loop_facts.kill_all(&mutated);
                    for (&m, uppers) in &candidates {
                        for &u in uppers {
                            loop_facts.add_le(Atom::Reg(m), u);
                        }
                    }
                    if let Some(ref sc) = span_inv {
                        for &(base_r, mid_r) in &sc.cursor_mid_pairs {
                            for &u in &sc.uppers {
                                loop_facts.add_lt(Atom::Reg(base_r), u);
                                loop_facts.add_lt(Atom::Reg(mid_r), u);
                            }
                        }
                    }
                    if common == ScalarType::Usize {
                        let la = self.operand_to_usize_atom(lhs)?;
                        let ba = self.operand_to_usize_atom(rhs)?;
                        loop_facts.add_lt(la, ba);
                    }
                    self.verify_stmts(body, &mut loop_facts)?;

                    // After loop exit, all mutated vars lose transient facts except proven invariants
                    facts.kill_all(&mutated);
                    for (&m, uppers) in &candidates {
                        for &u in uppers {
                            facts.add_le(Atom::Reg(m), u);
                        }
                    }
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
                    let mut then_facts = facts.clone();
                    if let Operand::Reg(cr) = cond {
                        if let Some(&fact) = facts.bool_facts.get(cr) {
                            match fact {
                                CmpFact::Lt(a, b) => then_facts.add_lt(a, b),
                                CmpFact::Le(a, b) => then_facts.add_le(a, b),
                            }
                        }
                    }
                    let r1 = self.verify_stmts(then_body, &mut then_facts)?;
                    let mut else_facts = facts.clone();
                    let r2 = if !else_body.is_empty() {
                        self.verify_stmts(else_body, &mut else_facts)?
                    } else {
                        false
                    };
                    let mut mutated = HashSet::new();
                    collect_mutated_regs(then_body, &mut mutated);
                    collect_mutated_regs(else_body, &mut mutated);
                    facts.kill_all(&mutated);

                    if r1 && r2 {
                        saw_return = true;
                    }
                }
                Stmt::Return(opt_op) => {
                    match (self.ret_type, opt_op) {
                        (SysType::Void, None) => {}
                        (SysType::Void, Some(_)) => {
                            return Err(self.err("`void` function cannot return a value"));
                        }
                        (SysType::Scalar(exp), Some(op)) => {
                            self.operand_scalar_type(op, Some(exp))?;
                        }
                        (_, None) => {
                            return Err(self.err(format!(
                                "expected return operand of type `{}`",
                                self.ret_type.display_name()
                            )));
                        }
                        (other, _) => {
                            return Err(self.err(format!(
                                "returning slice type `{}` is forbidden (mutate caller `mut<T>` arena instead)",
                                other.display_name()
                            )));
                        }
                    }
                    saw_return = true;
                }
                Stmt::Let { reg, ty, rhs } => {
                    if self.reg_types.contains_key(reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{reg}` assigned more than once"
                        )));
                    }
                    self.verify_rhs(*reg, *ty, rhs, facts)?;
                    self.reg_types.insert(*reg, SysType::Scalar(*ty));
                }
            }
        }

        Ok(saw_return)
    }

    fn verify_rhs(
        &mut self,
        dst_reg: u32,
        dst_ty: ScalarType,
        rhs: &Rhs,
        facts: &mut ProofFacts,
    ) -> Result<(), ProofError> {
        match rhs {
            Rhs::Const(op) => {
                self.operand_scalar_type(op, Some(dst_ty))?;
                if dst_ty == ScalarType::Usize {
                    let a = self.operand_to_usize_atom(op)?;
                    facts.add_eq(Atom::Reg(dst_reg), a);
                }
            }
            Rhs::Len(slice_reg) => {
                if dst_ty != ScalarType::Usize {
                    return Err(self.err("`len` result must be bound to `:usize`"));
                }
                let sty = self
                    .reg_types
                    .get(slice_reg)
                    .copied()
                    .ok_or_else(|| self.err(format!("undefined register `%{slice_reg}`")))?;
                if sty.slice_elem().is_none() {
                    return Err(self.err(format!("`len` operand `%{slice_reg}` is not a slice")));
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
                        BinAluOp::Mul => {
                            facts.muls.insert(dst_reg, PairFact { lhs: aa, rhs: ba });
                        }
                        BinAluOp::Add => {
                            facts.adds.insert(dst_reg, PairFact { lhs: aa, rhs: ba });
                            // Check `x + 1 <= upper` whenever `x < upper`!
                            if ba == Atom::Const(1) {
                                let uppers: Vec<Atom> = facts
                                    .all_atoms()
                                    .into_iter()
                                    .filter(|&u| facts.prove_lt(aa, u))
                                    .collect();
                                for u in uppers {
                                    facts.add_le(Atom::Reg(dst_reg), u);
                                }
                            } else if aa == Atom::Const(1) {
                                let uppers: Vec<Atom> = facts
                                    .all_atoms()
                                    .into_iter()
                                    .filter(|&u| facts.prove_lt(ba, u))
                                    .collect();
                                for u in uppers {
                                    facts.add_le(Atom::Reg(dst_reg), u);
                                }
                            }
                            // Check Divide-and-Conquer Midpoint Theorem (`lo + ((hi - lo) >> 1) < hi`)
                            facts.try_record_midpoint(dst_reg, aa, ba);
                        }
                        BinAluOp::Sub => {
                            facts.subs.insert(dst_reg, PairFact { lhs: aa, rhs: ba });
                        }
                        BinAluOp::Shr => {
                            if let (Atom::Reg(src_r), Atom::Const(shift)) = (aa, ba) {
                                if (1..64).contains(&shift) {
                                    facts.halves.insert(dst_reg, src_r);
                                    facts.add_le(Atom::Reg(dst_reg), Atom::Reg(src_r));
                                }
                            }
                        }
                        BinAluOp::Div => {
                            if let (Atom::Reg(src_r), Atom::Const(divisor)) = (aa, ba) {
                                if divisor >= 2 {
                                    facts.halves.insert(dst_reg, src_r);
                                    facts.add_le(Atom::Reg(dst_reg), Atom::Reg(src_r));
                                }
                            }
                        }
                        BinAluOp::Rem => {
                            if let Atom::Const(c) = ba {
                                if c > 0 {
                                    facts.add_lt(Atom::Reg(dst_reg), Atom::Const(c));
                                }
                            }
                        }
                        BinAluOp::And => {
                            if let Atom::Const(mask) = ba {
                                facts.add_le(Atom::Reg(dst_reg), Atom::Const(mask));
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
                        _ => {}
                    }
                }
            }
            Rhs::Select(c, t_op, f_op) => {
                self.operand_scalar_type(c, Some(ScalarType::Bool))?;
                self.operand_scalar_type(t_op, Some(dst_ty))?;
                self.operand_scalar_type(f_op, Some(dst_ty))?;
                if dst_ty == ScalarType::Usize {
                    let ta = self.operand_to_usize_atom(t_op)?;
                    let fa = self.operand_to_usize_atom(f_op)?;
                    let all = facts.all_atoms();
                    for u in all {
                        if facts.prove_lt(ta, u) && facts.prove_lt(fa, u) {
                            facts.add_lt(Atom::Reg(dst_reg), u);
                        } else if facts.prove_le(ta, u) && facts.prove_le(fa, u) {
                            facts.add_le(Atom::Reg(dst_reg), u);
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
                let sty = self
                    .reg_types
                    .get(slice_reg)
                    .copied()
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
                if self.monotonic_failed.is_none()
                    && !facts.prove_lt(idx_atom, Atom::SliceLen(*slice_reg))
                {
                    return Err(self.err(format!(
                        "UNPROVEN BOUNDS on `ld %{slice_reg} {:?}`: compiler could not prove `index < len(%{slice_reg})` (hint: clamp bound with `min`, `guard <=`, `for_range`, or `while_lt`)",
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
                if self.monotonic_failed.is_none() {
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
            Rhs::Call { callee, args } => {
                let &(params, ret_ty) = self
                    .fn_sigs
                    .get(callee.as_str())
                    .ok_or_else(|| self.err(format!("call to undefined function `{callee}`")))?;
                if ret_ty != SysType::Scalar(dst_ty) {
                    return Err(self.err(format!(
                        "callee `{callee}` returns `{}`, expected `{}`",
                        ret_ty.display_name(),
                        dst_ty.name()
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
                for (arg, param) in args.iter().zip(params.iter()) {
                    match param.ty {
                        SysType::Scalar(s) => {
                            self.operand_scalar_type(arg, Some(s))?;
                        }
                        SysType::RoSlice(elem) => {
                            let r = arg
                                .as_reg()
                                .ok_or_else(|| self.err("slice argument must be a register"))?;
                            let actual = self.reg_types.get(&r).copied().ok_or_else(|| {
                                self.err(format!("undefined slice register `%{r}`"))
                            })?;
                            if actual.slice_elem() != Some(elem) {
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
                            let actual = self.reg_types.get(&r).copied().ok_or_else(|| {
                                self.err(format!("undefined slice register `%{r}`"))
                            })?;
                            if actual != SysType::MutSlice(elem) {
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
                if self.reg_types.contains_key(idx_reg) {
                    return Err(self.err(format!(
                        "SSA violation: reduce index `%{idx_reg}` redefines existing register"
                    )));
                }
                self.operand_scalar_type(init, Some(dst_ty))?;
                let count_atom = self.operand_to_usize_atom(count)?;

                self.reg_types
                    .insert(*idx_reg, SysType::Scalar(ScalarType::Usize));
                let mut inner_facts = facts.clone();
                inner_facts.add_lt(Atom::Reg(*idx_reg), count_atom);
                self.verify_stmts(body, &mut inner_facts)?;
                self.operand_scalar_type(yield_op, Some(dst_ty))?;
                self.summary.simd_loops += 1;
            }
        }
        Ok(())
    }
}
