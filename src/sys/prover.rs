//! Compile-Time Type Checker, Linear Capability Alias Verifier, Octagon/Presburger Bounds
//! Prover, Cross-Function Contract Checker, and Linear `own<T>` Ownership Verifier.
//!
//! In Noesis `!N2`, there is NO `unsafe` keyword and ZERO runtime bounds checks on `ld`/`st`.
//! Every memory access, function `requires`/`ensures` contract, and linear `own<T>` ownership
//! lifecycle is mathematically discharged at compile time via:
//! - Relational $\mathbb{Z}$-Octagon Abstract Domain (`±x ± y <= c`, transitive offset chains,
//!   sliding windows, backward steps, branch `join`, loop `widen`, `is_unsat`, counterexamples)
//! - 2D overflow-checked & strided affine linear indexing (`a*i + b*j + c < len`)
//! - Cross-function `requires` / `ensures` Hoare-style contracts
//! - Linear move-only `own<T>` ownership (zero leaks, zero double-frees, zero use-after-move)
//! - Inductive monotonic loop invariants & divide-and-conquer midpoint bounds

#[path = "octagon.rs"]
pub mod octagon;

use std::collections::{BTreeMap, HashMap, HashSet};

use self::octagon::{CounterexampleWitness, OctTerm, OctVar, OctagonDomain};
use crate::ir::ReflexCell;
use crate::sys::ast::{
    is_valid_align, is_valid_ident, is_valid_simd_spec, BinAluOp, CmpOp, ContractClause,
    ContractCmp, ContractExpr, Function, Operand, Param, ReduceKind, Rhs, ScalarType, SchemaDef,
    SimdBinOp, Stmt, SysModule, SysType, UnaryAluOp,
};

/// Structural path step locating a statement inside a [`Function`]'s executable body
/// so diagnostics can resolve exact 1-based source line numbers without modifying `ast.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StmtPathStep {
    /// Statement index within the current block (`Function::executable_body()` at top level).
    Stmt(usize),
    /// Inside `Stmt::ForRange { body, .. }` or `Stmt::WhileLt { body, .. }`.
    LoopBody,
    /// Inside `Stmt::If { then_body, .. }`.
    IfThen,
    /// Inside `Stmt::If { else_body, .. }`.
    IfElse,
    /// Inside `Stmt::Let { rhs: Rhs::Reduce { body, .. }, .. }`.
    ReduceBody,
}

/// Memory operation kind for `E3001` slice bounds failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundsOpKind {
    Load,
    Store,
    VLoad,
    VStore,
}

/// Symbolic atom representation exposed for diagnostic patch synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagAtom {
    Reg(u32),
    Const(u64),
    SliceLen(u32),
}

/// Which dimension of a `q8_ld` reflex cell access failed bounds verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8Axis {
    Row,
    Col,
}

/// Structured context when a failing index is a 2D affine expression (`row * stride + col`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Affine2dContext {
    pub row: DiagAtom,
    pub stride: DiagAtom,
    pub col: DiagAtom,
    /// Existing `mul_checked` register matching `(row_bound, stride)` if already present.
    pub existing_checked_mul: Option<u32>,
    /// True if `col < stride` is already proven in the prover.
    pub col_lt_stride_proven: bool,
}

/// Structured context when a failing slice was created by `split_mut`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitOriginContext {
    pub src_reg: u32,
    pub mid: DiagAtom,
    pub is_left: bool,
    pub split_stmt_path: Vec<StmtPathStep>,
    pub src_len_reg: Option<u32>,
}

/// Substituted contract obligation at a `call`, `ret`, or early-exit guard site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubstContractObligation {
    Cmp {
        op: ContractCmp,
        lhs: DiagAtom,
        rhs: DiagAtom,
        lhs_len_reg: Option<u32>,
        rhs_len_reg: Option<u32>,
        rhs_ge_one: bool,
    },
    Pow2 {
        target: DiagAtom,
        known_len_reg: Option<u32>,
    },
}

/// Classification of linear `own<T>` ownership violations (`E3006`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnershipViolationKind {
    LeakAtRet,
    LeakAtFnExit,
    LeakInIfThen,
    LeakInIfElse,
    LeakInLoop,
    LeakAtEarlyExit,
    DoubleFree,
    UseAfterFree,
    UseAfterMove,
    BranchDivergent,
    LoopConsumption,
    DanglingBorrow,
}

/// Structured failure detail attached to [`ProofError`] for v2 JSON diagnostics
/// and 1-turn automated self-healing patch synthesis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofFailureDetail {
    /// `E3001`: Unproven slice bounds on `ld`, `st`, `v_load`, or `v_store`.
    BoundsSlice {
        op: BoundsOpKind,
        slice_reg: u32,
        index: DiagAtom,
        lanes: u16,
        known_len_reg: Option<u32>,
        missing_pow2: Option<(DiagAtom, u32)>,
        add_const_base: Option<(DiagAtom, u64)>,
        affine_2d: Option<Affine2dContext>,
        split_origin: Option<SplitOriginContext>,
        len_ge_offset: bool,
        in_reduce: bool,
        has_live_owners: bool,
    },
    /// `E3001`: Unproven `q8_ld ~cell row col` bounds.
    BoundsQ8 {
        cell_id: u16,
        axis: Q8Axis,
        row: DiagAtom,
        col: DiagAtom,
        rows: u16,
        cols: u16,
        row_unproven: bool,
        col_unproven: bool,
        in_reduce: bool,
        has_live_owners: bool,
    },
    /// `E3005`: Caller violated one or more `requires` preconditions on `call`.
    ContractRequires {
        callee: String,
        clauses: Vec<SubstContractObligation>,
        has_live_owners: bool,
    },
    /// `E3005`: Callee violated an `ensures` postcondition at `ret` or early-exit guard.
    ContractEnsures {
        obligation: SubstContractObligation,
        is_early_exit: bool,
        early_exit_op: Option<String>,
        ret_reg: Option<u32>,
        ret_const: Option<u64>,
        ret_is_own: bool,
        clause: ContractClause,
    },
    /// `E3004`: Attempted mutation (`st` / `v_store` / `col_mut`) of read-only slice/table.
    ReadOnlyMutation { slice_reg: u32, is_soa_table: bool },
    /// `E3002`: Linear mutable aliasing violation.
    LinearAlias {
        callee: Option<String>,
        aliased_reg: u32,
        is_call_self_alias: bool,
    },
    /// `E3006`: Linear `own<T>` ownership violation.
    Ownership {
        kind: OwnershipViolationKind,
        regs: Vec<u32>,
        moved_to: Option<u32>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofError {
    pub func: String,
    pub message: String,
    /// Concrete violating integer assignment extracted by the Octagon/Presburger prover
    /// (populated for all `E3001` bounds failures and `E3005` contract violations).
    pub witness: Option<BTreeMap<String, i128>>,
    /// Structural path to the failing statement inside `Function::executable_body()`.
    pub stmt_path: Vec<StmtPathStep>,
    /// Structured failure context used by `src/sys/diag.rs` to synthesize minimal patches.
    pub detail: Option<Box<ProofFailureDetail>>,
}

impl ProofError {
    pub fn new(func: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            func: func.into(),
            message: message.into(),
            witness: None,
            stmt_path: Vec::new(),
            detail: None,
        }
    }

    pub fn with_witness(mut self, witness: BTreeMap<String, i128>) -> Self {
        self.witness = Some(witness);
        self
    }

    pub fn with_path(mut self, stmt_path: Vec<StmtPathStep>) -> Self {
        self.stmt_path = stmt_path;
        self
    }

    pub fn with_detail(mut self, detail: ProofFailureDetail) -> Self {
        self.detail = Some(Box::new(detail));
        self
    }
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

#[derive(Clone)]
struct FnSig<'a> {
    params: Vec<Param>,
    ret_type: SysType,
    requires: Vec<&'a ContractClause>,
    ensures: Vec<&'a ContractClause>,
}

fn validate_contract_expr(
    func: &Function,
    param_map: &HashMap<u32, &SysType>,
    expr: &ContractExpr,
    allow_ret: bool,
) -> Result<(), ProofError> {
    let err = |msg: String| ProofError::new(func.name.clone(), msg);
    match expr {
        ContractExpr::Param(r) => {
            let ty = param_map.get(r).ok_or_else(|| {
                err(format!(
                    "contract references undefined parameter register `%{r}`"
                ))
            })?;
            if **ty != SysType::Scalar(ScalarType::Usize) {
                return Err(err(format!(
                    "contract parameter `%{r}` has type `{}`, expected `usize`",
                    ty.display_name()
                )));
            }
            Ok(())
        }
        ContractExpr::Len(r) => {
            let ty = param_map.get(r).ok_or_else(|| {
                err(format!(
                    "contract `len(%{r})` references undefined parameter register `%{r}`"
                ))
            })?;
            if !ty.has_len() {
                return Err(err(format!(
                    "contract `len(%{r})` invalid for non-buffer type `{}`",
                    ty.display_name()
                )));
            }
            Ok(())
        }
        ContractExpr::IntLit(_) => Ok(()),
        ContractExpr::RetVal => {
            if !allow_ret {
                return Err(err(
                    "`ret` is only valid in `ensures` clauses, not `requires`".to_string(),
                ));
            }
            if func.ret_type != SysType::Scalar(ScalarType::Usize) {
                return Err(err(format!(
                    "`ensures` clause referencing `ret` requires `-> usize` return type, got `{}`",
                    func.ret_type.display_name()
                )));
            }
            Ok(())
        }
        ContractExpr::RetLen => {
            if !allow_ret {
                return Err(err(
                    "`len(ret)` is only valid in `ensures` clauses, not `requires`".to_string(),
                ));
            }
            if !matches!(func.ret_type, SysType::Own(_)) {
                return Err(err(format!(
                    "`ensures` clause referencing `len(ret)` requires `-> own<T>` return type, got `{}`",
                    func.ret_type.display_name()
                )));
            }
            Ok(())
        }
    }
}

fn validate_contract_clause(
    func: &Function,
    param_map: &HashMap<u32, &SysType>,
    clause: &ContractClause,
    is_ensures: bool,
) -> Result<(), ProofError> {
    match clause {
        ContractClause::Cmp { lhs, rhs, .. } => {
            validate_contract_expr(func, param_map, lhs, is_ensures)?;
            validate_contract_expr(func, param_map, rhs, is_ensures)?;
            if is_ensures
                && !matches!(lhs, ContractExpr::RetVal | ContractExpr::RetLen)
                && !matches!(rhs, ContractExpr::RetVal | ContractExpr::RetLen)
            {
                return Err(ProofError::new(
                    func.name.clone(),
                    format!("`ensures` clause `{clause}` must constrain `ret` or `len(ret)`"),
                ));
            }
            Ok(())
        }
        ContractClause::Pow2(expr) => {
            validate_contract_expr(func, param_map, expr, is_ensures)?;
            if is_ensures && !matches!(expr, ContractExpr::RetVal | ContractExpr::RetLen) {
                return Err(ProofError::new(
                    func.name.clone(),
                    "`ensures pow2` must constrain `ret` or `len(ret)`",
                ));
            }
            Ok(())
        }
    }
}

pub fn verify_sys_module(module: &SysModule) -> Result<ProofCertificate, ProofError> {
    let mut schemas: HashMap<&str, &SchemaDef> = HashMap::new();
    for s in &module.schemas {
        if !is_valid_ident(&s.name) {
            return Err(ProofError::new(
                format!("schema {}", s.name),
                format!("invalid schema identifier `{}`", s.name),
            ));
        }
        if schemas.contains_key(s.name.as_str()) {
            return Err(ProofError::new(
                format!("schema {}", s.name),
                format!("duplicate schema definition `{}`", s.name),
            ));
        }
        if let Some(a) = s.align {
            if !is_valid_align(a) {
                return Err(ProofError::new(
                    format!("schema {}", s.name),
                    format!(
                        "unsupported alignment `align({a})` on schema `{}` (supported: 16, 32, 64)",
                        s.name
                    ),
                ));
            }
        }
        if s.fields.is_empty() {
            return Err(ProofError::new(
                format!("schema {}", s.name),
                format!("schema `{}` must declare at least one field", s.name),
            ));
        }
        let mut seen_fields = HashSet::new();
        for fld in &s.fields {
            if !is_valid_ident(&fld.name) {
                return Err(ProofError::new(
                    format!("schema {}", s.name),
                    format!("invalid field identifier `{}`", fld.name),
                ));
            }
            if !seen_fields.insert(fld.name.as_str()) {
                return Err(ProofError::new(
                    format!("schema {}", s.name),
                    format!("duplicate field `{}` in schema `{}`", fld.name, s.name),
                ));
            }
        }
        schemas.insert(s.name.as_str(), s);
    }

    let mut fn_sigs: HashMap<&str, FnSig<'_>> = HashMap::new();
    for f in &module.functions {
        if fn_sigs.contains_key(f.name.as_str()) {
            return Err(ProofError::new(
                f.name.clone(),
                format!("duplicate function definition `{}`", f.name),
            ));
        }
        let mut param_map: HashMap<u32, &SysType> = HashMap::new();
        for p in &f.params {
            if param_map.insert(p.reg, &p.ty).is_some() {
                return Err(ProofError::new(
                    f.name.clone(),
                    format!("duplicate parameter register `%{}`", p.reg),
                ));
            }
            match &p.ty {
                SysType::SoaRo(sname) | SysType::SoaMut(sname) => {
                    if !schemas.contains_key(sname.as_str()) {
                        return Err(ProofError::new(
                            f.name.clone(),
                            format!(
                                "undefined schema `{sname}` in parameter `%{}` (`{}`)",
                                p.reg,
                                p.ty.display_name()
                            ),
                        ));
                    }
                }
                SysType::Vec(_, _) => {
                    return Err(ProofError::new(
                        f.name.clone(),
                        format!(
                            "parameter `%{}` has SIMD vector type `{}` (SIMD `vec<T, L>` is a local register type; pass `ro<T>`/`mut<T>` slices across function boundaries)",
                            p.reg,
                            p.ty.display_name()
                        ),
                    ));
                }
                SysType::Void => {
                    return Err(ProofError::new(
                        f.name.clone(),
                        format!("parameter `%{}` cannot have type `void`", p.reg),
                    ));
                }
                _ => {}
            }
        }
        if !matches!(
            f.ret_type,
            SysType::Void | SysType::Scalar(_) | SysType::Res(_, _) | SysType::Own(_)
        ) {
            return Err(ProofError::new(
                f.name.clone(),
                format!(
                    "returning slice/soa/arena/vec type `{}` is forbidden (mutate caller `mut<T>`, `soa_mut<S>`, or `arena`, or return a scalar/`res`/`own<T>` instead)",
                    f.ret_type.display_name()
                ),
            ));
        }

        let requires = f.requires_clauses();
        let ensures = f.ensures_clauses();
        for &c in &requires {
            validate_contract_clause(f, &param_map, c, false)?;
        }
        for &c in &ensures {
            validate_contract_clause(f, &param_map, c, true)?;
        }

        fn_sigs.insert(
            f.name.as_str(),
            FnSig {
                params: f.params.clone(),
                ret_type: f.ret_type.clone(),
                requires,
                ensures,
            },
        );
    }

    for ext in &module.extern_fns {
        if !is_valid_ident(&ext.name) {
            return Err(ProofError::new(
                format!("extern fn {}", ext.name),
                format!("invalid extern function identifier `{}`", ext.name),
            ));
        }
        if fn_sigs.contains_key(ext.name.as_str()) {
            return Err(ProofError::new(
                ext.name.clone(),
                format!("duplicate function or extern declaration `{}`", ext.name),
            ));
        }
        let mut params = Vec::with_capacity(ext.params.len());
        for (idx, ty) in ext.params.iter().enumerate() {
            if !matches!(
                ty,
                SysType::Scalar(_) | SysType::RoSlice(_) | SysType::MutSlice(_)
            ) {
                return Err(ProofError::new(
                    ext.name.clone(),
                    format!(
                        "unsupported extern fn parameter type `{}` (expected scalar, `ro<T>`, or `mut<T>`)",
                        ty.display_name()
                    ),
                ));
            }
            params.push(Param {
                reg: idx as u32,
                ty: ty.clone(),
            });
        }
        let ret_type = match ext.ret_ty {
            Some(s) => SysType::Scalar(s),
            None => SysType::Void,
        };
        fn_sigs.insert(
            ext.name.as_str(),
            FnSig {
                params,
                ret_type,
                requires: Vec::new(),
                ensures: Vec::new(),
            },
        );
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

    fn to_oct_term(self) -> OctTerm {
        match self {
            Self::Reg(r) => OctTerm::Var(OctVar::Reg(r)),
            Self::SliceLen(r) => OctTerm::Var(OctVar::SliceLen(r)),
            Self::Const(c) => OctTerm::Const(i128::from(c)),
        }
    }

    fn to_oct_var(self) -> Option<OctVar> {
        match self {
            Self::Reg(r) => Some(OctVar::Reg(r)),
            Self::SliceLen(r) => Some(OctVar::SliceLen(r)),
            Self::Const(_) => None,
        }
    }

    fn to_diag_atom(self) -> DiagAtom {
        match self {
            Self::Reg(r) => DiagAtom::Reg(r),
            Self::Const(c) => DiagAtom::Const(c),
            Self::SliceLen(r) => DiagAtom::SliceLen(r),
        }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DagExpr {
    Add(Atom, Atom),
    Sub(Atom, Atom),
    Mul(Atom, Atom),
    AddConst(Atom, u64),
    ShlConst(Atom, u64),
    DivConst(Atom, u64),
}

#[derive(Debug, Clone)]
struct ProofFacts {
    /// Primary relational $\mathbb{Z}$-Octagon abstract domain (`non_negative_default = true`).
    oct: OctagonDomain,
    /// Constants referenced in comparisons/guards (used for loop candidate enumeration).
    known_consts: Vec<u64>,
    bool_facts: HashMap<u32, CmpFact>,
    checked_muls: HashMap<u32, PairFact>,
    muls: HashMap<u32, PairFact>,
    adds: HashMap<u32, PairFact>,
    subs: HashMap<u32, PairFact>,
    /// Maps `%half_reg -> %diff_reg` when `%half = %diff >> k` (`k >= 1`) or `%diff / c` (`c >= 2`).
    halves: HashMap<u32, u32>,
    /// Maps `%q -> (num, d)` when `%q = div num d` (`d >= 1`) or `%q = shr num s` (`d = 1 << s`).
    div_consts: HashMap<u32, (Atom, u64)>,
    /// Maps `%p -> (base, s)` when `%p = shl base k` (`s = 1 << k`).
    shl_consts: HashMap<u32, (Atom, u64)>,
    /// Atoms proven to be power-of-two (`x >= 1 && (x & (x - 1)) == 0`).
    pow2_atoms: HashSet<Atom>,
    /// Maps `%dst -> (cap, mask_reg)` when `%dst = and _ %mask_reg` and `%mask_reg = sub cap 1`
    /// without `pow2(cap)` proven yet (enables surgical `guard_pow2` diagnostics & patches).
    unproven_bitmask_pow2: HashMap<u32, (Atom, u32)>,
    /// Maps `%dst -> (base, k)` when `%dst = add base k` (`k >= 0`, including `const` copies with `k == 0`).
    direct_add_const: HashMap<u32, (Atom, u64)>,
    /// Registers created via `add base K` (`K >= 1`) whose overflow-freedom has NOT yet been proven.
    unguarded_add_const: HashSet<u32>,
}

impl Default for ProofFacts {
    fn default() -> Self {
        Self {
            oct: OctagonDomain::new_non_negative(),
            known_consts: vec![0, 1],
            bool_facts: HashMap::new(),
            checked_muls: HashMap::new(),
            muls: HashMap::new(),
            adds: HashMap::new(),
            subs: HashMap::new(),
            halves: HashMap::new(),
            div_consts: HashMap::new(),
            shl_consts: HashMap::new(),
            pow2_atoms: HashSet::new(),
            unproven_bitmask_pow2: HashMap::new(),
            direct_add_const: HashMap::new(),
            unguarded_add_const: HashSet::new(),
        }
    }
}

impl ProofFacts {
    fn note_atom(&mut self, a: Atom) {
        if let Atom::Const(c) = a {
            if !self.known_consts.contains(&c) {
                self.known_consts.push(c);
            }
        }
    }

    fn add_le(&mut self, a: Atom, b: Atom) {
        self.note_atom(a);
        self.note_atom(b);
        self.oct.assert_le_term(a.to_oct_term(), b.to_oct_term(), 0);
        self.materialize_safe_adds();
    }

    fn add_lt(&mut self, a: Atom, b: Atom) {
        self.note_atom(a);
        self.note_atom(b);
        self.oct.assert_lt_term(a.to_oct_term(), b.to_oct_term());
        self.materialize_safe_adds();
    }

    fn add_eq(&mut self, a: Atom, b: Atom) {
        self.note_atom(a);
        self.note_atom(b);
        self.oct.assert_eq_term(a.to_oct_term(), b.to_oct_term(), 0);
        self.materialize_safe_adds();
    }

    fn add_pow2(&mut self, a: Atom) {
        self.note_atom(a);
        self.pow2_atoms.insert(a);
        self.add_le(Atom::Const(1), a);
    }

    fn has_const_add_offset(&self, a: Atom) -> bool {
        self.decompose_add_const(a).iter().any(|&(_, k)| k >= 1)
    }

    /// Checks whether `base + k` is provably free of `usize` wraparound in the current Octagon.
    fn proves_add_no_overflow(&self, base: Atom, k: u64) -> bool {
        if k == 0 || self.oct.is_unsat() {
            return true;
        }
        match base {
            Atom::Const(b) => b.checked_add(k).is_some(),
            Atom::Reg(r) => self.oct.proves_add_no_overflow(OctVar::Reg(r), k),
            Atom::SliceLen(r) => self.oct.proves_add_no_overflow(OctVar::SliceLen(r), k),
        }
    }

    /// Materializes any pending `direct_add_const` equations `%dst == base + k` whose
    /// overflow-freedom has now become provable in the Octagon domain!
    fn materialize_safe_adds(&mut self) {
        if self.unguarded_add_const.is_empty() || self.oct.is_unsat() {
            return;
        }
        loop {
            let mut promoted = Vec::new();
            for &r in &self.unguarded_add_const {
                if let Some(&(base, k)) = self.direct_add_const.get(&r) {
                    if self.proves_add_no_overflow(base, k) {
                        promoted.push((r, base, k));
                    }
                }
            }
            if promoted.is_empty() {
                break;
            }
            for (r, base, k) in promoted {
                self.unguarded_add_const.remove(&r);
                self.oct.assert_eq_term(
                    OctTerm::Var(OctVar::Reg(r)),
                    base.to_oct_term(),
                    i128::from(k),
                );
            }
        }
    }

    /// Records a guarded `add_const` chain as overflow-free inside the Octagon.
    fn establish_add_const_chain(&mut self, a: Atom) {
        let mut curr = a;
        for _ in 0..16 {
            let Atom::Reg(r) = curr else {
                break;
            };
            let Some(&(parent, k)) = self.direct_add_const.get(&r) else {
                break;
            };
            self.unguarded_add_const.remove(&r);
            self.oct.assert_eq_term(
                OctTerm::Var(OctVar::Reg(r)),
                parent.to_oct_term(),
                i128::from(k),
            );
            curr = parent;
        }
    }

    /// Guarded `a <= b` (from `guard <=` or `if_cond` branch): when `a` decomposes to
    /// `base + k` (`k >= 1`) and `b` is not an `add_const`, codegen enforces `r_noovf && (a <= b)`,
    /// establishing the exact non-overflowing Octagon equation `a == base + k` and `a <= b`!
    fn add_le_guarded(&mut self, a: Atom, b: Atom) {
        self.note_atom(a);
        self.note_atom(b);
        if !self.has_const_add_offset(b) && self.has_const_add_offset(a) {
            self.establish_add_const_chain(a);
        }
        self.oct.assert_le_term(a.to_oct_term(), b.to_oct_term(), 0);
        self.materialize_safe_adds();
    }

    /// Guarded `a < b` (from `if_cond` or `while_lt`): establishes `a == base + k` and `a < b`
    /// in the Octagon domain when `a` is a guarded `add_const` and `b` is not an `add_const`.
    fn add_lt_guarded(&mut self, a: Atom, b: Atom) {
        self.note_atom(a);
        self.note_atom(b);
        if !self.has_const_add_offset(b) && self.has_const_add_offset(a) {
            self.establish_add_const_chain(a);
        }
        self.oct.assert_lt_term(a.to_oct_term(), b.to_oct_term());
        self.materialize_safe_adds();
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
        if self.oct.is_unsat() {
            return true;
        }
        if let Atom::Const(c) = a {
            return c >= 1 && (c & (c - 1)) == 0;
        }
        if self.pow2_atoms.contains(&a) {
            return true;
        }
        for &p in &self.pow2_atoms {
            if self.prove_le(a, p) && self.prove_le(p, a) {
                return true;
            }
        }
        // Also check if Octagon pins `a` to a constant power of two
        if let Some(v) = a.to_oct_var() {
            if let (Some(lo), Some(hi)) = (self.oct.lower_bound(v), self.oct.upper_bound(v)) {
                if lo == hi && lo >= 1 && lo <= i128::from(u64::MAX) {
                    let c = lo as u64;
                    if (c & (c - 1)) == 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Flow-sensitive invalidation whenever a mutable `var` register is reassigned.
    fn kill_reg(&mut self, r: u32) {
        self.oct.forget(OctVar::Reg(r));
        self.kill_structural_reg(r);
    }

    /// Invalidates structural expression maps mentioning `r` without altering `self.oct`.
    fn kill_structural_reg(&mut self, r: u32) {
        self.bool_facts.retain(|&k, f| k != r && !f.mentions_reg(r));
        self.checked_muls
            .retain(|&k, f| k != r && !f.mentions_reg(r));
        self.muls.retain(|&k, f| k != r && !f.mentions_reg(r));
        self.adds.retain(|&k, f| k != r && !f.mentions_reg(r));
        self.subs.retain(|&k, f| k != r && !f.mentions_reg(r));
        self.halves.retain(|&k, v| k != r && *v != r);
        self.div_consts
            .retain(|&k, (num, _)| k != r && !num.mentions_reg(r));
        self.shl_consts
            .retain(|&k, (base, _)| k != r && !base.mentions_reg(r));
        self.pow2_atoms.retain(|a| !a.mentions_reg(r));
        self.unproven_bitmask_pow2
            .retain(|&k, (cap, mask_r)| k != r && *mask_r != r && !cap.mentions_reg(r));
        self.direct_add_const
            .retain(|&k, (base, _)| k != r && !base.mentions_reg(r));
        self.unguarded_add_const.remove(&r);
    }

    fn kill_all(&mut self, regs: &HashSet<u32>) {
        for &r in regs {
            self.kill_reg(r);
        }
    }

    fn kill_structural_all(&mut self, regs: &HashSet<u32>) {
        for &r in regs {
            self.kill_structural_reg(r);
        }
    }

    /// Collects all tracked atoms in the current domain for intersection/candidate queries.
    fn all_atoms(&self) -> Vec<Atom> {
        let mut atoms = Vec::with_capacity(self.oct.num_vars() + self.known_consts.len());
        let mut push_unique = |a: Atom| {
            if !atoms.contains(&a) {
                atoms.push(a);
            }
        };
        for &v in self.oct.vars() {
            match v {
                OctVar::Reg(r) => push_unique(Atom::Reg(r)),
                OctVar::SliceLen(r) => push_unique(Atom::SliceLen(r)),
            }
        }
        for &c in &self.known_consts {
            push_unique(Atom::Const(c));
        }
        for &p in &self.pow2_atoms {
            push_unique(p);
        }
        atoms
    }

    /// Proves `start <= target` using the tightly-closed Octagon abstract domain.
    fn prove_le(&self, start: Atom, target: Atom) -> bool {
        if self
            .oct
            .prove_le_term(start.to_oct_term(), target.to_oct_term(), 0)
        {
            return true;
        }
        // Check if `start` decomposes as `base + c` whose overflow-freedom is implied by target
        for (base, c) in self.decompose_add_const(start) {
            if c >= 1 {
                if let Some(neg_c) = i128::from(c).checked_neg() {
                    if self
                        .oct
                        .prove_le_term(base.to_oct_term(), target.to_oct_term(), neg_c)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Proves `start < upper` combining the relational Octagon DBM with 2D/strided affine
    /// linear inequality proofs.
    fn prove_lt(&self, start: Atom, upper: Atom) -> bool {
        if self
            .oct
            .prove_lt_term(start.to_oct_term(), upper.to_oct_term())
        {
            return true;
        }

        // Check `base + c < upper` via Octagon when `base + c` is overflow-free
        for (base, c) in self.decompose_add_const(start) {
            if c >= 1 {
                if let Some(neg_c1) = i128::from(c).checked_add(1).and_then(|v| v.checked_neg()) {
                    if self
                        .oct
                        .prove_le_term(base.to_oct_term(), upper.to_oct_term(), neg_c1)
                    {
                        return true;
                    }
                }
            }
        }

        if let Atom::Reg(idx_reg) = start {
            if self.prove_affine_index_lt(idx_reg, upper) {
                return true;
            }
        }

        false
    }

    /// Extracts `(k, stride)` when `reg` was computed via `mul(k, stride)` or `shl(k, log2(stride))`.
    fn extract_strided_mul(&self, reg: u32) -> Option<(Atom, u64)> {
        if let Some(&mul_f) = self.muls.get(&reg) {
            match (mul_f.lhs, mul_f.rhs) {
                (k, Atom::Const(stride)) | (Atom::Const(stride), k) if stride >= 1 => {
                    return Some((k, stride));
                }
                _ => {}
            }
        }
        if let Some(&(k, stride)) = self.shl_consts.get(&reg) {
            if stride >= 1 {
                return Some((k, stride));
            }
        }
        None
    }

    /// Proves `start + offset <= target` with full overflow defense (`usize` non-wraparound)
    /// for SIMD vector loads/stores (`v_load` / `v_store`).
    fn prove_add_le(&self, start: Atom, offset: u64, target: Atom) -> bool {
        if offset == 0 {
            return self.prove_le(start, target);
        }
        let neg_off = -i128::from(offset);
        if self
            .oct
            .prove_le_term(start.to_oct_term(), target.to_oct_term(), neg_off)
        {
            return true;
        }

        // Check `start == base + c` -> `base + (c + offset) <= target` (overflow-free!)
        for (base, c) in self.decompose_add_const(start) {
            if c >= 1 {
                if let Some(tot) = c.checked_add(offset) {
                    if self.oct.prove_le_term(
                        base.to_oct_term(),
                        target.to_oct_term(),
                        -i128::from(tot),
                    ) {
                        return true;
                    }
                }
            }
        }

        // Quotient-stride proof for vectorized loops:
        // `%q = div %num D` (or `shr`), `%k < %q`, `idx = %k * S [+ extra_c]`, `extra_c + offset <= S <= D`,
        // and `%num <= target`  ==>  `idx + offset <= (k + 1) * S <= q * D <= num <= target` (0 overflow!)
        for (base, extra_c) in self.decompose_add_const(start) {
            if let Atom::Reg(base_r) = base {
                if let Some((k, stride)) = self.extract_strided_mul(base_r) {
                    if extra_c
                        .checked_add(offset)
                        .is_some_and(|need| need <= stride)
                    {
                        for (&q_reg, &(num, divisor)) in &self.div_consts {
                            if divisor >= stride
                                && self.prove_lt(k, Atom::Reg(q_reg))
                                && self.prove_le(num, target)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }

        // General 2D/strided affine proof: `start + offset <= target` <=> `start + (offset - 1) < target`
        if let Atom::Reg(idx_reg) = start {
            if self.prove_affine_index_offset_lt(idx_reg, i128::from(offset - 1), target) {
                return true;
            }
        }

        false
    }

    /// Extracts an affine linear combination `terms, offset` from an SSA register if possible
    /// (for constant-coefficient `a * i + b * j + c < upper` queries).
    fn extract_const_affine(&self, a: Atom, depth: usize) -> Option<(Vec<(i128, OctVar)>, i128)> {
        if depth == 0 {
            return None;
        }
        match a {
            Atom::Const(c) => Some((Vec::new(), i128::from(c))),
            Atom::SliceLen(r) => Some((vec![(1, OctVar::SliceLen(r))], 0)),
            Atom::Reg(r) => {
                if let Some(&add_f) = self.adds.get(&r) {
                    if let (Some((mut lt, lo)), Some((rt, ro))) = (
                        self.extract_const_affine(add_f.lhs, depth - 1),
                        self.extract_const_affine(add_f.rhs, depth - 1),
                    ) {
                        if let Some(off) = lo.checked_add(ro) {
                            lt.extend(rt);
                            return Some((lt, off));
                        }
                    }
                }
                if let Some(&mul_f) = self.muls.get(&r) {
                    match (mul_f.lhs, mul_f.rhs) {
                        (Atom::Const(k), other) | (other, Atom::Const(k)) => {
                            if let Some((mut terms, off)) =
                                self.extract_const_affine(other, depth - 1)
                            {
                                let ki = i128::from(k);
                                let mut ok = true;
                                for (c, _) in &mut terms {
                                    if let Some(nc) = c.checked_mul(ki) {
                                        *c = nc;
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    if let Some(noff) = off.checked_mul(ki) {
                                        return Some((terms, noff));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(&(other, k)) = self.shl_consts.get(&r) {
                    if let Some((mut terms, off)) = self.extract_const_affine(other, depth - 1) {
                        let ki = i128::from(k);
                        let mut ok = true;
                        for (c, _) in &mut terms {
                            if let Some(nc) = c.checked_mul(ki) {
                                *c = nc;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            if let Some(noff) = off.checked_mul(ki) {
                                return Some((terms, noff));
                            }
                        }
                    }
                }
                Some((vec![(1, OctVar::Reg(r))], 0))
            }
        }
    }

    /// Discharges 2D matrix indexing (`i * cols + j < len`), strided tiles with constant
    /// offsets (`i * cols + j + c < len`), and general affine combinations (`a*i + b*j + c < len`).
    fn prove_affine_index_lt(&self, idx_reg: u32, upper: Atom) -> bool {
        self.prove_affine_index_offset_lt(idx_reg, 0, upper)
    }

    /// Generalization of [`Self::prove_affine_index_lt`] proving `idx_reg + extra_offset < upper`
    /// (used both for scalar `ld`/`st` with `extra_offset = 0` and SIMD `v_load`/`v_store` with `L - 1`).
    fn prove_affine_index_offset_lt(&self, idx_reg: u32, extra_offset: i128, upper: Atom) -> bool {
        let upper_t = upper.to_oct_term();

        // Case 1: `idx = mul(row, stride)` directly (col == 0)
        if let Some(&mul_f) = self.muls.get(&idx_reg) {
            if self.oct.prove_bilinear_2d_lt(
                mul_f.lhs.to_oct_term(),
                mul_f.rhs.to_oct_term(),
                OctTerm::Const(0),
                extra_offset,
                upper_t,
            ) || self.oct.prove_bilinear_2d_lt(
                mul_f.rhs.to_oct_term(),
                mul_f.lhs.to_oct_term(),
                OctTerm::Const(0),
                extra_offset,
                upper_t,
            ) {
                return true;
            }
        }

        // Case 2: `idx = add(lhs, rhs)` where one side is `mul(row, stride)`
        if let Some(&add_f) = self.adds.get(&idx_reg) {
            if self.prove_affine_2d(add_f.lhs, add_f.rhs, extra_offset, upper_t)
                || self.prove_affine_2d(add_f.rhs, add_f.lhs, extra_offset, upper_t)
            {
                return true;
            }
            // Also check `idx = add(base_2d, Const(c))` where `base_2d = row * stride + col`
            for (base_a, c_a) in [(add_f.lhs, add_f.rhs), (add_f.rhs, add_f.lhs)] {
                if let (Atom::Reg(base_r), Atom::Const(c)) = (base_a, c_a) {
                    if let Some(tot_off) = i128::from(c).checked_add(extra_offset) {
                        if let Some(&inner_add) = self.adds.get(&base_r) {
                            if self.prove_affine_2d(inner_add.lhs, inner_add.rhs, tot_off, upper_t)
                                || self.prove_affine_2d(
                                    inner_add.rhs,
                                    inner_add.lhs,
                                    tot_off,
                                    upper_t,
                                )
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }

        // Case 3: General constant-coefficient affine expression `a*i + b*j + c + extra_offset < upper`
        if let Some((terms, offset)) = self.extract_const_affine(Atom::Reg(idx_reg), 4) {
            if let Some(tot_off) = offset.checked_add(extra_offset) {
                if (terms.len() >= 2 || terms.iter().any(|&(c, _)| c != 1) || tot_off != 0)
                    && self.oct.prove_affine_lt(&terms, tot_off, upper_t)
                {
                    return true;
                }
            }
        }

        false
    }

    fn prove_affine_2d(
        &self,
        mul_term: Atom,
        col_term: Atom,
        offset: i128,
        upper: OctTerm,
    ) -> bool {
        let Atom::Reg(mul_reg) = mul_term else {
            return false;
        };
        let Some(&mul_fact) = self.muls.get(&mul_reg) else {
            return false;
        };

        for (row_atom, stride_atom) in [(mul_fact.lhs, mul_fact.rhs), (mul_fact.rhs, mul_fact.lhs)]
        {
            if self.oct.prove_bilinear_2d_lt(
                row_atom.to_oct_term(),
                stride_atom.to_oct_term(),
                col_term.to_oct_term(),
                offset,
                upper,
            ) {
                return true;
            }
        }
        false
    }

    /// Finds an in-scope `usize` register already proven equal to `len(%slice_reg)`.
    fn find_reg_equal_to_len(
        &self,
        slice_reg: u32,
        reg_types: &HashMap<u32, SysType>,
    ) -> Option<u32> {
        let target = Atom::SliceLen(slice_reg);
        let mut best: Option<u32> = None;
        for (&r, ty) in reg_types {
            if *ty == SysType::Scalar(ScalarType::Usize)
                && self.prove_le(Atom::Reg(r), target)
                && self.prove_le(target, Atom::Reg(r))
            {
                best = Some(best.map_or(r, |b| b.min(r)));
            }
        }
        best
    }

    /// Detects whether `idx_reg` is a 2D affine index (`row * stride + col` or `row * stride`)
    /// and returns structured metadata for 1-turn `mul_checked` + `guard <=` patch synthesis.
    fn detect_affine_2d_context(&self, idx_reg: u32) -> Option<Affine2dContext> {
        let inspect_mul = |mul_reg: u32, col_atom: Atom| -> Option<Affine2dContext> {
            let mul_fact = self.muls.get(&mul_reg)?;
            // Pick ordering where `col < stride` is proven (if either order satisfies it)
            let pairs = [(mul_fact.lhs, mul_fact.rhs), (mul_fact.rhs, mul_fact.lhs)];
            let (row_a, stride_a, col_lt_stride_proven) = pairs
                .iter()
                .copied()
                .find(|&(_, s)| self.prove_lt(col_atom, s))
                .map(|(r, s)| (r, s, true))
                .unwrap_or((mul_fact.lhs, mul_fact.rhs, false));

            // Check if a `mul_checked` already exists whose factors cover `(row_upper, stride)`
            let existing_checked_mul = self.checked_muls.iter().find_map(|(&prod_r, pf)| {
                let matches_fwd = self.prove_le(stride_a, pf.rhs) && self.prove_lt(row_a, pf.lhs);
                let matches_rev = self.prove_le(stride_a, pf.lhs) && self.prove_lt(row_a, pf.rhs);
                (matches_fwd || matches_rev).then_some(prod_r)
            });

            Some(Affine2dContext {
                row: row_a.to_diag_atom(),
                stride: stride_a.to_diag_atom(),
                col: col_atom.to_diag_atom(),
                existing_checked_mul,
                col_lt_stride_proven,
            })
        };

        if let Some(&add_f) = self.adds.get(&idx_reg) {
            if let Atom::Reg(mr) = add_f.lhs {
                if let Some(ctx) = inspect_mul(mr, add_f.rhs) {
                    return Some(ctx);
                }
            }
            if let Atom::Reg(mr) = add_f.rhs {
                if let Some(ctx) = inspect_mul(mr, add_f.lhs) {
                    return Some(ctx);
                }
            }
        }
        if self.muls.contains_key(&idx_reg) {
            return inspect_mul(idx_reg, Atom::Const(0));
        }
        None
    }

    fn materialize_add_chain_in_oct(&self, oct: &mut OctagonDomain, a: Atom) {
        let mut curr = a;
        for _ in 0..16 {
            let Atom::Reg(r) = curr else {
                break;
            };
            let Some(&(parent, k)) = self.direct_add_const.get(&r) else {
                break;
            };
            let mut trial = oct.clone();
            trial.assert_eq_term(
                OctTerm::Var(OctVar::Reg(r)),
                parent.to_oct_term(),
                i128::from(k),
            );
            if !trial.is_unsat() {
                *oct = trial;
            }
            curr = parent;
        }
    }

    fn has_nonlinear_origin(&self, a: Atom, depth: usize) -> bool {
        if depth == 0 {
            return false;
        }
        let Atom::Reg(r) = a else {
            return false;
        };
        if self.muls.contains_key(&r)
            || self.checked_muls.contains_key(&r)
            || self.shl_consts.contains_key(&r)
            || self.div_consts.contains_key(&r)
        {
            return true;
        }
        if let Some(&af) = self.adds.get(&r) {
            if !matches!(af.lhs, Atom::Const(_)) && !matches!(af.rhs, Atom::Const(_)) {
                return true;
            }
            return self.has_nonlinear_origin(af.lhs, depth - 1)
                || self.has_nonlinear_origin(af.rhs, depth - 1);
        }
        if let Some(&sf) = self.subs.get(&r) {
            if !matches!(sf.rhs, Atom::Const(_)) {
                return true;
            }
            return self.has_nonlinear_origin(sf.lhs, depth - 1);
        }
        if let Some(&(base, _)) = self.direct_add_const.get(&r) {
            return self.has_nonlinear_origin(base, depth - 1);
        }
        false
    }

    fn collect_expr_dag(
        &self,
        a: Atom,
        order: &mut Vec<(u32, DagExpr)>,
        seen: &mut HashSet<u32>,
        depth: usize,
    ) {
        if depth == 0 {
            return;
        }
        let Atom::Reg(r) = a else {
            return;
        };
        if !seen.insert(r) {
            return;
        }
        if let Some(&(base, k)) = self.direct_add_const.get(&r) {
            self.collect_expr_dag(base, order, seen, depth - 1);
            order.push((r, DagExpr::AddConst(base, k)));
            return;
        }
        if let Some(&af) = self.adds.get(&r) {
            self.collect_expr_dag(af.lhs, order, seen, depth - 1);
            self.collect_expr_dag(af.rhs, order, seen, depth - 1);
            order.push((r, DagExpr::Add(af.lhs, af.rhs)));
            return;
        }
        if let Some(&mf) = self.muls.get(&r) {
            self.collect_expr_dag(mf.lhs, order, seen, depth - 1);
            self.collect_expr_dag(mf.rhs, order, seen, depth - 1);
            order.push((r, DagExpr::Mul(mf.lhs, mf.rhs)));
            return;
        }
        if let Some(&cmf) = self.checked_muls.get(&r) {
            self.collect_expr_dag(cmf.lhs, order, seen, depth - 1);
            self.collect_expr_dag(cmf.rhs, order, seen, depth - 1);
            order.push((r, DagExpr::Mul(cmf.lhs, cmf.rhs)));
            return;
        }
        if let Some(&(base, scale)) = self.shl_consts.get(&r) {
            self.collect_expr_dag(base, order, seen, depth - 1);
            order.push((r, DagExpr::ShlConst(base, scale)));
            return;
        }
        if let Some(&(num, divisor)) = self.div_consts.get(&r) {
            self.collect_expr_dag(num, order, seen, depth - 1);
            order.push((r, DagExpr::DivConst(num, divisor)));
            return;
        }
        if let Some(&sf) = self.subs.get(&r) {
            self.collect_expr_dag(sf.lhs, order, seen, depth - 1);
            self.collect_expr_dag(sf.rhs, order, seen, depth - 1);
            order.push((r, DagExpr::Sub(sf.lhs, sf.rhs)));
        }
    }

    fn structural_counterexample_add_le(
        &self,
        a: Atom,
        offset: u64,
        b: Atom,
        goal: &str,
    ) -> Option<CounterexampleWitness> {
        if self.oct.is_unsat() {
            return None;
        }
        let mut dag_order: Vec<(u32, DagExpr)> = Vec::new();
        let mut seen = HashSet::new();
        self.collect_expr_dag(a, &mut dag_order, &mut seen, 8);
        if dag_order.is_empty() {
            return None;
        }

        let derived_set: HashSet<u32> = dag_order.iter().map(|&(r, _)| r).collect();
        let mut base_vars: Vec<OctVar> = Vec::new();
        let mut push_base = |at: Atom| {
            if let Some(v) = at.to_oct_var() {
                if let OctVar::Reg(r) = v {
                    if derived_set.contains(&r) {
                        return;
                    }
                }
                if !base_vars.contains(&v) {
                    base_vars.push(v);
                }
            }
        };
        for &(_, expr) in &dag_order {
            match expr {
                DagExpr::Add(x, y) | DagExpr::Sub(x, y) | DagExpr::Mul(x, y) => {
                    push_base(x);
                    push_base(y);
                }
                DagExpr::AddConst(x, _) | DagExpr::ShlConst(x, _) | DagExpr::DivConst(x, _) => {
                    push_base(x);
                }
            }
        }
        let b_var = b.to_oct_var();
        let b_lo = b_var
            .and_then(|v| self.oct.lower_bound(v))
            .unwrap_or(0)
            .max(0);

        let mut bumps = vec![0_i128, 1, 2, 3, 4, 8, 12, 16, 32];
        if b_lo > 0 && b_lo <= 1_000_000 {
            bumps.push(b_lo + 1);
        }

        let eval_atom = |at: Atom, m: &BTreeMap<OctVar, i128>| -> Option<i128> {
            match at {
                Atom::Const(c) => Some(i128::from(c)),
                Atom::Reg(r) => m.get(&OctVar::Reg(r)).copied(),
                Atom::SliceLen(r) => m.get(&OctVar::SliceLen(r)).copied(),
            }
        };

        for &bump in &bumps {
            for mode in 0..2 {
                let mut work = self.oct.clone();
                self.materialize_add_chain_in_oct(&mut work, a);
                self.materialize_add_chain_in_oct(&mut work, b);
                if let Some(bv) = b_var {
                    work.assert_non_negative(bv);
                }
                for &v in &base_vars {
                    work.assert_non_negative(v);
                }

                let mut preferred: Vec<(OctVar, i128)> = Vec::new();
                let mut minimize: Vec<OctVar> = Vec::new();
                let mut maximize: Vec<OctVar> = Vec::new();

                if mode == 1 && !self.div_consts.is_empty() {
                    // Grow dividend variables to `bump * divisor` so quotient loops can iterate
                    let mut div_entries: Vec<(u32, Atom, u64)> = self
                        .div_consts
                        .iter()
                        .map(|(&q, &(num, d))| (q, num, d))
                        .collect();
                    div_entries.sort_by_key(|&(q, _, _)| q);
                    for (q_reg, num_a, d) in div_entries {
                        if let Some(nv) = num_a.to_oct_var() {
                            let target_num = bump.saturating_mul(i128::from(d)).max(i128::from(d));
                            let lo = work.lower_bound(nv).unwrap_or(0);
                            let hi = work.upper_bound(nv);
                            let chosen_num =
                                hi.map_or(target_num.max(lo), |h| target_num.clamp(lo, h));
                            work.assert_const_range(nv, chosen_num, chosen_num);
                            let q_val = chosen_num / i128::from(d);
                            work.assert_const_range(OctVar::Reg(q_reg), q_val, q_val);
                        }
                    }
                    if work.is_unsat() {
                        continue;
                    }
                } else if let Some(bv) = b_var {
                    if !base_vars.contains(&bv) {
                        minimize.push(bv);
                    }
                }

                // Steer base vars of `a` toward finite upper bounds or `bump`
                for &v in &base_vars {
                    if work.upper_bound(v).is_some() {
                        maximize.push(v);
                    } else {
                        preferred.push((v, bump));
                    }
                }

                // Ensure checked_mul operands are fixed before pinning checked_mul products
                let mut cm_entries: Vec<(u32, PairFact)> =
                    self.checked_muls.iter().map(|(&r, &pf)| (r, pf)).collect();
                cm_entries.sort_by_key(|&(r, _)| r);
                for &(_, pf) in &cm_entries {
                    for op_a in [pf.lhs, pf.rhs] {
                        if let Some(v) = op_a.to_oct_var() {
                            if !preferred.iter().any(|&(pv, _)| pv == v) && !maximize.contains(&v) {
                                preferred.push((v, bump.max(1)));
                            }
                        }
                    }
                }

                // First fix preferred & maximized base vars in `work`
                let Some(prelim) = work.find_model_guided(&preferred, &[], &maximize) else {
                    continue;
                };

                // Enforce exact `checked_mul` and `div_const` equations on `work`
                let mut exact_work = self.oct.clone();
                self.materialize_add_chain_in_oct(&mut exact_work, a);
                self.materialize_add_chain_in_oct(&mut exact_work, b);
                for &v in &base_vars {
                    if let Some(&val) = prelim.get(&v) {
                        exact_work.assert_const_range(v, val, val);
                    }
                }
                for &(cm_r, pf) in &cm_entries {
                    if let (Some(lv), Some(rv)) =
                        (eval_atom(pf.lhs, &prelim), eval_atom(pf.rhs, &prelim))
                    {
                        if let Some(prod_v) = lv.checked_mul(rv) {
                            if prod_v <= i128::from(i64::MAX) {
                                if let Some(v) = pf.lhs.to_oct_var() {
                                    exact_work.assert_const_range(v, lv, lv);
                                }
                                if let Some(v) = pf.rhs.to_oct_var() {
                                    exact_work.assert_const_range(v, rv, rv);
                                }
                                exact_work.assert_const_range(OctVar::Reg(cm_r), prod_v, prod_v);
                            }
                        }
                    }
                }
                if mode == 1 {
                    for (&q_reg, &(num_a, d)) in &self.div_consts {
                        if let Some(nv_val) = eval_atom(num_a, &prelim) {
                            if let Some(nv) = num_a.to_oct_var() {
                                exact_work.assert_const_range(nv, nv_val, nv_val);
                            }
                            let qv = nv_val / i128::from(d);
                            exact_work.assert_const_range(OctVar::Reg(q_reg), qv, qv);
                        }
                    }
                }
                if exact_work.is_unsat() {
                    continue;
                }
                let Some(mut model) = exact_work.find_model_guided(&[], &minimize, &[]) else {
                    continue;
                };
                // Merge any missing base vars if not in exact_work
                for (k, v) in prelim {
                    model.entry(k).or_insert(v);
                }

                // Recompute derived DAG registers bottom-up
                let mut eval_ok = true;
                for &(r, expr) in &dag_order {
                    let val_opt = match expr {
                        DagExpr::AddConst(x, k) => {
                            eval_atom(x, &model).and_then(|xv| xv.checked_add(i128::from(k)))
                        }
                        DagExpr::Add(x, y) => eval_atom(x, &model)
                            .and_then(|xv| eval_atom(y, &model).and_then(|yv| xv.checked_add(yv))),
                        DagExpr::Sub(x, y) => eval_atom(x, &model)
                            .and_then(|xv| eval_atom(y, &model).and_then(|yv| xv.checked_sub(yv)))
                            .filter(|&v| v >= 0),
                        DagExpr::Mul(x, y) => eval_atom(x, &model)
                            .and_then(|xv| eval_atom(y, &model).and_then(|yv| xv.checked_mul(yv))),
                        DagExpr::ShlConst(x, s) => {
                            eval_atom(x, &model).and_then(|xv| xv.checked_mul(i128::from(s)))
                        }
                        DagExpr::DivConst(x, d) => {
                            eval_atom(x, &model).map(|xv| xv / i128::from(d))
                        }
                    };
                    match val_opt {
                        Some(v) if (0..=i128::from(i64::MAX)).contains(&v) => {
                            model.insert(OctVar::Reg(r), v);
                        }
                        _ => {
                            eval_ok = false;
                            break;
                        }
                    }
                }
                if !eval_ok {
                    continue;
                }

                // Verify every single constraint in `self.oct`, `checked_muls`, `div_consts`,
                // AND strict violation of `a + offset <= b`!
                if !self.oct.check_model(&model) {
                    continue;
                }
                let cm_ok = self.checked_muls.iter().all(|(&p, &pf)| {
                    if let Some(&pv) = model.get(&OctVar::Reg(p)) {
                        match (eval_atom(pf.lhs, &model), eval_atom(pf.rhs, &model)) {
                            (Some(lv), Some(rv)) => lv.checked_mul(rv) == Some(pv),
                            _ => true,
                        }
                    } else {
                        true
                    }
                });
                let div_ok = self.div_consts.iter().all(|(&q, &(num, d))| {
                    if let Some(&qv) = model.get(&OctVar::Reg(q)) {
                        match eval_atom(num, &model) {
                            Some(nv) => nv / i128::from(d) == qv,
                            None => true,
                        }
                    } else {
                        true
                    }
                });
                if !cm_ok || !div_ok {
                    continue;
                }
                if let (Some(av), Some(bv)) = (eval_atom(a, &model), eval_atom(b, &model)) {
                    if av.saturating_add(i128::from(offset)) > bv {
                        return Some(CounterexampleWitness {
                            goal: goal.to_string(),
                            assignments: model,
                        });
                    }
                }
            }
        }
        None
    }

    fn counterexample_add_le_internal(
        &self,
        a: Atom,
        offset: u64,
        b: Atom,
        goal: String,
    ) -> Option<CounterexampleWitness> {
        // Special bitmask enrichment: if `a` came from `and _ (cap - 1)` without `guard_pow2(cap)`
        // and `cap >= 1` is already guarded, prefer a concrete non-power-of-two `cap = 3` witness!
        if offset == 1 {
            if let Atom::Reg(idx_r) = a {
                if let Some(&(cap, _)) = self.unproven_bitmask_pow2.get(&idx_r) {
                    if let Some(cap_var) = cap.to_oct_var() {
                        if self.oct.lower_bound(cap_var).is_some_and(|l| l >= 1) {
                            let mut nonpow2 = self.oct.clone();
                            nonpow2.assert_const_range(cap_var, 3, 3);
                            if let Some(w) = nonpow2.extract_counterexample(
                                a.to_oct_term(),
                                b.to_oct_term(),
                                -1,
                                goal.clone(),
                            ) {
                                return Some(w);
                            }
                        }
                    }
                }
            }
        }

        if self.has_nonlinear_origin(a, 6) {
            if let Some(w) = self.structural_counterexample_add_le(a, offset, b, &goal) {
                return Some(w);
            }
        }

        let mut enriched = self.oct.clone();
        self.materialize_add_chain_in_oct(&mut enriched, a);
        self.materialize_add_chain_in_oct(&mut enriched, b);
        if let Some(w) = enriched.extract_counterexample(
            a.to_oct_term(),
            b.to_oct_term(),
            -i128::from(offset),
            goal.clone(),
        ) {
            return Some(w);
        }
        self.oct
            .extract_counterexample(a.to_oct_term(), b.to_oct_term(), -i128::from(offset), goal)
    }

    /// Extracts a concrete counterexample witness violating `a < b` (if satisfiable).
    fn counterexample_lt(&self, a: Atom, b: Atom) -> Option<CounterexampleWitness> {
        let goal = format!("{} < {}", a.to_oct_term(), b.to_oct_term());
        self.counterexample_add_le_internal(a, 1, b, goal)
    }

    /// Extracts a concrete counterexample witness violating `a <= b` (if satisfiable).
    fn counterexample_le(&self, a: Atom, b: Atom) -> Option<CounterexampleWitness> {
        let goal = format!("{} <= {}", a.to_oct_term(), b.to_oct_term());
        self.counterexample_add_le_internal(a, 0, b, goal)
    }

    /// Extracts a concrete counterexample witness violating `a + offset <= b` (if satisfiable).
    fn counterexample_add_le(
        &self,
        a: Atom,
        offset: u64,
        b: Atom,
    ) -> Option<CounterexampleWitness> {
        let goal = format!("{} + {offset} <= {}", a.to_oct_term(), b.to_oct_term());
        self.counterexample_add_le_internal(a, offset, b, goal)
    }

    /// Extracts a concrete non-power-of-two counterexample witness violating `pow2(a)`.
    fn counterexample_not_pow2(&self, a: Atom) -> Option<CounterexampleWitness> {
        let mut enriched = self.oct.clone();
        self.materialize_add_chain_in_oct(&mut enriched, a);
        enriched
            .counterexample_not_pow2(a.to_oct_term())
            .or_else(|| self.oct.counterexample_not_pow2(a.to_oct_term()))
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum OwnConsumeReason {
    Freed,
    MovedTo(u32),
    Returned,
    PassedToCall(String),
}

#[derive(Debug, Clone)]
struct OwnBorrowInfo {
    slice_reg: u32,
    owner_reg: u32,
    is_mut: bool,
    used_at_least_once: bool,
}

fn collect_used_regs_in_operand(op: &Operand, out: &mut HashSet<u32>) {
    if let Operand::Reg(r) = op {
        out.insert(*r);
    }
}

fn collect_used_regs_in_rhs(rhs: &Rhs, out: &mut HashSet<u32>) {
    match rhs {
        Rhs::Const(a)
        | Rhs::UnaryOp(_, a)
        | Rhs::Cast(_, a)
        | Rhs::Ok(a)
        | Rhs::Err(a)
        | Rhs::VSplat { value: a, .. }
        | Rhs::VReduce(_, a)
        | Rhs::VExtract { vec: a, .. } => {
            collect_used_regs_in_operand(a, out);
        }
        Rhs::Len(r) | Rhs::IsOk(r) | Rhs::UnwrapOk(r) | Rhs::UnwrapErr(r) => {
            out.insert(*r);
        }
        Rhs::MulChecked(a, b)
        | Rhs::BinOp(_, a, b)
        | Rhs::Cmp(_, a, b)
        | Rhs::VBinOp(_, a, b)
        | Rhs::VCmp(_, a, b)
        | Rhs::VShuffle { lhs: a, rhs: b, .. } => {
            collect_used_regs_in_operand(a, out);
            collect_used_regs_in_operand(b, out);
        }
        Rhs::Fma(a, b, c)
        | Rhs::Clamp(a, b, c)
        | Rhs::Select(a, b, c)
        | Rhs::VFma(a, b, c)
        | Rhs::VSelect(a, b, c) => {
            collect_used_regs_in_operand(a, out);
            collect_used_regs_in_operand(b, out);
            collect_used_regs_in_operand(c, out);
        }
        Rhs::Load { slice_reg, index } | Rhs::VLoad { slice_reg, index } => {
            out.insert(*slice_reg);
            collect_used_regs_in_operand(index, out);
        }
        Rhs::Q8Load { row, col, .. } => {
            collect_used_regs_in_operand(row, out);
            collect_used_regs_in_operand(col, out);
        }
        Rhs::Call { args, .. } => {
            for a in args {
                collect_used_regs_in_operand(a, out);
            }
        }
        Rhs::Reduce {
            init,
            count,
            body,
            yield_op,
            ..
        } => {
            collect_used_regs_in_operand(init, out);
            collect_used_regs_in_operand(count, out);
            collect_used_regs_in_stmts(body, out);
            collect_used_regs_in_operand(yield_op, out);
        }
    }
}

fn collect_used_regs_in_stmts(stmts: &[Stmt], out: &mut HashSet<u32>) {
    for stmt in stmts {
        match stmt {
            Stmt::Requires(_) | Stmt::Ensures(_) | Stmt::Break | Stmt::Continue => {}
            Stmt::GuardLe { lhs, rhs } => {
                collect_used_regs_in_operand(lhs, out);
                collect_used_regs_in_operand(rhs, out);
            }
            Stmt::GuardPow2 { op } => collect_used_regs_in_operand(op, out),
            Stmt::ArenaAlloc {
                arena_reg, count, ..
            } => {
                out.insert(*arena_reg);
                collect_used_regs_in_operand(count, out);
            }
            Stmt::OwnAlloc { count, .. } => collect_used_regs_in_operand(count, out),
            Stmt::OwnRo { owner_reg, .. }
            | Stmt::OwnMut { owner_reg, .. }
            | Stmt::OwnFree { owner_reg } => {
                out.insert(*owner_reg);
            }
            Stmt::OwnMove { src_reg, .. } => {
                out.insert(*src_reg);
            }
            Stmt::SplitMut { src_reg, mid, .. } => {
                out.insert(*src_reg);
                collect_used_regs_in_operand(mid, out);
            }
            Stmt::ColRo { table_reg, .. } | Stmt::ColMut { table_reg, .. } => {
                out.insert(*table_reg);
            }
            Stmt::TryRet { res_reg, .. } => {
                out.insert(*res_reg);
            }
            Stmt::CallVoid { args, .. } => {
                for a in args {
                    collect_used_regs_in_operand(a, out);
                }
            }
            Stmt::Let { rhs, .. } => collect_used_regs_in_rhs(rhs, out),
            Stmt::Var { init, .. } => collect_used_regs_in_operand(init, out),
            Stmt::Set { value, .. } => collect_used_regs_in_operand(value, out),
            Stmt::Store {
                slice_reg,
                index,
                value,
            }
            | Stmt::VStore {
                slice_reg,
                index,
                value,
            } => {
                out.insert(*slice_reg);
                collect_used_regs_in_operand(index, out);
                collect_used_regs_in_operand(value, out);
            }
            Stmt::Prefetch { slice_reg, index } => {
                out.insert(*slice_reg);
                collect_used_regs_in_operand(index, out);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                collect_used_regs_in_operand(start, out);
                collect_used_regs_in_operand(end, out);
                collect_used_regs_in_stmts(body, out);
            }
            Stmt::WhileLt { lhs, rhs, body } => {
                collect_used_regs_in_operand(lhs, out);
                collect_used_regs_in_operand(rhs, out);
                collect_used_regs_in_stmts(body, out);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_used_regs_in_operand(cond, out);
                collect_used_regs_in_stmts(then_body, out);
                collect_used_regs_in_stmts(else_body, out);
            }
            Stmt::Return(opt) => {
                if let Some(op) = opt {
                    collect_used_regs_in_operand(op, out);
                }
            }
        }
    }
}

fn format_reg_list(regs: &HashSet<u32>) -> String {
    let mut sorted: Vec<u32> = regs.iter().copied().collect();
    sorted.sort_unstable();
    sorted
        .into_iter()
        .map(|r| format!("%{r}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_witness_suffix(witness: Option<CounterexampleWitness>) -> String {
    match witness {
        Some(w) => format!(" [{w}]"),
        None => String::new(),
    }
}

fn eval_contract_expr_callee(
    expr: &ContractExpr,
    ret_val_atom: Option<Atom>,
    ret_len_atom: Option<Atom>,
) -> Option<Atom> {
    match expr {
        ContractExpr::Param(r) => Some(Atom::Reg(*r)),
        ContractExpr::IntLit(v) => Some(Atom::Const(*v)),
        ContractExpr::Len(r) => Some(Atom::SliceLen(*r)),
        ContractExpr::RetVal => ret_val_atom,
        ContractExpr::RetLen => ret_len_atom,
    }
}

fn eval_contract_expr_caller(
    expr: &ContractExpr,
    param_subst: &HashMap<u32, Atom>,
    len_subst: &HashMap<u32, Atom>,
    ret_val_atom: Option<Atom>,
    ret_len_atom: Option<Atom>,
) -> Option<Atom> {
    match expr {
        ContractExpr::Param(r) => param_subst.get(r).copied(),
        ContractExpr::IntLit(v) => Some(Atom::Const(*v)),
        ContractExpr::Len(r) => len_subst.get(r).copied(),
        ContractExpr::RetVal => ret_val_atom,
        ContractExpr::RetLen => ret_len_atom,
    }
}

fn apply_contract_clause_atoms(
    facts: &mut ProofFacts,
    clause: &ContractClause,
    eval: impl Fn(&ContractExpr) -> Option<Atom>,
) {
    match clause {
        ContractClause::Cmp { op, lhs, rhs } => {
            if let (Some(a), Some(b)) = (eval(lhs), eval(rhs)) {
                match op {
                    ContractCmp::Le => facts.add_le(a, b),
                    ContractCmp::Lt => facts.add_lt(a, b),
                    ContractCmp::Ge => facts.add_le(b, a),
                    ContractCmp::Gt => facts.add_lt(b, a),
                    ContractCmp::Eq => facts.add_eq(a, b),
                }
            }
        }
        ContractClause::Pow2(expr) => {
            if let Some(a) = eval(expr) {
                facts.add_pow2(a);
            }
        }
    }
}

fn check_contract_clause_atoms(
    facts: &ProofFacts,
    clause: &ContractClause,
    eval: impl Fn(&ContractExpr) -> Option<Atom>,
) -> Result<(), Option<CounterexampleWitness>> {
    match clause {
        ContractClause::Cmp { op, lhs, rhs } => {
            let (Some(a), Some(b)) = (eval(lhs), eval(rhs)) else {
                return Err(None);
            };
            match op {
                ContractCmp::Le => {
                    if facts.prove_le(a, b) {
                        Ok(())
                    } else {
                        Err(facts.counterexample_le(a, b))
                    }
                }
                ContractCmp::Lt => {
                    if facts.prove_lt(a, b) {
                        Ok(())
                    } else {
                        Err(facts.counterexample_lt(a, b))
                    }
                }
                ContractCmp::Ge => {
                    if facts.prove_le(b, a) {
                        Ok(())
                    } else {
                        Err(facts.counterexample_le(b, a))
                    }
                }
                ContractCmp::Gt => {
                    if facts.prove_lt(b, a) {
                        Ok(())
                    } else {
                        Err(facts.counterexample_lt(b, a))
                    }
                }
                ContractCmp::Eq => {
                    if facts.prove_le(a, b) && facts.prove_le(b, a) {
                        Ok(())
                    } else if !facts.prove_le(a, b) {
                        Err(facts.counterexample_le(a, b))
                    } else {
                        Err(facts.counterexample_le(b, a))
                    }
                }
            }
        }
        ContractClause::Pow2(expr) => {
            let Some(a) = eval(expr) else {
                return Err(None);
            };
            if facts.is_pow2(a) {
                Ok(())
            } else {
                Err(facts.counterexample_not_pow2(a))
            }
        }
    }
}

fn sorted_reg_vec(regs: &HashSet<u32>) -> Vec<u32> {
    let mut v: Vec<u32> = regs.iter().copied().collect();
    v.sort_unstable();
    v
}

fn witness_to_nonempty_map(
    witness: Option<&CounterexampleWitness>,
    fallback_entries: &[(&str, i128)],
) -> BTreeMap<String, i128> {
    let mut map = witness
        .map(CounterexampleWitness::to_string_map)
        .unwrap_or_default();
    if map.is_empty() {
        for &(k, v) in fallback_entries {
            map.insert(k.to_string(), v);
        }
    }
    map
}

fn build_subst_contract_obligation(
    facts: &ProofFacts,
    reg_types: &HashMap<u32, SysType>,
    clause: &ContractClause,
    eval: impl Fn(&ContractExpr) -> Option<Atom>,
) -> Option<SubstContractObligation> {
    match clause {
        ContractClause::Cmp { op, lhs, rhs } => {
            let (a, b) = (eval(lhs)?, eval(rhs)?);
            let lhs_len_reg = match a {
                Atom::SliceLen(r) => facts.find_reg_equal_to_len(r, reg_types),
                _ => None,
            };
            let rhs_len_reg = match b {
                Atom::SliceLen(r) => facts.find_reg_equal_to_len(r, reg_types),
                _ => None,
            };
            let rhs_ge_one = facts.prove_le(Atom::Const(1), b);
            Some(SubstContractObligation::Cmp {
                op: *op,
                lhs: a.to_diag_atom(),
                rhs: b.to_diag_atom(),
                lhs_len_reg,
                rhs_len_reg,
                rhs_ge_one,
            })
        }
        ContractClause::Pow2(expr) => {
            let a = eval(expr)?;
            let known_len_reg = match a {
                Atom::SliceLen(r) => facts.find_reg_equal_to_len(r, reg_types),
                _ => None,
            };
            Some(SubstContractObligation::Pow2 {
                target: a.to_diag_atom(),
                known_len_reg,
            })
        }
    }
}

#[derive(Clone)]
struct FnVerifier<'a> {
    func_name: &'a str,
    ret_type: &'a SysType,
    ensures: Vec<&'a ContractClause>,
    cells: &'a [ReflexCell],
    schemas: &'a HashMap<&'a str, &'a SchemaDef>,
    fn_sigs: &'a HashMap<&'a str, FnSig<'a>>,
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
    /// Currently LIVE linear `own<T>` registers (must be consumed exact-once before every exit).
    live_owners: HashSet<u32>,
    /// Linearly consumed `own<T>` registers and their consumption reason.
    consumed_owners: HashMap<u32, OwnConsumeReason>,
    /// Active `own_ro` / `own_mut` borrows in scope.
    own_borrows: Vec<OwnBorrowInfo>,
    /// Maps any slice derived from `own_ro`/`own_mut` (including `split_mut` children) to its `own<T>` owner.
    slice_owner: HashMap<u32, u32>,
    /// Maps any slice derived from `own_ro`/`own_mut` (including `split_mut` children) to its root borrow slice reg.
    borrow_root: HashMap<u32, u32>,
    /// Borrowed slices whose underlying `own<T>` was moved/freed or invalidated by a conflicting reborrow.
    revoked_own_slices: HashMap<u32, String>,
    /// Stack of registers used in enclosing scopes/loops for exact NLL borrow liveness analysis.
    outer_future_uses: Vec<HashSet<u32>>,
    /// Stack of `live_owners` snapshots at enclosing loop entry (for `break_loop`/`continue_loop`).
    loop_entry_live_owners: Vec<HashSet<u32>>,
    scope_slice_stack: Vec<Vec<u32>>,
    loop_depth: usize,
    in_reduce: bool,
    summary: FnProofSummary,
    /// True during inductive loop fixed-point probing (defers `ld`/`st`/contract errors until final pass).
    dry_run: bool,
    /// Active inductive invariant checks verified on every `set %r = val`.
    inv_checks: Vec<InvariantCheck>,
    /// Octagon snapshots collected at `continue_loop` statements for loop fixpoint widening.
    loop_continue_octs: Vec<Vec<OctagonDomain>>,
    /// Octagon snapshots collected at `break_loop` statements for sound post-loop exit joining.
    loop_break_octs: Vec<Vec<OctagonDomain>>,
    /// Current structural statement path within `Function::executable_body()`.
    stmt_path: Vec<StmtPathStep>,
    /// Maps `split_mut` child slice reg -> `(src_reg, mid_atom, is_left, split_stmt_path)`.
    split_origins: HashMap<u32, (u32, Atom, bool, Vec<StmtPathStep>)>,
}

fn verify_function<'a>(
    func: &'a Function,
    cells: &'a [ReflexCell],
    schemas: &'a HashMap<&'a str, &'a SchemaDef>,
    fn_sigs: &'a HashMap<&'a str, FnSig<'a>>,
) -> Result<FnProofSummary, ProofError> {
    let mut reg_types = HashMap::new();
    let mut ever_defined_regs = HashSet::new();
    let mut live_owners = HashSet::new();
    let mut noalias_mut_slices = 0usize;

    for p in &func.params {
        if reg_types.insert(p.reg, p.ty.clone()).is_some() {
            return Err(ProofError::new(
                func.name.clone(),
                format!("duplicate parameter register `%{}`", p.reg),
            ));
        }
        ever_defined_regs.insert(p.reg);
        if matches!(p.ty, SysType::MutSlice(_)) {
            noalias_mut_slices += 1;
        }
        if matches!(p.ty, SysType::Own(_)) {
            live_owners.insert(p.reg);
        }
    }

    let requires = func.requires_clauses();
    let ensures = func.ensures_clauses();
    let exec_body = func.executable_body();

    let mut verifier = FnVerifier {
        func_name: &func.name,
        ret_type: &func.ret_type,
        ensures,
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
        live_owners,
        consumed_owners: HashMap::new(),
        own_borrows: Vec::new(),
        slice_owner: HashMap::new(),
        borrow_root: HashMap::new(),
        revoked_own_slices: HashMap::new(),
        outer_future_uses: Vec::new(),
        loop_entry_live_owners: Vec::new(),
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
        loop_continue_octs: Vec::new(),
        loop_break_octs: Vec::new(),
        stmt_path: Vec::new(),
        split_origins: HashMap::new(),
    };

    let mut facts = ProofFacts::default();
    // Assume all function `requires` preconditions into the callee's Octagon domain!
    for clause in &requires {
        apply_contract_clause_atoms(&mut facts, clause, |e| {
            eval_contract_expr_callee(e, None, None)
        });
    }

    let flow = verifier.verify_stmts(exec_body, &mut facts)?;
    if !matches!(func.ret_type, SysType::Void) && !flow.always_returns {
        return Err(ProofError::new(
            func.name.clone(),
            format!(
                "non-void function `{}` (`-> {}`) must end with `ret <val>`",
                func.name,
                func.ret_type.display_name()
            ),
        ));
    }
    if !flow.always_returns && !verifier.live_owners.is_empty() {
        return Err(ProofError::new(
            func.name.clone(),
            format!(
                "OWNERSHIP VIOLATION (memory leak): owned buffer(s) {} not consumed before function exit (call `own_free` or transfer ownership)",
                format_reg_list(&verifier.live_owners)
            ),
        )
        .with_detail(ProofFailureDetail::Ownership {
            kind: OwnershipViolationKind::LeakAtFnExit,
            regs: sorted_reg_vec(&verifier.live_owners),
            moved_to: None,
        }));
    }

    verifier.summary.ssa_regs = verifier.ever_defined_regs.len();
    Ok(verifier.summary)
}

impl<'a> FnVerifier<'a> {
    fn err(&self, msg: impl Into<String>) -> ProofError {
        ProofError::new(self.func_name, msg).with_path(self.stmt_path.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn bounds_slice_err(
        &self,
        op: BoundsOpKind,
        slice_reg: u32,
        idx_atom: Atom,
        lanes: u16,
        facts: &ProofFacts,
        witness: Option<CounterexampleWitness>,
        msg: String,
    ) -> ProofError {
        let slice_len_key = format!("len(%{slice_reg})");
        let idx_fallback_val = match idx_atom {
            Atom::Const(c) => i128::from(c),
            _ => 0,
        };
        let mut witness_map = witness_to_nonempty_map(
            witness.as_ref(),
            &[(slice_len_key.as_str(), 0), ("index", idx_fallback_val)],
        );
        if let Atom::Const(c) = idx_atom {
            witness_map
                .entry("index".to_string())
                .or_insert(i128::from(c));
        }

        let known_len_reg = facts.find_reg_equal_to_len(slice_reg, &self.reg_types);
        let missing_pow2 = match idx_atom {
            Atom::Reg(r) => facts
                .unproven_bitmask_pow2
                .get(&r)
                .map(|&(cap, mask_r)| (cap.to_diag_atom(), mask_r)),
            _ => None,
        };
        let add_const_base = facts
            .decompose_add_const(idx_atom)
            .into_iter()
            .skip(1)
            .find(|&(_, k)| k >= 1)
            .map(|(base, k)| (base.to_diag_atom(), k));
        let affine_2d = match idx_atom {
            Atom::Reg(r) => facts.detect_affine_2d_context(r),
            _ => None,
        };
        let split_origin =
            self.split_origins
                .get(&slice_reg)
                .map(|(src_reg, mid, is_left, path)| SplitOriginContext {
                    src_reg: *src_reg,
                    mid: mid.to_diag_atom(),
                    is_left: *is_left,
                    split_stmt_path: path.clone(),
                    src_len_reg: facts.find_reg_equal_to_len(*src_reg, &self.reg_types),
                });
        let offset_for_len = add_const_base.map_or(u64::from(lanes), |(_, k)| k);
        let len_ge_offset = facts.prove_le(Atom::Const(offset_for_len), Atom::SliceLen(slice_reg));

        self.err(msg)
            .with_witness(witness_map)
            .with_detail(ProofFailureDetail::BoundsSlice {
                op,
                slice_reg,
                index: idx_atom.to_diag_atom(),
                lanes,
                known_len_reg,
                missing_pow2,
                add_const_base,
                affine_2d,
                split_origin,
                len_ge_offset,
                in_reduce: self.in_reduce,
                has_live_owners: !self.live_owners.is_empty(),
            })
    }

    fn check_slice_live(&mut self, slice_reg: u32) -> Result<(), ProofError> {
        if self.consumed_slices.contains(&slice_reg) {
            return Err(self
                .err(format!(
                    "LINEAR ALIAS VIOLATION: slice `%{slice_reg}` was already consumed by `split_mut` and cannot be reused"
                ))
                .with_detail(ProofFailureDetail::LinearAlias {
                    callee: None,
                    aliased_reg: slice_reg,
                    is_call_self_alias: false,
                }));
        }
        if let Some(reason) = self.revoked_own_slices.get(&slice_reg) {
            let mut e = self.err(reason.clone());
            if reason.contains("dangling borrow") {
                e = e.with_detail(ProofFailureDetail::Ownership {
                    kind: OwnershipViolationKind::DanglingBorrow,
                    regs: vec![slice_reg],
                    moved_to: None,
                });
            }
            return Err(e);
        }
        if let Some(&root) = self.borrow_root.get(&slice_reg) {
            for b in &mut self.own_borrows {
                if b.slice_reg == root {
                    b.used_at_least_once = true;
                }
            }
        }
        Ok(())
    }

    fn check_owner_live(&self, owner_reg: u32, op_name: &str) -> Result<ScalarType, ProofError> {
        if let Some(reason) = self.consumed_owners.get(&owner_reg) {
            let (msg, kind, moved_to) = match (op_name, reason) {
                ("own_free", OwnConsumeReason::Freed) => (
                    format!(
                        "OWNERSHIP VIOLATION (double-free): owned buffer `%{owner_reg}` was already freed"
                    ),
                    OwnershipViolationKind::DoubleFree,
                    None,
                ),
                (_, OwnConsumeReason::Freed) => (
                    format!(
                        "OWNERSHIP VIOLATION (use-after-free): owned buffer `%{owner_reg}` was already freed and cannot be used in `{op_name}`"
                    ),
                    OwnershipViolationKind::UseAfterFree,
                    None,
                ),
                (_, OwnConsumeReason::MovedTo(dst)) => (
                    format!(
                        "OWNERSHIP VIOLATION (use-after-move): owned buffer `%{owner_reg}` was already moved to `%{dst}` and cannot be used in `{op_name}`"
                    ),
                    OwnershipViolationKind::UseAfterMove,
                    Some(*dst),
                ),
                (_, OwnConsumeReason::Returned) => (
                    format!(
                        "OWNERSHIP VIOLATION (use-after-move): owned buffer `%{owner_reg}` was already returned"
                    ),
                    OwnershipViolationKind::UseAfterMove,
                    None,
                ),
                (_, OwnConsumeReason::PassedToCall(callee)) => (
                    format!(
                        "OWNERSHIP VIOLATION (use-after-move): owned buffer `%{owner_reg}` was already moved into `call {callee}` and cannot be used in `{op_name}`"
                    ),
                    OwnershipViolationKind::UseAfterMove,
                    None,
                ),
            };
            return Err(self.err(msg).with_detail(ProofFailureDetail::Ownership {
                kind,
                regs: vec![owner_reg],
                moved_to,
            }));
        }
        let ty = self
            .reg_types
            .get(&owner_reg)
            .ok_or_else(|| self.err(format!("undefined owned buffer `%{owner_reg}`")))?;
        match ty {
            SysType::Own(elem) => Ok(*elem),
            other => Err(self.err(format!(
                "`{op_name}` operand `%{owner_reg}` has type `{}`, expected `own<T>`",
                other.display_name()
            ))),
        }
    }

    fn borrow_used_later(&self, root_slice: u32, remaining: &[Stmt]) -> bool {
        let mut future = HashSet::new();
        collect_used_regs_in_stmts(remaining, &mut future);
        for set in &self.outer_future_uses {
            future.extend(set.iter().copied());
        }
        if future.contains(&root_slice) {
            return true;
        }
        self.borrow_root
            .iter()
            .any(|(&s, &root)| root == root_slice && future.contains(&s))
    }

    fn revoke_borrow_family(&mut self, root_slice: u32, reason: String) {
        let descendants: Vec<u32> = self
            .borrow_root
            .iter()
            .filter_map(|(&s, &root)| (root == root_slice).then_some(s))
            .collect();
        self.revoked_own_slices.insert(root_slice, reason.clone());
        for s in descendants {
            self.revoked_own_slices.insert(s, reason.clone());
        }
    }

    fn check_no_borrows_used_after_consume(
        &mut self,
        owner_reg: u32,
        action: &str,
        remaining: &[Stmt],
    ) -> Result<(), ProofError> {
        let owner_borrows: Vec<OwnBorrowInfo> = self
            .own_borrows
            .iter()
            .filter(|b| b.owner_reg == owner_reg)
            .cloned()
            .collect();
        for b in &owner_borrows {
            if self.borrow_used_later(b.slice_reg, remaining) {
                return Err(self
                    .err(format!(
                        "OWNERSHIP VIOLATION (dangling borrow): cannot {action} owned buffer `%{owner_reg}` while borrowed slice `%{}` is still used afterward",
                        b.slice_reg
                    ))
                    .with_detail(ProofFailureDetail::Ownership {
                        kind: OwnershipViolationKind::DanglingBorrow,
                        regs: vec![owner_reg, b.slice_reg],
                        moved_to: None,
                    }));
            }
        }
        self.own_borrows.retain(|b| b.owner_reg != owner_reg);
        for b in owner_borrows {
            self.revoke_borrow_family(
                b.slice_reg,
                format!(
                    "OWNERSHIP VIOLATION (dangling borrow): borrowed slice `%{}` cannot be used after owned buffer `%{owner_reg}` was {action}d",
                    b.slice_reg
                ),
            );
        }
        Ok(())
    }

    fn check_early_exit_safety(&self, op_name: &str, facts: &ProofFacts) -> Result<(), ProofError> {
        if !self.live_owners.is_empty() {
            return Err(self
                .err(format!(
                    "OWNERSHIP VIOLATION (memory leak): early-exit `{op_name}` would leak live owned buffer(s) {} on failure path (place guards before `own_alloc`)",
                    format_reg_list(&self.live_owners)
                ))
                .with_detail(ProofFailureDetail::Ownership {
                    kind: OwnershipViolationKind::LeakAtEarlyExit,
                    regs: sorted_reg_vec(&self.live_owners),
                    moved_to: None,
                }));
        }
        // If function declares `ensures` on a `usize` return value, an implicit early-exit
        // returns default `0`, so `ensures` must also hold for `ret = 0` under pre-guard facts!
        if !self.dry_run
            && *self.ret_type == SysType::Scalar(ScalarType::Usize)
            && !self.ensures.is_empty()
        {
            for clause in &self.ensures {
                if let Err(witness) = check_contract_clause_atoms(facts, clause, |e| {
                    eval_contract_expr_callee(e, Some(Atom::Const(0)), None)
                }) {
                    let mut wmap = witness_to_nonempty_map(witness.as_ref(), &[("ret", 0)]);
                    wmap.entry("ret".to_string()).or_insert(0);
                    let mut e = self
                        .err(format!(
                            "CONTRACT VIOLATION (ensures): early-exit `{op_name}` returns default `0`, which may violate postcondition `{clause}`{}",
                            format_witness_suffix(witness)
                        ))
                        .with_witness(wmap);
                    if let Some(obligation) =
                        build_subst_contract_obligation(facts, &self.reg_types, clause, |ex| {
                            eval_contract_expr_callee(ex, Some(Atom::Const(0)), None)
                        })
                    {
                        e = e.with_detail(ProofFailureDetail::ContractEnsures {
                            obligation,
                            is_early_exit: true,
                            early_exit_op: Some(op_name.to_string()),
                            ret_reg: None,
                            ret_const: Some(0),
                            ret_is_own: false,
                            clause: (*clause).clone(),
                        });
                    }
                    return Err(e);
                }
            }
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
            self.slice_owner.remove(&sreg);
            self.borrow_root.remove(&sreg);
            self.own_borrows.retain(|b| b.slice_reg != sreg);
            self.revoked_own_slices.remove(&sreg);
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
                    if exp.is_unsigned() && *v < 0 {
                        return Err(self.err(format!(
                            "negative literal `{v}` invalid for unsigned type `{}`",
                            exp.name()
                        )));
                    }
                    Ok(exp)
                } else if *v > i128::from(u64::MAX) || *v < i128::from(i64::MIN) {
                    Ok(ScalarType::I128)
                } else {
                    Ok(ScalarType::I64)
                }
            }
            Operand::UIntLit(v) => {
                if let Some(exp) = expected {
                    if exp != ScalarType::U128 {
                        return Err(self.err(format!(
                            "u128 literal `{v}` exceeds range of `{}`",
                            exp.name()
                        )));
                    }
                    Ok(ScalarType::U128)
                } else {
                    Ok(ScalarType::U128)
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

    fn operand_vec_type(&self, op: &Operand) -> Result<(ScalarType, u16), ProofError> {
        let r = op
            .as_reg()
            .ok_or_else(|| self.err("expected SIMD `vec<T, L>` register operand"))?;
        let actual = self
            .reg_types
            .get(&r)
            .ok_or_else(|| self.err(format!("use of undefined SSA register `%{r}`")))?;
        match actual {
            SysType::Vec(elem, lanes) => {
                if !is_valid_simd_spec(*elem, *lanes) {
                    return Err(self.err(format!(
                        "invalid SIMD vector type `{}` on `%{r}`",
                        actual.display_name()
                    )));
                }
                Ok((*elem, *lanes))
            }
            other => Err(self.err(format!(
                "register `%{r}` has type `{}`, expected SIMD `vec<T, L>`",
                other.display_name()
            ))),
        }
    }

    fn operand_value_type(&self, op: &Operand, expected: &SysType) -> Result<(), ProofError> {
        match expected {
            SysType::Scalar(s) => {
                self.operand_scalar_type(op, Some(*s))?;
                Ok(())
            }
            SysType::Vec(elem, lanes) => {
                if !is_valid_simd_spec(*elem, *lanes) {
                    return Err(self.err(format!(
                        "unsupported SIMD vector type `{}` (allowed lanes: 2, 4, 8, 16, 32, 64)",
                        expected.display_name()
                    )));
                }
                let (actual_elem, actual_lanes) = self.operand_vec_type(op)?;
                if actual_elem != *elem || actual_lanes != *lanes {
                    return Err(self.err(format!(
                        "SIMD operand has type `vec<{}, {actual_lanes}>`, expected `{}`",
                        actual_elem.name(),
                        expected.display_name()
                    )));
                }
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
                "expected scalar, `vec<T, L>`, or `res<T, E>` value type, got `{}`",
                other.display_name()
            ))),
        }
    }

    fn operand_to_usize_atom(&self, op: &Operand) -> Result<Atom, ProofError> {
        self.operand_scalar_type(op, Some(ScalarType::Usize))?;
        match op {
            Operand::Reg(r) => Ok(Atom::Reg(*r)),
            Operand::IntLit(v) if *v >= 0 && *v <= i128::from(u64::MAX) => {
                Ok(Atom::Const(*v as u64))
            }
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

        for (stmt_idx, stmt) in stmts.iter().enumerate() {
            self.stmt_path.push(StmtPathStep::Stmt(stmt_idx));
            let remaining = &stmts[stmt_idx + 1..];
            match stmt {
                Stmt::Requires(_) | Stmt::Ensures(_) => {
                    return Err(self.err(
                        "`requires`/`ensures` contract clauses may only appear at the top of a function before executable statements",
                    ));
                }
                Stmt::GuardLe { lhs, rhs } => {
                    self.check_early_exit_safety("guard <=", facts)?;
                    let a = self.operand_to_usize_atom(lhs)?;
                    let b = self.operand_to_usize_atom(rhs)?;
                    facts.add_le_guarded(a, b);
                    self.summary.entry_guards += 1;
                }
                Stmt::GuardPow2 { op } => {
                    self.check_early_exit_safety("guard_pow2", facts)?;
                    let a = self.operand_to_usize_atom(op)?;
                    facts.add_pow2(a);
                    self.summary.entry_guards += 1;
                }
                Stmt::ArenaAlloc {
                    dst_reg,
                    elem_ty,
                    arena_reg,
                    count,
                    align,
                } => {
                    self.check_early_exit_safety("arena_alloc", facts)?;
                    if let Some(a) = align {
                        if !is_valid_align(*a) {
                            return Err(self.err(format!(
                                "unsupported alignment `align({a})` in `arena_alloc` (supported: 16, 32, 64)"
                            )));
                        }
                    }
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
                Stmt::OwnAlloc {
                    dst_reg,
                    elem_ty,
                    count,
                    align,
                } => {
                    if self.in_reduce {
                        return Err(
                            self.err("`own_alloc` is forbidden inside associative `reduce_*` body")
                        );
                    }
                    if let Some(a) = align {
                        if !is_valid_align(*a) {
                            return Err(self.err(format!(
                                "unsupported alignment `align({a})` in `own_alloc` (supported: 16, 32, 64)"
                            )));
                        }
                    }
                    if self.ever_defined_regs.contains(dst_reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{dst_reg}` assigned more than once"
                        )));
                    }
                    let count_atom = self.operand_to_usize_atom(count)?;
                    self.reg_types.insert(*dst_reg, SysType::Own(*elem_ty));
                    self.ever_defined_regs.insert(*dst_reg);
                    self.live_owners.insert(*dst_reg);
                    facts.add_eq(Atom::SliceLen(*dst_reg), count_atom);
                }
                Stmt::OwnRo {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                } => {
                    if self.ever_defined_regs.contains(dst_reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{dst_reg}` assigned more than once"
                        )));
                    }
                    let owner_elem = self.check_owner_live(*owner_reg, "own_ro")?;
                    if owner_elem != *elem_ty {
                        return Err(self.err(format!(
                            "`own_ro` type mismatch: owned buffer `%{owner_reg}` has element type `{}`, cannot borrow as `ro<{}>`",
                            owner_elem.name(),
                            elem_ty.name()
                        )));
                    }
                    // Reject if an active mutable borrow of `%owner_reg` exists; retire dead NLL mut borrows.
                    let mut ended_mut = Vec::new();
                    for b in &self.own_borrows {
                        if b.owner_reg == *owner_reg && b.is_mut {
                            if self.borrow_used_later(b.slice_reg, remaining)
                                || !b.used_at_least_once
                            {
                                return Err(self.err(format!(
                                    "LINEAR ALIAS VIOLATION: owned buffer `%{owner_reg}` has an active mutable borrow `%{}` and cannot also be borrowed via `own_ro`",
                                    b.slice_reg
                                )));
                            }
                            ended_mut.push(b.slice_reg);
                        }
                    }
                    for s in ended_mut {
                        self.own_borrows.retain(|b| b.slice_reg != s);
                        self.revoke_borrow_family(
                            s,
                            format!(
                                "LINEAR ALIAS VIOLATION: mutable borrow `%{s}` of `%{owner_reg}` was superseded by `own_ro %{dst_reg}`"
                            ),
                        );
                    }
                    self.reg_types.insert(*dst_reg, SysType::RoSlice(*elem_ty));
                    self.ever_defined_regs.insert(*dst_reg);
                    self.record_scoped_slice(*dst_reg);
                    self.slice_owner.insert(*dst_reg, *owner_reg);
                    self.borrow_root.insert(*dst_reg, *dst_reg);
                    self.own_borrows.push(OwnBorrowInfo {
                        slice_reg: *dst_reg,
                        owner_reg: *owner_reg,
                        is_mut: false,
                        used_at_least_once: false,
                    });
                    facts.add_eq(Atom::SliceLen(*dst_reg), Atom::SliceLen(*owner_reg));
                }
                Stmt::OwnMut {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                } => {
                    if self.in_reduce {
                        return Err(
                            self.err("`own_mut` is forbidden inside associative `reduce_*` body")
                        );
                    }
                    if self.ever_defined_regs.contains(dst_reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{dst_reg}` assigned more than once"
                        )));
                    }
                    let owner_elem = self.check_owner_live(*owner_reg, "own_mut")?;
                    if owner_elem != *elem_ty {
                        return Err(self.err(format!(
                            "`own_mut` type mismatch: owned buffer `%{owner_reg}` has element type `{}`, cannot borrow as `mut<{}>`",
                            owner_elem.name(),
                            elem_ty.name()
                        )));
                    }
                    // Reject if ANY active borrow (ro or mut) of `%owner_reg` exists; retire dead NLL borrows.
                    let mut ended = Vec::new();
                    for b in &self.own_borrows {
                        if b.owner_reg == *owner_reg {
                            if self.borrow_used_later(b.slice_reg, remaining)
                                || !b.used_at_least_once
                            {
                                let kind = if b.is_mut { "mutable" } else { "read-only" };
                                return Err(self.err(format!(
                                    "LINEAR ALIAS VIOLATION: owned buffer `%{owner_reg}` already has an active {kind} borrow `%{}` and cannot be mutably borrowed via `own_mut`",
                                    b.slice_reg
                                )));
                            }
                            ended.push(b.slice_reg);
                        }
                    }
                    for s in ended {
                        self.own_borrows.retain(|b| b.slice_reg != s);
                        self.revoke_borrow_family(
                            s,
                            format!(
                                "LINEAR ALIAS VIOLATION: borrow `%{s}` of `%{owner_reg}` was superseded by `own_mut %{dst_reg}`"
                            ),
                        );
                    }
                    self.reg_types.insert(*dst_reg, SysType::MutSlice(*elem_ty));
                    self.ever_defined_regs.insert(*dst_reg);
                    self.record_scoped_slice(*dst_reg);
                    self.slice_owner.insert(*dst_reg, *owner_reg);
                    self.borrow_root.insert(*dst_reg, *dst_reg);
                    self.own_borrows.push(OwnBorrowInfo {
                        slice_reg: *dst_reg,
                        owner_reg: *owner_reg,
                        is_mut: true,
                        used_at_least_once: false,
                    });
                    facts.add_eq(Atom::SliceLen(*dst_reg), Atom::SliceLen(*owner_reg));
                    self.summary.noalias_mut_slices += 1;
                }
                Stmt::OwnMove {
                    dst_reg,
                    elem_ty,
                    src_reg,
                } => {
                    if self.in_reduce {
                        return Err(
                            self.err("`own_move` is forbidden inside associative `reduce_*` body")
                        );
                    }
                    if self.ever_defined_regs.contains(dst_reg) {
                        return Err(self.err(format!(
                            "SSA single-assignment violation: `%{dst_reg}` assigned more than once"
                        )));
                    }
                    let src_elem = self.check_owner_live(*src_reg, "own_move")?;
                    if src_elem != *elem_ty {
                        return Err(self.err(format!(
                            "`own_move` type mismatch: source `%{src_reg}` has type `own<{}>`, target expects `own<{}>`",
                            src_elem.name(),
                            elem_ty.name()
                        )));
                    }
                    self.check_no_borrows_used_after_consume(*src_reg, "move", remaining)?;
                    self.live_owners.remove(src_reg);
                    self.consumed_owners
                        .insert(*src_reg, OwnConsumeReason::MovedTo(*dst_reg));
                    self.reg_types.insert(*dst_reg, SysType::Own(*elem_ty));
                    self.ever_defined_regs.insert(*dst_reg);
                    self.live_owners.insert(*dst_reg);
                    facts.add_eq(Atom::SliceLen(*dst_reg), Atom::SliceLen(*src_reg));
                }
                Stmt::OwnFree { owner_reg } => {
                    if self.in_reduce {
                        return Err(
                            self.err("`own_free` is forbidden inside associative `reduce_*` body")
                        );
                    }
                    let _ = self.check_owner_live(*owner_reg, "own_free")?;
                    self.check_no_borrows_used_after_consume(*owner_reg, "free", remaining)?;
                    self.live_owners.remove(owner_reg);
                    self.consumed_owners
                        .insert(*owner_reg, OwnConsumeReason::Freed);
                }
                Stmt::CallVoid { callee, args } => {
                    if self.in_reduce {
                        return Err(self.err(
                            "side-effecting `call` statement is forbidden inside associative `reduce_*` body",
                        ));
                    }
                    self.verify_call_common(callee, args, None, &SysType::Void, facts, remaining)?;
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
                    if let Some(&owner) = self.slice_owner.get(src_reg) {
                        self.slice_owner.insert(*left_reg, owner);
                        self.slice_owner.insert(*right_reg, owner);
                    }
                    if let Some(&root) = self.borrow_root.get(src_reg) {
                        self.borrow_root.insert(*left_reg, root);
                        self.borrow_root.insert(*right_reg, root);
                    }
                    self.split_origins.insert(
                        *left_reg,
                        (*src_reg, mid_atom, true, self.stmt_path.clone()),
                    );
                    self.split_origins.insert(
                        *right_reg,
                        (*src_reg, mid_atom, false, self.stmt_path.clone()),
                    );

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
                            return Err(self
                                .err(format!(
                                    "cannot mutate read-only slice/table `%{table_reg}` (`soa_ro<{s}>`) via `col_mut`"
                                ))
                                .with_detail(ProofFailureDetail::ReadOnlyMutation {
                                    slice_reg: *table_reg,
                                    is_soa_table: true,
                                }));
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
                    self.check_early_exit_safety("try_ret", facts)?;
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
                    if let Some(entry_live) = self.loop_entry_live_owners.last() {
                        if self.live_owners != *entry_live {
                            let leaked: HashSet<u32> =
                                self.live_owners.difference(entry_live).copied().collect();
                            if !leaked.is_empty() {
                                return Err(self
                                    .err(format!(
                                        "OWNERSHIP VIOLATION (memory leak): loop-local owned buffer(s) {} leaked at `break_loop`",
                                        format_reg_list(&leaked)
                                    ))
                                    .with_detail(ProofFailureDetail::Ownership {
                                        kind: OwnershipViolationKind::LeakAtRet,
                                        regs: sorted_reg_vec(&leaked),
                                        moved_to: None,
                                    }));
                            }
                            let consumed: HashSet<u32> =
                                entry_live.difference(&self.live_owners).copied().collect();
                            return Err(self
                                .err(format!(
                                    "OWNERSHIP VIOLATION (loop consumption): outer owned buffer(s) {} cannot be consumed before `break_loop`",
                                    format_reg_list(&consumed)
                                ))
                                .with_detail(ProofFailureDetail::Ownership {
                                    kind: OwnershipViolationKind::LoopConsumption,
                                    regs: sorted_reg_vec(&consumed),
                                    moved_to: None,
                                }));
                        }
                    }
                    if let Some(breaks) = self.loop_break_octs.last_mut() {
                        breaks.push(facts.oct.clone());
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
                    if let Some(entry_live) = self.loop_entry_live_owners.last() {
                        if self.live_owners != *entry_live {
                            let leaked: HashSet<u32> =
                                self.live_owners.difference(entry_live).copied().collect();
                            if !leaked.is_empty() {
                                return Err(self
                                    .err(format!(
                                        "OWNERSHIP VIOLATION (memory leak): loop-local owned buffer(s) {} leaked at `continue_loop`",
                                        format_reg_list(&leaked)
                                    ))
                                    .with_detail(ProofFailureDetail::Ownership {
                                        kind: OwnershipViolationKind::LeakAtRet,
                                        regs: sorted_reg_vec(&leaked),
                                        moved_to: None,
                                    }));
                            }
                            let consumed: HashSet<u32> =
                                entry_live.difference(&self.live_owners).copied().collect();
                            return Err(self
                                .err(format!(
                                    "OWNERSHIP VIOLATION (loop consumption): outer owned buffer(s) {} cannot be consumed before `continue_loop`",
                                    format_reg_list(&consumed)
                                ))
                                .with_detail(ProofFailureDetail::Ownership {
                                    kind: OwnershipViolationKind::LoopConsumption,
                                    regs: sorted_reg_vec(&consumed),
                                    moved_to: None,
                                }));
                        }
                    }
                    if let Some(conts) = self.loop_continue_octs.last_mut() {
                        conts.push(facts.oct.clone());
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
                        let inherited_pow2 = facts.is_pow2(val_atom);
                        if !val_atom.mentions_reg(*reg) {
                            // Capture any non-octagon bounds (e.g. from unmaterialized add_const)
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
                            // Tightly-closed Octagon preserves all transitive relations on `val_atom`
                            // when `reg` is forgotten, then copies every relational invariant via `==`!
                            facts.kill_reg(*reg);
                            facts.add_eq(Atom::Reg(*reg), val_atom);
                            for u in inherited_uppers {
                                facts.add_le(Atom::Reg(*reg), u);
                            }
                            for u in inherited_strict {
                                facts.add_lt(Atom::Reg(*reg), u);
                            }
                            if inherited_pow2 {
                                facts.add_pow2(Atom::Reg(*reg));
                            }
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
                            return Err(self
                                .err(format!(
                                    "cannot mutate read-only slice `%{slice_reg}` (`{}`)",
                                    slice_ty.display_name()
                                ))
                                .with_detail(ProofFailureDetail::ReadOnlyMutation {
                                    slice_reg: *slice_reg,
                                    is_soa_table: false,
                                }))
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
                        let witness = facts.counterexample_lt(idx_atom, Atom::SliceLen(*slice_reg));
                        let msg = format!(
                            "UNPROVEN BOUNDS on `st %{slice_reg} {:?}`: compiler could not prove `index < len(%{slice_reg})`{} (hint: clamp bound with `min`, `guard <=`, or `for_range`)",
                            index,
                            format_witness_suffix(witness.clone())
                        );
                        return Err(self.bounds_slice_err(
                            BoundsOpKind::Store,
                            *slice_reg,
                            idx_atom,
                            1,
                            facts,
                            witness,
                            msg,
                        ));
                    }
                    self.summary.proven_stores += 1;
                }
                Stmt::VStore {
                    slice_reg,
                    index,
                    value,
                } => {
                    if self.in_reduce {
                        return Err(
                            self.err("`v_store` is forbidden inside associative `reduce_*` body")
                        );
                    }
                    self.check_slice_live(*slice_reg)?;
                    let slice_ty = self
                        .reg_types
                        .get(slice_reg)
                        .ok_or_else(|| self.err(format!("undefined slice `%{slice_reg}`")))?;
                    let elem_ty = match slice_ty {
                        SysType::MutSlice(t) => *t,
                        SysType::RoSlice(_) => {
                            return Err(self
                                .err(format!(
                                    "cannot mutate read-only slice `%{slice_reg}` (`{}`) via `v_store`",
                                    slice_ty.display_name()
                                ))
                                .with_detail(ProofFailureDetail::ReadOnlyMutation {
                                    slice_reg: *slice_reg,
                                    is_soa_table: false,
                                }));
                        }
                        _ => {
                            return Err(self.err(format!(
                                "`v_store` target `%{slice_reg}` is not a `mut<T>` slice"
                            )));
                        }
                    };
                    let idx_atom = self.operand_to_usize_atom(index)?;
                    let (vec_elem, lanes) = self.operand_vec_type(value)?;
                    if vec_elem != elem_ty {
                        return Err(self.err(format!(
                            "`v_store` type mismatch: slice `%{slice_reg}` has element type `{}`, cannot store `vec<{}, {lanes}>`",
                            elem_ty.name(),
                            vec_elem.name()
                        )));
                    }
                    if !self.dry_run
                        && !facts.prove_add_le(
                            idx_atom,
                            u64::from(lanes),
                            Atom::SliceLen(*slice_reg),
                        )
                    {
                        let witness = facts.counterexample_add_le(
                            idx_atom,
                            u64::from(lanes),
                            Atom::SliceLen(*slice_reg),
                        );
                        let msg = format!(
                            "UNPROVEN BOUNDS on `v_store %{slice_reg} {:?}`: compiler could not prove `index + {lanes} <= len(%{slice_reg})`{} (hint: loop over `div len {lanes}` with `mul %k {lanes}`, or guard `idx + {lanes} <= len`)",
                            index,
                            format_witness_suffix(witness.clone())
                        );
                        return Err(self.bounds_slice_err(
                            BoundsOpKind::VStore,
                            *slice_reg,
                            idx_atom,
                            lanes,
                            facts,
                            witness,
                            msg,
                        ));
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
                    let pre_regs: HashSet<u32> = self.reg_types.keys().copied().collect();
                    let pre_live_owners = self.live_owners.clone();

                    let mut loop_used = HashSet::new();
                    collect_used_regs_in_stmts(body, &mut loop_used);
                    collect_used_regs_in_stmts(remaining, &mut loop_used);
                    loop_used.retain(|r| pre_regs.contains(r));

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

                    let seed_for_facts =
                        |target_facts: &mut ProofFacts,
                         c: &LoopCandidates,
                         oct_inv: Option<&OctagonDomain>| {
                            if let Some(inv) = oct_inv {
                                target_facts.oct = inv.clone();
                                target_facts.kill_structural_all(&mutated);
                            } else {
                                target_facts.kill_all(&mutated);
                            }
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

                    self.outer_future_uses.push(loop_used);
                    self.loop_entry_live_owners.push(pre_live_owners.clone());

                    // Fixed-point refinement for mutable `usize` vars across `for_range`
                    loop {
                        if cands.is_empty() {
                            break;
                        }
                        let mut probe_facts = facts.clone();
                        seed_for_facts(&mut probe_facts, &cands, None);
                        let mut probe_verifier = self.clone();
                        probe_verifier.dry_run = true;
                        probe_verifier.inv_checks = vec![InvariantCheck::new(&cands)];
                        probe_verifier.loop_depth += 1;
                        probe_verifier.stmt_path.push(StmtPathStep::LoopBody);
                        probe_verifier.verify_scoped_block(body, &mut probe_facts)?;
                        let check = probe_verifier.inv_checks.pop().unwrap();
                        if !cands.prune(&check) {
                            break;
                        }
                    }

                    // Octagon widening fixpoint to discover relational invariants across mutated vars
                    let mut oct_inv: Option<OctagonDomain> = None;
                    if !mutated.is_empty() {
                        let mut inv = facts.oct.clone();
                        inv.retain_vars(|v| match v {
                            OctVar::Reg(r) | OctVar::SliceLen(r) => pre_regs.contains(&r),
                        });
                        for _ in 0..8 {
                            let mut probe_facts = facts.clone();
                            seed_for_facts(&mut probe_facts, &cands, Some(&inv));
                            let mut probe_verifier = self.clone();
                            probe_verifier.dry_run = true;
                            probe_verifier.loop_depth += 1;
                            probe_verifier.loop_continue_octs.push(Vec::new());
                            probe_verifier.loop_break_octs.push(Vec::new());
                            probe_verifier.stmt_path.push(StmtPathStep::LoopBody);
                            let bf = probe_verifier.verify_scoped_block(body, &mut probe_facts)?;
                            let conts = probe_verifier.loop_continue_octs.pop().unwrap_or_default();
                            let mut post = OctagonDomain::new_non_negative();
                            post.set_unsat();
                            if !bf.always_exits {
                                post = post.join(&probe_facts.oct);
                            }
                            for co in conts {
                                post = post.join(&co);
                            }
                            post.retain_vars(|v| match v {
                                OctVar::Reg(r) | OctVar::SliceLen(r) => pre_regs.contains(&r),
                            });
                            if inv.subsumes(&post) {
                                oct_inv = Some(inv);
                                break;
                            }
                            let joined = inv.join(&post);
                            inv = inv.widen(&joined);
                        }
                    }

                    let mut inner_facts = facts.clone();
                    seed_for_facts(&mut inner_facts, &cands, oct_inv.as_ref());
                    self.loop_depth += 1;
                    self.loop_continue_octs.push(Vec::new());
                    self.loop_break_octs.push(Vec::new());
                    self.stmt_path.push(StmtPathStep::LoopBody);
                    let res = self.verify_scoped_block(body, &mut inner_facts);
                    self.stmt_path.pop();
                    let _ = self.loop_continue_octs.pop();
                    let break_octs = self.loop_break_octs.pop().unwrap_or_default();
                    self.loop_depth -= 1;
                    self.outer_future_uses.pop();
                    self.loop_entry_live_owners.pop();
                    self.reg_types.remove(idx_reg);
                    let body_flow = res?;

                    if !body_flow.always_exits && self.live_owners != pre_live_owners {
                        let leaked: HashSet<u32> = self
                            .live_owners
                            .difference(&pre_live_owners)
                            .copied()
                            .collect();
                        if !leaked.is_empty() {
                            return Err(self
                                .err(format!(
                                    "OWNERSHIP VIOLATION (memory leak): owned buffer(s) {} allocated inside `for_range` not freed before end of iteration",
                                    format_reg_list(&leaked)
                                ))
                                .with_detail(ProofFailureDetail::Ownership {
                                    kind: OwnershipViolationKind::LeakInLoop,
                                    regs: sorted_reg_vec(&leaked),
                                    moved_to: None,
                                }));
                        }
                        let consumed: HashSet<u32> = pre_live_owners
                            .difference(&self.live_owners)
                            .copied()
                            .collect();
                        return Err(self
                            .err(format!(
                                "OWNERSHIP VIOLATION (loop consumption): outer owned buffer(s) {} cannot be consumed inside `for_range`",
                                format_reg_list(&consumed)
                            ))
                            .with_detail(ProofFailureDetail::Ownership {
                                kind: OwnershipViolationKind::LoopConsumption,
                                regs: sorted_reg_vec(&consumed),
                                moved_to: None,
                            }));
                    }
                    self.live_owners = pre_live_owners;

                    if let Some(mut post_oct) = oct_inv {
                        for bo in break_octs {
                            let mut b = bo;
                            b.retain_vars(|v| match v {
                                OctVar::Reg(r) | OctVar::SliceLen(r) => pre_regs.contains(&r),
                            });
                            post_oct = post_oct.join(&b);
                        }
                        facts.oct = post_oct;
                        facts.kill_structural_all(&mutated);
                    } else {
                        facts.kill_all(&mutated);
                    }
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
                    let pre_regs: HashSet<u32> = self.reg_types.keys().copied().collect();
                    let pre_live_owners = self.live_owners.clone();

                    let mut loop_used = HashSet::new();
                    collect_used_regs_in_operand(lhs, &mut loop_used);
                    collect_used_regs_in_operand(rhs, &mut loop_used);
                    collect_used_regs_in_stmts(body, &mut loop_used);
                    collect_used_regs_in_stmts(remaining, &mut loop_used);
                    loop_used.retain(|r| pre_regs.contains(r));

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

                    let seed_while_facts =
                        |target_facts: &mut ProofFacts,
                         c: &LoopCandidates,
                         oct_inv: Option<&OctagonDomain>| {
                            if let Some(inv) = oct_inv {
                                target_facts.oct = inv.clone();
                                target_facts.kill_structural_all(&mutated);
                            } else {
                                target_facts.kill_all(&mutated);
                            }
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

                    self.outer_future_uses.push(loop_used);
                    self.loop_entry_live_owners.push(pre_live_owners.clone());

                    // Fixed-point refinement: retain ONLY candidates inductively preserved
                    // across every `set` in the loop body (strict `<`, non-strict `<=`, lower `>=`)!
                    loop {
                        if cands.is_empty() {
                            break;
                        }
                        let mut probe_facts = facts.clone();
                        seed_while_facts(&mut probe_facts, &cands, None);
                        let mut probe_verifier = self.clone();
                        probe_verifier.dry_run = true;
                        probe_verifier.inv_checks = vec![InvariantCheck::new(&cands)];
                        probe_verifier.loop_depth += 1;
                        probe_verifier.stmt_path.push(StmtPathStep::LoopBody);
                        probe_verifier.verify_scoped_block(body, &mut probe_facts)?;
                        let check = probe_verifier.inv_checks.pop().unwrap();
                        if !cands.prune(&check) {
                            break;
                        }
                    }

                    // Octagon widening fixpoint to discover relational loop invariants!
                    let mut oct_inv: Option<OctagonDomain> = None;
                    if common == ScalarType::Usize && !mutated.is_empty() {
                        let mut inv = facts.oct.clone();
                        inv.retain_vars(|v| match v {
                            OctVar::Reg(r) | OctVar::SliceLen(r) => pre_regs.contains(&r),
                        });
                        for _ in 0..8 {
                            let mut probe_facts = facts.clone();
                            seed_while_facts(&mut probe_facts, &cands, Some(&inv));
                            let mut probe_verifier = self.clone();
                            probe_verifier.dry_run = true;
                            probe_verifier.loop_depth += 1;
                            probe_verifier.loop_continue_octs.push(Vec::new());
                            probe_verifier.loop_break_octs.push(Vec::new());
                            probe_verifier.stmt_path.push(StmtPathStep::LoopBody);
                            let bf = probe_verifier.verify_scoped_block(body, &mut probe_facts)?;
                            let conts = probe_verifier.loop_continue_octs.pop().unwrap_or_default();
                            let mut post = OctagonDomain::new_non_negative();
                            post.set_unsat();
                            if !bf.always_exits {
                                post = post.join(&probe_facts.oct);
                            }
                            for co in conts {
                                post = post.join(&co);
                            }
                            post.retain_vars(|v| match v {
                                OctVar::Reg(r) | OctVar::SliceLen(r) => pre_regs.contains(&r),
                            });
                            if inv.subsumes(&post) {
                                oct_inv = Some(inv);
                                break;
                            }
                            let joined = inv.join(&post);
                            inv = inv.widen(&joined);
                        }
                    }

                    // Final authoritative verification pass using ONLY proven inductive invariants!
                    let mut loop_facts = facts.clone();
                    seed_while_facts(&mut loop_facts, &cands, oct_inv.as_ref());
                    self.loop_depth += 1;
                    self.loop_continue_octs.push(Vec::new());
                    self.loop_break_octs.push(Vec::new());
                    self.stmt_path.push(StmtPathStep::LoopBody);
                    let res = self.verify_scoped_block(body, &mut loop_facts);
                    self.stmt_path.pop();
                    let _ = self.loop_continue_octs.pop();
                    let break_octs = self.loop_break_octs.pop().unwrap_or_default();
                    self.loop_depth -= 1;
                    self.outer_future_uses.pop();
                    self.loop_entry_live_owners.pop();
                    let body_flow = res?;

                    if !body_flow.always_exits && self.live_owners != pre_live_owners {
                        let leaked: HashSet<u32> = self
                            .live_owners
                            .difference(&pre_live_owners)
                            .copied()
                            .collect();
                        if !leaked.is_empty() {
                            return Err(self
                                .err(format!(
                                    "OWNERSHIP VIOLATION (memory leak): owned buffer(s) {} allocated inside `while_lt` not freed before end of iteration",
                                    format_reg_list(&leaked)
                                ))
                                .with_detail(ProofFailureDetail::Ownership {
                                    kind: OwnershipViolationKind::LeakInLoop,
                                    regs: sorted_reg_vec(&leaked),
                                    moved_to: None,
                                }));
                        }
                        let consumed: HashSet<u32> = pre_live_owners
                            .difference(&self.live_owners)
                            .copied()
                            .collect();
                        return Err(self
                            .err(format!(
                                "OWNERSHIP VIOLATION (loop consumption): outer owned buffer(s) {} cannot be consumed inside `while_lt`",
                                format_reg_list(&consumed)
                            ))
                            .with_detail(ProofFailureDetail::Ownership {
                                kind: OwnershipViolationKind::LoopConsumption,
                                regs: sorted_reg_vec(&consumed),
                                moved_to: None,
                            }));
                    }
                    self.live_owners = pre_live_owners;

                    // After loop exit, retain proven Octagon invariants (joined with any `break_loop` states)
                    if let Some(mut post_oct) = oct_inv {
                        for bo in break_octs {
                            let mut b = bo;
                            b.retain_vars(|v| match v {
                                OctVar::Reg(r) | OctVar::SliceLen(r) => pre_regs.contains(&r),
                            });
                            post_oct = post_oct.join(&b);
                        }
                        facts.oct = post_oct;
                        facts.kill_structural_all(&mutated);
                    } else {
                        facts.kill_all(&mutated);
                    }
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

                    let mut rem_uses = HashSet::new();
                    collect_used_regs_in_stmts(remaining, &mut rem_uses);
                    self.outer_future_uses.push(rem_uses);

                    let pre_live = self.live_owners.clone();
                    let pre_consumed = self.consumed_owners.clone();
                    let pre_borrows = self.own_borrows.clone();
                    let pre_revoked = self.revoked_own_slices.clone();

                    let mut then_facts = facts.clone();
                    match cond {
                        Operand::BoolLit(false) => then_facts.oct.set_unsat(),
                        _ => {
                            if let Some(f) = cond_fact {
                                then_facts.apply_cmp_fact(f);
                            }
                        }
                    }
                    self.stmt_path.push(StmtPathStep::IfThen);
                    let f1 = self.verify_scoped_block(then_body, &mut then_facts)?;
                    self.stmt_path.pop();
                    let then_live = self.live_owners.clone();
                    let then_consumed = self.consumed_owners.clone();
                    let then_revoked = self.revoked_own_slices.clone();

                    // Restore pre-branch ownership state for `else_body`
                    self.live_owners = pre_live.clone();
                    self.consumed_owners = pre_consumed.clone();
                    self.own_borrows = pre_borrows.clone();
                    self.revoked_own_slices = pre_revoked.clone();

                    let mut else_facts = facts.clone();
                    match cond {
                        Operand::BoolLit(true) => else_facts.oct.set_unsat(),
                        _ => {
                            if let Some(f) = cond_fact {
                                else_facts.apply_cmp_fact(f.negate());
                            }
                        }
                    }
                    let f2 = if !else_body.is_empty() {
                        self.stmt_path.push(StmtPathStep::IfElse);
                        let res_else = self.verify_scoped_block(else_body, &mut else_facts)?;
                        self.stmt_path.pop();
                        res_else
                    } else {
                        BlockFlow::default()
                    };
                    let else_live = self.live_owners.clone();
                    let else_consumed = self.consumed_owners.clone();
                    let else_revoked = self.revoked_own_slices.clone();

                    self.outer_future_uses.pop();

                    // Ownership soundness checks across branches:
                    // 1. No branch-local `own<T>` may escape or leak on fallthrough
                    if !f1.always_exits {
                        let then_leaked: HashSet<u32> =
                            then_live.difference(&pre_live).copied().collect();
                        if !then_leaked.is_empty() {
                            return Err(self
                                .err(format!(
                                    "OWNERSHIP VIOLATION (memory leak): owned buffer(s) {} allocated in `if_cond` branch not freed before branch exit",
                                    format_reg_list(&then_leaked)
                                ))
                                .with_detail(ProofFailureDetail::Ownership {
                                    kind: OwnershipViolationKind::LeakInIfThen,
                                    regs: sorted_reg_vec(&then_leaked),
                                    moved_to: None,
                                }));
                        }
                    }
                    if !f2.always_exits {
                        let else_leaked: HashSet<u32> =
                            else_live.difference(&pre_live).copied().collect();
                        if !else_leaked.is_empty() {
                            return Err(self
                                .err(format!(
                                    "OWNERSHIP VIOLATION (memory leak): owned buffer(s) {} allocated in `else_br` branch not freed before branch exit",
                                    format_reg_list(&else_leaked)
                                ))
                                .with_detail(ProofFailureDetail::Ownership {
                                    kind: OwnershipViolationKind::LeakInIfElse,
                                    regs: sorted_reg_vec(&else_leaked),
                                    moved_to: None,
                                }));
                        }
                    }

                    // 2. Reconcile outer `own<T>` consumption across fallthrough paths
                    if !f1.always_exits && !f2.always_exits {
                        if then_live != else_live {
                            let divergent: HashSet<u32> = then_live
                                .symmetric_difference(&else_live)
                                .copied()
                                .collect();
                            return Err(self
                                .err(format!(
                                    "OWNERSHIP VIOLATION (branch-divergent consumption): owned buffer(s) {} consumed in one branch of `if_cond` but not the other",
                                    format_reg_list(&divergent)
                                ))
                                .with_detail(ProofFailureDetail::Ownership {
                                    kind: OwnershipViolationKind::BranchDivergent,
                                    regs: sorted_reg_vec(&divergent),
                                    moved_to: None,
                                }));
                        }
                        self.live_owners = then_live;
                        self.consumed_owners = pre_consumed;
                        self.consumed_owners.extend(then_consumed);
                        self.consumed_owners.extend(else_consumed);
                        self.revoked_own_slices = pre_revoked;
                        self.revoked_own_slices.extend(then_revoked);
                        self.revoked_own_slices.extend(else_revoked);
                    } else if f1.always_exits && !f2.always_exits {
                        self.live_owners = else_live;
                        self.consumed_owners = else_consumed;
                        self.revoked_own_slices = else_revoked;
                    } else if !f1.always_exits && f2.always_exits {
                        self.live_owners = then_live;
                        self.consumed_owners = then_consumed;
                        self.revoked_own_slices = then_revoked;
                    } else {
                        self.live_owners = pre_live;
                    }

                    let mut then_mutated = HashSet::new();
                    collect_mutated_regs(then_body, &mut then_mutated);
                    let mut else_mutated = HashSet::new();
                    collect_mutated_regs(else_body, &mut else_mutated);

                    // Project branch Octagons down to outer in-scope variables and join!
                    let keep_outer = |v: OctVar| match v {
                        OctVar::Reg(r) | OctVar::SliceLen(r) => pre_regs.contains(&r),
                    };
                    then_facts.oct.retain_vars(keep_outer);
                    else_facts.oct.retain_vars(keep_outer);

                    let then_dead = f1.always_exits || then_facts.oct.is_unsat();
                    let else_dead = f2.always_exits || else_facts.oct.is_unsat();

                    if then_dead && else_dead {
                        let mut all_mutated = then_mutated;
                        all_mutated.extend(else_mutated);
                        facts.kill_structural_all(&all_mutated);
                        facts.oct.set_unsat();
                    } else if then_dead && !else_dead {
                        // Fallthrough came exclusively through `else_body`
                        facts.kill_structural_all(&else_mutated);
                        facts.oct = else_facts.oct;
                        facts.materialize_safe_adds();
                    } else if !then_dead && else_dead {
                        // Fallthrough came exclusively through `then_body`
                        facts.kill_structural_all(&then_mutated);
                        facts.oct = then_facts.oct;
                        facts.materialize_safe_adds();
                    } else {
                        // Join both feasible branches via exact Octagon least upper bound!
                        let mut all_mutated = then_mutated;
                        all_mutated.extend(else_mutated);
                        facts.kill_structural_all(&all_mutated);
                        facts.oct = then_facts.oct.join(&else_facts.oct);
                        facts.materialize_safe_adds();
                    }

                    if f1.always_returns && f2.always_returns {
                        flow.always_returns = true;
                        flow.always_exits = true;
                    } else if f1.always_exits && f2.always_exits {
                        flow.always_exits = true;
                    }
                }
                Stmt::Return(opt_op) => {
                    let mut ret_val_atom: Option<Atom> = None;
                    let mut ret_len_atom: Option<Atom> = None;
                    let mut ret_reg_opt: Option<u32> = None;
                    let mut ret_const_opt: Option<u64> = None;
                    match (self.ret_type, opt_op) {
                        (SysType::Void, None) => {}
                        (SysType::Void, Some(_)) => {
                            return Err(self.err("`void` function cannot return a value"));
                        }
                        (SysType::Scalar(exp), Some(op)) => {
                            self.operand_scalar_type(op, Some(*exp))?;
                            if *exp == ScalarType::Usize {
                                let a = self.operand_to_usize_atom(op)?;
                                match a {
                                    Atom::Reg(r) => ret_reg_opt = Some(r),
                                    Atom::Const(c) => ret_const_opt = Some(c),
                                    Atom::SliceLen(_) => {}
                                }
                                ret_val_atom = Some(a);
                            }
                        }
                        (SysType::Res(_, _), Some(op)) => {
                            self.operand_value_type(op, self.ret_type)?;
                        }
                        (SysType::Own(exp_elem), Some(op)) => {
                            let ret_reg = op.as_reg().ok_or_else(|| {
                                self.err(format!(
                                    "expected `own<{}>` register in `ret`",
                                    exp_elem.name()
                                ))
                            })?;
                            let actual_elem = self.check_owner_live(ret_reg, "ret")?;
                            if actual_elem != *exp_elem {
                                return Err(self.err(format!(
                                    "`ret %{ret_reg}` has type `own<{}>`, expected `own<{}>`",
                                    actual_elem.name(),
                                    exp_elem.name()
                                )));
                            }
                            self.check_no_borrows_used_after_consume(ret_reg, "return", &[])?;
                            self.live_owners.remove(&ret_reg);
                            self.consumed_owners
                                .insert(ret_reg, OwnConsumeReason::Returned);
                            ret_reg_opt = Some(ret_reg);
                            ret_len_atom = Some(Atom::SliceLen(ret_reg));
                        }
                        (_, None) => {
                            return Err(self.err(format!(
                                "expected return operand of type `{}`",
                                self.ret_type.display_name()
                            )));
                        }
                        (other, _) => {
                            return Err(self.err(format!(
                                "returning slice/soa/arena type `{}` is forbidden (mutate caller `mut<T>`, `soa_mut<S>`, or `arena`, or return `own<T>` instead)",
                                other.display_name()
                            )));
                        }
                    }

                    // Enforce zero memory leaks on EVERY `ret` path!
                    if !self.live_owners.is_empty() {
                        return Err(self
                            .err(format!(
                                "OWNERSHIP VIOLATION (memory leak): owned buffer(s) {} not consumed before `ret` (call `own_free` or transfer ownership)",
                                format_reg_list(&self.live_owners)
                            ))
                            .with_detail(ProofFailureDetail::Ownership {
                                kind: OwnershipViolationKind::LeakAtRet,
                                regs: sorted_reg_vec(&self.live_owners),
                                moved_to: None,
                            }));
                    }

                    // Prove every `ensures` postcondition at this `ret`!
                    if !self.dry_run && !self.ensures.is_empty() {
                        for clause in &self.ensures {
                            if let Err(witness) = check_contract_clause_atoms(facts, clause, |e| {
                                eval_contract_expr_callee(e, ret_val_atom, ret_len_atom)
                            }) {
                                let fallback_val = ret_const_opt.map_or(0, i128::from);
                                let mut wmap = witness_to_nonempty_map(
                                    witness.as_ref(),
                                    &[("ret", fallback_val)],
                                );
                                if let Some(c) = ret_const_opt {
                                    wmap.entry("ret".to_string()).or_insert(i128::from(c));
                                }
                                let mut e = self
                                    .err(format!(
                                        "CONTRACT VIOLATION (ensures): could not prove postcondition `{clause}` at `ret`{}",
                                        format_witness_suffix(witness)
                                    ))
                                    .with_witness(wmap);
                                if let Some(obligation) = build_subst_contract_obligation(
                                    facts,
                                    &self.reg_types,
                                    clause,
                                    |ex| eval_contract_expr_callee(ex, ret_val_atom, ret_len_atom),
                                ) {
                                    e = e.with_detail(ProofFailureDetail::ContractEnsures {
                                        obligation,
                                        is_early_exit: false,
                                        early_exit_op: None,
                                        ret_reg: ret_reg_opt,
                                        ret_const: ret_const_opt,
                                        ret_is_own: ret_len_atom.is_some(),
                                        clause: (*clause).clone(),
                                    });
                                }
                                return Err(e);
                            }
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
                    self.verify_rhs(*reg, ty, rhs, facts, remaining)?;
                    self.reg_types.insert(*reg, ty.clone());
                    self.ever_defined_regs.insert(*reg);
                }
            }
            self.stmt_path.pop();
        }

        Ok(flow)
    }

    fn verify_call_common(
        &mut self,
        callee: &str,
        args: &[Operand],
        dst_reg: Option<u32>,
        expected_ret: &SysType,
        facts: &mut ProofFacts,
        remaining: &[Stmt],
    ) -> Result<(), ProofError> {
        let sig = self
            .fn_sigs
            .get(callee)
            .ok_or_else(|| self.err(format!("call to undefined function `{callee}`")))?
            .clone();
        if sig.ret_type != *expected_ret {
            return Err(self.err(format!(
                "callee `{callee}` returns `{}`, expected `{}`",
                sig.ret_type.display_name(),
                expected_ret.display_name()
            )));
        }
        if args.len() != sig.params.len() {
            return Err(self.err(format!(
                "callee `{callee}` expects {} args, got {}",
                sig.params.len(),
                args.len()
            )));
        }

        let mut mut_slice_regs = Vec::new();
        let mut ro_slice_regs = Vec::new();
        let mut mut_soa_regs = Vec::new();
        let mut ro_soa_regs = Vec::new();
        let mut arena_regs = Vec::new();
        let mut moved_own_regs = Vec::new();
        let mut param_subst: HashMap<u32, Atom> = HashMap::new();
        let mut len_subst: HashMap<u32, Atom> = HashMap::new();

        for (arg, param) in args.iter().zip(sig.params.iter()) {
            match &param.ty {
                SysType::Scalar(s) => {
                    self.operand_scalar_type(arg, Some(*s))?;
                    if *s == ScalarType::Usize {
                        let a = self.operand_to_usize_atom(arg)?;
                        param_subst.insert(param.reg, a);
                    }
                }
                SysType::Res(_, _) => {
                    self.operand_value_type(arg, &param.ty)?;
                }
                SysType::RoSlice(elem) => {
                    let r = arg
                        .as_reg()
                        .ok_or_else(|| self.err("slice argument must be a register"))?;
                    self.check_slice_live(r)?;
                    let actual = self
                        .reg_types
                        .get(&r)
                        .ok_or_else(|| self.err(format!("undefined slice register `%{r}`")))?;
                    if actual.slice_elem() != Some(*elem) {
                        return Err(self.err(format!("slice type mismatch in call to `{callee}`")));
                    }
                    ro_slice_regs.push(r);
                    len_subst.insert(param.reg, Atom::SliceLen(r));
                }
                SysType::MutSlice(elem) => {
                    let r = arg
                        .as_reg()
                        .ok_or_else(|| self.err("mutable slice argument must be a register"))?;
                    self.check_slice_live(r)?;
                    let actual = self
                        .reg_types
                        .get(&r)
                        .ok_or_else(|| self.err(format!("undefined slice register `%{r}`")))?;
                    if *actual != SysType::MutSlice(*elem) {
                        return Err(self.err(format!(
                            "expected `mut<{}>` in call to `{callee}`, got `{}`",
                            elem.name(),
                            actual.display_name()
                        )));
                    }
                    if mut_slice_regs.contains(&r) {
                        return Err(self
                            .err(format!(
                                "LINEAR ALIAS VIOLATION: mutable slice `%{r}` passed twice to `{callee}`"
                            ))
                            .with_detail(ProofFailureDetail::LinearAlias {
                                callee: Some(callee.to_string()),
                                aliased_reg: r,
                                is_call_self_alias: true,
                            }));
                    }
                    mut_slice_regs.push(r);
                    len_subst.insert(param.reg, Atom::SliceLen(r));
                }
                SysType::Own(elem) => {
                    let r = arg
                        .as_reg()
                        .ok_or_else(|| self.err("`own<T>` argument must be a register"))?;
                    if moved_own_regs.contains(&r) {
                        return Err(self
                            .err(format!(
                                "OWNERSHIP VIOLATION (use-after-move): owned buffer `%{r}` moved twice in call to `{callee}`"
                            ))
                            .with_detail(ProofFailureDetail::Ownership {
                                kind: OwnershipViolationKind::UseAfterMove,
                                regs: vec![r],
                                moved_to: None,
                            }));
                    }
                    let actual_elem = self.check_owner_live(r, "call")?;
                    if actual_elem != *elem {
                        return Err(self.err(format!(
                            "expected `own<{}>` in call to `{callee}`, got `own<{}>`",
                            elem.name(),
                            actual_elem.name()
                        )));
                    }
                    moved_own_regs.push(r);
                    len_subst.insert(param.reg, Atom::SliceLen(r));
                }
                SysType::SoaRo(schema) => {
                    let r = arg
                        .as_reg()
                        .ok_or_else(|| self.err("SoA table argument must be a register"))?;
                    let actual = self
                        .reg_types
                        .get(&r)
                        .ok_or_else(|| self.err(format!("undefined table register `%{r}`")))?;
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
                    len_subst.insert(param.reg, Atom::SliceLen(r));
                }
                SysType::SoaMut(schema) => {
                    let r = arg
                        .as_reg()
                        .ok_or_else(|| self.err("mutable SoA table argument must be a register"))?;
                    let actual = self
                        .reg_types
                        .get(&r)
                        .ok_or_else(|| self.err(format!("undefined table register `%{r}`")))?;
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
                    len_subst.insert(param.reg, Atom::SliceLen(r));
                }
                SysType::Arena => {
                    let r = arg
                        .as_reg()
                        .ok_or_else(|| self.err("arena argument must be a register"))?;
                    let actual = self
                        .reg_types
                        .get(&r)
                        .ok_or_else(|| self.err(format!("undefined arena register `%{r}`")))?;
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
                SysType::Vec(_, _) | SysType::Void => unreachable!(),
            }
        }

        // Linear non-aliasing checks across slice/SoA/own arguments
        for mr in &mut_slice_regs {
            if ro_slice_regs.contains(mr) {
                return Err(self
                    .err(format!(
                        "LINEAR ALIAS VIOLATION: slice `%{mr}` passed as both `mut` and `ro` to `{callee}`"
                    ))
                    .with_detail(ProofFailureDetail::LinearAlias {
                        callee: Some(callee.to_string()),
                        aliased_reg: *mr,
                        is_call_self_alias: true,
                    }));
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
            if let Some(orig_own) = self.slice_owner.get(sreg) {
                if moved_own_regs.contains(orig_own) {
                    return Err(self.err(format!(
                        "LINEAR ALIAS VIOLATION: borrowed slice `%{sreg}` aliases moved owned buffer `%{orig_own}` in call to `{callee}`"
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
            // Check against other slices borrowing the same `own<T>` with a different root
            if let (Some(&o1), Some(&r1)) = (self.slice_owner.get(sreg), self.borrow_root.get(sreg))
            {
                for other in mut_slice_regs.iter().chain(ro_slice_regs.iter()) {
                    if other != sreg
                        && self.slice_owner.get(other) == Some(&o1)
                        && self.borrow_root.get(other) != Some(&r1)
                    {
                        return Err(self.err(format!(
                            "LINEAR ALIAS VIOLATION: slices `%{sreg}` and `%{other}` borrow from the same owned buffer `%{o1}` in call to `{callee}`"
                        )));
                    }
                }
            }
        }

        // Statically prove EVERY `requires` precondition of `callee` in caller's Octagon domain!
        if !self.dry_run && !sig.requires.is_empty() {
            let mut first_fail: Option<(&ContractClause, Option<CounterexampleWitness>)> = None;
            let mut failing_obligations: Vec<SubstContractObligation> = Vec::new();
            for clause in &sig.requires {
                if let Err(witness) = check_contract_clause_atoms(facts, clause, |e| {
                    eval_contract_expr_caller(e, &param_subst, &len_subst, None, None)
                }) {
                    if first_fail.is_none() {
                        first_fail = Some((clause, witness));
                    }
                    if let Some(ob) =
                        build_subst_contract_obligation(facts, &self.reg_types, clause, |e| {
                            eval_contract_expr_caller(e, &param_subst, &len_subst, None, None)
                        })
                    {
                        failing_obligations.push(ob);
                    }
                }
            }
            if let Some((clause, witness)) = first_fail {
                let mut fallback_entries: Vec<(String, i128)> = Vec::new();
                if let Some(first_ob) = failing_obligations.first() {
                    match first_ob {
                        SubstContractObligation::Cmp { lhs, rhs, .. } => {
                            if let DiagAtom::Const(c) = lhs {
                                fallback_entries.push(("lhs".to_string(), i128::from(*c)));
                            }
                            if let DiagAtom::Const(c) = rhs {
                                fallback_entries.push(("rhs".to_string(), i128::from(*c)));
                            }
                        }
                        SubstContractObligation::Pow2 { target, .. } => {
                            if let DiagAtom::Const(c) = target {
                                fallback_entries.push(("value".to_string(), i128::from(*c)));
                            }
                        }
                    }
                }
                if fallback_entries.is_empty() {
                    fallback_entries.push(("arg".to_string(), 0));
                }
                let fallback_refs: Vec<(&str, i128)> = fallback_entries
                    .iter()
                    .map(|(k, v)| (k.as_str(), *v))
                    .collect();
                let wmap = witness_to_nonempty_map(witness.as_ref(), &fallback_refs);
                return Err(self
                    .err(format!(
                        "CONTRACT VIOLATION (requires): call to `{callee}` could not prove precondition `{clause}`{}",
                        format_witness_suffix(witness)
                    ))
                    .with_witness(wmap)
                    .with_detail(ProofFailureDetail::ContractRequires {
                        callee: callee.to_string(),
                        clauses: failing_obligations,
                        has_live_owners: !self.live_owners.is_empty(),
                    }));
            }
        }

        // Linearly consume moved `own<T>` arguments (checking no borrows used afterward)
        for own_reg in moved_own_regs {
            self.check_no_borrows_used_after_consume(own_reg, "move", remaining)?;
            self.live_owners.remove(&own_reg);
            self.consumed_owners
                .insert(own_reg, OwnConsumeReason::PassedToCall(callee.to_string()));
        }

        // If callee returns `own<T>`, caller receives linear ownership of `dst_reg`
        if let Some(reg) = dst_reg {
            if matches!(sig.ret_type, SysType::Own(_)) {
                self.live_owners.insert(reg);
            }
            // Inject every `ensures` postcondition of `callee` into caller's Octagon domain!
            let ret_val_atom =
                (sig.ret_type == SysType::Scalar(ScalarType::Usize)).then_some(Atom::Reg(reg));
            let ret_len_atom =
                matches!(sig.ret_type, SysType::Own(_)).then_some(Atom::SliceLen(reg));
            for clause in &sig.ensures {
                apply_contract_clause_atoms(facts, clause, |e| {
                    eval_contract_expr_caller(
                        e,
                        &param_subst,
                        &len_subst,
                        ret_val_atom,
                        ret_len_atom,
                    )
                });
            }
        }

        Ok(())
    }

    fn verify_rhs(
        &mut self,
        dst_reg: u32,
        dst_sys_ty: &SysType,
        rhs: &Rhs,
        facts: &mut ProofFacts,
        remaining: &[Stmt],
    ) -> Result<(), ProofError> {
        if let SysType::Vec(elem, lanes) = *dst_sys_ty {
            if !is_valid_simd_spec(elem, lanes) {
                return Err(self.err(format!(
                    "unsupported SIMD vector type `vec<{}, {lanes}>` (allowed element types: f32/f64/i8..i64/u8..u64; allowed lanes: 2, 4, 8, 16, 32, 64)",
                    elem.name()
                )));
            }
        }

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
            Rhs::VSplat {
                elem_ty,
                lanes,
                value,
            } => {
                if !is_valid_simd_spec(*elem_ty, *lanes) {
                    return Err(self.err(format!(
                        "unsupported `v_splat` vector spec `vec<{}, {lanes}>` (allowed lanes: 2, 4, 8, 16, 32, 64)",
                        elem_ty.name()
                    )));
                }
                let expected = SysType::Vec(*elem_ty, *lanes);
                if *dst_sys_ty != expected {
                    return Err(self.err(format!(
                        "`v_splat {} {lanes}` produces `{}`, cannot bind to `{}`",
                        elem_ty.name(),
                        expected.display_name(),
                        dst_sys_ty.display_name()
                    )));
                }
                self.operand_scalar_type(value, Some(*elem_ty))?;
                return Ok(());
            }
            Rhs::VLoad { slice_reg, index } => {
                let Some((dst_elem, lanes)) = dst_sys_ty.vec_spec() else {
                    return Err(self.err(format!(
                        "`v_load` target must have SIMD type `vec<T, L>`, got `{}`",
                        dst_sys_ty.display_name()
                    )));
                };
                self.check_slice_live(*slice_reg)?;
                let sty = self
                    .reg_types
                    .get(slice_reg)
                    .ok_or_else(|| self.err(format!("undefined slice `%{slice_reg}`")))?;
                let elem_ty = sty.slice_elem().ok_or_else(|| {
                    self.err(format!("`v_load` source `%{slice_reg}` is not a slice"))
                })?;
                if elem_ty != dst_elem {
                    return Err(self.err(format!(
                        "`v_load %{slice_reg}` has slice element type `{}`, cannot load `vec<{}, {lanes}>`",
                        elem_ty.name(),
                        dst_elem.name()
                    )));
                }
                let idx_atom = self.operand_to_usize_atom(index)?;
                if !self.dry_run
                    && !facts.prove_add_le(idx_atom, u64::from(lanes), Atom::SliceLen(*slice_reg))
                {
                    let witness = facts.counterexample_add_le(
                        idx_atom,
                        u64::from(lanes),
                        Atom::SliceLen(*slice_reg),
                    );
                    let msg = format!(
                        "UNPROVEN BOUNDS on `v_load %{slice_reg} {:?}`: compiler could not prove `index + {lanes} <= len(%{slice_reg})`{} (hint: loop over `div len {lanes}` with `mul %k {lanes}`, or guard `idx + {lanes} <= len`)",
                        index,
                        format_witness_suffix(witness.clone())
                    );
                    return Err(self.bounds_slice_err(
                        BoundsOpKind::VLoad,
                        *slice_reg,
                        idx_atom,
                        lanes,
                        facts,
                        witness,
                        msg,
                    ));
                }
                self.summary.proven_loads += 1;
                return Ok(());
            }
            Rhs::VBinOp(op, a, b) => {
                let Some((elem, lanes)) = dst_sys_ty.vec_spec() else {
                    return Err(self.err(format!(
                        "`{}` target must have SIMD type `vec<T, L>`, got `{}`",
                        op.name(),
                        dst_sys_ty.display_name()
                    )));
                };
                if matches!(op, SimdBinOp::And | SimdBinOp::Or | SimdBinOp::Xor)
                    && !elem.is_integer()
                {
                    return Err(self.err(format!(
                        "bitwise SIMD op `{}` requires integer vector lanes, got `vec<{}, {lanes}>`",
                        op.name(),
                        elem.name()
                    )));
                }
                self.operand_value_type(a, dst_sys_ty)?;
                self.operand_value_type(b, dst_sys_ty)?;
                return Ok(());
            }
            Rhs::VFma(a, b, c) => {
                let Some((elem, lanes)) = dst_sys_ty.vec_spec() else {
                    return Err(self.err(format!(
                        "`v_fma` target must have SIMD type `vec<f32|f64, L>`, got `{}`",
                        dst_sys_ty.display_name()
                    )));
                };
                if !elem.is_float() {
                    return Err(self.err(format!(
                        "`v_fma` requires floating-point vector (`f32` or `f64`), got `vec<{}, {lanes}>`",
                        elem.name()
                    )));
                }
                self.operand_value_type(a, dst_sys_ty)?;
                self.operand_value_type(b, dst_sys_ty)?;
                self.operand_value_type(c, dst_sys_ty)?;
                return Ok(());
            }
            Rhs::VCmp(op, a, b) => {
                let (elem, lanes) = self.operand_vec_type(a)?;
                self.operand_value_type(b, &SysType::Vec(elem, lanes))?;
                let mask_elem = elem.simd_mask_elem().ok_or_else(|| {
                    self.err(format!(
                        "`{}` unsupported for vector element type `{}`",
                        op.name(),
                        elem.name()
                    ))
                })?;
                let expected = SysType::Vec(mask_elem, lanes);
                if *dst_sys_ty != expected {
                    return Err(self.err(format!(
                        "`{}` on `vec<{}, {lanes}>` produces mask `{}`, cannot bind to `{}`",
                        op.name(),
                        elem.name(),
                        expected.display_name(),
                        dst_sys_ty.display_name()
                    )));
                }
                return Ok(());
            }
            Rhs::VSelect(mask, a, b) => {
                let Some((elem, lanes)) = dst_sys_ty.vec_spec() else {
                    return Err(self.err(format!(
                        "`v_select` target must have SIMD type `vec<T, L>`, got `{}`",
                        dst_sys_ty.display_name()
                    )));
                };
                let mask_elem = elem.simd_mask_elem().ok_or_else(|| {
                    self.err(format!(
                        "`v_select` unsupported for vector element type `{}`",
                        elem.name()
                    ))
                })?;
                self.operand_value_type(mask, &SysType::Vec(mask_elem, lanes))?;
                self.operand_value_type(a, dst_sys_ty)?;
                self.operand_value_type(b, dst_sys_ty)?;
                return Ok(());
            }
            Rhs::VReduce(op, vec_op) => {
                let (elem, lanes) = self.operand_vec_type(vec_op)?;
                if *dst_sys_ty != SysType::Scalar(elem) {
                    return Err(self.err(format!(
                        "`{}` on `vec<{}, {lanes}>` yields scalar `{}`, cannot bind to `{}`",
                        op.name(),
                        elem.name(),
                        elem.name(),
                        dst_sys_ty.display_name()
                    )));
                }
                return Ok(());
            }
            Rhs::VExtract { vec, lane } => {
                let (elem, lanes) = self.operand_vec_type(vec)?;
                if *lane >= lanes {
                    return Err(self.err(format!(
                        "out-of-range `v_extract` lane index {lane} for `vec<{}, {lanes}>` (must be < {lanes})",
                        elem.name()
                    )));
                }
                if *dst_sys_ty != SysType::Scalar(elem) {
                    return Err(self.err(format!(
                        "`v_extract` on `vec<{}, {lanes}>` yields `{}`, cannot bind to `{}`",
                        elem.name(),
                        elem.name(),
                        dst_sys_ty.display_name()
                    )));
                }
                return Ok(());
            }
            Rhs::VShuffle { lhs, rhs, indices } => {
                let Some((dst_elem, dst_lanes)) = dst_sys_ty.vec_spec() else {
                    return Err(self.err(format!(
                        "`v_shuffle` target must have SIMD type `vec<T, L>`, got `{}`",
                        dst_sys_ty.display_name()
                    )));
                };
                self.operand_value_type(lhs, dst_sys_ty)?;
                self.operand_value_type(rhs, dst_sys_ty)?;
                if indices.len() != usize::from(dst_lanes) {
                    return Err(self.err(format!(
                        "`v_shuffle` lane count mismatch: got {} indices for `vec<{}, {dst_lanes}>`",
                        indices.len(),
                        dst_elem.name()
                    )));
                }
                let max_idx = dst_lanes * 2;
                for &idx in indices {
                    if idx >= max_idx {
                        return Err(self.err(format!(
                            "out-of-range `v_shuffle` lane index {idx} for `vec<{}, {dst_lanes}>` (must be < {max_idx})",
                            dst_elem.name()
                        )));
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
                    let mut t_oct = facts.oct.clone();
                    t_oct.assert_eq_term(OctTerm::Var(OctVar::Reg(dst_reg)), ta.to_oct_term(), 0);
                    let mut f_oct = facts.oct.clone();
                    f_oct.assert_eq_term(OctTerm::Var(OctVar::Reg(dst_reg)), fa.to_oct_term(), 0);
                    facts.oct = t_oct.join(&f_oct);
                    facts.materialize_safe_adds();
                }
                return Ok(());
            }
            Rhs::Call { callee, args } => {
                return self.verify_call_common(
                    callee,
                    args,
                    Some(dst_reg),
                    dst_sys_ty,
                    facts,
                    remaining,
                );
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
            | Rhs::VSplat { .. }
            | Rhs::VLoad { .. }
            | Rhs::VBinOp(_, _, _)
            | Rhs::VFma(_, _, _)
            | Rhs::VCmp(_, _, _)
            | Rhs::VSelect(_, _, _)
            | Rhs::VReduce(_, _)
            | Rhs::VExtract { .. }
            | Rhs::VShuffle { .. }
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
                if self.consumed_owners.contains_key(slice_reg) {
                    let _ = self.check_owner_live(*slice_reg, "len")?;
                }
                self.check_slice_live(*slice_reg)?;
                let sty = self
                    .reg_types
                    .get(slice_reg)
                    .ok_or_else(|| self.err(format!("undefined register `%{slice_reg}`")))?;
                if !sty.has_len() {
                    return Err(self.err(format!(
                        "`len` operand `%{slice_reg}` is not a slice, owned buffer, or SoA table"
                    )));
                }
                facts.add_eq(Atom::Reg(dst_reg), Atom::SliceLen(*slice_reg));
            }
            Rhs::MulChecked(a, b) => {
                if dst_ty != ScalarType::Usize {
                    return Err(self.err("`mul_checked` result must have type `usize`"));
                }
                self.check_early_exit_safety("mul_checked", facts)?;
                let aa = self.operand_to_usize_atom(a)?;
                let ba = self.operand_to_usize_atom(b)?;
                facts
                    .checked_muls
                    .insert(dst_reg, PairFact { lhs: aa, rhs: ba });
                facts.oct.record_checked_mul(
                    OctVar::Reg(dst_reg),
                    aa.to_oct_term(),
                    ba.to_oct_term(),
                );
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
                    BinAluOp::Shl
                    | BinAluOp::Shr
                    | BinAluOp::Rotl
                    | BinAluOp::Rotr
                    | BinAluOp::AddSat
                    | BinAluOp::SubSat
                    | BinAluOp::MulHi => {
                        if !dst_ty.is_integer() {
                            return Err(self.err(format!(
                                "integer bit/arithmetic op incompatible with `{}`",
                                dst_ty.name()
                            )));
                        }
                    }
                    BinAluOp::Atan2 => {
                        if !dst_ty.is_float() {
                            return Err(self.err("`atan2` requires a floating-point type"));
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
                            let mut a_oct = facts.oct.clone();
                            a_oct.assert_eq_term(
                                OctTerm::Var(OctVar::Reg(dst_reg)),
                                aa.to_oct_term(),
                                0,
                            );
                            let mut b_oct = facts.oct.clone();
                            b_oct.assert_eq_term(
                                OctTerm::Var(OctVar::Reg(dst_reg)),
                                ba.to_oct_term(),
                                0,
                            );
                            facts.oct = a_oct.join(&b_oct);
                            facts.materialize_safe_adds();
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
                                    if facts.proves_add_no_overflow(base, k) {
                                        facts.oct.assert_eq_term(
                                            OctTerm::Var(OctVar::Reg(dst_reg)),
                                            base.to_oct_term(),
                                            i128::from(k),
                                        );
                                        facts.materialize_safe_adds();
                                    } else {
                                        facts.unguarded_add_const.insert(dst_reg);
                                    }
                                }
                            } else {
                                // Check if either operand is pinned to a constant in the Octagon
                                for (base, maybe_const) in [(aa, ba), (ba, aa)] {
                                    if let Some(v) = maybe_const.to_oct_var() {
                                        if let (Some(lo), Some(hi)) =
                                            (facts.oct.lower_bound(v), facts.oct.upper_bound(v))
                                        {
                                            if lo == hi && lo >= 0 && lo <= i128::from(u64::MAX) {
                                                let k = lo as u64;
                                                if facts.proves_add_no_overflow(base, k) {
                                                    facts.oct.assert_eq_term(
                                                        OctTerm::Var(OctVar::Reg(dst_reg)),
                                                        base.to_oct_term(),
                                                        lo,
                                                    );
                                                    facts.materialize_safe_adds();
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            // Propagate 2D/strided affine upper bounds into Octagon so nested tiling
                            // (e.g. `r = tile_r * TH + i < rows` -> `r * cols + c < rows * cols`) composes!
                            let checked_targets: Vec<u32> =
                                facts.checked_muls.keys().copied().collect();
                            for prod_r in checked_targets {
                                if facts.prove_affine_index_lt(dst_reg, Atom::Reg(prod_r)) {
                                    facts.add_lt(Atom::Reg(dst_reg), Atom::Reg(prod_r));
                                }
                            }
                            // Check Divide-and-Conquer Midpoint Theorem (`lo + ((hi - lo) >> 1) < hi`)
                            facts.try_record_midpoint(dst_reg, aa, ba);
                        }
                        BinAluOp::Sub => {
                            facts.subs.insert(dst_reg, PairFact { lhs: aa, rhs: ba });
                            // Exact Octagon subtraction whenever underflow-freedom (`ba <= aa`) is proven!
                            if let Atom::Const(c) = ba {
                                if c == 0 {
                                    facts.add_eq(Atom::Reg(dst_reg), aa);
                                } else if facts.prove_le(Atom::Const(c), aa) {
                                    // Guaranteed underflow-free: exact equation `dst == aa - c`!
                                    facts.oct.assert_eq_term(
                                        OctTerm::Var(OctVar::Reg(dst_reg)),
                                        aa.to_oct_term(),
                                        -i128::from(c),
                                    );
                                    facts.materialize_safe_adds();
                                }
                            } else if facts.prove_le(ba, aa) {
                                facts.add_le(Atom::Reg(dst_reg), aa);
                                if let Some(bv) = ba.to_oct_var() {
                                    if let Some(b_lo) = facts.oct.lower_bound(bv) {
                                        if b_lo >= 1 {
                                            facts.oct.assert_le_term(
                                                OctTerm::Var(OctVar::Reg(dst_reg)),
                                                aa.to_oct_term(),
                                                -b_lo,
                                            );
                                        }
                                    }
                                    if let Some(b_hi) = facts.oct.upper_bound(bv) {
                                        facts.oct.assert_le_term(
                                            aa.to_oct_term(),
                                            OctTerm::Var(OctVar::Reg(dst_reg)),
                                            b_hi,
                                        );
                                    }
                                    facts.materialize_safe_adds();
                                }
                            }
                        }
                        BinAluOp::Shl => {
                            if let Atom::Const(shift) = ba {
                                if shift == 0 {
                                    facts.add_eq(Atom::Reg(dst_reg), aa);
                                } else if shift < 64 {
                                    facts.shl_consts.insert(dst_reg, (aa, 1u64 << shift));
                                }
                            }
                        }
                        BinAluOp::Shr => {
                            facts.add_le(Atom::Reg(dst_reg), aa);
                            if let Atom::Const(shift) = ba {
                                if shift == 0 {
                                    facts.add_eq(Atom::Reg(dst_reg), aa);
                                } else if (1..64).contains(&shift) {
                                    facts.div_consts.insert(dst_reg, (aa, 1u64 << shift));
                                    if let Atom::Reg(src_r) = aa {
                                        facts.halves.insert(dst_reg, src_r);
                                    }
                                }
                            }
                        }
                        BinAluOp::Div => {
                            facts.add_le(Atom::Reg(dst_reg), aa);
                            if let Atom::Const(divisor) = ba {
                                if divisor >= 1 {
                                    facts.div_consts.insert(dst_reg, (aa, divisor));
                                }
                                if let Atom::Reg(src_r) = aa {
                                    if divisor >= 2 {
                                        facts.halves.insert(dst_reg, src_r);
                                    }
                                }
                            }
                        }
                        BinAluOp::AddSat => {
                            facts.add_le(aa, Atom::Reg(dst_reg));
                            facts.add_le(ba, Atom::Reg(dst_reg));
                        }
                        BinAluOp::SubSat => {
                            facts.add_le(Atom::Reg(dst_reg), aa);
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
                                        if sub_fact.rhs == Atom::Const(1) {
                                            if facts.is_pow2(sub_fact.lhs) {
                                                facts.add_lt(Atom::Reg(dst_reg), sub_fact.lhs);
                                                facts.add_le(
                                                    Atom::Reg(dst_reg),
                                                    Atom::Reg(mask_reg),
                                                );
                                            } else {
                                                facts
                                                    .unproven_bitmask_pow2
                                                    .insert(dst_reg, (sub_fact.lhs, mask_reg));
                                            }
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
                    return Err(self.err("`fma` requires a floating-point type"));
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
                        facts.add_le(loa, Atom::Reg(dst_reg));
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
                UnaryAluOp::Clz | UnaryAluOp::Ctz => {
                    if !dst_ty.is_integer() {
                        return Err(self.err("`clz`/`ctz` result must be an integer type"));
                    }
                    let src_t = match a {
                        Operand::Reg(_) => self.operand_scalar_type(a, None)?,
                        _ => self.operand_scalar_type(a, Some(dst_ty))?,
                    };
                    if !src_t.is_integer() {
                        return Err(self.err("`clz`/`ctz` operand must be an integer type"));
                    }
                }
                UnaryAluOp::Bswap | UnaryAluOp::Bitrev => {
                    if !dst_ty.is_integer() {
                        return Err(self.err("`bswap`/`bitrev` requires an integer type"));
                    }
                    self.operand_scalar_type(a, Some(dst_ty))?;
                }
                UnaryAluOp::Sqrt
                | UnaryAluOp::Sin
                | UnaryAluOp::Cos
                | UnaryAluOp::Tanh
                | UnaryAluOp::Exp
                | UnaryAluOp::Floor => {
                    if !dst_ty.is_float() {
                        return Err(
                            self.err("transcendental math op requires a floating-point type")
                        );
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
                    Operand::UIntLit(_) => Some(ScalarType::U128),
                    _ => None,
                };
                let tb = match b {
                    Operand::Reg(r) => Some(self.operand_scalar_type(&Operand::Reg(*r), None)?),
                    Operand::BoolLit(_) => Some(ScalarType::Bool),
                    Operand::UIntLit(_) => Some(ScalarType::U128),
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
                    let witness = facts.counterexample_lt(idx_atom, Atom::SliceLen(*slice_reg));
                    let msg = format!(
                        "UNPROVEN BOUNDS on `ld %{slice_reg} {:?}`: compiler could not prove `index < len(%{slice_reg})`{} (hint: clamp bound with `min`, `guard <=`, `guard_pow2`, `for_range`, or `while_lt`)",
                        index,
                        format_witness_suffix(witness.clone())
                    );
                    return Err(self.bounds_slice_err(
                        BoundsOpKind::Load,
                        *slice_reg,
                        idx_atom,
                        1,
                        facts,
                        witness,
                        msg,
                    ));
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
                    let row_ok = facts.prove_lt(r_atom, Atom::Const(u64::from(cell.rows)));
                    let col_ok = facts.prove_lt(c_atom, Atom::Const(u64::from(cell.cols)));
                    if !row_ok {
                        let witness =
                            facts.counterexample_lt(r_atom, Atom::Const(u64::from(cell.rows)));
                        let r_fallback = match r_atom {
                            Atom::Const(c) => i128::from(c),
                            _ => i128::from(cell.rows),
                        };
                        let wmap = witness_to_nonempty_map(
                            witness.as_ref(),
                            &[("row", r_fallback), ("rows", i128::from(cell.rows))],
                        );
                        return Err(self
                            .err(format!(
                                "UNPROVEN BOUNDS on `q8_ld ~{cell_id}` row: could not prove `row < {}`{}",
                                cell.rows,
                                format_witness_suffix(witness)
                            ))
                            .with_witness(wmap)
                            .with_detail(ProofFailureDetail::BoundsQ8 {
                                cell_id: *cell_id,
                                axis: Q8Axis::Row,
                                row: r_atom.to_diag_atom(),
                                col: c_atom.to_diag_atom(),
                                rows: cell.rows,
                                cols: cell.cols,
                                row_unproven: true,
                                col_unproven: !col_ok,
                                in_reduce: self.in_reduce,
                                has_live_owners: !self.live_owners.is_empty(),
                            }));
                    }
                    if !col_ok {
                        let witness =
                            facts.counterexample_lt(c_atom, Atom::Const(u64::from(cell.cols)));
                        let c_fallback = match c_atom {
                            Atom::Const(c) => i128::from(c),
                            _ => i128::from(cell.cols),
                        };
                        let wmap = witness_to_nonempty_map(
                            witness.as_ref(),
                            &[("col", c_fallback), ("cols", i128::from(cell.cols))],
                        );
                        return Err(self
                            .err(format!(
                                "UNPROVEN BOUNDS on `q8_ld ~{cell_id}` col: could not prove `col < {}`{}",
                                cell.cols,
                                format_witness_suffix(witness)
                            ))
                            .with_witness(wmap)
                            .with_detail(ProofFailureDetail::BoundsQ8 {
                                cell_id: *cell_id,
                                axis: Q8Axis::Col,
                                row: r_atom.to_diag_atom(),
                                col: c_atom.to_diag_atom(),
                                rows: cell.rows,
                                cols: cell.cols,
                                row_unproven: false,
                                col_unproven: true,
                                in_reduce: self.in_reduce,
                                has_live_owners: !self.live_owners.is_empty(),
                            }));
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
                self.stmt_path.push(StmtPathStep::ReduceBody);
                let res = self.verify_scoped_block(body, &mut inner_facts);
                self.stmt_path.pop();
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
