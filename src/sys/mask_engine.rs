//! Stateful Type-, Register-, Capability-, and Ownership-Aware Token Constrained Decoder
//! (`noesis-mask v2`) for the Noesis `!N2` General-Purpose Systems Dialect.
//!
//! Unlike static grammar masks (`GBNF`), [`MaskEngine`] maintains live semantic state as
//! arbitrary UTF-8 slices (1 byte, BPE subwords, full tokens, or whole lines) stream in:
//! - Tracks top-level `!N2` header, declared `~<id>` reflex cells, `schema` layouts & fields,
//!   and `fn` signatures (`params` & `ret_type`).
//! - Tracks every in-scope SSA register (`%id -> RegInfo { ty, mutable, moved_or_freed, scope_depth }`),
//!   lexical block frames (`for_range`, `par_for`, `while_lt`, `if_cond`/`else_br`, `reduce_*`),
//!   and linear `ro<T>`/`mut<T>`/`soa_*`/`own<T>` capability & borrow lifecycles.
//! - Rejects undefined `%reg`, SSA re-assignment, `set` on immutable SSA, `st`/`v_store`/`split_mut`
//!   on `ro<T>`, binary/unary/cmp/SIMD/Result/call type & arity mismatches, `own<T>` use-after-move
//!   & double-free, unknown schema fields or cells, `try_ret` error-type mismatches, and impure
//!   statements inside `reduce_*` bodies at the exact offending token/character.
//! - Supports cheap [`Clone`] & [`MaskState`] snapshot rollback for beam search and token-level
//!   logit masking (`filter_vocab`), plus zero-dependency JSON state export (`to_json_state`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;

use crate::base85;
use crate::sys::ast::{
    is_valid_align, is_valid_ident, is_valid_simd_spec, Operand, ScalarType, SysType,
};
use crate::sys::diag::escape_json_str;

const BASE85_ALPHABET: &[u8; 85] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";

const ALL_SCALARS: [ScalarType; 16] = [
    ScalarType::I8,
    ScalarType::I16,
    ScalarType::I32,
    ScalarType::I64,
    ScalarType::I128,
    ScalarType::U8,
    ScalarType::U16,
    ScalarType::U32,
    ScalarType::U64,
    ScalarType::U128,
    ScalarType::Usize,
    ScalarType::F16,
    ScalarType::BF16,
    ScalarType::F32,
    ScalarType::F64,
    ScalarType::Bool,
];

const SIMD_SCALARS: [ScalarType; 10] = [
    ScalarType::I8,
    ScalarType::I16,
    ScalarType::I32,
    ScalarType::I64,
    ScalarType::U8,
    ScalarType::U16,
    ScalarType::U32,
    ScalarType::U64,
    ScalarType::F32,
    ScalarType::F64,
];

const SIMD_LANE_STRS: [&str; 6] = ["2", "4", "8", "16", "32", "64"];
const ALIGN_SPECS: [&str; 3] = ["align(16)", "align(32)", "align(64)"];
const CONTRACT_CMPS: [&str; 5] = ["<=", "<", ">=", ">", "=="];

const BIN_ARITH_OPS: [&str; 7] = ["add", "sub", "mul", "div", "rem", "min", "max"];
const BIN_BITWISE_OPS: [&str; 3] = ["and", "or", "xor"];
const BIN_INT_ONLY_OPS: [&str; 7] = ["shl", "shr", "rotl", "rotr", "add_sat", "sub_sat", "mul_hi"];
const BIN_FLOAT_ONLY_OPS: [&str; 1] = ["atan2"];

const UNARY_NUMERIC_OPS: [&str; 2] = ["neg", "abs"];
const UNARY_FLOAT_OPS: [&str; 6] = ["sqrt", "sin", "cos", "tanh", "exp", "floor"];
const UNARY_INT_SAME_OPS: [&str; 2] = ["bswap", "bitrev"];
const UNARY_INT_BITCOUNT_OPS: [&str; 2] = ["clz", "ctz"];

const CMP_OPS: [&str; 6] = ["eq", "ne", "lt", "le", "gt", "ge"];

const SIMD_BIN_ARITH_OPS: [&str; 6] = ["v_add", "v_sub", "v_mul", "v_div", "v_min", "v_max"];
const SIMD_BIN_BIT_OPS: [&str; 3] = ["v_and", "v_or", "v_xor"];
const SIMD_CMP_OPS: [&str; 4] = ["v_cmp_lt", "v_cmp_le", "v_cmp_eq", "v_cmp_gt"];
const SIMD_RED_OPS: [&str; 3] = ["v_hadd", "v_hmax", "v_hmin"];

const REDUCE_NUMERIC_OPS: [&str; 3] = ["reduce_add", "reduce_max", "reduce_min"];
const REDUCE_INT_OPS: [&str; 1] = ["reduce_xor"];

static EMPTY_REGS: BTreeMap<u32, RegInfo> = BTreeMap::new();

// ---------------------------------------------------------------------------
// Public Types
// ---------------------------------------------------------------------------

/// High-level phase of the incremental `!N2` constrained decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskPhase {
    NeedHeader,
    TopLevel,
    InSchema,
    InFunctionHeaderContracts,
    InFunctionBody,
}

impl MaskPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NeedHeader => "need_header",
            Self::TopLevel => "top_level",
            Self::InSchema => "in_schema",
            Self::InFunctionHeaderContracts => "in_function_header_contracts",
            Self::InFunctionBody => "in_function_body",
        }
    }
}

/// Result status returned by [`MaskEngine::advance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdvanceStatus {
    /// Prefix is valid so far, and more tokens are required for a complete `!N2` module.
    InProgress,
    /// Prefix is valid and currently forms a complete `!N2` module (can stop or keep adding items).
    Complete,
}

/// Machine-readable category for rejected chunks/tokens in [`MaskEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskErrorKind {
    SyntaxError,
    UndefinedRegister,
    DuplicateSsaRegister,
    ImmutableRegisterSet,
    TypeMismatch,
    CapabilityViolation,
    OwnershipViolation,
    AliasViolation,
    UnknownSchemaOrField,
    UnknownCell,
    UnknownFunction,
    ArityMismatch,
    PurityViolation,
    ControlFlowError,
    ContractError,
    IncompleteBlock,
}

/// Detailed error returned when [`MaskEngine::advance`] rejects a prefix chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskError {
    pub kind: MaskErrorKind,
    pub line: usize,
    pub col: usize,
    pub message: String,
}

impl std::fmt::Display for MaskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "noesis-mask error ({:?}) at {}:{}: {}",
            self.kind, self.line, self.col, self.message
        )
    }
}

impl std::error::Error for MaskError {}

/// Tracked metadata for each live in-scope SSA register inside a function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegInfo {
    pub ty: SysType,
    pub mutable: bool,
    pub moved_or_freed: bool,
    pub scope_depth: usize,
}

/// Recorded top-level columnar `schema` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaInfo {
    pub name: String,
    pub align: Option<u16>,
    pub fields: Vec<(String, ScalarType)>,
}

impl SchemaInfo {
    pub fn field_type(&self, field: &str) -> Option<ScalarType> {
        self.fields
            .iter()
            .find(|(name, _)| name == field)
            .map(|(_, ty)| *ty)
    }
}

/// Recorded top-level inline `@Q8` reflex cell (`~<id>:<rows>x<cols>:...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellSig {
    pub id: u16,
    pub rows: u16,
    pub cols: u16,
}

/// Recorded top-level function signature (`fn <name> params -> ret_type`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnSigInfo {
    pub name: String,
    pub params: Vec<(u32, SysType)>,
    pub ret_type: SysType,
}

/// Exact legal next tokens, registers, types, literals, and structural continuations at the
/// current cursor position of [`MaskEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AllowedContinuations {
    pub slot: String,
    pub keywords: Vec<String>,
    pub allowed_registers: Vec<(u32, SysType)>,
    pub expected_type: Option<SysType>,
    pub allowed_types: Vec<String>,
    pub allows_fresh_register: bool,
    pub allows_int_literal: bool,
    pub allows_negative_int_literal: bool,
    pub allows_float_literal: bool,
    pub allows_bool_literal: bool,
    pub allows_identifier: bool,
    pub allows_newline: bool,
    pub allows_eof: bool,
    pub allows_comment: bool,
}

/// Opaque, cheaply cloneable rollback snapshot of a [`MaskEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskState {
    decls: Arc<ModuleDecls>,
    phase: PhaseState,
    cursor: LineCursor,
}

// ---------------------------------------------------------------------------
// Internal Engine State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ModuleDecls {
    schemas: BTreeMap<String, SchemaInfo>,
    cells: BTreeMap<u16, CellSig>,
    functions: BTreeMap<String, FnSigInfo>,
    completed_functions: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SchemaBuilder {
    name: String,
    align: Option<u16>,
    fields: Vec<(String, ScalarType)>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FlowState {
    always_returns: bool,
    always_exits: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OwnBorrowEntry {
    slice_reg: u32,
    owner_reg: u32,
    is_mut: bool,
    used_at_least_once: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BlockKind {
    FnRoot,
    ForRange {
        saved_consumed_slices: BTreeSet<u32>,
        saved_col_ro: BTreeSet<(u32, String)>,
        saved_col_mut: BTreeSet<(u32, String)>,
        entry_live_owners: BTreeSet<u32>,
    },
    WhileLt {
        saved_consumed_slices: BTreeSet<u32>,
        saved_col_ro: BTreeSet<(u32, String)>,
        saved_col_mut: BTreeSet<(u32, String)>,
        entry_live_owners: BTreeSet<u32>,
    },
    IfThen {
        pre_consumed_slices: BTreeSet<u32>,
        pre_col_ro: BTreeSet<(u32, String)>,
        pre_col_mut: BTreeSet<(u32, String)>,
        pre_live_owners: BTreeSet<u32>,
        pre_moved_regs: BTreeSet<u32>,
        pre_own_borrows: Vec<OwnBorrowEntry>,
        pre_revoked_slices: BTreeSet<u32>,
    },
    IfElse {
        pre_consumed_slices: BTreeSet<u32>,
        pre_col_ro: BTreeSet<(u32, String)>,
        pre_col_mut: BTreeSet<(u32, String)>,
        pre_live_owners: BTreeSet<u32>,
        then_flow: FlowState,
        then_live_owners: BTreeSet<u32>,
        then_moved_regs: BTreeSet<u32>,
        then_revoked_slices: BTreeSet<u32>,
    },
    Reduce {
        dst_reg: u32,
        acc_type: ScalarType,
        saved_loop_depth: usize,
        saved_consumed_slices: BTreeSet<u32>,
        saved_col_ro: BTreeSet<(u32, String)>,
        saved_col_mut: BTreeSet<(u32, String)>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BlockFrame {
    kind: BlockKind,
    flow: FlowState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FnState {
    name: String,
    params: Vec<(u32, SysType)>,
    ret_type: SysType,
    in_header_contracts: bool,
    registers: BTreeMap<u32, RegInfo>,
    ever_defined_regs: BTreeSet<u32>,
    blocks: Vec<BlockFrame>,
    consumed_slices: BTreeSet<u32>,
    soa_col_ro_borrows: BTreeSet<(u32, String)>,
    soa_col_mut_borrows: BTreeSet<(u32, String)>,
    own_borrows: Vec<OwnBorrowEntry>,
    slice_origin: BTreeMap<u32, (u32, String)>,
    slice_owner: BTreeMap<u32, u32>,
    borrow_root: BTreeMap<u32, u32>,
    revoked_own_slices: BTreeSet<u32>,
    live_owners: BTreeSet<u32>,
    loop_depth: usize,
    reduce_depth: usize,
}

impl FnState {
    fn new(name: String, params: Vec<(u32, SysType)>, ret_type: SysType) -> Self {
        let mut registers = BTreeMap::new();
        let mut ever_defined_regs = BTreeSet::new();
        let mut live_owners = BTreeSet::new();
        for (reg, ty) in &params {
            registers.insert(
                *reg,
                RegInfo {
                    ty: ty.clone(),
                    mutable: false,
                    moved_or_freed: false,
                    scope_depth: 0,
                },
            );
            ever_defined_regs.insert(*reg);
            if matches!(ty, SysType::Own(_)) {
                live_owners.insert(*reg);
            }
        }
        Self {
            name,
            params,
            ret_type,
            in_header_contracts: true,
            registers,
            ever_defined_regs,
            blocks: vec![BlockFrame {
                kind: BlockKind::FnRoot,
                flow: FlowState::default(),
            }],
            consumed_slices: BTreeSet::new(),
            soa_col_ro_borrows: BTreeSet::new(),
            soa_col_mut_borrows: BTreeSet::new(),
            own_borrows: Vec::new(),
            slice_origin: BTreeMap::new(),
            slice_owner: BTreeMap::new(),
            borrow_root: BTreeMap::new(),
            revoked_own_slices: BTreeSet::new(),
            live_owners,
            loop_depth: 0,
            reduce_depth: 0,
        }
    }

    fn scope_depth(&self) -> usize {
        self.blocks.len().saturating_sub(1)
    }

    fn in_reduce(&self) -> bool {
        self.reduce_depth > 0
    }

    fn current_block(&self) -> &BlockFrame {
        self.blocks.last().expect("FnState always has FnRoot")
    }

    fn current_block_mut(&mut self) -> &mut BlockFrame {
        self.blocks.last_mut().expect("FnState always has FnRoot")
    }

    fn is_slice_usable(&self, r: u32) -> bool {
        !self.consumed_slices.contains(&r) && !self.revoked_own_slices.contains(&r)
    }

    fn is_owner_live(&self, r: u32) -> bool {
        self.live_owners.contains(&r)
            && self
                .registers
                .get(&r)
                .is_some_and(|info| matches!(info.ty, SysType::Own(_)) && !info.moved_or_freed)
    }

    fn has_unused_own_borrow(&self, owner_reg: u32, mut_only: bool) -> bool {
        self.own_borrows
            .iter()
            .any(|b| b.owner_reg == owner_reg && (!mut_only || b.is_mut) && !b.used_at_least_once)
    }

    fn mark_slice_used(&mut self, slice_reg: u32) {
        if let Some(&root) = self.borrow_root.get(&slice_reg) {
            for b in &mut self.own_borrows {
                if b.slice_reg == root {
                    b.used_at_least_once = true;
                }
            }
        }
    }

    fn revoke_borrow_family(&mut self, root_slice: u32) {
        let descendants: Vec<u32> = self
            .borrow_root
            .iter()
            .filter_map(|(&s, &root)| (root == root_slice).then_some(s))
            .collect();
        self.revoked_own_slices.insert(root_slice);
        for s in descendants {
            self.revoked_own_slices.insert(s);
        }
    }

    fn revoke_owner_borrows(&mut self, owner_reg: u32, mut_only: bool) {
        let roots: Vec<u32> = self
            .own_borrows
            .iter()
            .filter(|b| b.owner_reg == owner_reg && (!mut_only || b.is_mut))
            .map(|b| b.slice_reg)
            .collect();
        self.own_borrows
            .retain(|b| !(b.owner_reg == owner_reg && (!mut_only || b.is_mut)));
        for r in roots {
            self.revoke_borrow_family(r);
        }
    }

    fn pop_scope_registers(&mut self, depth: usize) {
        let removed: Vec<u32> = self
            .registers
            .iter()
            .filter_map(|(&r, info)| (info.scope_depth >= depth).then_some(r))
            .collect();
        for r in removed {
            self.registers.remove(&r);
            self.slice_origin.remove(&r);
            self.slice_owner.remove(&r);
            self.borrow_root.remove(&r);
            self.revoked_own_slices.remove(&r);
        }
        self.own_borrows
            .retain(|b| self.registers.contains_key(&b.slice_reg));
    }

    fn moved_reg_set(&self) -> BTreeSet<u32> {
        self.registers
            .iter()
            .filter_map(|(&r, info)| info.moved_or_freed.then_some(r))
            .collect()
    }

    fn restore_moved_regs(&mut self, moved: &BTreeSet<u32>) {
        for (&r, info) in &mut self.registers {
            info.moved_or_freed = moved.contains(&r);
        }
    }

    fn innermost_loop_entry_owners(&self) -> Option<&BTreeSet<u32>> {
        for frame in self.blocks.iter().rev() {
            match &frame.kind {
                BlockKind::ForRange {
                    entry_live_owners, ..
                }
                | BlockKind::WhileLt {
                    entry_live_owners, ..
                } => return Some(entry_live_owners),
                BlockKind::Reduce { .. } => return None,
                _ => {}
            }
        }
        None
    }

    fn param_type(&self, reg: u32) -> Option<&SysType> {
        self.params
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, ty)| ty)
    }

    fn usable_regs_matching(&self, pred: impl Fn(u32, &RegInfo) -> bool) -> Vec<(u32, SysType)> {
        self.registers
            .iter()
            .filter(|(&r, info)| pred(r, info))
            .map(|(&r, info)| (r, info.ty.clone()))
            .collect()
    }

    fn usable_scalar_regs(&self, expected: Option<ScalarType>) -> Vec<(u32, SysType)> {
        self.usable_regs_matching(|_, info| match &info.ty {
            SysType::Scalar(s) => expected.map_or(true, |e| *s == e),
            _ => false,
        })
    }

    fn usable_value_regs(&self, expected: &SysType) -> Vec<(u32, SysType)> {
        self.usable_regs_matching(|_, info| &info.ty == expected)
    }

    fn usable_slice_regs(&self, elem: Option<ScalarType>, mut_only: bool) -> Vec<(u32, SysType)> {
        self.usable_regs_matching(|r, info| {
            if !self.is_slice_usable(r) {
                return false;
            }
            match &info.ty {
                SysType::MutSlice(t) => elem.map_or(true, |e| *t == e),
                SysType::RoSlice(t) if !mut_only => elem.map_or(true, |e| *t == e),
                _ => false,
            }
        })
    }

    fn usable_len_regs(&self) -> Vec<(u32, SysType)> {
        self.usable_regs_matching(|r, info| {
            if !info.ty.has_len() {
                return false;
            }
            match &info.ty {
                SysType::RoSlice(_) | SysType::MutSlice(_) => self.is_slice_usable(r),
                SysType::Own(_) => self.is_owner_live(r),
                SysType::SoaRo(_) | SysType::SoaMut(_) => true,
                _ => false,
            }
        })
    }

    fn usable_live_owners(
        &self,
        elem: Option<ScalarType>,
        for_borrow: Option<bool>,
    ) -> Vec<(u32, SysType)> {
        self.usable_regs_matching(|r, info| {
            let SysType::Own(t) = info.ty else {
                return false;
            };
            if !self.is_owner_live(r) {
                return false;
            }
            if let Some(e) = elem {
                if t != e {
                    return false;
                }
            }
            if let Some(is_mut_borrow) = for_borrow {
                // own_ro rejects unused mut borrows; own_mut rejects any unused borrow
                if self.has_unused_own_borrow(r, !is_mut_borrow) {
                    return false;
                }
            }
            true
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PhaseState {
    NeedHeader,
    TopLevel,
    InSchema(SchemaBuilder),
    InFunction(Box<FnState>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LineCursor {
    line_no: usize,
    col_no: usize,
    in_comment: bool,
    pending_slash: bool,
    line_tokens: Vec<String>,
    current_tok: String,
    angle_depth: usize,
}

impl Default for LineCursor {
    fn default() -> Self {
        Self {
            line_no: 1,
            col_no: 1,
            in_comment: false,
            pending_slash: false,
            line_tokens: Vec::new(),
            current_tok: String::new(),
            angle_depth: 0,
        }
    }
}

/// Type- & Register-Aware Stateful Token Constrained Decoder for Noesis `!N2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskEngine {
    decls: Arc<ModuleDecls>,
    phase: PhaseState,
    cursor: LineCursor,
}

impl Default for MaskEngine {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Type Slot Kinds & Literal Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ScalarSet(u16);

impl ScalarSet {
    fn bit(s: ScalarType) -> u16 {
        let idx = match s {
            ScalarType::I8 => 0,
            ScalarType::I16 => 1,
            ScalarType::I32 => 2,
            ScalarType::I64 => 3,
            ScalarType::I128 => 4,
            ScalarType::U8 => 5,
            ScalarType::U16 => 6,
            ScalarType::U32 => 7,
            ScalarType::U64 => 8,
            ScalarType::U128 => 9,
            ScalarType::Usize => 10,
            ScalarType::F16 => 11,
            ScalarType::BF16 => 12,
            ScalarType::F32 => 13,
            ScalarType::F64 => 14,
            ScalarType::Bool => 15,
        };
        1u16 << idx
    }

    fn insert(&mut self, s: ScalarType) {
        self.0 |= Self::bit(s);
    }

    fn contains(self, s: ScalarType) -> bool {
        (self.0 & Self::bit(s)) != 0
    }

    fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn iter(self) -> impl Iterator<Item = ScalarType> {
        ALL_SCALARS.into_iter().filter(move |&s| self.contains(s))
    }
}

impl FromIterator<ScalarType> for ScalarSet {
    fn from_iter<I: IntoIterator<Item = ScalarType>>(iter: I) -> Self {
        let mut set = Self::default();
        for s in iter {
            set.insert(s);
        }
        set
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TypeSlot {
    Scalar,
    ParamType,
    RetType,
    ValueType,
    BindType,
    RoSlice(Option<ScalarSet>),
    MutSlice(Option<ScalarSet>),
    OwnSlice(Option<ScalarSet>),
    ScalarSet(ScalarSet),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OperandExpect {
    Scalar(ScalarType),
    Value(SysType),
    AnyScalar,
    AnyNumericScalar,
    AnyIntScalar,
    IntScalarForTarget(ScalarType),
    CmpSecond(FirstCmpOp),
    WhileSecond(FirstCmpOp),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FirstCmpOp {
    Reg(ScalarType),
    BoolLit,
    UIntLit,
    IntLit(i128),
    FloatLit,
}

#[derive(Debug, Clone, Default)]
struct CallArgTracker {
    mut_slices: BTreeSet<u32>,
    ro_slices: BTreeSet<u32>,
    mut_soas: BTreeSet<u32>,
    ro_soas: BTreeSet<u32>,
    arenas: BTreeSet<u32>,
    moved_owns: BTreeSet<u32>,
}

fn is_base85_byte(b: u8) -> bool {
    BASE85_ALPHABET.contains(&b)
}

fn expected_base85_len(byte_count: usize) -> usize {
    let full = byte_count / 4;
    let rem = byte_count % 4;
    full * 5 + if rem == 0 { 0 } else { rem + 1 }
}

fn is_valid_reg_digits_prefix(digits: &str) -> bool {
    if digits.is_empty() {
        return true;
    }
    if digits.len() > 1 && digits.starts_with('0') {
        return false;
    }
    digits.bytes().all(|b| b.is_ascii_digit()) && digits.parse::<u32>().is_ok()
}

fn parse_canonical_reg_id(tok: &str) -> Option<u32> {
    let digits = tok.strip_prefix('%')?;
    if digits.is_empty() || (digits.len() > 1 && digits.starts_with('0')) {
        return None;
    }
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u32>().ok()
}

fn reg_matches_prefix(reg_id: u32, tok: &str) -> bool {
    let Some(digits) = tok.strip_prefix('%') else {
        return false;
    };
    if digits.is_empty() {
        return true;
    }
    if digits.len() > 1 && digits.starts_with('0') {
        return false;
    }
    reg_id.to_string().starts_with(digits)
}

fn parse_operand_token(tok: &str) -> Option<Operand> {
    if let Some(id) = parse_canonical_reg_id(tok) {
        return Some(Operand::Reg(id));
    }
    if tok == "true" {
        return Some(Operand::BoolLit(true));
    }
    if tok == "false" {
        return Some(Operand::BoolLit(false));
    }
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        if let Ok(v) = i128::from_str_radix(hex, 16) {
            return Some(Operand::IntLit(v));
        }
        if let Ok(uv) = u128::from_str_radix(hex, 16) {
            return Some(Operand::UIntLit(uv));
        }
        return None;
    }
    if !tok.contains('.') && !tok.contains('e') && !tok.contains('E') {
        let (neg, digits) = match tok.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, tok),
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if let Ok(iv) = tok.parse::<i128>() {
            return Some(Operand::IntLit(iv));
        }
        if !neg {
            if let Ok(uv) = tok.parse::<u128>() {
                return Some(Operand::UIntLit(uv));
            }
        }
        return None;
    }
    if is_valid_float_lit_complete(tok) {
        if let Ok(fv) = tok.parse::<f64>() {
            if fv.is_finite() {
                return Some(Operand::FloatLit(fv));
            }
        }
    }
    None
}

fn is_valid_int_lit_prefix(tok: &str, allow_neg: bool, allow_u128_overflow: bool) -> bool {
    if tok.is_empty() {
        return true;
    }
    if tok == "-" {
        return allow_neg;
    }
    if let Some(rest) = tok.strip_prefix('-') {
        if !allow_neg {
            return false;
        }
        if rest.is_empty() {
            return true;
        }
        if !rest.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        return tok.parse::<i128>().is_ok();
    }
    if tok == "0x" || tok == "0X" {
        return true;
    }
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return false;
        }
        if hex.is_empty() {
            return true;
        }
        if i128::from_str_radix(hex, 16).is_ok() {
            return true;
        }
        return allow_u128_overflow && u128::from_str_radix(hex, 16).is_ok();
    }
    if !tok.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if tok.parse::<i128>().is_ok() {
        return true;
    }
    allow_u128_overflow && tok.parse::<u128>().is_ok()
}

fn is_valid_u64_lit_prefix(tok: &str) -> bool {
    if tok.is_empty() || tok == "0x" || tok == "0X" {
        return true;
    }
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        return hex.bytes().all(|b| b.is_ascii_hexdigit())
            && (hex.is_empty() || u64::from_str_radix(hex, 16).is_ok());
    }
    tok.bytes().all(|b| b.is_ascii_digit()) && tok.parse::<u64>().is_ok()
}

fn is_valid_u64_lit_complete(tok: &str) -> bool {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        return !hex.is_empty()
            && hex.bytes().all(|b| b.is_ascii_hexdigit())
            && u64::from_str_radix(hex, 16).is_ok();
    }
    !tok.is_empty() && tok.bytes().all(|b| b.is_ascii_digit()) && tok.parse::<u64>().is_ok()
}

fn is_valid_float_lit_prefix(tok: &str) -> bool {
    if tok.is_empty() {
        return true;
    }
    let bytes = tok.as_bytes();
    let mut i = 0usize;
    if bytes[i] == b'-' {
        i += 1;
        if i == bytes.len() {
            return true;
        }
    }
    let int_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == int_start {
        return false;
    }
    if i == bytes.len() {
        return true;
    }
    if bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == bytes.len() {
            return true;
        }
    }
    if bytes[i] == b'e' || bytes[i] == b'E' {
        i += 1;
        if i == bytes.len() {
            return true;
        }
        if bytes[i] == b'+' || bytes[i] == b'-' {
            i += 1;
            if i == bytes.len() {
                return true;
            }
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        return i == bytes.len();
    }
    false
}

fn is_valid_float_lit_complete(tok: &str) -> bool {
    if !(tok.contains('.') || tok.contains('e') || tok.contains('E')) {
        return false;
    }
    if !is_valid_float_lit_prefix(tok) {
        return false;
    }
    let last = tok.as_bytes().last().copied().unwrap_or(0);
    if matches!(last, b'e' | b'E' | b'+' | b'-') {
        return false;
    }
    tok.parse::<f64>().is_ok_and(|f| f.is_finite())
}

fn is_valid_dec_num_prefix(tok: &str) -> bool {
    is_valid_float_lit_prefix(tok)
}

fn is_valid_dec_num_complete(tok: &str) -> bool {
    if tok.is_empty() || !is_valid_float_lit_prefix(tok) {
        return false;
    }
    let last = tok.as_bytes().last().copied().unwrap_or(0);
    if matches!(last, b'-' | b'+' | b'e' | b'E' | b'.') {
        return false;
    }
    tok.parse::<f64>().is_ok_and(|f| f.is_finite())
}

fn is_valid_ident_prefix(tok: &str) -> bool {
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return true;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_valid_fn_name_prefix(tok: &str) -> bool {
    tok.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_reserved_schema_name(name: &str) -> bool {
    ScalarType::parse(name).is_some() || matches!(name, "void" | "arena" | "end" | "fn" | "schema")
}

fn parse_align_spec_str(tok: &str) -> Option<u16> {
    let inner = tok.strip_prefix("align(")?.strip_suffix(')')?;
    let n: u16 = inner.trim().parse().ok()?;
    is_valid_align(n).then_some(n)
}

fn is_align_spec_prefix(tok: &str) -> bool {
    ALIGN_SPECS.iter().any(|s| s.starts_with(tok))
}

fn scalar_matches_set(s: ScalarType, allowed: &Option<ScalarSet>) -> bool {
    allowed.as_ref().map_or(true, |set| set.contains(s))
}

fn validate_type_prefix(tok: &str, slot: &TypeSlot, decls: &ModuleDecls) -> bool {
    if tok.is_empty() {
        return true;
    }
    match slot {
        TypeSlot::Scalar => ALL_SCALARS.iter().any(|s| s.name().starts_with(tok)),
        TypeSlot::ScalarSet(set) => set.iter().any(|s| s.name().starts_with(tok)),
        TypeSlot::RoSlice(allowed) => validate_wrapped_scalar_prefix(tok, "ro<", allowed),
        TypeSlot::MutSlice(allowed) => validate_wrapped_scalar_prefix(tok, "mut<", allowed),
        TypeSlot::OwnSlice(allowed) => validate_wrapped_scalar_prefix(tok, "own<", allowed),
        TypeSlot::ParamType => {
            ALL_SCALARS.iter().any(|s| s.name().starts_with(tok))
                || "arena".starts_with(tok)
                || validate_wrapped_scalar_prefix(tok, "ro<", &None)
                || validate_wrapped_scalar_prefix(tok, "mut<", &None)
                || validate_wrapped_scalar_prefix(tok, "own<", &None)
                || validate_res_prefix(tok)
                || (!decls.schemas.is_empty()
                    && (validate_soa_prefix(tok, "soa_ro<", decls)
                        || validate_soa_prefix(tok, "soa_mut<", decls)))
        }
        TypeSlot::RetType => {
            "void".starts_with(tok)
                || ALL_SCALARS.iter().any(|s| s.name().starts_with(tok))
                || validate_res_prefix(tok)
                || validate_wrapped_scalar_prefix(tok, "own<", &None)
        }
        TypeSlot::ValueType => {
            ALL_SCALARS.iter().any(|s| s.name().starts_with(tok))
                || validate_vec_prefix(tok)
                || validate_res_prefix(tok)
        }
        TypeSlot::BindType => {
            let own_ret_elems: ScalarSet = decls
                .functions
                .values()
                .filter_map(|f| f.ret_type.own_elem())
                .collect();
            ALL_SCALARS.iter().any(|s| s.name().starts_with(tok))
                || validate_vec_prefix(tok)
                || validate_res_prefix(tok)
                || (!own_ret_elems.is_empty()
                    && validate_wrapped_scalar_prefix(tok, "own<", &Some(own_ret_elems)))
        }
    }
}

fn validate_wrapped_scalar_prefix(tok: &str, prefix: &str, allowed: &Option<ScalarSet>) -> bool {
    if let Some(set) = allowed {
        if set.is_empty() {
            return false;
        }
    }
    if prefix.starts_with(tok) {
        return true;
    }
    let Some(rest) = tok.strip_prefix(prefix) else {
        return false;
    };
    if let Some(inner) = rest.strip_suffix('>') {
        return ScalarType::parse(inner).is_some_and(|s| scalar_matches_set(s, allowed));
    }
    if rest.contains('>') {
        return false;
    }
    ALL_SCALARS
        .iter()
        .any(|s| scalar_matches_set(*s, allowed) && s.name().starts_with(rest))
}

fn validate_soa_prefix(tok: &str, prefix: &str, decls: &ModuleDecls) -> bool {
    if decls.schemas.is_empty() {
        return false;
    }
    if prefix.starts_with(tok) {
        return true;
    }
    let Some(rest) = tok.strip_prefix(prefix) else {
        return false;
    };
    if let Some(inner) = rest.strip_suffix('>') {
        return decls.schemas.contains_key(inner.trim());
    }
    if rest.contains('>') {
        return false;
    }
    let trimmed = rest.trim_start();
    if trimmed.is_empty() {
        return true;
    }
    if let Some(before_ws) = trimmed.strip_suffix(|c: char| c.is_ascii_whitespace()) {
        return decls.schemas.contains_key(before_ws.trim());
    }
    decls.schemas.keys().any(|name| name.starts_with(trimmed))
}

fn validate_vec_prefix(tok: &str) -> bool {
    if "vec<".starts_with(tok) {
        return true;
    }
    let Some(rest) = tok.strip_prefix("vec<") else {
        return false;
    };
    if let Some(inner) = rest.strip_suffix('>') {
        let Some((elem_s, lanes_s)) = inner.split_once(',') else {
            return false;
        };
        let Some(elem) = ScalarType::parse(elem_s.trim()) else {
            return false;
        };
        let Ok(lanes) = lanes_s.trim().parse::<u16>() else {
            return false;
        };
        return is_valid_simd_spec(elem, lanes);
    }
    if rest.contains('>') {
        return false;
    }
    if let Some((elem_s, after_comma)) = rest.split_once(',') {
        let Some(elem) = ScalarType::parse(elem_s.trim()) else {
            return false;
        };
        if !elem.is_simd_lane_type() {
            return false;
        }
        let l = after_comma.trim_start();
        if l.is_empty() {
            return true;
        }
        if l.chars().any(|c| c.is_ascii_whitespace()) {
            let trimmed = l.trim();
            return SIMD_LANE_STRS.contains(&trimmed) && after_comma.trim_end().ends_with(trimmed);
        }
        return SIMD_LANE_STRS.iter().any(|cand| cand.starts_with(l));
    }
    let e = rest.trim_start();
    if e.is_empty() {
        return true;
    }
    if e.chars().any(|c| c.is_ascii_whitespace()) {
        let trimmed = e.trim();
        return ScalarType::parse(trimmed).is_some_and(ScalarType::is_simd_lane_type);
    }
    SIMD_SCALARS.iter().any(|s| s.name().starts_with(e))
}

fn validate_res_prefix(tok: &str) -> bool {
    if "res<".starts_with(tok) {
        return true;
    }
    let Some(rest) = tok.strip_prefix("res<") else {
        return false;
    };
    if let Some(inner) = rest.strip_suffix('>') {
        let Some((ok_s, err_s)) = inner.split_once(',') else {
            return false;
        };
        return ScalarType::parse(ok_s.trim()).is_some()
            && ScalarType::parse(err_s.trim()).is_some();
    }
    if rest.contains('>') {
        return false;
    }
    if let Some((ok_s, after_comma)) = rest.split_once(',') {
        if ScalarType::parse(ok_s.trim()).is_none() {
            return false;
        }
        let e = after_comma.trim_start();
        if e.is_empty() {
            return true;
        }
        if e.chars().any(|c| c.is_ascii_whitespace()) {
            return ScalarType::parse(e.trim()).is_some();
        }
        return ALL_SCALARS.iter().any(|s| s.name().starts_with(e));
    }
    let o = rest.trim_start();
    if o.is_empty() {
        return true;
    }
    if o.chars().any(|c| c.is_ascii_whitespace()) {
        return ScalarType::parse(o.trim()).is_some();
    }
    ALL_SCALARS.iter().any(|s| s.name().starts_with(o))
}

fn parse_type_for_slot(tok: &str, slot: &TypeSlot, decls: &ModuleDecls) -> Option<SysType> {
    let ty = SysType::parse(tok)?;
    let ok = match (slot, &ty) {
        (TypeSlot::Scalar, SysType::Scalar(_)) => true,
        (TypeSlot::ScalarSet(set), SysType::Scalar(got)) => set.contains(*got),
        (TypeSlot::RoSlice(allowed), SysType::RoSlice(t)) => scalar_matches_set(*t, allowed),
        (TypeSlot::MutSlice(allowed), SysType::MutSlice(t)) => scalar_matches_set(*t, allowed),
        (TypeSlot::OwnSlice(allowed), SysType::Own(t)) => scalar_matches_set(*t, allowed),
        (TypeSlot::ParamType, SysType::Void | SysType::Vec(_, _)) => false,
        (TypeSlot::ParamType, SysType::SoaRo(s) | SysType::SoaMut(s)) => {
            decls.schemas.contains_key(s)
        }
        (TypeSlot::ParamType, _) => true,
        (
            TypeSlot::RetType,
            SysType::Void | SysType::Scalar(_) | SysType::Res(_, _) | SysType::Own(_),
        ) => true,
        (TypeSlot::ValueType, _) => ty.is_value_type(),
        (TypeSlot::BindType, SysType::Own(t)) => decls
            .functions
            .values()
            .any(|f| f.ret_type == SysType::Own(*t)),
        (TypeSlot::BindType, _) => ty.is_value_type(),
        _ => false,
    };
    ok.then_some(ty)
}

fn list_allowed_types_for_slot(slot: &TypeSlot, decls: &ModuleDecls, prefix: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_if = |s: String| {
        if s.starts_with(prefix) {
            out.push(s);
        }
    };
    match slot {
        TypeSlot::Scalar => {
            for s in ALL_SCALARS {
                push_if(s.name().to_string());
            }
        }
        TypeSlot::ScalarSet(set) => {
            for s in set.iter() {
                push_if(s.name().to_string());
            }
        }
        TypeSlot::RoSlice(allowed) => {
            for s in ALL_SCALARS {
                if scalar_matches_set(s, allowed) {
                    push_if(format!("ro<{}>", s.name()));
                }
            }
        }
        TypeSlot::MutSlice(allowed) => {
            for s in ALL_SCALARS {
                if scalar_matches_set(s, allowed) {
                    push_if(format!("mut<{}>", s.name()));
                }
            }
        }
        TypeSlot::OwnSlice(allowed) => {
            for s in ALL_SCALARS {
                if scalar_matches_set(s, allowed) {
                    push_if(format!("own<{}>", s.name()));
                }
            }
        }
        TypeSlot::ParamType => {
            for s in ALL_SCALARS {
                push_if(s.name().to_string());
            }
            push_if("arena".to_string());
            for s in ALL_SCALARS {
                push_if(format!("ro<{}>", s.name()));
                push_if(format!("mut<{}>", s.name()));
                push_if(format!("own<{}>", s.name()));
            }
            for schema_name in decls.schemas.keys() {
                push_if(format!("soa_ro<{schema_name}>"));
                push_if(format!("soa_mut<{schema_name}>"));
            }
            if "res<".starts_with(prefix) || prefix.starts_with("res<") {
                push_if("res<T, E>".to_string());
            }
        }
        TypeSlot::RetType => {
            push_if("void".to_string());
            for s in ALL_SCALARS {
                push_if(s.name().to_string());
                push_if(format!("own<{}>", s.name()));
            }
            if "res<".starts_with(prefix) || prefix.starts_with("res<") {
                push_if("res<T, E>".to_string());
            }
        }
        TypeSlot::ValueType | TypeSlot::BindType => {
            for s in ALL_SCALARS {
                push_if(s.name().to_string());
            }
            if "vec<".starts_with(prefix) || prefix.starts_with("vec<") {
                push_if("vec<T, L>".to_string());
            }
            if "res<".starts_with(prefix) || prefix.starts_with("res<") {
                push_if("res<T, E>".to_string());
            }
            if matches!(slot, TypeSlot::BindType) {
                let own_ret_elems: ScalarSet = decls
                    .functions
                    .values()
                    .filter_map(|f| f.ret_type.own_elem())
                    .collect();
                for s in own_ret_elems.iter() {
                    push_if(format!("own<{}>", s.name()));
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Reflex Cell Prefix & Complete Validation
// ---------------------------------------------------------------------------

fn validate_reflex_cell_prefix(
    tok: &str,
    decls: &ModuleDecls,
) -> Result<(), (MaskErrorKind, String)> {
    let Some(spec) = tok.strip_prefix('~') else {
        return Err((
            MaskErrorKind::SyntaxError,
            "reflex cell must start with `~`".to_string(),
        ));
    };
    if spec.is_empty() {
        return Ok(());
    }
    // Split on '|' (header vs payload)
    let (meta, payload_opt) = match spec.split_once('|') {
        Some((m, p)) => (m, Some(p)),
        None => (spec, None),
    };
    let parts: Vec<&str> = meta.split(':').collect();
    if parts.len() > 4 {
        return Err((
            MaskErrorKind::SyntaxError,
            "reflex cell header has too many `:` fields (expected `~<id>:<R>x<C>:<scale>:<bias>|<b85>`)"
                .to_string(),
        ));
    }
    // Part 0: id (u16)
    let id_s = parts[0];
    if !id_s.bytes().all(|b| b.is_ascii_digit()) {
        return Err((
            MaskErrorKind::SyntaxError,
            format!("invalid reflex cell id `{id_s}`"),
        ));
    }
    if !id_s.is_empty() && id_s.parse::<u16>().is_err() {
        return Err((
            MaskErrorKind::SyntaxError,
            format!("reflex cell id `{id_s}` overflows u16"),
        ));
    }
    if parts.len() >= 2 {
        let id: u16 = id_s.parse().map_err(|_| {
            (
                MaskErrorKind::SyntaxError,
                format!("missing or invalid reflex cell id `{id_s}`"),
            )
        })?;
        if decls.cells.contains_key(&id) {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("duplicate reflex cell `~{id}`"),
            ));
        }
        // Part 1: <rows>x<cols>
        let shape = parts[1];
        if let Some((r_s, c_s)) = shape.split_once('x') {
            if r_s.is_empty() || r_s.parse::<u16>().is_err() {
                return Err((
                    MaskErrorKind::SyntaxError,
                    format!("invalid reflex cell rows `{r_s}`"),
                ));
            }
            if !c_s.bytes().all(|b| b.is_ascii_digit())
                || (!c_s.is_empty() && c_s.parse::<u16>().is_err())
            {
                return Err((
                    MaskErrorKind::SyntaxError,
                    format!("invalid reflex cell cols `{c_s}`"),
                ));
            }
        } else if !shape.bytes().all(|b| b.is_ascii_digit())
            || (!shape.is_empty() && shape.parse::<u16>().is_err())
        {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("invalid reflex cell shape `{shape}`"),
            ));
        }
    }
    if parts.len() >= 3 {
        let shape = parts[1];
        let Some((r_s, c_s)) = shape.split_once('x') else {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("reflex cell shape `{shape}` missing `x`"),
            ));
        };
        if r_s.parse::<u16>().is_err() || c_s.parse::<u16>().is_err() {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("invalid reflex cell shape `{shape}`"),
            ));
        }
        if !is_valid_dec_num_prefix(parts[2]) {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("invalid reflex cell scale `{}`", parts[2]),
            ));
        }
    }
    if parts.len() == 4 {
        if !is_valid_dec_num_complete(parts[2]) {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("incomplete reflex cell scale `{}`", parts[2]),
            ));
        }
        if !is_valid_dec_num_prefix(parts[3]) {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("invalid reflex cell bias `{}`", parts[3]),
            ));
        }
    }
    if let Some(payload) = payload_opt {
        if parts.len() != 4 || !is_valid_dec_num_complete(parts[3]) {
            return Err((
                MaskErrorKind::SyntaxError,
                "reflex cell header must be `~<id>:<R>x<C>:<scale>:<bias>|<b85>`".to_string(),
            ));
        }
        let (r_s, c_s) = parts[1].split_once('x').unwrap();
        let rows: u16 = r_s.parse().unwrap();
        let cols: u16 = c_s.parse().unwrap();
        let max_b85 = expected_base85_len(usize::from(rows) * usize::from(cols));
        if payload.len() > max_b85 {
            return Err((
                MaskErrorKind::SyntaxError,
                format!(
                    "reflex cell Base85 payload length {} exceeds expected {max_b85} for {rows}x{cols}",
                    payload.len()
                ),
            ));
        }
        if let Some(bad) = payload.bytes().find(|&b| !is_base85_byte(b)) {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("invalid Base85 byte 0x{bad:02x} in reflex cell payload"),
            ));
        }
    }
    Ok(())
}

fn parse_and_validate_reflex_cell(
    tok: &str,
    decls: &ModuleDecls,
) -> Result<CellSig, (MaskErrorKind, String)> {
    validate_reflex_cell_prefix(tok, decls)?;
    let spec = tok.strip_prefix('~').unwrap();
    let Some((meta, payload)) = spec.split_once('|') else {
        return Err((
            MaskErrorKind::SyntaxError,
            "reflex cell missing `|<base85>` payload".to_string(),
        ));
    };
    let parts: Vec<&str> = meta.split(':').collect();
    if parts.len() != 4 {
        return Err((
            MaskErrorKind::SyntaxError,
            "reflex cell header must be `~<id>:<R>x<C>:<scale>:<bias>|<b85>`".to_string(),
        ));
    }
    let id: u16 = parts[0].parse().map_err(|_| {
        (
            MaskErrorKind::SyntaxError,
            format!("invalid reflex cell id `{}`", parts[0]),
        )
    })?;
    if decls.cells.contains_key(&id) {
        return Err((
            MaskErrorKind::SyntaxError,
            format!("duplicate reflex cell `~{id}`"),
        ));
    }
    let (r_s, c_s) = parts[1].split_once('x').ok_or_else(|| {
        (
            MaskErrorKind::SyntaxError,
            format!("invalid reflex cell shape `{}`", parts[1]),
        )
    })?;
    let rows: u16 = r_s.parse().map_err(|_| {
        (
            MaskErrorKind::SyntaxError,
            format!("invalid reflex cell rows `{r_s}`"),
        )
    })?;
    let cols: u16 = c_s.parse().map_err(|_| {
        (
            MaskErrorKind::SyntaxError,
            format!("invalid reflex cell cols `{c_s}`"),
        )
    })?;
    let _scale: f64 = parts[2].parse().map_err(|_| {
        (
            MaskErrorKind::SyntaxError,
            format!("invalid reflex cell scale `{}`", parts[2]),
        )
    })?;
    let _bias: f64 = parts[3].parse().map_err(|_| {
        (
            MaskErrorKind::SyntaxError,
            format!("invalid reflex cell bias `{}`", parts[3]),
        )
    })?;
    let decoded =
        base85::decode(payload).map_err(|e| (MaskErrorKind::SyntaxError, e.to_string()))?;
    let expected_bytes = usize::from(rows) * usize::from(cols);
    if decoded.len() != expected_bytes {
        return Err((
            MaskErrorKind::SyntaxError,
            format!(
                "reflex cell ~{id} ({rows}x{cols}) expected {expected_bytes} bytes, got {}",
                decoded.len()
            ),
        ));
    }
    Ok(CellSig { id, rows, cols })
}

// ---------------------------------------------------------------------------
// `v_shuffle` Lane Mask Incremental Validation
// ---------------------------------------------------------------------------

fn validate_vshuffle_mask_prefix(
    raw_mask: &str,
    dst_lanes: u16,
) -> Result<(), (MaskErrorKind, String)> {
    if raw_mask.is_empty() {
        return Ok(());
    }
    let (closer, body) = if let Some(rest) = raw_mask.strip_prefix('<') {
        (Some('>'), rest)
    } else if let Some(rest) = raw_mask.strip_prefix('[') {
        (Some(']'), rest)
    } else {
        (None, raw_mask)
    };
    let (inner, closed) = if let Some(c) = closer {
        if let Some(pos) = body.find(c) {
            if pos + c.len_utf8() != body.len() {
                return Err((
                    MaskErrorKind::SyntaxError,
                    format!("unexpected characters after `{c}` in `v_shuffle` mask `{raw_mask}`"),
                ));
            }
            (&body[..pos], true)
        } else {
            (body, false)
        }
    } else {
        if body.contains('>') || body.contains(']') || body.contains('<') || body.contains('[') {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("mismatched brackets in `v_shuffle` mask `{raw_mask}`"),
            ));
        }
        (body, false)
    };

    let max_idx = dst_lanes * 2;
    if inner.is_empty() {
        if closed {
            return Err((
                MaskErrorKind::SyntaxError,
                "empty `v_shuffle` lane mask".to_string(),
            ));
        }
        return Ok(());
    }
    let parts: Vec<&str> = inner.split(',').collect();
    if parts.len() > usize::from(dst_lanes) {
        return Err((
            MaskErrorKind::TypeMismatch,
            format!(
                "`v_shuffle` mask has {} indices, exceeding vector lane count {dst_lanes}",
                parts.len()
            ),
        ));
    }
    for (idx_i, part) in parts.iter().enumerate() {
        let is_last = idx_i + 1 == parts.len();
        if part.is_empty() {
            if !is_last || closed {
                return Err((
                    MaskErrorKind::SyntaxError,
                    format!("empty lane index in `v_shuffle` mask `{raw_mask}`"),
                ));
            }
            continue;
        }
        if !part.bytes().all(|b| b.is_ascii_digit()) {
            return Err((
                MaskErrorKind::SyntaxError,
                format!("invalid `v_shuffle` lane index `{part}`"),
            ));
        }
        let val: u16 = part.parse().map_err(|_| {
            (
                MaskErrorKind::TypeMismatch,
                format!("`v_shuffle` lane index `{part}` out of range (< {max_idx})"),
            )
        })?;
        if val >= max_idx {
            return Err((
                MaskErrorKind::TypeMismatch,
                format!("`v_shuffle` lane index {val} out of range (must be < {max_idx})"),
            ));
        }
    }
    if closed && parts.len() != usize::from(dst_lanes) {
        return Err((
            MaskErrorKind::TypeMismatch,
            format!(
                "`v_shuffle` mask has {} indices, expected exactly {dst_lanes}",
                parts.len()
            ),
        ));
    }
    Ok(())
}

fn validate_vshuffle_mask_complete(
    raw_mask: &str,
    dst_lanes: u16,
) -> Result<(), (MaskErrorKind, String)> {
    validate_vshuffle_mask_prefix(raw_mask, dst_lanes)?;
    let inner = if let Some(rest) = raw_mask.strip_prefix('<') {
        rest.strip_suffix('>').ok_or_else(|| {
            (
                MaskErrorKind::SyntaxError,
                format!("unclosed `<` in `v_shuffle` mask `{raw_mask}`"),
            )
        })?
    } else if let Some(rest) = raw_mask.strip_prefix('[') {
        rest.strip_suffix(']').ok_or_else(|| {
            (
                MaskErrorKind::SyntaxError,
                format!("unclosed `[` in `v_shuffle` mask `{raw_mask}`"),
            )
        })?
    } else {
        raw_mask
    };
    if inner.is_empty() || !inner.contains(',') || inner.ends_with(',') {
        return Err((
            MaskErrorKind::SyntaxError,
            format!("incomplete `v_shuffle` lane mask `{raw_mask}` (expected {dst_lanes} comma-separated indices)"),
        ));
    }
    let count = inner.split(',').count();
    if count != usize::from(dst_lanes) {
        return Err((
            MaskErrorKind::TypeMismatch,
            format!("`v_shuffle` mask has {count} indices, expected exactly {dst_lanes}"),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Core MaskEngine Implementation
// ---------------------------------------------------------------------------

impl MaskEngine {
    /// Creates a new stateful `!N2` constrained decoder at line 1, column 1 (`NeedHeader`).
    pub fn new() -> Self {
        Self {
            decls: Arc::new(ModuleDecls::default()),
            phase: PhaseState::NeedHeader,
            cursor: LineCursor::default(),
        }
    }

    /// Captures a cheap cloneable rollback snapshot (for beam search or speculative decoding).
    pub fn snapshot(&self) -> MaskState {
        MaskState {
            decls: Arc::clone(&self.decls),
            phase: self.phase.clone(),
            cursor: self.cursor.clone(),
        }
    }

    /// Restores the engine from a previously captured [`MaskState`] snapshot.
    pub fn restore(&mut self, state: MaskState) {
        self.decls = state.decls;
        self.phase = state.phase;
        self.cursor = state.cursor;
    }

    /// Reconstructs a [`MaskEngine`] from a [`MaskState`] snapshot.
    pub fn from_snapshot(state: MaskState) -> Self {
        Self {
            decls: state.decls,
            phase: state.phase,
            cursor: state.cursor,
        }
    }

    /// Current high-level decoder phase.
    pub fn phase(&self) -> MaskPhase {
        match &self.phase {
            PhaseState::NeedHeader => MaskPhase::NeedHeader,
            PhaseState::TopLevel => MaskPhase::TopLevel,
            PhaseState::InSchema(_) => MaskPhase::InSchema,
            PhaseState::InFunction(f) => {
                if f.in_header_contracts && f.blocks.len() == 1 {
                    MaskPhase::InFunctionHeaderContracts
                } else {
                    MaskPhase::InFunctionBody
                }
            }
        }
    }

    pub fn line_number(&self) -> usize {
        self.cursor.line_no
    }

    pub fn column_number(&self) -> usize {
        self.cursor.col_no
    }

    pub fn scope_depth(&self) -> usize {
        match &self.phase {
            PhaseState::InFunction(f) => f.scope_depth(),
            _ => 0,
        }
    }

    pub fn block_depth(&self) -> usize {
        match &self.phase {
            PhaseState::InFunction(f) => f.blocks.len(),
            PhaseState::InSchema(_) => 1,
            _ => 0,
        }
    }

    pub fn in_reduce(&self) -> bool {
        match &self.phase {
            PhaseState::InFunction(f) => f.in_reduce(),
            _ => false,
        }
    }

    pub fn current_function(&self) -> Option<&str> {
        match &self.phase {
            PhaseState::InFunction(f) => Some(f.name.as_str()),
            _ => None,
        }
    }

    pub fn current_return_type(&self) -> Option<&SysType> {
        match &self.phase {
            PhaseState::InFunction(f) => Some(&f.ret_type),
            _ => None,
        }
    }

    /// Returns all currently in-scope defined SSA registers in the active function (empty outside `fn`).
    pub fn defined_registers(&self) -> &BTreeMap<u32, RegInfo> {
        match &self.phase {
            PhaseState::InFunction(f) => &f.registers,
            _ => &EMPTY_REGS,
        }
    }

    pub fn schemas(&self) -> &BTreeMap<String, SchemaInfo> {
        &self.decls.schemas
    }

    pub fn cells(&self) -> &BTreeMap<u16, CellSig> {
        &self.decls.cells
    }

    pub fn functions(&self) -> &BTreeMap<String, FnSigInfo> {
        &self.decls.functions
    }

    /// Returns `true` iff the consumed prefix currently forms a complete, valid `!N2` module
    /// (with `!N2` header, at least one closed `fn ... end`, and no unclosed schemas/blocks).
    pub fn is_complete(&self) -> bool {
        if self.cursor.pending_slash {
            return false;
        }
        if matches!(self.phase, PhaseState::TopLevel)
            && self.decls.completed_functions >= 1
            && self.cursor.line_tokens.is_empty()
            && self.cursor.current_tok.is_empty()
        {
            return true;
        }
        // Also accept EOF directly after a closing `end` of the outermost function without trailing `\n`
        if let PhaseState::InFunction(f) = &self.phase {
            if f.blocks.len() == 1 {
                let is_end_line = (self.cursor.line_tokens.is_empty()
                    && self.cursor.current_tok == "end")
                    || (self.cursor.line_tokens.len() == 1
                        && self.cursor.line_tokens[0] == "end"
                        && self.cursor.current_tok.is_empty());
                if is_end_line {
                    let mut tmp = self.clone();
                    if tmp.advance_in_place("\n").is_ok() {
                        return matches!(tmp.phase, PhaseState::TopLevel)
                            && tmp.decls.completed_functions >= 1;
                    }
                }
            }
        }
        false
    }

    /// Atomically advances the decoder by an arbitrary UTF-8 slice (`chunk`).
    ///
    /// On error, `self` is left completely unmodified (transactional rollback).
    pub fn advance(&mut self, chunk: &str) -> Result<AdvanceStatus, MaskError> {
        let mut next = self.clone();
        next.advance_in_place(chunk)?;
        *self = next;
        Ok(if self.is_complete() {
            AdvanceStatus::Complete
        } else {
            AdvanceStatus::InProgress
        })
    }

    /// Non-mutating lookahead test: returns `true` iff `chunk` is a legal continuation from the
    /// current state.
    pub fn can_accept(&self, chunk: &str) -> bool {
        let mut next = self.clone();
        next.advance_in_place(chunk).is_ok()
    }

    /// Filters a model tokenizer vocabulary, returning the sorted indices of every token accepted
    /// from the current state.
    pub fn filter_vocab(&self, vocab: &[&str]) -> Vec<usize> {
        let mut accepted = Vec::new();
        for (idx, tok) in vocab.iter().enumerate() {
            if self.can_accept(tok) {
                accepted.push(idx);
            }
        }
        accepted
    }

    /// Serializes the current decoder state and [`AllowedContinuations`] into strict RFC 8259
    /// JSON (zero external crate dependencies) for CLI / MCP integration.
    pub fn to_json_state(&self) -> String {
        let allowed = self.allowed_continuations();
        let mut out = String::with_capacity(512);
        out.push('{');
        let _ = write!(
            out,
            "\"phase\":\"{}\",\"complete\":{},\"line\":{},\"col\":{},",
            self.phase().as_str(),
            self.is_complete(),
            self.cursor.line_no,
            self.cursor.col_no,
        );
        out.push_str("\"current_function\":");
        push_json_opt_str(&mut out, self.current_function());
        out.push_str(",\"return_type\":");
        let ret_name = self.current_return_type().map(SysType::display_name);
        push_json_opt_str(&mut out, ret_name.as_deref());
        let _ = write!(
            out,
            ",\"scope_depth\":{},\"in_reduce\":{},",
            self.scope_depth(),
            self.in_reduce(),
        );

        // Schemas
        out.push_str("\"schemas\":[");
        for (i, name) in self.decls.schemas.keys().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, name);
        }
        out.push_str("],\"cells\":[");
        for (i, id) in self.decls.cells.keys().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{id}");
        }
        out.push_str("],\"functions\":[");
        for (i, name) in self.decls.functions.keys().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, name);
        }
        out.push_str("],\"registers\":[");
        for (i, (&id, info)) in self.defined_registers().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":{id},\"type\":\"{}\",\"mutable\":{},\"moved_or_freed\":{},\"scope_depth\":{}}}",
                escape_json_str(&info.ty.display_name()),
                info.mutable,
                info.moved_or_freed,
                info.scope_depth,
            );
        }
        out.push_str("],\"allowed\":{\"slot\":");
        push_json_str(&mut out, &allowed.slot);
        out.push_str(",\"expected_type\":");
        let exp_name = allowed.expected_type.as_ref().map(SysType::display_name);
        push_json_opt_str(&mut out, exp_name.as_deref());
        out.push_str(",\"keywords\":[");
        for (i, kw) in allowed.keywords.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, kw);
        }
        out.push_str("],\"allowed_registers\":[");
        for (i, (id, ty)) in allowed.allowed_registers.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":{id},\"type\":\"{}\"}}",
                escape_json_str(&ty.display_name())
            );
        }
        out.push_str("],\"allowed_types\":[");
        for (i, t) in allowed.allowed_types.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, t);
        }
        let _ = write!(
            out,
            "],\"allows_fresh_register\":{},\"allows_int_literal\":{},\"allows_negative_int_literal\":{},\"allows_float_literal\":{},\"allows_bool_literal\":{},\"allows_identifier\":{},\"allows_newline\":{},\"allows_eof\":{},\"allows_comment\":{}}}}}",
            allowed.allows_fresh_register,
            allowed.allows_int_literal,
            allowed.allows_negative_int_literal,
            allowed.allows_float_literal,
            allowed.allows_bool_literal,
            allowed.allows_identifier,
            allowed.allows_newline,
            allowed.allows_eof,
            allowed.allows_comment,
        );
        out
    }

    // -----------------------------------------------------------------------
    // Character-Level Streaming Engine
    // -----------------------------------------------------------------------

    fn err(&self, kind: MaskErrorKind, message: impl Into<String>) -> MaskError {
        MaskError {
            kind,
            line: self.cursor.line_no,
            col: self.cursor.col_no,
            message: message.into(),
        }
    }

    fn advance_in_place(&mut self, chunk: &str) -> Result<(), MaskError> {
        for (byte_idx, ch) in chunk.char_indices() {
            if let Err(err) = self.step_char(ch) {
                let tail = &chunk[byte_idx + ch.len_utf8()..];
                let rest_tok: String = tail
                    .chars()
                    .take_while(|c| !c.is_ascii_whitespace() && *c != '/')
                    .collect();
                if !rest_tok.is_empty() && !self.cursor.current_tok.is_empty() {
                    if let PhaseState::InFunction(f) = &self.phase {
                        let full_tok = format!("{}{rest_tok}", self.cursor.current_tok);
                        if self.cursor.line_tokens.is_empty() && !full_tok.starts_with('%') {
                            return Err(self.classify_rejected_stmt_head(f, &full_tok));
                        }
                        if self.cursor.line_tokens.len() == 2
                            && self.cursor.line_tokens[0].starts_with('%')
                        {
                            if let Some((_, dst_ty)) =
                                parse_typed_any_target(&self.cursor.line_tokens[0])
                            {
                                return Err(self.classify_rejected_rhs_op(f, &dst_ty, &full_tok));
                            }
                        }
                    }
                }
                return Err(err);
            }
        }
        Ok(())
    }

    fn step_char(&mut self, ch: char) -> Result<(), MaskError> {
        if self.cursor.in_comment {
            if ch == '\n' {
                self.finish_line()?;
                self.cursor.line_no += 1;
                self.cursor.col_no = 1;
            } else {
                self.cursor.col_no += 1;
            }
            return Ok(());
        }

        if self.cursor.pending_slash {
            if ch == '/' {
                self.cursor.pending_slash = false;
                if !self.cursor.current_tok.is_empty() {
                    let tok = std::mem::take(&mut self.cursor.current_tok);
                    self.commit_token(tok)?;
                }
                // If line already has tokens, verify it is legal to terminate before comment.
                if !self.cursor.line_tokens.is_empty() {
                    self.validate_line_ready_to_end()?;
                }
                self.cursor.in_comment = true;
                self.cursor.col_no += 1;
                return Ok(());
            } else {
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    format!("unexpected character `{ch}` after `/` (expected `//` comment)"),
                ));
            }
        }

        if ch == '\n' {
            if self.cursor.angle_depth > 0 {
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    "unclosed `<...>` generic type before newline",
                ));
            }
            if !self.cursor.current_tok.is_empty() {
                let tok = std::mem::take(&mut self.cursor.current_tok);
                self.commit_token(tok)?;
            }
            self.finish_line()?;
            self.cursor.line_no += 1;
            self.cursor.col_no = 1;
            return Ok(());
        }

        if ch == '/' && self.cursor.angle_depth == 0 {
            self.cursor.pending_slash = true;
            self.cursor.col_no += 1;
            return Ok(());
        }

        if ch == '\r' {
            if self.cursor.angle_depth > 0 {
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    "carriage return inside `<...>` generic type",
                ));
            }
            if !self.cursor.current_tok.is_empty() {
                let tok = std::mem::take(&mut self.cursor.current_tok);
                self.commit_token(tok)?;
            }
            self.cursor.col_no += 1;
            return Ok(());
        }

        if ch == ' ' || ch == '\t' {
            if self.cursor.angle_depth > 0 {
                if ch == '\t' {
                    return Err(self.err(
                        MaskErrorKind::SyntaxError,
                        "tab character not allowed inside `<...>` generic type",
                    ));
                }
                self.cursor.current_tok.push(ch);
                self.validate_partial_current_token()?;
                self.cursor.col_no += 1;
                return Ok(());
            }
            if !self.cursor.current_tok.is_empty() {
                let tok = std::mem::take(&mut self.cursor.current_tok);
                self.commit_token(tok)?;
            }
            self.cursor.col_no += 1;
            return Ok(());
        }

        // Control characters or non-ASCII outside comments are invalid in `!N2` syntax
        if !ch.is_ascii_graphic() {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("unexpected character `{ch:?}` in `!N2` source"),
            ));
        }

        // Maintain `angle_depth` identically to `parser.rs::tokenize_line`
        if ch == '<' {
            if let Some(prev) = self.cursor.current_tok.as_bytes().last().copied() {
                if prev.is_ascii_alphanumeric() || prev == b'_' {
                    self.cursor.angle_depth += 1;
                }
            }
        } else if ch == '>' && self.cursor.angle_depth > 0 {
            self.cursor.angle_depth -= 1;
        }

        self.cursor.current_tok.push(ch);
        self.validate_partial_current_token()?;
        self.cursor.col_no += 1;
        Ok(())
    }

    fn commit_token(&mut self, tok: String) -> Result<(), MaskError> {
        self.validate_complete_token(&tok)?;
        self.cursor.line_tokens.push(tok);
        Ok(())
    }

    fn finish_line(&mut self) -> Result<(), MaskError> {
        self.cursor.in_comment = false;
        self.cursor.pending_slash = false;
        self.cursor.angle_depth = 0;
        let tokens = std::mem::take(&mut self.cursor.line_tokens);
        if tokens.is_empty() {
            return Ok(());
        }
        self.commit_line(&tokens)
    }

    // -----------------------------------------------------------------------
    // Partial Token Validation (Character-by-Character Prefix Automaton)
    // -----------------------------------------------------------------------

    fn validate_partial_current_token(&self) -> Result<(), MaskError> {
        let tok = self.cursor.current_tok.as_str();
        let toks = self.cursor.line_tokens.as_slice();
        let slot_idx = toks.len();

        match &self.phase {
            PhaseState::NeedHeader => {
                if slot_idx > 0 {
                    return Err(self.err(
                        MaskErrorKind::SyntaxError,
                        "unexpected extra token after `!N2` header",
                    ));
                }
                if !"!N2".starts_with(tok) {
                    return Err(self.err(
                        MaskErrorKind::SyntaxError,
                        format!("expected `!N2` header on first active line, got `{tok}`"),
                    ));
                }
                Ok(())
            }
            PhaseState::TopLevel => self.validate_top_level_prefix(toks, tok),
            PhaseState::InSchema(sb) => self.validate_schema_body_prefix(sb, toks, tok),
            PhaseState::InFunction(f) => self.validate_fn_line_prefix(f, toks, tok),
        }
    }

    fn validate_top_level_prefix(&self, toks: &[String], tok: &str) -> Result<(), MaskError> {
        if toks.is_empty() {
            if tok.starts_with('~') {
                return validate_reflex_cell_prefix(tok, &self.decls)
                    .map_err(|(k, m)| self.err(k, m));
            }
            if "schema".starts_with(tok) || "fn".starts_with(tok) {
                return Ok(());
            }
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("unexpected top-level token `{tok}` (expected `~...`, `schema`, or `fn`)"),
            ));
        }

        let head = toks[0].as_str();
        if head.starts_with('~') {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                "reflex cell definition must be a single whitespace-free token",
            ));
        }
        if head == "schema" {
            match toks.len() {
                1 => {
                    if is_align_spec_prefix(tok) || is_valid_ident_prefix(tok) {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::SyntaxError,
                            format!("expected `align(16|32|64)` or schema identifier, got `{tok}`"),
                        ))
                    }
                }
                2 => {
                    if parse_align_spec_str(&toks[1]).is_none() {
                        return Err(self.err(
                            MaskErrorKind::SyntaxError,
                            "unexpected extra token after schema name",
                        ));
                    }
                    if is_valid_ident_prefix(tok) {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::SyntaxError,
                            format!("invalid schema identifier `{tok}`"),
                        ))
                    }
                }
                _ => Err(self.err(
                    MaskErrorKind::SyntaxError,
                    "unexpected extra token in `schema` declaration",
                )),
            }
        } else if head == "fn" {
            self.validate_fn_header_prefix(toks, tok)
        } else {
            Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("unexpected top-level token `{head}`"),
            ))
        }
    }

    fn validate_fn_header_prefix(&self, toks: &[String], tok: &str) -> Result<(), MaskError> {
        if toks.len() == 1 {
            if is_valid_fn_name_prefix(tok) {
                return Ok(());
            }
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("invalid function identifier `{tok}`"),
            ));
        }
        // Check whether `->` has already appeared
        if let Some(arrow_pos) = toks.iter().position(|t| t == "->") {
            if toks.len() == arrow_pos + 1 {
                if validate_type_prefix(tok, &TypeSlot::RetType, &self.decls) {
                    return Ok(());
                }
                return Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    format!("invalid function return type `{tok}`"),
                ));
            }
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                "unexpected extra token after function return type",
            ));
        }
        // Before `->`: either `->` prefix or `%<id>:<param_type>`
        if "->".starts_with(tok) {
            return Ok(());
        }
        if tok.starts_with('%') {
            let existing_param_regs = collect_header_param_regs(&toks[2..]);
            return self.validate_fresh_typed_reg_prefix(
                tok,
                &existing_param_regs,
                &TypeSlot::ParamType,
                "parameter",
            );
        }
        Err(self.err(
            MaskErrorKind::SyntaxError,
            format!("expected parameter `%<id>:<type>` or `->`, got `{tok}`"),
        ))
    }

    fn validate_schema_body_prefix(
        &self,
        sb: &SchemaBuilder,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        if !toks.is_empty() {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("unexpected extra token `{tok}` in schema `{}`", sb.name),
            ));
        }
        if !sb.fields.is_empty() && "end".starts_with(tok) {
            return Ok(());
        }
        if let Some((fname, ty_part)) = tok.split_once(':') {
            if !is_valid_ident(fname) {
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    format!("invalid field identifier `{fname}` in schema `{}`", sb.name),
                ));
            }
            if sb.fields.iter().any(|(n, _)| n == fname) {
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    format!("duplicate field `{fname}` in schema `{}`", sb.name),
                ));
            }
            if !validate_type_prefix(ty_part, &TypeSlot::Scalar, &self.decls) {
                return Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    format!(
                        "invalid scalar field type `{ty_part}` in schema `{}.{fname}`",
                        sb.name
                    ),
                ));
            }
            return Ok(());
        }
        if is_valid_ident_prefix(tok) {
            Ok(())
        } else {
            Err(self.err(
                MaskErrorKind::SyntaxError,
                format!(
                    "expected `<field>:<ScalarType>` or `end` in schema `{}`, got `{tok}`",
                    sb.name
                ),
            ))
        }
    }

    fn validate_fresh_typed_reg_prefix(
        &self,
        tok: &str,
        forbidden_regs: &BTreeSet<u32>,
        ty_slot: &TypeSlot,
        ctx: &str,
    ) -> Result<(), MaskError> {
        let Some(after_pct) = tok.strip_prefix('%') else {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("expected `{ctx}` register `%<id>:<type>`, got `{tok}`"),
            ));
        };
        if let Some((id_s, ty_part)) = after_pct.split_once(':') {
            let Some(reg) = parse_canonical_reg_id(&format!("%{id_s}")) else {
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    format!("invalid register id `%{id_s}` in {ctx}"),
                ));
            };
            if forbidden_regs.contains(&reg) {
                return Err(self.err(
                    MaskErrorKind::DuplicateSsaRegister,
                    format!(
                        "SSA single-assignment violation: register `%{reg}` is already defined"
                    ),
                ));
            }
            if !validate_type_prefix(ty_part, ty_slot, &self.decls) {
                return Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    format!("invalid type `{ty_part}` for `%{reg}` in {ctx}"),
                ));
            }
            return Ok(());
        }
        if is_valid_reg_digits_prefix(after_pct) {
            Ok(())
        } else {
            Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("invalid register id `{tok}` in {ctx}"),
            ))
        }
    }

    fn validate_fresh_bare_reg_prefix(&self, tok: &str) -> Result<(), MaskError> {
        let Some(after_pct) = tok.strip_prefix('%') else {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("expected fresh SSA register `%<id>`, got `{tok}`"),
            ));
        };
        if is_valid_reg_digits_prefix(after_pct) {
            Ok(())
        } else {
            Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("invalid SSA register id `{tok}`"),
            ))
        }
    }

    fn validate_existing_reg_prefix(
        &self,
        tok: &str,
        allowed: &[(u32, SysType)],
        empty_kind: MaskErrorKind,
        mismatch_kind: MaskErrorKind,
        context: &str,
    ) -> Result<(), MaskError> {
        let Some(after_pct) = tok.strip_prefix('%') else {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("expected register `%<id>` for {context}, got `{tok}`"),
            ));
        };
        if !is_valid_reg_digits_prefix(after_pct) {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("invalid register syntax `{tok}` for {context}"),
            ));
        }
        if allowed.is_empty() {
            return Err(self.err(
                empty_kind,
                format!("no valid register available for {context}"),
            ));
        }
        if allowed.iter().any(|(r, _)| reg_matches_prefix(*r, tok)) {
            return Ok(());
        }
        // Distinguish undefined register vs wrong type/capability/ownership if digits are complete
        Err(self.err(
            mismatch_kind,
            format!("no legal register matching `{tok}` for {context}"),
        ))
    }

    fn validate_fn_line_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        if toks.is_empty() {
            // Token 0: either `%dst:<ty>` SSA binding or a legal statement keyword
            if tok.starts_with('%') {
                return self.validate_fresh_typed_reg_prefix(
                    tok,
                    &f.ever_defined_regs,
                    &TypeSlot::BindType,
                    "SSA binding",
                );
            }
            let legal_kws = self.legal_stmt_head_keywords(f);
            if legal_kws.iter().any(|kw| kw.starts_with(tok)) {
                return Ok(());
            }
            return Err(self.classify_rejected_stmt_head(f, tok));
        }

        let head = toks[0].as_str();
        if head.starts_with('%') {
            return self.validate_let_line_prefix(f, toks, tok);
        }

        match head {
            "end" | "else_br" | "break_loop" | "continue_loop" => Err(self.err(
                MaskErrorKind::ArityMismatch,
                format!("`{head}` takes no operands, unexpected `{tok}`"),
            )),
            "yield" => {
                if toks.len() != 1 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`yield` takes exactly 1 operand",
                    ));
                }
                let BlockKind::Reduce { acc_type, .. } = f.current_block().kind else {
                    return Err(self.err(
                        MaskErrorKind::ControlFlowError,
                        "`yield` is only valid inside a `reduce_*` block",
                    ));
                };
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(acc_type))
            }
            "requires" | "ensures" => {
                self.validate_contract_prefix(f, head == "ensures", toks, tok)
            }
            "guard" => match toks.len() {
                1 => {
                    if "<=".starts_with(tok) {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::SyntaxError,
                            format!("expected `<=` after `guard`, got `{tok}`"),
                        ))
                    }
                }
                2 | 3 => {
                    self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
                }
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    "`guard <= <lhs> <rhs>` takes exactly 2 operands",
                )),
            },
            "guard_pow2" => {
                if toks.len() != 1 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`guard_pow2` takes exactly 1 operand",
                    ));
                }
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
            }
            "arena_alloc" => self.validate_arena_alloc_prefix(f, toks, tok),
            "own_alloc" => self.validate_own_alloc_prefix(f, toks, tok),
            "own_ro" => self.validate_own_borrow_prefix(f, toks, tok, false),
            "own_mut" => self.validate_own_borrow_prefix(f, toks, tok, true),
            "own_move" => self.validate_own_move_prefix(f, toks, tok),
            "own_free" => {
                if toks.len() != 1 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`own_free` takes exactly 1 operand",
                    ));
                }
                let allowed = f.usable_live_owners(None, None);
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::OwnershipViolation,
                    self.classify_bad_owner_prefix(f, tok),
                    "`own_free` owner",
                )
            }
            "split_mut" => self.validate_split_mut_prefix(f, toks, tok),
            "col_ro" => self.validate_col_proj_prefix(f, toks, tok, false),
            "col_mut" => self.validate_col_proj_prefix(f, toks, tok, true),
            "try_ret" => self.validate_try_ret_prefix(f, toks, tok),
            "call" => self.validate_call_prefix(f, &toks[1..], tok, &SysType::Void),
            "var" => self.validate_var_prefix(f, toks, tok),
            "set" => self.validate_set_prefix(f, toks, tok),
            "st" => self.validate_st_prefix(f, toks, tok),
            "v_store" => self.validate_vstore_prefix(f, toks, tok),
            "prefetch" => match toks.len() {
                1 => {
                    let allowed = f.usable_slice_regs(None, false);
                    self.validate_existing_reg_prefix(
                        tok,
                        &allowed,
                        MaskErrorKind::CapabilityViolation,
                        self.classify_bad_slice_prefix(f, tok, false),
                        "`prefetch` slice",
                    )
                }
                2 => {
                    self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
                }
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    "`prefetch` takes exactly 2 operands",
                )),
            },
            "for_range" | "par_for" => match toks.len() {
                1 => self.validate_fresh_bare_reg_prefix(tok),
                2 | 3 => {
                    self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
                }
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    format!("`{head}` takes exactly 3 operands (`%idx <start> <end>`)"),
                )),
            },
            "while_lt" => match toks.len() {
                1 => self.validate_operand_prefix(f, tok, &OperandExpect::AnyNumericScalar),
                2 => {
                    let first = classify_first_cmp_op(f, &toks[1]);
                    self.validate_operand_prefix(f, tok, &OperandExpect::WhileSecond(first))
                }
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    "`while_lt` takes exactly 2 operands",
                )),
            },
            "if_cond" => {
                if toks.len() != 1 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`if_cond` takes exactly 1 boolean operand",
                    ));
                }
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Bool))
            }
            "ret" => {
                if toks.len() != 1 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`ret` takes at most 1 operand",
                    ));
                }
                match &f.ret_type {
                    SysType::Void => Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`void` function cannot return a value",
                    )),
                    SysType::Scalar(s) => {
                        self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(*s))
                    }
                    SysType::Res(_, _) => self.validate_operand_prefix(
                        f,
                        tok,
                        &OperandExpect::Value(f.ret_type.clone()),
                    ),
                    SysType::Own(elem) => {
                        let allowed = self.legal_ret_own_regs(f, *elem);
                        self.validate_existing_reg_prefix(
                            tok,
                            &allowed,
                            MaskErrorKind::OwnershipViolation,
                            self.classify_bad_owner_prefix(f, tok),
                            "`ret` owned buffer",
                        )
                    }
                    other => Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("invalid return type `{}`", other.display_name()),
                    )),
                }
            }
            other => Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("unrecognized statement `{other}`"),
            )),
        }
    }

    fn validate_contract_prefix(
        &self,
        f: &FnState,
        is_ensures: bool,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        match toks.len() {
            1 => {
                if "pow2".starts_with(tok) || CONTRACT_CMPS.iter().any(|c| c.starts_with(tok)) {
                    Ok(())
                } else {
                    Err(self.err(
                        MaskErrorKind::ContractError,
                        format!("invalid contract operator `{tok}`"),
                    ))
                }
            }
            2 => {
                if toks[1] == "pow2" {
                    self.validate_contract_expr_prefix(f, tok, is_ensures, is_ensures)
                } else {
                    self.validate_contract_expr_prefix(f, tok, is_ensures, false)
                }
            }
            3 => {
                if toks[1] == "pow2" {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`pow2` contract clause takes 1 expression",
                    ));
                }
                let lhs_is_ret = toks[2] == "ret" || toks[2] == "len(ret)";
                let must_be_ret = is_ensures && !lhs_is_ret;
                self.validate_contract_expr_prefix(f, tok, is_ensures, must_be_ret)
            }
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                "too many tokens in contract clause",
            )),
        }
    }

    fn validate_contract_expr_prefix(
        &self,
        f: &FnState,
        tok: &str,
        allow_ret: bool,
        must_be_ret: bool,
    ) -> Result<(), MaskError> {
        let ret_val_ok = allow_ret && f.ret_type == SysType::Scalar(ScalarType::Usize);
        let ret_len_ok = allow_ret && matches!(f.ret_type, SysType::Own(_));

        if ret_val_ok && "ret".starts_with(tok) {
            return Ok(());
        }
        if ret_len_ok && "len(ret)".starts_with(tok) {
            return Ok(());
        }
        if must_be_ret {
            return Err(self.err(
                MaskErrorKind::ContractError,
                format!("`ensures` clause must constrain `ret` or `len(ret)`, got `{tok}`"),
            ));
        }

        // len(%param)
        let len_params: Vec<u32> = f
            .params
            .iter()
            .filter_map(|(r, ty)| ty.has_len().then_some(*r))
            .collect();
        if !len_params.is_empty() {
            if "len(".starts_with(tok) {
                return Ok(());
            }
            if let Some(after) = tok.strip_prefix("len(") {
                if let Some(inner) = after.strip_suffix(')') {
                    if let Some(id) = parse_canonical_reg_id(inner) {
                        if len_params.contains(&id) {
                            return Ok(());
                        }
                    }
                    return Err(self.err(
                        MaskErrorKind::ContractError,
                        format!("invalid `len(...)` parameter in contract `{tok}`"),
                    ));
                }
                if !after.contains(')')
                    && (after.is_empty()
                        || len_params.iter().any(|r| reg_matches_prefix(*r, after)))
                {
                    return Ok(());
                }
                return Err(self.err(
                    MaskErrorKind::ContractError,
                    format!("invalid `len(...)` parameter in contract `{tok}`"),
                ));
            }
        }

        // %param (must be :usize)
        if tok.starts_with('%') {
            let usize_params: Vec<(u32, SysType)> = f
                .params
                .iter()
                .filter(|(_, ty)| *ty == SysType::Scalar(ScalarType::Usize))
                .cloned()
                .collect();
            return self.validate_existing_reg_prefix(
                tok,
                &usize_params,
                MaskErrorKind::ContractError,
                MaskErrorKind::ContractError,
                "contract `usize` parameter",
            );
        }

        // Non-negative u64 integer literal (dec or hex)
        if is_valid_u64_lit_prefix(tok) {
            return Ok(());
        }

        Err(self.err(
            MaskErrorKind::ContractError,
            format!("invalid contract expression `{tok}`"),
        ))
    }

    fn validate_arena_alloc_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        let has_align = toks.len() >= 2 && parse_align_spec_str(&toks[1]).is_some();
        let target_idx = if has_align { 2 } else { 1 };
        if toks.len() == 1 && is_align_spec_prefix(tok) {
            return Ok(());
        }
        if toks.len() == target_idx {
            return self.validate_fresh_typed_reg_prefix(
                tok,
                &f.ever_defined_regs,
                &TypeSlot::MutSlice(None),
                "`arena_alloc` target",
            );
        }
        if toks.len() == target_idx + 1 {
            let arenas = f.usable_regs_matching(|_, info| info.ty == SysType::Arena);
            return self.validate_existing_reg_prefix(
                tok,
                &arenas,
                MaskErrorKind::TypeMismatch,
                self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch),
                "`arena_alloc` arena",
            );
        }
        if toks.len() == target_idx + 2 {
            return self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize));
        }
        Err(self.err(
            MaskErrorKind::ArityMismatch,
            "too many operands to `arena_alloc`",
        ))
    }

    fn validate_own_alloc_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        let has_align = toks.len() >= 2 && parse_align_spec_str(&toks[1]).is_some();
        let target_idx = if has_align { 2 } else { 1 };
        if toks.len() == 1 && is_align_spec_prefix(tok) {
            return Ok(());
        }
        if toks.len() == target_idx {
            return self.validate_fresh_typed_reg_prefix(
                tok,
                &f.ever_defined_regs,
                &TypeSlot::OwnSlice(None),
                "`own_alloc` target",
            );
        }
        if toks.len() == target_idx + 1 {
            return self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize));
        }
        Err(self.err(
            MaskErrorKind::ArityMismatch,
            "too many operands to `own_alloc`",
        ))
    }

    fn validate_own_borrow_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
        is_mut: bool,
    ) -> Result<(), MaskError> {
        let op_name = if is_mut { "own_mut" } else { "own_ro" };
        match toks.len() {
            1 => {
                let elems: ScalarSet = f
                    .usable_live_owners(None, Some(is_mut))
                    .into_iter()
                    .filter_map(|(_, ty)| ty.own_elem())
                    .collect();
                let ty_slot = if is_mut {
                    TypeSlot::MutSlice(Some(elems))
                } else {
                    TypeSlot::RoSlice(Some(elems))
                };
                self.validate_fresh_typed_reg_prefix(tok, &f.ever_defined_regs, &ty_slot, op_name)
            }
            2 => {
                let (_, elem_ty) = parse_typed_slice_target(&toks[1], is_mut).ok_or_else(|| {
                    self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("invalid `{op_name}` target `{}`", toks[1]),
                    )
                })?;
                let allowed = f.usable_live_owners(Some(elem_ty), Some(is_mut));
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::OwnershipViolation,
                    self.classify_bad_owner_prefix(f, tok),
                    op_name,
                )
            }
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                format!("`{op_name}` takes exactly 2 operands"),
            )),
        }
    }

    fn validate_own_move_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        match toks.len() {
            1 => {
                let elems: ScalarSet = f
                    .usable_live_owners(None, None)
                    .into_iter()
                    .filter_map(|(_, ty)| ty.own_elem())
                    .collect();
                self.validate_fresh_typed_reg_prefix(
                    tok,
                    &f.ever_defined_regs,
                    &TypeSlot::OwnSlice(Some(elems)),
                    "own_move",
                )
            }
            2 => {
                let (_, elem_ty) = parse_typed_own_target(&toks[1]).ok_or_else(|| {
                    self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("invalid `own_move` target `{}`", toks[1]),
                    )
                })?;
                let allowed = f.usable_live_owners(Some(elem_ty), None);
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::OwnershipViolation,
                    self.classify_bad_owner_prefix(f, tok),
                    "own_move",
                )
            }
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                "`own_move` takes exactly 2 operands",
            )),
        }
    }

    fn validate_split_mut_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        match toks.len() {
            1 => {
                let allowed = f.usable_slice_regs(None, true);
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::CapabilityViolation,
                    self.classify_bad_slice_prefix(f, tok, true),
                    "`split_mut` source",
                )
            }
            2 => self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize)),
            3 => {
                if "->".starts_with(tok) {
                    Ok(())
                } else {
                    Err(self.err(
                        MaskErrorKind::SyntaxError,
                        format!("expected `->` in `split_mut`, got `{tok}`"),
                    ))
                }
            }
            4 | 5 => self.validate_fresh_bare_reg_prefix(tok),
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                "`split_mut` takes syntax `split_mut %src <mid> -> %left %right`",
            )),
        }
    }

    fn validate_col_proj_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
        is_mut: bool,
    ) -> Result<(), MaskError> {
        let op_name = if is_mut { "col_mut" } else { "col_ro" };
        match toks.len() {
            1 => {
                let elems = self.eligible_soa_column_types(f, is_mut);
                let slot = if is_mut {
                    TypeSlot::MutSlice(Some(elems))
                } else {
                    TypeSlot::RoSlice(Some(elems))
                };
                if let Err(err) =
                    self.validate_fresh_typed_reg_prefix(tok, &f.ever_defined_regs, &slot, op_name)
                {
                    if err.kind == MaskErrorKind::TypeMismatch {
                        let all_elems = self.all_soa_column_types_ignoring_borrows(f, is_mut);
                        let all_slot = if is_mut {
                            TypeSlot::MutSlice(Some(all_elems))
                        } else {
                            TypeSlot::RoSlice(Some(all_elems))
                        };
                        if self
                            .validate_fresh_typed_reg_prefix(
                                tok,
                                &f.ever_defined_regs,
                                &all_slot,
                                op_name,
                            )
                            .is_ok()
                        {
                            return Err(self.err(
                                MaskErrorKind::AliasViolation,
                                format!("matching SoA column(s) already borrowed in `{op_name}`"),
                            ));
                        }
                    }
                    return Err(err);
                }
                Ok(())
            }
            2 => {
                let (_, elem_ty) = parse_typed_slice_target(&toks[1], is_mut).ok_or_else(|| {
                    self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("invalid `{op_name}` target `{}`", toks[1]),
                    )
                })?;
                let tables = self.eligible_soa_tables_for_elem(f, elem_ty, is_mut);
                self.validate_existing_reg_prefix(
                    tok,
                    &tables,
                    MaskErrorKind::UnknownSchemaOrField,
                    self.classify_bad_soa_table_prefix(f, tok, elem_ty, is_mut),
                    op_name,
                )
            }
            3 => {
                let (_, elem_ty) = parse_typed_slice_target(&toks[1], is_mut).unwrap();
                let tbl_reg = parse_canonical_reg_id(&toks[2]).unwrap();
                let fields = self.eligible_soa_fields(f, tbl_reg, elem_ty, is_mut);
                if fields.iter().any(|fld| fld.starts_with(tok)) {
                    Ok(())
                } else {
                    let all_fields =
                        self.all_soa_fields_ignoring_borrows(f, tbl_reg, elem_ty, is_mut);
                    let kind = if all_fields.iter().any(|fld| fld.starts_with(tok)) {
                        MaskErrorKind::AliasViolation
                    } else {
                        MaskErrorKind::UnknownSchemaOrField
                    };
                    Err(self.err(
                        kind,
                        format!(
                            "no compatible field matching `{tok}` on table `%{tbl_reg}` for `{op_name}` (`{}`)",
                            elem_ty.name()
                        ),
                    ))
                }
            }
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                format!("`{op_name}` takes syntax `{op_name} %dst:slice<T> %tbl <field>`"),
            )),
        }
    }

    fn validate_try_ret_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        let SysType::Res(_, fn_err_ty) = f.ret_type else {
            return Err(self.err(
                MaskErrorKind::TypeMismatch,
                "`try_ret` is only valid inside a function returning `res<_, E>`",
            ));
        };
        match toks.len() {
            1 => {
                let ok_tys: ScalarSet = f
                    .registers
                    .values()
                    .filter_map(|info| match info.ty {
                        SysType::Res(ok_ty, err_ty) if err_ty == fn_err_ty => Some(ok_ty),
                        _ => None,
                    })
                    .collect();
                self.validate_fresh_typed_reg_prefix(
                    tok,
                    &f.ever_defined_regs,
                    &TypeSlot::ScalarSet(ok_tys),
                    "try_ret",
                )
            }
            2 => {
                let (_, dst_ty) = parse_typed_scalar_target(&toks[1]).ok_or_else(|| {
                    self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("invalid `try_ret` target `{}`", toks[1]),
                    )
                })?;
                let expected = SysType::Res(dst_ty, fn_err_ty);
                let allowed = f.usable_value_regs(&expected);
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::TypeMismatch,
                    self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch),
                    "`try_ret` result register",
                )
            }
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                "`try_ret` takes syntax `try_ret %dst:T %r`",
            )),
        }
    }

    fn validate_call_prefix(
        &self,
        f: &FnState,
        after_call: &[String],
        tok: &str,
        expected_ret: &SysType,
    ) -> Result<(), MaskError> {
        if after_call.is_empty() {
            let callees = self.legal_callees(f, expected_ret);
            if callees.iter().any(|c| c.starts_with(tok)) {
                return Ok(());
            }
            // Distinguish unknown function vs return-type mismatch
            let any_fn_matches = self.decls.functions.keys().any(|c| c.starts_with(tok));
            let kind = if any_fn_matches {
                MaskErrorKind::TypeMismatch
            } else {
                MaskErrorKind::UnknownFunction
            };
            return Err(self.err(
                kind,
                format!(
                    "no callable function matching `{tok}` returning `{}`",
                    expected_ret.display_name()
                ),
            ));
        }
        let callee_name = after_call[0].as_str();
        let Some(sig) = self.decls.functions.get(callee_name) else {
            return Err(self.err(
                MaskErrorKind::UnknownFunction,
                format!("call to undefined function `{callee_name}`"),
            ));
        };
        let arg_idx = after_call.len() - 1;
        if arg_idx >= sig.params.len() {
            return Err(self.err(
                MaskErrorKind::ArityMismatch,
                format!(
                    "callee `{callee_name}` expects {} argument(s), got extra `{tok}`",
                    sig.params.len()
                ),
            ));
        }
        let tracker = self.build_call_arg_tracker(f, sig, &after_call[1..]);
        let (_, param_ty) = &sig.params[arg_idx];
        self.validate_call_arg_prefix(f, param_ty, &tracker, tok)
    }

    fn validate_call_arg_prefix(
        &self,
        f: &FnState,
        param_ty: &SysType,
        tracker: &CallArgTracker,
        tok: &str,
    ) -> Result<(), MaskError> {
        match param_ty {
            SysType::Scalar(s) => self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(*s)),
            SysType::Res(_, _) => {
                self.validate_operand_prefix(f, tok, &OperandExpect::Value(param_ty.clone()))
            }
            SysType::RoSlice(_)
            | SysType::MutSlice(_)
            | SysType::Own(_)
            | SysType::SoaRo(_)
            | SysType::SoaMut(_)
            | SysType::Arena => {
                let allowed = self.legal_call_capability_regs(f, param_ty, tracker);
                let bad_kind = self.classify_bad_call_cap_prefix(f, param_ty, tracker, tok);
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    bad_kind,
                    bad_kind,
                    &format!("`call` `{}` argument", param_ty.display_name()),
                )
            }
            SysType::Vec(_, _) | SysType::Void => {
                Err(self.err(MaskErrorKind::TypeMismatch, "invalid call parameter type"))
            }
        }
    }

    fn validate_var_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        match toks.len() {
            1 => self.validate_fresh_typed_reg_prefix(
                tok,
                &f.ever_defined_regs,
                &TypeSlot::ValueType,
                "var",
            ),
            2 => {
                if "=".starts_with(tok) {
                    Ok(())
                } else {
                    Err(self.err(
                        MaskErrorKind::SyntaxError,
                        format!("expected `=` in `var`, got `{tok}`"),
                    ))
                }
            }
            3 => {
                let (_, ty) = parse_typed_any_target(&toks[1]).ok_or_else(|| {
                    self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("invalid `var` target `{}`", toks[1]),
                    )
                })?;
                self.validate_operand_prefix(f, tok, &OperandExpect::Value(ty))
            }
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                "`var` takes syntax `var %reg:ty = <init>`",
            )),
        }
    }

    fn validate_set_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        match toks.len() {
            1 => {
                let allowed = f.usable_regs_matching(|_, info| info.mutable);
                let mismatch = self.classify_bad_set_target_prefix(f, tok);
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::ImmutableRegisterSet,
                    mismatch,
                    "`set` mutable target",
                )
            }
            2 => {
                if "=".starts_with(tok) {
                    Ok(())
                } else {
                    Err(self.err(
                        MaskErrorKind::SyntaxError,
                        format!("expected `=` in `set`, got `{tok}`"),
                    ))
                }
            }
            3 => {
                let reg = parse_canonical_reg_id(&toks[1]).unwrap();
                let ty = f.registers[&reg].ty.clone();
                self.validate_operand_prefix(f, tok, &OperandExpect::Value(ty))
            }
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                "`set` takes syntax `set %reg = <value>`",
            )),
        }
    }

    fn validate_st_prefix(&self, f: &FnState, toks: &[String], tok: &str) -> Result<(), MaskError> {
        match toks.len() {
            1 => {
                let allowed = f.usable_slice_regs(None, true);
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::CapabilityViolation,
                    self.classify_bad_slice_prefix(f, tok, true),
                    "`st` mutable slice",
                )
            }
            2 => self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize)),
            3 => {
                let slice_reg = parse_canonical_reg_id(&toks[1]).unwrap();
                let elem_ty = f.registers[&slice_reg].ty.slice_elem().unwrap();
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(elem_ty))
            }
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                "`st` takes syntax `st %mut_slice <idx> <val>`",
            )),
        }
    }

    fn validate_vstore_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        match toks.len() {
            1 => {
                let allowed = self.legal_vstore_slices(f);
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::CapabilityViolation,
                    self.classify_bad_slice_prefix(f, tok, true),
                    "`v_store` mutable slice",
                )
            }
            2 => self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize)),
            3 => {
                let slice_reg = parse_canonical_reg_id(&toks[1]).unwrap();
                let elem_ty = f.registers[&slice_reg].ty.slice_elem().unwrap();
                let allowed = f.usable_regs_matching(
                    |_, info| matches!(info.ty, SysType::Vec(e, _) if e == elem_ty),
                );
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::TypeMismatch,
                    self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch),
                    "`v_store` SIMD vector",
                )
            }
            _ => Err(self.err(
                MaskErrorKind::ArityMismatch,
                "`v_store` takes syntax `v_store %mut_slice <idx> %vec`",
            )),
        }
    }

    fn validate_let_line_prefix(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        let (_, dst_ty) = parse_typed_any_target(&toks[0]).ok_or_else(|| {
            self.err(
                MaskErrorKind::SyntaxError,
                format!("invalid SSA target `{}`", toks[0]),
            )
        })?;
        if toks.len() == 1 {
            return if "=".starts_with(tok) {
                Ok(())
            } else {
                Err(self.err(
                    MaskErrorKind::SyntaxError,
                    format!("expected `=` after `{}`, got `{tok}`", toks[0]),
                ))
            };
        }
        if toks.len() == 2 {
            let legal_ops = self.legal_rhs_opcodes(f, &dst_ty);
            if legal_ops.iter().any(|op| op.starts_with(tok)) {
                return Ok(());
            }
            return Err(self.classify_rejected_rhs_op(f, &dst_ty, tok));
        }

        let op = toks[2].as_str();
        let arg_pos = toks.len() - 3; // 0-based operand index after opcode
        self.validate_rhs_operand_prefix(f, &dst_ty, op, &toks[3..], arg_pos, tok)
    }

    fn validate_rhs_operand_prefix(
        &self,
        f: &FnState,
        dst_ty: &SysType,
        op: &str,
        prev_args: &[String],
        arg_pos: usize,
        tok: &str,
    ) -> Result<(), MaskError> {
        match op {
            "const" => {
                if arg_pos != 0 {
                    return Err(self.err(MaskErrorKind::ArityMismatch, "`const` takes 1 operand"));
                }
                self.validate_operand_prefix(f, tok, &OperandExpect::Value(dst_ty.clone()))
            }
            "len" => {
                if arg_pos != 0 {
                    return Err(self.err(MaskErrorKind::ArityMismatch, "`len` takes 1 operand"));
                }
                let allowed = f.usable_len_regs();
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::TypeMismatch,
                    self.classify_bad_len_prefix(f, tok),
                    "`len` buffer",
                )
            }
            "mul_checked" => {
                if arg_pos > 1 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`mul_checked` takes 2 operands",
                    ));
                }
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
            }
            op if BIN_ARITH_OPS.contains(&op)
                || BIN_BITWISE_OPS.contains(&op)
                || BIN_INT_ONLY_OPS.contains(&op)
                || BIN_FLOAT_ONLY_OPS.contains(&op) =>
            {
                if arg_pos > 1 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{op}` takes 2 operands"),
                    ));
                }
                let SysType::Scalar(s) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("`{op}` requires scalar destination"),
                    ));
                };
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(s))
            }
            "fma" | "clamp" => {
                if arg_pos > 2 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{op}` takes 3 operands"),
                    ));
                }
                let SysType::Scalar(s) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("`{op}` requires scalar destination"),
                    ));
                };
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(s))
            }
            "sel" => match arg_pos {
                0 => self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Bool)),
                1 | 2 => {
                    self.validate_operand_prefix(f, tok, &OperandExpect::Value(dst_ty.clone()))
                }
                _ => Err(self.err(MaskErrorKind::ArityMismatch, "`sel` takes 3 operands")),
            },
            "not" | "neg" | "abs" | "sqrt" | "sin" | "cos" | "tanh" | "exp" | "floor" | "bswap"
            | "bitrev" => {
                if arg_pos != 0 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{op}` takes 1 operand"),
                    ));
                }
                let SysType::Scalar(s) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("`{op}` requires scalar destination"),
                    ));
                };
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(s))
            }
            "popcnt" => {
                if arg_pos != 0 {
                    return Err(self.err(MaskErrorKind::ArityMismatch, "`popcnt` takes 1 operand"));
                }
                self.validate_operand_prefix(f, tok, &OperandExpect::AnyIntScalar)
            }
            "clz" | "ctz" => {
                if arg_pos != 0 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{op}` takes 1 operand"),
                    ));
                }
                let SysType::Scalar(s) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("`{op}` requires integer scalar destination"),
                    ));
                };
                self.validate_operand_prefix(f, tok, &OperandExpect::IntScalarForTarget(s))
            }
            op if CMP_OPS.contains(&op) => match arg_pos {
                0 => self.validate_operand_prefix(f, tok, &OperandExpect::AnyScalar),
                1 => {
                    let first = classify_first_cmp_op(f, &prev_args[0]);
                    self.validate_operand_prefix(f, tok, &OperandExpect::CmpSecond(first))
                }
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    format!("`{op}` takes 2 operands"),
                )),
            },
            "cast" => {
                let SysType::Scalar(dst_s) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`cast` requires scalar destination",
                    ));
                };
                match arg_pos {
                    0 => {
                        if dst_s.name().starts_with(tok) {
                            Ok(())
                        } else {
                            Err(self.err(
                                MaskErrorKind::TypeMismatch,
                                format!(
                                    "`cast` target type `{tok}` does not match destination `{}`",
                                    dst_s.name()
                                ),
                            ))
                        }
                    }
                    1 => self.validate_operand_prefix(f, tok, &OperandExpect::AnyScalar),
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`cast` takes 2 arguments (`<ScalarType> <src>`)",
                    )),
                }
            }
            "ld" => {
                let SysType::Scalar(dst_s) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`ld` requires scalar destination",
                    ));
                };
                match arg_pos {
                    0 => {
                        let allowed = f.usable_slice_regs(Some(dst_s), false);
                        self.validate_existing_reg_prefix(
                            tok,
                            &allowed,
                            MaskErrorKind::TypeMismatch,
                            self.classify_bad_slice_prefix(f, tok, false),
                            "`ld` slice",
                        )
                    }
                    1 => self.validate_operand_prefix(
                        f,
                        tok,
                        &OperandExpect::Scalar(ScalarType::Usize),
                    ),
                    _ => Err(self.err(MaskErrorKind::ArityMismatch, "`ld` takes 2 operands")),
                }
            }
            "q8_ld" => match arg_pos {
                0 => {
                    let Some(after_tilde) = tok.strip_prefix('~') else {
                        return Err(self.err(
                            MaskErrorKind::UnknownCell,
                            format!("`q8_ld` expects `~<cell_id>`, got `{tok}`"),
                        ));
                    };
                    if !after_tilde.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(self.err(
                            MaskErrorKind::UnknownCell,
                            format!("invalid reflex cell reference `{tok}`"),
                        ));
                    }
                    if self
                        .decls
                        .cells
                        .keys()
                        .any(|id| id.to_string().starts_with(after_tilde))
                    {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::UnknownCell,
                            format!("undefined reflex cell `{tok}`"),
                        ))
                    }
                }
                1 | 2 => {
                    self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
                }
                _ => Err(self.err(MaskErrorKind::ArityMismatch, "`q8_ld` takes 3 operands")),
            },
            "v_splat" => {
                let Some((elem, lanes)) = dst_ty.vec_spec() else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`v_splat` requires `vec<T, L>` destination",
                    ));
                };
                match arg_pos {
                    0 => {
                        if elem.name().starts_with(tok) {
                            Ok(())
                        } else {
                            Err(self.err(
                                MaskErrorKind::TypeMismatch,
                                format!(
                                    "`v_splat` element type `{tok}` does not match `{}`",
                                    elem.name()
                                ),
                            ))
                        }
                    }
                    1 => {
                        let ls = lanes.to_string();
                        if ls.starts_with(tok) {
                            Ok(())
                        } else {
                            Err(self.err(
                                MaskErrorKind::TypeMismatch,
                                format!("`v_splat` lanes `{tok}` does not match `{lanes}`"),
                            ))
                        }
                    }
                    2 => self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(elem)),
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`v_splat` takes 3 arguments (`<T> <L> <val>`)",
                    )),
                }
            }
            "v_load" => {
                let Some((elem, _)) = dst_ty.vec_spec() else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`v_load` requires `vec<T, L>` destination",
                    ));
                };
                match arg_pos {
                    0 => {
                        let allowed = f.usable_slice_regs(Some(elem), false);
                        self.validate_existing_reg_prefix(
                            tok,
                            &allowed,
                            MaskErrorKind::TypeMismatch,
                            self.classify_bad_slice_prefix(f, tok, false),
                            "`v_load` slice",
                        )
                    }
                    1 => self.validate_operand_prefix(
                        f,
                        tok,
                        &OperandExpect::Scalar(ScalarType::Usize),
                    ),
                    _ => Err(self.err(MaskErrorKind::ArityMismatch, "`v_load` takes 2 operands")),
                }
            }
            op if SIMD_BIN_ARITH_OPS.contains(&op) || SIMD_BIN_BIT_OPS.contains(&op) => {
                if arg_pos > 1 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{op}` takes 2 vector operands"),
                    ));
                }
                self.validate_operand_prefix(f, tok, &OperandExpect::Value(dst_ty.clone()))
            }
            "v_fma" => {
                if arg_pos > 2 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`v_fma` takes 3 vector operands",
                    ));
                }
                self.validate_operand_prefix(f, tok, &OperandExpect::Value(dst_ty.clone()))
            }
            op if SIMD_CMP_OPS.contains(&op) => {
                let Some((mask_elem, lanes)) = dst_ty.vec_spec() else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("`{op}` requires SIMD mask vector destination"),
                    ));
                };
                match arg_pos {
                    0 => {
                        let allowed = f.usable_regs_matching(|_, info| {
                            matches!(
                                info.ty,
                                SysType::Vec(e, l) if l == lanes && e.simd_mask_elem() == Some(mask_elem)
                            )
                        });
                        self.validate_existing_reg_prefix(
                            tok,
                            &allowed,
                            MaskErrorKind::TypeMismatch,
                            self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch),
                            &format!("`{op}` vector lhs"),
                        )
                    }
                    1 => {
                        let lhs_reg = parse_canonical_reg_id(&prev_args[0]).unwrap();
                        let lhs_ty = f.registers[&lhs_reg].ty.clone();
                        self.validate_operand_prefix(f, tok, &OperandExpect::Value(lhs_ty))
                    }
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{op}` takes 2 vector operands"),
                    )),
                }
            }
            "v_select" => {
                let Some((elem, lanes)) = dst_ty.vec_spec() else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`v_select` requires `vec<T, L>` destination",
                    ));
                };
                let mask_elem = elem.simd_mask_elem().ok_or_else(|| {
                    self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("`v_select` unsupported for `{}`", elem.name()),
                    )
                })?;
                match arg_pos {
                    0 => self.validate_operand_prefix(
                        f,
                        tok,
                        &OperandExpect::Value(SysType::Vec(mask_elem, lanes)),
                    ),
                    1 | 2 => {
                        self.validate_operand_prefix(f, tok, &OperandExpect::Value(dst_ty.clone()))
                    }
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`v_select` takes 3 vector operands",
                    )),
                }
            }
            op if SIMD_RED_OPS.contains(&op) => {
                if arg_pos != 0 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{op}` takes 1 vector operand"),
                    ));
                }
                let SysType::Scalar(elem) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("`{op}` requires scalar destination"),
                    ));
                };
                let allowed = f.usable_regs_matching(
                    |_, info| matches!(info.ty, SysType::Vec(e, _) if e == elem),
                );
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::TypeMismatch,
                    self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch),
                    &format!("`{op}` vector operand"),
                )
            }
            "v_extract" => {
                let SysType::Scalar(elem) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`v_extract` requires scalar destination",
                    ));
                };
                match arg_pos {
                    0 => {
                        let allowed = f.usable_regs_matching(
                            |_, info| matches!(info.ty, SysType::Vec(e, _) if e == elem),
                        );
                        self.validate_existing_reg_prefix(
                            tok,
                            &allowed,
                            MaskErrorKind::TypeMismatch,
                            self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch),
                            "`v_extract` vector",
                        )
                    }
                    1 => {
                        let vec_reg = parse_canonical_reg_id(&prev_args[0]).unwrap();
                        let (_, lanes) = f.registers[&vec_reg].ty.vec_spec().unwrap();
                        if !tok.bytes().all(|b| b.is_ascii_digit()) {
                            return Err(self.err(
                                MaskErrorKind::SyntaxError,
                                format!("invalid `v_extract` lane index `{tok}`"),
                            ));
                        }
                        if (0..lanes).any(|l| l.to_string().starts_with(tok)) {
                            Ok(())
                        } else {
                            Err(self.err(
                                MaskErrorKind::TypeMismatch,
                                format!(
                                    "`v_extract` lane index `{tok}` out of range for {lanes}-lane vector"
                                ),
                            ))
                        }
                    }
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`v_extract` takes 2 arguments (`%vec <lane>`)",
                    )),
                }
            }
            "v_shuffle" => {
                let Some((_, dst_lanes)) = dst_ty.vec_spec() else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`v_shuffle` requires `vec<T, L>` destination",
                    ));
                };
                match arg_pos {
                    0 | 1 => {
                        self.validate_operand_prefix(f, tok, &OperandExpect::Value(dst_ty.clone()))
                    }
                    _ => {
                        let mut raw_mask = prev_args[2..].join("");
                        raw_mask.push_str(tok);
                        validate_vshuffle_mask_prefix(&raw_mask, dst_lanes)
                            .map_err(|(k, m)| self.err(k, m))
                    }
                }
            }
            "ok" => {
                if arg_pos != 0 {
                    return Err(self.err(MaskErrorKind::ArityMismatch, "`ok` takes 1 operand"));
                }
                let SysType::Res(ok_ty, _) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`ok` requires `res<T, E>` destination",
                    ));
                };
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(ok_ty))
            }
            "err" => {
                if arg_pos != 0 {
                    return Err(self.err(MaskErrorKind::ArityMismatch, "`err` takes 1 operand"));
                }
                let SysType::Res(_, err_ty) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`err` requires `res<T, E>` destination",
                    ));
                };
                self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(err_ty))
            }
            "is_ok" => {
                if arg_pos != 0 {
                    return Err(self.err(MaskErrorKind::ArityMismatch, "`is_ok` takes 1 operand"));
                }
                let allowed =
                    f.usable_regs_matching(|_, info| matches!(info.ty, SysType::Res(_, _)));
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::TypeMismatch,
                    self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch),
                    "`is_ok` result register",
                )
            }
            "unwrap_ok" => {
                if arg_pos != 0 {
                    return Err(
                        self.err(MaskErrorKind::ArityMismatch, "`unwrap_ok` takes 1 operand")
                    );
                }
                let SysType::Scalar(t) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`unwrap_ok` requires scalar destination",
                    ));
                };
                let allowed = f.usable_regs_matching(
                    |_, info| matches!(info.ty, SysType::Res(ok_ty, _) if ok_ty == t),
                );
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::TypeMismatch,
                    self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch),
                    "`unwrap_ok` result register",
                )
            }
            "unwrap_err" => {
                if arg_pos != 0 {
                    return Err(
                        self.err(MaskErrorKind::ArityMismatch, "`unwrap_err` takes 1 operand")
                    );
                }
                let SysType::Scalar(t) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`unwrap_err` requires scalar destination",
                    ));
                };
                let allowed = f.usable_regs_matching(
                    |_, info| matches!(info.ty, SysType::Res(_, err_ty) if err_ty == t),
                );
                self.validate_existing_reg_prefix(
                    tok,
                    &allowed,
                    MaskErrorKind::TypeMismatch,
                    self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch),
                    "`unwrap_err` result register",
                )
            }
            "call" => self.validate_call_prefix(f, prev_args, tok, dst_ty),
            "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor" => {
                let SysType::Scalar(acc_s) = *dst_ty else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("`{op}` requires numeric scalar destination"),
                    ));
                };
                match arg_pos {
                    0 => self.validate_operand_prefix(f, tok, &OperandExpect::Scalar(acc_s)),
                    1 => self.validate_operand_prefix(
                        f,
                        tok,
                        &OperandExpect::Scalar(ScalarType::Usize),
                    ),
                    2 => self.validate_fresh_bare_reg_prefix(tok),
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{op}` takes 3 operands (`<init> <count> %idx`)"),
                    )),
                }
            }
            other => Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("unknown `!N2` opcode `{other}`"),
            )),
        }
    }

    fn validate_operand_prefix(
        &self,
        f: &FnState,
        tok: &str,
        expect: &OperandExpect,
    ) -> Result<(), MaskError> {
        if tok.starts_with('%') {
            let allowed = self.legal_operand_registers(f, expect);
            let bad = self.classify_bad_reg_prefix(f, tok, MaskErrorKind::TypeMismatch);
            return self.validate_existing_reg_prefix(
                tok,
                &allowed,
                MaskErrorKind::TypeMismatch,
                bad,
                "operand",
            );
        }

        match expect {
            OperandExpect::Scalar(s) => self.validate_scalar_literal_prefix(tok, *s),
            OperandExpect::Value(SysType::Scalar(s)) => self.validate_scalar_literal_prefix(tok, *s),
            OperandExpect::Value(other) => Err(self.err(
                MaskErrorKind::TypeMismatch,
                format!(
                    "expected `{}` register operand, got literal `{tok}`",
                    other.display_name()
                ),
            )),
            OperandExpect::AnyScalar => {
                if "true".starts_with(tok)
                    || "false".starts_with(tok)
                    || is_valid_int_lit_prefix(tok, true, true)
                    || is_valid_float_lit_prefix(tok)
                {
                    Ok(())
                } else {
                    Err(self.err(
                        MaskErrorKind::SyntaxError,
                        format!("invalid scalar operand `{tok}`"),
                    ))
                }
            }
            OperandExpect::AnyNumericScalar => {
                if is_valid_int_lit_prefix(tok, true, true) || is_valid_float_lit_prefix(tok) {
                    Ok(())
                } else {
                    Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("expected numeric operand, got `{tok}`"),
                    ))
                }
            }
            OperandExpect::AnyIntScalar => {
                if is_valid_int_lit_prefix(tok, true, true) {
                    Ok(())
                } else {
                    Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("expected integer operand, got `{tok}`"),
                    ))
                }
            }
            OperandExpect::IntScalarForTarget(t) => self.validate_scalar_literal_prefix(tok, *t),
            OperandExpect::CmpSecond(first) => match first {
                FirstCmpOp::Reg(s) => self.validate_scalar_literal_prefix(tok, *s),
                FirstCmpOp::BoolLit => self.validate_scalar_literal_prefix(tok, ScalarType::Bool),
                FirstCmpOp::UIntLit => self.validate_scalar_literal_prefix(tok, ScalarType::U128),
                FirstCmpOp::IntLit(_) => {
                    // Literal second operand defaults to I64 in prover.rs
                    if is_valid_int_lit_prefix(tok, true, false) {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            format!("expected integer operand matching lhs integer literal, got `{tok}`"),
                        ))
                    }
                }
                FirstCmpOp::FloatLit => Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    format!("comparison with float literal lhs requires a float register rhs, got `{tok}`"),
                )),
            },
            OperandExpect::WhileSecond(first) => match first {
                FirstCmpOp::Reg(s) => self.validate_scalar_literal_prefix(tok, *s),
                FirstCmpOp::UIntLit => self.validate_scalar_literal_prefix(tok, ScalarType::U128),
                FirstCmpOp::IntLit(v) => {
                    // Both literals => common = Usize in prover.rs (non-negative u64 only!)
                    if *v < 0 || *v > i128::from(u64::MAX) {
                        return Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            format!("`while_lt` with signed/wide int literal `{v}` requires a matching integer register rhs"),
                        ));
                    }
                    self.validate_scalar_literal_prefix(tok, ScalarType::Usize)
                }
                FirstCmpOp::FloatLit => Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    format!("`while_lt` with float literal lhs requires a float register rhs, got `{tok}`"),
                )),
                FirstCmpOp::BoolLit => Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    "`while_lt` requires numeric operands, not `bool`",
                )),
            },
        }
    }

    fn validate_scalar_literal_prefix(
        &self,
        tok: &str,
        expected: ScalarType,
    ) -> Result<(), MaskError> {
        if expected == ScalarType::Bool {
            if "true".starts_with(tok) || "false".starts_with(tok) {
                return Ok(());
            }
            return Err(self.err(
                MaskErrorKind::TypeMismatch,
                format!("expected `bool` operand (`true`/`false` or `%bool`), got `{tok}`"),
            ));
        }
        if expected.is_float() {
            if is_valid_float_lit_prefix(tok) {
                return Ok(());
            }
            return Err(self.err(
                MaskErrorKind::TypeMismatch,
                format!(
                    "expected `{}` float literal or register, got `{tok}`",
                    expected.name()
                ),
            ));
        }
        if expected.is_integer() {
            let allow_neg = expected.is_signed_int();
            let allow_u128 = expected == ScalarType::U128;
            if is_valid_int_lit_prefix(tok, allow_neg, allow_u128) {
                return Ok(());
            }
            return Err(self.err(
                MaskErrorKind::TypeMismatch,
                format!("invalid `{}` integer literal `{tok}`", expected.name()),
            ));
        }
        Err(self.err(
            MaskErrorKind::TypeMismatch,
            format!("unexpected literal `{tok}`"),
        ))
    }

    // -----------------------------------------------------------------------
    // Complete Token Validation (at whitespace, `//`, or `\n`)
    // -----------------------------------------------------------------------

    fn validate_complete_token(&self, tok: &str) -> Result<(), MaskError> {
        let toks = self.cursor.line_tokens.as_slice();
        match &self.phase {
            PhaseState::NeedHeader => {
                if !toks.is_empty() || tok != "!N2" {
                    return Err(self.err(
                        MaskErrorKind::SyntaxError,
                        format!("expected `!N2` header, got `{tok}`"),
                    ));
                }
                Ok(())
            }
            PhaseState::TopLevel => self.validate_top_level_complete(toks, tok),
            PhaseState::InSchema(sb) => self.validate_schema_body_complete(sb, toks, tok),
            PhaseState::InFunction(f) => self.validate_fn_token_complete(f, toks, tok),
        }
    }

    fn validate_top_level_complete(&self, toks: &[String], tok: &str) -> Result<(), MaskError> {
        if toks.is_empty() {
            if tok.starts_with('~') {
                parse_and_validate_reflex_cell(tok, &self.decls)
                    .map(|_| ())
                    .map_err(|(k, m)| self.err(k, m))
            } else if tok == "schema" || tok == "fn" {
                Ok(())
            } else {
                Err(self.err(
                    MaskErrorKind::SyntaxError,
                    format!(
                        "unexpected top-level token `{tok}` (expected `~...`, `schema`, or `fn`)"
                    ),
                ))
            }
        } else if toks[0] == "schema" {
            match toks.len() {
                1 => {
                    if parse_align_spec_str(tok).is_some() {
                        return Ok(());
                    }
                    self.validate_new_schema_name(tok)
                }
                2 => self.validate_new_schema_name(tok),
                _ => Err(self.err(
                    MaskErrorKind::SyntaxError,
                    "unexpected extra token in `schema` header",
                )),
            }
        } else if toks[0] == "fn" {
            if toks.len() == 1 {
                if tok.is_empty() || !is_valid_fn_name_prefix(tok) {
                    return Err(self.err(
                        MaskErrorKind::SyntaxError,
                        format!("invalid function identifier `{tok}`"),
                    ));
                }
                if self.decls.functions.contains_key(tok) {
                    return Err(self.err(
                        MaskErrorKind::SyntaxError,
                        format!("duplicate function definition `{tok}`"),
                    ));
                }
                return Ok(());
            }
            if let Some(arrow_pos) = toks.iter().position(|t| t == "->") {
                if toks.len() == arrow_pos + 1 {
                    if parse_type_for_slot(tok, &TypeSlot::RetType, &self.decls).is_some() {
                        return Ok(());
                    }
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("invalid function return type `{tok}`"),
                    ));
                }
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    "unexpected extra token after return type",
                ));
            }
            if tok == "->" {
                return Ok(());
            }
            let existing_param_regs = collect_header_param_regs(&toks[2..]);
            self.validate_fresh_typed_reg_complete(
                tok,
                &existing_param_regs,
                &TypeSlot::ParamType,
                "parameter",
            )
        } else {
            Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("unexpected token `{tok}`"),
            ))
        }
    }

    fn validate_new_schema_name(&self, name: &str) -> Result<(), MaskError> {
        if !is_valid_ident(name) || is_reserved_schema_name(name) {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("invalid schema identifier `{name}`"),
            ));
        }
        if self.decls.schemas.contains_key(name) {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("duplicate schema definition `{name}`"),
            ));
        }
        Ok(())
    }

    fn validate_schema_body_complete(
        &self,
        sb: &SchemaBuilder,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        if !toks.is_empty() {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                "schema line must contain a single `<field>:<ScalarType>` or `end`",
            ));
        }
        if tok == "end" {
            if sb.fields.is_empty() {
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    format!("schema `{}` must declare at least one field", sb.name),
                ));
            }
            return Ok(());
        }
        let Some((fname, ty_part)) = tok.split_once(':') else {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!(
                    "schema `{}` field `{tok}` must have form `<field>:<ScalarType>`",
                    sb.name
                ),
            ));
        };
        if !is_valid_ident(fname) {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("invalid field identifier `{fname}` in schema `{}`", sb.name),
            ));
        }
        if sb.fields.iter().any(|(n, _)| n == fname) {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("duplicate field `{fname}` in schema `{}`", sb.name),
            ));
        }
        if ScalarType::parse(ty_part).is_none() {
            return Err(self.err(
                MaskErrorKind::TypeMismatch,
                format!(
                    "unknown scalar field type `{ty_part}` in schema `{}.{fname}`",
                    sb.name
                ),
            ));
        }
        Ok(())
    }

    fn validate_fresh_typed_reg_complete(
        &self,
        tok: &str,
        forbidden_regs: &BTreeSet<u32>,
        ty_slot: &TypeSlot,
        ctx: &str,
    ) -> Result<(), MaskError> {
        let Some((reg_part, ty_part)) = tok.split_once(':') else {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("{ctx} `{tok}` must have form `%<id>:<type>`"),
            ));
        };
        let Some(reg) = parse_canonical_reg_id(reg_part) else {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("invalid register id `{reg_part}` in {ctx}"),
            ));
        };
        if forbidden_regs.contains(&reg) {
            return Err(self.err(
                MaskErrorKind::DuplicateSsaRegister,
                format!("SSA single-assignment violation: register `%{reg}` is already defined"),
            ));
        }
        if parse_type_for_slot(ty_part, ty_slot, &self.decls).is_none() {
            return Err(self.err(
                MaskErrorKind::TypeMismatch,
                format!("invalid type `{ty_part}` for `%{reg}` in {ctx}"),
            ));
        }
        Ok(())
    }

    fn validate_fresh_bare_reg_complete(
        &self,
        tok: &str,
        forbidden_regs: &BTreeSet<u32>,
        extra_forbidden: Option<u32>,
    ) -> Result<u32, MaskError> {
        let Some(reg) = parse_canonical_reg_id(tok) else {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("expected SSA register `%<id>`, got `{tok}`"),
            ));
        };
        if forbidden_regs.contains(&reg) || extra_forbidden == Some(reg) {
            return Err(self.err(
                MaskErrorKind::DuplicateSsaRegister,
                format!("SSA single-assignment violation: register `%{reg}` is already defined"),
            ));
        }
        Ok(reg)
    }

    fn validate_existing_reg_complete(
        &self,
        tok: &str,
        allowed: &[(u32, SysType)],
        mismatch_kind: MaskErrorKind,
        context: &str,
    ) -> Result<u32, MaskError> {
        let Some(reg) = parse_canonical_reg_id(tok) else {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("expected register `%<id>` for {context}, got `{tok}`"),
            ));
        };
        if allowed.iter().any(|(r, _)| *r == reg) {
            return Ok(reg);
        }
        Err(self.err(
            mismatch_kind,
            format!("register `%{reg}` is not legal for {context}"),
        ))
    }

    fn validate_fn_token_complete(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        if toks.is_empty() {
            if tok.starts_with('%') {
                return self.validate_fresh_typed_reg_complete(
                    tok,
                    &f.ever_defined_regs,
                    &TypeSlot::BindType,
                    "SSA binding",
                );
            }
            let legal_kws = self.legal_stmt_head_keywords(f);
            if legal_kws.iter().any(|kw| kw == tok) {
                return Ok(());
            }
            return Err(self.classify_rejected_stmt_head(f, tok));
        }

        let head = toks[0].as_str();
        if head.starts_with('%') {
            return self.validate_let_token_complete(f, toks, tok);
        }

        match head {
            "yield" => {
                let BlockKind::Reduce { acc_type, .. } = f.current_block().kind else {
                    return Err(self.err(
                        MaskErrorKind::ControlFlowError,
                        "`yield` outside `reduce_*`",
                    ));
                };
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(acc_type))
            }
            "requires" | "ensures" => {
                self.validate_contract_complete(f, head == "ensures", toks, tok)
            }
            "guard" => match toks.len() {
                1 => {
                    if tok == "<=" {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::SyntaxError,
                            format!("expected `<=` after `guard`, got `{tok}`"),
                        ))
                    }
                }
                2 | 3 => self.validate_operand_complete(
                    f,
                    tok,
                    &OperandExpect::Scalar(ScalarType::Usize),
                ),
                _ => Err(self.err(MaskErrorKind::ArityMismatch, "too many operands to `guard`")),
            },
            "guard_pow2" => {
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
            }
            "arena_alloc" => {
                let has_align = toks.len() >= 2 && parse_align_spec_str(&toks[1]).is_some();
                let target_idx = if has_align { 2 } else { 1 };
                if toks.len() == 1 && parse_align_spec_str(tok).is_some() {
                    return Ok(());
                }
                if toks.len() == target_idx {
                    return self.validate_fresh_typed_reg_complete(
                        tok,
                        &f.ever_defined_regs,
                        &TypeSlot::MutSlice(None),
                        "`arena_alloc` target",
                    );
                }
                if toks.len() == target_idx + 1 {
                    let arenas = f.usable_regs_matching(|_, info| info.ty == SysType::Arena);
                    return self
                        .validate_existing_reg_complete(
                            tok,
                            &arenas,
                            self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch),
                            "`arena_alloc` arena",
                        )
                        .map(|_| ());
                }
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
            }
            "own_alloc" => {
                let has_align = toks.len() >= 2 && parse_align_spec_str(&toks[1]).is_some();
                let target_idx = if has_align { 2 } else { 1 };
                if toks.len() == 1 && parse_align_spec_str(tok).is_some() {
                    return Ok(());
                }
                if toks.len() == target_idx {
                    return self.validate_fresh_typed_reg_complete(
                        tok,
                        &f.ever_defined_regs,
                        &TypeSlot::OwnSlice(None),
                        "`own_alloc` target",
                    );
                }
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
            }
            "own_ro" | "own_mut" => {
                let is_mut = head == "own_mut";
                match toks.len() {
                    1 => {
                        let elems: ScalarSet = f
                            .usable_live_owners(None, Some(is_mut))
                            .into_iter()
                            .filter_map(|(_, ty)| ty.own_elem())
                            .collect();
                        let slot = if is_mut {
                            TypeSlot::MutSlice(Some(elems))
                        } else {
                            TypeSlot::RoSlice(Some(elems))
                        };
                        self.validate_fresh_typed_reg_complete(
                            tok,
                            &f.ever_defined_regs,
                            &slot,
                            head,
                        )
                    }
                    2 => {
                        let (_, elem_ty) = parse_typed_slice_target(&toks[1], is_mut).unwrap();
                        let allowed = f.usable_live_owners(Some(elem_ty), Some(is_mut));
                        self.validate_existing_reg_complete(
                            tok,
                            &allowed,
                            self.classify_bad_owner_complete(f, tok),
                            head,
                        )
                        .map(|_| ())
                    }
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("too many operands to `{head}`"),
                    )),
                }
            }
            "own_move" => match toks.len() {
                1 => {
                    let elems: ScalarSet = f
                        .usable_live_owners(None, None)
                        .into_iter()
                        .filter_map(|(_, ty)| ty.own_elem())
                        .collect();
                    self.validate_fresh_typed_reg_complete(
                        tok,
                        &f.ever_defined_regs,
                        &TypeSlot::OwnSlice(Some(elems)),
                        "own_move",
                    )
                }
                2 => {
                    let (_, elem_ty) = parse_typed_own_target(&toks[1]).unwrap();
                    let allowed = f.usable_live_owners(Some(elem_ty), None);
                    self.validate_existing_reg_complete(
                        tok,
                        &allowed,
                        self.classify_bad_owner_complete(f, tok),
                        "own_move",
                    )
                    .map(|_| ())
                }
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    "too many operands to `own_move`",
                )),
            },
            "own_free" => {
                let allowed = f.usable_live_owners(None, None);
                self.validate_existing_reg_complete(
                    tok,
                    &allowed,
                    self.classify_bad_owner_complete(f, tok),
                    "own_free",
                )
                .map(|_| ())
            }
            "split_mut" => match toks.len() {
                1 => {
                    let allowed = f.usable_slice_regs(None, true);
                    self.validate_existing_reg_complete(
                        tok,
                        &allowed,
                        self.classify_bad_slice_complete(f, tok, true),
                        "`split_mut` source",
                    )
                    .map(|_| ())
                }
                2 => self.validate_operand_complete(
                    f,
                    tok,
                    &OperandExpect::Scalar(ScalarType::Usize),
                ),
                3 => {
                    if tok == "->" {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::SyntaxError,
                            format!("expected `->` in `split_mut`, got `{tok}`"),
                        ))
                    }
                }
                4 => self
                    .validate_fresh_bare_reg_complete(tok, &f.ever_defined_regs, None)
                    .map(|_| ()),
                5 => {
                    let left_reg = parse_canonical_reg_id(&toks[4]).unwrap();
                    self.validate_fresh_bare_reg_complete(tok, &f.ever_defined_regs, Some(left_reg))
                        .map(|_| ())
                }
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    "too many operands to `split_mut`",
                )),
            },
            "col_ro" | "col_mut" => {
                let is_mut = head == "col_mut";
                match toks.len() {
                    1 => {
                        let elems = self.eligible_soa_column_types(f, is_mut);
                        let slot = if is_mut {
                            TypeSlot::MutSlice(Some(elems))
                        } else {
                            TypeSlot::RoSlice(Some(elems))
                        };
                        if let Err(err) = self.validate_fresh_typed_reg_complete(
                            tok,
                            &f.ever_defined_regs,
                            &slot,
                            head,
                        ) {
                            if err.kind == MaskErrorKind::TypeMismatch {
                                let all_elems =
                                    self.all_soa_column_types_ignoring_borrows(f, is_mut);
                                let all_slot = if is_mut {
                                    TypeSlot::MutSlice(Some(all_elems))
                                } else {
                                    TypeSlot::RoSlice(Some(all_elems))
                                };
                                if self
                                    .validate_fresh_typed_reg_complete(
                                        tok,
                                        &f.ever_defined_regs,
                                        &all_slot,
                                        head,
                                    )
                                    .is_ok()
                                {
                                    return Err(self.err(
                                        MaskErrorKind::AliasViolation,
                                        format!(
                                            "matching SoA column(s) already borrowed in `{head}`"
                                        ),
                                    ));
                                }
                            }
                            return Err(err);
                        }
                        Ok(())
                    }
                    2 => {
                        let (_, elem_ty) = parse_typed_slice_target(&toks[1], is_mut).unwrap();
                        let tables = self.eligible_soa_tables_for_elem(f, elem_ty, is_mut);
                        self.validate_existing_reg_complete(
                            tok,
                            &tables,
                            self.classify_bad_soa_table_complete(f, tok, elem_ty, is_mut),
                            head,
                        )
                        .map(|_| ())
                    }
                    3 => {
                        let (_, elem_ty) = parse_typed_slice_target(&toks[1], is_mut).unwrap();
                        let tbl_reg = parse_canonical_reg_id(&toks[2]).unwrap();
                        let fields = self.eligible_soa_fields(f, tbl_reg, elem_ty, is_mut);
                        if fields.iter().any(|fld| fld == tok) {
                            Ok(())
                        } else {
                            let all_fields =
                                self.all_soa_fields_ignoring_borrows(f, tbl_reg, elem_ty, is_mut);
                            let kind = if all_fields.iter().any(|fld| fld == tok) {
                                MaskErrorKind::AliasViolation
                            } else {
                                MaskErrorKind::UnknownSchemaOrField
                            };
                            Err(self.err(
                                kind,
                                format!(
                                    "unknown or incompatible field `{tok}` on table `%{tbl_reg}`"
                                ),
                            ))
                        }
                    }
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("too many operands to `{head}`"),
                    )),
                }
            }
            "try_ret" => {
                let SysType::Res(_, fn_err_ty) = f.ret_type else {
                    return Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "`try_ret` requires function returning `res<_, E>`",
                    ));
                };
                match toks.len() {
                    1 => {
                        let ok_tys: ScalarSet = f
                            .registers
                            .values()
                            .filter_map(|info| match info.ty {
                                SysType::Res(ok_ty, err_ty) if err_ty == fn_err_ty => Some(ok_ty),
                                _ => None,
                            })
                            .collect();
                        self.validate_fresh_typed_reg_complete(
                            tok,
                            &f.ever_defined_regs,
                            &TypeSlot::ScalarSet(ok_tys),
                            "try_ret",
                        )
                    }
                    2 => {
                        let (_, dst_ty) = parse_typed_scalar_target(&toks[1]).unwrap();
                        let expected = SysType::Res(dst_ty, fn_err_ty);
                        let allowed = f.usable_value_regs(&expected);
                        self.validate_existing_reg_complete(
                            tok,
                            &allowed,
                            self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch),
                            "`try_ret` result",
                        )
                        .map(|_| ())
                    }
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "too many operands to `try_ret`",
                    )),
                }
            }
            "call" => self.validate_call_complete(f, &toks[1..], tok, &SysType::Void),
            "var" => match toks.len() {
                1 => {
                    self.validate_fresh_typed_reg_complete(
                        tok,
                        &f.ever_defined_regs,
                        &TypeSlot::ValueType,
                        "var",
                    )?;
                    // Dead-end check: Vec/Res `var` must have at least one reg of that type in scope
                    let (_, ty) = parse_typed_any_target(tok).unwrap();
                    if !matches!(ty, SysType::Scalar(_)) && f.usable_value_regs(&ty).is_empty() {
                        return Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            format!(
                                "cannot initialize `var` of non-scalar type `{}` without an in-scope register of that type",
                                ty.display_name()
                            ),
                        ));
                    }
                    Ok(())
                }
                2 => {
                    if tok == "=" {
                        Ok(())
                    } else {
                        Err(self.err(MaskErrorKind::SyntaxError, "expected `=` in `var`"))
                    }
                }
                3 => {
                    let (_, ty) = parse_typed_any_target(&toks[1]).unwrap();
                    self.validate_operand_complete(f, tok, &OperandExpect::Value(ty))
                }
                _ => Err(self.err(MaskErrorKind::ArityMismatch, "too many operands to `var`")),
            },
            "set" => match toks.len() {
                1 => {
                    let allowed = f.usable_regs_matching(|_, info| info.mutable);
                    self.validate_existing_reg_complete(
                        tok,
                        &allowed,
                        self.classify_bad_set_target_complete(f, tok),
                        "`set` mutable target",
                    )
                    .map(|_| ())
                }
                2 => {
                    if tok == "=" {
                        Ok(())
                    } else {
                        Err(self.err(MaskErrorKind::SyntaxError, "expected `=` in `set`"))
                    }
                }
                3 => {
                    let reg = parse_canonical_reg_id(&toks[1]).unwrap();
                    let ty = f.registers[&reg].ty.clone();
                    self.validate_operand_complete(f, tok, &OperandExpect::Value(ty))
                }
                _ => Err(self.err(MaskErrorKind::ArityMismatch, "too many operands to `set`")),
            },
            "st" => match toks.len() {
                1 => {
                    let allowed = f.usable_slice_regs(None, true);
                    self.validate_existing_reg_complete(
                        tok,
                        &allowed,
                        self.classify_bad_slice_complete(f, tok, true),
                        "`st` mutable slice",
                    )
                    .map(|_| ())
                }
                2 => self.validate_operand_complete(
                    f,
                    tok,
                    &OperandExpect::Scalar(ScalarType::Usize),
                ),
                3 => {
                    let slice_reg = parse_canonical_reg_id(&toks[1]).unwrap();
                    let elem_ty = f.registers[&slice_reg].ty.slice_elem().unwrap();
                    self.validate_operand_complete(f, tok, &OperandExpect::Scalar(elem_ty))
                }
                _ => Err(self.err(MaskErrorKind::ArityMismatch, "too many operands to `st`")),
            },
            "v_store" => match toks.len() {
                1 => {
                    let allowed = self.legal_vstore_slices(f);
                    self.validate_existing_reg_complete(
                        tok,
                        &allowed,
                        self.classify_bad_slice_complete(f, tok, true),
                        "`v_store` mutable slice",
                    )
                    .map(|_| ())
                }
                2 => self.validate_operand_complete(
                    f,
                    tok,
                    &OperandExpect::Scalar(ScalarType::Usize),
                ),
                3 => {
                    let slice_reg = parse_canonical_reg_id(&toks[1]).unwrap();
                    let elem_ty = f.registers[&slice_reg].ty.slice_elem().unwrap();
                    let allowed = f.usable_regs_matching(
                        |_, info| matches!(info.ty, SysType::Vec(e, _) if e == elem_ty),
                    );
                    self.validate_existing_reg_complete(
                        tok,
                        &allowed,
                        self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch),
                        "`v_store` SIMD vector",
                    )
                    .map(|_| ())
                }
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    "too many operands to `v_store`",
                )),
            },
            "prefetch" => match toks.len() {
                1 => {
                    let allowed = f.usable_slice_regs(None, false);
                    self.validate_existing_reg_complete(
                        tok,
                        &allowed,
                        self.classify_bad_slice_complete(f, tok, false),
                        "`prefetch` slice",
                    )
                    .map(|_| ())
                }
                2 => self.validate_operand_complete(
                    f,
                    tok,
                    &OperandExpect::Scalar(ScalarType::Usize),
                ),
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    "too many operands to `prefetch`",
                )),
            },
            "for_range" | "par_for" => match toks.len() {
                1 => self
                    .validate_fresh_bare_reg_complete(tok, &f.ever_defined_regs, None)
                    .map(|_| ()),
                2 | 3 => self.validate_operand_complete(
                    f,
                    tok,
                    &OperandExpect::Scalar(ScalarType::Usize),
                ),
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    format!("too many operands to `{head}`"),
                )),
            },
            "while_lt" => match toks.len() {
                1 => {
                    self.validate_operand_complete(f, tok, &OperandExpect::AnyNumericScalar)?;
                    // Check satisfiability of rhs for float / signed-wide int literal
                    let first = classify_first_cmp_op(f, tok);
                    if matches!(first, FirstCmpOp::FloatLit)
                        && !f
                            .registers
                            .values()
                            .any(|i| matches!(i.ty, SysType::Scalar(s) if s.is_float()))
                    {
                        return Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            "`while_lt` with float literal requires an in-scope float register",
                        ));
                    }
                    Ok(())
                }
                2 => {
                    let first = classify_first_cmp_op(f, &toks[1]);
                    self.validate_operand_complete(f, tok, &OperandExpect::WhileSecond(first))
                }
                _ => Err(self.err(
                    MaskErrorKind::ArityMismatch,
                    "too many operands to `while_lt`",
                )),
            },
            "if_cond" => {
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(ScalarType::Bool))
            }
            "ret" => match &f.ret_type {
                SysType::Void => Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    "`void` function cannot return a value",
                )),
                SysType::Scalar(s) => {
                    self.validate_operand_complete(f, tok, &OperandExpect::Scalar(*s))
                }
                SysType::Res(_, _) => self.validate_operand_complete(
                    f,
                    tok,
                    &OperandExpect::Value(f.ret_type.clone()),
                ),
                SysType::Own(elem) => {
                    let allowed = self.legal_ret_own_regs(f, *elem);
                    self.validate_existing_reg_complete(
                        tok,
                        &allowed,
                        self.classify_bad_owner_complete(f, tok),
                        "`ret` owned buffer",
                    )
                    .map(|_| ())
                }
                _ => Err(self.err(MaskErrorKind::TypeMismatch, "invalid return type")),
            },
            _ => Err(self.err(MaskErrorKind::SyntaxError, format!("unexpected `{tok}`"))),
        }
    }

    fn validate_contract_complete(
        &self,
        f: &FnState,
        is_ensures: bool,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        match toks.len() {
            1 => {
                if tok == "pow2" || CONTRACT_CMPS.contains(&tok) {
                    Ok(())
                } else {
                    Err(self.err(
                        MaskErrorKind::ContractError,
                        format!("invalid contract operator `{tok}`"),
                    ))
                }
            }
            2 => {
                let must_be_ret = is_ensures && toks[1] == "pow2";
                self.validate_contract_expr_complete(f, tok, is_ensures, must_be_ret)
            }
            3 => {
                let lhs_is_ret = toks[2] == "ret" || toks[2] == "len(ret)";
                let must_be_ret = is_ensures && !lhs_is_ret;
                self.validate_contract_expr_complete(f, tok, is_ensures, must_be_ret)
            }
            _ => Err(self.err(MaskErrorKind::ArityMismatch, "too many tokens in contract")),
        }
    }

    fn validate_contract_expr_complete(
        &self,
        f: &FnState,
        tok: &str,
        allow_ret: bool,
        must_be_ret: bool,
    ) -> Result<(), MaskError> {
        if tok == "ret" {
            if allow_ret && f.ret_type == SysType::Scalar(ScalarType::Usize) {
                return Ok(());
            }
            return Err(self.err(
                MaskErrorKind::ContractError,
                "`ret` in contract requires `ensures` on a `-> usize` function",
            ));
        }
        if tok == "len(ret)" {
            if allow_ret && matches!(f.ret_type, SysType::Own(_)) {
                return Ok(());
            }
            return Err(self.err(
                MaskErrorKind::ContractError,
                "`len(ret)` in contract requires `ensures` on a `-> own<T>` function",
            ));
        }
        if must_be_ret {
            return Err(self.err(
                MaskErrorKind::ContractError,
                "`ensures` clause must refer to `ret` or `len(ret)`",
            ));
        }
        if let Some(inner) = tok.strip_prefix("len(").and_then(|s| s.strip_suffix(')')) {
            let Some(reg) = parse_canonical_reg_id(inner) else {
                return Err(self.err(
                    MaskErrorKind::ContractError,
                    format!("invalid register in `{tok}`"),
                ));
            };
            if f.param_type(reg).is_some_and(SysType::has_len) {
                return Ok(());
            }
            return Err(self.err(
                MaskErrorKind::ContractError,
                format!("`{tok}` must reference a buffer/slice/table parameter"),
            ));
        }
        if tok.starts_with('%') {
            let Some(reg) = parse_canonical_reg_id(tok) else {
                return Err(self.err(
                    MaskErrorKind::ContractError,
                    format!("invalid parameter register `{tok}`"),
                ));
            };
            if f.param_type(reg) == Some(&SysType::Scalar(ScalarType::Usize)) {
                return Ok(());
            }
            return Err(self.err(
                MaskErrorKind::ContractError,
                format!("contract parameter `{tok}` must be a `:usize` formal parameter"),
            ));
        }
        if is_valid_u64_lit_complete(tok) {
            return Ok(());
        }
        Err(self.err(
            MaskErrorKind::ContractError,
            format!("invalid contract expression `{tok}`"),
        ))
    }

    fn validate_call_complete(
        &self,
        f: &FnState,
        after_call: &[String],
        tok: &str,
        expected_ret: &SysType,
    ) -> Result<(), MaskError> {
        if after_call.is_empty() {
            let callees = self.legal_callees(f, expected_ret);
            if callees.iter().any(|c| c == tok) {
                return Ok(());
            }
            let kind = if self.decls.functions.contains_key(tok) {
                MaskErrorKind::TypeMismatch
            } else {
                MaskErrorKind::UnknownFunction
            };
            return Err(self.err(
                kind,
                format!(
                    "function `{tok}` is undefined or does not return `{}`",
                    expected_ret.display_name()
                ),
            ));
        }
        let callee_name = after_call[0].as_str();
        let sig = &self.decls.functions[callee_name];
        let arg_idx = after_call.len() - 1;
        if arg_idx >= sig.params.len() {
            return Err(self.err(
                MaskErrorKind::ArityMismatch,
                format!(
                    "callee `{callee_name}` expects {} argument(s)",
                    sig.params.len()
                ),
            ));
        }
        let tracker = self.build_call_arg_tracker(f, sig, &after_call[1..]);
        let (_, param_ty) = &sig.params[arg_idx];
        match param_ty {
            SysType::Scalar(s) => {
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(*s))
            }
            SysType::Res(_, _) => {
                self.validate_operand_complete(f, tok, &OperandExpect::Value(param_ty.clone()))
            }
            SysType::RoSlice(_)
            | SysType::MutSlice(_)
            | SysType::Own(_)
            | SysType::SoaRo(_)
            | SysType::SoaMut(_)
            | SysType::Arena => {
                let allowed = self.legal_call_capability_regs(f, param_ty, &tracker);
                let bad_kind = self.classify_bad_call_cap_complete(f, param_ty, &tracker, tok);
                self.validate_existing_reg_complete(
                    tok,
                    &allowed,
                    bad_kind,
                    &format!("`call {callee_name}` argument"),
                )
                .map(|_| ())
            }
            SysType::Vec(_, _) | SysType::Void => {
                Err(self.err(MaskErrorKind::TypeMismatch, "invalid call parameter type"))
            }
        }
    }

    fn validate_let_token_complete(
        &self,
        f: &FnState,
        toks: &[String],
        tok: &str,
    ) -> Result<(), MaskError> {
        let (dst_reg, dst_ty) = parse_typed_any_target(&toks[0]).unwrap();
        if toks.len() == 1 {
            return if tok == "=" {
                Ok(())
            } else {
                Err(self.err(MaskErrorKind::SyntaxError, "expected `=` in SSA binding"))
            };
        }
        if toks.len() == 2 {
            let legal_ops = self.legal_rhs_opcodes(f, &dst_ty);
            if legal_ops.iter().any(|op| op == tok) {
                return Ok(());
            }
            return Err(self.classify_rejected_rhs_op(f, &dst_ty, tok));
        }

        let op = toks[2].as_str();
        let prev_args = &toks[3..];
        let arg_pos = prev_args.len();

        match op {
            "const" => self.validate_operand_complete(f, tok, &OperandExpect::Value(dst_ty)),
            "len" => {
                let allowed = f.usable_len_regs();
                self.validate_existing_reg_complete(
                    tok,
                    &allowed,
                    self.classify_bad_len_complete(f, tok),
                    "`len` buffer",
                )
                .map(|_| ())
            }
            "mul_checked" => {
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(ScalarType::Usize))
            }
            op if BIN_ARITH_OPS.contains(&op)
                || BIN_BITWISE_OPS.contains(&op)
                || BIN_INT_ONLY_OPS.contains(&op)
                || BIN_FLOAT_ONLY_OPS.contains(&op) =>
            {
                let SysType::Scalar(s) = dst_ty else {
                    unreachable!();
                };
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(s))
            }
            "fma" | "clamp" => {
                let SysType::Scalar(s) = dst_ty else {
                    unreachable!();
                };
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(s))
            }
            "sel" => match arg_pos {
                0 => {
                    self.validate_operand_complete(f, tok, &OperandExpect::Scalar(ScalarType::Bool))
                }
                1 | 2 => self.validate_operand_complete(f, tok, &OperandExpect::Value(dst_ty)),
                _ => Err(self.err(MaskErrorKind::ArityMismatch, "`sel` takes 3 operands")),
            },
            "not" | "neg" | "abs" | "sqrt" | "sin" | "cos" | "tanh" | "exp" | "floor" | "bswap"
            | "bitrev" => {
                let SysType::Scalar(s) = dst_ty else {
                    unreachable!();
                };
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(s))
            }
            "popcnt" => self.validate_operand_complete(f, tok, &OperandExpect::AnyIntScalar),
            "clz" | "ctz" => {
                let SysType::Scalar(s) = dst_ty else {
                    unreachable!();
                };
                self.validate_operand_complete(f, tok, &OperandExpect::IntScalarForTarget(s))
            }
            op if CMP_OPS.contains(&op) => match arg_pos {
                0 => {
                    self.validate_operand_complete(f, tok, &OperandExpect::AnyScalar)?;
                    let first = classify_first_cmp_op(f, tok);
                    if matches!(first, FirstCmpOp::FloatLit)
                        && !f
                            .registers
                            .values()
                            .any(|i| matches!(i.ty, SysType::Scalar(s) if s.is_float()))
                    {
                        return Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            "comparison with float literal requires an in-scope float register",
                        ));
                    }
                    Ok(())
                }
                1 => {
                    let first = classify_first_cmp_op(f, &prev_args[0]);
                    self.validate_operand_complete(f, tok, &OperandExpect::CmpSecond(first))
                }
                _ => Err(self.err(MaskErrorKind::ArityMismatch, "too many operands to cmp")),
            },
            "cast" => {
                let SysType::Scalar(dst_s) = dst_ty else {
                    unreachable!();
                };
                match arg_pos {
                    0 => {
                        if tok == dst_s.name() {
                            Ok(())
                        } else {
                            Err(self.err(
                                MaskErrorKind::TypeMismatch,
                                format!(
                                    "`cast {tok}` mismatches destination type `{}`",
                                    dst_s.name()
                                ),
                            ))
                        }
                    }
                    1 => self.validate_operand_complete(f, tok, &OperandExpect::AnyScalar),
                    _ => Err(self.err(MaskErrorKind::ArityMismatch, "too many operands to `cast`")),
                }
            }
            "ld" => {
                let SysType::Scalar(dst_s) = dst_ty else {
                    unreachable!();
                };
                match arg_pos {
                    0 => {
                        let allowed = f.usable_slice_regs(Some(dst_s), false);
                        self.validate_existing_reg_complete(
                            tok,
                            &allowed,
                            self.classify_bad_slice_complete(f, tok, false),
                            "`ld` slice",
                        )
                        .map(|_| ())
                    }
                    1 => self.validate_operand_complete(
                        f,
                        tok,
                        &OperandExpect::Scalar(ScalarType::Usize),
                    ),
                    _ => Err(self.err(MaskErrorKind::ArityMismatch, "too many operands to `ld`")),
                }
            }
            "q8_ld" => match arg_pos {
                0 => {
                    let Some(id_s) = tok.strip_prefix('~') else {
                        return Err(self.err(
                            MaskErrorKind::UnknownCell,
                            format!("`q8_ld` expects `~<cell_id>`, got `{tok}`"),
                        ));
                    };
                    let Ok(id) = id_s.parse::<u16>() else {
                        return Err(self.err(
                            MaskErrorKind::UnknownCell,
                            format!("invalid cell id `{tok}`"),
                        ));
                    };
                    if self.decls.cells.contains_key(&id) {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::UnknownCell,
                            format!("undefined reflex cell `~{id}`"),
                        ))
                    }
                }
                1 | 2 => self.validate_operand_complete(
                    f,
                    tok,
                    &OperandExpect::Scalar(ScalarType::Usize),
                ),
                _ => Err(self.err(MaskErrorKind::ArityMismatch, "too many operands to `q8_ld`")),
            },
            "v_splat" => {
                let (elem, lanes) = dst_ty.vec_spec().unwrap();
                match arg_pos {
                    0 => {
                        if tok == elem.name() {
                            Ok(())
                        } else {
                            Err(self.err(
                                MaskErrorKind::TypeMismatch,
                                format!("`v_splat` element `{tok}` != `{}`", elem.name()),
                            ))
                        }
                    }
                    1 => {
                        if tok == lanes.to_string() {
                            Ok(())
                        } else {
                            Err(self.err(
                                MaskErrorKind::TypeMismatch,
                                format!("`v_splat` lanes `{tok}` != `{lanes}`"),
                            ))
                        }
                    }
                    2 => self.validate_operand_complete(f, tok, &OperandExpect::Scalar(elem)),
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "too many operands to `v_splat`",
                    )),
                }
            }
            "v_load" => {
                let (elem, _) = dst_ty.vec_spec().unwrap();
                match arg_pos {
                    0 => {
                        let allowed = f.usable_slice_regs(Some(elem), false);
                        self.validate_existing_reg_complete(
                            tok,
                            &allowed,
                            self.classify_bad_slice_complete(f, tok, false),
                            "`v_load` slice",
                        )
                        .map(|_| ())
                    }
                    1 => self.validate_operand_complete(
                        f,
                        tok,
                        &OperandExpect::Scalar(ScalarType::Usize),
                    ),
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "too many operands to `v_load`",
                    )),
                }
            }
            op if SIMD_BIN_ARITH_OPS.contains(&op) || SIMD_BIN_BIT_OPS.contains(&op) => {
                self.validate_operand_complete(f, tok, &OperandExpect::Value(dst_ty))
            }
            "v_fma" => self.validate_operand_complete(f, tok, &OperandExpect::Value(dst_ty)),
            op if SIMD_CMP_OPS.contains(&op) => {
                let (mask_elem, lanes) = dst_ty.vec_spec().unwrap();
                match arg_pos {
                    0 => {
                        let allowed = f.usable_regs_matching(|_, info| {
                            matches!(
                                info.ty,
                                SysType::Vec(e, l) if l == lanes && e.simd_mask_elem() == Some(mask_elem)
                            )
                        });
                        self.validate_existing_reg_complete(
                            tok,
                            &allowed,
                            self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch),
                            &format!("`{op}` lhs vector"),
                        )
                        .map(|_| ())
                    }
                    1 => {
                        let lhs_reg = parse_canonical_reg_id(&prev_args[0]).unwrap();
                        let lhs_ty = f.registers[&lhs_reg].ty.clone();
                        self.validate_operand_complete(f, tok, &OperandExpect::Value(lhs_ty))
                    }
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "too many operands to `v_cmp_*`",
                    )),
                }
            }
            "v_select" => {
                let (elem, lanes) = dst_ty.vec_spec().unwrap();
                let mask_elem = elem.simd_mask_elem().unwrap();
                match arg_pos {
                    0 => self.validate_operand_complete(
                        f,
                        tok,
                        &OperandExpect::Value(SysType::Vec(mask_elem, lanes)),
                    ),
                    1 | 2 => self.validate_operand_complete(f, tok, &OperandExpect::Value(dst_ty)),
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "too many operands to `v_select`",
                    )),
                }
            }
            op if SIMD_RED_OPS.contains(&op) => {
                let SysType::Scalar(elem) = dst_ty else {
                    unreachable!();
                };
                let allowed = f.usable_regs_matching(
                    |_, info| matches!(info.ty, SysType::Vec(e, _) if e == elem),
                );
                self.validate_existing_reg_complete(
                    tok,
                    &allowed,
                    self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch),
                    &format!("`{op}` vector"),
                )
                .map(|_| ())
            }
            "v_extract" => {
                let SysType::Scalar(elem) = dst_ty else {
                    unreachable!();
                };
                match arg_pos {
                    0 => {
                        let allowed = f.usable_regs_matching(
                            |_, info| matches!(info.ty, SysType::Vec(e, _) if e == elem),
                        );
                        self.validate_existing_reg_complete(
                            tok,
                            &allowed,
                            self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch),
                            "`v_extract` vector",
                        )
                        .map(|_| ())
                    }
                    1 => {
                        let vec_reg = parse_canonical_reg_id(&prev_args[0]).unwrap();
                        let (_, lanes) = f.registers[&vec_reg].ty.vec_spec().unwrap();
                        let Ok(lane) = tok.parse::<u16>() else {
                            return Err(self.err(
                                MaskErrorKind::SyntaxError,
                                format!("invalid `v_extract` lane `{tok}`"),
                            ));
                        };
                        if lane < lanes {
                            Ok(())
                        } else {
                            Err(self.err(
                                MaskErrorKind::TypeMismatch,
                                format!("`v_extract` lane {lane} >= {lanes}"),
                            ))
                        }
                    }
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "too many operands to `v_extract`",
                    )),
                }
            }
            "v_shuffle" => {
                let (_, dst_lanes) = dst_ty.vec_spec().unwrap();
                match arg_pos {
                    0 | 1 => self.validate_operand_complete(f, tok, &OperandExpect::Value(dst_ty)),
                    _ => {
                        let mut raw_mask = prev_args[2..].join("");
                        raw_mask.push_str(tok);
                        validate_vshuffle_mask_prefix(&raw_mask, dst_lanes)
                            .map_err(|(k, m)| self.err(k, m))
                    }
                }
            }
            "ok" => {
                let SysType::Res(ok_ty, _) = dst_ty else {
                    unreachable!();
                };
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(ok_ty))
            }
            "err" => {
                let SysType::Res(_, err_ty) = dst_ty else {
                    unreachable!();
                };
                self.validate_operand_complete(f, tok, &OperandExpect::Scalar(err_ty))
            }
            "is_ok" => {
                let allowed =
                    f.usable_regs_matching(|_, info| matches!(info.ty, SysType::Res(_, _)));
                self.validate_existing_reg_complete(
                    tok,
                    &allowed,
                    self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch),
                    "`is_ok` result",
                )
                .map(|_| ())
            }
            "unwrap_ok" => {
                let SysType::Scalar(t) = dst_ty else {
                    unreachable!();
                };
                let allowed = f.usable_regs_matching(
                    |_, info| matches!(info.ty, SysType::Res(ok_ty, _) if ok_ty == t),
                );
                self.validate_existing_reg_complete(
                    tok,
                    &allowed,
                    self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch),
                    "`unwrap_ok` result",
                )
                .map(|_| ())
            }
            "unwrap_err" => {
                let SysType::Scalar(t) = dst_ty else {
                    unreachable!();
                };
                let allowed = f.usable_regs_matching(
                    |_, info| matches!(info.ty, SysType::Res(_, err_ty) if err_ty == t),
                );
                self.validate_existing_reg_complete(
                    tok,
                    &allowed,
                    self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch),
                    "`unwrap_err` result",
                )
                .map(|_| ())
            }
            "call" => self.validate_call_complete(f, prev_args, tok, &dst_ty),
            "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor" => {
                let SysType::Scalar(acc_s) = dst_ty else {
                    unreachable!();
                };
                match arg_pos {
                    0 => self.validate_operand_complete(f, tok, &OperandExpect::Scalar(acc_s)),
                    1 => self.validate_operand_complete(
                        f,
                        tok,
                        &OperandExpect::Scalar(ScalarType::Usize),
                    ),
                    2 => self
                        .validate_fresh_bare_reg_complete(tok, &f.ever_defined_regs, Some(dst_reg))
                        .map(|_| ()),
                    _ => Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("too many operands to `{op}`"),
                    )),
                }
            }
            other => Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("unknown opcode `{other}`"),
            )),
        }
    }

    fn validate_operand_complete(
        &self,
        f: &FnState,
        tok: &str,
        expect: &OperandExpect,
    ) -> Result<(), MaskError> {
        if tok.starts_with('%') {
            let allowed = self.legal_operand_registers(f, expect);
            let bad = self.classify_bad_reg_complete(f, tok, MaskErrorKind::TypeMismatch);
            return self
                .validate_existing_reg_complete(tok, &allowed, bad, "operand")
                .map(|_| ());
        }
        let Some(op) = parse_operand_token(tok) else {
            return Err(self.err(
                MaskErrorKind::SyntaxError,
                format!("invalid operand `{tok}`"),
            ));
        };
        let check_scalar = |op: &Operand, s: ScalarType| -> Result<(), MaskError> {
            match op {
                Operand::BoolLit(_) => {
                    if s == ScalarType::Bool {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            format!("boolean literal `{tok}` cannot be used as `{}`", s.name()),
                        ))
                    }
                }
                Operand::IntLit(v) => {
                    if !s.is_integer() {
                        return Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            format!("integer literal `{tok}` cannot be used as `{}`", s.name()),
                        ));
                    }
                    if s.is_unsigned() && *v < 0 {
                        return Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            format!("negative literal `{tok}` invalid for `{}`", s.name()),
                        ));
                    }
                    if s == ScalarType::Usize && *v > i128::from(u64::MAX) {
                        return Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            format!("literal `{tok}` exceeds `usize` range"),
                        ));
                    }
                    Ok(())
                }
                Operand::UIntLit(_) => {
                    if s == ScalarType::U128 {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            format!("u128 literal `{tok}` exceeds range of `{}`", s.name()),
                        ))
                    }
                }
                Operand::FloatLit(_) => {
                    if s.is_float() {
                        Ok(())
                    } else {
                        Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            format!("float literal `{tok}` cannot be used as `{}`", s.name()),
                        ))
                    }
                }
                Operand::Reg(_) => unreachable!(),
            }
        };

        match expect {
            OperandExpect::Scalar(s) | OperandExpect::Value(SysType::Scalar(s)) => {
                check_scalar(&op, *s)
            }
            OperandExpect::Value(other) => Err(self.err(
                MaskErrorKind::TypeMismatch,
                format!(
                    "expected `{}` register operand, got literal `{tok}`",
                    other.display_name()
                ),
            )),
            OperandExpect::AnyScalar => Ok(()),
            OperandExpect::AnyNumericScalar => {
                if matches!(op, Operand::BoolLit(_)) {
                    Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        "expected numeric operand, got boolean literal",
                    ))
                } else {
                    Ok(())
                }
            }
            OperandExpect::AnyIntScalar => {
                if matches!(op, Operand::IntLit(_) | Operand::UIntLit(_)) {
                    Ok(())
                } else {
                    Err(self.err(
                        MaskErrorKind::TypeMismatch,
                        format!("expected integer operand, got `{tok}`"),
                    ))
                }
            }
            OperandExpect::IntScalarForTarget(t) => check_scalar(&op, *t),
            OperandExpect::CmpSecond(first) => match first {
                FirstCmpOp::Reg(s) => check_scalar(&op, *s),
                FirstCmpOp::BoolLit => check_scalar(&op, ScalarType::Bool),
                FirstCmpOp::UIntLit => check_scalar(&op, ScalarType::U128),
                FirstCmpOp::IntLit(_) => check_scalar(&op, ScalarType::I64),
                FirstCmpOp::FloatLit => Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    "float literal comparison requires a float register rhs",
                )),
            },
            OperandExpect::WhileSecond(first) => match first {
                FirstCmpOp::Reg(s) => check_scalar(&op, *s),
                FirstCmpOp::UIntLit => check_scalar(&op, ScalarType::U128),
                FirstCmpOp::IntLit(v) => {
                    if *v < 0 || *v > i128::from(u64::MAX) {
                        return Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            "`while_lt` signed/wide int literal requires register rhs",
                        ));
                    }
                    check_scalar(&op, ScalarType::Usize)
                }
                FirstCmpOp::FloatLit => Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    "`while_lt` float literal requires float register rhs",
                )),
                FirstCmpOp::BoolLit => Err(self.err(
                    MaskErrorKind::TypeMismatch,
                    "`while_lt` requires numeric operands",
                )),
            },
        }
    }

    // -----------------------------------------------------------------------
    // Line Completeness Check & Semantic Commit
    // -----------------------------------------------------------------------

    fn validate_line_ready_to_end(&self) -> Result<(), MaskError> {
        let toks = self.cursor.line_tokens.as_slice();
        if toks.is_empty() {
            return Ok(());
        }
        match &self.phase {
            PhaseState::NeedHeader => {
                if toks.len() == 1 && toks[0] == "!N2" {
                    Ok(())
                } else {
                    Err(self.err(MaskErrorKind::SyntaxError, "incomplete `!N2` header"))
                }
            }
            PhaseState::TopLevel => {
                let head = toks[0].as_str();
                if head.starts_with('~') {
                    return Ok(());
                }
                if head == "schema" {
                    let ok = (toks.len() == 2 && parse_align_spec_str(&toks[1]).is_none())
                        || (toks.len() == 3 && parse_align_spec_str(&toks[1]).is_some());
                    if ok {
                        return Ok(());
                    }
                    return Err(self.err(
                        MaskErrorKind::SyntaxError,
                        "incomplete `schema [align(N)] <Name>` declaration",
                    ));
                }
                if head == "fn" {
                    if let Some(arrow) = toks.iter().position(|t| t == "->") {
                        if toks.len() == arrow + 2 {
                            return Ok(());
                        }
                    }
                    return Err(self.err(
                        MaskErrorKind::SyntaxError,
                        "incomplete `fn <name> [params...] -> <ret_type>` header",
                    ));
                }
                Err(self.err(MaskErrorKind::SyntaxError, "invalid top-level line"))
            }
            PhaseState::InSchema(_) => {
                if toks.len() == 1 {
                    Ok(())
                } else {
                    Err(self.err(MaskErrorKind::SyntaxError, "incomplete schema field line"))
                }
            }
            PhaseState::InFunction(f) => self.validate_fn_line_complete(f, toks),
        }
    }

    fn validate_fn_line_complete(&self, f: &FnState, toks: &[String]) -> Result<(), MaskError> {
        let head = toks[0].as_str();
        if head.starts_with('%') {
            if toks.len() < 3 {
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    "incomplete SSA binding (expected `%r:ty = <op> ...`)",
                ));
            }
            let (_, dst_ty) = parse_typed_any_target(head).unwrap();
            let op = toks[2].as_str();
            let arg_count = toks.len() - 3;
            match op {
                "const" | "len" | "not" | "neg" | "abs" | "sqrt" | "sin" | "cos" | "tanh"
                | "exp" | "floor" | "popcnt" | "clz" | "ctz" | "bswap" | "bitrev" | "ok"
                | "err" | "is_ok" | "unwrap_ok" | "unwrap_err" | "v_hadd" | "v_hmax" | "v_hmin" => {
                    if arg_count != 1 {
                        return Err(self.err(
                            MaskErrorKind::ArityMismatch,
                            format!("`{op}` expects 1 operand, got {arg_count}"),
                        ));
                    }
                }
                "mul_checked" | "cast" | "ld" | "v_load" | "v_extract" | "add" | "sub" | "mul"
                | "div" | "rem" | "min" | "max" | "and" | "or" | "xor" | "shl" | "shr"
                | "atan2" | "rotl" | "rotr" | "add_sat" | "sub_sat" | "mul_hi" | "eq" | "ne"
                | "lt" | "le" | "gt" | "ge" | "v_add" | "v_sub" | "v_mul" | "v_div" | "v_min"
                | "v_max" | "v_and" | "v_or" | "v_xor" | "v_cmp_lt" | "v_cmp_le" | "v_cmp_eq"
                | "v_cmp_gt" => {
                    if arg_count != 2 {
                        return Err(self.err(
                            MaskErrorKind::ArityMismatch,
                            format!("`{op}` expects 2 operands, got {arg_count}"),
                        ));
                    }
                }
                "fma" | "clamp" | "sel" | "q8_ld" | "v_splat" | "v_fma" | "v_select"
                | "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor" => {
                    if arg_count != 3 {
                        return Err(self.err(
                            MaskErrorKind::ArityMismatch,
                            format!("`{op}` expects 3 operands, got {arg_count}"),
                        ));
                    }
                }
                "v_shuffle" => {
                    if arg_count < 3 {
                        return Err(self.err(
                            MaskErrorKind::ArityMismatch,
                            "`v_shuffle` expects `%a %b <i0,i1,...>`",
                        ));
                    }
                    let (_, dst_lanes) = dst_ty.vec_spec().unwrap();
                    let raw_mask = toks[5..].join("");
                    validate_vshuffle_mask_complete(&raw_mask, dst_lanes)
                        .map_err(|(k, m)| self.err(k, m))?;
                }
                "call" => {
                    if arg_count < 1 {
                        return Err(self.err(
                            MaskErrorKind::ArityMismatch,
                            "`call` requires callee function name",
                        ));
                    }
                    let callee = toks[3].as_str();
                    let sig = &self.decls.functions[callee];
                    if arg_count - 1 != sig.params.len() {
                        return Err(self.err(
                            MaskErrorKind::ArityMismatch,
                            format!(
                                "`call {callee}` expects {} argument(s), got {}",
                                sig.params.len(),
                                arg_count - 1
                            ),
                        ));
                    }
                }
                _ => {
                    return Err(
                        self.err(MaskErrorKind::SyntaxError, format!("unknown opcode `{op}`"))
                    );
                }
            }
            return Ok(());
        }

        match head {
            "end" | "else_br" | "break_loop" | "continue_loop" => {
                if toks.len() != 1 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{head}` takes no operands"),
                    ));
                }
            }
            "yield" | "guard_pow2" | "own_free" | "if_cond" => {
                if toks.len() != 2 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("`{head}` expects 1 operand"),
                    ));
                }
            }
            "requires" | "ensures" => {
                let expected_len = if toks.get(1).map(String::as_str) == Some("pow2") {
                    3
                } else {
                    4
                };
                if toks.len() != expected_len {
                    return Err(self.err(
                        MaskErrorKind::ContractError,
                        format!("incomplete `{head}` contract clause"),
                    ));
                }
            }
            "guard" | "col_ro" | "col_mut" | "var" | "set" | "st" | "v_store" | "for_range"
            | "par_for" => {
                if toks.len() != 4 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("incomplete `{head}` statement"),
                    ));
                }
            }
            "own_ro" | "own_mut" | "own_move" | "try_ret" | "prefetch" | "while_lt" => {
                if toks.len() != 3 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!("incomplete `{head}` statement"),
                    ));
                }
            }
            "arena_alloc" => {
                let has_align = toks
                    .get(1)
                    .is_some_and(|t| parse_align_spec_str(t).is_some());
                let expected_len = if has_align { 5 } else { 4 };
                if toks.len() != expected_len {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "incomplete `arena_alloc` statement",
                    ));
                }
            }
            "own_alloc" => {
                let has_align = toks
                    .get(1)
                    .is_some_and(|t| parse_align_spec_str(t).is_some());
                let expected_len = if has_align { 4 } else { 3 };
                if toks.len() != expected_len {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "incomplete `own_alloc` statement",
                    ));
                }
            }
            "split_mut" => {
                if toks.len() != 6 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "incomplete `split_mut` statement",
                    ));
                }
            }
            "call" => {
                if toks.len() < 2 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        "`call` requires callee function name",
                    ));
                }
                let callee = toks[1].as_str();
                let sig = &self.decls.functions[callee];
                if toks.len() - 2 != sig.params.len() {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!(
                            "`call {callee}` expects {} argument(s), got {}",
                            sig.params.len(),
                            toks.len() - 2
                        ),
                    ));
                }
            }
            "ret" => {
                if matches!(f.ret_type, SysType::Void) {
                    if toks.len() != 1 {
                        return Err(self.err(
                            MaskErrorKind::TypeMismatch,
                            "`void` function cannot return a value",
                        ));
                    }
                } else if toks.len() != 2 {
                    return Err(self.err(
                        MaskErrorKind::ArityMismatch,
                        format!(
                            "`ret` in function returning `{}` requires 1 operand",
                            f.ret_type.display_name()
                        ),
                    ));
                }
            }
            _ => {
                return Err(self.err(
                    MaskErrorKind::SyntaxError,
                    format!("unrecognized statement `{head}`"),
                ));
            }
        }
        Ok(())
    }

    fn commit_line(&mut self, toks: &[String]) -> Result<(), MaskError> {
        // Validate completeness first (on `&self`)
        {
            let mut tmp_cursor = self.cursor.clone();
            tmp_cursor.line_tokens = toks.to_vec();
            let check = MaskEngine {
                decls: Arc::clone(&self.decls),
                phase: self.phase.clone(),
                cursor: tmp_cursor,
            };
            check.validate_line_ready_to_end()?;
        }

        match &mut self.phase {
            PhaseState::NeedHeader => {
                self.phase = PhaseState::TopLevel;
                Ok(())
            }
            PhaseState::TopLevel => {
                let head = toks[0].as_str();
                if head.starts_with('~') {
                    let sig = parse_and_validate_reflex_cell(head, &self.decls)
                        .map_err(|(k, m)| self.err(k, m))?;
                    Arc::make_mut(&mut self.decls).cells.insert(sig.id, sig);
                    return Ok(());
                }
                if head == "schema" {
                    let (align, name) = if toks.len() == 3 {
                        (parse_align_spec_str(&toks[1]), toks[2].clone())
                    } else {
                        (None, toks[1].clone())
                    };
                    self.phase = PhaseState::InSchema(SchemaBuilder {
                        name,
                        align,
                        fields: Vec::new(),
                    });
                    return Ok(());
                }
                if head == "fn" {
                    let name = toks[1].clone();
                    let arrow = toks.iter().position(|t| t == "->").unwrap();
                    let mut params = Vec::new();
                    for p_tok in &toks[2..arrow] {
                        let (r, ty) = parse_typed_any_target(p_tok).unwrap();
                        params.push((r, ty));
                    }
                    let ret_type = SysType::parse(&toks[arrow + 1]).unwrap();
                    Arc::make_mut(&mut self.decls).functions.insert(
                        name.clone(),
                        FnSigInfo {
                            name: name.clone(),
                            params: params.clone(),
                            ret_type: ret_type.clone(),
                        },
                    );
                    self.phase =
                        PhaseState::InFunction(Box::new(FnState::new(name, params, ret_type)));
                    return Ok(());
                }
                unreachable!()
            }
            PhaseState::InSchema(_) => {
                if toks[0] == "end" {
                    let PhaseState::InSchema(sb) =
                        std::mem::replace(&mut self.phase, PhaseState::TopLevel)
                    else {
                        unreachable!();
                    };
                    let info = SchemaInfo {
                        name: sb.name.clone(),
                        align: sb.align,
                        fields: sb.fields,
                    };
                    Arc::make_mut(&mut self.decls).schemas.insert(sb.name, info);
                    return Ok(());
                }
                let (fname, ty_part) = toks[0].split_once(':').unwrap();
                let ty = ScalarType::parse(ty_part).unwrap();
                if let PhaseState::InSchema(sb) = &mut self.phase {
                    sb.fields.push((fname.to_string(), ty));
                }
                Ok(())
            }
            PhaseState::InFunction(_) => self.commit_fn_line(toks),
        }
    }

    fn commit_fn_line(&mut self, toks: &[String]) -> Result<(), MaskError> {
        let decls = Arc::clone(&self.decls);
        let line_no = self.cursor.line_no;
        let col_no = self.cursor.col_no;
        let mk_err = |kind, msg: String| MaskError {
            kind,
            line: line_no,
            col: col_no,
            message: msg,
        };

        let mut close_function = false;

        if let PhaseState::InFunction(f) = &mut self.phase {
            let head = toks[0].as_str();

            if head != "requires" && head != "ensures" {
                f.in_header_contracts = false;
            }

            if head.starts_with('%') {
                let (dst_reg, dst_ty) = parse_typed_any_target(head).unwrap();
                let op = toks[2].as_str();
                match op {
                    "ld" | "v_load" => {
                        let sreg = parse_canonical_reg_id(&toks[3]).unwrap();
                        f.mark_slice_used(sreg);
                    }
                    "len" => {
                        let sreg = parse_canonical_reg_id(&toks[3]).unwrap();
                        f.mark_slice_used(sreg);
                    }
                    "call" => {
                        let callee = toks[3].as_str();
                        let sig = &decls.functions[callee];
                        apply_call_effects(f, sig, &toks[4..]);
                        if matches!(dst_ty, SysType::Own(_)) {
                            f.live_owners.insert(dst_reg);
                        }
                    }
                    "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor" => {
                        let SysType::Scalar(acc_type) = dst_ty else {
                            unreachable!();
                        };
                        let idx_reg = parse_canonical_reg_id(&toks[5]).unwrap();
                        // Reserve dst_reg against reuse inside the reduce body, without putting it
                        // in `registers` until `yield` closes the reduction!
                        f.ever_defined_regs.insert(dst_reg);
                        let saved_loop_depth = f.loop_depth;
                        let saved_consumed_slices = f.consumed_slices.clone();
                        let saved_col_ro = f.soa_col_ro_borrows.clone();
                        let saved_col_mut = f.soa_col_mut_borrows.clone();
                        f.blocks.push(BlockFrame {
                            kind: BlockKind::Reduce {
                                dst_reg,
                                acc_type,
                                saved_loop_depth,
                                saved_consumed_slices,
                                saved_col_ro,
                                saved_col_mut,
                            },
                            flow: FlowState::default(),
                        });
                        f.reduce_depth += 1;
                        f.loop_depth = 0;
                        let depth = f.scope_depth();
                        f.registers.insert(
                            idx_reg,
                            RegInfo {
                                ty: SysType::Scalar(ScalarType::Usize),
                                mutable: false,
                                moved_or_freed: false,
                                scope_depth: depth,
                            },
                        );
                        f.ever_defined_regs.insert(idx_reg);
                        return Ok(());
                    }
                    _ => {}
                }
                let depth = f.scope_depth();
                f.registers.insert(
                    dst_reg,
                    RegInfo {
                        ty: dst_ty,
                        mutable: false,
                        moved_or_freed: false,
                        scope_depth: depth,
                    },
                );
                f.ever_defined_regs.insert(dst_reg);
                return Ok(());
            }

            match head {
                "requires" | "ensures" | "guard" | "guard_pow2" | "set" => {}
                "st" | "v_store" | "prefetch" => {
                    let sreg = parse_canonical_reg_id(&toks[1]).unwrap();
                    f.mark_slice_used(sreg);
                }
                "arena_alloc" => {
                    let has_align = parse_align_spec_str(&toks[1]).is_some();
                    let target_tok = if has_align { &toks[2] } else { &toks[1] };
                    let (dst_reg, elem_ty) = parse_typed_slice_target(target_tok, true).unwrap();
                    let depth = f.scope_depth();
                    f.registers.insert(
                        dst_reg,
                        RegInfo {
                            ty: SysType::MutSlice(elem_ty),
                            mutable: false,
                            moved_or_freed: false,
                            scope_depth: depth,
                        },
                    );
                    f.ever_defined_regs.insert(dst_reg);
                }
                "own_alloc" => {
                    let has_align = parse_align_spec_str(&toks[1]).is_some();
                    let target_tok = if has_align { &toks[2] } else { &toks[1] };
                    let (dst_reg, elem_ty) = parse_typed_own_target(target_tok).unwrap();
                    let depth = f.scope_depth();
                    f.registers.insert(
                        dst_reg,
                        RegInfo {
                            ty: SysType::Own(elem_ty),
                            mutable: false,
                            moved_or_freed: false,
                            scope_depth: depth,
                        },
                    );
                    f.ever_defined_regs.insert(dst_reg);
                    f.live_owners.insert(dst_reg);
                }
                "own_ro" | "own_mut" => {
                    let is_mut = head == "own_mut";
                    let (dst_reg, elem_ty) = parse_typed_slice_target(&toks[1], is_mut).unwrap();
                    let owner_reg = parse_canonical_reg_id(&toks[2]).unwrap();
                    f.revoke_owner_borrows(owner_reg, !is_mut);
                    let depth = f.scope_depth();
                    let ty = if is_mut {
                        SysType::MutSlice(elem_ty)
                    } else {
                        SysType::RoSlice(elem_ty)
                    };
                    f.registers.insert(
                        dst_reg,
                        RegInfo {
                            ty,
                            mutable: false,
                            moved_or_freed: false,
                            scope_depth: depth,
                        },
                    );
                    f.ever_defined_regs.insert(dst_reg);
                    f.slice_owner.insert(dst_reg, owner_reg);
                    f.borrow_root.insert(dst_reg, dst_reg);
                    f.own_borrows.push(OwnBorrowEntry {
                        slice_reg: dst_reg,
                        owner_reg,
                        is_mut,
                        used_at_least_once: false,
                    });
                }
                "own_move" => {
                    let (dst_reg, elem_ty) = parse_typed_own_target(&toks[1]).unwrap();
                    let src_reg = parse_canonical_reg_id(&toks[2]).unwrap();
                    f.revoke_owner_borrows(src_reg, false);
                    f.live_owners.remove(&src_reg);
                    if let Some(info) = f.registers.get_mut(&src_reg) {
                        info.moved_or_freed = true;
                    }
                    let depth = f.scope_depth();
                    f.registers.insert(
                        dst_reg,
                        RegInfo {
                            ty: SysType::Own(elem_ty),
                            mutable: false,
                            moved_or_freed: false,
                            scope_depth: depth,
                        },
                    );
                    f.ever_defined_regs.insert(dst_reg);
                    f.live_owners.insert(dst_reg);
                }
                "own_free" => {
                    let owner_reg = parse_canonical_reg_id(&toks[1]).unwrap();
                    f.revoke_owner_borrows(owner_reg, false);
                    f.live_owners.remove(&owner_reg);
                    if let Some(info) = f.registers.get_mut(&owner_reg) {
                        info.moved_or_freed = true;
                    }
                }
                "split_mut" => {
                    let src_reg = parse_canonical_reg_id(&toks[1]).unwrap();
                    let left_reg = parse_canonical_reg_id(&toks[4]).unwrap();
                    let right_reg = parse_canonical_reg_id(&toks[5]).unwrap();
                    f.mark_slice_used(src_reg);
                    let elem_ty = f.registers[&src_reg].ty.slice_elem().unwrap();
                    f.consumed_slices.insert(src_reg);
                    let depth = f.scope_depth();
                    for r in [left_reg, right_reg] {
                        f.registers.insert(
                            r,
                            RegInfo {
                                ty: SysType::MutSlice(elem_ty),
                                mutable: false,
                                moved_or_freed: false,
                                scope_depth: depth,
                            },
                        );
                        f.ever_defined_regs.insert(r);
                    }
                    if let Some(orig) = f.slice_origin.get(&src_reg).cloned() {
                        f.slice_origin.insert(left_reg, orig.clone());
                        f.slice_origin.insert(right_reg, orig);
                    }
                    if let Some(&owner) = f.slice_owner.get(&src_reg) {
                        f.slice_owner.insert(left_reg, owner);
                        f.slice_owner.insert(right_reg, owner);
                    }
                    if let Some(&root) = f.borrow_root.get(&src_reg) {
                        f.borrow_root.insert(left_reg, root);
                        f.borrow_root.insert(right_reg, root);
                    }
                }
                "col_ro" | "col_mut" => {
                    let is_mut = head == "col_mut";
                    let (dst_reg, elem_ty) = parse_typed_slice_target(&toks[1], is_mut).unwrap();
                    let tbl_reg = parse_canonical_reg_id(&toks[2]).unwrap();
                    let field = toks[3].clone();
                    let col_key = (tbl_reg, field);
                    if is_mut {
                        f.soa_col_mut_borrows.insert(col_key.clone());
                    } else {
                        f.soa_col_ro_borrows.insert(col_key.clone());
                    }
                    let depth = f.scope_depth();
                    let ty = if is_mut {
                        SysType::MutSlice(elem_ty)
                    } else {
                        SysType::RoSlice(elem_ty)
                    };
                    f.registers.insert(
                        dst_reg,
                        RegInfo {
                            ty,
                            mutable: false,
                            moved_or_freed: false,
                            scope_depth: depth,
                        },
                    );
                    f.ever_defined_regs.insert(dst_reg);
                    f.slice_origin.insert(dst_reg, col_key);
                }
                "try_ret" => {
                    let (dst_reg, dst_ty) = parse_typed_scalar_target(&toks[1]).unwrap();
                    let depth = f.scope_depth();
                    f.registers.insert(
                        dst_reg,
                        RegInfo {
                            ty: SysType::Scalar(dst_ty),
                            mutable: false,
                            moved_or_freed: false,
                            scope_depth: depth,
                        },
                    );
                    f.ever_defined_regs.insert(dst_reg);
                }
                "call" => {
                    let callee = toks[1].as_str();
                    let sig = &decls.functions[callee];
                    apply_call_effects(f, sig, &toks[2..]);
                }
                "var" => {
                    let (reg, ty) = parse_typed_any_target(&toks[1]).unwrap();
                    let depth = f.scope_depth();
                    f.registers.insert(
                        reg,
                        RegInfo {
                            ty,
                            mutable: true,
                            moved_or_freed: false,
                            scope_depth: depth,
                        },
                    );
                    f.ever_defined_regs.insert(reg);
                }
                "for_range" | "par_for" => {
                    let idx_reg = parse_canonical_reg_id(&toks[1]).unwrap();
                    let saved_consumed_slices = f.consumed_slices.clone();
                    let saved_col_ro = f.soa_col_ro_borrows.clone();
                    let saved_col_mut = f.soa_col_mut_borrows.clone();
                    let entry_live_owners = f.live_owners.clone();
                    f.blocks.push(BlockFrame {
                        kind: BlockKind::ForRange {
                            saved_consumed_slices,
                            saved_col_ro,
                            saved_col_mut,
                            entry_live_owners,
                        },
                        flow: FlowState::default(),
                    });
                    if !f.in_reduce() {
                        f.loop_depth += 1;
                    }
                    let depth = f.scope_depth();
                    f.registers.insert(
                        idx_reg,
                        RegInfo {
                            ty: SysType::Scalar(ScalarType::Usize),
                            mutable: false,
                            moved_or_freed: false,
                            scope_depth: depth,
                        },
                    );
                    f.ever_defined_regs.insert(idx_reg);
                }
                "while_lt" => {
                    let saved_consumed_slices = f.consumed_slices.clone();
                    let saved_col_ro = f.soa_col_ro_borrows.clone();
                    let saved_col_mut = f.soa_col_mut_borrows.clone();
                    let entry_live_owners = f.live_owners.clone();
                    f.blocks.push(BlockFrame {
                        kind: BlockKind::WhileLt {
                            saved_consumed_slices,
                            saved_col_ro,
                            saved_col_mut,
                            entry_live_owners,
                        },
                        flow: FlowState::default(),
                    });
                    if !f.in_reduce() {
                        f.loop_depth += 1;
                    }
                }
                "if_cond" => {
                    let pre_consumed_slices = f.consumed_slices.clone();
                    let pre_col_ro = f.soa_col_ro_borrows.clone();
                    let pre_col_mut = f.soa_col_mut_borrows.clone();
                    let pre_live_owners = f.live_owners.clone();
                    let pre_moved_regs = f.moved_reg_set();
                    let pre_own_borrows = f.own_borrows.clone();
                    let pre_revoked_slices = f.revoked_own_slices.clone();
                    f.blocks.push(BlockFrame {
                        kind: BlockKind::IfThen {
                            pre_consumed_slices,
                            pre_col_ro,
                            pre_col_mut,
                            pre_live_owners,
                            pre_moved_regs,
                            pre_own_borrows,
                            pre_revoked_slices,
                        },
                        flow: FlowState::default(),
                    });
                }
                "else_br" => {
                    let closing_depth = f.scope_depth();
                    let frame = f.blocks.pop().unwrap();
                    let BlockKind::IfThen {
                        pre_consumed_slices,
                        pre_col_ro,
                        pre_col_mut,
                        pre_live_owners,
                        pre_moved_regs,
                        pre_own_borrows,
                        pre_revoked_slices,
                    } = frame.kind
                    else {
                        return Err(mk_err(
                            MaskErrorKind::ControlFlowError,
                            "`else_br` without matching `if_cond`".to_string(),
                        ));
                    };
                    let then_flow = frame.flow;
                    let then_live_owners = f.live_owners.clone();
                    if !then_flow.always_exits && !then_live_owners.is_subset(&pre_live_owners) {
                        return Err(mk_err(
                            MaskErrorKind::OwnershipViolation,
                            "owned buffer allocated in `if_cond` branch leaked before `else_br`"
                                .to_string(),
                        ));
                    }
                    let then_moved_regs = f.moved_reg_set();
                    let then_revoked_slices = f.revoked_own_slices.clone();

                    f.pop_scope_registers(closing_depth);
                    f.consumed_slices = pre_consumed_slices.clone();
                    f.soa_col_ro_borrows = pre_col_ro.clone();
                    f.soa_col_mut_borrows = pre_col_mut.clone();
                    f.live_owners = pre_live_owners.clone();
                    f.restore_moved_regs(&pre_moved_regs);
                    f.own_borrows = pre_own_borrows;
                    f.revoked_own_slices = pre_revoked_slices;

                    f.blocks.push(BlockFrame {
                        kind: BlockKind::IfElse {
                            pre_consumed_slices,
                            pre_col_ro,
                            pre_col_mut,
                            pre_live_owners,
                            then_flow,
                            then_live_owners,
                            then_moved_regs,
                            then_revoked_slices,
                        },
                        flow: FlowState::default(),
                    });
                }
                "break_loop" | "continue_loop" => {
                    f.current_block_mut().flow.always_exits = true;
                }
                "ret" => {
                    if let SysType::Own(_) = f.ret_type {
                        let ret_reg = parse_canonical_reg_id(&toks[1]).unwrap();
                        f.revoke_owner_borrows(ret_reg, false);
                        f.live_owners.remove(&ret_reg);
                        if let Some(info) = f.registers.get_mut(&ret_reg) {
                            info.moved_or_freed = true;
                        }
                    }
                    let cur = f.current_block_mut();
                    cur.flow.always_returns = true;
                    cur.flow.always_exits = true;
                }
                "yield" => {
                    let closing_depth = f.scope_depth();
                    let frame = f.blocks.pop().unwrap();
                    let BlockKind::Reduce {
                        dst_reg,
                        acc_type,
                        saved_loop_depth,
                        saved_consumed_slices,
                        saved_col_ro,
                        saved_col_mut,
                    } = frame.kind
                    else {
                        return Err(mk_err(
                            MaskErrorKind::ControlFlowError,
                            "`yield` without matching `reduce_*`".to_string(),
                        ));
                    };
                    f.pop_scope_registers(closing_depth);
                    f.reduce_depth -= 1;
                    f.loop_depth = saved_loop_depth;
                    f.consumed_slices = saved_consumed_slices;
                    f.soa_col_ro_borrows = saved_col_ro;
                    f.soa_col_mut_borrows = saved_col_mut;
                    let parent_depth = f.scope_depth();
                    f.registers.insert(
                        dst_reg,
                        RegInfo {
                            ty: SysType::Scalar(acc_type),
                            mutable: false,
                            moved_or_freed: false,
                            scope_depth: parent_depth,
                        },
                    );
                }
                "end" => {
                    let closing_depth = f.scope_depth();
                    let frame = f.blocks.pop().unwrap();
                    match frame.kind {
                        BlockKind::FnRoot => {
                            if !matches!(f.ret_type, SysType::Void) && !frame.flow.always_returns {
                                return Err(mk_err(
                                    MaskErrorKind::ControlFlowError,
                                    format!(
                                        "non-void function `{}` (`-> {}`) must return a value before `end`",
                                        f.name,
                                        f.ret_type.display_name()
                                    ),
                                ));
                            }
                            if !frame.flow.always_returns && !f.live_owners.is_empty() {
                                return Err(mk_err(
                                    MaskErrorKind::OwnershipViolation,
                                    "owned buffer(s) leaked at function `end`".to_string(),
                                ));
                            }
                            close_function = true;
                        }
                        BlockKind::ForRange {
                            saved_consumed_slices,
                            saved_col_ro,
                            saved_col_mut,
                            entry_live_owners,
                        }
                        | BlockKind::WhileLt {
                            saved_consumed_slices,
                            saved_col_ro,
                            saved_col_mut,
                            entry_live_owners,
                        } => {
                            if !frame.flow.always_exits && f.live_owners != entry_live_owners {
                                return Err(mk_err(
                                    MaskErrorKind::OwnershipViolation,
                                    "loop body leaked or consumed outer owned buffer(s)"
                                        .to_string(),
                                ));
                            }
                            f.pop_scope_registers(closing_depth);
                            if !f.in_reduce() {
                                f.loop_depth = f.loop_depth.saturating_sub(1);
                            }
                            f.consumed_slices = saved_consumed_slices;
                            f.soa_col_ro_borrows = saved_col_ro;
                            f.soa_col_mut_borrows = saved_col_mut;
                            f.live_owners = entry_live_owners;
                        }
                        BlockKind::IfThen {
                            pre_consumed_slices,
                            pre_col_ro,
                            pre_col_mut,
                            pre_live_owners,
                            pre_moved_regs,
                            pre_own_borrows,
                            pre_revoked_slices,
                        } => {
                            let then_flow = frame.flow;
                            let then_live = f.live_owners.clone();
                            if !then_flow.always_exits && then_live != pre_live_owners {
                                return Err(mk_err(
                                    MaskErrorKind::OwnershipViolation,
                                    "owned buffer leaked or consumed in one-armed `if_cond`"
                                        .to_string(),
                                ));
                            }
                            f.pop_scope_registers(closing_depth);
                            f.consumed_slices = pre_consumed_slices;
                            f.soa_col_ro_borrows = pre_col_ro;
                            f.soa_col_mut_borrows = pre_col_mut;
                            if then_flow.always_exits {
                                f.live_owners = pre_live_owners;
                                f.restore_moved_regs(&pre_moved_regs);
                                f.own_borrows = pre_own_borrows;
                                f.revoked_own_slices = pre_revoked_slices;
                            } else {
                                f.live_owners = pre_live_owners;
                            }
                        }
                        BlockKind::IfElse {
                            pre_consumed_slices,
                            pre_col_ro,
                            pre_col_mut,
                            pre_live_owners,
                            then_flow,
                            then_live_owners,
                            then_moved_regs,
                            then_revoked_slices,
                        } => {
                            let else_flow = frame.flow;
                            let else_live = f.live_owners.clone();
                            let else_moved = f.moved_reg_set();
                            let else_revoked = f.revoked_own_slices.clone();

                            if !else_flow.always_exits && !else_live.is_subset(&pre_live_owners) {
                                return Err(mk_err(
                                    MaskErrorKind::OwnershipViolation,
                                    "owned buffer allocated in `else_br` leaked before `end`"
                                        .to_string(),
                                ));
                            }
                            if !then_flow.always_exits
                                && !else_flow.always_exits
                                && then_live_owners != else_live
                            {
                                return Err(mk_err(
                                    MaskErrorKind::OwnershipViolation,
                                    "branch-divergent `own<T>` consumption across `if_cond`/`else_br`"
                                        .to_string(),
                                ));
                            }

                            f.pop_scope_registers(closing_depth);
                            f.consumed_slices = pre_consumed_slices;
                            f.soa_col_ro_borrows = pre_col_ro;
                            f.soa_col_mut_borrows = pre_col_mut;

                            if !then_flow.always_exits && !else_flow.always_exits {
                                f.live_owners = then_live_owners;
                                let mut merged_moved = then_moved_regs;
                                merged_moved.extend(else_moved);
                                f.restore_moved_regs(&merged_moved);
                                f.revoked_own_slices = then_revoked_slices;
                                f.revoked_own_slices.extend(else_revoked);
                            } else if then_flow.always_exits && !else_flow.always_exits {
                                f.live_owners = else_live;
                                f.restore_moved_regs(&else_moved);
                                f.revoked_own_slices = else_revoked;
                            } else if !then_flow.always_exits && else_flow.always_exits {
                                f.live_owners = then_live_owners;
                                f.restore_moved_regs(&then_moved_regs);
                                f.revoked_own_slices = then_revoked_slices;
                            } else {
                                f.live_owners = pre_live_owners;
                            }

                            let parent = f.current_block_mut();
                            if then_flow.always_returns && else_flow.always_returns {
                                parent.flow.always_returns = true;
                                parent.flow.always_exits = true;
                            } else if then_flow.always_exits && else_flow.always_exits {
                                parent.flow.always_exits = true;
                            }
                        }
                        BlockKind::Reduce { .. } => {
                            return Err(mk_err(
                                MaskErrorKind::ControlFlowError,
                                "`reduce_*` block must be closed with `yield <operand>`, not `end`"
                                    .to_string(),
                            ));
                        }
                    }
                }
                _ => {}
            }
        }

        if close_function {
            Arc::make_mut(&mut self.decls).completed_functions += 1;
            self.phase = PhaseState::TopLevel;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Legal-Set Computation & Diagnostic Classification Helpers
    // -----------------------------------------------------------------------

    fn legal_stmt_head_keywords(&self, f: &FnState) -> Vec<String> {
        let mut kws = Vec::new();
        let in_reduce = f.in_reduce();
        let has_live_owners = !f.live_owners.is_empty();

        // Header contracts (only at top of fn body before any executable stmt)
        if f.in_header_contracts && f.blocks.len() == 1 {
            kws.push("requires".to_string());
            if f.ret_type == SysType::Scalar(ScalarType::Usize)
                || matches!(f.ret_type, SysType::Own(_))
            {
                kws.push("ensures".to_string());
            }
        }

        // Block terminators
        match &f.current_block().kind {
            BlockKind::FnRoot => {
                let can_close_ret =
                    matches!(f.ret_type, SysType::Void) || f.current_block().flow.always_returns;
                let can_close_own =
                    f.current_block().flow.always_returns || f.live_owners.is_empty();
                if can_close_ret && can_close_own {
                    kws.push("end".to_string());
                }
            }
            BlockKind::ForRange {
                entry_live_owners, ..
            }
            | BlockKind::WhileLt {
                entry_live_owners, ..
            } => {
                if f.current_block().flow.always_exits || &f.live_owners == entry_live_owners {
                    kws.push("end".to_string());
                }
            }
            BlockKind::IfThen {
                pre_live_owners, ..
            } => {
                let flow = f.current_block().flow;
                // `else_br` valid unless then branch leaked a branch-local own<T>
                if flow.always_exits || f.live_owners.is_subset(pre_live_owners) {
                    kws.push("else_br".to_string());
                }
                // `end` (no else) valid if then exited or live_owners == pre_live_owners
                if flow.always_exits || &f.live_owners == pre_live_owners {
                    kws.push("end".to_string());
                }
            }
            BlockKind::IfElse {
                pre_live_owners,
                then_flow,
                then_live_owners,
                ..
            } => {
                let else_flow = f.current_block().flow;
                let no_leak = else_flow.always_exits || f.live_owners.is_subset(pre_live_owners);
                let branches_match = then_flow.always_exits
                    || else_flow.always_exits
                    || &f.live_owners == then_live_owners;
                if no_leak && branches_match {
                    kws.push("end".to_string());
                }
            }
            BlockKind::Reduce { .. } => {
                kws.push("yield".to_string());
            }
        }

        // Pure statements (allowed both inside and outside `reduce_*`)
        kws.push("var".to_string());
        if f.registers.values().any(|i| i.mutable) {
            kws.push("set".to_string());
        }
        if !f.usable_slice_regs(None, false).is_empty() {
            kws.push("prefetch".to_string());
        }
        if !self.eligible_soa_column_types(f, false).is_empty() {
            kws.push("col_ro".to_string());
        }
        if !f.usable_live_owners(None, Some(false)).is_empty() {
            kws.push("own_ro".to_string());
        }
        kws.push("for_range".to_string());
        kws.push("par_for".to_string());
        kws.push("while_lt".to_string());
        kws.push("if_cond".to_string());

        // Effectful / control-flow statements (forbidden inside `reduce_*`)
        if !in_reduce {
            if !has_live_owners {
                kws.push("guard".to_string());
                kws.push("guard_pow2".to_string());
                if f.registers.values().any(|i| i.ty == SysType::Arena) {
                    kws.push("arena_alloc".to_string());
                }
                if let SysType::Res(_, fn_err) = f.ret_type {
                    if f.registers
                        .values()
                        .any(|i| matches!(i.ty, SysType::Res(_, e) if e == fn_err))
                    {
                        kws.push("try_ret".to_string());
                    }
                }
            }
            kws.push("own_alloc".to_string());
            if !f.usable_live_owners(None, Some(true)).is_empty() {
                kws.push("own_mut".to_string());
            }
            if !f.usable_live_owners(None, None).is_empty() {
                kws.push("own_move".to_string());
                kws.push("own_free".to_string());
            }
            if !f.usable_slice_regs(None, true).is_empty() {
                kws.push("st".to_string());
                kws.push("split_mut".to_string());
            }
            if !self.legal_vstore_slices(f).is_empty() {
                kws.push("v_store".to_string());
            }
            if !self.eligible_soa_column_types(f, true).is_empty() {
                kws.push("col_mut".to_string());
            }
            if !self.legal_callees(f, &SysType::Void).is_empty() {
                kws.push("call".to_string());
            }
            if f.loop_depth > 0 {
                let loop_own_ok = f
                    .innermost_loop_entry_owners()
                    .is_some_and(|entry| *entry == f.live_owners);
                if loop_own_ok {
                    kws.push("break_loop".to_string());
                    kws.push("continue_loop".to_string());
                }
            }
            if self.can_return_now(f) {
                kws.push("ret".to_string());
            }
        }

        kws
    }

    fn can_return_now(&self, f: &FnState) -> bool {
        if f.in_reduce() {
            return false;
        }
        match &f.ret_type {
            SysType::Void | SysType::Scalar(_) => f.live_owners.is_empty(),
            SysType::Res(_, _) => {
                f.live_owners.is_empty() && !f.usable_value_regs(&f.ret_type).is_empty()
            }
            SysType::Own(elem) => !self.legal_ret_own_regs(f, *elem).is_empty(),
            _ => false,
        }
    }

    fn legal_ret_own_regs(&self, f: &FnState, elem: ScalarType) -> Vec<(u32, SysType)> {
        // Returning `%r:own<T>` leaves zero other live owners, so `%r` MUST be the sole live owner.
        if f.live_owners.len() != 1 {
            return Vec::new();
        }
        let only_owner = *f.live_owners.iter().next().unwrap();
        match f.registers.get(&only_owner) {
            Some(info) if info.ty == SysType::Own(elem) && !info.moved_or_freed => {
                vec![(only_owner, info.ty.clone())]
            }
            _ => Vec::new(),
        }
    }

    fn legal_vstore_slices(&self, f: &FnState) -> Vec<(u32, SysType)> {
        f.usable_slice_regs(None, true)
            .into_iter()
            .filter(|(_, ty)| {
                let Some(elem) = ty.slice_elem() else {
                    return false;
                };
                elem.is_simd_lane_type()
                    && f.registers
                        .values()
                        .any(|i| matches!(i.ty, SysType::Vec(e, _) if e == elem))
            })
            .collect()
    }

    fn legal_rhs_opcodes(&self, f: &FnState, dst_ty: &SysType) -> Vec<String> {
        let mut ops = Vec::new();
        match dst_ty {
            SysType::Own(_) => {
                if !self.legal_callees(f, dst_ty).is_empty() {
                    ops.push("call".to_string());
                }
                return ops;
            }
            SysType::Res(ok_ty, err_ty) => {
                let _ = (ok_ty, err_ty);
                ops.push("ok".to_string());
                ops.push("err".to_string());
                if !f.usable_value_regs(dst_ty).is_empty() {
                    ops.push("const".to_string());
                    ops.push("sel".to_string());
                }
                if !self.legal_callees(f, dst_ty).is_empty() {
                    ops.push("call".to_string());
                }
                return ops;
            }
            SysType::Vec(elem, lanes) => {
                ops.push("v_splat".to_string());
                if !f.usable_slice_regs(Some(*elem), false).is_empty() {
                    ops.push("v_load".to_string());
                }
                let has_same_vec = !f.usable_value_regs(dst_ty).is_empty();
                if has_same_vec {
                    ops.push("const".to_string());
                    ops.push("sel".to_string());
                    for op in SIMD_BIN_ARITH_OPS {
                        ops.push(op.to_string());
                    }
                    if elem.is_integer() {
                        for op in SIMD_BIN_BIT_OPS {
                            ops.push(op.to_string());
                        }
                    }
                    if elem.is_float() {
                        ops.push("v_fma".to_string());
                    }
                    ops.push("v_shuffle".to_string());
                    if let Some(mask_elem) = elem.simd_mask_elem() {
                        if !f
                            .usable_value_regs(&SysType::Vec(mask_elem, *lanes))
                            .is_empty()
                        {
                            ops.push("v_select".to_string());
                        }
                    }
                }
                // `v_cmp_*`: produces mask vector `vec<mask_elem, lanes>`
                let has_cmp_src = f.registers.values().any(|i| {
                    matches!(i.ty, SysType::Vec(e, l) if l == *lanes && e.simd_mask_elem() == Some(*elem))
                });
                if has_cmp_src {
                    for op in SIMD_CMP_OPS {
                        ops.push(op.to_string());
                    }
                }
                return ops;
            }
            SysType::Scalar(s) => {
                ops.push("const".to_string());
                ops.push("sel".to_string());
                ops.push("cast".to_string());

                if *s == ScalarType::Usize {
                    if !f.usable_len_regs().is_empty() {
                        ops.push("len".to_string());
                    }
                    if f.live_owners.is_empty() {
                        ops.push("mul_checked".to_string());
                    }
                }
                if s.is_numeric() {
                    for op in BIN_ARITH_OPS {
                        ops.push(op.to_string());
                    }
                    ops.push("clamp".to_string());
                    for op in UNARY_NUMERIC_OPS {
                        ops.push(op.to_string());
                    }
                    for op in REDUCE_NUMERIC_OPS {
                        ops.push(op.to_string());
                    }
                }
                if s.is_integer() || *s == ScalarType::Bool {
                    for op in BIN_BITWISE_OPS {
                        ops.push(op.to_string());
                    }
                    ops.push("not".to_string());
                }
                if s.is_integer() {
                    for op in BIN_INT_ONLY_OPS {
                        ops.push(op.to_string());
                    }
                    for op in UNARY_INT_SAME_OPS {
                        ops.push(op.to_string());
                    }
                    for op in UNARY_INT_BITCOUNT_OPS {
                        ops.push(op.to_string());
                    }
                    for op in REDUCE_INT_OPS {
                        ops.push(op.to_string());
                    }
                }
                if *s == ScalarType::U32 || *s == ScalarType::U64 {
                    ops.push("popcnt".to_string());
                }
                if s.is_float() {
                    for op in BIN_FLOAT_ONLY_OPS {
                        ops.push(op.to_string());
                    }
                    ops.push("fma".to_string());
                    for op in UNARY_FLOAT_OPS {
                        ops.push(op.to_string());
                    }
                }
                if *s == ScalarType::Bool {
                    for op in CMP_OPS {
                        ops.push(op.to_string());
                    }
                    if f.registers
                        .values()
                        .any(|i| matches!(i.ty, SysType::Res(_, _)))
                    {
                        ops.push("is_ok".to_string());
                    }
                }
                if !f.usable_slice_regs(Some(*s), false).is_empty() {
                    ops.push("ld".to_string());
                }
                if *s == ScalarType::F32 && !self.decls.cells.is_empty() {
                    ops.push("q8_ld".to_string());
                }
                if s.is_simd_lane_type()
                    && f.registers
                        .values()
                        .any(|i| matches!(i.ty, SysType::Vec(e, _) if e == *s))
                {
                    for op in SIMD_RED_OPS {
                        ops.push(op.to_string());
                    }
                    ops.push("v_extract".to_string());
                }
                if f.registers
                    .values()
                    .any(|i| matches!(i.ty, SysType::Res(ok_ty, _) if ok_ty == *s))
                {
                    ops.push("unwrap_ok".to_string());
                }
                if f.registers
                    .values()
                    .any(|i| matches!(i.ty, SysType::Res(_, err_ty) if err_ty == *s))
                {
                    ops.push("unwrap_err".to_string());
                }
                if !self.legal_callees(f, dst_ty).is_empty() {
                    ops.push("call".to_string());
                }
            }
            _ => {}
        }
        ops
    }

    fn legal_operand_registers(&self, f: &FnState, expect: &OperandExpect) -> Vec<(u32, SysType)> {
        match expect {
            OperandExpect::Scalar(s) => f.usable_scalar_regs(Some(*s)),
            OperandExpect::Value(ty) => f.usable_value_regs(ty),
            OperandExpect::AnyScalar => f.usable_scalar_regs(None),
            OperandExpect::AnyNumericScalar => {
                f.usable_regs_matching(|_, i| matches!(i.ty, SysType::Scalar(s) if s.is_numeric()))
            }
            OperandExpect::AnyIntScalar | OperandExpect::IntScalarForTarget(_) => {
                f.usable_regs_matching(|_, i| matches!(i.ty, SysType::Scalar(s) if s.is_integer()))
            }
            OperandExpect::CmpSecond(first) => match first {
                FirstCmpOp::Reg(s) => f.usable_scalar_regs(Some(*s)),
                FirstCmpOp::BoolLit => f.usable_scalar_regs(Some(ScalarType::Bool)),
                FirstCmpOp::UIntLit => f.usable_scalar_regs(Some(ScalarType::U128)),
                FirstCmpOp::IntLit(v) => f.usable_regs_matching(|_, i| match i.ty {
                    SysType::Scalar(s) if s.is_integer() => !(*v < 0 && s.is_unsigned()),
                    _ => false,
                }),
                FirstCmpOp::FloatLit => f.usable_regs_matching(
                    |_, i| matches!(i.ty, SysType::Scalar(s) if s.is_float()),
                ),
            },
            OperandExpect::WhileSecond(first) => match first {
                FirstCmpOp::Reg(s) => f.usable_scalar_regs(Some(*s)),
                FirstCmpOp::UIntLit => f.usable_scalar_regs(Some(ScalarType::U128)),
                FirstCmpOp::IntLit(v) => f.usable_regs_matching(|_, i| match i.ty {
                    SysType::Scalar(s) if s.is_integer() => !(*v < 0 && s.is_unsigned()),
                    _ => false,
                }),
                FirstCmpOp::FloatLit => f.usable_regs_matching(
                    |_, i| matches!(i.ty, SysType::Scalar(s) if s.is_float()),
                ),
                FirstCmpOp::BoolLit => Vec::new(),
            },
        }
    }

    fn eligible_soa_column_types(&self, f: &FnState, is_mut: bool) -> ScalarSet {
        let mut out = ScalarSet::default();
        for (&tbl_reg, info) in &f.registers {
            let schema_name = match (&info.ty, is_mut) {
                (SysType::SoaMut(s), _) => s.as_str(),
                (SysType::SoaRo(s), false) => s.as_str(),
                _ => continue,
            };
            let Some(schema) = self.decls.schemas.get(schema_name) else {
                continue;
            };
            for (fname, fty) in &schema.fields {
                let key = (tbl_reg, fname.clone());
                let conflict = if is_mut {
                    f.soa_col_mut_borrows.contains(&key) || f.soa_col_ro_borrows.contains(&key)
                } else {
                    f.soa_col_mut_borrows.contains(&key)
                };
                if !conflict {
                    out.insert(*fty);
                }
            }
        }
        out
    }

    fn all_soa_column_types_ignoring_borrows(&self, f: &FnState, is_mut: bool) -> ScalarSet {
        let mut out = ScalarSet::default();
        for info in f.registers.values() {
            let schema_name = match (&info.ty, is_mut) {
                (SysType::SoaMut(s), _) => s.as_str(),
                (SysType::SoaRo(s), false) => s.as_str(),
                _ => continue,
            };
            let Some(schema) = self.decls.schemas.get(schema_name) else {
                continue;
            };
            for (_, fty) in &schema.fields {
                out.insert(*fty);
            }
        }
        out
    }

    fn all_soa_fields_ignoring_borrows(
        &self,
        f: &FnState,
        tbl_reg: u32,
        elem: ScalarType,
        is_mut: bool,
    ) -> Vec<String> {
        let Some(info) = f.registers.get(&tbl_reg) else {
            return Vec::new();
        };
        let schema_name = match (&info.ty, is_mut) {
            (SysType::SoaMut(s), _) => s.as_str(),
            (SysType::SoaRo(s), false) => s.as_str(),
            _ => return Vec::new(),
        };
        let Some(schema) = self.decls.schemas.get(schema_name) else {
            return Vec::new();
        };
        schema
            .fields
            .iter()
            .filter(|(_, fty)| *fty == elem)
            .map(|(fname, _)| fname.clone())
            .collect()
    }

    fn eligible_soa_tables_for_elem(
        &self,
        f: &FnState,
        elem: ScalarType,
        is_mut: bool,
    ) -> Vec<(u32, SysType)> {
        f.usable_regs_matching(|tbl_reg, info| {
            let schema_name = match (&info.ty, is_mut) {
                (SysType::SoaMut(s), _) => s.as_str(),
                (SysType::SoaRo(s), false) => s.as_str(),
                _ => return false,
            };
            let Some(schema) = self.decls.schemas.get(schema_name) else {
                return false;
            };
            schema.fields.iter().any(|(fname, fty)| {
                if *fty != elem {
                    return false;
                }
                let key = (tbl_reg, fname.clone());
                if is_mut {
                    !f.soa_col_mut_borrows.contains(&key) && !f.soa_col_ro_borrows.contains(&key)
                } else {
                    !f.soa_col_mut_borrows.contains(&key)
                }
            })
        })
    }

    fn eligible_soa_fields(
        &self,
        f: &FnState,
        tbl_reg: u32,
        elem: ScalarType,
        is_mut: bool,
    ) -> Vec<String> {
        let Some(info) = f.registers.get(&tbl_reg) else {
            return Vec::new();
        };
        let schema_name = match (&info.ty, is_mut) {
            (SysType::SoaMut(s), _) => s.as_str(),
            (SysType::SoaRo(s), false) => s.as_str(),
            _ => return Vec::new(),
        };
        let Some(schema) = self.decls.schemas.get(schema_name) else {
            return Vec::new();
        };
        schema
            .fields
            .iter()
            .filter_map(|(fname, fty)| {
                if *fty != elem {
                    return None;
                }
                let key = (tbl_reg, fname.clone());
                let ok = if is_mut {
                    !f.soa_col_mut_borrows.contains(&key) && !f.soa_col_ro_borrows.contains(&key)
                } else {
                    !f.soa_col_mut_borrows.contains(&key)
                };
                ok.then(|| fname.clone())
            })
            .collect()
    }

    fn legal_callees(&self, f: &FnState, expected_ret: &SysType) -> Vec<String> {
        self.decls
            .functions
            .values()
            .filter(|sig| {
                if &sig.ret_type != expected_ret {
                    return false;
                }
                // Check every non-scalar parameter has at least one candidate register in scope
                sig.params.iter().all(|(_, pty)| match pty {
                    SysType::Scalar(_) => true,
                    SysType::Res(_, _) => !f.usable_value_regs(pty).is_empty(),
                    SysType::RoSlice(e) => !f.usable_slice_regs(Some(*e), false).is_empty(),
                    SysType::MutSlice(e) => !f.usable_slice_regs(Some(*e), true).is_empty(),
                    SysType::Own(e) => !f.usable_live_owners(Some(*e), None).is_empty(),
                    SysType::SoaRo(s) => f.registers.iter().any(|(&r, i)| {
                        matches!(&i.ty, SysType::SoaRo(n) | SysType::SoaMut(n) if n == s)
                            && !f.soa_col_mut_borrows.iter().any(|(t, _)| *t == r)
                    }),
                    SysType::SoaMut(s) => f.registers.iter().any(|(&r, i)| {
                        matches!(&i.ty, SysType::SoaMut(n) if n == s)
                            && !f.soa_col_mut_borrows.iter().any(|(t, _)| *t == r)
                            && !f.soa_col_ro_borrows.iter().any(|(t, _)| *t == r)
                    }),
                    SysType::Arena => f.registers.values().any(|i| i.ty == SysType::Arena),
                    SysType::Vec(_, _) | SysType::Void => false,
                })
            })
            .map(|sig| sig.name.clone())
            .collect()
    }

    fn build_call_arg_tracker(
        &self,
        _f: &FnState,
        sig: &FnSigInfo,
        prev_args: &[String],
    ) -> CallArgTracker {
        let mut t = CallArgTracker::default();
        for (arg_s, (_, pty)) in prev_args.iter().zip(sig.params.iter()) {
            let Some(r) = parse_canonical_reg_id(arg_s) else {
                continue;
            };
            match pty {
                SysType::RoSlice(_) => {
                    t.ro_slices.insert(r);
                }
                SysType::MutSlice(_) => {
                    t.mut_slices.insert(r);
                }
                SysType::Own(_) => {
                    t.moved_owns.insert(r);
                }
                SysType::SoaRo(_) => {
                    t.ro_soas.insert(r);
                }
                SysType::SoaMut(_) => {
                    t.mut_soas.insert(r);
                }
                SysType::Arena => {
                    t.arenas.insert(r);
                }
                _ => {}
            }
        }
        t
    }

    fn legal_call_capability_regs(
        &self,
        f: &FnState,
        param_ty: &SysType,
        tracker: &CallArgTracker,
    ) -> Vec<(u32, SysType)> {
        f.usable_regs_matching(|r, info| match param_ty {
            SysType::RoSlice(elem) => {
                if !f.is_slice_usable(r) || info.ty.slice_elem() != Some(*elem) {
                    return false;
                }
                if tracker.mut_slices.contains(&r) {
                    return false;
                }
                if let Some((orig_tbl, _)) = f.slice_origin.get(&r) {
                    if tracker.mut_soas.contains(orig_tbl) {
                        return false;
                    }
                }
                if let Some(orig_own) = f.slice_owner.get(&r) {
                    if tracker.moved_owns.contains(orig_own) {
                        return false;
                    }
                    if let Some(&root) = f.borrow_root.get(&r) {
                        for &other in &tracker.mut_slices {
                            if f.slice_owner.get(&other) == Some(orig_own)
                                && f.borrow_root.get(&other) != Some(&root)
                            {
                                return false;
                            }
                        }
                    }
                }
                true
            }
            SysType::MutSlice(elem) => {
                if !f.is_slice_usable(r) || info.ty != SysType::MutSlice(*elem) {
                    return false;
                }
                if tracker.mut_slices.contains(&r) || tracker.ro_slices.contains(&r) {
                    return false;
                }
                if let Some((orig_tbl, _)) = f.slice_origin.get(&r) {
                    if tracker.mut_soas.contains(orig_tbl) || tracker.ro_soas.contains(orig_tbl) {
                        return false;
                    }
                }
                if let Some(orig_own) = f.slice_owner.get(&r) {
                    if tracker.moved_owns.contains(orig_own) {
                        return false;
                    }
                    if let Some(&root) = f.borrow_root.get(&r) {
                        for &other in tracker.mut_slices.iter().chain(tracker.ro_slices.iter()) {
                            if f.slice_owner.get(&other) == Some(orig_own)
                                && f.borrow_root.get(&other) != Some(&root)
                            {
                                return false;
                            }
                        }
                    }
                }
                true
            }
            SysType::Own(elem) => {
                if !f.is_owner_live(r) || info.ty != SysType::Own(*elem) {
                    return false;
                }
                if tracker.moved_owns.contains(&r) {
                    return false;
                }
                for &sreg in tracker.mut_slices.iter().chain(tracker.ro_slices.iter()) {
                    if f.slice_owner.get(&sreg) == Some(&r) {
                        return false;
                    }
                }
                true
            }
            SysType::SoaRo(schema) => {
                let matches_schema = match &info.ty {
                    SysType::SoaRo(s) | SysType::SoaMut(s) => s == schema,
                    _ => false,
                };
                if !matches_schema {
                    return false;
                }
                if f.soa_col_mut_borrows.iter().any(|(t, _)| *t == r) {
                    return false;
                }
                if tracker.mut_soas.contains(&r) {
                    return false;
                }
                for &sreg in &tracker.mut_slices {
                    if f.slice_origin.get(&sreg).is_some_and(|(t, _)| *t == r) {
                        return false;
                    }
                }
                true
            }
            SysType::SoaMut(schema) => {
                if info.ty != SysType::SoaMut(schema.clone()) {
                    return false;
                }
                if f.soa_col_mut_borrows.iter().any(|(t, _)| *t == r)
                    || f.soa_col_ro_borrows.iter().any(|(t, _)| *t == r)
                {
                    return false;
                }
                if tracker.mut_soas.contains(&r) || tracker.ro_soas.contains(&r) {
                    return false;
                }
                for &sreg in tracker.mut_slices.iter().chain(tracker.ro_slices.iter()) {
                    if f.slice_origin.get(&sreg).is_some_and(|(t, _)| *t == r) {
                        return false;
                    }
                }
                true
            }
            SysType::Arena => info.ty == SysType::Arena && !tracker.arenas.contains(&r),
            _ => false,
        })
    }

    // -----------------------------------------------------------------------
    // Fine-Grained Error Classifiers
    // -----------------------------------------------------------------------

    fn classify_rejected_stmt_head(&self, f: &FnState, tok: &str) -> MaskError {
        let impure = [
            "st",
            "v_store",
            "ret",
            "guard",
            "guard_pow2",
            "arena_alloc",
            "own_alloc",
            "own_mut",
            "own_move",
            "own_free",
            "split_mut",
            "col_mut",
            "try_ret",
            "call",
            "break_loop",
            "continue_loop",
        ];
        if f.in_reduce() && impure.iter().any(|k| k.starts_with(tok)) {
            return self.err(
                MaskErrorKind::PurityViolation,
                format!("statement `{tok}` is forbidden inside pure `reduce_*` body"),
            );
        }
        if ("requires".starts_with(tok) || "ensures".starts_with(tok))
            && (!f.in_header_contracts || f.blocks.len() != 1)
        {
            return self.err(
                MaskErrorKind::ContractError,
                format!("contract `{tok}` is only valid in function header before executable statements"),
            );
        }
        if "ensures".starts_with(tok) {
            return self.err(
                MaskErrorKind::ContractError,
                "`ensures` requires function returning `usize` or `own<T>`",
            );
        }
        if "set".starts_with(tok) {
            return self.err(
                MaskErrorKind::ImmutableRegisterSet,
                "cannot `set`: no mutable `var` register is in scope",
            );
        }
        if "st".starts_with(tok) || "v_store".starts_with(tok) || "split_mut".starts_with(tok) {
            return self.err(
                MaskErrorKind::CapabilityViolation,
                format!("cannot execute `{tok}`: no mutable `mut<T>` slice capability available"),
            );
        }
        if "col_mut".starts_with(tok) || "col_ro".starts_with(tok) {
            return self.err(
                MaskErrorKind::CapabilityViolation,
                format!("cannot execute `{tok}`: no compatible SoA table capability available"),
            );
        }
        if "own_free".starts_with(tok)
            || "own_move".starts_with(tok)
            || "own_ro".starts_with(tok)
            || "own_mut".starts_with(tok)
        {
            return self.err(
                MaskErrorKind::OwnershipViolation,
                format!("cannot execute `{tok}`: no live `own<T>` buffer available"),
            );
        }
        if "guard".starts_with(tok)
            || "guard_pow2".starts_with(tok)
            || "arena_alloc".starts_with(tok)
        {
            if !f.live_owners.is_empty() {
                return self.err(
                    MaskErrorKind::OwnershipViolation,
                    format!("early-exit `{tok}` would leak live owned buffer(s)"),
                );
            }
            if "arena_alloc".starts_with(tok) {
                return self.err(
                    MaskErrorKind::CapabilityViolation,
                    "`arena_alloc` requires an in-scope `arena` capability",
                );
            }
        }
        if "try_ret".starts_with(tok) {
            if !f.live_owners.is_empty() {
                return self.err(
                    MaskErrorKind::OwnershipViolation,
                    "`try_ret` would leak live owned buffer(s)",
                );
            }
            return self.err(
                MaskErrorKind::TypeMismatch,
                "`try_ret` requires function returning `res<_, E>` and a matching `res<T, E>` register",
            );
        }
        if "call".starts_with(tok) {
            return self.err(
                MaskErrorKind::UnknownFunction,
                "no callable `void`-returning function available for standalone `call`",
            );
        }
        if "break_loop".starts_with(tok) || "continue_loop".starts_with(tok) {
            if f.loop_depth == 0 {
                return self.err(
                    MaskErrorKind::ControlFlowError,
                    format!("`{tok}` is only valid inside `for_range` or `while_lt`"),
                );
            }
            return self.err(
                MaskErrorKind::OwnershipViolation,
                format!("`{tok}` would leak or consume owned buffer across loop boundary"),
            );
        }
        if "ret".starts_with(tok) {
            return self.err(
                MaskErrorKind::OwnershipViolation,
                "`ret` rejected: live owned buffer(s) would leak or no return value available",
            );
        }
        if "end".starts_with(tok) {
            return match &f.current_block().kind {
                BlockKind::Reduce { .. } => self.err(
                    MaskErrorKind::ControlFlowError,
                    "`reduce_*` block must close with `yield <operand>`, not `end`",
                ),
                BlockKind::FnRoot => {
                    if !matches!(f.ret_type, SysType::Void)
                        && !f.current_block().flow.always_returns
                    {
                        self.err(
                            MaskErrorKind::ControlFlowError,
                            format!(
                                "non-void function `{}` (`-> {}`) must return before `end`",
                                f.name,
                                f.ret_type.display_name()
                            ),
                        )
                    } else {
                        self.err(
                            MaskErrorKind::OwnershipViolation,
                            "cannot close function: owned buffer(s) not consumed",
                        )
                    }
                }
                _ => self.err(
                    MaskErrorKind::OwnershipViolation,
                    "cannot close block: owned buffer leak or branch-divergent consumption",
                ),
            };
        }
        if "else_br".starts_with(tok) {
            return self.err(
                MaskErrorKind::ControlFlowError,
                "`else_br` is only valid inside `if_cond` (with no leaked branch-local `own<T>`)",
            );
        }
        if "yield".starts_with(tok) {
            return self.err(
                MaskErrorKind::ControlFlowError,
                "`yield` is only valid inside a `reduce_*` block",
            );
        }
        self.err(
            MaskErrorKind::SyntaxError,
            format!("unexpected statement `{tok}`"),
        )
    }

    fn classify_rejected_rhs_op(&self, f: &FnState, dst_ty: &SysType, tok: &str) -> MaskError {
        if "q8_ld".starts_with(tok) {
            if self.decls.cells.is_empty() {
                return self.err(
                    MaskErrorKind::UnknownCell,
                    "`q8_ld` used when no `~<id>` reflex cells are declared",
                );
            }
            return self.err(
                MaskErrorKind::TypeMismatch,
                format!(
                    "`q8_ld` yields `f32`, cannot bind to `{}`",
                    dst_ty.display_name()
                ),
            );
        }
        if "call".starts_with(tok) {
            return self.err(
                MaskErrorKind::UnknownFunction,
                format!("no callable function returning `{}`", dst_ty.display_name()),
            );
        }
        if "mul_checked".starts_with(tok) && !f.live_owners.is_empty() {
            return self.err(
                MaskErrorKind::OwnershipViolation,
                "`mul_checked` early-exit would leak live owned buffer(s)",
            );
        }
        if "ld".starts_with(tok) || "v_load".starts_with(tok) {
            let target_elem = match (tok, dst_ty) {
                (t, SysType::Scalar(e)) if "ld".starts_with(t) => Some(*e),
                (t, SysType::Vec(e, _)) if "v_load".starts_with(t) => Some(*e),
                _ => None,
            };
            if let Some(elem) = target_elem {
                if f.registers.iter().any(|(r, i)| {
                    i.ty.slice_elem() == Some(elem) && f.revoked_own_slices.contains(r)
                }) {
                    return self.err(
                        MaskErrorKind::OwnershipViolation,
                        format!("`{tok}` rejected: matching borrowed slice was revoked after owner move/free"),
                    );
                }
                if f.registers
                    .iter()
                    .any(|(r, i)| i.ty.slice_elem() == Some(elem) && f.consumed_slices.contains(r))
                {
                    return self.err(
                        MaskErrorKind::AliasViolation,
                        format!(
                            "`{tok}` rejected: matching slice was already consumed by `split_mut`"
                        ),
                    );
                }
            }
        }
        if "len".starts_with(tok) && *dst_ty == SysType::Scalar(ScalarType::Usize) {
            if f.registers.iter().any(|(r, i)| {
                i.ty.has_len() && (i.moved_or_freed || f.revoked_own_slices.contains(r))
            }) {
                return self.err(
                    MaskErrorKind::OwnershipViolation,
                    "`len` rejected: buffer was moved, freed, or revoked",
                );
            }
            if f.registers
                .iter()
                .any(|(r, i)| i.ty.has_len() && f.consumed_slices.contains(r))
            {
                return self.err(
                    MaskErrorKind::AliasViolation,
                    "`len` rejected: slice was already consumed by `split_mut`",
                );
            }
        }
        // Check if it's a known opcode with wrong type
        let all_known_ops = [
            "const",
            "len",
            "mul_checked",
            "add",
            "sub",
            "mul",
            "div",
            "rem",
            "min",
            "max",
            "and",
            "or",
            "xor",
            "shl",
            "shr",
            "atan2",
            "rotl",
            "rotr",
            "add_sat",
            "sub_sat",
            "mul_hi",
            "fma",
            "clamp",
            "sel",
            "not",
            "neg",
            "abs",
            "sqrt",
            "sin",
            "cos",
            "tanh",
            "exp",
            "floor",
            "popcnt",
            "clz",
            "ctz",
            "bswap",
            "bitrev",
            "eq",
            "ne",
            "lt",
            "le",
            "gt",
            "ge",
            "cast",
            "ld",
            "q8_ld",
            "v_splat",
            "v_load",
            "v_add",
            "v_sub",
            "v_mul",
            "v_div",
            "v_min",
            "v_max",
            "v_and",
            "v_or",
            "v_xor",
            "v_fma",
            "v_cmp_lt",
            "v_cmp_le",
            "v_cmp_eq",
            "v_cmp_gt",
            "v_select",
            "v_hadd",
            "v_hmax",
            "v_hmin",
            "v_extract",
            "v_shuffle",
            "ok",
            "err",
            "is_ok",
            "unwrap_ok",
            "unwrap_err",
            "call",
            "reduce_add",
            "reduce_max",
            "reduce_min",
            "reduce_xor",
        ];
        if all_known_ops.iter().any(|k| k.starts_with(tok)) {
            return self.err(
                MaskErrorKind::TypeMismatch,
                format!(
                    "opcode `{tok}` is incompatible with destination type `{}` or current register environment",
                    dst_ty.display_name()
                ),
            );
        }
        self.err(
            MaskErrorKind::SyntaxError,
            format!("unknown `!N2` opcode `{tok}`"),
        )
    }

    fn classify_bad_reg_prefix(
        &self,
        f: &FnState,
        tok: &str,
        default_kind: MaskErrorKind,
    ) -> MaskErrorKind {
        let any_defined = f.registers.keys().any(|r| reg_matches_prefix(*r, tok));
        if !any_defined {
            MaskErrorKind::UndefinedRegister
        } else {
            default_kind
        }
    }

    fn classify_bad_reg_complete(
        &self,
        f: &FnState,
        tok: &str,
        default_kind: MaskErrorKind,
    ) -> MaskErrorKind {
        let Some(r) = parse_canonical_reg_id(tok) else {
            return MaskErrorKind::SyntaxError;
        };
        if !f.registers.contains_key(&r) {
            MaskErrorKind::UndefinedRegister
        } else {
            default_kind
        }
    }

    fn classify_bad_set_target_prefix(&self, f: &FnState, tok: &str) -> MaskErrorKind {
        let any_defined = f.registers.keys().any(|r| reg_matches_prefix(*r, tok));
        if !any_defined {
            MaskErrorKind::UndefinedRegister
        } else {
            MaskErrorKind::ImmutableRegisterSet
        }
    }

    fn classify_bad_set_target_complete(&self, f: &FnState, tok: &str) -> MaskErrorKind {
        let Some(r) = parse_canonical_reg_id(tok) else {
            return MaskErrorKind::SyntaxError;
        };
        if !f.registers.contains_key(&r) {
            MaskErrorKind::UndefinedRegister
        } else {
            MaskErrorKind::ImmutableRegisterSet
        }
    }

    fn classify_bad_slice_prefix(&self, f: &FnState, tok: &str, mut_only: bool) -> MaskErrorKind {
        let matching: Vec<(u32, &RegInfo)> = f
            .registers
            .iter()
            .filter(|(&r, _)| reg_matches_prefix(r, tok))
            .map(|(&r, i)| (r, i))
            .collect();
        if matching.is_empty() {
            return MaskErrorKind::UndefinedRegister;
        }
        if matching
            .iter()
            .any(|(r, _)| f.revoked_own_slices.contains(r))
        {
            return MaskErrorKind::OwnershipViolation;
        }
        if matching.iter().any(|(r, _)| f.consumed_slices.contains(r)) {
            return MaskErrorKind::AliasViolation;
        }
        if mut_only
            && matching
                .iter()
                .any(|(_, i)| matches!(i.ty, SysType::RoSlice(_)))
        {
            return MaskErrorKind::CapabilityViolation;
        }
        MaskErrorKind::TypeMismatch
    }

    fn classify_bad_slice_complete(&self, f: &FnState, tok: &str, mut_only: bool) -> MaskErrorKind {
        let Some(r) = parse_canonical_reg_id(tok) else {
            return MaskErrorKind::SyntaxError;
        };
        let Some(info) = f.registers.get(&r) else {
            return MaskErrorKind::UndefinedRegister;
        };
        if f.revoked_own_slices.contains(&r) {
            return MaskErrorKind::OwnershipViolation;
        }
        if f.consumed_slices.contains(&r) {
            return MaskErrorKind::AliasViolation;
        }
        if mut_only && matches!(info.ty, SysType::RoSlice(_)) {
            return MaskErrorKind::CapabilityViolation;
        }
        MaskErrorKind::TypeMismatch
    }

    fn classify_bad_owner_prefix(&self, f: &FnState, tok: &str) -> MaskErrorKind {
        let matching: Vec<(u32, &RegInfo)> = f
            .registers
            .iter()
            .filter(|(&r, _)| reg_matches_prefix(r, tok))
            .map(|(&r, i)| (r, i))
            .collect();
        if matching.is_empty() {
            return MaskErrorKind::UndefinedRegister;
        }
        if matching
            .iter()
            .any(|(_, i)| matches!(i.ty, SysType::Own(_)))
        {
            return MaskErrorKind::OwnershipViolation;
        }
        MaskErrorKind::TypeMismatch
    }

    fn classify_bad_owner_complete(&self, f: &FnState, tok: &str) -> MaskErrorKind {
        let Some(r) = parse_canonical_reg_id(tok) else {
            return MaskErrorKind::SyntaxError;
        };
        let Some(info) = f.registers.get(&r) else {
            return MaskErrorKind::UndefinedRegister;
        };
        if matches!(info.ty, SysType::Own(_)) {
            if info.moved_or_freed || !f.live_owners.contains(&r) {
                MaskErrorKind::OwnershipViolation
            } else {
                MaskErrorKind::TypeMismatch
            }
        } else {
            MaskErrorKind::TypeMismatch
        }
    }

    fn classify_bad_len_prefix(&self, f: &FnState, tok: &str) -> MaskErrorKind {
        let matching: Vec<(u32, &RegInfo)> = f
            .registers
            .iter()
            .filter(|(&r, _)| reg_matches_prefix(r, tok))
            .map(|(&r, i)| (r, i))
            .collect();
        if matching.is_empty() {
            return MaskErrorKind::UndefinedRegister;
        }
        if matching
            .iter()
            .any(|(r, i)| i.moved_or_freed || f.revoked_own_slices.contains(r))
        {
            return MaskErrorKind::OwnershipViolation;
        }
        if matching.iter().any(|(r, _)| f.consumed_slices.contains(r)) {
            return MaskErrorKind::AliasViolation;
        }
        MaskErrorKind::TypeMismatch
    }

    fn classify_bad_len_complete(&self, f: &FnState, tok: &str) -> MaskErrorKind {
        let Some(r) = parse_canonical_reg_id(tok) else {
            return MaskErrorKind::SyntaxError;
        };
        let Some(info) = f.registers.get(&r) else {
            return MaskErrorKind::UndefinedRegister;
        };
        if info.moved_or_freed || f.revoked_own_slices.contains(&r) {
            return MaskErrorKind::OwnershipViolation;
        }
        if f.consumed_slices.contains(&r) {
            return MaskErrorKind::AliasViolation;
        }
        MaskErrorKind::TypeMismatch
    }

    fn classify_bad_soa_table_prefix(
        &self,
        f: &FnState,
        tok: &str,
        elem: ScalarType,
        is_mut: bool,
    ) -> MaskErrorKind {
        let matching: Vec<(u32, &RegInfo)> = f
            .registers
            .iter()
            .filter(|(&r, _)| reg_matches_prefix(r, tok))
            .map(|(&r, i)| (r, i))
            .collect();
        if matching.is_empty() {
            return MaskErrorKind::UndefinedRegister;
        }
        if is_mut
            && matching
                .iter()
                .any(|(_, i)| matches!(i.ty, SysType::SoaRo(_)))
        {
            return MaskErrorKind::CapabilityViolation;
        }
        if matching.iter().any(|&(r, _)| {
            !self
                .all_soa_fields_ignoring_borrows(f, r, elem, is_mut)
                .is_empty()
        }) {
            return MaskErrorKind::AliasViolation;
        }
        MaskErrorKind::UnknownSchemaOrField
    }

    fn classify_bad_soa_table_complete(
        &self,
        f: &FnState,
        tok: &str,
        elem: ScalarType,
        is_mut: bool,
    ) -> MaskErrorKind {
        let Some(r) = parse_canonical_reg_id(tok) else {
            return MaskErrorKind::SyntaxError;
        };
        let Some(info) = f.registers.get(&r) else {
            return MaskErrorKind::UndefinedRegister;
        };
        if is_mut && matches!(info.ty, SysType::SoaRo(_)) {
            return MaskErrorKind::CapabilityViolation;
        }
        if !self
            .all_soa_fields_ignoring_borrows(f, r, elem, is_mut)
            .is_empty()
        {
            return MaskErrorKind::AliasViolation;
        }
        MaskErrorKind::UnknownSchemaOrField
    }

    fn classify_bad_call_cap_prefix(
        &self,
        f: &FnState,
        param_ty: &SysType,
        tracker: &CallArgTracker,
        tok: &str,
    ) -> MaskErrorKind {
        let matching: Vec<(u32, &RegInfo)> = f
            .registers
            .iter()
            .filter(|(&r, _)| reg_matches_prefix(r, tok))
            .map(|(&r, i)| (r, i))
            .collect();
        if matching.is_empty() {
            return MaskErrorKind::UndefinedRegister;
        }
        if matches!(param_ty, SysType::Own(_))
            && matching.iter().any(|(r, i)| {
                matches!(i.ty, SysType::Own(_))
                    && (i.moved_or_freed || tracker.moved_owns.contains(r))
            })
        {
            return MaskErrorKind::OwnershipViolation;
        }
        if matching.iter().any(|(r, _)| {
            tracker.mut_slices.contains(r)
                || tracker.ro_slices.contains(r)
                || tracker.mut_soas.contains(r)
                || tracker.ro_soas.contains(r)
                || tracker.arenas.contains(r)
                || f.consumed_slices.contains(r)
        }) {
            return MaskErrorKind::AliasViolation;
        }
        if matches!(param_ty, SysType::MutSlice(_) | SysType::SoaMut(_))
            && matching
                .iter()
                .any(|(_, i)| matches!(i.ty, SysType::RoSlice(_) | SysType::SoaRo(_)))
        {
            return MaskErrorKind::CapabilityViolation;
        }
        MaskErrorKind::TypeMismatch
    }

    fn classify_bad_call_cap_complete(
        &self,
        f: &FnState,
        param_ty: &SysType,
        tracker: &CallArgTracker,
        tok: &str,
    ) -> MaskErrorKind {
        let Some(r) = parse_canonical_reg_id(tok) else {
            return MaskErrorKind::SyntaxError;
        };
        let Some(info) = f.registers.get(&r) else {
            return MaskErrorKind::UndefinedRegister;
        };
        if matches!(param_ty, SysType::Own(_))
            && matches!(info.ty, SysType::Own(_))
            && (info.moved_or_freed || tracker.moved_owns.contains(&r))
        {
            return MaskErrorKind::OwnershipViolation;
        }
        if tracker.mut_slices.contains(&r)
            || tracker.ro_slices.contains(&r)
            || tracker.mut_soas.contains(&r)
            || tracker.ro_soas.contains(&r)
            || tracker.arenas.contains(&r)
            || f.consumed_slices.contains(&r)
        {
            return MaskErrorKind::AliasViolation;
        }
        if matches!(param_ty, SysType::MutSlice(_) | SysType::SoaMut(_))
            && matches!(info.ty, SysType::RoSlice(_) | SysType::SoaRo(_))
        {
            return MaskErrorKind::CapabilityViolation;
        }
        MaskErrorKind::TypeMismatch
    }

    // -----------------------------------------------------------------------
    // AllowedContinuations Computation
    // -----------------------------------------------------------------------

    /// Computes the exact legal next keywords, registers, types, literal classes, and structural
    /// continuations at the current decoder cursor position.
    pub fn allowed_continuations(&self) -> AllowedContinuations {
        let mut out = AllowedContinuations {
            allows_eof: self.is_complete(),
            ..AllowedContinuations::default()
        };

        if self.cursor.in_comment {
            out.slot = "comment".to_string();
            out.allows_newline = true;
            return out;
        }
        if self.cursor.pending_slash {
            out.slot = "comment_start".to_string();
            out.keywords.push("/".to_string());
            return out;
        }

        let toks = self.cursor.line_tokens.as_slice();
        let cur = self.cursor.current_tok.as_str();
        out.allows_newline = self.can_accept("\n");
        out.allows_comment = self.cursor.angle_depth == 0
            && (toks.is_empty() && cur.is_empty() || self.can_accept("//"));

        match &self.phase {
            PhaseState::NeedHeader => {
                out.slot = "header".to_string();
                if toks.is_empty() && "!N2".starts_with(cur) {
                    out.keywords.push("!N2".to_string());
                }
            }
            PhaseState::TopLevel => self.fill_top_level_continuations(toks, cur, &mut out),
            PhaseState::InSchema(sb) => self.fill_schema_continuations(sb, toks, cur, &mut out),
            PhaseState::InFunction(f) => self.fill_fn_continuations(f, toks, cur, &mut out),
        }
        out
    }

    fn fill_top_level_continuations(
        &self,
        toks: &[String],
        cur: &str,
        out: &mut AllowedContinuations,
    ) {
        if toks.is_empty() {
            out.slot = "top_level".to_string();
            for kw in ["fn", "schema", "~"] {
                if kw.starts_with(cur) || (kw == "~" && cur.starts_with('~')) {
                    out.keywords.push(kw.to_string());
                }
            }
            return;
        }
        let head = toks[0].as_str();
        if head.starts_with('~') {
            out.slot = "line_end".to_string();
            return;
        }
        if head == "schema" {
            match toks.len() {
                1 => {
                    out.slot = "schema_align_or_name".to_string();
                    for a in ALIGN_SPECS {
                        if a.starts_with(cur) {
                            out.keywords.push(a.to_string());
                        }
                    }
                    out.allows_identifier = is_valid_ident_prefix(cur);
                }
                2 if parse_align_spec_str(&toks[1]).is_some() => {
                    out.slot = "schema_name".to_string();
                    out.allows_identifier = is_valid_ident_prefix(cur);
                }
                _ => out.slot = "line_end".to_string(),
            }
            return;
        }
        if head == "fn" {
            if toks.len() == 1 {
                out.slot = "fn_name".to_string();
                out.allows_identifier = is_valid_fn_name_prefix(cur);
                return;
            }
            if let Some(arrow_pos) = toks.iter().position(|t| t == "->") {
                if toks.len() == arrow_pos + 1 {
                    out.slot = "ret_type".to_string();
                    out.allowed_types =
                        list_allowed_types_for_slot(&TypeSlot::RetType, &self.decls, cur);
                } else {
                    out.slot = "line_end".to_string();
                }
                return;
            }
            out.slot = "fn_param_or_arrow".to_string();
            if "->".starts_with(cur) {
                out.keywords.push("->".to_string());
            }
            if cur.is_empty() || cur.starts_with('%') {
                out.allows_fresh_register = true;
                if let Some((_, ty_prefix)) = cur.split_once(':') {
                    out.slot = "param_type".to_string();
                    out.allowed_types =
                        list_allowed_types_for_slot(&TypeSlot::ParamType, &self.decls, ty_prefix);
                } else {
                    out.allowed_types =
                        list_allowed_types_for_slot(&TypeSlot::ParamType, &self.decls, "");
                }
            }
        }
    }

    fn fill_schema_continuations(
        &self,
        sb: &SchemaBuilder,
        toks: &[String],
        cur: &str,
        out: &mut AllowedContinuations,
    ) {
        if !toks.is_empty() {
            out.slot = "line_end".to_string();
            return;
        }
        out.slot = "schema_field_or_end".to_string();
        if !sb.fields.is_empty() && "end".starts_with(cur) {
            out.keywords.push("end".to_string());
        }
        if let Some((_, ty_prefix)) = cur.split_once(':') {
            out.slot = "schema_field_type".to_string();
            out.allowed_types =
                list_allowed_types_for_slot(&TypeSlot::Scalar, &self.decls, ty_prefix);
        } else {
            out.allows_identifier = is_valid_ident_prefix(cur);
            out.allowed_types = list_allowed_types_for_slot(&TypeSlot::Scalar, &self.decls, "");
        }
    }

    fn fill_fn_continuations(
        &self,
        f: &FnState,
        toks: &[String],
        cur: &str,
        out: &mut AllowedContinuations,
    ) {
        if toks.is_empty() {
            out.slot = "stmt_head".to_string();
            if !cur.starts_with('%') {
                for kw in self.legal_stmt_head_keywords(f) {
                    if kw.starts_with(cur) {
                        out.keywords.push(kw);
                    }
                }
            }
            if cur.is_empty() || cur.starts_with('%') {
                out.allows_fresh_register = true;
                if let Some((_, ty_prefix)) = cur.split_once(':') {
                    out.slot = "bind_type".to_string();
                    out.allowed_types =
                        list_allowed_types_for_slot(&TypeSlot::BindType, &self.decls, ty_prefix);
                } else {
                    out.allowed_types =
                        list_allowed_types_for_slot(&TypeSlot::BindType, &self.decls, "");
                }
            }
            return;
        }

        let head = toks[0].as_str();
        if head.starts_with('%') {
            self.fill_let_continuations(f, toks, cur, out);
            return;
        }

        match head {
            "end" | "else_br" | "break_loop" | "continue_loop" => {
                out.slot = "line_end".to_string();
            }
            "yield" => {
                if toks.len() == 1 {
                    if let BlockKind::Reduce { acc_type, .. } = f.current_block().kind {
                        self.fill_operand_continuations(
                            f,
                            cur,
                            &OperandExpect::Scalar(acc_type),
                            "yield_operand",
                            out,
                        );
                    }
                } else {
                    out.slot = "line_end".to_string();
                }
            }
            "requires" | "ensures" => {
                self.fill_contract_continuations(f, head == "ensures", toks, cur, out);
            }
            "guard" => match toks.len() {
                1 => {
                    out.slot = "guard_op".to_string();
                    if "<=".starts_with(cur) {
                        out.keywords.push("<=".to_string());
                    }
                }
                2 | 3 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Scalar(ScalarType::Usize),
                    "guard_operand",
                    out,
                ),
                _ => out.slot = "line_end".to_string(),
            },
            "guard_pow2" => {
                if toks.len() == 1 {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::Scalar(ScalarType::Usize),
                        "guard_pow2_operand",
                        out,
                    );
                } else {
                    out.slot = "line_end".to_string();
                }
            }
            "arena_alloc" => {
                let has_align = toks.len() >= 2 && parse_align_spec_str(&toks[1]).is_some();
                let target_idx = if has_align { 2 } else { 1 };
                if toks.len() == 1 {
                    out.slot = "arena_alloc_target".to_string();
                    for a in ALIGN_SPECS {
                        if a.starts_with(cur) {
                            out.keywords.push(a.to_string());
                        }
                    }
                    if cur.is_empty() || cur.starts_with('%') {
                        out.allows_fresh_register = true;
                        let ty_p = cur.split_once(':').map_or("", |(_, t)| t);
                        out.allowed_types = list_allowed_types_for_slot(
                            &TypeSlot::MutSlice(None),
                            &self.decls,
                            ty_p,
                        );
                    }
                } else if toks.len() == target_idx {
                    out.slot = "arena_alloc_target".to_string();
                    out.allows_fresh_register = true;
                    let ty_p = cur.split_once(':').map_or("", |(_, t)| t);
                    out.allowed_types =
                        list_allowed_types_for_slot(&TypeSlot::MutSlice(None), &self.decls, ty_p);
                } else if toks.len() == target_idx + 1 {
                    out.slot = "arena_reg".to_string();
                    out.expected_type = Some(SysType::Arena);
                    out.allowed_registers = filter_regs_by_prefix(
                        f.usable_regs_matching(|_, i| i.ty == SysType::Arena),
                        cur,
                    );
                } else if toks.len() == target_idx + 2 {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::Scalar(ScalarType::Usize),
                        "alloc_count",
                        out,
                    );
                } else {
                    out.slot = "line_end".to_string();
                }
            }
            "own_alloc" => {
                let has_align = toks.len() >= 2 && parse_align_spec_str(&toks[1]).is_some();
                let target_idx = if has_align { 2 } else { 1 };
                if toks.len() == 1 {
                    out.slot = "own_alloc_target".to_string();
                    for a in ALIGN_SPECS {
                        if a.starts_with(cur) {
                            out.keywords.push(a.to_string());
                        }
                    }
                    if cur.is_empty() || cur.starts_with('%') {
                        out.allows_fresh_register = true;
                        let ty_p = cur.split_once(':').map_or("", |(_, t)| t);
                        out.allowed_types = list_allowed_types_for_slot(
                            &TypeSlot::OwnSlice(None),
                            &self.decls,
                            ty_p,
                        );
                    }
                } else if toks.len() == target_idx {
                    out.slot = "own_alloc_target".to_string();
                    out.allows_fresh_register = true;
                    let ty_p = cur.split_once(':').map_or("", |(_, t)| t);
                    out.allowed_types =
                        list_allowed_types_for_slot(&TypeSlot::OwnSlice(None), &self.decls, ty_p);
                } else if toks.len() == target_idx + 1 {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::Scalar(ScalarType::Usize),
                        "alloc_count",
                        out,
                    );
                } else {
                    out.slot = "line_end".to_string();
                }
            }
            "own_ro" | "own_mut" => {
                let is_mut = head == "own_mut";
                match toks.len() {
                    1 => {
                        out.slot = format!("{head}_target");
                        out.allows_fresh_register = true;
                        let elems: ScalarSet = f
                            .usable_live_owners(None, Some(is_mut))
                            .into_iter()
                            .filter_map(|(_, ty)| ty.own_elem())
                            .collect();
                        let slot = if is_mut {
                            TypeSlot::MutSlice(Some(elems))
                        } else {
                            TypeSlot::RoSlice(Some(elems))
                        };
                        let ty_p = cur.split_once(':').map_or("", |(_, t)| t);
                        out.allowed_types = list_allowed_types_for_slot(&slot, &self.decls, ty_p);
                    }
                    2 => {
                        out.slot = "owner_reg".to_string();
                        if let Some((_, elem_ty)) = parse_typed_slice_target(&toks[1], is_mut) {
                            out.expected_type = Some(SysType::Own(elem_ty));
                            out.allowed_registers = filter_regs_by_prefix(
                                f.usable_live_owners(Some(elem_ty), Some(is_mut)),
                                cur,
                            );
                        }
                    }
                    _ => out.slot = "line_end".to_string(),
                }
            }
            "own_move" => match toks.len() {
                1 => {
                    out.slot = "own_move_target".to_string();
                    out.allows_fresh_register = true;
                    let elems: ScalarSet = f
                        .usable_live_owners(None, None)
                        .into_iter()
                        .filter_map(|(_, ty)| ty.own_elem())
                        .collect();
                    let ty_p = cur.split_once(':').map_or("", |(_, t)| t);
                    out.allowed_types = list_allowed_types_for_slot(
                        &TypeSlot::OwnSlice(Some(elems)),
                        &self.decls,
                        ty_p,
                    );
                }
                2 => {
                    out.slot = "owner_reg".to_string();
                    if let Some((_, elem_ty)) = parse_typed_own_target(&toks[1]) {
                        out.expected_type = Some(SysType::Own(elem_ty));
                        out.allowed_registers =
                            filter_regs_by_prefix(f.usable_live_owners(Some(elem_ty), None), cur);
                    }
                }
                _ => out.slot = "line_end".to_string(),
            },
            "own_free" => {
                if toks.len() == 1 {
                    out.slot = "owner_reg".to_string();
                    out.allowed_registers =
                        filter_regs_by_prefix(f.usable_live_owners(None, None), cur);
                } else {
                    out.slot = "line_end".to_string();
                }
            }
            "split_mut" => match toks.len() {
                1 => {
                    out.slot = "split_mut_slice".to_string();
                    out.allowed_registers =
                        filter_regs_by_prefix(f.usable_slice_regs(None, true), cur);
                }
                2 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Scalar(ScalarType::Usize),
                    "split_mid",
                    out,
                ),
                3 => {
                    out.slot = "arrow".to_string();
                    if "->".starts_with(cur) {
                        out.keywords.push("->".to_string());
                    }
                }
                4 | 5 => {
                    out.slot = "fresh_reg".to_string();
                    out.allows_fresh_register = true;
                }
                _ => out.slot = "line_end".to_string(),
            },
            "col_ro" | "col_mut" => {
                let is_mut = head == "col_mut";
                match toks.len() {
                    1 => {
                        out.slot = format!("{head}_target");
                        out.allows_fresh_register = true;
                        let elems = self.eligible_soa_column_types(f, is_mut);
                        let slot = if is_mut {
                            TypeSlot::MutSlice(Some(elems))
                        } else {
                            TypeSlot::RoSlice(Some(elems))
                        };
                        let ty_p = cur.split_once(':').map_or("", |(_, t)| t);
                        out.allowed_types = list_allowed_types_for_slot(&slot, &self.decls, ty_p);
                    }
                    2 => {
                        out.slot = "soa_table_reg".to_string();
                        if let Some((_, elem_ty)) = parse_typed_slice_target(&toks[1], is_mut) {
                            out.allowed_registers = filter_regs_by_prefix(
                                self.eligible_soa_tables_for_elem(f, elem_ty, is_mut),
                                cur,
                            );
                        }
                    }
                    3 => {
                        out.slot = "schema_field".to_string();
                        if let (Some((_, elem_ty)), Some(tbl_reg)) = (
                            parse_typed_slice_target(&toks[1], is_mut),
                            parse_canonical_reg_id(&toks[2]),
                        ) {
                            for fld in self.eligible_soa_fields(f, tbl_reg, elem_ty, is_mut) {
                                if fld.starts_with(cur) {
                                    out.keywords.push(fld);
                                }
                            }
                        }
                    }
                    _ => out.slot = "line_end".to_string(),
                }
            }
            "try_ret" => {
                if let SysType::Res(_, fn_err) = f.ret_type {
                    match toks.len() {
                        1 => {
                            out.slot = "try_ret_target".to_string();
                            out.allows_fresh_register = true;
                            let ok_tys: ScalarSet = f
                                .registers
                                .values()
                                .filter_map(|i| match i.ty {
                                    SysType::Res(o, e) if e == fn_err => Some(o),
                                    _ => None,
                                })
                                .collect();
                            let ty_p = cur.split_once(':').map_or("", |(_, t)| t);
                            out.allowed_types = list_allowed_types_for_slot(
                                &TypeSlot::ScalarSet(ok_tys),
                                &self.decls,
                                ty_p,
                            );
                        }
                        2 => {
                            out.slot = "try_ret_res".to_string();
                            if let Some((_, dst_ty)) = parse_typed_scalar_target(&toks[1]) {
                                let exp = SysType::Res(dst_ty, fn_err);
                                out.expected_type = Some(exp.clone());
                                out.allowed_registers =
                                    filter_regs_by_prefix(f.usable_value_regs(&exp), cur);
                            }
                        }
                        _ => out.slot = "line_end".to_string(),
                    }
                }
            }
            "call" => self.fill_call_continuations(f, &toks[1..], cur, &SysType::Void, out),
            "var" => match toks.len() {
                1 => {
                    out.slot = "var_target".to_string();
                    out.allows_fresh_register = true;
                    let ty_p = cur.split_once(':').map_or("", |(_, t)| t);
                    out.allowed_types =
                        list_allowed_types_for_slot(&TypeSlot::ValueType, &self.decls, ty_p);
                }
                2 => {
                    out.slot = "assign_eq".to_string();
                    if "=".starts_with(cur) {
                        out.keywords.push("=".to_string());
                    }
                }
                3 => {
                    if let Some((_, ty)) = parse_typed_any_target(&toks[1]) {
                        self.fill_operand_continuations(
                            f,
                            cur,
                            &OperandExpect::Value(ty),
                            "var_init",
                            out,
                        );
                    }
                }
                _ => out.slot = "line_end".to_string(),
            },
            "set" => match toks.len() {
                1 => {
                    out.slot = "set_target".to_string();
                    out.allowed_registers =
                        filter_regs_by_prefix(f.usable_regs_matching(|_, info| info.mutable), cur);
                }
                2 => {
                    out.slot = "assign_eq".to_string();
                    if "=".starts_with(cur) {
                        out.keywords.push("=".to_string());
                    }
                }
                3 => {
                    if let Some(reg) = parse_canonical_reg_id(&toks[1]) {
                        if let Some(info) = f.registers.get(&reg) {
                            self.fill_operand_continuations(
                                f,
                                cur,
                                &OperandExpect::Value(info.ty.clone()),
                                "set_value",
                                out,
                            );
                        }
                    }
                }
                _ => out.slot = "line_end".to_string(),
            },
            "st" => match toks.len() {
                1 => {
                    out.slot = "store_slice".to_string();
                    out.allowed_registers =
                        filter_regs_by_prefix(f.usable_slice_regs(None, true), cur);
                }
                2 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Scalar(ScalarType::Usize),
                    "store_index",
                    out,
                ),
                3 => {
                    if let Some(sreg) = parse_canonical_reg_id(&toks[1]) {
                        if let Some(elem) = f.registers.get(&sreg).and_then(|i| i.ty.slice_elem()) {
                            self.fill_operand_continuations(
                                f,
                                cur,
                                &OperandExpect::Scalar(elem),
                                "store_value",
                                out,
                            );
                        }
                    }
                }
                _ => out.slot = "line_end".to_string(),
            },
            "v_store" => match toks.len() {
                1 => {
                    out.slot = "v_store_slice".to_string();
                    out.allowed_registers = filter_regs_by_prefix(self.legal_vstore_slices(f), cur);
                }
                2 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Scalar(ScalarType::Usize),
                    "v_store_index",
                    out,
                ),
                3 => {
                    out.slot = "v_store_vec".to_string();
                    if let Some(sreg) = parse_canonical_reg_id(&toks[1]) {
                        if let Some(elem) = f.registers.get(&sreg).and_then(|i| i.ty.slice_elem()) {
                            out.allowed_registers = filter_regs_by_prefix(
                                f.usable_regs_matching(
                                    |_, i| matches!(i.ty, SysType::Vec(e, _) if e == elem),
                                ),
                                cur,
                            );
                        }
                    }
                }
                _ => out.slot = "line_end".to_string(),
            },
            "prefetch" => match toks.len() {
                1 => {
                    out.slot = "prefetch_slice".to_string();
                    out.allowed_registers =
                        filter_regs_by_prefix(f.usable_slice_regs(None, false), cur);
                }
                2 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Scalar(ScalarType::Usize),
                    "prefetch_index",
                    out,
                ),
                _ => out.slot = "line_end".to_string(),
            },
            "for_range" | "par_for" => match toks.len() {
                1 => {
                    out.slot = "loop_idx_reg".to_string();
                    out.allows_fresh_register = true;
                }
                2 | 3 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Scalar(ScalarType::Usize),
                    "loop_bound",
                    out,
                ),
                _ => out.slot = "line_end".to_string(),
            },
            "while_lt" => match toks.len() {
                1 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::AnyNumericScalar,
                    "while_lhs",
                    out,
                ),
                2 => {
                    let first = classify_first_cmp_op(f, &toks[1]);
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::WhileSecond(first),
                        "while_rhs",
                        out,
                    );
                }
                _ => out.slot = "line_end".to_string(),
            },
            "if_cond" => {
                if toks.len() == 1 {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::Scalar(ScalarType::Bool),
                        "if_cond_operand",
                        out,
                    );
                } else {
                    out.slot = "line_end".to_string();
                }
            }
            "ret" => {
                if toks.len() == 1 && !matches!(f.ret_type, SysType::Void) {
                    match &f.ret_type {
                        SysType::Scalar(s) => self.fill_operand_continuations(
                            f,
                            cur,
                            &OperandExpect::Scalar(*s),
                            "ret_operand",
                            out,
                        ),
                        SysType::Res(_, _) => self.fill_operand_continuations(
                            f,
                            cur,
                            &OperandExpect::Value(f.ret_type.clone()),
                            "ret_operand",
                            out,
                        ),
                        SysType::Own(elem) => {
                            out.slot = "ret_operand".to_string();
                            out.expected_type = Some(f.ret_type.clone());
                            out.allowed_registers =
                                filter_regs_by_prefix(self.legal_ret_own_regs(f, *elem), cur);
                        }
                        _ => {}
                    }
                } else {
                    out.slot = "line_end".to_string();
                }
            }
            _ => {}
        }
    }

    fn fill_contract_continuations(
        &self,
        f: &FnState,
        is_ensures: bool,
        toks: &[String],
        cur: &str,
        out: &mut AllowedContinuations,
    ) {
        match toks.len() {
            1 => {
                out.slot = "contract_op".to_string();
                for op in CONTRACT_CMPS.iter().chain(std::iter::once(&"pow2")) {
                    if op.starts_with(cur) {
                        out.keywords.push((*op).to_string());
                    }
                }
            }
            2 | 3 => {
                if toks.len() == 3 && toks[1] == "pow2" {
                    out.slot = "line_end".to_string();
                    return;
                }
                let must_be_ret = is_ensures
                    && (toks[1] == "pow2"
                        || (toks.len() == 3 && toks[2] != "ret" && toks[2] != "len(ret)"));
                out.slot = "contract_expr".to_string();
                if is_ensures
                    && f.ret_type == SysType::Scalar(ScalarType::Usize)
                    && "ret".starts_with(cur)
                {
                    out.keywords.push("ret".to_string());
                }
                if is_ensures
                    && matches!(f.ret_type, SysType::Own(_))
                    && "len(ret)".starts_with(cur)
                {
                    out.keywords.push("len(ret)".to_string());
                }
                if !must_be_ret {
                    let usize_params: Vec<(u32, SysType)> = f
                        .params
                        .iter()
                        .filter(|(_, ty)| *ty == SysType::Scalar(ScalarType::Usize))
                        .cloned()
                        .collect();
                    out.allowed_registers = filter_regs_by_prefix(usize_params, cur);
                    for (r, ty) in &f.params {
                        if ty.has_len() {
                            let s = format!("len(%{r})");
                            if s.starts_with(cur) {
                                out.keywords.push(s);
                            }
                        }
                    }
                    out.allows_int_literal = cur.is_empty() || is_valid_u64_lit_prefix(cur);
                }
            }
            _ => out.slot = "line_end".to_string(),
        }
    }

    fn fill_call_continuations(
        &self,
        f: &FnState,
        after_call: &[String],
        cur: &str,
        expected_ret: &SysType,
        out: &mut AllowedContinuations,
    ) {
        if after_call.is_empty() {
            out.slot = "callee".to_string();
            out.expected_type = Some(expected_ret.clone());
            for name in self.legal_callees(f, expected_ret) {
                if name.starts_with(cur) {
                    out.keywords.push(name);
                }
            }
            return;
        }
        let Some(sig) = self.decls.functions.get(&after_call[0]) else {
            return;
        };
        let arg_idx = after_call.len() - 1;
        if arg_idx >= sig.params.len() {
            out.slot = "line_end".to_string();
            return;
        }
        let tracker = self.build_call_arg_tracker(f, sig, &after_call[1..]);
        let (_, param_ty) = &sig.params[arg_idx];
        match param_ty {
            SysType::Scalar(s) => {
                self.fill_operand_continuations(f, cur, &OperandExpect::Scalar(*s), "call_arg", out)
            }
            SysType::Res(_, _) => self.fill_operand_continuations(
                f,
                cur,
                &OperandExpect::Value(param_ty.clone()),
                "call_arg",
                out,
            ),
            _ => {
                out.slot = "call_arg".to_string();
                out.expected_type = Some(param_ty.clone());
                out.allowed_registers = filter_regs_by_prefix(
                    self.legal_call_capability_regs(f, param_ty, &tracker),
                    cur,
                );
            }
        }
    }

    fn fill_let_continuations(
        &self,
        f: &FnState,
        toks: &[String],
        cur: &str,
        out: &mut AllowedContinuations,
    ) {
        let Some((_, dst_ty)) = parse_typed_any_target(&toks[0]) else {
            return;
        };
        if toks.len() == 1 {
            out.slot = "assign_eq".to_string();
            if "=".starts_with(cur) {
                out.keywords.push("=".to_string());
            }
            return;
        }
        if toks.len() == 2 {
            out.slot = "rhs_op".to_string();
            out.expected_type = Some(dst_ty.clone());
            for op in self.legal_rhs_opcodes(f, &dst_ty) {
                if op.starts_with(cur) {
                    out.keywords.push(op);
                }
            }
            return;
        }

        let op = toks[2].as_str();
        let prev_args = &toks[3..];
        let arg_pos = prev_args.len();

        match op {
            "const" if arg_pos == 0 => self.fill_operand_continuations(
                f,
                cur,
                &OperandExpect::Value(dst_ty),
                "operand",
                out,
            ),
            "len" if arg_pos == 0 => {
                out.slot = "len_buffer".to_string();
                out.allowed_registers = filter_regs_by_prefix(f.usable_len_regs(), cur);
            }
            "mul_checked" if arg_pos < 2 => self.fill_operand_continuations(
                f,
                cur,
                &OperandExpect::Scalar(ScalarType::Usize),
                "operand",
                out,
            ),
            op if (BIN_ARITH_OPS.contains(&op)
                || BIN_BITWISE_OPS.contains(&op)
                || BIN_INT_ONLY_OPS.contains(&op)
                || BIN_FLOAT_ONLY_OPS.contains(&op))
                && arg_pos < 2 =>
            {
                if let SysType::Scalar(s) = dst_ty {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::Scalar(s),
                        "operand",
                        out,
                    );
                }
            }
            "fma" | "clamp" if arg_pos < 3 => {
                if let SysType::Scalar(s) = dst_ty {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::Scalar(s),
                        "operand",
                        out,
                    );
                }
            }
            "sel" => match arg_pos {
                0 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Scalar(ScalarType::Bool),
                    "sel_cond",
                    out,
                ),
                1 | 2 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Value(dst_ty),
                    "operand",
                    out,
                ),
                _ => out.slot = "line_end".to_string(),
            },
            "not" | "neg" | "abs" | "sqrt" | "sin" | "cos" | "tanh" | "exp" | "floor" | "bswap"
            | "bitrev"
                if arg_pos == 0 =>
            {
                if let SysType::Scalar(s) = dst_ty {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::Scalar(s),
                        "operand",
                        out,
                    );
                }
            }
            "popcnt" if arg_pos == 0 => self.fill_operand_continuations(
                f,
                cur,
                &OperandExpect::AnyIntScalar,
                "operand",
                out,
            ),
            "clz" | "ctz" if arg_pos == 0 => {
                if let SysType::Scalar(s) = dst_ty {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::IntScalarForTarget(s),
                        "operand",
                        out,
                    );
                }
            }
            op if CMP_OPS.contains(&op) => match arg_pos {
                0 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::AnyScalar,
                    "cmp_lhs",
                    out,
                ),
                1 => {
                    let first = classify_first_cmp_op(f, &prev_args[0]);
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::CmpSecond(first),
                        "cmp_rhs",
                        out,
                    );
                }
                _ => out.slot = "line_end".to_string(),
            },
            "cast" => match arg_pos {
                0 => {
                    out.slot = "cast_type".to_string();
                    if let SysType::Scalar(s) = dst_ty {
                        out.expected_type = Some(dst_ty);
                        if s.name().starts_with(cur) {
                            out.keywords.push(s.name().to_string());
                            out.allowed_types.push(s.name().to_string());
                        }
                    }
                }
                1 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::AnyScalar,
                    "cast_src",
                    out,
                ),
                _ => out.slot = "line_end".to_string(),
            },
            "ld" => match arg_pos {
                0 => {
                    out.slot = "ld_slice".to_string();
                    if let SysType::Scalar(s) = dst_ty {
                        out.allowed_registers =
                            filter_regs_by_prefix(f.usable_slice_regs(Some(s), false), cur);
                    }
                }
                1 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Scalar(ScalarType::Usize),
                    "ld_index",
                    out,
                ),
                _ => out.slot = "line_end".to_string(),
            },
            "q8_ld" => match arg_pos {
                0 => {
                    out.slot = "cell_ref".to_string();
                    for id in self.decls.cells.keys() {
                        let s = format!("~{id}");
                        if s.starts_with(cur) {
                            out.keywords.push(s);
                        }
                    }
                }
                1 | 2 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Scalar(ScalarType::Usize),
                    "q8_coord",
                    out,
                ),
                _ => out.slot = "line_end".to_string(),
            },
            "v_splat" => {
                if let Some((elem, lanes)) = dst_ty.vec_spec() {
                    match arg_pos {
                        0 => {
                            out.slot = "v_splat_type".to_string();
                            if elem.name().starts_with(cur) {
                                out.keywords.push(elem.name().to_string());
                                out.allowed_types.push(elem.name().to_string());
                            }
                        }
                        1 => {
                            out.slot = "v_splat_lanes".to_string();
                            let ls = lanes.to_string();
                            if ls.starts_with(cur) {
                                out.keywords.push(ls);
                            }
                        }
                        2 => self.fill_operand_continuations(
                            f,
                            cur,
                            &OperandExpect::Scalar(elem),
                            "v_splat_value",
                            out,
                        ),
                        _ => out.slot = "line_end".to_string(),
                    }
                }
            }
            "v_load" => {
                if let Some((elem, _)) = dst_ty.vec_spec() {
                    match arg_pos {
                        0 => {
                            out.slot = "v_load_slice".to_string();
                            out.allowed_registers =
                                filter_regs_by_prefix(f.usable_slice_regs(Some(elem), false), cur);
                        }
                        1 => self.fill_operand_continuations(
                            f,
                            cur,
                            &OperandExpect::Scalar(ScalarType::Usize),
                            "v_load_index",
                            out,
                        ),
                        _ => out.slot = "line_end".to_string(),
                    }
                }
            }
            op if (SIMD_BIN_ARITH_OPS.contains(&op) || SIMD_BIN_BIT_OPS.contains(&op))
                && arg_pos < 2 =>
            {
                self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Value(dst_ty),
                    "simd_operand",
                    out,
                );
            }
            "v_fma" if arg_pos < 3 => {
                self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Value(dst_ty),
                    "simd_operand",
                    out,
                );
            }
            op if SIMD_CMP_OPS.contains(&op) => {
                if let Some((mask_elem, lanes)) = dst_ty.vec_spec() {
                    match arg_pos {
                        0 => {
                            out.slot = "v_cmp_lhs".to_string();
                            out.allowed_registers = filter_regs_by_prefix(
                                f.usable_regs_matching(|_, i| {
                                    matches!(
                                        i.ty,
                                        SysType::Vec(e, l) if l == lanes && e.simd_mask_elem() == Some(mask_elem)
                                    )
                                }),
                                cur,
                            );
                        }
                        1 => {
                            if let Some(lhs_reg) = parse_canonical_reg_id(&prev_args[0]) {
                                if let Some(info) = f.registers.get(&lhs_reg) {
                                    self.fill_operand_continuations(
                                        f,
                                        cur,
                                        &OperandExpect::Value(info.ty.clone()),
                                        "v_cmp_rhs",
                                        out,
                                    );
                                }
                            }
                        }
                        _ => out.slot = "line_end".to_string(),
                    }
                }
            }
            "v_select" => {
                if let Some((elem, lanes)) = dst_ty.vec_spec() {
                    if let Some(mask_elem) = elem.simd_mask_elem() {
                        match arg_pos {
                            0 => self.fill_operand_continuations(
                                f,
                                cur,
                                &OperandExpect::Value(SysType::Vec(mask_elem, lanes)),
                                "v_select_mask",
                                out,
                            ),
                            1 | 2 => self.fill_operand_continuations(
                                f,
                                cur,
                                &OperandExpect::Value(dst_ty),
                                "simd_operand",
                                out,
                            ),
                            _ => out.slot = "line_end".to_string(),
                        }
                    }
                }
            }
            op if SIMD_RED_OPS.contains(&op) && arg_pos == 0 => {
                out.slot = "v_reduce_vec".to_string();
                if let SysType::Scalar(elem) = dst_ty {
                    out.allowed_registers = filter_regs_by_prefix(
                        f.usable_regs_matching(
                            |_, i| matches!(i.ty, SysType::Vec(e, _) if e == elem),
                        ),
                        cur,
                    );
                }
            }
            "v_extract" => {
                if let SysType::Scalar(elem) = dst_ty {
                    match arg_pos {
                        0 => {
                            out.slot = "v_extract_vec".to_string();
                            out.allowed_registers = filter_regs_by_prefix(
                                f.usable_regs_matching(
                                    |_, i| matches!(i.ty, SysType::Vec(e, _) if e == elem),
                                ),
                                cur,
                            );
                        }
                        1 => {
                            out.slot = "v_extract_lane".to_string();
                            if let Some(vec_reg) = parse_canonical_reg_id(&prev_args[0]) {
                                if let Some((_, lanes)) =
                                    f.registers.get(&vec_reg).and_then(|i| i.ty.vec_spec())
                                {
                                    for l in 0..lanes {
                                        let ls = l.to_string();
                                        if ls.starts_with(cur) {
                                            out.keywords.push(ls);
                                        }
                                    }
                                }
                            }
                        }
                        _ => out.slot = "line_end".to_string(),
                    }
                }
            }
            "v_shuffle" => match arg_pos {
                0 | 1 => self.fill_operand_continuations(
                    f,
                    cur,
                    &OperandExpect::Value(dst_ty),
                    "simd_operand",
                    out,
                ),
                _ => {
                    out.slot = "v_shuffle_mask".to_string();
                    out.allows_int_literal = true;
                }
            },
            "ok" if arg_pos == 0 => {
                if let SysType::Res(ok_ty, _) = dst_ty {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::Scalar(ok_ty),
                        "ok_operand",
                        out,
                    );
                }
            }
            "err" if arg_pos == 0 => {
                if let SysType::Res(_, err_ty) = dst_ty {
                    self.fill_operand_continuations(
                        f,
                        cur,
                        &OperandExpect::Scalar(err_ty),
                        "err_operand",
                        out,
                    );
                }
            }
            "is_ok" if arg_pos == 0 => {
                out.slot = "res_reg".to_string();
                out.allowed_registers = filter_regs_by_prefix(
                    f.usable_regs_matching(|_, i| matches!(i.ty, SysType::Res(_, _))),
                    cur,
                );
            }
            "unwrap_ok" if arg_pos == 0 => {
                out.slot = "res_reg".to_string();
                if let SysType::Scalar(t) = dst_ty {
                    out.allowed_registers = filter_regs_by_prefix(
                        f.usable_regs_matching(|_, i| matches!(i.ty, SysType::Res(o, _) if o == t)),
                        cur,
                    );
                }
            }
            "unwrap_err" if arg_pos == 0 => {
                out.slot = "res_reg".to_string();
                if let SysType::Scalar(t) = dst_ty {
                    out.allowed_registers = filter_regs_by_prefix(
                        f.usable_regs_matching(|_, i| matches!(i.ty, SysType::Res(_, e) if e == t)),
                        cur,
                    );
                }
            }
            "call" => self.fill_call_continuations(f, prev_args, cur, &dst_ty, out),
            "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor" => {
                if let SysType::Scalar(acc_s) = dst_ty {
                    match arg_pos {
                        0 => self.fill_operand_continuations(
                            f,
                            cur,
                            &OperandExpect::Scalar(acc_s),
                            "reduce_init",
                            out,
                        ),
                        1 => self.fill_operand_continuations(
                            f,
                            cur,
                            &OperandExpect::Scalar(ScalarType::Usize),
                            "reduce_count",
                            out,
                        ),
                        2 => {
                            out.slot = "reduce_idx_reg".to_string();
                            out.allows_fresh_register = true;
                        }
                        _ => out.slot = "line_end".to_string(),
                    }
                }
            }
            _ => out.slot = "line_end".to_string(),
        }
    }

    fn fill_operand_continuations(
        &self,
        f: &FnState,
        cur: &str,
        expect: &OperandExpect,
        slot_name: &str,
        out: &mut AllowedContinuations,
    ) {
        out.slot = slot_name.to_string();
        out.allowed_registers = filter_regs_by_prefix(self.legal_operand_registers(f, expect), cur);

        match expect {
            OperandExpect::Scalar(s) => {
                out.expected_type = Some(SysType::Scalar(*s));
                fill_scalar_literal_flags(*s, cur, out);
            }
            OperandExpect::Value(ty) => {
                out.expected_type = Some(ty.clone());
                if let SysType::Scalar(s) = *ty {
                    fill_scalar_literal_flags(s, cur, out);
                }
            }
            OperandExpect::AnyScalar => {
                if cur.is_empty() || !cur.starts_with('%') {
                    out.allows_int_literal = is_valid_int_lit_prefix(cur, true, true);
                    out.allows_negative_int_literal = is_valid_int_lit_prefix(cur, true, false);
                    out.allows_float_literal = is_valid_float_lit_prefix(cur);
                    out.allows_bool_literal = "true".starts_with(cur) || "false".starts_with(cur);
                    if out.allows_bool_literal {
                        for b in ["true", "false"] {
                            if b.starts_with(cur) {
                                out.keywords.push(b.to_string());
                            }
                        }
                    }
                }
            }
            OperandExpect::AnyNumericScalar => {
                if cur.is_empty() || !cur.starts_with('%') {
                    out.allows_int_literal = is_valid_int_lit_prefix(cur, true, true);
                    out.allows_negative_int_literal = is_valid_int_lit_prefix(cur, true, false);
                    out.allows_float_literal = is_valid_float_lit_prefix(cur);
                }
            }
            OperandExpect::AnyIntScalar => {
                if cur.is_empty() || !cur.starts_with('%') {
                    out.allows_int_literal = is_valid_int_lit_prefix(cur, true, true);
                    out.allows_negative_int_literal = is_valid_int_lit_prefix(cur, true, false);
                }
            }
            OperandExpect::IntScalarForTarget(t) => {
                fill_scalar_literal_flags(*t, cur, out);
            }
            OperandExpect::CmpSecond(first) => match first {
                FirstCmpOp::Reg(s) => {
                    out.expected_type = Some(SysType::Scalar(*s));
                    fill_scalar_literal_flags(*s, cur, out);
                }
                FirstCmpOp::BoolLit => {
                    out.expected_type = Some(SysType::Scalar(ScalarType::Bool));
                    fill_scalar_literal_flags(ScalarType::Bool, cur, out);
                }
                FirstCmpOp::UIntLit => {
                    out.expected_type = Some(SysType::Scalar(ScalarType::U128));
                    fill_scalar_literal_flags(ScalarType::U128, cur, out);
                }
                FirstCmpOp::IntLit(_) => {
                    if cur.is_empty() || !cur.starts_with('%') {
                        out.allows_int_literal = is_valid_int_lit_prefix(cur, true, false);
                        out.allows_negative_int_literal = out.allows_int_literal;
                    }
                }
                FirstCmpOp::FloatLit => {}
            },
            OperandExpect::WhileSecond(first) => match first {
                FirstCmpOp::Reg(s) => {
                    out.expected_type = Some(SysType::Scalar(*s));
                    fill_scalar_literal_flags(*s, cur, out);
                }
                FirstCmpOp::UIntLit => {
                    out.expected_type = Some(SysType::Scalar(ScalarType::U128));
                    fill_scalar_literal_flags(ScalarType::U128, cur, out);
                }
                FirstCmpOp::IntLit(v) if *v >= 0 && *v <= i128::from(u64::MAX) => {
                    fill_scalar_literal_flags(ScalarType::Usize, cur, out);
                }
                FirstCmpOp::IntLit(_) | FirstCmpOp::FloatLit | FirstCmpOp::BoolLit => {}
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Standalone Pure Helpers
// ---------------------------------------------------------------------------

fn filter_regs_by_prefix(regs: Vec<(u32, SysType)>, cur: &str) -> Vec<(u32, SysType)> {
    if cur.is_empty() {
        return regs;
    }
    regs.into_iter()
        .filter(|(r, _)| reg_matches_prefix(*r, cur))
        .collect()
}

fn fill_scalar_literal_flags(s: ScalarType, cur: &str, out: &mut AllowedContinuations) {
    if cur.starts_with('%') {
        return;
    }
    if s == ScalarType::Bool {
        for b in ["true", "false"] {
            if b.starts_with(cur) {
                out.keywords.push(b.to_string());
                out.allows_bool_literal = true;
            }
        }
    } else if s.is_float() {
        out.allows_float_literal = is_valid_float_lit_prefix(cur);
    } else if s.is_integer() {
        let neg = s.is_signed_int();
        let u128_ok = s == ScalarType::U128;
        out.allows_int_literal = is_valid_int_lit_prefix(cur, neg, u128_ok);
        out.allows_negative_int_literal = neg && is_valid_int_lit_prefix(cur, true, false);
    }
}

fn collect_header_param_regs(param_toks: &[String]) -> BTreeSet<u32> {
    let mut set = BTreeSet::new();
    for t in param_toks {
        if let Some((reg_part, _)) = t.split_once(':') {
            if let Some(id) = parse_canonical_reg_id(reg_part) {
                set.insert(id);
            }
        }
    }
    set
}

fn parse_typed_any_target(tok: &str) -> Option<(u32, SysType)> {
    let (reg_part, ty_part) = tok.split_once(':')?;
    let reg = parse_canonical_reg_id(reg_part)?;
    let ty = SysType::parse(ty_part)?;
    Some((reg, ty))
}

fn parse_typed_scalar_target(tok: &str) -> Option<(u32, ScalarType)> {
    let (reg_part, ty_part) = tok.split_once(':')?;
    let reg = parse_canonical_reg_id(reg_part)?;
    let ty = ScalarType::parse(ty_part)?;
    Some((reg, ty))
}

fn parse_typed_slice_target(tok: &str, is_mut: bool) -> Option<(u32, ScalarType)> {
    let (reg, ty) = parse_typed_any_target(tok)?;
    match (ty, is_mut) {
        (SysType::MutSlice(t), true) | (SysType::RoSlice(t), false) => Some((reg, t)),
        _ => None,
    }
}

fn parse_typed_own_target(tok: &str) -> Option<(u32, ScalarType)> {
    let (reg, ty) = parse_typed_any_target(tok)?;
    match ty {
        SysType::Own(t) => Some((reg, t)),
        _ => None,
    }
}

fn classify_first_cmp_op(f: &FnState, tok: &str) -> FirstCmpOp {
    match parse_operand_token(tok) {
        Some(Operand::Reg(r)) => match f.registers.get(&r).map(|i| &i.ty) {
            Some(SysType::Scalar(s)) => FirstCmpOp::Reg(*s),
            _ => FirstCmpOp::IntLit(0),
        },
        Some(Operand::BoolLit(_)) => FirstCmpOp::BoolLit,
        Some(Operand::UIntLit(_)) => FirstCmpOp::UIntLit,
        Some(Operand::IntLit(v)) => FirstCmpOp::IntLit(v),
        Some(Operand::FloatLit(_)) => FirstCmpOp::FloatLit,
        None => FirstCmpOp::IntLit(0),
    }
}

fn apply_call_effects(f: &mut FnState, sig: &FnSigInfo, args: &[String]) {
    for (arg_s, (_, pty)) in args.iter().zip(sig.params.iter()) {
        let Some(r) = parse_canonical_reg_id(arg_s) else {
            continue;
        };
        match pty {
            SysType::RoSlice(_) | SysType::MutSlice(_) => {
                f.mark_slice_used(r);
            }
            SysType::Own(_) => {
                f.revoke_owner_borrows(r, false);
                f.live_owners.remove(&r);
                if let Some(info) = f.registers.get_mut(&r) {
                    info.moved_or_freed = true;
                }
            }
            _ => {}
        }
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    out.push_str(&escape_json_str(s));
    out.push('"');
}

fn push_json_opt_str(out: &mut String, opt: Option<&str>) {
    match opt {
        Some(s) => push_json_str(out, s),
        None => out.push_str("null"),
    }
}
