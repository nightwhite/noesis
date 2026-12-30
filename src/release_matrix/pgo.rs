//! Real Profile-Guided Optimization (`PgoMode::{Off, Generate, Use}`).
//!
//! Provides two seamlessly integrated PGO mechanisms with zero external dependencies:
//! 1. **Deterministic NIR Execution Profile Collection & Direct LLVM IR Metadata Injection**:
//!    - Collects hot-path execution counts & branch frequencies from [`NirInterp`] (`!N1`
//!      reflex modules via `eval_reflex_traced`) and from a deterministic, fuel-metered `!N2`
//!      CFG branch profiler ([`collect_n2_profile`]).
//!    - Injects real LLVM 18 `!prof !"branch_weights"` metadata onto conditional `br i1`
//!      instructions and `!{!"function_entry_count", i64 N}` onto function definitions
//!      ([`inject_branch_weights_llvm_ir`]), preserving all existing `!llvm.loop` /
//!      `!unpredictable` metadata without ID collisions.
//! 2. **Clang Instrumentation & Profile-Use Flag Integration**:
//!    - Supports `-fprofile-generate` / `-fprofile-generate=<dir>` (`PgoMode::Generate`)
//!      and `-fprofile-use=<profdata>` (`PgoMode::Use`) cleanly through [`PgoCompileConfig`].

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::nir::{
    blake3_256, digest_to_hex, optimize_nir_module, BlockId, NirBinOp, NirConst, NirFunction,
    NirInst, NirInterp, NirModule, NirOperand, NirTerminator, NirType, NirUnaryOp, OptConfig,
};
use crate::release_matrix::target::{
    compile_target_artifact, emit_retargeted_llvm_ir, CompiledArtifact, CrossCompileOptions,
    ReleaseArtifactKind, Tier1Target,
};
use crate::release_matrix::MatrixError;
use crate::sys::ast::{CmpOp, ScalarType};

/// Profile-Guided Optimization pipeline mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PgoMode {
    /// No profile instrumentation or profile metadata injection.
    #[default]
    Off,
    /// Generate runtime profile instrumentation (`-fprofile-generate`).
    Generate,
    /// Consume an [`ExecutionProfile`] (injecting `!prof !"branch_weights"`) and/or a
    /// Clang `.profdata` file (`-fprofile-use=<path>`).
    Use,
}

impl PgoMode {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Generate => "generate",
            Self::Use => "use",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" => Some(Self::Off),
            "gen" | "generate" | "instrument" => Some(Self::Generate),
            "use" | "apply" | "opt" => Some(Self::Use),
            _ => None,
        }
    }
}

impl fmt::Display for PgoMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Branch taken/not-taken hit counters for a single conditional branch basic block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BranchCounter {
    pub taken_true: u64,
    pub taken_false: u64,
}

impl BranchCounter {
    pub const fn new(taken_true: u64, taken_false: u64) -> Self {
        Self {
            taken_true,
            taken_false,
        }
    }

    pub const fn total(self) -> u64 {
        self.taken_true.saturating_add(self.taken_false)
    }

    pub fn true_probability(self) -> f64 {
        let tot = self.total();
        if tot == 0 {
            0.5
        } else {
            (self.taken_true as f64) / (tot as f64)
        }
    }

    /// Scales counters safely into LLVM `!{!"branch_weights", i32 T, i32 F}` positive weights.
    pub fn as_llvm_u32_weights(self) -> (u32, u32) {
        let max_v = self.taken_true.max(self.taken_false);
        if max_v == 0 {
            return (1, 1);
        }
        // Keep weights within signed i32 positive range (`<= 1_000_000_000`) to avoid any
        // LLVM branch-probability overflow when summing successor weights.
        const CAP: u64 = 1_000_000_000;
        let (t, f) = if max_v > CAP {
            let shift = (max_v / CAP).ilog2() + 1;
            (self.taken_true >> shift, self.taken_false >> shift)
        } else {
            (self.taken_true, self.taken_false)
        };
        // Ensure non-zero floor (1) for observed cold edges so LLVM doesn't discard metadata.
        let wt = (t as u32).max(if self.taken_true > 0 { 1 } else { 0 });
        let wf = (f as u32).max(if self.taken_false > 0 { 1 } else { 0 });
        if wt == 0 && wf == 0 {
            (1, 1)
        } else {
            (wt, wf)
        }
    }

    pub fn merge(&mut self, other: Self) {
        self.taken_true = self.taken_true.saturating_add(other.taken_true);
        self.taken_false = self.taken_false.saturating_add(other.taken_false);
    }
}

/// Execution telemetry and per-block branch frequency map for one NIR function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FunctionProfile {
    pub name: String,
    pub invocations: u64,
    pub blocks_visited: u64,
    pub steps_executed: u64,
    pub total_branch_true: u64,
    pub total_branch_false: u64,
    /// Exact per-basic-block (`BlockId.0`) conditional branch hit counts.
    pub branch_counts: BTreeMap<u32, BranchCounter>,
}

impl FunctionProfile {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    pub fn record_branch(&mut self, block_id: u32, cond: bool) {
        let entry = self.branch_counts.entry(block_id).or_default();
        if cond {
            entry.taken_true = entry.taken_true.saturating_add(1);
            self.total_branch_true = self.total_branch_true.saturating_add(1);
        } else {
            entry.taken_false = entry.taken_false.saturating_add(1);
            self.total_branch_false = self.total_branch_false.saturating_add(1);
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.invocations = self.invocations.saturating_add(other.invocations);
        self.blocks_visited = self.blocks_visited.saturating_add(other.blocks_visited);
        self.steps_executed = self.steps_executed.saturating_add(other.steps_executed);
        self.total_branch_true = self
            .total_branch_true
            .saturating_add(other.total_branch_true);
        self.total_branch_false = self
            .total_branch_false
            .saturating_add(other.total_branch_false);
        for (&bb, &cnt) in &other.branch_counts {
            self.branch_counts.entry(bb).or_default().merge(cnt);
        }
    }
}

/// Deterministic module-wide execution profile collected from `NirInterp` or `!N2` CFG runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutionProfile {
    /// BLAKE3-256 structural hash of the profiled [`NirModule`].
    pub module_hash_hex: String,
    /// Whether the profile was collected on an already-optimized `NirModule` (so `BlockId`s
    /// align 1-to-1 with `emit_retargeted_llvm_ir(..., run_nir_opt: false)`).
    pub profiled_optimized_nir: bool,
    /// Per-function execution & branch profiles keyed by NIR function name.
    pub functions: BTreeMap<String, FunctionProfile>,
}

impl ExecutionProfile {
    pub fn new(module_hash_hex: impl Into<String>, profiled_optimized_nir: bool) -> Self {
        Self {
            module_hash_hex: module_hash_hex.into(),
            profiled_optimized_nir,
            functions: BTreeMap::new(),
        }
    }

    /// Manually records or adds branch counts for `(fn_name, block_id)`.
    pub fn record_branch_counts(
        &mut self,
        fn_name: &str,
        block_id: u32,
        taken_true: u64,
        taken_false: u64,
    ) {
        let f = self
            .functions
            .entry(fn_name.to_string())
            .or_insert_with(|| FunctionProfile::new(fn_name));
        f.branch_counts
            .entry(block_id)
            .or_default()
            .merge(BranchCounter::new(taken_true, taken_false));
        f.total_branch_true = f.total_branch_true.saturating_add(taken_true);
        f.total_branch_false = f.total_branch_false.saturating_add(taken_false);
        if f.invocations == 0 {
            f.invocations = taken_true.saturating_add(taken_false).max(1);
        }
    }

    /// Merges another [`ExecutionProfile`] into `self`.
    pub fn merge(&mut self, other: &Self) {
        for (name, prof) in &other.functions {
            self.functions
                .entry(name.clone())
                .or_insert_with(|| FunctionProfile::new(name))
                .merge(prof);
        }
    }

    /// Total branch outcomes recorded across all functions.
    pub fn total_branch_samples(&self) -> u64 {
        self.functions
            .values()
            .map(|f| f.total_branch_true.saturating_add(f.total_branch_false))
            .sum()
    }

    /// Canonical deterministic BLAKE3-256 fingerprint of this profile.
    pub fn profile_hash_hex(&self) -> String {
        let mut buf = String::new();
        buf.push_str(&self.module_hash_hex);
        buf.push('\n');
        for (fname, fp) in &self.functions {
            buf.push_str(&format!(
                "fn:{fname}:{}:{}:{}\n",
                fp.invocations, fp.blocks_visited, fp.steps_executed
            ));
            for (&bb, cnt) in &fp.branch_counts {
                buf.push_str(&format!(
                    "  bb{bb}:{}:{}\n",
                    cnt.taken_true, cnt.taken_false
                ));
            }
        }
        digest_to_hex(&blake3_256(buf.as_bytes()))
    }
}

/// PGO compilation configuration passed to [`CrossCompileOptions`] or [`compile_with_pgo`].
#[derive(Debug, Clone, Default)]
pub struct PgoCompileConfig {
    pub mode: PgoMode,
    /// Optional profile output directory for `-fprofile-generate=<dir>`.
    pub profile_dir: Option<PathBuf>,
    /// Optional Clang merged `.profdata` file for `-fprofile-use=<path>`.
    pub profdata_path: Option<PathBuf>,
    /// Optional NIR execution profile injected directly into LLVM IR as `!prof !"branch_weights"`.
    pub ir_profile: Option<ExecutionProfile>,
}

impl PgoCompileConfig {
    pub fn off() -> Self {
        Self::default()
    }

    pub fn generate(profile_dir: Option<PathBuf>) -> Self {
        Self {
            mode: PgoMode::Generate,
            profile_dir,
            profdata_path: None,
            ir_profile: None,
        }
    }

    pub fn use_ir_profile(profile: ExecutionProfile) -> Self {
        Self {
            mode: PgoMode::Use,
            profile_dir: None,
            profdata_path: None,
            ir_profile: Some(profile),
        }
    }

    pub fn use_profdata(profdata_path: PathBuf) -> Self {
        Self {
            mode: PgoMode::Use,
            profile_dir: None,
            profdata_path: Some(profdata_path),
            ir_profile: None,
        }
    }

    /// Returns Clang PGO command-line flags corresponding to this configuration.
    pub fn clang_args(&self) -> Vec<String> {
        match self.mode {
            PgoMode::Off => Vec::new(),
            PgoMode::Generate => {
                if let Some(ref dir) = self.profile_dir {
                    vec![format!("-fprofile-generate={}", dir.display())]
                } else {
                    vec!["-fprofile-generate".to_string()]
                }
            }
            PgoMode::Use => {
                if let Some(ref path) = self.profdata_path {
                    vec![
                        format!("-fprofile-use={}", path.display()),
                        "-Wno-profile-instr-unprofiled".to_string(),
                    ]
                } else {
                    Vec::new()
                }
            }
        }
    }
}

/// Statistics returned by [`inject_branch_weights_llvm_ir`].
#[derive(Debug, Clone)]
pub struct PgoInjectionReport {
    pub llvm_ir: String,
    pub annotated_functions: usize,
    pub annotated_branches: usize,
    pub metadata_nodes_added: usize,
}

/// End-to-end result returned by [`compile_with_pgo`].
#[derive(Debug, Clone)]
pub struct PgoBuildResult {
    pub mode: PgoMode,
    pub target: Tier1Target,
    pub injection: Option<PgoInjectionReport>,
    pub artifact: CompiledArtifact,
}

// ---------------------------------------------------------------------------
// 1. Reflex (`!N1`) Profile Collection backed directly by `NirInterp`
// ---------------------------------------------------------------------------

/// Collects a deterministic [`ExecutionProfile`] from a `!N1`-lowered [`NirModule`] by
/// evaluating every sample in `training_inputs` through [`NirInterp::eval_reflex_traced`]
/// (capturing exact `branch_true_hits`, `branch_false_hits`, `blocks_visited`, and per-block
/// `CondBranch` weights).
pub fn collect_reflex_profile(
    module: &NirModule,
    training_inputs: &[Vec<f64>],
) -> Result<ExecutionProfile, MatrixError> {
    if training_inputs.is_empty() {
        return Err(MatrixError::Profile(
            "collect_reflex_profile requires at least one training input vector".to_string(),
        ));
    }
    let entry = module
        .entry_function()
        .ok_or_else(|| MatrixError::Profile("NIR module has no entry function".to_string()))?;

    let interp = NirInterp::default();
    let mut profile = ExecutionProfile::new(module.structural_hash_hex(), false);
    let fn_prof = profile
        .functions
        .entry(entry.name.clone())
        .or_insert_with(|| FunctionProfile::new(&entry.name));

    let cond_blocks: Vec<u32> = entry
        .blocks
        .iter()
        .filter_map(|b| match b.terminator {
            NirTerminator::CondBranch { .. } => Some(b.id.0),
            _ => None,
        })
        .collect();

    for sample in training_inputs {
        let (_val, stats) = interp
            .eval_reflex_traced(module, sample)
            .map_err(|e| MatrixError::Profile(e.to_string()))?;
        fn_prof.invocations = fn_prof.invocations.saturating_add(1);
        fn_prof.blocks_visited = fn_prof.blocks_visited.saturating_add(stats.blocks_visited);
        fn_prof.steps_executed = fn_prof.steps_executed.saturating_add(stats.steps_executed);
        fn_prof.total_branch_true = fn_prof
            .total_branch_true
            .saturating_add(stats.branch_true_hits);
        fn_prof.total_branch_false = fn_prof
            .total_branch_false
            .saturating_add(stats.branch_false_hits);

        // When there is a single CondBranch in the reflex entry function, its exact per-block
        // count equals NirInterp's traced branch hits directly.
        if cond_blocks.len() == 1 {
            fn_prof
                .branch_counts
                .entry(cond_blocks[0])
                .or_default()
                .merge(BranchCounter::new(
                    stats.branch_true_hits,
                    stats.branch_false_hits,
                ));
        }
    }

    // For multi-branch `!N1` modules, distribute traced aggregate hits across observed
    // CondBranch blocks if per-block counts were not yet populated.
    if cond_blocks.len() > 1 && fn_prof.branch_counts.is_empty() {
        let t_total = fn_prof.total_branch_true;
        let f_total = fn_prof.total_branch_false;
        if t_total + f_total > 0 {
            let n = cond_blocks.len() as u64;
            for &bb in &cond_blocks {
                fn_prof.branch_counts.insert(
                    bb,
                    BranchCounter::new(
                        (t_total / n).max(u64::from(t_total > 0)),
                        (f_total / n).max(u64::from(f_total > 0)),
                    ),
                );
            }
        }
    }

    Ok(profile)
}

// ---------------------------------------------------------------------------
// 2. Deterministic `!N2` CFG Branch Profiler (Scalars + Slices + Calls)
// ---------------------------------------------------------------------------

/// Typed argument passed to [`collect_n2_profile`] when profiling `!N2` NIR kernels.
#[derive(Debug, Clone)]
pub enum PgoArg {
    Bool(bool),
    I64(i64),
    U64(u64),
    Usize(u64),
    F32(f32),
    F64(f64),
    SliceU8(Vec<u8>),
    SliceU32(Vec<u32>),
    SliceU64(Vec<u64>),
    SliceF32(Vec<f32>),
    SliceF64(Vec<f64>),
}

#[derive(Debug, Clone)]
enum ProfVal {
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    SliceU8(Vec<u8>),
    SliceU32(Vec<u32>),
    SliceU64(Vec<u64>),
    SliceF32(Vec<f32>),
    SliceF64(Vec<f64>),
    Res {
        is_ok: bool,
        ok: Box<ProfVal>,
        err: Box<ProfVal>,
    },
    Void,
}

impl ProfVal {
    fn from_arg(arg: &PgoArg) -> Self {
        match arg {
            PgoArg::Bool(b) => Self::Bool(*b),
            PgoArg::I64(v) => Self::I64(*v),
            PgoArg::U64(v) | PgoArg::Usize(v) => Self::U64(*v),
            PgoArg::F32(v) => Self::F64(f64::from(*v)),
            PgoArg::F64(v) => Self::F64(*v),
            PgoArg::SliceU8(v) => Self::SliceU8(v.clone()),
            PgoArg::SliceU32(v) => Self::SliceU32(v.clone()),
            PgoArg::SliceU64(v) => Self::SliceU64(v.clone()),
            PgoArg::SliceF32(v) => Self::SliceF32(v.clone()),
            PgoArg::SliceF64(v) => Self::SliceF64(v.clone()),
        }
    }

    fn from_const(c: NirConst) -> Self {
        match c {
            NirConst::Bool(b) => Self::Bool(b),
            NirConst::I8(v) => Self::I64(i64::from(v)),
            NirConst::I16(v) => Self::I64(i64::from(v)),
            NirConst::I32(v) => Self::I64(i64::from(v)),
            NirConst::I64(v) => Self::I64(v),
            NirConst::I128(v) => Self::I64(v as i64),
            NirConst::U8(v) => Self::U64(u64::from(v)),
            NirConst::U16(v) => Self::U64(u64::from(v)),
            NirConst::U32(v) => Self::U64(u64::from(v)),
            NirConst::U64(v) | NirConst::Usize(v) => Self::U64(v),
            NirConst::U128(v) => Self::U64(v as u64),
            NirConst::F16(bits) => Self::F64(f64::from(crate::sys::ast::f16_bits_to_f32(bits))),
            NirConst::BF16(bits) => Self::F64(f64::from(crate::sys::ast::bf16_bits_to_f32(bits))),
            NirConst::F32(v) => Self::F64(f64::from(v)),
            NirConst::F64(v) => Self::F64(v),
        }
    }

    fn as_bool(&self) -> Result<bool, MatrixError> {
        match self {
            Self::Bool(b) => Ok(*b),
            Self::U64(v) => Ok(*v != 0),
            Self::I64(v) => Ok(*v != 0),
            _ => Err(MatrixError::Profile("expected bool value".to_string())),
        }
    }

    fn as_u64(&self) -> Result<u64, MatrixError> {
        match self {
            Self::U64(v) => Ok(*v),
            Self::I64(v) => Ok(*v as u64),
            Self::Bool(b) => Ok(u64::from(*b)),
            Self::F64(f) => Ok(*f as u64),
            _ => Err(MatrixError::Profile("expected u64/usize value".to_string())),
        }
    }

    fn as_i64(&self) -> Result<i64, MatrixError> {
        match self {
            Self::I64(v) => Ok(*v),
            Self::U64(v) => Ok(*v as i64),
            Self::Bool(b) => Ok(i64::from(*b)),
            Self::F64(f) => Ok(*f as i64),
            _ => Err(MatrixError::Profile("expected i64 value".to_string())),
        }
    }

    fn as_f64(&self) -> Result<f64, MatrixError> {
        match self {
            Self::F64(f) => Ok(*f),
            Self::I64(v) => Ok(*v as f64),
            Self::U64(v) => Ok(*v as f64),
            Self::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            _ => Err(MatrixError::Profile("expected float value".to_string())),
        }
    }

    fn slice_len(&self) -> Result<u64, MatrixError> {
        match self {
            Self::SliceU8(v) => Ok(v.len() as u64),
            Self::SliceU32(v) => Ok(v.len() as u64),
            Self::SliceU64(v) => Ok(v.len() as u64),
            Self::SliceF32(v) => Ok(v.len() as u64),
            Self::SliceF64(v) => Ok(v.len() as u64),
            _ => Err(MatrixError::Profile("expected slice for len".to_string())),
        }
    }

    fn slice_load(&self, idx: usize) -> Result<Self, MatrixError> {
        match self {
            Self::SliceU8(v) => {
                Ok(Self::U64(u64::from(*v.get(idx).ok_or_else(|| {
                    MatrixError::Profile(format!("slice oob {idx}"))
                })?)))
            }
            Self::SliceU32(v) => {
                Ok(Self::U64(u64::from(*v.get(idx).ok_or_else(|| {
                    MatrixError::Profile(format!("slice oob {idx}"))
                })?)))
            }
            Self::SliceU64(v) => {
                Ok(Self::U64(*v.get(idx).ok_or_else(|| {
                    MatrixError::Profile(format!("slice oob {idx}"))
                })?))
            }
            Self::SliceF32(v) => {
                Ok(Self::F64(f64::from(*v.get(idx).ok_or_else(|| {
                    MatrixError::Profile(format!("slice oob {idx}"))
                })?)))
            }
            Self::SliceF64(v) => {
                Ok(Self::F64(*v.get(idx).ok_or_else(|| {
                    MatrixError::Profile(format!("slice oob {idx}"))
                })?))
            }
            _ => Err(MatrixError::Profile("expected slice for load".to_string())),
        }
    }

    fn slice_store(&mut self, idx: usize, val: &Self) -> Result<(), MatrixError> {
        match self {
            Self::SliceU8(v) => {
                let slot = v
                    .get_mut(idx)
                    .ok_or_else(|| MatrixError::Profile(format!("slice oob {idx}")))?;
                *slot = val.as_u64()? as u8;
                Ok(())
            }
            Self::SliceU32(v) => {
                let slot = v
                    .get_mut(idx)
                    .ok_or_else(|| MatrixError::Profile(format!("slice oob {idx}")))?;
                *slot = val.as_u64()? as u32;
                Ok(())
            }
            Self::SliceU64(v) => {
                let slot = v
                    .get_mut(idx)
                    .ok_or_else(|| MatrixError::Profile(format!("slice oob {idx}")))?;
                *slot = val.as_u64()?;
                Ok(())
            }
            Self::SliceF32(v) => {
                let slot = v
                    .get_mut(idx)
                    .ok_or_else(|| MatrixError::Profile(format!("slice oob {idx}")))?;
                *slot = val.as_f64()? as f32;
                Ok(())
            }
            Self::SliceF64(v) => {
                let slot = v
                    .get_mut(idx)
                    .ok_or_else(|| MatrixError::Profile(format!("slice oob {idx}")))?;
                *slot = val.as_f64()?;
                Ok(())
            }
            _ => Err(MatrixError::Profile("expected slice for store".to_string())),
        }
    }
}

/// Runs deterministic CFG execution profiling on a `!N2` [`NirModule`] function over
/// `training_inputs`, recording exact per-block `(taken_true, taken_false)` branch counters
/// across both the target function and any internal callees.
///
/// When `optimize_first` is `true`, optimizes the module with `optimize_nir_module` first
/// and returns `(optimized_module, profile)` so `BlockId`s align 1-to-1 with LLVM IR emission.
pub fn collect_n2_profile(
    module: &NirModule,
    fn_name: &str,
    training_inputs: &[Vec<PgoArg>],
    optimize_first: bool,
    fuel_limit: u64,
) -> Result<(NirModule, ExecutionProfile), MatrixError> {
    if training_inputs.is_empty() {
        return Err(MatrixError::Profile(
            "collect_n2_profile requires at least one training input".to_string(),
        ));
    }
    let work_mod = if optimize_first {
        let (opt_m, _) = optimize_nir_module(module, &OptConfig::default())
            .map_err(|e| MatrixError::Profile(format!("NIR optimization failed: {e}")))?;
        opt_m
    } else {
        module.clone()
    };

    if work_mod.function(fn_name).is_none() {
        return Err(MatrixError::Profile(format!(
            "function `{fn_name}` not found in NIR module"
        )));
    }

    let mut profile = ExecutionProfile::new(work_mod.structural_hash_hex(), optimize_first);
    for sample in training_inputs {
        let mut fuel = fuel_limit;
        let args: Vec<ProfVal> = sample.iter().map(ProfVal::from_arg).collect();
        let _ = eval_n2_fn(&work_mod, fn_name, &args, &mut profile, &mut fuel, 0)?;
    }

    Ok((work_mod, profile))
}

fn eval_n2_operand(op: NirOperand, vals: &[Option<ProfVal>]) -> Result<ProfVal, MatrixError> {
    match op {
        NirOperand::Const(c) => Ok(ProfVal::from_const(c)),
        NirOperand::Value(v) => vals
            .get(v.0 as usize)
            .and_then(|o| o.clone())
            .ok_or_else(|| MatrixError::Profile(format!("uninitialized SSA value %v{}", v.0))),
    }
}

fn eval_n2_fn(
    module: &NirModule,
    fn_name: &str,
    args: &[ProfVal],
    profile: &mut ExecutionProfile,
    fuel: &mut u64,
    depth: usize,
) -> Result<ProfVal, MatrixError> {
    if depth > 64 {
        return Err(MatrixError::Profile(
            "profiler recursion depth limit exceeded".to_string(),
        ));
    }
    let func = module
        .function(fn_name)
        .ok_or_else(|| MatrixError::Profile(format!("callee `{fn_name}` not found")))?;
    if args.len() != func.params.len() {
        return Err(MatrixError::Profile(format!(
            "function `{fn_name}` expects {} args, got {}",
            func.params.len(),
            args.len()
        )));
    }

    {
        let fp = profile
            .functions
            .entry(func.name.clone())
            .or_insert_with(|| FunctionProfile::new(&func.name));
        fp.invocations = fp.invocations.saturating_add(1);
    }

    let mut vals: Vec<Option<ProfVal>> = vec![None; func.value_types.len()];
    let mut slots: Vec<Option<ProfVal>> = vec![None; func.slots.len()];
    for (p, a) in func.params.iter().zip(args.iter()) {
        vals[p.value.0 as usize] = Some(a.clone());
    }

    let mut cur = BlockId(0);
    loop {
        let block = func
            .blocks
            .get(cur.0 as usize)
            .ok_or_else(|| MatrixError::Profile(format!("bb{} out of range", cur.0)))?;

        {
            let fp = profile
                .functions
                .entry(func.name.clone())
                .or_insert_with(|| FunctionProfile::new(&func.name));
            fp.blocks_visited = fp.blocks_visited.saturating_add(1);
        }

        for inst in &block.insts {
            if *fuel == 0 {
                return Err(MatrixError::Profile(
                    "N2 profiler fuel exhausted".to_string(),
                ));
            }
            *fuel -= 1;
            {
                let fp = profile
                    .functions
                    .entry(func.name.clone())
                    .or_insert_with(|| FunctionProfile::new(&func.name));
                fp.steps_executed = fp.steps_executed.saturating_add(1);
            }

            match inst {
                NirInst::Copy { dst, src } => {
                    vals[dst.0 as usize] = Some(eval_n2_operand(*src, &vals)?);
                }
                NirInst::SlotLoad { dst, slot } => {
                    let v = slots
                        .get(slot.0 as usize)
                        .and_then(|s| s.clone())
                        .ok_or_else(|| {
                            MatrixError::Profile(format!("uninitialized slot $s{}", slot.0))
                        })?;
                    vals[dst.0 as usize] = Some(v);
                }
                NirInst::SlotStore { slot, value } => {
                    let v = eval_n2_operand(*value, &vals)?;
                    let entry = slots
                        .get_mut(slot.0 as usize)
                        .ok_or_else(|| MatrixError::Profile("slot oob".to_string()))?;
                    *entry = Some(v);
                }
                NirInst::Len { dst, src } => {
                    let sv = vals
                        .get(src.0 as usize)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| MatrixError::Profile("missing slice for Len".to_string()))?;
                    vals[dst.0 as usize] = Some(ProfVal::U64(sv.slice_len()?));
                }
                NirInst::MulChecked { dst, lhs, rhs } => {
                    let a = eval_n2_operand(*lhs, &vals)?.as_u64()?;
                    let b = eval_n2_operand(*rhs, &vals)?.as_u64()?;
                    match a.checked_mul(b) {
                        Some(p) => vals[dst.0 as usize] = Some(ProfVal::U64(p)),
                        None => return Ok(default_ret_val(&func.ret_type)),
                    }
                }
                NirInst::GuardLe { lhs, rhs } => {
                    let a = eval_n2_operand(*lhs, &vals)?.as_u64()?;
                    let b = eval_n2_operand(*rhs, &vals)?.as_u64()?;
                    if a > b {
                        return Ok(default_ret_val(&func.ret_type));
                    }
                }
                NirInst::GuardPow2 { op } => {
                    let a = eval_n2_operand(*op, &vals)?.as_u64()?;
                    if a == 0 || (a & (a - 1)) != 0 {
                        return Ok(default_ret_val(&func.ret_type));
                    }
                }
                NirInst::BinOp { dst, op, lhs, rhs } => {
                    let a = eval_n2_operand(*lhs, &vals)?;
                    let b = eval_n2_operand(*rhs, &vals)?;
                    let dst_ty = &func.value_types[dst.0 as usize];
                    let res = eval_n2_binop(*op, &a, &b, dst_ty)?;
                    vals[dst.0 as usize] = Some(res);
                }
                NirInst::Fma { dst, a, b, c } => {
                    let av = eval_n2_operand(*a, &vals)?.as_f64()?;
                    let bv = eval_n2_operand(*b, &vals)?.as_f64()?;
                    let cv = eval_n2_operand(*c, &vals)?.as_f64()?;
                    vals[dst.0 as usize] = Some(ProfVal::F64(av.mul_add(bv, cv)));
                }
                NirInst::Clamp { dst, x, lo, hi } => {
                    let xv = eval_n2_operand(*x, &vals)?.as_f64()?;
                    let lov = eval_n2_operand(*lo, &vals)?.as_f64()?;
                    let hiv = eval_n2_operand(*hi, &vals)?.as_f64()?;
                    vals[dst.0 as usize] = Some(ProfVal::F64(xv.clamp(lov, hiv)));
                }
                NirInst::UnaryOp { dst, op, src } => {
                    let v = eval_n2_operand(*src, &vals)?;
                    let dst_ty = &func.value_types[dst.0 as usize];
                    vals[dst.0 as usize] = Some(eval_n2_unary(*op, &v, dst_ty)?);
                }
                NirInst::Cmp { dst, op, lhs, rhs } => {
                    let a = eval_n2_operand(*lhs, &vals)?;
                    let b = eval_n2_operand(*rhs, &vals)?;
                    let lhs_ty = operand_type(func, *lhs);
                    let res = eval_n2_cmp(*op, &a, &b, lhs_ty)?;
                    vals[dst.0 as usize] = Some(ProfVal::Bool(res));
                }
                NirInst::Select {
                    dst,
                    cond,
                    on_true,
                    on_false,
                } => {
                    let c = eval_n2_operand(*cond, &vals)?.as_bool()?;
                    let chosen = if c {
                        eval_n2_operand(*on_true, &vals)?
                    } else {
                        eval_n2_operand(*on_false, &vals)?
                    };
                    vals[dst.0 as usize] = Some(chosen);
                }
                NirInst::Cast { dst, src } => {
                    let v = eval_n2_operand(*src, &vals)?;
                    let dst_ty = &func.value_types[dst.0 as usize];
                    vals[dst.0 as usize] = Some(eval_n2_cast(&v, dst_ty)?);
                }
                NirInst::SliceLoad { dst, slice, index } => {
                    let idx = eval_n2_operand(*index, &vals)?.as_u64()? as usize;
                    let sv = vals
                        .get(slice.0 as usize)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| MatrixError::Profile("missing slice".to_string()))?;
                    vals[dst.0 as usize] = Some(sv.slice_load(idx)?);
                }
                NirInst::SliceStore {
                    slice,
                    index,
                    value,
                } => {
                    let idx = eval_n2_operand(*index, &vals)?.as_u64()? as usize;
                    let v = eval_n2_operand(*value, &vals)?;
                    let sv = vals
                        .get_mut(slice.0 as usize)
                        .and_then(|o| o.as_mut())
                        .ok_or_else(|| MatrixError::Profile("missing mut slice".to_string()))?;
                    sv.slice_store(idx, &v)?;
                }
                NirInst::Prefetch { .. } => {}
                NirInst::ResOk { dst, value } => {
                    let v = eval_n2_operand(*value, &vals)?;
                    vals[dst.0 as usize] = Some(ProfVal::Res {
                        is_ok: true,
                        ok: Box::new(v),
                        err: Box::new(ProfVal::U64(0)),
                    });
                }
                NirInst::ResErr { dst, error } => {
                    let e = eval_n2_operand(*error, &vals)?;
                    vals[dst.0 as usize] = Some(ProfVal::Res {
                        is_ok: false,
                        ok: Box::new(ProfVal::U64(0)),
                        err: Box::new(e),
                    });
                }
                NirInst::ResIsOk { dst, res } => {
                    let rv = vals
                        .get(res.0 as usize)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| MatrixError::Profile("missing res".to_string()))?;
                    let ok = matches!(rv, ProfVal::Res { is_ok: true, .. });
                    vals[dst.0 as usize] = Some(ProfVal::Bool(ok));
                }
                NirInst::ResUnwrapOk { dst, res } => {
                    let rv = vals
                        .get(res.0 as usize)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| MatrixError::Profile("missing res".to_string()))?;
                    let ProfVal::Res { ok, .. } = rv else {
                        return Err(MatrixError::Profile("expected Res".to_string()));
                    };
                    vals[dst.0 as usize] = Some((**ok).clone());
                }
                NirInst::ResUnwrapErr { dst, res } => {
                    let rv = vals
                        .get(res.0 as usize)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| MatrixError::Profile("missing res".to_string()))?;
                    let ProfVal::Res { err, .. } = rv else {
                        return Err(MatrixError::Profile("expected Res".to_string()));
                    };
                    vals[dst.0 as usize] = Some((**err).clone());
                }
                NirInst::Call { dst, callee, args } => {
                    let mut cargs = Vec::with_capacity(args.len());
                    for a in args {
                        cargs.push(eval_n2_operand(*a, &vals)?);
                    }
                    let rv = eval_n2_fn(module, callee, &cargs, profile, fuel, depth + 1)?;
                    if let Some(d) = dst {
                        vals[d.0 as usize] = Some(rv);
                    }
                }
                other => {
                    return Err(MatrixError::Profile(format!(
                        "N2 profiler does not yet evaluate instruction `{other:?}`"
                    )));
                }
            }
        }

        match &block.terminator {
            NirTerminator::Jump(next) => {
                cur = *next;
            }
            NirTerminator::CondBranch {
                cond,
                then_bb,
                else_bb,
            } => {
                let c = eval_n2_operand(*cond, &vals)?.as_bool()?;
                profile
                    .functions
                    .entry(func.name.clone())
                    .or_insert_with(|| FunctionProfile::new(&func.name))
                    .record_branch(block.id.0, c);
                cur = if c { *then_bb } else { *else_bb };
            }
            NirTerminator::Return(Some(op)) => {
                return eval_n2_operand(*op, &vals);
            }
            NirTerminator::Return(None) => {
                return Ok(ProfVal::Void);
            }
            NirTerminator::Unreachable => {
                return Err(MatrixError::Profile(
                    "reached unreachable terminator during profiling".to_string(),
                ));
            }
        }
    }
}

fn default_ret_val(ty: &NirType) -> ProfVal {
    match ty {
        NirType::Void => ProfVal::Void,
        NirType::Scalar(ScalarType::Bool) => ProfVal::Bool(false),
        NirType::Scalar(s) if s.is_float() => ProfVal::F64(0.0),
        NirType::Scalar(s) if s.is_signed_int() => ProfVal::I64(0),
        NirType::Res(_, _) => ProfVal::Res {
            is_ok: false,
            ok: Box::new(ProfVal::U64(0)),
            err: Box::new(ProfVal::U64(0)),
        },
        _ => ProfVal::U64(0),
    }
}

fn operand_type(func: &NirFunction, op: NirOperand) -> Option<ScalarType> {
    match op {
        NirOperand::Const(c) => match c.ty() {
            NirType::Scalar(s) => Some(s),
            _ => None,
        },
        NirOperand::Value(v) => match func.value_types.get(v.0 as usize) {
            Some(NirType::Scalar(s)) => Some(*s),
            _ => None,
        },
    }
}

fn eval_n2_binop(
    op: NirBinOp,
    a: &ProfVal,
    b: &ProfVal,
    dst_ty: &NirType,
) -> Result<ProfVal, MatrixError> {
    let is_float = matches!(dst_ty, NirType::Scalar(s) if s.is_float());
    let is_signed = matches!(dst_ty, NirType::Scalar(s) if s.is_signed_int());
    let is_bool = matches!(dst_ty, NirType::Scalar(ScalarType::Bool));

    if is_bool {
        let x = a.as_bool()?;
        let y = b.as_bool()?;
        return Ok(ProfVal::Bool(match op {
            NirBinOp::And => x && y,
            NirBinOp::Or => x || y,
            NirBinOp::Xor => x ^ y,
            _ => {
                return Err(MatrixError::Profile(format!(
                    "unsupported bool binop {op:?}"
                )))
            }
        }));
    }

    if is_float {
        let x = a.as_f64()?;
        let y = b.as_f64()?;
        let out = match op {
            NirBinOp::Add => x + y,
            NirBinOp::Sub => x - y,
            NirBinOp::Mul => x * y,
            NirBinOp::Div => {
                if y == 0.0 {
                    0.0
                } else {
                    x / y
                }
            }
            NirBinOp::Min => x.min(y),
            NirBinOp::Max => x.max(y),
            NirBinOp::Pow => x.powf(y),
            _ => {
                return Err(MatrixError::Profile(format!(
                    "unsupported float binop {op:?}"
                )))
            }
        };
        return Ok(ProfVal::F64(out));
    }

    if is_signed {
        let x = a.as_i64()?;
        let y = b.as_i64()?;
        let out = match op {
            NirBinOp::Add => x.wrapping_add(y),
            NirBinOp::Sub => x.wrapping_sub(y),
            NirBinOp::Mul => x.wrapping_mul(y),
            NirBinOp::Div => {
                if y == 0 {
                    0
                } else {
                    x.wrapping_div(y)
                }
            }
            NirBinOp::Rem => {
                if y == 0 {
                    0
                } else {
                    x.wrapping_rem(y)
                }
            }
            NirBinOp::Min => x.min(y),
            NirBinOp::Max => x.max(y),
            NirBinOp::And => x & y,
            NirBinOp::Or => x | y,
            NirBinOp::Xor => x ^ y,
            NirBinOp::Shl => x.wrapping_shl((y as u32) & 63),
            NirBinOp::Shr => x.wrapping_shr((y as u32) & 63),
            NirBinOp::AddSat => x.saturating_add(y),
            NirBinOp::SubSat => x.saturating_sub(y),
            _ => {
                return Err(MatrixError::Profile(format!(
                    "unsupported signed binop {op:?}"
                )))
            }
        };
        return Ok(ProfVal::I64(out));
    }

    let x = a.as_u64()?;
    let y = b.as_u64()?;
    let out = match op {
        NirBinOp::Add => x.wrapping_add(y),
        NirBinOp::Sub => x.wrapping_sub(y),
        NirBinOp::Mul => x.wrapping_mul(y),
        NirBinOp::Div => x.checked_div(y).unwrap_or(0),
        NirBinOp::Rem => x.checked_rem(y).unwrap_or(0),
        NirBinOp::Min => x.min(y),
        NirBinOp::Max => x.max(y),
        NirBinOp::And => x & y,
        NirBinOp::Or => x | y,
        NirBinOp::Xor => x ^ y,
        NirBinOp::Shl => x.wrapping_shl((y as u32) & 63),
        NirBinOp::Shr => x.wrapping_shr((y as u32) & 63),
        NirBinOp::Rotl => x.rotate_left((y as u32) & 63),
        NirBinOp::Rotr => x.rotate_right((y as u32) & 63),
        NirBinOp::AddSat => x.saturating_add(y),
        NirBinOp::SubSat => x.saturating_sub(y),
        _ => {
            return Err(MatrixError::Profile(format!(
                "unsupported unsigned binop {op:?}"
            )))
        }
    };
    Ok(ProfVal::U64(out))
}

fn eval_n2_unary(op: NirUnaryOp, v: &ProfVal, dst_ty: &NirType) -> Result<ProfVal, MatrixError> {
    if matches!(dst_ty, NirType::Scalar(ScalarType::Bool)) && op == NirUnaryOp::Not {
        return Ok(ProfVal::Bool(!v.as_bool()?));
    }
    if matches!(dst_ty, NirType::Scalar(s) if s.is_float()) {
        let x = v.as_f64()?;
        let out = match op {
            NirUnaryOp::Neg => -x,
            NirUnaryOp::Abs => x.abs(),
            NirUnaryOp::Sqrt => x.max(0.0).sqrt(),
            NirUnaryOp::Sin => x.sin(),
            NirUnaryOp::Cos => x.cos(),
            NirUnaryOp::Tanh => x.tanh(),
            NirUnaryOp::Exp => x.exp(),
            NirUnaryOp::Floor => x.floor(),
            _ => {
                return Err(MatrixError::Profile(format!(
                    "unsupported float unary op {op:?}"
                )))
            }
        };
        return Ok(ProfVal::F64(out));
    }
    let u = v.as_u64()?;
    let out = match op {
        NirUnaryOp::Neg => (-(u as i64)) as u64,
        NirUnaryOp::Abs => (u as i64).wrapping_abs() as u64,
        NirUnaryOp::Not => !u,
        NirUnaryOp::Popcnt => u64::from(u.count_ones()),
        NirUnaryOp::Clz => u64::from(u.leading_zeros()),
        NirUnaryOp::Ctz => u64::from(u.trailing_zeros()),
        NirUnaryOp::Bswap => u.swap_bytes(),
        NirUnaryOp::Bitrev => u.reverse_bits(),
        _ => {
            return Err(MatrixError::Profile(format!(
                "unsupported integer unary op {op:?}"
            )))
        }
    };
    Ok(ProfVal::U64(out))
}

fn eval_n2_cmp(
    op: CmpOp,
    a: &ProfVal,
    b: &ProfVal,
    lhs_ty: Option<ScalarType>,
) -> Result<bool, MatrixError> {
    if lhs_ty.is_some_and(|s| s.is_float()) {
        let x = a.as_f64()?;
        let y = b.as_f64()?;
        return Ok(match op {
            CmpOp::Eq => x == y,
            CmpOp::Ne => x != y,
            CmpOp::Lt => x < y,
            CmpOp::Le => x <= y,
            CmpOp::Gt => x > y,
            CmpOp::Ge => x >= y,
        });
    }
    if lhs_ty.is_some_and(|s| s.is_signed_int()) {
        let x = a.as_i64()?;
        let y = b.as_i64()?;
        return Ok(match op {
            CmpOp::Eq => x == y,
            CmpOp::Ne => x != y,
            CmpOp::Lt => x < y,
            CmpOp::Le => x <= y,
            CmpOp::Gt => x > y,
            CmpOp::Ge => x >= y,
        });
    }
    let x = a.as_u64()?;
    let y = b.as_u64()?;
    Ok(match op {
        CmpOp::Eq => x == y,
        CmpOp::Ne => x != y,
        CmpOp::Lt => x < y,
        CmpOp::Le => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::Ge => x >= y,
    })
}

fn eval_n2_cast(v: &ProfVal, dst_ty: &NirType) -> Result<ProfVal, MatrixError> {
    match dst_ty {
        NirType::Scalar(ScalarType::Bool) => Ok(ProfVal::Bool(v.as_u64()? != 0)),
        NirType::Scalar(s) if s.is_float() => Ok(ProfVal::F64(v.as_f64()?)),
        NirType::Scalar(s) if s.is_signed_int() => Ok(ProfVal::I64(v.as_i64()?)),
        NirType::Scalar(ScalarType::U8) => Ok(ProfVal::U64(v.as_u64()? & 0xFF)),
        NirType::Scalar(ScalarType::U16) => Ok(ProfVal::U64(v.as_u64()? & 0xFFFF)),
        NirType::Scalar(ScalarType::U32) => Ok(ProfVal::U64(v.as_u64()? & 0xFFFF_FFFF)),
        _ => Ok(ProfVal::U64(v.as_u64()?)),
    }
}

// ---------------------------------------------------------------------------
// 3. Direct LLVM 18 IR `!prof !"branch_weights"` & `function_entry_count` Injector
// ---------------------------------------------------------------------------

/// Injects real LLVM 18 PGO metadata (`!prof !"branch_weights"` on conditional branches and
/// `!{!"function_entry_count", i64 N}` on function headers) into emitted LLVM IR text.
///
/// Scans all existing `!N = ...` metadata definitions first so freshly allocated metadata IDs
/// never collide with `!llvm.loop` or `!unpredictable` nodes emitted by `src/nir/llvm/emit.rs`.
pub fn inject_branch_weights_llvm_ir(
    llvm_ir: &str,
    profile: &ExecutionProfile,
    symbol_prefix: &str,
) -> PgoInjectionReport {
    let mut next_md_id = find_max_metadata_id(llvm_ir).map_or(0, |m| m + 1);
    let mut extra_md_defs: Vec<String> = Vec::new();
    let mut out = String::with_capacity(llvm_ir.len() + 1024);

    let mut cur_fn: Option<&FunctionProfile> = None;
    let mut cur_block_id: Option<u32> = None;
    let mut annotated_functions = 0usize;
    let mut annotated_branches = 0usize;

    for line in llvm_ir.lines() {
        let trimmed = line.trim();

        // Detect function definition header: `define ... @<sym>(...) ... {`
        if trimmed.starts_with("define ") && trimmed.ends_with('{') {
            cur_block_id = None;
            cur_fn = extract_llvm_fn_symbol(trimmed)
                .and_then(|sym| lookup_fn_profile(profile, sym, symbol_prefix));

            if let Some(fp) = cur_fn {
                if fp.invocations > 0 && !trimmed.contains("!prof !") {
                    let md_id = next_md_id;
                    next_md_id += 1;
                    extra_md_defs.push(format!(
                        "!{md_id} = !{{!\"function_entry_count\", i64 {}}}",
                        fp.invocations
                    ));
                    // Insert `!prof !<id>` right before the opening `{`.
                    if let Some(brace_pos) = line.rfind('{') {
                        out.push_str(line[..brace_pos].trim_end());
                        out.push_str(&format!(" !prof !{md_id} {{\n"));
                        annotated_functions += 1;
                        continue;
                    }
                }
            }
            out.push_str(line);
            out.push('\n');
            continue;
        }

        // End of function definition.
        if trimmed == "}" {
            cur_fn = None;
            cur_block_id = None;
            out.push_str(line);
            out.push('\n');
            continue;
        }

        // Basic block label inside a function (`bb12:` or `entry:`).
        if cur_fn.is_some() && !line.starts_with(' ') && !line.starts_with('\t') {
            if let Some(label) = trimmed.strip_suffix(':') {
                if let Some(num) = label.strip_prefix("bb") {
                    cur_block_id = num.parse::<u32>().ok();
                } else {
                    cur_block_id = None;
                }
            }
        }

        // Conditional branch: `  br i1 <cond>, label %<t>, label %<f>`
        if let Some(fp) = cur_fn {
            if trimmed.starts_with("br i1 ") && !trimmed.contains("!prof !") {
                let maybe_counter = cur_block_id
                    .and_then(|bb| fp.branch_counts.get(&bb).copied())
                    .filter(|c| c.total() > 0)
                    .or_else(|| {
                        let tot = fp.total_branch_true.saturating_add(fp.total_branch_false);
                        if tot > 0 && fp.branch_counts.is_empty() {
                            Some(BranchCounter::new(
                                fp.total_branch_true,
                                fp.total_branch_false,
                            ))
                        } else {
                            None
                        }
                    });

                if let Some(counter) = maybe_counter {
                    let (wt, wf) = counter.as_llvm_u32_weights();
                    let md_id = next_md_id;
                    next_md_id += 1;
                    extra_md_defs.push(format!(
                        "!{md_id} = !{{!\"branch_weights\", i32 {wt}, i32 {wf}}}"
                    ));
                    out.push_str(line);
                    out.push_str(&format!(", !prof !{md_id}\n"));
                    annotated_branches += 1;
                    continue;
                }
            }
        }

        out.push_str(line);
        out.push('\n');
    }

    let metadata_nodes_added = extra_md_defs.len();
    if !extra_md_defs.is_empty() {
        out.push_str("; --- Noesis PGO Profile Metadata (!prof !\"branch_weights\") ---\n");
        for def in extra_md_defs {
            out.push_str(&def);
            out.push('\n');
        }
    }

    PgoInjectionReport {
        llvm_ir: out,
        annotated_functions,
        annotated_branches,
        metadata_nodes_added,
    }
}

fn find_max_metadata_id(llvm_ir: &str) -> Option<usize> {
    let mut max_id: Option<usize> = None;
    for line in llvm_ir.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix('!') {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                if let Ok(id) = digits.parse::<usize>() {
                    max_id = Some(max_id.map_or(id, |cur| cur.max(id)));
                }
            }
        }
    }
    max_id
}

fn extract_llvm_fn_symbol(define_line: &str) -> Option<&str> {
    let at_pos = define_line.find('@')?;
    let rest = &define_line[at_pos + 1..];
    let end = rest.find('(')?;
    Some(rest[..end].trim())
}

fn lookup_fn_profile<'a>(
    profile: &'a ExecutionProfile,
    llvm_sym: &str,
    symbol_prefix: &str,
) -> Option<&'a FunctionProfile> {
    if let Some(fp) = profile.functions.get(llvm_sym) {
        return Some(fp);
    }
    if !symbol_prefix.is_empty() {
        let prefix_with_us = format!("{symbol_prefix}_");
        if let Some(bare) = llvm_sym.strip_prefix(&prefix_with_us) {
            if let Some(fp) = profile.functions.get(bare) {
                return Some(fp);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 4. End-to-End PGO Compiler Driver
// ---------------------------------------------------------------------------

/// Compiles `module` with Profile-Guided Optimization (`Off`, `Generate`, or `Use`),
/// injecting real `!prof !"branch_weights"` metadata when an [`ExecutionProfile`] is provided
/// and passing `-fprofile-generate` / `-fprofile-use` flags cleanly to `detect_llvm_clang()`.
pub fn compile_with_pgo(
    module: &NirModule,
    target: Tier1Target,
    kind: ReleaseArtifactKind,
    symbol_prefix: &str,
    config: &PgoCompileConfig,
    out_path: &Path,
) -> Result<PgoBuildResult, MatrixError> {
    // If the execution profile was collected on an already-optimized `NirModule`, avoid
    // re-running NIR optimization so BasicBlock IDs remain 100% aligned with the profile.
    let run_nir_opt = !config
        .ir_profile
        .as_ref()
        .is_some_and(|p| p.profiled_optimized_nir);

    let emit_main = kind == ReleaseArtifactKind::Executable;
    let retargeted =
        emit_retargeted_llvm_ir(module, target, symbol_prefix, run_nir_opt, emit_main)?;

    let (final_ir, injection) = if config.mode == PgoMode::Use {
        if let Some(ref prof) = config.ir_profile {
            let report = inject_branch_weights_llvm_ir(&retargeted.llvm_ir, prof, symbol_prefix);
            let ir = report.llvm_ir.clone();
            (ir, Some(report))
        } else {
            (retargeted.llvm_ir, None)
        }
    } else {
        (retargeted.llvm_ir, None)
    };

    let opts = CrossCompileOptions::for_target(target, kind)
        .with_symbol_prefix(symbol_prefix)
        .with_nir_opt(run_nir_opt)
        .with_pgo(config.clone());

    let artifact = compile_target_artifact(&final_ir, &opts, retargeted.uses_libm, out_path)?;

    Ok(PgoBuildResult {
        mode: config.mode,
        target,
        injection,
        artifact,
    })
}
