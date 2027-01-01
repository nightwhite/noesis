//! Direct `NIR -> LLVM 18 Opaque-Pointer IR` Emitter (Zero C Intermediary).
//!
//! Lowers an optimized [`NirModule`] directly into clean, valid LLVM 18 textual IR
//! (`.ll`) with:
//! - Exact C-ABI compatibility with `src/sys/codegen.rs` and Rust `extern "C"`
//!   (`ro<T>`, `mut<T>`, `own<T>`, `soa_ro<S>`, `soa_mut<S>`, `arena`, `res<T, E>`).
//! - `nounwind` on every function (zero `.eh_frame` unwind tables).
//! - `noalias` / `readonly` parameter annotations & `@llvm.assume` alignment bundles.
//! - `reassoc contract` fast-math flags + `!llvm.loop` vectorize/interleave hints on
//!   explicit associative float `Reduce` loops.
//! - Native narrow-lane (`i8` / `i16`) strip-mined SIMD reduction lowering driven by
//!   [`NarrowSimdPlan`] from `src/nir/opt/range.rs`.
//! - Native `<L x T>` LLVM vector IR for all 10 portable SIMD `V*` instructions.
//! - Full `i8..i128`, `u8..u128`, `usize`, `f16`/`bf16`, `f32`, `f64`, `bool`,
//!   zero-UB bit intrinsics, `@Q8` constant tables, and standalone `@main` support.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::nir::ir::{
    BlockId, NirBinOp, NirConst, NirExternFn, NirFunction, NirInst, NirLoopKind, NirModule,
    NirOperand, NirSchema, NirTerminator, NirType, NirUnaryOp, SlotId, ValueId,
};
use crate::nir::llvm::abi::{
    classify_own_abi, classify_res_abi, llvm_f32_const, llvm_f64_const,
    llvm_intrinsic_scalar_suffix, llvm_intrinsic_vec_suffix, llvm_mem_scalar_ty,
    llvm_ssa_scalar_ty, llvm_vec_ty, own_mem_ty, scalar_bit_width, scalar_ext_attr,
    scalar_size_align, OwnAbiKind, ResAbiKind,
};
use crate::nir::llvm::helpers::ModuleDecls;
use crate::nir::llvm::target::{CrateType, TargetSpec, TargetTriple};
use crate::nir::opt::{
    analyze_function_ranges, optimize_nir_module, NarrowLaneType, NarrowSimdPlan, OptConfig,
    OptReport,
};
use crate::sys::ast::{CmpOp, ScalarType, SimdBinOp, SimdCmpOp, SimdReduceOp};

/// Error type returned by Direct LLVM IR emission and native driver compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlvmError {
    /// Input `NirModule` failed structural validation.
    Validation(String),
    /// Mid-end NIR optimization pass returned an error.
    Optimization(String),
    /// Encountered an NIR construct unsupported by the native LLVM backend.
    Unsupported(String),
    /// Required host toolchain (`clang-18` / `ar`) was not found on `PATH`.
    ToolchainNotFound(String),
    /// External LLVM/linker tool exited with a non-zero status code.
    CompilationFailed { tool: String, stderr: String },
    /// Filesystem or process I/O error.
    Io(String),
}

impl fmt::Display for LlvmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(m) => write!(f, "noesis llvm validation error: {m}"),
            Self::Optimization(m) => write!(f, "noesis llvm optimization error: {m}"),
            Self::Unsupported(m) => write!(f, "noesis llvm unsupported construct: {m}"),
            Self::ToolchainNotFound(m) => write!(f, "noesis llvm toolchain not found: {m}"),
            Self::CompilationFailed { tool, stderr } => {
                write!(f, "noesis llvm backend `{tool}` failed:\n{stderr}")
            }
            Self::Io(m) => write!(f, "noesis llvm I/O error: {m}"),
        }
    }
}

impl std::error::Error for LlvmError {}

/// Configuration options controlling Direct `NIR -> LLVM 18 IR` lowering and linking.
#[derive(Debug, Clone)]
pub struct LlvmBuildOptions {
    /// Target triple, datalayout, optimization level, and vector width settings.
    pub target: TargetSpec,
    /// Output artifact kind (`Bin`, `Cdylib`, `Staticlib`, `Obj`, `Asm`, `LlvmIr`).
    pub crate_type: CrateType,
    /// C-ABI exported symbol prefix (default `"noesis"` -> `@noesis_<fn>`).
    /// Pass `""` to export bare function names.
    pub symbol_prefix: String,
    /// Run `optimize_nir_module` before lowering to LLVM IR (default `true`).
    pub run_nir_opt: bool,
    /// NIR mid-end optimizer configuration when `run_nir_opt` is `true`.
    pub opt_config: OptConfig,
    /// Emit a C-compatible `@main() -> i32` wrapper when `fn main` is present
    /// (automatically enabled whenever `crate_type == CrateType::Bin`).
    pub emit_main_entrypoint: bool,
}

impl Default for LlvmBuildOptions {
    fn default() -> Self {
        Self {
            target: TargetSpec::host(),
            crate_type: CrateType::Cdylib,
            symbol_prefix: "noesis".to_string(),
            run_nir_opt: true,
            opt_config: OptConfig::default(),
            emit_main_entrypoint: false,
        }
    }
}

impl LlvmBuildOptions {
    /// Constructs options for a specific [`TargetTriple`] and [`CrateType`].
    pub fn for_target(triple: TargetTriple, crate_type: CrateType) -> Self {
        Self {
            target: TargetSpec::for_triple(triple),
            crate_type,
            emit_main_entrypoint: crate_type == CrateType::Bin,
            ..Self::default()
        }
    }

    /// Sets the exported C-ABI symbol prefix.
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.symbol_prefix = prefix.into();
        self
    }

    /// Enables or disables running `optimize_nir_module` prior to LLVM IR emission.
    pub fn with_nir_opt(mut self, enable: bool) -> Self {
        self.run_nir_opt = enable;
        self
    }

    /// Sets a custom [`OptConfig`] for the NIR mid-end optimizer.
    pub fn with_opt_config(mut self, config: OptConfig) -> Self {
        self.opt_config = config;
        self
    }
}

/// Detailed result returned by [`emit_llvm_ir_detailed`].
#[derive(Debug, Clone)]
pub struct LlvmEmitOutput {
    /// Emitted LLVM 18 opaque-pointer IR text (`.ll`).
    pub llvm_ir: String,
    /// Mid-end optimization report when `run_nir_opt` was enabled.
    pub opt_report: Option<OptReport>,
    /// `true` if the emitted module references external libm functions.
    pub uses_libm: bool,
    /// `true` if the emitted module references libc heap allocation (`calloc`/`free`).
    pub uses_libc_alloc: bool,
    /// Number of `Reduce` loops lowered via narrow-lane (`i8`/`i16`) SIMD strip-mining.
    pub narrow_simd_loops_emitted: usize,
    /// Number of NIR functions lowered into LLVM definitions.
    pub functions_emitted: usize,
}

/// Lowers `module` directly into valid LLVM 18 opaque-pointer IR (`.ll`).
///
/// Runs `optimize_nir_module` first when `options.run_nir_opt` is `true` (default).
pub fn emit_llvm_ir(module: &NirModule, options: &LlvmBuildOptions) -> Result<String, LlvmError> {
    emit_llvm_ir_detailed(module, options).map(|o| o.llvm_ir)
}

/// Lowers `module` into LLVM 18 IR and returns structured emission metadata.
pub fn emit_llvm_ir_detailed(
    module: &NirModule,
    options: &LlvmBuildOptions,
) -> Result<LlvmEmitOutput, LlvmError> {
    module.validate().map_err(LlvmError::Validation)?;

    let has_i128_abs = module.functions.iter().any(function_has_i128_abs);
    let (opt_mod, opt_report) = if options.run_nir_opt {
        let mut cfg = options.opt_config.clone();
        if has_i128_abs {
            cfg.enable_range_analysis = false;
        }
        let (m, r) = optimize_nir_module(module, &cfg).map_err(LlvmError::Optimization)?;
        (m, Some(r))
    } else {
        (module.clone(), None)
    };

    let target = options.target.triple;
    let want_main = options.crate_type == CrateType::Bin || options.emit_main_entrypoint;
    let has_user_main = opt_mod.function("main").is_some();
    let init_rt_args = options.crate_type == CrateType::Bin && !opt_mod.extern_fns.is_empty();

    let mut decls = ModuleDecls::default();
    let mut md_pool = MetadataPool::default();
    let mut fn_defs = String::with_capacity(8192);
    let mut narrow_simd_loops_emitted = 0usize;

    // Emit unmangled C-ABI `declare` statements for all `extern fn` declarations.
    for ext in &opt_mod.extern_fns {
        decls.add_extern(format_extern_fn_decl(ext, target)?);
    }

    // Pre-build lookup maps for schemas, cells, and functions.
    let schema_map: HashMap<&str, &NirSchema> = opt_mod
        .schemas
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let fn_map: HashMap<&str, &NirFunction> = opt_mod
        .functions
        .iter()
        .map(|f| (f.name.as_str(), f))
        .collect();

    // Emit each NIR function directly into LLVM 18 IR.
    for (fn_idx, func) in opt_mod.functions.iter().enumerate() {
        let plans = if let Some(ref rep) = opt_report {
            let from_rep = rep
                .functions
                .get(fn_idx)
                .map(|s| s.narrow_simd_plans.clone())
                .unwrap_or_default();
            if from_rep.is_empty() && has_i128_abs && !function_has_i128_abs(func) {
                analyze_function_ranges(func).narrow_simd_plans
            } else {
                from_rep
            }
        } else if !function_has_i128_abs(func) {
            analyze_function_ranges(func).narrow_simd_plans
        } else {
            Vec::new()
        };

        let fn_emitter = FnEmitter::new(
            func,
            &opt_mod,
            &schema_map,
            &fn_map,
            options,
            &plans,
            &mut decls,
            &mut md_pool,
        )?;
        let (ir_text, narrow_cnt) = fn_emitter.emit()?;
        narrow_simd_loops_emitted += narrow_cnt;
        fn_defs.push_str(&ir_text);
        fn_defs.push('\n');
    }

    // Emit standalone C-compatible `@main(...) -> i32` entrypoint if requested and `fn main` exists.
    if want_main && has_user_main {
        if init_rt_args {
            decls.add_extern("declare void @noesis_rt_init_args(i32, ptr) nounwind");
        }
        let main_fn = opt_mod.function("main").unwrap();
        emit_main_wrapper(&mut fn_defs, main_fn, options, init_rt_args)?;
    }

    // Assemble final LLVM 18 IR translation unit in canonical order.
    let mut ir = String::with_capacity(fn_defs.len() + 4096);
    ir.push_str("; AUTO-GENERATED BY NOESISC (TIER-2 DIRECT NIR -> LLVM 18 IR BACKEND)\n");
    ir.push_str("; Zero C intermediary — opaque pointers, nounwind, noalias, proven 0-BC.\n");
    ir.push_str(&format!(
        "target datalayout = \"{}\"\n",
        target.datalayout_str()
    ));
    ir.push_str(&format!("target triple = \"{}\"\n\n", target.triple_str()));

    // Emit 64-byte aligned inline @Q8 Reflex Cell constant tables in `.rodata`.
    if !opt_mod.cells.is_empty() {
        ir.push_str("; --- Inline @Q8 Quantized Reflex Cell Tables (64B aligned) ---\n");
        for cell in &opt_mod.cells {
            ir.push_str(&format!(
                "@__noesis_q8_cell_{} = private unnamed_addr constant [{} x i8] c\"",
                cell.id,
                cell.weights.len()
            ));
            for &b in &cell.weights {
                ir.push_str(&format!("\\{b:02X}"));
            }
            ir.push_str("\", align 64\n");
        }
        ir.push('\n');
    }

    // Emit on-demand external declarations & freestanding internal runtime helpers.
    decls.emit_into(&mut ir, target);

    // Emit all lowered function definitions (and optional `@main`).
    ir.push_str(&fn_defs);

    // Emit shared function attribute group `#0` and loop/unpredictable metadata nodes.
    ir.push_str(&format!(
        "attributes #0 = {{ {} }}\n",
        options.target.fn_attr_group_body()
    ));
    md_pool.emit_into(&mut ir);

    Ok(LlvmEmitOutput {
        llvm_ir: ir,
        opt_report,
        uses_libm: decls.uses_libm,
        uses_libc_alloc: decls.uses_libc_alloc,
        narrow_simd_loops_emitted,
        functions_emitted: opt_mod.functions.len(),
    })
}

/// Formats an unmangled C-ABI LLVM `declare` line for a [`NirExternFn`].
fn format_extern_fn_decl(ext: &NirExternFn, target: TargetTriple) -> Result<String, LlvmError> {
    let u_ty = target.usize_llvm_ty();
    let ret_sig = match &ext.ret_type {
        NirType::Void => "void".to_string(),
        NirType::Scalar(s) => format!("{}{}", scalar_ext_attr(*s), llvm_ssa_scalar_ty(*s, target)),
        other => {
            return Err(LlvmError::Unsupported(format!(
                "extern fn `{}` has unsupported return type `{}`",
                ext.name,
                other.display_name()
            )));
        }
    };
    let mut param_sigs = Vec::with_capacity(ext.params.len() * 2);
    for p in &ext.params {
        match p {
            NirType::Scalar(s) => {
                let ty = llvm_ssa_scalar_ty(*s, target);
                let attr = scalar_ext_attr(*s).trim();
                if attr.is_empty() {
                    param_sigs.push(ty.to_string());
                } else {
                    param_sigs.push(format!("{ty} {attr}"));
                }
            }
            NirType::RoSlice(_) => {
                param_sigs.push("ptr readonly".to_string());
                param_sigs.push(u_ty.to_string());
            }
            NirType::MutSlice(_) => {
                param_sigs.push("ptr".to_string());
                param_sigs.push(u_ty.to_string());
            }
            other => {
                return Err(LlvmError::Unsupported(format!(
                    "extern fn `{}` has unsupported parameter type `{}`",
                    ext.name,
                    other.display_name()
                )));
            }
        }
    }
    Ok(format!(
        "declare {ret_sig} @{}({}) nounwind",
        ext.name,
        param_sigs.join(", ")
    ))
}

/// Resolves the LLVM global symbol name for a NIR function `name`.
fn resolve_fn_symbol(
    name: &str,
    func: &NirFunction,
    options: &LlvmBuildOptions,
    init_rt_args: bool,
) -> String {
    let want_main = options.crate_type == CrateType::Bin || options.emit_main_entrypoint;
    if want_main && options.symbol_prefix.is_empty() && name == "main" {
        if !init_rt_args
            && func.params.is_empty()
            && func.ret_type == NirType::Scalar(ScalarType::I32)
        {
            return "main".to_string();
        }
        return "__noesis_user_main".to_string();
    }
    if options.symbol_prefix.is_empty() {
        name.to_string()
    } else {
        format!("{}_{name}", options.symbol_prefix)
    }
}

fn emit_main_wrapper(
    out: &mut String,
    main_fn: &NirFunction,
    options: &LlvmBuildOptions,
    init_rt_args: bool,
) -> Result<(), LlvmError> {
    if !main_fn.params.is_empty() {
        return Err(LlvmError::Unsupported(format!(
            "`fn main` must take 0 parameters for standalone executable generation (found {})",
            main_fn.params.len()
        )));
    }
    let user_sym = resolve_fn_symbol("main", main_fn, options, init_rt_args);
    if user_sym == "main" {
        // Already emitted directly as `define i32 @main()`.
        return Ok(());
    }

    let target = options.target.triple;
    if init_rt_args {
        out.push_str("define i32 @main(i32 %argc, ptr %argv) #0 {\nentry:\n");
        out.push_str("  call void @noesis_rt_init_args(i32 %argc, ptr %argv)\n");
    } else {
        out.push_str("define i32 @main() #0 {\nentry:\n");
    }
    match &main_fn.ret_type {
        NirType::Void => {
            out.push_str(&format!("  call void @{user_sym}()\n  ret i32 0\n"));
        }
        NirType::Scalar(s) if s.is_integer() || *s == ScalarType::Bool => {
            let ty = llvm_ssa_scalar_ty(*s, target);
            let ext = scalar_ext_attr(*s);
            let bits = scalar_bit_width(*s, target);
            out.push_str(&format!("  %raw = call {ext}{ty} @{user_sym}()\n"));
            if bits == 32 {
                out.push_str("  ret i32 %raw\n");
            } else if bits > 32 {
                out.push_str(&format!("  %ec = trunc {ty} %raw to i32\n  ret i32 %ec\n"));
            } else if s.is_signed_int() {
                out.push_str(&format!("  %ec = sext {ty} %raw to i32\n  ret i32 %ec\n"));
            } else {
                out.push_str(&format!("  %ec = zext {ty} %raw to i32\n  ret i32 %ec\n"));
            }
        }
        other => {
            return Err(LlvmError::Unsupported(format!(
                "`fn main` return type `{}` cannot be converted to an executable i32 exit code",
                other.display_name()
            )));
        }
    }
    out.push_str("}\n\n");
    Ok(())
}

// ---------------------------------------------------------------------------
// Module Metadata Pool (`!unpredictable`, `!llvm.loop`)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct MetadataPool {
    next_id: usize,
    unpredictable_id: Option<usize>,
    vec_enable_id: Option<usize>,
    interleave_4_id: Option<usize>,
    loop_nodes: Vec<(usize, Vec<usize>)>,
}

impl MetadataPool {
    fn alloc(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn unpredictable(&mut self) -> usize {
        if let Some(id) = self.unpredictable_id {
            id
        } else {
            let id = self.alloc();
            self.unpredictable_id = Some(id);
            id
        }
    }

    fn vec_enable(&mut self) -> usize {
        if let Some(id) = self.vec_enable_id {
            id
        } else {
            let id = self.alloc();
            self.vec_enable_id = Some(id);
            id
        }
    }

    fn interleave_4(&mut self) -> usize {
        if let Some(id) = self.interleave_4_id {
            id
        } else {
            let id = self.alloc();
            self.interleave_4_id = Some(id);
            id
        }
    }

    fn new_loop_node(&mut self, with_interleave: bool) -> usize {
        let v = self.vec_enable();
        let props = if with_interleave {
            let il = self.interleave_4();
            vec![v, il]
        } else {
            vec![v]
        };
        let id = self.alloc();
        self.loop_nodes.push((id, props));
        id
    }

    fn emit_into(&self, out: &mut String) {
        if let Some(id) = self.unpredictable_id {
            out.push_str(&format!("!{id} = !{{}}\n"));
        }
        if let Some(id) = self.vec_enable_id {
            out.push_str(&format!(
                "!{id} = !{{!\"llvm.loop.vectorize.enable\", i1 true}}\n"
            ));
        }
        if let Some(id) = self.interleave_4_id {
            out.push_str(&format!(
                "!{id} = !{{!\"llvm.loop.interleave.count\", i32 4}}\n"
            ));
        }
        for (id, props) in &self.loop_nodes {
            let mut items = vec![format!("!{id}")];
            for p in props {
                items.push(format!("!{p}"));
            }
            out.push_str(&format!("!{id} = distinct !{{{}}}\n", items.join(", ")));
        }
    }
}

// ---------------------------------------------------------------------------
// Narrow-Lane SIMD Strip-Mining Plan Matcher
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct MatchedNarrowReduce {
    plan: NarrowSimdPlan,
    iv_slot: SlotId,
    iv_vid: ValueId,
    count_op: NirOperand,
    acc_slot: SlotId,
    body_bb: BlockId,
    exit_bb: BlockId,
    yield_op: NirOperand,
    body_insts: Vec<NirInst>,
}

fn match_narrow_reduce_plans(
    func: &NirFunction,
    plans: &[NarrowSimdPlan],
    reachable: &[bool],
) -> HashMap<BlockId, MatchedNarrowReduce> {
    let mut matched = HashMap::new();

    for plan in plans {
        let hdr_idx = plan.header.0 as usize;
        let latch_idx = plan.latch.0 as usize;
        let exit_idx = plan.exit.0 as usize;
        if !reachable.get(hdr_idx).copied().unwrap_or(false)
            || !reachable.get(latch_idx).copied().unwrap_or(false)
            || !reachable.get(exit_idx).copied().unwrap_or(false)
        {
            continue;
        }
        if matched.contains_key(&plan.header) {
            continue;
        }

        let header_bb = &func.blocks[hdr_idx];
        let latch_bb = &func.blocks[latch_idx];

        // Require single-block loop body (`header -> body == latch -> header`, `header -> exit`).
        let NirTerminator::CondBranch {
            cond: NirOperand::Value(cond_vid),
            then_bb,
            else_bb,
        } = header_bb.terminator
        else {
            continue;
        };
        if then_bb != plan.latch || else_bb != plan.exit {
            continue;
        }
        if latch_bb.terminator != NirTerminator::Jump(plan.header) {
            continue;
        }

        // Expect header to contain `iv = SlotLoad(iv_slot)` and `cond = Cmp(Lt, iv, count)`.
        if header_bb.insts.len() != 2 {
            continue;
        }
        let NirInst::SlotLoad {
            dst: iv_vid,
            slot: iv_slot,
        } = header_bb.insts[0]
        else {
            continue;
        };
        let NirInst::Cmp {
            dst: cmp_dst,
            op: CmpOp::Lt,
            lhs: NirOperand::Value(cmp_lhs),
            rhs: count_op,
        } = header_bb.insts[1]
        else {
            continue;
        };
        if cmp_dst != cond_vid || cmp_lhs != iv_vid {
            continue;
        }

        // Identify accumulator update & induction-variable increment inside `latch_bb`.
        let mut slot_loads: HashMap<ValueId, (SlotId, usize)> = HashMap::new();
        let mut add_defs: HashMap<ValueId, (NirOperand, NirOperand, usize)> = HashMap::new();
        let mut stores: Vec<(SlotId, NirOperand, usize)> = Vec::new();
        let mut impure = false;

        for (i, inst) in latch_bb.insts.iter().enumerate() {
            match *inst {
                NirInst::SlotLoad { dst, slot } => {
                    slot_loads.insert(dst, (slot, i));
                }
                NirInst::BinOp {
                    dst,
                    op: NirBinOp::Add,
                    lhs,
                    rhs,
                } => {
                    add_defs.insert(dst, (lhs, rhs, i));
                }
                NirInst::SlotStore { slot, value } => {
                    stores.push((slot, value, i));
                }
                NirInst::SliceStore { .. }
                | NirInst::VStore { .. }
                | NirInst::Call { .. }
                | NirInst::GuardLe { .. }
                | NirInst::GuardPow2 { .. }
                | NirInst::MulChecked { .. }
                | NirInst::ArenaAlloc { .. }
                | NirInst::OwnAlloc { .. }
                | NirInst::OwnMove { .. }
                | NirInst::OwnFree { .. } => {
                    impure = true;
                    break;
                }
                _ => {}
            }
        }
        if impure || stores.len() != 2 {
            continue;
        }

        // Find the IV increment store (`iv_slot = iv + 1`) and accumulator update store (`acc_slot = acc + yield`).
        let mut iv_store_insts: Option<Vec<usize>> = None;
        let mut acc_match: Option<(SlotId, NirOperand, Vec<usize>)> = None;

        for &(slot, val, st_idx) in &stores {
            let NirOperand::Value(val_vid) = val else {
                continue;
            };
            let Some(&(lhs, rhs, add_idx)) = add_defs.get(&val_vid) else {
                continue;
            };
            if slot == iv_slot {
                let mut skip = vec![st_idx, add_idx];
                let check_iv = |op: NirOperand| -> Option<Option<usize>> {
                    match op {
                        NirOperand::Value(v) if v == iv_vid => Some(None),
                        NirOperand::Value(v) => slot_loads
                            .get(&v)
                            .filter(|(s, _)| *s == iv_slot)
                            .map(|(_, idx)| Some(*idx)),
                        _ => None,
                    }
                };
                let is_one = |op: NirOperand| matches!(op, NirOperand::Const(NirConst::Usize(1)));
                if let Some(extra) = check_iv(lhs).filter(|_| is_one(rhs)) {
                    if let Some(e) = extra {
                        skip.push(e);
                    }
                    iv_store_insts = Some(skip);
                } else if let Some(extra) = check_iv(rhs).filter(|_| is_one(lhs)) {
                    if let Some(e) = extra {
                        skip.push(e);
                    }
                    iv_store_insts = Some(skip);
                }
            } else if func.slots[slot.0 as usize].ty == NirType::Scalar(plan.acc_type) {
                let lhs_acc = match lhs {
                    NirOperand::Value(v) => slot_loads.get(&v).filter(|(s, _)| *s == slot).copied(),
                    _ => None,
                };
                let rhs_acc = match rhs {
                    NirOperand::Value(v) => slot_loads.get(&v).filter(|(s, _)| *s == slot).copied(),
                    _ => None,
                };
                if let Some((_, ld_idx)) = lhs_acc {
                    acc_match = Some((slot, rhs, vec![st_idx, add_idx, ld_idx]));
                } else if let Some((_, ld_idx)) = rhs_acc {
                    acc_match = Some((slot, lhs, vec![st_idx, add_idx, ld_idx]));
                }
            }
        }

        let (Some(iv_skips), Some((acc_slot, yield_op, acc_skips))) = (iv_store_insts, acc_match)
        else {
            continue;
        };

        let mut skip_set: HashSet<usize> = HashSet::new();
        skip_set.extend(iv_skips);
        skip_set.extend(acc_skips);

        // Verify no ValueId defined in header or latch is referenced outside `{header, latch}`.
        let mut loop_defs: HashSet<ValueId> = HashSet::new();
        for inst in header_bb.insts.iter().chain(latch_bb.insts.iter()) {
            for dv in inst.defined_values() {
                loop_defs.insert(dv);
            }
        }
        let mut escapes = false;
        for (bb_i, blk) in func.blocks.iter().enumerate() {
            if bb_i == hdr_idx || bb_i == latch_idx || !reachable[bb_i] {
                continue;
            }
            if block_uses_any(blk, &loop_defs) {
                escapes = true;
                break;
            }
        }
        if escapes {
            continue;
        }

        // Also ensure no remaining body instruction reads `acc_slot` or `iv_slot`.
        let mut body_insts = Vec::new();
        let mut bad_body_slot = false;
        for (i, inst) in latch_bb.insts.iter().enumerate() {
            if skip_set.contains(&i) {
                continue;
            }
            if let NirInst::SlotLoad { slot, .. } = *inst {
                if slot == acc_slot || slot == iv_slot {
                    bad_body_slot = true;
                    break;
                }
            }
            body_insts.push(inst.clone());
        }
        if bad_body_slot {
            continue;
        }

        matched.insert(
            plan.header,
            MatchedNarrowReduce {
                plan: plan.clone(),
                iv_slot,
                iv_vid,
                count_op,
                acc_slot,
                body_bb: then_bb,
                exit_bb: else_bb,
                yield_op,
                body_insts,
            },
        );
    }

    matched
}

fn block_uses_any(block: &crate::nir::ir::NirBlock, defs: &HashSet<ValueId>) -> bool {
    let op_in = |op: NirOperand| matches!(op, NirOperand::Value(v) if defs.contains(&v));
    for inst in &block.insts {
        let used = match inst {
            NirInst::Copy { src, .. }
            | NirInst::UnaryOp { src, .. }
            | NirInst::Cast { src, .. }
            | NirInst::VSplat { value: src, .. }
            | NirInst::VReduce { vec: src, .. }
            | NirInst::VExtract { vec: src, .. }
            | NirInst::ResOk { value: src, .. }
            | NirInst::ResErr { error: src, .. }
            | NirInst::SlotStore { value: src, .. }
            | NirInst::GuardPow2 { op: src }
            | NirInst::OwnAlloc { count: src, .. }
            | NirInst::CellLookup { row_index: src, .. }
            | NirInst::CellMatVec { vector: src, .. }
            | NirInst::SeqBufPush { elem: src, .. } => op_in(*src),
            NirInst::Len { src, .. }
            | NirInst::OwnRo { owner: src, .. }
            | NirInst::OwnMut { owner: src, .. }
            | NirInst::OwnMove { src, .. }
            | NirInst::OwnFree { owner: src }
            | NirInst::ColRo { table: src, .. }
            | NirInst::ColMut { table: src, .. }
            | NirInst::ResIsOk { res: src, .. }
            | NirInst::ResUnwrapOk { res: src, .. }
            | NirInst::ResUnwrapErr { res: src, .. } => defs.contains(src),
            NirInst::MulChecked { lhs, rhs, .. }
            | NirInst::BinOp { lhs, rhs, .. }
            | NirInst::Cmp { lhs, rhs, .. }
            | NirInst::GuardLe { lhs, rhs }
            | NirInst::VBinOp { lhs, rhs, .. }
            | NirInst::VCmp { lhs, rhs, .. }
            | NirInst::VShuffle { lhs, rhs, .. }
            | NirInst::Q8Load {
                row: lhs, col: rhs, ..
            } => op_in(*lhs) || op_in(*rhs),
            NirInst::Fma { a, b, c, .. }
            | NirInst::Clamp {
                x: a, lo: b, hi: c, ..
            }
            | NirInst::Select {
                cond: a,
                on_true: b,
                on_false: c,
                ..
            }
            | NirInst::VFma { a, b, c, .. }
            | NirInst::VSelect {
                mask: a,
                on_true: b,
                on_false: c,
                ..
            } => op_in(*a) || op_in(*b) || op_in(*c),
            NirInst::SliceLoad { slice, index, .. }
            | NirInst::VLoad { slice, index, .. }
            | NirInst::Prefetch { slice, index }
            | NirInst::SplitMut {
                src: slice,
                mid: index,
                ..
            }
            | NirInst::ArenaAlloc {
                arena: slice,
                count: index,
                ..
            } => defs.contains(slice) || op_in(*index),
            NirInst::SliceStore {
                slice,
                index,
                value,
            }
            | NirInst::VStore {
                slice,
                index,
                value,
            } => defs.contains(slice) || op_in(*index) || op_in(*value),
            NirInst::Call { args, .. } | NirInst::VecPack { items: args, .. } => {
                args.iter().any(|a| op_in(*a))
            }
            NirInst::SlotLoad { .. }
            | NirInst::SeqBufNew { .. }
            | NirInst::SeqBufFinish { .. }
            | NirInst::Requires(_)
            | NirInst::Ensures(_) => false,
        };
        if used {
            return true;
        }
    }
    match block.terminator {
        NirTerminator::CondBranch { cond, .. } => op_in(cond),
        NirTerminator::Return(Some(v)) => op_in(v),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Per-Function LLVM 18 IR Emitter
// ---------------------------------------------------------------------------

/// Runtime SSA binding of a capability `ValueId`.
#[derive(Debug, Clone)]
enum CapBinding {
    /// `(ptr_ssa, len_ssa)` for `RoSlice` or `MutSlice`.
    Slice { ptr: String, len: String },
    /// `(ptr_ssa, len_ssa, off_alloca_ptr)` for `Arena`.
    Arena {
        ptr: String,
        len: String,
        off_slot: String,
    },
    /// `(ptr_alloca, len_alloca)` for linear move-only `Own<T>`.
    Own { ptr_slot: String, len_slot: String },
    /// `(schema_name, field_ptrs_in_order, len_ssa)` for `SoaRo`/`SoaMut`.
    Soa {
        schema: String,
        cols: Vec<(String, String)>,
        len: String,
    },
}

struct FnEmitter<'a> {
    func: &'a NirFunction,
    module: &'a NirModule,
    schemas: &'a HashMap<&'a str, &'a NirSchema>,
    fn_map: &'a HashMap<&'a str, &'a NirFunction>,
    options: &'a LlvmBuildOptions,
    target: TargetTriple,
    decls: &'a mut ModuleDecls,
    md_pool: &'a mut MetadataPool,

    entry_allocas: String,
    entry_init: String,
    body_ir: String,
    tmp_id: usize,

    /// Capability bindings (`RoSlice`, `MutSlice`, `Arena`, `Own`, `SoaRo`, `SoaMut`).
    caps: HashMap<ValueId, CapBinding>,
    /// All `Own<T>` ptr alloca slots in this function (freed on OOM / early guard failure).
    own_ptr_slots: Vec<String>,
    /// Tracks `usize` values formed via `add base K` (`K >= 1`) that carry an `i1` no-overflow flag.
    noovf_flags: HashMap<ValueId, String>,
    /// Optional temporary SSA name overrides used when cloning body instructions in narrow strip-mining.
    val_overrides: HashMap<ValueId, String>,

    rpo: Vec<usize>,
    fast_math_blocks: HashSet<BlockId>,
    vec_backedges: HashMap<(BlockId, BlockId), usize>,
    narrow_plans: HashMap<BlockId, MatchedNarrowReduce>,
    skipped_blocks: HashSet<BlockId>,
}

impl<'a> FnEmitter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        func: &'a NirFunction,
        module: &'a NirModule,
        schemas: &'a HashMap<&'a str, &'a NirSchema>,
        fn_map: &'a HashMap<&'a str, &'a NirFunction>,
        options: &'a LlvmBuildOptions,
        plans: &[NarrowSimdPlan],
        decls: &'a mut ModuleDecls,
        md_pool: &'a mut MetadataPool,
    ) -> Result<Self, LlvmError> {
        let target = options.target.triple;

        // Validate that all value, slot, param, and return types are representable natively.
        for ty in func
            .value_types
            .iter()
            .chain(func.slots.iter().map(|s| &s.ty))
            .chain(std::iter::once(&func.ret_type))
        {
            if matches!(
                ty,
                NirType::ReflexVec | NirType::ReflexSeq | NirType::ReflexBuf | NirType::ReflexDyn
            ) {
                return Err(LlvmError::Unsupported(format!(
                    "function `{}` uses dynamic !N1 reflex type `{}` which requires the NIR interpreter",
                    func.name,
                    ty.display_name()
                )));
            }
        }

        // Compute CFG reachability & predecessors from `bb0`.
        let n_bb = func.blocks.len();
        let mut preds = vec![Vec::new(); n_bb];
        let mut succs = vec![Vec::new(); n_bb];
        for (u, blk) in func.blocks.iter().enumerate() {
            match blk.terminator {
                NirTerminator::Jump(t) => {
                    let v = t.0 as usize;
                    succs[u].push(v);
                    preds[v].push(u);
                }
                NirTerminator::CondBranch {
                    then_bb, else_bb, ..
                } => {
                    let vt = then_bb.0 as usize;
                    let ve = else_bb.0 as usize;
                    succs[u].push(vt);
                    preds[vt].push(u);
                    if ve != vt {
                        succs[u].push(ve);
                        preds[ve].push(u);
                    }
                }
                NirTerminator::Return(_) | NirTerminator::Unreachable => {}
            }
        }
        let mut reachable = vec![false; n_bb];
        let mut postorder = Vec::with_capacity(n_bb);
        if n_bb > 0 {
            dfs_postorder(0, &succs, &mut reachable, &mut postorder);
        }
        postorder.reverse();
        let rpo = postorder;

        // Match narrow-lane SIMD strip-mining plans.
        let narrow_plans = match_narrow_reduce_plans(func, plans, &reachable);
        let mut skipped_blocks = HashSet::new();
        for m in narrow_plans.values() {
            skipped_blocks.insert(m.body_bb);
        }

        // Collect fast-math float Reduce loop blocks & vectorization backedges.
        let mut fast_math_blocks = HashSet::new();
        let mut vec_backedges = HashMap::new();
        for hint in &func.loop_hints {
            let h = hint.header.0 as usize;
            let l = hint.latch.0 as usize;
            if !reachable.get(h).copied().unwrap_or(false)
                || !reachable.get(l).copied().unwrap_or(false)
            {
                continue;
            }
            if narrow_plans.contains_key(&hint.header) {
                continue;
            }
            match hint.kind {
                NirLoopKind::Reduce { acc_type, .. } => {
                    let md = md_pool.new_loop_node(true);
                    vec_backedges.insert((hint.latch, hint.header), md);
                    if acc_type.is_float() && !acc_type.is_soft_float() {
                        for bb in natural_loop_blocks(h, l, &preds, &reachable) {
                            fast_math_blocks.insert(BlockId(bb as u32));
                        }
                    }
                }
                NirLoopKind::ForRange { parallel: true } => {
                    let md = md_pool.new_loop_node(true);
                    vec_backedges.insert((hint.latch, hint.header), md);
                }
                NirLoopKind::ForRange { parallel: false }
                | NirLoopKind::WhileLt
                | NirLoopKind::ReflexGenerate { .. } => {}
            }
        }

        Ok(Self {
            func,
            module,
            schemas,
            fn_map,
            options,
            target,
            decls,
            md_pool,
            entry_allocas: String::with_capacity(512),
            entry_init: String::with_capacity(512),
            body_ir: String::with_capacity(4096),
            tmp_id: 0,
            caps: HashMap::new(),
            own_ptr_slots: Vec::new(),
            noovf_flags: HashMap::new(),
            val_overrides: HashMap::new(),
            rpo,
            fast_math_blocks,
            vec_backedges,
            narrow_plans,
            skipped_blocks,
        })
    }

    fn next_tmp(&mut self, prefix: &str) -> String {
        self.tmp_id += 1;
        format!("%{prefix}_{}", self.tmp_id)
    }

    fn alloc_entry_slot(&mut self, ty: &str, align: u32) -> String {
        let name = self.next_tmp("stk");
        self.entry_allocas
            .push_str(&format!("  {name} = alloca {ty}, align {align}\n"));
        name
    }

    fn val_name(&self, v: ValueId) -> String {
        if let Some(ov) = self.val_overrides.get(&v) {
            ov.clone()
        } else {
            format!("%v{}", v.0)
        }
    }

    fn emit(mut self) -> Result<(String, usize), LlvmError> {
        let init_rt_args =
            self.options.crate_type == CrateType::Bin && !self.module.extern_fns.is_empty();
        let sym = resolve_fn_symbol(&self.func.name, self.func, self.options, init_rt_args);
        let (ret_sig, sret_param) = self.format_ret_abi(&self.func.ret_type);
        let mut param_sigs = Vec::new();
        if let Some(sp) = sret_param {
            param_sigs.push(sp);
        }

        // Format formal parameters and generate entry-block unpack/init code.
        let u_ty = self.target.usize_llvm_ty();
        let ptr_align = self.target.pointer_width_bytes();
        for param in &self.func.params {
            let vid = param.value;
            let v_idx = vid.0;
            match &param.ty {
                NirType::Scalar(s) => {
                    let ty = llvm_ssa_scalar_ty(*s, self.target);
                    let ext = scalar_ext_attr(*s);
                    param_sigs.push(format!("{ty} {ext}%v{v_idx}"));
                }
                NirType::Vec(elem, lanes) => {
                    let ty = llvm_vec_ty(*elem, *lanes, self.target);
                    param_sigs.push(format!("{ty} %v{v_idx}"));
                }
                NirType::RoSlice(_) => {
                    let p = format!("%p{v_idx}_ptr");
                    let l = format!("%p{v_idx}_len");
                    param_sigs.push(format!("ptr noalias readonly {p}"));
                    param_sigs.push(format!("{u_ty} {l}"));
                    self.caps.insert(vid, CapBinding::Slice { ptr: p, len: l });
                }
                NirType::MutSlice(_) => {
                    let p = format!("%p{v_idx}_ptr");
                    let l = format!("%p{v_idx}_len");
                    param_sigs.push(format!("ptr noalias {p}"));
                    param_sigs.push(format!("{u_ty} {l}"));
                    self.caps.insert(vid, CapBinding::Slice { ptr: p, len: l });
                }
                NirType::Arena => {
                    let p = format!("%p{v_idx}_ptr");
                    let l = format!("%p{v_idx}_len");
                    param_sigs.push(format!("ptr noalias {p}"));
                    param_sigs.push(format!("{u_ty} {l}"));
                    let off_slot = format!("%arena_off_{v_idx}");
                    self.entry_allocas.push_str(&format!(
                        "  {off_slot} = alloca {u_ty}, align {ptr_align}\n"
                    ));
                    self.entry_init.push_str(&format!(
                        "  store {u_ty} 0, ptr {off_slot}, align {ptr_align}\n"
                    ));
                    self.caps.insert(
                        vid,
                        CapBinding::Arena {
                            ptr: p,
                            len: l,
                            off_slot,
                        },
                    );
                }
                NirType::SoaRo(sname) => {
                    let schema = self.schemas[sname.as_str()];
                    let mut cols = Vec::with_capacity(schema.fields.len());
                    for fld in &schema.fields {
                        let p = format!("%p{v_idx}_{}_ptr", fld.name);
                        param_sigs.push(format!("ptr noalias readonly {p}"));
                        cols.push((fld.name.clone(), p));
                    }
                    let l = format!("%p{v_idx}_len");
                    param_sigs.push(format!("{u_ty} {l}"));
                    self.caps.insert(
                        vid,
                        CapBinding::Soa {
                            schema: sname.clone(),
                            cols,
                            len: l,
                        },
                    );
                }
                NirType::SoaMut(sname) => {
                    let schema = self.schemas[sname.as_str()];
                    let mut cols = Vec::with_capacity(schema.fields.len());
                    for fld in &schema.fields {
                        let p = format!("%p{v_idx}_{}_ptr", fld.name);
                        param_sigs.push(format!("ptr noalias {p}"));
                        cols.push((fld.name.clone(), p));
                    }
                    let l = format!("%p{v_idx}_len");
                    param_sigs.push(format!("{u_ty} {l}"));
                    self.caps.insert(
                        vid,
                        CapBinding::Soa {
                            schema: sname.clone(),
                            cols,
                            len: l,
                        },
                    );
                }
                NirType::Res(ok, err) => {
                    let abi = classify_res_abi(*ok, *err, self.target);
                    match abi.kind {
                        ResAbiKind::SretByval { use_byval } => {
                            let raw = format!("%p{v_idx}_byval");
                            if use_byval {
                                param_sigs.push(format!(
                                    "ptr readonly byval({}) align {} {raw}",
                                    abi.mem_ty, abi.align
                                ));
                            } else {
                                param_sigs.push(format!("ptr readonly {raw}"));
                            }
                            self.entry_init.push_str(&format!(
                                "  %v{v_idx} = load {}, ptr {raw}, align {}\n",
                                abi.mem_ty, abi.align
                            ));
                        }
                        ResAbiKind::DirectInt { param_bits, .. } => {
                            let raw = format!("%p{v_idx}_raw");
                            param_sigs.push(format!("i{param_bits} {raw}"));
                            let tmp = self.alloc_entry_slot(&abi.mem_ty, abi.align.max(8));
                            let bytes = (param_bits / 8).max(abi.size);
                            if bytes > abi.size {
                                // Ensure scratch buffer is large enough for `i64` store on AArch64.
                                let wide_tmp = self.alloc_entry_slot("i64", 8);
                                self.entry_init.push_str(&format!(
                                    "  store i{param_bits} {raw}, ptr {wide_tmp}, align 8\n\
                                     %v{v_idx} = load {}, ptr {wide_tmp}, align {}\n",
                                    abi.mem_ty, abi.align
                                ));
                            } else {
                                self.entry_init.push_str(&format!(
                                    "  store {} zeroinitializer, ptr {tmp}, align {}\n\
                                     store i{param_bits} {raw}, ptr {tmp}, align {}\n\
                                     %v{v_idx} = load {}, ptr {tmp}, align {}\n",
                                    abi.mem_ty, abi.align, abi.align, abi.mem_ty, abi.align
                                ));
                            }
                        }
                        ResAbiKind::X86Pair { hi_ty } => {
                            let lo = format!("%p{v_idx}_lo");
                            let hi = format!("%p{v_idx}_hi");
                            param_sigs.push(format!("i64 {lo}"));
                            param_sigs.push(format!("{hi_ty} {hi}"));
                            let tmp = self.alloc_entry_slot(&abi.mem_ty, abi.align.max(8));
                            let hi_ptr = self.next_tmp("res_hi_p");
                            self.entry_init.push_str(&format!(
                                "  store {} zeroinitializer, ptr {tmp}, align {}\n\
                                 store i64 {lo}, ptr {tmp}, align 8\n\
                                 {hi_ptr} = getelementptr inbounds i8, ptr {tmp}, i64 8\n\
                                 store {hi_ty} {hi}, ptr {hi_ptr}, align 8\n\
                                 %v{v_idx} = load {}, ptr {tmp}, align {}\n",
                                abi.mem_ty,
                                abi.align.max(8),
                                abi.mem_ty,
                                abi.align.max(8)
                            ));
                        }
                        ResAbiKind::Aarch64Array2I64 => {
                            let raw = format!("%p{v_idx}_arr");
                            param_sigs.push(format!("[2 x i64] {raw}"));
                            let tmp = self.alloc_entry_slot("[2 x i64]", 8);
                            self.entry_init.push_str(&format!(
                                "  store [2 x i64] {raw}, ptr {tmp}, align 8\n\
                                 %v{v_idx} = load {}, ptr {tmp}, align {}\n",
                                abi.mem_ty, abi.align
                            ));
                        }
                    }
                }
                NirType::Own(_) => {
                    let ptr_slot = format!("%own_ptr_{v_idx}");
                    let len_slot = format!("%own_len_{v_idx}");
                    self.entry_allocas.push_str(&format!(
                        "  {ptr_slot} = alloca ptr, align {ptr_align}\n\
                         {len_slot} = alloca {u_ty}, align {ptr_align}\n"
                    ));
                    self.own_ptr_slots.push(ptr_slot.clone());
                    self.caps.insert(
                        vid,
                        CapBinding::Own {
                            ptr_slot: ptr_slot.clone(),
                            len_slot: len_slot.clone(),
                        },
                    );
                    match classify_own_abi(self.target) {
                        OwnAbiKind::X86Pair => {
                            let p = format!("%p{v_idx}_ptr");
                            let l = format!("%p{v_idx}_len");
                            param_sigs.push(format!("ptr {p}"));
                            param_sigs.push(format!("i64 {l}"));
                            self.entry_init.push_str(&format!(
                                "  store ptr {p}, ptr {ptr_slot}, align {ptr_align}\n\
                                 store i64 {l}, ptr {len_slot}, align {ptr_align}\n"
                            ));
                        }
                        OwnAbiKind::Aarch64Array2I64 => {
                            let arr = format!("%p{v_idx}_arr");
                            param_sigs.push(format!("[2 x i64] {arr}"));
                            let tmp = self.alloc_entry_slot("[2 x i64]", 8);
                            let agg = self.next_tmp("own_agg");
                            let p = self.next_tmp("own_p");
                            let l = self.next_tmp("own_l");
                            self.entry_init.push_str(&format!(
                                "  store [2 x i64] {arr}, ptr {tmp}, align 8\n\
                                 {agg} = load {{ ptr, i64 }}, ptr {tmp}, align 8\n\
                                 {p} = extractvalue {{ ptr, i64 }} {agg}, 0\n\
                                 {l} = extractvalue {{ ptr, i64 }} {agg}, 1\n\
                                 store ptr {p}, ptr {ptr_slot}, align 8\n\
                                 store i64 {l}, ptr {len_slot}, align 8\n"
                            ));
                        }
                        OwnAbiKind::WasmSretByval => {
                            let raw = format!("%p{v_idx}_byval");
                            param_sigs
                                .push(format!("ptr readonly byval({{ ptr, i32 }}) align 4 {raw}"));
                            let agg = self.next_tmp("own_agg");
                            let p = self.next_tmp("own_p");
                            let l = self.next_tmp("own_l");
                            self.entry_init.push_str(&format!(
                                "  {agg} = load {{ ptr, i32 }}, ptr {raw}, align 4\n\
                                 {p} = extractvalue {{ ptr, i32 }} {agg}, 0\n\
                                 {l} = extractvalue {{ ptr, i32 }} {agg}, 1\n\
                                 store ptr {p}, ptr {ptr_slot}, align 4\n\
                                 store i32 {l}, ptr {len_slot}, align 4\n"
                            ));
                        }
                    }
                }
                NirType::Void
                | NirType::ReflexVec
                | NirType::ReflexSeq
                | NirType::ReflexBuf
                | NirType::ReflexDyn => {}
            }
        }

        // Pre-allocate all mutable stack slots (`NirSlot`) in `entry:`.
        for slot in &self.func.slots {
            let (ty, align) = self.slot_mem_ty_align(&slot.ty);
            self.entry_allocas.push_str(&format!(
                "  %slot_{} = alloca {ty}, align {align}\n",
                slot.id.0
            ));
        }

        // Pre-allocate linear `Own<T>` tracking slots for all non-param `Own` ValueIds in `entry:`.
        for (idx, ty) in self.func.value_types.iter().enumerate() {
            let vid = ValueId(idx as u32);
            if matches!(ty, NirType::Own(_)) && !self.caps.contains_key(&vid) {
                let ptr_slot = format!("%own_ptr_{idx}");
                let len_slot = format!("%own_len_{idx}");
                self.entry_allocas.push_str(&format!(
                    "  {ptr_slot} = alloca ptr, align {ptr_align}\n\
                     {len_slot} = alloca {u_ty}, align {ptr_align}\n"
                ));
                self.entry_init.push_str(&format!(
                    "  store ptr null, ptr {ptr_slot}, align {ptr_align}\n\
                     store {u_ty} 0, ptr {len_slot}, align {ptr_align}\n"
                ));
                self.own_ptr_slots.push(ptr_slot.clone());
                self.caps
                    .insert(vid, CapBinding::Own { ptr_slot, len_slot });
            }
        }

        // Emit all reachable basic blocks in Reverse Post-Order (dominators before dominated).
        let mut narrow_emitted = 0usize;
        let rpo = self.rpo.clone();
        for bb_idx in rpo {
            let block = &self.func.blocks[bb_idx];
            if self.skipped_blocks.contains(&block.id) {
                continue;
            }
            if let Some(matched) = self.narrow_plans.get(&block.id).cloned() {
                self.emit_narrow_simd_reduce(&matched)?;
                narrow_emitted += 1;
                continue;
            }

            let in_fast_math = self.fast_math_blocks.contains(&block.id);
            self.body_ir.push_str(&format!("bb{}:\n", block.id.0));
            for inst in &block.insts {
                self.emit_inst(inst, in_fast_math)?;
            }
            self.emit_terminator(block.id, &block.terminator)?;
        }

        // Stitch function definition: header + entry block + body blocks.
        let mut out = String::with_capacity(
            self.entry_allocas.len() + self.entry_init.len() + self.body_ir.len() + 256,
        );
        out.push_str(&format!(
            "define {ret_sig} @{sym}({}) #0 {{\nentry:\n",
            param_sigs.join(", ")
        ));
        out.push_str(&self.entry_allocas);
        out.push_str(&self.entry_init);
        if self.func.blocks.is_empty() {
            out.push_str("  unreachable\n");
        } else {
            out.push_str("  br label %bb0\n");
        }
        out.push_str(&self.body_ir);
        out.push_str("}\n");

        Ok((out, narrow_emitted))
    }

    fn format_ret_abi(&self, ret_ty: &NirType) -> (String, Option<String>) {
        match ret_ty {
            NirType::Void => ("void".to_string(), None),
            NirType::Scalar(s) => (
                format!(
                    "{}{}",
                    scalar_ext_attr(*s),
                    llvm_ssa_scalar_ty(*s, self.target)
                ),
                None,
            ),
            NirType::Vec(elem, lanes) => (llvm_vec_ty(*elem, *lanes, self.target), None),
            NirType::Res(ok, err) => {
                let abi = classify_res_abi(*ok, *err, self.target);
                match abi.kind {
                    ResAbiKind::SretByval { .. } => (
                        "void".to_string(),
                        Some(format!(
                            "ptr noalias sret({}) align {} %__sret",
                            abi.mem_ty, abi.align
                        )),
                    ),
                    ResAbiKind::DirectInt { ret_bits, .. } => (format!("i{ret_bits}"), None),
                    ResAbiKind::X86Pair { hi_ty } => (format!("{{ i64, {hi_ty} }}"), None),
                    ResAbiKind::Aarch64Array2I64 => ("[2 x i64]".to_string(), None),
                }
            }
            NirType::Own(_) => match classify_own_abi(self.target) {
                OwnAbiKind::X86Pair => ("{ ptr, i64 }".to_string(), None),
                OwnAbiKind::Aarch64Array2I64 => ("[2 x i64]".to_string(), None),
                OwnAbiKind::WasmSretByval => (
                    "void".to_string(),
                    Some("ptr noalias sret({ ptr, i32 }) align 4 %__sret".to_string()),
                ),
            },
            _ => ("void".to_string(), None),
        }
    }

    fn slot_mem_ty_align(&self, ty: &NirType) -> (String, u32) {
        match ty {
            NirType::Scalar(s) => {
                let (_, a) = scalar_size_align(*s, self.target);
                (llvm_mem_scalar_ty(*s, self.target).to_string(), a)
            }
            NirType::Vec(elem, lanes) => {
                let (es, _) = scalar_size_align(*elem, self.target);
                let total = (es * u32::from(*lanes)).min(64);
                (llvm_vec_ty(*elem, *lanes, self.target), total.max(4))
            }
            NirType::Res(ok, err) => {
                let abi = classify_res_abi(*ok, *err, self.target);
                (abi.mem_ty, abi.align)
            }
            NirType::Own(_) => (
                own_mem_ty(self.target).to_string(),
                self.target.pointer_width_bytes(),
            ),
            _ => ("i64".to_string(), 8),
        }
    }

    fn operand_ty(&self, op: NirOperand) -> NirType {
        match op {
            NirOperand::Const(c) => c.ty(),
            NirOperand::Value(v) => self.func.value_types[v.0 as usize].clone(),
        }
    }

    fn operand_scalar(&self, op: NirOperand) -> ScalarType {
        match self.operand_ty(op) {
            NirType::Scalar(s) => s,
            other => panic!("expected scalar operand, got {other:?}"),
        }
    }

    fn fmt_const(&self, c: NirConst) -> String {
        match c {
            NirConst::I8(v) => v.to_string(),
            NirConst::I16(v) => v.to_string(),
            NirConst::I32(v) => v.to_string(),
            NirConst::I64(v) => v.to_string(),
            NirConst::I128(v) => v.to_string(),
            NirConst::U8(v) => v.to_string(),
            NirConst::U16(v) => v.to_string(),
            NirConst::U32(v) => v.to_string(),
            NirConst::U64(v) => v.to_string(),
            NirConst::U128(v) => v.to_string(),
            NirConst::Usize(v) => {
                if self.target.is_wasm32() {
                    (v as u32).to_string()
                } else {
                    v.to_string()
                }
            }
            NirConst::F16(bits) | NirConst::BF16(bits) => bits.to_string(),
            NirConst::F32(v) => llvm_f32_const(v),
            NirConst::F64(v) => llvm_f64_const(v),
            NirConst::Bool(b) => if b { "true" } else { "false" }.to_string(),
        }
    }

    fn fmt_operand(&self, op: NirOperand) -> String {
        match op {
            NirOperand::Value(v) => self.val_name(v),
            NirOperand::Const(c) => self.fmt_const(c),
        }
    }

    fn emit_to_f32(&mut self, ty: ScalarType, val: &str) -> String {
        match ty {
            ScalarType::F16 => {
                self.decls.require_f16();
                let t = self.next_tmp("f16_f32");
                self.body_ir.push_str(&format!(
                    "  {t} = call fastcc float @__noesis_f16_to_f32(i16 {val})\n"
                ));
                t
            }
            ScalarType::BF16 => {
                self.decls.require_bf16();
                let t = self.next_tmp("bf16_f32");
                self.body_ir.push_str(&format!(
                    "  {t} = call fastcc float @__noesis_bf16_to_f32(i16 {val})\n"
                ));
                t
            }
            _ => val.to_string(),
        }
    }

    fn emit_from_f32(&mut self, ty: ScalarType, val: &str, dst: &str) {
        match ty {
            ScalarType::F16 => {
                self.decls.require_f16();
                self.body_ir.push_str(&format!(
                    "  {dst} = call fastcc i16 @__noesis_f32_to_f16(float {val})\n"
                ));
            }
            ScalarType::BF16 => {
                self.decls.require_bf16();
                self.body_ir.push_str(&format!(
                    "  {dst} = call fastcc i16 @__noesis_f32_to_bf16(float {val})\n"
                ));
            }
            _ => unreachable!(),
        }
    }

    fn emit_cleanup_live_owns(&mut self) {
        if self.own_ptr_slots.is_empty() {
            return;
        }
        self.decls
            .add_libc_alloc("declare void @free(ptr) nounwind");
        let ptr_align = self.target.pointer_width_bytes();
        let slots = self.own_ptr_slots.clone();
        for slot in slots {
            let p = self.next_tmp("oom_free_p");
            self.body_ir.push_str(&format!(
                "  {p} = load ptr, ptr {slot}, align {ptr_align}\n\
                 call void @free(ptr {p})\n\
                 store ptr null, ptr {slot}, align {ptr_align}\n"
            ));
        }
    }

    fn emit_default_return(&mut self) {
        self.emit_cleanup_live_owns();
        match &self.func.ret_type {
            NirType::Void => {
                self.body_ir.push_str("  ret void\n");
            }
            NirType::Scalar(s) => {
                let ty = llvm_ssa_scalar_ty(*s, self.target);
                let z = match s {
                    ScalarType::F32 | ScalarType::F64 => "0.0",
                    ScalarType::Bool => "false",
                    _ => "0",
                };
                self.body_ir.push_str(&format!("  ret {ty} {z}\n"));
            }
            NirType::Vec(elem, lanes) => {
                let ty = llvm_vec_ty(*elem, *lanes, self.target);
                self.body_ir
                    .push_str(&format!("  ret {ty} zeroinitializer\n"));
            }
            NirType::Res(ok, err) => {
                let abi = classify_res_abi(*ok, *err, self.target);
                match abi.kind {
                    ResAbiKind::SretByval { .. } => {
                        self.body_ir.push_str(&format!(
                            "  store {} zeroinitializer, ptr %__sret, align {}\n  ret void\n",
                            abi.mem_ty, abi.align
                        ));
                    }
                    ResAbiKind::DirectInt { ret_bits, .. } => {
                        self.body_ir.push_str(&format!("  ret i{ret_bits} 0\n"));
                    }
                    ResAbiKind::X86Pair { hi_ty } => {
                        self.body_ir
                            .push_str(&format!("  ret {{ i64, {hi_ty} }} zeroinitializer\n"));
                    }
                    ResAbiKind::Aarch64Array2I64 => {
                        self.body_ir.push_str("  ret [2 x i64] zeroinitializer\n");
                    }
                }
            }
            NirType::Own(_) => match classify_own_abi(self.target) {
                OwnAbiKind::X86Pair => {
                    self.body_ir
                        .push_str("  ret { ptr, i64 } zeroinitializer\n");
                }
                OwnAbiKind::Aarch64Array2I64 => {
                    self.body_ir.push_str("  ret [2 x i64] zeroinitializer\n");
                }
                OwnAbiKind::WasmSretByval => {
                    self.body_ir.push_str(
                        "  store { ptr, i32 } zeroinitializer, ptr %__sret, align 4\n  ret void\n",
                    );
                }
            },
            _ => {
                self.body_ir.push_str("  ret void\n");
            }
        }
    }

    fn emit_terminator(&mut self, bb: BlockId, term: &NirTerminator) -> Result<(), LlvmError> {
        match term {
            NirTerminator::Jump(target_bb) => {
                if let Some(&md_id) = self.vec_backedges.get(&(bb, *target_bb)) {
                    self.body_ir.push_str(&format!(
                        "  br label %bb{}, !llvm.loop !{md_id}\n",
                        target_bb.0
                    ));
                } else {
                    self.body_ir
                        .push_str(&format!("  br label %bb{}\n", target_bb.0));
                }
            }
            NirTerminator::CondBranch {
                cond,
                then_bb,
                else_bb,
            } => {
                let c = self.fmt_operand(*cond);
                self.body_ir.push_str(&format!(
                    "  br i1 {c}, label %bb{}, label %bb{}\n",
                    then_bb.0, else_bb.0
                ));
            }
            NirTerminator::Unreachable => {
                self.body_ir.push_str("  unreachable\n");
            }
            NirTerminator::Return(None) => {
                self.body_ir.push_str("  ret void\n");
            }
            NirTerminator::Return(Some(op)) => {
                self.emit_value_return(*op)?;
            }
        }
        Ok(())
    }

    fn emit_value_return(&mut self, op: NirOperand) -> Result<(), LlvmError> {
        match &self.func.ret_type {
            NirType::Void => {
                self.body_ir.push_str("  ret void\n");
            }
            NirType::Scalar(s) => {
                let ty = llvm_ssa_scalar_ty(*s, self.target);
                let v = self.fmt_operand(op);
                self.body_ir.push_str(&format!("  ret {ty} {v}\n"));
            }
            NirType::Vec(elem, lanes) => {
                let ty = llvm_vec_ty(*elem, *lanes, self.target);
                let v = self.fmt_operand(op);
                self.body_ir.push_str(&format!("  ret {ty} {v}\n"));
            }
            NirType::Res(ok, err) => {
                let v = self.fmt_operand(op);
                let abi = classify_res_abi(*ok, *err, self.target);
                match abi.kind {
                    ResAbiKind::SretByval { .. } => {
                        self.body_ir.push_str(&format!(
                            "  store {} {v}, ptr %__sret, align {}\n  ret void\n",
                            abi.mem_ty, abi.align
                        ));
                    }
                    ResAbiKind::DirectInt { ret_bits, .. } => {
                        let tmp = self.alloc_entry_slot(&abi.mem_ty, abi.align.max(8));
                        let r = self.next_tmp("ret_i");
                        self.body_ir.push_str(&format!(
                            "  store {} zeroinitializer, ptr {tmp}, align {}\n\
                             store {} {v}, ptr {tmp}, align {}\n\
                             {r} = load i{ret_bits}, ptr {tmp}, align {}\n\
                             ret i{ret_bits} {r}\n",
                            abi.mem_ty, abi.align, abi.mem_ty, abi.align, abi.align
                        ));
                    }
                    ResAbiKind::X86Pair { hi_ty } => {
                        let tmp = self.alloc_entry_slot(&abi.mem_ty, abi.align.max(8));
                        let lo = self.next_tmp("ret_lo");
                        let hi_p = self.next_tmp("ret_hi_p");
                        let hi = self.next_tmp("ret_hi");
                        let p0 = self.next_tmp("ret_p0");
                        let p1 = self.next_tmp("ret_p1");
                        self.body_ir.push_str(&format!(
                            "  store {} zeroinitializer, ptr {tmp}, align {}\n\
                             store {} {v}, ptr {tmp}, align {}\n\
                             {lo} = load i64, ptr {tmp}, align 8\n\
                             {hi_p} = getelementptr inbounds i8, ptr {tmp}, i64 8\n\
                             {hi} = load {hi_ty}, ptr {hi_p}, align 8\n\
                             {p0} = insertvalue {{ i64, {hi_ty} }} undef, i64 {lo}, 0\n\
                             {p1} = insertvalue {{ i64, {hi_ty} }} {p0}, {hi_ty} {hi}, 1\n\
                             ret {{ i64, {hi_ty} }} {p1}\n",
                            abi.mem_ty,
                            abi.align.max(8),
                            abi.mem_ty,
                            abi.align.max(8)
                        ));
                    }
                    ResAbiKind::Aarch64Array2I64 => {
                        let tmp = self.alloc_entry_slot("[2 x i64]", 8);
                        let r = self.next_tmp("ret_a");
                        self.body_ir.push_str(&format!(
                            "  store [2 x i64] zeroinitializer, ptr {tmp}, align 8\n\
                             store {} {v}, ptr {tmp}, align 8\n\
                             {r} = load [2 x i64], ptr {tmp}, align 8\n\
                             ret [2 x i64] {r}\n",
                            abi.mem_ty
                        ));
                    }
                }
            }
            NirType::Own(_) => {
                let NirOperand::Value(vid) = op else {
                    return Err(LlvmError::Unsupported(
                        "cannot return constant for `own<T>`".to_string(),
                    ));
                };
                let (ptr_slot, len_slot) = match self.caps.get(&vid).cloned() {
                    Some(CapBinding::Own { ptr_slot, len_slot }) => (ptr_slot, len_slot),
                    _ => {
                        return Err(LlvmError::Unsupported(format!(
                            "missing own binding for %v{}",
                            vid.0
                        )));
                    }
                };
                let u_ty = self.target.usize_llvm_ty();
                let ptr_align = self.target.pointer_width_bytes();
                let p = self.next_tmp("ret_own_p");
                let l = self.next_tmp("ret_own_l");
                self.body_ir.push_str(&format!(
                    "  {p} = load ptr, ptr {ptr_slot}, align {ptr_align}\n\
                     {l} = load {u_ty}, ptr {len_slot}, align {ptr_align}\n\
                     store ptr null, ptr {ptr_slot}, align {ptr_align}\n"
                ));
                match classify_own_abi(self.target) {
                    OwnAbiKind::X86Pair => {
                        let s0 = self.next_tmp("ret_own0");
                        let s1 = self.next_tmp("ret_own1");
                        self.body_ir.push_str(&format!(
                            "  {s0} = insertvalue {{ ptr, i64 }} undef, ptr {p}, 0\n\
                             {s1} = insertvalue {{ ptr, i64 }} {s0}, i64 {l}, 1\n\
                             ret {{ ptr, i64 }} {s1}\n"
                        ));
                    }
                    OwnAbiKind::Aarch64Array2I64 => {
                        let tmp = self.alloc_entry_slot("[2 x i64]", 8);
                        let s0 = self.next_tmp("ret_own0");
                        let s1 = self.next_tmp("ret_own1");
                        let arr = self.next_tmp("ret_own_arr");
                        self.body_ir.push_str(&format!(
                            "  {s0} = insertvalue {{ ptr, i64 }} undef, ptr {p}, 0\n\
                             {s1} = insertvalue {{ ptr, i64 }} {s0}, i64 {l}, 1\n\
                             store {{ ptr, i64 }} {s1}, ptr {tmp}, align 8\n\
                             {arr} = load [2 x i64], ptr {tmp}, align 8\n\
                             ret [2 x i64] {arr}\n"
                        ));
                    }
                    OwnAbiKind::WasmSretByval => {
                        let s0 = self.next_tmp("ret_own0");
                        let s1 = self.next_tmp("ret_own1");
                        self.body_ir.push_str(&format!(
                            "  {s0} = insertvalue {{ ptr, i32 }} undef, ptr {p}, 0\n\
                             {s1} = insertvalue {{ ptr, i32 }} {s0}, i32 {l}, 1\n\
                             store {{ ptr, i32 }} {s1}, ptr %__sret, align 4\n\
                             ret void\n"
                        ));
                    }
                }
            }
            other => {
                return Err(LlvmError::Unsupported(format!(
                    "unsupported return type `{}`",
                    other.display_name()
                )));
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Narrow-Lane SIMD Strip-Mining Codegen Directly in LLVM 18 IR
    // -----------------------------------------------------------------------

    fn emit_narrow_simd_reduce(&mut self, m: &MatchedNarrowReduce) -> Result<(), LlvmError> {
        let u_ty = self.target.usize_llvm_ty();
        let ptr_align = self.target.pointer_width_bytes();
        let acc_ty = llvm_ssa_scalar_ty(m.plan.acc_type, self.target);
        let (_, acc_align) = scalar_size_align(m.plan.acc_type, self.target);

        let (narrow_ty, narrow_align, lanes, lane_shift, max_blocks): (
            &str,
            u32,
            usize,
            u32,
            usize,
        ) = match m.plan.lane_type {
            NarrowLaneType::U8 => {
                let l: usize = if self.options.target.prefers_512_bit() {
                    64
                } else if self.target.is_wasm32() {
                    16
                } else {
                    32
                };
                let shift = l.trailing_zeros();
                let mb = m.plan.max_strip_mine_blocks.min(252);
                ("i8", 1, l, shift, mb)
            }
            NarrowLaneType::U16 => {
                let l: usize = if self.options.target.prefers_512_bit() {
                    32
                } else if self.target.is_wasm32() {
                    8
                } else {
                    16
                };
                let shift = l.trailing_zeros();
                let mb = m.plan.max_strip_mine_blocks.min(65535);
                ("i16", 2, l, shift, mb)
            }
        };

        let lanes_arr_ty = format!("[{lanes} x {narrow_ty}]");
        let lanes_slot = self.alloc_entry_slot(&lanes_arr_ty, 64);

        let hdr_id = m.plan.header.0;
        let lbl_outer_body = format!("ns_{hdr_id}_outer_body");
        let lbl_blk_hdr = format!("ns_{hdr_id}_blk_hdr");
        let lbl_lane_hdr = format!("ns_{hdr_id}_lane_hdr");
        let lbl_lane_body = format!("ns_{hdr_id}_lane_body");
        let lbl_blk_latch = format!("ns_{hdr_id}_blk_latch");
        let lbl_widen_hdr = format!("ns_{hdr_id}_widen_hdr");
        let lbl_widen_body = format!("ns_{hdr_id}_widen_body");
        let lbl_outer_latch = format!("ns_{hdr_id}_outer_latch");
        let lbl_tail_hdr = format!("ns_{hdr_id}_tail_hdr");
        let lbl_tail_body = format!("ns_{hdr_id}_tail_body");
        let lbl_exit = format!("bb{}", m.exit_bb.0);

        let total_s = self.fmt_operand(m.count_op);
        let iv_slot_s = format!("%slot_{}", m.iv_slot.0);
        let acc_slot_s = format!("%slot_{}", m.acc_slot.0);

        // Outer chunk loop header (`bb<header>`)
        let base_v = self.next_tmp("ns_base");
        let base_end = self.next_tmp("ns_bend");
        let has_chunk = self.next_tmp("ns_hchk");
        let no_wrap = self.next_tmp("ns_nw");
        let can_vec = self.next_tmp("ns_cvec");
        self.body_ir.push_str(&format!(
            "bb{hdr_id}:\n\
             {base_v} = load {u_ty}, ptr {iv_slot_s}, align {ptr_align}\n\
             {base_end} = add {u_ty} {base_v}, {lanes}\n\
             {has_chunk} = icmp ule {u_ty} {base_end}, {total_s}\n\
             {no_wrap} = icmp uge {u_ty} {base_end}, {base_v}\n\
             {can_vec} = and i1 {has_chunk}, {no_wrap}\n\
             br i1 {can_vec}, label %{lbl_outer_body}, label %{lbl_tail_hdr}\n"
        ));

        // Outer body: zero narrow lane array and compute capped chunk step count (`<= max_blocks`).
        let rem = self.next_tmp("ns_rem");
        let raw_steps = self.next_tmp("ns_rsteps");
        let too_many = self.next_tmp("ns_tm");
        let steps = self.next_tmp("ns_steps");
        self.body_ir.push_str(&format!(
            "{lbl_outer_body}:\n\
             store {lanes_arr_ty} zeroinitializer, ptr {lanes_slot}, align 64\n\
             {rem} = sub {u_ty} {total_s}, {base_v}\n\
             {raw_steps} = lshr {u_ty} {rem}, {lane_shift}\n\
             {too_many} = icmp ugt {u_ty} {raw_steps}, {max_blocks}\n\
             {steps} = select i1 {too_many}, {u_ty} {max_blocks}, {u_ty} {raw_steps}\n\
             br label %{lbl_blk_hdr}\n"
        ));

        // Block strip-mining loop header
        let blk = self.next_tmp("ns_blk");
        let blk_next = self.next_tmp("ns_blk_n");
        let cur_base = self.next_tmp("ns_cbase");
        let next_base = self.next_tmp("ns_nbase");
        let blk_cmp = self.next_tmp("ns_bcmp");
        self.body_ir.push_str(&format!(
            "{lbl_blk_hdr}:\n\
             {blk} = phi {u_ty} [ 0, %{lbl_outer_body} ], [ {blk_next}, %{lbl_blk_latch} ]\n\
             {cur_base} = phi {u_ty} [ {base_v}, %{lbl_outer_body} ], [ {next_base}, %{lbl_blk_latch} ]\n\
             {blk_cmp} = icmp ult {u_ty} {blk}, {steps}\n\
             br i1 {blk_cmp}, label %{lbl_lane_hdr}, label %{lbl_widen_hdr}\n"
        ));

        // Vectorized inner lane loop (`lane = 0..lanes`)
        let lane = self.next_tmp("ns_lane");
        let lane_next = self.next_tmp("ns_lane_n");
        let lane_cmp = self.next_tmp("ns_lcmp");
        let lane_idx = self.next_tmp("ns_idx");
        self.body_ir.push_str(&format!(
            "{lbl_lane_hdr}:\n\
             {lane} = phi {u_ty} [ 0, %{lbl_blk_hdr} ], [ {lane_next}, %{lbl_lane_body} ]\n\
             {lane_cmp} = icmp ult {u_ty} {lane}, {lanes}\n\
             br i1 {lane_cmp}, label %{lbl_lane_body}, label %{lbl_blk_latch}\n"
        ));

        // Emit cloned pure body inside `lane_body` with `iv_vid -> lane_idx`.
        self.body_ir.push_str(&format!(
            "{lbl_lane_body}:\n\
             {lane_idx} = add {u_ty} {cur_base}, {lane}\n"
        ));
        let saved_overrides = self.val_overrides.clone();
        self.val_overrides.insert(m.iv_vid, lane_idx);
        for inst in &m.body_insts {
            for dv in inst.defined_values() {
                let fresh = self.next_tmp(&format!("nl_v{}", dv.0));
                self.val_overrides.insert(dv, fresh);
            }
            self.emit_inst(inst, false)?;
        }
        let y_lane_s = self.fmt_operand(m.yield_op);
        let y_narrow = self.next_tmp("ns_yn");
        let lp = self.next_tmp("ns_lp");
        let lcur = self.next_tmp("ns_lcur");
        let lnext = self.next_tmp("ns_lnext");
        let lane_loop_md = self.md_pool.new_loop_node(false);
        self.body_ir.push_str(&format!(
            "  {y_narrow} = trunc {acc_ty} {y_lane_s} to {narrow_ty}\n\
             {lp} = getelementptr inbounds {lanes_arr_ty}, ptr {lanes_slot}, {u_ty} 0, {u_ty} {lane}\n\
             {lcur} = load {narrow_ty}, ptr {lp}, align {narrow_align}\n\
             {lnext} = add {narrow_ty} {lcur}, {y_narrow}\n\
             store {narrow_ty} {lnext}, ptr {lp}, align {narrow_align}\n\
             {lane_next} = add nuw nsw {u_ty} {lane}, 1\n\
             br label %{lbl_lane_hdr}, !llvm.loop !{lane_loop_md}\n"
        ));
        self.val_overrides = saved_overrides.clone();

        // Block latch
        self.body_ir.push_str(&format!(
            "{lbl_blk_latch}:\n\
             {next_base} = add {u_ty} {cur_base}, {lanes}\n\
             {blk_next} = add nuw nsw {u_ty} {blk}, 1\n\
             br label %{lbl_blk_hdr}\n"
        ));

        // Horizontal widening loop (`lanes[0..lanes]` -> wide accumulator slot)
        let wlane = self.next_tmp("ns_wl");
        let wlane_next = self.next_tmp("ns_wl_n");
        let wcmp = self.next_tmp("ns_wcmp");
        let wlp = self.next_tmp("ns_wlp");
        let wv = self.next_tmp("ns_wv");
        let wv_wide = self.next_tmp("ns_wvw");
        let acur = self.next_tmp("ns_acur");
        let anext = self.next_tmp("ns_anext");
        self.body_ir.push_str(&format!(
            "{lbl_widen_hdr}:\n\
             {wlane} = phi {u_ty} [ 0, %{lbl_blk_hdr} ], [ {wlane_next}, %{lbl_widen_body} ]\n\
             {wcmp} = icmp ult {u_ty} {wlane}, {lanes}\n\
             br i1 {wcmp}, label %{lbl_widen_body}, label %{lbl_outer_latch}\n\
             {lbl_widen_body}:\n\
             {wlp} = getelementptr inbounds {lanes_arr_ty}, ptr {lanes_slot}, {u_ty} 0, {u_ty} {wlane}\n\
             {wv} = load {narrow_ty}, ptr {wlp}, align {narrow_align}\n\
             {wv_wide} = zext {narrow_ty} {wv} to {acc_ty}\n\
             {acur} = load {acc_ty}, ptr {acc_slot_s}, align {acc_align}\n\
             {anext} = add {acc_ty} {acur}, {wv_wide}\n\
             store {acc_ty} {anext}, ptr {acc_slot_s}, align {acc_align}\n\
             {wlane_next} = add nuw nsw {u_ty} {wlane}, 1\n\
             br label %{lbl_widen_hdr}\n\
             {lbl_outer_latch}:\n\
             store {u_ty} {cur_base}, ptr {iv_slot_s}, align {ptr_align}\n\
             br label %bb{hdr_id}\n"
        ));

        // Scalar tail loop for remaining `< lanes` elements
        let ti = self.next_tmp("ns_ti");
        let tcmp = self.next_tmp("ns_tcmp");
        self.body_ir.push_str(&format!(
            "{lbl_tail_hdr}:\n\
             {ti} = load {u_ty}, ptr {iv_slot_s}, align {ptr_align}\n\
             {tcmp} = icmp ult {u_ty} {ti}, {total_s}\n\
             br i1 {tcmp}, label %{lbl_tail_body}, label %{lbl_exit}\n\
             {lbl_tail_body}:\n"
        ));
        self.val_overrides.insert(m.iv_vid, ti.clone());
        for inst in &m.body_insts {
            for dv in inst.defined_values() {
                let fresh = self.next_tmp(&format!("nt_v{}", dv.0));
                self.val_overrides.insert(dv, fresh);
            }
            self.emit_inst(inst, false)?;
        }
        let y_tail_s = self.fmt_operand(m.yield_op);
        let tacur = self.next_tmp("ns_tacur");
        let tanext = self.next_tmp("ns_tanext");
        let ti_next = self.next_tmp("ns_ti_n");
        self.body_ir.push_str(&format!(
            "  {tacur} = load {acc_ty}, ptr {acc_slot_s}, align {acc_align}\n\
             {tanext} = add {acc_ty} {tacur}, {y_tail_s}\n\
             store {acc_ty} {tanext}, ptr {acc_slot_s}, align {acc_align}\n\
             {ti_next} = add {u_ty} {ti}, 1\n\
             store {u_ty} {ti_next}, ptr {iv_slot_s}, align {ptr_align}\n\
             br label %{lbl_tail_hdr}\n"
        ));
        self.val_overrides = saved_overrides;

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Instruction Lowering
    // -----------------------------------------------------------------------

    fn emit_inst(&mut self, inst: &NirInst, fast_math: bool) -> Result<(), LlvmError> {
        let u_ty = self.target.usize_llvm_ty();
        let ptr_align = self.target.pointer_width_bytes();
        let fm = if fast_math { "reassoc contract " } else { "" };

        match inst {
            NirInst::Requires(_) | NirInst::Ensures(_) => {
                // Statically discharged compile-time contracts: zero runtime instructions.
            }
            NirInst::Copy { dst, src } => {
                let dst_ty = self.func.value_types[dst.0 as usize].clone();
                let dst_s = self.val_name(*dst);
                match dst_ty {
                    NirType::Scalar(s) => {
                        let ty = llvm_ssa_scalar_ty(s, self.target);
                        let src_s = self.fmt_operand(*src);
                        if s.is_float() && !s.is_soft_float() {
                            self.body_ir
                                .push_str(&format!("  {dst_s} = fadd {ty} {src_s}, -0.0\n"));
                        } else if s == ScalarType::Bool {
                            self.body_ir
                                .push_str(&format!("  {dst_s} = or i1 {src_s}, false\n"));
                        } else {
                            self.body_ir
                                .push_str(&format!("  {dst_s} = add {ty} {src_s}, 0\n"));
                        }
                        if s == ScalarType::Usize {
                            if let NirOperand::Value(sv) = *src {
                                if let Some(flag) = self.noovf_flags.get(&sv).cloned() {
                                    self.noovf_flags.insert(*dst, flag);
                                }
                            }
                        }
                    }
                    NirType::Vec(elem, lanes) => {
                        let ty = llvm_vec_ty(elem, lanes, self.target);
                        let src_s = self.fmt_operand(*src);
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = select i1 true, {ty} {src_s}, {ty} {src_s}\n"
                        ));
                    }
                    NirType::Res(ok, err) => {
                        let abi = classify_res_abi(ok, err, self.target);
                        let src_s = self.fmt_operand(*src);
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = select i1 true, {} {src_s}, {} {src_s}\n",
                            abi.mem_ty, abi.mem_ty
                        ));
                    }
                    NirType::RoSlice(_)
                    | NirType::MutSlice(_)
                    | NirType::SoaRo(_)
                    | NirType::SoaMut(_)
                    | NirType::Arena
                    | NirType::Own(_) => {
                        if let NirOperand::Value(sv) = *src {
                            if let Some(binding) = self.caps.get(&sv).cloned() {
                                self.caps.insert(*dst, binding);
                            }
                        }
                    }
                    _ => {}
                }
            }
            NirInst::SlotLoad { dst, slot } => {
                let dst_ty = self.func.value_types[dst.0 as usize].clone();
                let dst_s = self.val_name(*dst);
                let (mem_ty, align) = self.slot_mem_ty_align(&dst_ty);
                if dst_ty == NirType::Scalar(ScalarType::Bool) {
                    let b = self.next_tmp("sld_b");
                    self.body_ir.push_str(&format!(
                        "  {b} = load i8, ptr %slot_{}, align 1\n\
                         {dst_s} = trunc i8 {b} to i1\n",
                        slot.0
                    ));
                } else {
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = load {mem_ty}, ptr %slot_{}, align {align}\n",
                        slot.0
                    ));
                }
            }
            NirInst::SlotStore { slot, value } => {
                let slot_ty = self.func.slots[slot.0 as usize].ty.clone();
                let (mem_ty, align) = self.slot_mem_ty_align(&slot_ty);
                let val_s = self.fmt_operand(*value);
                if slot_ty == NirType::Scalar(ScalarType::Bool) {
                    let b = self.next_tmp("sst_b");
                    self.body_ir.push_str(&format!(
                        "  {b} = zext i1 {val_s} to i8\n\
                         store i8 {b}, ptr %slot_{}, align 1\n",
                        slot.0
                    ));
                } else {
                    self.body_ir.push_str(&format!(
                        "  store {mem_ty} {val_s}, ptr %slot_{}, align {align}\n",
                        slot.0
                    ));
                }
            }
            NirInst::Len { dst, src } => {
                let dst_s = self.val_name(*dst);
                match self.caps.get(src).cloned() {
                    Some(
                        CapBinding::Slice { len, .. }
                        | CapBinding::Arena { len, .. }
                        | CapBinding::Soa { len, .. },
                    ) => {
                        self.body_ir
                            .push_str(&format!("  {dst_s} = add {u_ty} {len}, 0\n"));
                    }
                    Some(CapBinding::Own { len_slot, .. }) => {
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = load {u_ty}, ptr {len_slot}, align {ptr_align}\n"
                        ));
                    }
                    None => {
                        return Err(LlvmError::Unsupported(format!(
                            "`len` on unknown capability %v{}",
                            src.0
                        )));
                    }
                }
            }
            NirInst::MulChecked { dst, lhs, rhs } => {
                let dst_s = self.val_name(*dst);
                let a = self.fmt_operand(*lhs);
                let b = self.fmt_operand(*rhs);
                self.decls.add_intrinsic(format!(
                    "declare {{ {u_ty}, i1 }} @llvm.umul.with.overflow.{u_ty}({u_ty}, {u_ty})"
                ));
                let res = self.next_tmp("mulchk");
                let ovf = self.next_tmp("mulovf");
                let lbl_fail = self.next_tmp("mul_fail")[1..].to_string();
                let lbl_ok = self.next_tmp("mul_ok")[1..].to_string();
                self.body_ir.push_str(&format!(
                    "  {res} = call {{ {u_ty}, i1 }} @llvm.umul.with.overflow.{u_ty}({u_ty} {a}, {u_ty} {b})\n\
                     {dst_s} = extractvalue {{ {u_ty}, i1 }} {res}, 0\n\
                     {ovf} = extractvalue {{ {u_ty}, i1 }} {res}, 1\n\
                     br i1 {ovf}, label %{lbl_fail}, label %{lbl_ok}\n\
                     {lbl_fail}:\n"
                ));
                self.emit_default_return();
                self.body_ir.push_str(&format!("{lbl_ok}:\n"));
            }
            NirInst::BinOp { dst, op, lhs, rhs } => {
                self.emit_binop(*dst, *op, *lhs, *rhs, fm)?;
            }
            NirInst::Fma { dst, a, b, c } => {
                self.emit_fma(*dst, *a, *b, *c, fm)?;
            }
            NirInst::Clamp { dst, x, lo, hi } => {
                self.emit_clamp(*dst, *x, *lo, *hi)?;
            }
            NirInst::UnaryOp { dst, op, src } => {
                self.emit_unary(*dst, *op, *src)?;
            }
            NirInst::Cmp { dst, op, lhs, rhs } => {
                self.emit_cmp(*dst, *op, *lhs, *rhs)?;
            }
            NirInst::Select {
                dst,
                cond,
                on_true,
                on_false,
            } => {
                let dst_ty = self.func.value_types[dst.0 as usize].clone();
                let dst_s = self.val_name(*dst);
                let c = self.fmt_operand(*cond);
                let t = self.fmt_operand(*on_true);
                let f = self.fmt_operand(*on_false);
                let llvm_ty = match dst_ty {
                    NirType::Scalar(s) => llvm_ssa_scalar_ty(s, self.target).to_string(),
                    NirType::Vec(e, l) => llvm_vec_ty(e, l, self.target),
                    NirType::Res(ok, err) => classify_res_abi(ok, err, self.target).mem_ty,
                    other => {
                        return Err(LlvmError::Unsupported(format!(
                            "select on unsupported type `{}`",
                            other.display_name()
                        )));
                    }
                };
                if fast_math {
                    // Keep select vectorizable cleanly without interfering with loop vectorizer.
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = select i1 {c}, {llvm_ty} {t}, {llvm_ty} {f}\n"
                    ));
                } else {
                    let unpred = self.md_pool.unpredictable();
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = select i1 {c}, {llvm_ty} {t}, {llvm_ty} {f}, !unpredictable !{unpred}\n"
                    ));
                }
            }
            NirInst::Cast { dst, src } => {
                self.emit_cast(*dst, *src)?;
            }
            NirInst::SliceLoad { dst, slice, index } => {
                let dst_s = self.val_name(*dst);
                let NirType::Scalar(elem_ty) = self.func.value_types[dst.0 as usize] else {
                    return Err(LlvmError::Unsupported("non-scalar slice load".to_string()));
                };
                let ptr = self.slice_ptr(*slice)?;
                let idx = self.fmt_operand(*index);
                let mem_ty = llvm_mem_scalar_ty(elem_ty, self.target);
                let (_, align) = scalar_size_align(elem_ty, self.target);
                let gep = self.next_tmp("ld_p");
                if elem_ty == ScalarType::Bool {
                    let b = self.next_tmp("ld_b");
                    self.body_ir.push_str(&format!(
                        "  {gep} = getelementptr inbounds i8, ptr {ptr}, {u_ty} {idx}\n\
                         {b} = load i8, ptr {gep}, align 1\n\
                         {dst_s} = trunc i8 {b} to i1\n"
                    ));
                } else {
                    self.body_ir.push_str(&format!(
                        "  {gep} = getelementptr inbounds {mem_ty}, ptr {ptr}, {u_ty} {idx}\n\
                         {dst_s} = load {mem_ty}, ptr {gep}, align {align}\n"
                    ));
                }
            }
            NirInst::SliceStore {
                slice,
                index,
                value,
            } => {
                let elem_ty = self.func.value_types[slice.0 as usize]
                    .slice_elem()
                    .ok_or_else(|| {
                        LlvmError::Unsupported("slice store on non-slice".to_string())
                    })?;
                let ptr = self.slice_ptr(*slice)?;
                let idx = self.fmt_operand(*index);
                let val = self.fmt_operand(*value);
                let mem_ty = llvm_mem_scalar_ty(elem_ty, self.target);
                let (_, align) = scalar_size_align(elem_ty, self.target);
                let gep = self.next_tmp("st_p");
                if elem_ty == ScalarType::Bool {
                    let b = self.next_tmp("st_b");
                    self.body_ir.push_str(&format!(
                        "  {gep} = getelementptr inbounds i8, ptr {ptr}, {u_ty} {idx}\n\
                         {b} = zext i1 {val} to i8\n\
                         store i8 {b}, ptr {gep}, align 1\n"
                    ));
                } else {
                    self.body_ir.push_str(&format!(
                        "  {gep} = getelementptr inbounds {mem_ty}, ptr {ptr}, {u_ty} {idx}\n\
                         store {mem_ty} {val}, ptr {gep}, align {align}\n"
                    ));
                }
            }
            NirInst::Prefetch { slice, index } => {
                let elem_ty = self.func.value_types[slice.0 as usize]
                    .slice_elem()
                    .unwrap_or(ScalarType::U8);
                let ptr = self.slice_ptr(*slice)?;
                let idx = self.fmt_operand(*index);
                let mem_ty = llvm_mem_scalar_ty(elem_ty, self.target);
                self.decls.add_intrinsic(
                    "declare void @llvm.prefetch.p0(ptr nocapture readonly, i32 immarg, i32 immarg, i32 immarg)",
                );
                // Intentionally omit `inbounds` so software prefetch past buffer end is zero-UB.
                let gep = self.next_tmp("pf_p");
                self.body_ir.push_str(&format!(
                    "  {gep} = getelementptr {mem_ty}, ptr {ptr}, {u_ty} {idx}\n\
                     call void @llvm.prefetch.p0(ptr {gep}, i32 0, i32 3, i32 1)\n"
                ));
            }
            NirInst::GuardLe { lhs, rhs } => {
                let a = self.fmt_operand(*lhs);
                let b = self.fmt_operand(*rhs);
                let cmp = self.next_tmp("gle_c");
                self.body_ir
                    .push_str(&format!("  {cmp} = icmp ule {u_ty} {a}, {b}\n"));
                let lhs_ovf = match *lhs {
                    NirOperand::Value(v) => self.noovf_flags.get(&v).cloned(),
                    _ => None,
                };
                let rhs_ovf =
                    matches!(*rhs, NirOperand::Value(v) if self.noovf_flags.contains_key(&v));
                let cond = if let (Some(nf), false) = (lhs_ovf, rhs_ovf) {
                    let c2 = self.next_tmp("gle_ok");
                    self.body_ir
                        .push_str(&format!("  {c2} = and i1 {nf}, {cmp}\n"));
                    c2
                } else {
                    cmp
                };
                let lbl_ok = self.next_tmp("gle_pass")[1..].to_string();
                let lbl_fail = self.next_tmp("gle_fail")[1..].to_string();
                self.body_ir.push_str(&format!(
                    "  br i1 {cond}, label %{lbl_ok}, label %{lbl_fail}\n\
                     {lbl_fail}:\n"
                ));
                self.emit_default_return();
                self.body_ir.push_str(&format!("{lbl_ok}:\n"));
            }
            NirInst::GuardPow2 { op } => {
                let v = self.fmt_operand(*op);
                let ge1 = self.next_tmp("gp2_ge1");
                let vm1 = self.next_tmp("gp2_m1");
                let mask = self.next_tmp("gp2_and");
                let eq0 = self.next_tmp("gp2_z");
                let ok = self.next_tmp("gp2_ok");
                let lbl_ok = self.next_tmp("gp2_pass")[1..].to_string();
                let lbl_fail = self.next_tmp("gp2_fail")[1..].to_string();
                self.body_ir.push_str(&format!(
                    "  {ge1} = icmp uge {u_ty} {v}, 1\n\
                     {vm1} = sub {u_ty} {v}, 1\n\
                     {mask} = and {u_ty} {v}, {vm1}\n\
                     {eq0} = icmp eq {u_ty} {mask}, 0\n\
                     {ok} = and i1 {ge1}, {eq0}\n\
                     br i1 {ok}, label %{lbl_ok}, label %{lbl_fail}\n\
                     {lbl_fail}:\n"
                ));
                self.emit_default_return();
                self.body_ir.push_str(&format!("{lbl_ok}:\n"));
            }
            NirInst::ArenaAlloc {
                dst,
                arena,
                count,
                align,
            } => {
                let elem_ty = self.func.value_types[dst.0 as usize]
                    .slice_elem()
                    .ok_or_else(|| {
                        LlvmError::Unsupported("arena_alloc non-slice dst".to_string())
                    })?;
                let (elem_size, _) = scalar_size_align(elem_ty, self.target);
                let eff_align = u64::from(align.unwrap_or(64));
                let align_mask = eff_align - 1;
                let (arena_ptr, arena_len, off_slot) = match self.caps.get(arena).cloned() {
                    Some(CapBinding::Arena { ptr, len, off_slot }) => (ptr, len, off_slot),
                    _ => {
                        return Err(LlvmError::Unsupported(format!(
                            "arena_alloc on non-arena %v{}",
                            arena.0
                        )));
                    }
                };
                self.decls.add_intrinsic(format!(
                    "declare {{ {u_ty}, i1 }} @llvm.uadd.with.overflow.{u_ty}({u_ty}, {u_ty})"
                ));
                self.decls.add_intrinsic(format!(
                    "declare {{ {u_ty}, i1 }} @llvm.umul.with.overflow.{u_ty}({u_ty}, {u_ty})"
                ));
                self.decls
                    .add_intrinsic("declare void @llvm.assume(i1 noundef)");

                let cnt = self.fmt_operand(*count);
                let cur_off = self.next_tmp("aa_coff");
                let base_i = self.next_tmp("aa_bi");
                let cur_addr = self.next_tmp("aa_addr");
                let rem = self.next_tmp("aa_rem");
                let sub_a = self.next_tmp("aa_suba");
                let pad_nz = self.next_tmp("aa_pnz");
                let is_zero = self.next_tmp("aa_z");
                let pad = self.next_tmp("aa_pad");
                let r1 = self.next_tmp("aa_r1");
                let aoff = self.next_tmp("aa_off");
                let ov1 = self.next_tmp("aa_ov1");
                let r2 = self.next_tmp("aa_r2");
                let bytes = self.next_tmp("aa_bytes");
                let ov2 = self.next_tmp("aa_ov2");
                let r3 = self.next_tmp("aa_r3");
                let aend = self.next_tmp("aa_end");
                let ov3 = self.next_tmp("aa_ov3");
                let oob = self.next_tmp("aa_oob");
                let f1 = self.next_tmp("aa_f1");
                let f2 = self.next_tmp("aa_f2");
                let fail = self.next_tmp("aa_fail");
                let lbl_fail = self.next_tmp("aa_oom")[1..].to_string();
                let lbl_ok = self.next_tmp("aa_ok")[1..].to_string();
                let raw_ptr = self.next_tmp("aa_rptr");
                let dst_ptr = format!("%v{}_ptr", dst.0);
                let dst_len = format!("%v{}_len", dst.0);

                self.body_ir.push_str(&format!(
                    "  {cur_off} = load {u_ty}, ptr {off_slot}, align {ptr_align}\n\
                     {base_i} = ptrtoint ptr {arena_ptr} to {u_ty}\n\
                     {cur_addr} = add {u_ty} {base_i}, {cur_off}\n\
                     {rem} = and {u_ty} {cur_addr}, {align_mask}\n\
                     {sub_a} = sub {u_ty} {eff_align}, {rem}\n\
                     {pad_nz} = and {u_ty} {sub_a}, {align_mask}\n\
                     {is_zero} = icmp eq {u_ty} {cnt}, 0\n\
                     {pad} = select i1 {is_zero}, {u_ty} 0, {u_ty} {pad_nz}\n\
                     {r1} = call {{ {u_ty}, i1 }} @llvm.uadd.with.overflow.{u_ty}({u_ty} {cur_off}, {u_ty} {pad})\n\
                     {aoff} = extractvalue {{ {u_ty}, i1 }} {r1}, 0\n\
                     {ov1} = extractvalue {{ {u_ty}, i1 }} {r1}, 1\n\
                     {r2} = call {{ {u_ty}, i1 }} @llvm.umul.with.overflow.{u_ty}({u_ty} {cnt}, {u_ty} {elem_size})\n\
                     {bytes} = extractvalue {{ {u_ty}, i1 }} {r2}, 0\n\
                     {ov2} = extractvalue {{ {u_ty}, i1 }} {r2}, 1\n\
                     {r3} = call {{ {u_ty}, i1 }} @llvm.uadd.with.overflow.{u_ty}({u_ty} {aoff}, {u_ty} {bytes})\n\
                     {aend} = extractvalue {{ {u_ty}, i1 }} {r3}, 0\n\
                     {ov3} = extractvalue {{ {u_ty}, i1 }} {r3}, 1\n\
                     {oob} = icmp ugt {u_ty} {aend}, {arena_len}\n\
                     {f1} = or i1 {ov1}, {ov2}\n\
                     {f2} = or i1 {ov3}, {oob}\n\
                     {fail} = or i1 {f1}, {f2}\n\
                     br i1 {fail}, label %{lbl_fail}, label %{lbl_ok}\n\
                     {lbl_fail}:\n"
                ));
                self.emit_default_return();
                self.body_ir.push_str(&format!(
                    "{lbl_ok}:\n\
                     {raw_ptr} = getelementptr inbounds i8, ptr {arena_ptr}, {u_ty} {aoff}\n\
                     {dst_ptr} = select i1 {is_zero}, ptr null, ptr {raw_ptr}\n\
                     call void @llvm.assume(i1 true) [ \"align\"(ptr {dst_ptr}, {u_ty} {eff_align}) ]\n\
                     {dst_len} = add {u_ty} {cnt}, 0\n\
                     store {u_ty} {aend}, ptr {off_slot}, align {ptr_align}\n"
                ));
                self.caps.insert(
                    *dst,
                    CapBinding::Slice {
                        ptr: dst_ptr,
                        len: dst_len,
                    },
                );
            }
            NirInst::SplitMut {
                src,
                mid,
                left,
                right,
            } => {
                let elem_ty = self.func.value_types[src.0 as usize]
                    .slice_elem()
                    .ok_or_else(|| LlvmError::Unsupported("split_mut on non-slice".to_string()))?;
                let mem_ty = llvm_mem_scalar_ty(elem_ty, self.target);
                let (src_ptr, src_len) = self.slice_ptr_len(*src)?;
                let mid_s = self.fmt_operand(*mid);
                let in_b = self.next_tmp("sm_in");
                let m = self.next_tmp("sm_m");
                let is_z = self.next_tmp("sm_z");
                let rgep = self.next_tmp("sm_rp");
                let l_ptr = format!("%v{}_ptr", left.0);
                let l_len = format!("%v{}_len", left.0);
                let r_ptr = format!("%v{}_ptr", right.0);
                let r_len = format!("%v{}_len", right.0);
                self.body_ir.push_str(&format!(
                    "  {in_b} = icmp ule {u_ty} {mid_s}, {src_len}\n\
                     {m} = select i1 {in_b}, {u_ty} {mid_s}, {u_ty} {src_len}\n\
                     {l_ptr} = getelementptr inbounds {mem_ty}, ptr {src_ptr}, {u_ty} 0\n\
                     {l_len} = add {u_ty} {m}, 0\n\
                     {is_z} = icmp eq {u_ty} {m}, 0\n\
                     {rgep} = getelementptr inbounds {mem_ty}, ptr {src_ptr}, {u_ty} {m}\n\
                     {r_ptr} = select i1 {is_z}, ptr {src_ptr}, ptr {rgep}\n\
                     {r_len} = sub {u_ty} {src_len}, {m}\n"
                ));
                self.caps.insert(
                    *left,
                    CapBinding::Slice {
                        ptr: l_ptr,
                        len: l_len,
                    },
                );
                self.caps.insert(
                    *right,
                    CapBinding::Slice {
                        ptr: r_ptr,
                        len: r_len,
                    },
                );
            }
            NirInst::ColRo { dst, table, field } | NirInst::ColMut { dst, table, field } => {
                let (schema_name, col_ptr, tbl_len) = match self.caps.get(table).cloned() {
                    Some(CapBinding::Soa { schema, cols, len }) => {
                        let ptr = cols
                            .iter()
                            .find(|(f, _)| f == field)
                            .map(|(_, p)| p.clone())
                            .ok_or_else(|| {
                                LlvmError::Unsupported(format!(
                                    "unknown SoA field `{schema}.{field}`"
                                ))
                            })?;
                        (schema, ptr, len)
                    }
                    _ => {
                        return Err(LlvmError::Unsupported(format!(
                            "col projection on non-SoA %v{}",
                            table.0
                        )));
                    }
                };
                if let Some(a) = self.schemas.get(schema_name.as_str()).and_then(|s| s.align) {
                    self.decls
                        .add_intrinsic("declare void @llvm.assume(i1 noundef)");
                    let ne0 = self.next_tmp("soa_ne");
                    let chk = self.next_tmp("soa_ap");
                    self.body_ir.push_str(&format!(
                        "  {ne0} = icmp ne {u_ty} {tbl_len}, 0\n\
                         {chk} = select i1 {ne0}, ptr {col_ptr}, ptr null\n\
                         call void @llvm.assume(i1 true) [ \"align\"(ptr {chk}, {u_ty} {a}) ]\n"
                    ));
                }
                self.caps.insert(
                    *dst,
                    CapBinding::Slice {
                        ptr: col_ptr,
                        len: tbl_len,
                    },
                );
            }
            NirInst::OwnAlloc { dst, count, align } => {
                let elem_ty = self.func.value_types[dst.0 as usize]
                    .slice_elem()
                    .ok_or_else(|| LlvmError::Unsupported("own_alloc non-own dst".to_string()))?;
                let (elem_size, _) = scalar_size_align(elem_ty, self.target);
                let (ptr_slot, len_slot) = match self.caps.get(dst).cloned() {
                    Some(CapBinding::Own { ptr_slot, len_slot }) => (ptr_slot, len_slot),
                    _ => {
                        return Err(LlvmError::Unsupported(format!(
                            "missing own slot for %v{}",
                            dst.0
                        )));
                    }
                };
                let cnt = self.fmt_operand(*count);
                let raw_ptr = self.next_tmp("own_raw");
                if let Some(a) = *align {
                    self.decls.require_aligned_alloc(self.target);
                    self.body_ir.push_str(&format!(
                        "  {raw_ptr} = call fastcc ptr @__noesis_alloc_aligned_zeroed({u_ty} {a}, {u_ty} {cnt}, {u_ty} {elem_size})\n"
                    ));
                } else {
                    self.decls
                        .add_libc_alloc(format!("declare ptr @calloc({u_ty}, {u_ty}) nounwind"));
                    let is_z = self.next_tmp("oa_z");
                    let lbl_z = self.next_tmp("oa_zero")[1..].to_string();
                    let lbl_nz = self.next_tmp("oa_nz")[1..].to_string();
                    let lbl_join = self.next_tmp("oa_join")[1..].to_string();
                    let cal = self.next_tmp("oa_cal");
                    self.body_ir.push_str(&format!(
                        "  {is_z} = icmp eq {u_ty} {cnt}, 0\n\
                         br i1 {is_z}, label %{lbl_z}, label %{lbl_nz}\n\
                         {lbl_z}:\n\
                         br label %{lbl_join}\n\
                         {lbl_nz}:\n\
                         {cal} = call ptr @calloc({u_ty} {cnt}, {u_ty} {elem_size})\n\
                         br label %{lbl_join}\n\
                         {lbl_join}:\n\
                         {raw_ptr} = phi ptr [ null, %{lbl_z} ], [ {cal}, %{lbl_nz} ]\n"
                    ));
                }
                let nz = self.next_tmp("oa_cnt_nz");
                let is_null = self.next_tmp("oa_null");
                let oom = self.next_tmp("oa_oom");
                let lbl_oom = self.next_tmp("oa_fail")[1..].to_string();
                let lbl_ok = self.next_tmp("oa_ok")[1..].to_string();
                self.body_ir.push_str(&format!(
                    "  {nz} = icmp ne {u_ty} {cnt}, 0\n\
                     {is_null} = icmp eq ptr {raw_ptr}, null\n\
                     {oom} = and i1 {nz}, {is_null}\n\
                     br i1 {oom}, label %{lbl_oom}, label %{lbl_ok}\n\
                     {lbl_oom}:\n"
                ));
                self.emit_default_return();
                self.body_ir.push_str(&format!("{lbl_ok}:\n"));
                if let Some(a) = *align {
                    self.decls
                        .add_intrinsic("declare void @llvm.assume(i1 noundef)");
                    self.body_ir.push_str(&format!(
                        "  call void @llvm.assume(i1 true) [ \"align\"(ptr {raw_ptr}, {u_ty} {a}) ]\n"
                    ));
                }
                self.body_ir.push_str(&format!(
                    "  store ptr {raw_ptr}, ptr {ptr_slot}, align {ptr_align}\n\
                     store {u_ty} {cnt}, ptr {len_slot}, align {ptr_align}\n"
                ));
            }
            NirInst::OwnRo { dst, owner } | NirInst::OwnMut { dst, owner } => {
                let (ptr_slot, len_slot) = match self.caps.get(owner).cloned() {
                    Some(CapBinding::Own { ptr_slot, len_slot }) => (ptr_slot, len_slot),
                    _ => {
                        return Err(LlvmError::Unsupported(format!(
                            "own borrow on non-own %v{}",
                            owner.0
                        )));
                    }
                };
                let p = format!("%v{}_ptr", dst.0);
                let l = format!("%v{}_len", dst.0);
                self.body_ir.push_str(&format!(
                    "  {p} = load ptr, ptr {ptr_slot}, align {ptr_align}\n\
                     {l} = load {u_ty}, ptr {len_slot}, align {ptr_align}\n"
                ));
                self.caps.insert(*dst, CapBinding::Slice { ptr: p, len: l });
            }
            NirInst::OwnMove { dst, src } => {
                let (src_p_slot, src_l_slot) = match self.caps.get(src).cloned() {
                    Some(CapBinding::Own { ptr_slot, len_slot }) => (ptr_slot, len_slot),
                    _ => {
                        return Err(LlvmError::Unsupported(format!(
                            "own_move from non-own %v{}",
                            src.0
                        )));
                    }
                };
                let (dst_p_slot, dst_l_slot) = match self.caps.get(dst).cloned() {
                    Some(CapBinding::Own { ptr_slot, len_slot }) => (ptr_slot, len_slot),
                    _ => {
                        return Err(LlvmError::Unsupported(format!(
                            "own_move into non-own %v{}",
                            dst.0
                        )));
                    }
                };
                let p = self.next_tmp("om_p");
                let l = self.next_tmp("om_l");
                self.body_ir.push_str(&format!(
                    "  {p} = load ptr, ptr {src_p_slot}, align {ptr_align}\n\
                     {l} = load {u_ty}, ptr {src_l_slot}, align {ptr_align}\n\
                     store ptr {p}, ptr {dst_p_slot}, align {ptr_align}\n\
                     store {u_ty} {l}, ptr {dst_l_slot}, align {ptr_align}\n\
                     store ptr null, ptr {src_p_slot}, align {ptr_align}\n"
                ));
            }
            NirInst::OwnFree { owner } => {
                let (ptr_slot, _) = match self.caps.get(owner).cloned() {
                    Some(CapBinding::Own { ptr_slot, len_slot }) => (ptr_slot, len_slot),
                    _ => {
                        return Err(LlvmError::Unsupported(format!(
                            "own_free on non-own %v{}",
                            owner.0
                        )));
                    }
                };
                self.decls
                    .add_libc_alloc("declare void @free(ptr) nounwind");
                let p = self.next_tmp("of_p");
                self.body_ir.push_str(&format!(
                    "  {p} = load ptr, ptr {ptr_slot}, align {ptr_align}\n\
                     call void @free(ptr {p})\n\
                     store ptr null, ptr {ptr_slot}, align {ptr_align}\n"
                ));
            }
            NirInst::ResOk { dst, value } => {
                let NirType::Res(ok_ty, err_ty) = self.func.value_types[dst.0 as usize] else {
                    return Err(LlvmError::Unsupported("ResOk on non-res dst".to_string()));
                };
                let abi = classify_res_abi(ok_ty, err_ty, self.target);
                let dst_s = self.val_name(*dst);
                let val_s = self.fmt_operand(*value);
                let ok_mem = llvm_mem_scalar_ty(ok_ty, self.target);
                let s0 = self.next_tmp("rok0");
                let val_m = if ok_ty == ScalarType::Bool {
                    let b = self.next_tmp("rok_b");
                    self.body_ir
                        .push_str(&format!("  {b} = zext i1 {val_s} to i8\n"));
                    b
                } else {
                    val_s
                };
                self.body_ir.push_str(&format!(
                    "  {s0} = insertvalue {} zeroinitializer, i8 1, 0\n\
                     {dst_s} = insertvalue {} {s0}, {ok_mem} {val_m}, 1\n",
                    abi.mem_ty, abi.mem_ty
                ));
            }
            NirInst::ResErr { dst, error } => {
                let NirType::Res(ok_ty, err_ty) = self.func.value_types[dst.0 as usize] else {
                    return Err(LlvmError::Unsupported("ResErr on non-res dst".to_string()));
                };
                let abi = classify_res_abi(ok_ty, err_ty, self.target);
                let dst_s = self.val_name(*dst);
                let err_s = self.fmt_operand(*error);
                let err_mem = llvm_mem_scalar_ty(err_ty, self.target);
                let s0 = self.next_tmp("rerr0");
                let err_m = if err_ty == ScalarType::Bool {
                    let b = self.next_tmp("rerr_b");
                    self.body_ir
                        .push_str(&format!("  {b} = zext i1 {err_s} to i8\n"));
                    b
                } else {
                    err_s
                };
                self.body_ir.push_str(&format!(
                    "  {s0} = insertvalue {} zeroinitializer, i8 0, 0\n\
                     {dst_s} = insertvalue {} {s0}, {err_mem} {err_m}, 2\n",
                    abi.mem_ty, abi.mem_ty
                ));
            }
            NirInst::ResIsOk { dst, res } => {
                let NirType::Res(ok_ty, err_ty) = self.func.value_types[res.0 as usize] else {
                    return Err(LlvmError::Unsupported("ResIsOk on non-res".to_string()));
                };
                let abi = classify_res_abi(ok_ty, err_ty, self.target);
                let dst_s = self.val_name(*dst);
                let res_s = self.val_name(*res);
                let tag = self.next_tmp("rtag");
                self.body_ir.push_str(&format!(
                    "  {tag} = extractvalue {} {res_s}, 0\n\
                     {dst_s} = icmp ne i8 {tag}, 0\n",
                    abi.mem_ty
                ));
            }
            NirInst::ResUnwrapOk { dst, res } => {
                let NirType::Res(ok_ty, err_ty) = self.func.value_types[res.0 as usize] else {
                    return Err(LlvmError::Unsupported("ResUnwrapOk on non-res".to_string()));
                };
                let abi = classify_res_abi(ok_ty, err_ty, self.target);
                let dst_s = self.val_name(*dst);
                let res_s = self.val_name(*res);
                if ok_ty == ScalarType::Bool {
                    let b = self.next_tmp("ruok_b");
                    self.body_ir.push_str(&format!(
                        "  {b} = extractvalue {} {res_s}, 1\n\
                         {dst_s} = trunc i8 {b} to i1\n",
                        abi.mem_ty
                    ));
                } else {
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = extractvalue {} {res_s}, 1\n",
                        abi.mem_ty
                    ));
                }
            }
            NirInst::ResUnwrapErr { dst, res } => {
                let NirType::Res(ok_ty, err_ty) = self.func.value_types[res.0 as usize] else {
                    return Err(LlvmError::Unsupported(
                        "ResUnwrapErr on non-res".to_string(),
                    ));
                };
                let abi = classify_res_abi(ok_ty, err_ty, self.target);
                let dst_s = self.val_name(*dst);
                let res_s = self.val_name(*res);
                if err_ty == ScalarType::Bool {
                    let b = self.next_tmp("ruerr_b");
                    self.body_ir.push_str(&format!(
                        "  {b} = extractvalue {} {res_s}, 2\n\
                         {dst_s} = trunc i8 {b} to i1\n",
                        abi.mem_ty
                    ));
                } else {
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = extractvalue {} {res_s}, 2\n",
                        abi.mem_ty
                    ));
                }
            }
            NirInst::Call { dst, callee, args } => {
                self.emit_call(*dst, callee, args)?;
            }
            NirInst::Q8Load {
                dst,
                cell_id,
                row,
                col,
            } => {
                let cell = self.module.cell(*cell_id).ok_or_else(|| {
                    LlvmError::Unsupported(format!("unknown @Q8 reflex cell ~{cell_id}"))
                })?;
                let dst_s = self.val_name(*dst);
                let r = self.fmt_operand(*row);
                let c = self.fmt_operand(*col);
                let cols = u64::from(cell.cols);
                let row_off = self.next_tmp("q8_ro");
                let flat = self.next_tmp("q8_idx");
                let gep = self.next_tmp("q8_p");
                let raw = self.next_tmp("q8_u8");
                let flt = self.next_tmp("q8_f");
                let biased = self.next_tmp("q8_b");
                let bias_hex = llvm_f32_const(cell.bias as f32);
                let scale_hex = llvm_f32_const(cell.scale as f32);
                self.body_ir.push_str(&format!(
                    "  {row_off} = mul {u_ty} {r}, {cols}\n\
                     {flat} = add {u_ty} {row_off}, {c}\n\
                     {gep} = getelementptr inbounds [{} x i8], ptr @__noesis_q8_cell_{cell_id}, {u_ty} 0, {u_ty} {flat}\n\
                     {raw} = load i8, ptr {gep}, align 1\n\
                     {flt} = uitofp i8 {raw} to float\n\
                     {biased} = fadd {fm}float {flt}, {bias_hex}\n\
                     {dst_s} = fmul {fm}float {biased}, {scale_hex}\n",
                    cell.weights.len()
                ));
            }
            NirInst::VSplat { dst, value } => {
                let NirType::Vec(elem, lanes) = self.func.value_types[dst.0 as usize] else {
                    return Err(LlvmError::Unsupported("VSplat on non-vec dst".to_string()));
                };
                let dst_s = self.val_name(*dst);
                let vty = llvm_vec_ty(elem, lanes, self.target);
                let ety = llvm_ssa_scalar_ty(elem, self.target);
                let vs = self.fmt_operand(*value);
                let ins = self.next_tmp("vsp_ins");
                self.body_ir.push_str(&format!(
                    "  {ins} = insertelement {vty} poison, {ety} {vs}, i32 0\n\
                     {dst_s} = shufflevector {vty} {ins}, {vty} poison, <{lanes} x i32> zeroinitializer\n"
                ));
            }
            NirInst::VLoad { dst, slice, index } => {
                let NirType::Vec(elem, lanes) = self.func.value_types[dst.0 as usize] else {
                    return Err(LlvmError::Unsupported("VLoad on non-vec dst".to_string()));
                };
                let dst_s = self.val_name(*dst);
                let ptr = self.slice_ptr(*slice)?;
                let idx = self.fmt_operand(*index);
                let vty = llvm_vec_ty(elem, lanes, self.target);
                let ety = llvm_mem_scalar_ty(elem, self.target);
                // Use element alignment (not full vector alignment) to match `memcpy` semantics
                // and avoid SIGSEGV on 4B-aligned `Vec<f32>` buffers; `@llvm.assume` upgrades it.
                let (_, elem_align) = scalar_size_align(elem, self.target);
                let gep = self.next_tmp("vld_p");
                self.body_ir.push_str(&format!(
                    "  {gep} = getelementptr inbounds {ety}, ptr {ptr}, {u_ty} {idx}\n\
                     {dst_s} = load {vty}, ptr {gep}, align {elem_align}\n"
                ));
            }
            NirInst::VStore {
                slice,
                index,
                value,
            } => {
                let NirType::Vec(elem, lanes) = self.operand_ty(*value) else {
                    return Err(LlvmError::Unsupported("VStore non-vec value".to_string()));
                };
                let ptr = self.slice_ptr(*slice)?;
                let idx = self.fmt_operand(*index);
                let vs = self.fmt_operand(*value);
                let vty = llvm_vec_ty(elem, lanes, self.target);
                let ety = llvm_mem_scalar_ty(elem, self.target);
                let (_, elem_align) = scalar_size_align(elem, self.target);
                let gep = self.next_tmp("vst_p");
                self.body_ir.push_str(&format!(
                    "  {gep} = getelementptr inbounds {ety}, ptr {ptr}, {u_ty} {idx}\n\
                     store {vty} {vs}, ptr {gep}, align {elem_align}\n"
                ));
            }
            NirInst::VBinOp { dst, op, lhs, rhs } => {
                self.emit_vbinop(*dst, *op, *lhs, *rhs)?;
            }
            NirInst::VFma { dst, a, b, c } => {
                let NirType::Vec(elem, lanes) = self.func.value_types[dst.0 as usize] else {
                    return Err(LlvmError::Unsupported("VFma on non-vec dst".to_string()));
                };
                let dst_s = self.val_name(*dst);
                let vty = llvm_vec_ty(elem, lanes, self.target);
                let av = self.fmt_operand(*a);
                let bv = self.fmt_operand(*b);
                let cv = self.fmt_operand(*c);
                if elem.is_float() {
                    let sfx = llvm_intrinsic_vec_suffix(elem, lanes, self.target);
                    let intr = if self.options.target.has_hardware_fma() {
                        "fma"
                    } else {
                        "fmuladd"
                    };
                    self.decls.add_intrinsic(format!(
                        "declare {vty} @llvm.{intr}.{sfx}({vty}, {vty}, {vty})"
                    ));
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = call {vty} @llvm.{intr}.{sfx}({vty} {av}, {vty} {bv}, {vty} {cv})\n"
                    ));
                } else {
                    let p = self.next_tmp("vfma_p");
                    self.body_ir.push_str(&format!(
                        "  {p} = mul {vty} {av}, {bv}\n\
                         {dst_s} = add {vty} {p}, {cv}\n"
                    ));
                }
            }
            NirInst::VCmp { dst, op, lhs, rhs } => {
                let NirType::Vec(elem, lanes) = self.operand_ty(*lhs) else {
                    return Err(LlvmError::Unsupported("VCmp non-vec operand".to_string()));
                };
                let NirType::Vec(mask_elem, _) = self.func.value_types[dst.0 as usize] else {
                    return Err(LlvmError::Unsupported("VCmp non-vec dst".to_string()));
                };
                let dst_s = self.val_name(*dst);
                let vty = llvm_vec_ty(elem, lanes, self.target);
                let mty = llvm_vec_ty(mask_elem, lanes, self.target);
                let a = self.fmt_operand(*lhs);
                let b = self.fmt_operand(*rhs);
                let cmp_i1 = self.next_tmp("vcmp_b");
                if elem.is_float() {
                    let pred = match op {
                        SimdCmpOp::Lt => "olt",
                        SimdCmpOp::Le => "ole",
                        SimdCmpOp::Eq => "oeq",
                        SimdCmpOp::Gt => "ogt",
                    };
                    self.body_ir.push_str(&format!(
                        "  {cmp_i1} = fcmp {pred} {vty} {a}, {b}\n\
                         {dst_s} = sext <{lanes} x i1> {cmp_i1} to {mty}\n"
                    ));
                } else {
                    let pred = match (op, elem.is_signed_int()) {
                        (SimdCmpOp::Lt, true) => "slt",
                        (SimdCmpOp::Le, true) => "sle",
                        (SimdCmpOp::Gt, true) => "sgt",
                        (SimdCmpOp::Lt, false) => "ult",
                        (SimdCmpOp::Le, false) => "ule",
                        (SimdCmpOp::Gt, false) => "ugt",
                        (SimdCmpOp::Eq, _) => "eq",
                    };
                    self.body_ir.push_str(&format!(
                        "  {cmp_i1} = icmp {pred} {vty} {a}, {b}\n\
                         {dst_s} = sext <{lanes} x i1> {cmp_i1} to {mty}\n"
                    ));
                }
            }
            NirInst::VSelect {
                dst,
                mask,
                on_true,
                on_false,
            } => {
                let NirType::Vec(elem, lanes) = self.func.value_types[dst.0 as usize] else {
                    return Err(LlvmError::Unsupported("VSelect non-vec dst".to_string()));
                };
                let NirType::Vec(mask_elem, _) = self.operand_ty(*mask) else {
                    return Err(LlvmError::Unsupported("VSelect non-vec mask".to_string()));
                };
                let dst_s = self.val_name(*dst);
                let vty = llvm_vec_ty(elem, lanes, self.target);
                let mty = llvm_vec_ty(mask_elem, lanes, self.target);
                let ms = self.fmt_operand(*mask);
                let ts = self.fmt_operand(*on_true);
                let fs = self.fmt_operand(*on_false);
                let cond = self.next_tmp("vsel_c");
                self.body_ir.push_str(&format!(
                    "  {cond} = icmp ne {mty} {ms}, zeroinitializer\n\
                     {dst_s} = select <{lanes} x i1> {cond}, {vty} {ts}, {vty} {fs}\n"
                ));
            }
            NirInst::VReduce { dst, op, vec } => {
                let NirType::Vec(elem, lanes) = self.operand_ty(*vec) else {
                    return Err(LlvmError::Unsupported(
                        "VReduce non-vec operand".to_string(),
                    ));
                };
                let dst_s = self.val_name(*dst);
                let vty = llvm_vec_ty(elem, lanes, self.target);
                let ety = llvm_ssa_scalar_ty(elem, self.target);
                let sfx = llvm_intrinsic_vec_suffix(elem, lanes, self.target);
                let vs = self.fmt_operand(*vec);
                match (op, elem.is_float(), elem.is_signed_int()) {
                    (SimdReduceOp::Add, true, _) => {
                        self.decls.add_intrinsic(format!(
                            "declare {ety} @llvm.vector.reduce.fadd.{sfx}({ety}, {vty})"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call reassoc {ety} @llvm.vector.reduce.fadd.{sfx}({ety} -0.0, {vty} {vs})\n"
                        ));
                    }
                    (SimdReduceOp::Add, false, _) => {
                        self.decls.add_intrinsic(format!(
                            "declare {ety} @llvm.vector.reduce.add.{sfx}({vty})"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call {ety} @llvm.vector.reduce.add.{sfx}({vty} {vs})\n"
                        ));
                    }
                    (SimdReduceOp::Max, true, _) => {
                        self.decls.add_intrinsic(format!(
                            "declare {ety} @llvm.vector.reduce.fmax.{sfx}({vty})"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call {ety} @llvm.vector.reduce.fmax.{sfx}({vty} {vs})\n"
                        ));
                    }
                    (SimdReduceOp::Min, true, _) => {
                        self.decls.add_intrinsic(format!(
                            "declare {ety} @llvm.vector.reduce.fmin.{sfx}({vty})"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call {ety} @llvm.vector.reduce.fmin.{sfx}({vty} {vs})\n"
                        ));
                    }
                    (SimdReduceOp::Max, false, true) => {
                        self.decls.add_intrinsic(format!(
                            "declare {ety} @llvm.vector.reduce.smax.{sfx}({vty})"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call {ety} @llvm.vector.reduce.smax.{sfx}({vty} {vs})\n"
                        ));
                    }
                    (SimdReduceOp::Max, false, false) => {
                        self.decls.add_intrinsic(format!(
                            "declare {ety} @llvm.vector.reduce.umax.{sfx}({vty})"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call {ety} @llvm.vector.reduce.umax.{sfx}({vty} {vs})\n"
                        ));
                    }
                    (SimdReduceOp::Min, false, true) => {
                        self.decls.add_intrinsic(format!(
                            "declare {ety} @llvm.vector.reduce.smin.{sfx}({vty})"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call {ety} @llvm.vector.reduce.smin.{sfx}({vty} {vs})\n"
                        ));
                    }
                    (SimdReduceOp::Min, false, false) => {
                        self.decls.add_intrinsic(format!(
                            "declare {ety} @llvm.vector.reduce.umin.{sfx}({vty})"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call {ety} @llvm.vector.reduce.umin.{sfx}({vty} {vs})\n"
                        ));
                    }
                }
            }
            NirInst::VExtract { dst, vec, lane } => {
                let NirType::Vec(elem, lanes) = self.operand_ty(*vec) else {
                    return Err(LlvmError::Unsupported(
                        "VExtract non-vec operand".to_string(),
                    ));
                };
                let dst_s = self.val_name(*dst);
                let vty = llvm_vec_ty(elem, lanes, self.target);
                let vs = self.fmt_operand(*vec);
                self.body_ir.push_str(&format!(
                    "  {dst_s} = extractelement {vty} {vs}, i32 {lane}\n"
                ));
            }
            NirInst::VShuffle {
                dst,
                lhs,
                rhs,
                indices,
            } => {
                let NirType::Vec(elem, lanes) = self.func.value_types[dst.0 as usize] else {
                    return Err(LlvmError::Unsupported("VShuffle non-vec dst".to_string()));
                };
                let dst_s = self.val_name(*dst);
                let vty = llvm_vec_ty(elem, lanes, self.target);
                let a = self.fmt_operand(*lhs);
                let b = self.fmt_operand(*rhs);
                let mask = indices
                    .iter()
                    .map(|i| format!("i32 {i}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                self.body_ir.push_str(&format!(
                    "  {dst_s} = shufflevector {vty} {a}, {vty} {b}, <{lanes} x i32> <{mask}>\n"
                ));
            }
            NirInst::CellLookup { .. }
            | NirInst::CellMatVec { .. }
            | NirInst::VecPack { .. }
            | NirInst::SeqBufNew { .. }
            | NirInst::SeqBufPush { .. }
            | NirInst::SeqBufFinish { .. } => {
                return Err(LlvmError::Unsupported(format!(
                    "!N1 dynamic vector instruction `{inst:?}` requires the NIR interpreter"
                )));
            }
        }
        Ok(())
    }

    fn slice_ptr_len(&self, v: ValueId) -> Result<(String, String), LlvmError> {
        match self.caps.get(&v) {
            Some(CapBinding::Slice { ptr, len }) => Ok((ptr.clone(), len.clone())),
            _ => Err(LlvmError::Unsupported(format!(
                "expected slice capability for %v{}",
                v.0
            ))),
        }
    }

    fn slice_ptr(&self, v: ValueId) -> Result<String, LlvmError> {
        self.slice_ptr_len(v).map(|(p, _)| p)
    }

    // -----------------------------------------------------------------------
    // Scalar Binary / FMA / Clamp / Unary / Cmp / Cast Lowering
    // -----------------------------------------------------------------------

    fn emit_binop(
        &mut self,
        dst: ValueId,
        op: NirBinOp,
        lhs: NirOperand,
        rhs: NirOperand,
        fm: &str,
    ) -> Result<(), LlvmError> {
        let NirType::Scalar(st) = self.func.value_types[dst.0 as usize] else {
            return Err(LlvmError::Unsupported(
                "BinOp on non-scalar type".to_string(),
            ));
        };
        let dst_s = self.val_name(dst);
        let a = self.fmt_operand(lhs);
        let b = self.fmt_operand(rhs);

        // Soft floats (`f16` / `bf16`): promote to `float`, perform op, round back.
        if st.is_soft_float() {
            let fa = self.emit_to_f32(st, &a);
            let fb = self.emit_to_f32(st, &b);
            let fres = self.next_tmp("sf_r");
            match op {
                NirBinOp::Add => self
                    .body_ir
                    .push_str(&format!("  {fres} = fadd {fm}float {fa}, {fb}\n")),
                NirBinOp::Sub => self
                    .body_ir
                    .push_str(&format!("  {fres} = fsub {fm}float {fa}, {fb}\n")),
                NirBinOp::Mul => self
                    .body_ir
                    .push_str(&format!("  {fres} = fmul {fm}float {fa}, {fb}\n")),
                NirBinOp::Div => self
                    .body_ir
                    .push_str(&format!("  {fres} = fdiv {fm}float {fa}, {fb}\n")),
                NirBinOp::Rem => self
                    .body_ir
                    .push_str(&format!("  {fres} = frem float {fa}, {fb}\n")),
                NirBinOp::Min => {
                    let c = self.next_tmp("sf_lt");
                    self.body_ir.push_str(&format!(
                        "  {c} = fcmp olt float {fa}, {fb}\n\
                         {fres} = select i1 {c}, float {fa}, float {fb}\n"
                    ));
                }
                NirBinOp::Max => {
                    let c = self.next_tmp("sf_gt");
                    self.body_ir.push_str(&format!(
                        "  {c} = fcmp ogt float {fa}, {fb}\n\
                         {fres} = select i1 {c}, float {fa}, float {fb}\n"
                    ));
                }
                NirBinOp::Atan2 => {
                    self.decls
                        .add_libm("declare float @atan2f(float, float) nounwind");
                    self.body_ir.push_str(&format!(
                        "  {fres} = call float @atan2f(float {fa}, float {fb})\n"
                    ));
                }
                _ => {
                    return Err(LlvmError::Unsupported(format!(
                        "binary op `{}` unsupported on `{}`",
                        op.name(),
                        st.name()
                    )));
                }
            }
            self.emit_from_f32(st, &fres, &dst_s);
            return Ok(());
        }

        let ty = llvm_ssa_scalar_ty(st, self.target);
        let bits = scalar_bit_width(st, self.target);

        if st.is_float() {
            let sfx = llvm_intrinsic_scalar_suffix(st, self.target);
            match op {
                NirBinOp::Add => self
                    .body_ir
                    .push_str(&format!("  {dst_s} = fadd {fm}{ty} {a}, {b}\n")),
                NirBinOp::Sub => self
                    .body_ir
                    .push_str(&format!("  {dst_s} = fsub {fm}{ty} {a}, {b}\n")),
                NirBinOp::Mul => self
                    .body_ir
                    .push_str(&format!("  {dst_s} = fmul {fm}{ty} {a}, {b}\n")),
                NirBinOp::Div => self
                    .body_ir
                    .push_str(&format!("  {dst_s} = fdiv {fm}{ty} {a}, {b}\n")),
                NirBinOp::Rem => self
                    .body_ir
                    .push_str(&format!("  {dst_s} = frem {ty} {a}, {b}\n")),
                NirBinOp::Min => {
                    let c = self.next_tmp("fmin_c");
                    self.body_ir.push_str(&format!(
                        "  {c} = fcmp olt {ty} {a}, {b}\n\
                         {dst_s} = select i1 {c}, {ty} {a}, {ty} {b}\n"
                    ));
                }
                NirBinOp::Max => {
                    let c = self.next_tmp("fmax_c");
                    self.body_ir.push_str(&format!(
                        "  {c} = fcmp ogt {ty} {a}, {b}\n\
                         {dst_s} = select i1 {c}, {ty} {a}, {ty} {b}\n"
                    ));
                }
                NirBinOp::Atan2 => {
                    if st == ScalarType::F32 {
                        self.decls
                            .add_libm("declare float @atan2f(float, float) nounwind");
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call float @atan2f(float {a}, float {b})\n"
                        ));
                    } else {
                        self.decls
                            .add_libm("declare double @atan2(double, double) nounwind");
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call double @atan2(double {a}, double {b})\n"
                        ));
                    }
                }
                NirBinOp::Pow => {
                    self.decls.note_libm_needed();
                    self.decls
                        .add_intrinsic(format!("declare {ty} @llvm.pow.{sfx}({ty}, {ty})"));
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = call {ty} @llvm.pow.{sfx}({ty} {a}, {ty} {b})\n"
                    ));
                }
                NirBinOp::EuclidMod => {
                    self.decls
                        .add_intrinsic(format!("declare {ty} @llvm.fabs.{sfx}({ty})"));
                    let ab = self.next_tmp("em_ab");
                    let is_z = self.next_tmp("em_z");
                    let safe_b = self.next_tmp("em_sb");
                    let rem = self.next_tmp("em_r");
                    let neg = self.next_tmp("em_neg");
                    let adj = self.next_tmp("em_adj");
                    let wrapped = self.next_tmp("em_w");
                    self.body_ir.push_str(&format!(
                        "  {ab} = call {ty} @llvm.fabs.{sfx}({ty} {b})\n\
                         {is_z} = fcmp oeq {ty} {ab}, 0.0\n\
                         {safe_b} = select i1 {is_z}, {ty} 1.0, {ty} {ab}\n\
                         {rem} = frem {ty} {a}, {safe_b}\n\
                         {neg} = fcmp olt {ty} {rem}, 0.0\n\
                         {adj} = fadd {ty} {rem}, {safe_b}\n\
                         {wrapped} = select i1 {neg}, {ty} {adj}, {ty} {rem}\n\
                         {dst_s} = select i1 {is_z}, {ty} 0.0, {ty} {wrapped}\n"
                    ));
                }
                NirBinOp::GtFloat => {
                    let c = self.next_tmp("gtf");
                    self.body_ir.push_str(&format!(
                        "  {c} = fcmp ogt {ty} {a}, {b}\n\
                         {dst_s} = select i1 {c}, {ty} 1.0, {ty} 0.0\n"
                    ));
                }
                NirBinOp::LtFloat => {
                    let c = self.next_tmp("ltf");
                    self.body_ir.push_str(&format!(
                        "  {c} = fcmp olt {ty} {a}, {b}\n\
                         {dst_s} = select i1 {c}, {ty} 1.0, {ty} 0.0\n"
                    ));
                }
                _ => {
                    return Err(LlvmError::Unsupported(format!(
                        "binary op `{}` unsupported on float `{}`",
                        op.name(),
                        st.name()
                    )));
                }
            }
            return Ok(());
        }

        // Integer & Bool operations.
        match op {
            NirBinOp::Add => {
                self.body_ir
                    .push_str(&format!("  {dst_s} = add {ty} {a}, {b}\n"));
                // Track overflow-free flag for `usize` `add base K` (`K >= 1`) matching `codegen.rs`.
                if st == ScalarType::Usize && self.val_overrides.is_empty() {
                    let base_op = match (lhs, rhs) {
                        (base, NirOperand::Const(NirConst::Usize(k)))
                        | (NirOperand::Const(NirConst::Usize(k)), base)
                            if k >= 1 =>
                        {
                            Some(base)
                        }
                        _ => None,
                    };
                    if let Some(base) = base_op {
                        let base_s = self.fmt_operand(base);
                        let ge_base = self.next_tmp("noovf_ge");
                        self.body_ir
                            .push_str(&format!("  {ge_base} = icmp uge {ty} {dst_s}, {base_s}\n"));
                        let flag = match base {
                            NirOperand::Value(bv) if self.noovf_flags.contains_key(&bv) => {
                                let prev = self.noovf_flags[&bv].clone();
                                let comb = self.next_tmp("noovf_and");
                                self.body_ir
                                    .push_str(&format!("  {comb} = and i1 {prev}, {ge_base}\n"));
                                comb
                            }
                            _ => ge_base,
                        };
                        self.noovf_flags.insert(dst, flag);
                    }
                }
            }
            NirBinOp::Sub => self
                .body_ir
                .push_str(&format!("  {dst_s} = sub {ty} {a}, {b}\n")),
            NirBinOp::Mul => self
                .body_ir
                .push_str(&format!("  {dst_s} = mul {ty} {a}, {b}\n")),
            NirBinOp::Div => self.emit_safe_int_div_rem(st, true, &a, &b, &dst_s),
            NirBinOp::Rem => self.emit_safe_int_div_rem(st, false, &a, &b, &dst_s),
            NirBinOp::Min => {
                let intr = if st.is_signed_int() { "smin" } else { "umin" };
                self.decls
                    .add_intrinsic(format!("declare {ty} @llvm.{intr}.{ty}({ty}, {ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {ty} @llvm.{intr}.{ty}({ty} {a}, {ty} {b})\n"
                ));
            }
            NirBinOp::Max => {
                let intr = if st.is_signed_int() { "smax" } else { "umax" };
                self.decls
                    .add_intrinsic(format!("declare {ty} @llvm.{intr}.{ty}({ty}, {ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {ty} @llvm.{intr}.{ty}({ty} {a}, {ty} {b})\n"
                ));
            }
            NirBinOp::And => self
                .body_ir
                .push_str(&format!("  {dst_s} = and {ty} {a}, {b}\n")),
            NirBinOp::Or => self
                .body_ir
                .push_str(&format!("  {dst_s} = or {ty} {a}, {b}\n")),
            NirBinOp::Xor => self
                .body_ir
                .push_str(&format!("  {dst_s} = xor {ty} {a}, {b}\n")),
            NirBinOp::Shl => {
                let mask = bits - 1;
                let sh = self.next_tmp("sh_m");
                self.body_ir.push_str(&format!(
                    "  {sh} = and {ty} {b}, {mask}\n\
                     {dst_s} = shl {ty} {a}, {sh}\n"
                ));
            }
            NirBinOp::Shr => {
                let mask = bits - 1;
                let sh = self.next_tmp("sh_m");
                let op_s = if st.is_signed_int() { "ashr" } else { "lshr" };
                self.body_ir.push_str(&format!(
                    "  {sh} = and {ty} {b}, {mask}\n\
                     {dst_s} = {op_s} {ty} {a}, {sh}\n"
                ));
            }
            NirBinOp::Rotl => {
                self.decls
                    .add_intrinsic(format!("declare {ty} @llvm.fshl.{ty}({ty}, {ty}, {ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {ty} @llvm.fshl.{ty}({ty} {a}, {ty} {a}, {ty} {b})\n"
                ));
            }
            NirBinOp::Rotr => {
                self.decls
                    .add_intrinsic(format!("declare {ty} @llvm.fshr.{ty}({ty}, {ty}, {ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {ty} @llvm.fshr.{ty}({ty} {a}, {ty} {a}, {ty} {b})\n"
                ));
            }
            NirBinOp::AddSat => {
                let intr = if st.is_signed_int() {
                    "sadd.sat"
                } else {
                    "uadd.sat"
                };
                self.decls
                    .add_intrinsic(format!("declare {ty} @llvm.{intr}.{ty}({ty}, {ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {ty} @llvm.{intr}.{ty}({ty} {a}, {ty} {b})\n"
                ));
            }
            NirBinOp::SubSat => {
                let intr = if st.is_signed_int() {
                    "ssub.sat"
                } else {
                    "usub.sat"
                };
                self.decls
                    .add_intrinsic(format!("declare {ty} @llvm.{intr}.{ty}({ty}, {ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {ty} @llvm.{intr}.{ty}({ty} {a}, {ty} {b})\n"
                ));
            }
            NirBinOp::MulHi => {
                if bits == 128 {
                    if st.is_signed_int() {
                        self.decls.require_mul_hi_i128();
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call fastcc i128 @__noesis_mul_hi_i128(i128 {a}, i128 {b})\n"
                        ));
                    } else {
                        self.decls.require_mul_hi_u128();
                        self.body_ir.push_str(&format!(
                            "  {dst_s} = call fastcc i128 @__noesis_mul_hi_u128(i128 {a}, i128 {b})\n"
                        ));
                    }
                } else {
                    let wide_bits = bits * 2;
                    let wty = format!("i{wide_bits}");
                    let ext = if st.is_signed_int() { "sext" } else { "zext" };
                    let wa = self.next_tmp("mh_a");
                    let wb = self.next_tmp("mh_b");
                    let wp = self.next_tmp("mh_p");
                    let wh = self.next_tmp("mh_h");
                    self.body_ir.push_str(&format!(
                        "  {wa} = {ext} {ty} {a} to {wty}\n\
                         {wb} = {ext} {ty} {b} to {wty}\n\
                         {wp} = mul {wty} {wa}, {wb}\n\
                         {wh} = lshr {wty} {wp}, {bits}\n\
                         {dst_s} = trunc {wty} {wh} to {ty}\n"
                    ));
                }
            }
            _ => {
                return Err(LlvmError::Unsupported(format!(
                    "binary op `{}` unsupported on `{}`",
                    op.name(),
                    st.name()
                )));
            }
        }
        Ok(())
    }

    fn emit_safe_int_div_rem(
        &mut self,
        st: ScalarType,
        is_div: bool,
        a: &str,
        b: &str,
        dst_s: &str,
    ) {
        let ty = llvm_ssa_scalar_ty(st, self.target);
        let is_z = self.next_tmp("div_z");
        self.body_ir
            .push_str(&format!("  {is_z} = icmp eq {ty} {b}, 0\n"));

        if st.is_signed_int() {
            let min_val = signed_int_min_str(st);
            let a_min = self.next_tmp("div_amin");
            let b_m1 = self.next_tmp("div_bm1");
            let is_ovf = self.next_tmp("div_ovf");
            let bad = self.next_tmp("div_bad");
            let safe_b = self.next_tmp("div_sb");
            let raw = self.next_tmp("div_raw");
            let op_s = if is_div { "sdiv" } else { "srem" };
            self.body_ir.push_str(&format!(
                "  {a_min} = icmp eq {ty} {a}, {min_val}\n\
                 {b_m1} = icmp eq {ty} {b}, -1\n\
                 {is_ovf} = and i1 {a_min}, {b_m1}\n\
                 {bad} = or i1 {is_z}, {is_ovf}\n\
                 {safe_b} = select i1 {bad}, {ty} 1, {ty} {b}\n\
                 {raw} = {op_s} {ty} {a}, {safe_b}\n"
            ));
            if is_div {
                let q_ovf = self.next_tmp("div_qovf");
                self.body_ir.push_str(&format!(
                    "  {q_ovf} = select i1 {is_ovf}, {ty} {min_val}, {ty} {raw}\n\
                     {dst_s} = select i1 {is_z}, {ty} 0, {ty} {q_ovf}\n"
                ));
            } else {
                self.body_ir.push_str(&format!(
                    "  {dst_s} = select i1 {bad}, {ty} 0, {ty} {raw}\n"
                ));
            }
        } else {
            let safe_b = self.next_tmp("div_sb");
            let raw = self.next_tmp("div_raw");
            let op_s = if is_div { "udiv" } else { "urem" };
            self.body_ir.push_str(&format!(
                "  {safe_b} = select i1 {is_z}, {ty} 1, {ty} {b}\n\
                 {raw} = {op_s} {ty} {a}, {safe_b}\n\
                 {dst_s} = select i1 {is_z}, {ty} 0, {ty} {raw}\n"
            ));
        }
    }

    fn emit_fma(
        &mut self,
        dst: ValueId,
        a: NirOperand,
        b: NirOperand,
        c: NirOperand,
        fm: &str,
    ) -> Result<(), LlvmError> {
        let NirType::Scalar(st) = self.func.value_types[dst.0 as usize] else {
            return Err(LlvmError::Unsupported("Fma on non-scalar type".to_string()));
        };
        let dst_s = self.val_name(dst);
        let av = self.fmt_operand(a);
        let bv = self.fmt_operand(b);
        let cv = self.fmt_operand(c);
        if st.is_soft_float() {
            let fa = self.emit_to_f32(st, &av);
            let fb = self.emit_to_f32(st, &bv);
            let fc = self.emit_to_f32(st, &cv);
            let prod = self.next_tmp("sf_fma_p");
            let sum = self.next_tmp("sf_fma_s");
            self.body_ir.push_str(&format!(
                "  {prod} = fmul {fm}float {fa}, {fb}\n\
                 {sum} = fadd {fm}float {prod}, {fc}\n"
            ));
            self.emit_from_f32(st, &sum, &dst_s);
        } else if st.is_float() {
            let ty = llvm_ssa_scalar_ty(st, self.target);
            if !fm.is_empty() {
                // Inside an associative float `Reduce` loop (where E-Graph may fuse
                // `acc + (a * b)` into `Fma(a, b, acc)`), emit explicit `fmul reassoc contract`
                // + `fadd reassoc contract` so LLVM's LoopVectorizer recognizes the `fadd`
                // horizontal reduction recurrence and lowers it to 4x-interleaved AVX-512 `vfmadd`!
                let p = self.next_tmp("fma_p");
                self.body_ir.push_str(&format!(
                    "  {p} = fmul {fm}{ty} {av}, {bv}\n\
                     {dst_s} = fadd {fm}{ty} {p}, {cv}\n"
                ));
            } else {
                let sfx = llvm_intrinsic_scalar_suffix(st, self.target);
                self.decls.add_intrinsic(format!(
                    "declare {ty} @llvm.fmuladd.{sfx}({ty}, {ty}, {ty})"
                ));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {ty} @llvm.fmuladd.{sfx}({ty} {av}, {ty} {bv}, {ty} {cv})\n"
                ));
            }
        } else {
            let ty = llvm_ssa_scalar_ty(st, self.target);
            let p = self.next_tmp("ifma_p");
            self.body_ir.push_str(&format!(
                "  {p} = mul {ty} {av}, {bv}\n\
                 {dst_s} = add {ty} {p}, {cv}\n"
            ));
        }
        Ok(())
    }

    fn emit_clamp(
        &mut self,
        dst: ValueId,
        x: NirOperand,
        lo: NirOperand,
        hi: NirOperand,
    ) -> Result<(), LlvmError> {
        let NirType::Scalar(st) = self.func.value_types[dst.0 as usize] else {
            return Err(LlvmError::Unsupported(
                "Clamp on non-scalar type".to_string(),
            ));
        };
        let dst_s = self.val_name(dst);
        let xv = self.fmt_operand(x);
        let lov = self.fmt_operand(lo);
        let hiv = self.fmt_operand(hi);
        if st.is_soft_float() {
            let fx = self.emit_to_f32(st, &xv);
            let flo = self.emit_to_f32(st, &lov);
            let fhi = self.emit_to_f32(st, &hiv);
            let c1 = self.next_tmp("cl_lt");
            let c2 = self.next_tmp("cl_gt");
            let hi_cl = self.next_tmp("cl_hi");
            let res = self.next_tmp("cl_r");
            self.body_ir.push_str(&format!(
                "  {c1} = fcmp olt float {fx}, {flo}\n\
                 {c2} = fcmp ogt float {fx}, {fhi}\n\
                 {hi_cl} = select i1 {c2}, float {fhi}, float {fx}\n\
                 {res} = select i1 {c1}, float {flo}, float {hi_cl}\n"
            ));
            self.emit_from_f32(st, &res, &dst_s);
        } else if st.is_float() {
            let ty = llvm_ssa_scalar_ty(st, self.target);
            let c1 = self.next_tmp("cl_lt");
            let c2 = self.next_tmp("cl_gt");
            let hi_cl = self.next_tmp("cl_hi");
            self.body_ir.push_str(&format!(
                "  {c1} = fcmp olt {ty} {xv}, {lov}\n\
                 {c2} = fcmp ogt {ty} {xv}, {hiv}\n\
                 {hi_cl} = select i1 {c2}, {ty} {hiv}, {ty} {xv}\n\
                 {dst_s} = select i1 {c1}, {ty} {lov}, {ty} {hi_cl}\n"
            ));
        } else {
            let ty = llvm_ssa_scalar_ty(st, self.target);
            let (lt_p, gt_p) = if st.is_signed_int() {
                ("slt", "sgt")
            } else {
                ("ult", "ugt")
            };
            let c1 = self.next_tmp("cl_lt");
            let c2 = self.next_tmp("cl_gt");
            let hi_cl = self.next_tmp("cl_hi");
            self.body_ir.push_str(&format!(
                "  {c1} = icmp {lt_p} {ty} {xv}, {lov}\n\
                 {c2} = icmp {gt_p} {ty} {xv}, {hiv}\n\
                 {hi_cl} = select i1 {c2}, {ty} {hiv}, {ty} {xv}\n\
                 {dst_s} = select i1 {c1}, {ty} {lov}, {ty} {hi_cl}\n"
            ));
        }
        Ok(())
    }

    fn emit_unary(
        &mut self,
        dst: ValueId,
        op: NirUnaryOp,
        src: NirOperand,
    ) -> Result<(), LlvmError> {
        let NirType::Scalar(dst_st) = self.func.value_types[dst.0 as usize] else {
            return Err(LlvmError::Unsupported(
                "UnaryOp on non-scalar type".to_string(),
            ));
        };
        let src_st = self.operand_scalar(src);
        let dst_s = self.val_name(dst);
        let sv = self.fmt_operand(src);

        // Soft floats (`f16` / `bf16`)
        if dst_st.is_soft_float() {
            let fx = self.emit_to_f32(dst_st, &sv);
            let fres = self.next_tmp("sf_u");
            match op {
                NirUnaryOp::Neg => self
                    .body_ir
                    .push_str(&format!("  {fres} = fneg float {fx}\n")),
                NirUnaryOp::Abs => {
                    self.decls
                        .add_intrinsic("declare float @llvm.fabs.f32(float)");
                    self.body_ir.push_str(&format!(
                        "  {fres} = call float @llvm.fabs.f32(float {fx})\n"
                    ));
                }
                NirUnaryOp::Sqrt => {
                    self.decls
                        .add_intrinsic("declare float @llvm.sqrt.f32(float)");
                    let pos = self.next_tmp("sq_p");
                    let cl = self.next_tmp("sq_c");
                    self.body_ir.push_str(&format!(
                        "  {pos} = fcmp ogt float {fx}, 0.0\n\
                         {cl} = select i1 {pos}, float {fx}, float 0.0\n\
                         {fres} = call float @llvm.sqrt.f32(float {cl})\n"
                    ));
                }
                NirUnaryOp::Sin => {
                    self.decls.note_libm_needed();
                    self.decls
                        .add_intrinsic("declare float @llvm.sin.f32(float)");
                    self.body_ir.push_str(&format!(
                        "  {fres} = call float @llvm.sin.f32(float {fx})\n"
                    ));
                }
                NirUnaryOp::Cos => {
                    self.decls.note_libm_needed();
                    self.decls
                        .add_intrinsic("declare float @llvm.cos.f32(float)");
                    self.body_ir.push_str(&format!(
                        "  {fres} = call float @llvm.cos.f32(float {fx})\n"
                    ));
                }
                NirUnaryOp::Exp => {
                    self.decls.note_libm_needed();
                    self.decls
                        .add_intrinsic("declare float @llvm.exp.f32(float)");
                    self.body_ir.push_str(&format!(
                        "  {fres} = call float @llvm.exp.f32(float {fx})\n"
                    ));
                }
                NirUnaryOp::Floor => {
                    self.decls
                        .add_intrinsic("declare float @llvm.floor.f32(float)");
                    self.body_ir.push_str(&format!(
                        "  {fres} = call float @llvm.floor.f32(float {fx})\n"
                    ));
                }
                NirUnaryOp::Tanh => {
                    self.decls.add_libm("declare float @tanhf(float) nounwind");
                    self.body_ir
                        .push_str(&format!("  {fres} = call float @tanhf(float {fx})\n"));
                }
                _ => {
                    return Err(LlvmError::Unsupported(format!(
                        "unary op `{}` unsupported on `{}`",
                        op.name(),
                        dst_st.name()
                    )));
                }
            }
            self.emit_from_f32(dst_st, &fres, &dst_s);
            return Ok(());
        }

        let dst_ty = llvm_ssa_scalar_ty(dst_st, self.target);
        let src_ty = llvm_ssa_scalar_ty(src_st, self.target);

        match op {
            NirUnaryOp::Neg => {
                if dst_st.is_float() {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = fneg {dst_ty} {sv}\n"));
                } else {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = sub {dst_ty} 0, {sv}\n"));
                }
            }
            NirUnaryOp::Abs => {
                if dst_st.is_float() {
                    let sfx = llvm_intrinsic_scalar_suffix(dst_st, self.target);
                    self.decls
                        .add_intrinsic(format!("declare {dst_ty} @llvm.fabs.{sfx}({dst_ty})"));
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = call {dst_ty} @llvm.fabs.{sfx}({dst_ty} {sv})\n"
                    ));
                } else if dst_st.is_signed_int() {
                    self.decls.add_intrinsic(format!(
                        "declare {dst_ty} @llvm.abs.{dst_ty}({dst_ty}, i1 immarg)"
                    ));
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = call {dst_ty} @llvm.abs.{dst_ty}({dst_ty} {sv}, i1 false)\n"
                    ));
                } else {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = add {dst_ty} {sv}, 0\n"));
                }
            }
            NirUnaryOp::Not => {
                if dst_st == ScalarType::Bool {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = xor i1 {sv}, true\n"));
                } else {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = xor {dst_ty} {sv}, -1\n"));
                }
            }
            NirUnaryOp::Sqrt => {
                let sfx = llvm_intrinsic_scalar_suffix(dst_st, self.target);
                self.decls
                    .add_intrinsic(format!("declare {dst_ty} @llvm.sqrt.{sfx}({dst_ty})"));
                let pos = self.next_tmp("sq_p");
                let cl = self.next_tmp("sq_c");
                self.body_ir.push_str(&format!(
                    "  {pos} = fcmp ogt {dst_ty} {sv}, 0.0\n\
                     {cl} = select i1 {pos}, {dst_ty} {sv}, {dst_ty} 0.0\n\
                     {dst_s} = call {dst_ty} @llvm.sqrt.{sfx}({dst_ty} {cl})\n"
                ));
            }
            NirUnaryOp::Sin => {
                let sfx = llvm_intrinsic_scalar_suffix(dst_st, self.target);
                self.decls.note_libm_needed();
                self.decls
                    .add_intrinsic(format!("declare {dst_ty} @llvm.sin.{sfx}({dst_ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {dst_ty} @llvm.sin.{sfx}({dst_ty} {sv})\n"
                ));
            }
            NirUnaryOp::Cos => {
                let sfx = llvm_intrinsic_scalar_suffix(dst_st, self.target);
                self.decls.note_libm_needed();
                self.decls
                    .add_intrinsic(format!("declare {dst_ty} @llvm.cos.{sfx}({dst_ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {dst_ty} @llvm.cos.{sfx}({dst_ty} {sv})\n"
                ));
            }
            NirUnaryOp::Exp => {
                let sfx = llvm_intrinsic_scalar_suffix(dst_st, self.target);
                self.decls.note_libm_needed();
                self.decls
                    .add_intrinsic(format!("declare {dst_ty} @llvm.exp.{sfx}({dst_ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {dst_ty} @llvm.exp.{sfx}({dst_ty} {sv})\n"
                ));
            }
            NirUnaryOp::Floor => {
                let sfx = llvm_intrinsic_scalar_suffix(dst_st, self.target);
                self.decls
                    .add_intrinsic(format!("declare {dst_ty} @llvm.floor.{sfx}({dst_ty})"));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {dst_ty} @llvm.floor.{sfx}({dst_ty} {sv})\n"
                ));
            }
            NirUnaryOp::Tanh => {
                if dst_st == ScalarType::F32 {
                    self.decls.add_libm("declare float @tanhf(float) nounwind");
                    self.body_ir
                        .push_str(&format!("  {dst_s} = call float @tanhf(float {sv})\n"));
                } else {
                    self.decls.add_libm("declare double @tanh(double) nounwind");
                    self.body_ir
                        .push_str(&format!("  {dst_s} = call double @tanh(double {sv})\n"));
                }
            }
            NirUnaryOp::Popcnt | NirUnaryOp::Clz | NirUnaryOp::Ctz => {
                let src_bits = scalar_bit_width(src_st, self.target);
                let dst_bits = scalar_bit_width(dst_st, self.target);
                let raw = if src_bits == dst_bits {
                    dst_s.clone()
                } else {
                    self.next_tmp("bit_raw")
                };
                match op {
                    NirUnaryOp::Popcnt => {
                        self.decls.add_intrinsic(format!(
                            "declare {src_ty} @llvm.ctpop.{src_ty}({src_ty})"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {raw} = call {src_ty} @llvm.ctpop.{src_ty}({src_ty} {sv})\n"
                        ));
                    }
                    NirUnaryOp::Clz => {
                        self.decls.add_intrinsic(format!(
                            "declare {src_ty} @llvm.ctlz.{src_ty}({src_ty}, i1 immarg)"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {raw} = call {src_ty} @llvm.ctlz.{src_ty}({src_ty} {sv}, i1 false)\n"
                        ));
                    }
                    NirUnaryOp::Ctz => {
                        self.decls.add_intrinsic(format!(
                            "declare {src_ty} @llvm.cttz.{src_ty}({src_ty}, i1 immarg)"
                        ));
                        self.body_ir.push_str(&format!(
                            "  {raw} = call {src_ty} @llvm.cttz.{src_ty}({src_ty} {sv}, i1 false)\n"
                        ));
                    }
                    _ => unreachable!(),
                }
                if src_bits < dst_bits {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = zext {src_ty} {raw} to {dst_ty}\n"));
                } else if src_bits > dst_bits {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = trunc {src_ty} {raw} to {dst_ty}\n"));
                }
            }
            NirUnaryOp::Bswap => {
                let bits = scalar_bit_width(dst_st, self.target);
                if bits <= 8 {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = add {dst_ty} {sv}, 0\n"));
                } else {
                    self.decls
                        .add_intrinsic(format!("declare {dst_ty} @llvm.bswap.{dst_ty}({dst_ty})"));
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = call {dst_ty} @llvm.bswap.{dst_ty}({dst_ty} {sv})\n"
                    ));
                }
            }
            NirUnaryOp::Bitrev => {
                self.decls.add_intrinsic(format!(
                    "declare {dst_ty} @llvm.bitreverse.{dst_ty}({dst_ty})"
                ));
                self.body_ir.push_str(&format!(
                    "  {dst_s} = call {dst_ty} @llvm.bitreverse.{dst_ty}({dst_ty} {sv})\n"
                ));
            }
            NirUnaryOp::ArgMax | NirUnaryOp::Sum => {
                return Err(LlvmError::Unsupported(format!(
                    "!N1 vector unary op `{}` requires the NIR interpreter",
                    op.name()
                )));
            }
        }
        Ok(())
    }

    fn emit_cmp(
        &mut self,
        dst: ValueId,
        op: CmpOp,
        lhs: NirOperand,
        rhs: NirOperand,
    ) -> Result<(), LlvmError> {
        let st = self.operand_scalar(lhs);
        let dst_s = self.val_name(dst);
        let a_raw = self.fmt_operand(lhs);
        let b_raw = self.fmt_operand(rhs);

        if st.is_soft_float() {
            let fa = self.emit_to_f32(st, &a_raw);
            let fb = self.emit_to_f32(st, &b_raw);
            let pred = match op {
                CmpOp::Eq => "oeq",
                CmpOp::Ne => "une",
                CmpOp::Lt => "olt",
                CmpOp::Le => "ole",
                CmpOp::Gt => "ogt",
                CmpOp::Ge => "oge",
            };
            self.body_ir
                .push_str(&format!("  {dst_s} = fcmp {pred} float {fa}, {fb}\n"));
            return Ok(());
        }

        let ty = llvm_ssa_scalar_ty(st, self.target);
        if st.is_float() {
            let pred = match op {
                CmpOp::Eq => "oeq",
                CmpOp::Ne => "une",
                CmpOp::Lt => "olt",
                CmpOp::Le => "ole",
                CmpOp::Gt => "ogt",
                CmpOp::Ge => "oge",
            };
            self.body_ir
                .push_str(&format!("  {dst_s} = fcmp {pred} {ty} {a_raw}, {b_raw}\n"));
            return Ok(());
        }

        let pred = match (op, st.is_signed_int()) {
            (CmpOp::Eq, _) => "eq",
            (CmpOp::Ne, _) => "ne",
            (CmpOp::Lt, true) => "slt",
            (CmpOp::Le, true) => "sle",
            (CmpOp::Gt, true) => "sgt",
            (CmpOp::Ge, true) => "sge",
            (CmpOp::Lt, false) => "ult",
            (CmpOp::Le, false) => "ule",
            (CmpOp::Gt, false) => "ugt",
            (CmpOp::Ge, false) => "uge",
        };

        // Check `usize` wraparound-safe overflow guard matching `codegen.rs`.
        let a_ovf = if st == ScalarType::Usize {
            match lhs {
                NirOperand::Value(v) => self.noovf_flags.get(&v).cloned(),
                _ => None,
            }
        } else {
            None
        };
        let b_ovf = if st == ScalarType::Usize {
            match rhs {
                NirOperand::Value(v) => self.noovf_flags.get(&v).cloned(),
                _ => None,
            }
        } else {
            None
        };

        match (a_ovf, b_ovf, op) {
            (Some(nf), None, CmpOp::Lt | CmpOp::Le) | (None, Some(nf), CmpOp::Gt | CmpOp::Ge) => {
                let raw = self.next_tmp("cmp_raw");
                self.body_ir.push_str(&format!(
                    "  {raw} = icmp {pred} {ty} {a_raw}, {b_raw}\n\
                     {dst_s} = and i1 {nf}, {raw}\n"
                ));
            }
            (Some(nf), None, CmpOp::Gt | CmpOp::Ge) | (None, Some(nf), CmpOp::Lt | CmpOp::Le) => {
                let raw = self.next_tmp("cmp_raw");
                let ovf = self.next_tmp("cmp_ovf");
                self.body_ir.push_str(&format!(
                    "  {raw} = icmp {pred} {ty} {a_raw}, {b_raw}\n\
                     {ovf} = xor i1 {nf}, true\n\
                     {dst_s} = or i1 {ovf}, {raw}\n"
                ));
            }
            _ => {
                self.body_ir
                    .push_str(&format!("  {dst_s} = icmp {pred} {ty} {a_raw}, {b_raw}\n"));
            }
        }
        Ok(())
    }

    fn emit_cast(&mut self, dst: ValueId, src: NirOperand) -> Result<(), LlvmError> {
        let NirType::Scalar(dst_st) = self.func.value_types[dst.0 as usize] else {
            return Err(LlvmError::Unsupported(
                "Cast to non-scalar type".to_string(),
            ));
        };
        let src_st = self.operand_scalar(src);
        let dst_s = self.val_name(dst);
        let sv = self.fmt_operand(src);

        if src_st == dst_st {
            let ty = llvm_ssa_scalar_ty(dst_st, self.target);
            if dst_st.is_float() && !dst_st.is_soft_float() {
                self.body_ir
                    .push_str(&format!("  {dst_s} = fadd {ty} {sv}, -0.0\n"));
            } else if dst_st == ScalarType::Bool {
                self.body_ir
                    .push_str(&format!("  {dst_s} = or i1 {sv}, false\n"));
            } else {
                self.body_ir
                    .push_str(&format!("  {dst_s} = add {ty} {sv}, 0\n"));
            }
            return Ok(());
        }

        // Normalize soft floats through `f32`.
        if src_st.is_soft_float() && dst_st.is_soft_float() {
            let f = self.emit_to_f32(src_st, &sv);
            self.emit_from_f32(dst_st, &f, &dst_s);
            return Ok(());
        }
        if src_st.is_soft_float() {
            let f = self.emit_to_f32(src_st, &sv);
            self.emit_hard_cast(ScalarType::F32, dst_st, &f, &dst_s);
            return Ok(());
        }
        if dst_st.is_soft_float() {
            let f = self.next_tmp("cast_f32");
            self.emit_hard_cast(src_st, ScalarType::F32, &sv, &f);
            self.emit_from_f32(dst_st, &f, &dst_s);
            return Ok(());
        }

        self.emit_hard_cast(src_st, dst_st, &sv, &dst_s);
        Ok(())
    }

    fn emit_hard_cast(&mut self, src_st: ScalarType, dst_st: ScalarType, sv: &str, dst_s: &str) {
        let s_ty = llvm_ssa_scalar_ty(src_st, self.target);
        let d_ty = llvm_ssa_scalar_ty(dst_st, self.target);

        if src_st == dst_st {
            if dst_st.is_float() {
                self.body_ir
                    .push_str(&format!("  {dst_s} = fadd {d_ty} {sv}, -0.0\n"));
            } else if dst_st == ScalarType::Bool {
                self.body_ir
                    .push_str(&format!("  {dst_s} = or i1 {sv}, false\n"));
            } else {
                self.body_ir
                    .push_str(&format!("  {dst_s} = add {d_ty} {sv}, 0\n"));
            }
            return;
        }

        if dst_st == ScalarType::Bool {
            if src_st.is_float() {
                self.body_ir
                    .push_str(&format!("  {dst_s} = fcmp une {s_ty} {sv}, 0.0\n"));
            } else {
                self.body_ir
                    .push_str(&format!("  {dst_s} = icmp ne {s_ty} {sv}, 0\n"));
            }
            return;
        }

        if src_st == ScalarType::Bool {
            if dst_st.is_float() {
                self.body_ir
                    .push_str(&format!("  {dst_s} = uitofp i1 {sv} to {d_ty}\n"));
            } else {
                self.body_ir
                    .push_str(&format!("  {dst_s} = zext i1 {sv} to {d_ty}\n"));
            }
            return;
        }

        match (src_st.is_float(), dst_st.is_float()) {
            (true, true) => {
                let op = if src_st == ScalarType::F32 {
                    "fpext"
                } else {
                    "fptrunc"
                };
                self.body_ir
                    .push_str(&format!("  {dst_s} = {op} {s_ty} {sv} to {d_ty}\n"));
            }
            (true, false) => {
                let op = if dst_st.is_signed_int() {
                    "fptosi"
                } else {
                    "fptoui"
                };
                self.body_ir
                    .push_str(&format!("  {dst_s} = {op} {s_ty} {sv} to {d_ty}\n"));
            }
            (false, true) => {
                let op = if src_st.is_signed_int() {
                    "sitofp"
                } else {
                    "uitofp"
                };
                self.body_ir
                    .push_str(&format!("  {dst_s} = {op} {s_ty} {sv} to {d_ty}\n"));
            }
            (false, false) => {
                let sb = scalar_bit_width(src_st, self.target);
                let db = scalar_bit_width(dst_st, self.target);
                if sb == db {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = add {d_ty} {sv}, 0\n"));
                } else if sb > db {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = trunc {s_ty} {sv} to {d_ty}\n"));
                } else {
                    let op = if src_st.is_signed_int() {
                        "sext"
                    } else {
                        "zext"
                    };
                    self.body_ir
                        .push_str(&format!("  {dst_s} = {op} {s_ty} {sv} to {d_ty}\n"));
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // SIMD Binary Vector Lowering
    // -----------------------------------------------------------------------

    fn emit_vbinop(
        &mut self,
        dst: ValueId,
        op: SimdBinOp,
        lhs: NirOperand,
        rhs: NirOperand,
    ) -> Result<(), LlvmError> {
        let NirType::Vec(elem, lanes) = self.func.value_types[dst.0 as usize] else {
            return Err(LlvmError::Unsupported("VBinOp non-vec dst".to_string()));
        };
        let dst_s = self.val_name(dst);
        let vty = llvm_vec_ty(elem, lanes, self.target);
        let ety = llvm_ssa_scalar_ty(elem, self.target);
        let a = self.fmt_operand(lhs);
        let b = self.fmt_operand(rhs);

        match op {
            SimdBinOp::Add => {
                let op_s = if elem.is_float() { "fadd" } else { "add" };
                self.body_ir
                    .push_str(&format!("  {dst_s} = {op_s} {vty} {a}, {b}\n"));
            }
            SimdBinOp::Sub => {
                let op_s = if elem.is_float() { "fsub" } else { "sub" };
                self.body_ir
                    .push_str(&format!("  {dst_s} = {op_s} {vty} {a}, {b}\n"));
            }
            SimdBinOp::Mul => {
                let op_s = if elem.is_float() { "fmul" } else { "mul" };
                self.body_ir
                    .push_str(&format!("  {dst_s} = {op_s} {vty} {a}, {b}\n"));
            }
            SimdBinOp::And => self
                .body_ir
                .push_str(&format!("  {dst_s} = and {vty} {a}, {b}\n")),
            SimdBinOp::Or => self
                .body_ir
                .push_str(&format!("  {dst_s} = or {vty} {a}, {b}\n")),
            SimdBinOp::Xor => self
                .body_ir
                .push_str(&format!("  {dst_s} = xor {vty} {a}, {b}\n")),
            SimdBinOp::Div => {
                if elem.is_float() {
                    self.body_ir
                        .push_str(&format!("  {dst_s} = fdiv {vty} {a}, {b}\n"));
                } else {
                    let ones = splat_int_vec_const(ety, lanes, "1");
                    let z = self.next_tmp("vdiv_z");
                    self.body_ir
                        .push_str(&format!("  {z} = icmp eq {vty} {b}, zeroinitializer\n"));
                    if elem.is_signed_int() {
                        let mins = splat_int_vec_const(ety, lanes, signed_int_min_str(elem));
                        let m1s = splat_int_vec_const(ety, lanes, "-1");
                        let am = self.next_tmp("vdiv_am");
                        let bm = self.next_tmp("vdiv_bm");
                        let ovf = self.next_tmp("vdiv_ovf");
                        let bad = self.next_tmp("vdiv_bad");
                        let sb = self.next_tmp("vdiv_sb");
                        let q = self.next_tmp("vdiv_q");
                        let q2 = self.next_tmp("vdiv_q2");
                        self.body_ir.push_str(&format!(
                            "  {am} = icmp eq {vty} {a}, {mins}\n\
                             {bm} = icmp eq {vty} {b}, {m1s}\n\
                             {ovf} = and <{lanes} x i1> {am}, {bm}\n\
                             {bad} = or <{lanes} x i1> {z}, {ovf}\n\
                             {sb} = select <{lanes} x i1> {bad}, {vty} {ones}, {vty} {b}\n\
                             {q} = sdiv {vty} {a}, {sb}\n\
                             {q2} = select <{lanes} x i1> {ovf}, {vty} {mins}, {vty} {q}\n\
                             {dst_s} = select <{lanes} x i1> {z}, {vty} zeroinitializer, {vty} {q2}\n"
                        ));
                    } else {
                        let sb = self.next_tmp("vdiv_sb");
                        let q = self.next_tmp("vdiv_q");
                        self.body_ir.push_str(&format!(
                            "  {sb} = select <{lanes} x i1> {z}, {vty} {ones}, {vty} {b}\n\
                             {q} = udiv {vty} {a}, {sb}\n\
                             {dst_s} = select <{lanes} x i1> {z}, {vty} zeroinitializer, {vty} {q}\n"
                        ));
                    }
                }
            }
            SimdBinOp::Min | SimdBinOp::Max => {
                if elem.is_float() {
                    let pred = if matches!(op, SimdBinOp::Min) {
                        "olt"
                    } else {
                        "ogt"
                    };
                    let c = self.next_tmp("vmm_c");
                    self.body_ir.push_str(&format!(
                        "  {c} = fcmp {pred} {vty} {a}, {b}\n\
                         {dst_s} = select <{lanes} x i1> {c}, {vty} {a}, {vty} {b}\n"
                    ));
                } else {
                    let intr = match (op, elem.is_signed_int()) {
                        (SimdBinOp::Min, true) => "smin",
                        (SimdBinOp::Min, false) => "umin",
                        (SimdBinOp::Max, true) => "smax",
                        (SimdBinOp::Max, false) => "umax",
                        _ => unreachable!(),
                    };
                    let sfx = llvm_intrinsic_vec_suffix(elem, lanes, self.target);
                    self.decls
                        .add_intrinsic(format!("declare {vty} @llvm.{intr}.{sfx}({vty}, {vty})"));
                    self.body_ir.push_str(&format!(
                        "  {dst_s} = call {vty} @llvm.{intr}.{sfx}({vty} {a}, {vty} {b})\n"
                    ));
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal Function Call Lowering (Full C-ABI Parity)
    // -----------------------------------------------------------------------

    fn emit_call(
        &mut self,
        dst: Option<ValueId>,
        callee_name: &str,
        args: &[NirOperand],
    ) -> Result<(), LlvmError> {
        let u_ty = self.target.usize_llvm_ty();
        if let Some(ext) = self.module.extern_fn(callee_name) {
            let ret_sig = match &ext.ret_type {
                NirType::Void => "void".to_string(),
                NirType::Scalar(s) => format!(
                    "{}{}",
                    scalar_ext_attr(*s),
                    llvm_ssa_scalar_ty(*s, self.target)
                ),
                other => {
                    return Err(LlvmError::Unsupported(format!(
                        "extern fn `{callee_name}` unsupported return type `{}`",
                        other.display_name()
                    )));
                }
            };
            let mut call_args = Vec::with_capacity(args.len() * 2);
            for (arg, param_ty) in args.iter().zip(ext.params.iter()) {
                match param_ty {
                    NirType::Scalar(s) => {
                        let ty = llvm_ssa_scalar_ty(*s, self.target);
                        let ext_attr = scalar_ext_attr(*s);
                        let v = self.fmt_operand(*arg);
                        call_args.push(format!("{ty} {ext_attr}{v}"));
                    }
                    NirType::RoSlice(_) | NirType::MutSlice(_) => {
                        let NirOperand::Value(av) = *arg else {
                            return Err(LlvmError::Unsupported(
                                "slice call arg must be value".to_string(),
                            ));
                        };
                        let (p, l) = self.slice_ptr_len(av)?;
                        call_args.push(format!("ptr {p}"));
                        call_args.push(format!("{u_ty} {l}"));
                    }
                    other => {
                        return Err(LlvmError::Unsupported(format!(
                            "extern fn `{callee_name}` unsupported parameter type `{}`",
                            other.display_name()
                        )));
                    }
                }
            }
            let args_str = call_args.join(", ");
            let sym = &ext.name;
            match (dst, &ext.ret_type) {
                (None, _) | (_, NirType::Void) => {
                    self.body_ir
                        .push_str(&format!("  call {ret_sig} @{sym}({args_str})\n"));
                }
                (Some(d), NirType::Scalar(_)) => {
                    let dst_s = self.val_name(d);
                    self.body_ir
                        .push_str(&format!("  {dst_s} = call {ret_sig} @{sym}({args_str})\n"));
                }
                (Some(_), other) => {
                    return Err(LlvmError::Unsupported(format!(
                        "extern fn `{callee_name}` unsupported return type `{}`",
                        other.display_name()
                    )));
                }
            }
            return Ok(());
        }

        let callee = *self.fn_map.get(callee_name).ok_or_else(|| {
            LlvmError::Unsupported(format!("call to undefined function `{callee_name}`"))
        })?;
        let init_rt_args =
            self.options.crate_type == CrateType::Bin && !self.module.extern_fns.is_empty();
        let sym = resolve_fn_symbol(callee_name, callee, self.options, init_rt_args);
        let ptr_align = self.target.pointer_width_bytes();

        let (ret_sig, sret_slot) = match &callee.ret_type {
            NirType::Res(ok, err) => {
                let abi = classify_res_abi(*ok, *err, self.target);
                match abi.kind {
                    ResAbiKind::SretByval { .. } => {
                        let s = self.alloc_entry_slot(&abi.mem_ty, abi.align);
                        (
                            "void".to_string(),
                            Some((
                                format!("ptr sret({}) align {} {s}", abi.mem_ty, abi.align),
                                s,
                            )),
                        )
                    }
                    ResAbiKind::DirectInt { ret_bits, .. } => (format!("i{ret_bits}"), None),
                    ResAbiKind::X86Pair { hi_ty } => (format!("{{ i64, {hi_ty} }}"), None),
                    ResAbiKind::Aarch64Array2I64 => ("[2 x i64]".to_string(), None),
                }
            }
            NirType::Own(_) => match classify_own_abi(self.target) {
                OwnAbiKind::X86Pair => ("{ ptr, i64 }".to_string(), None),
                OwnAbiKind::Aarch64Array2I64 => ("[2 x i64]".to_string(), None),
                OwnAbiKind::WasmSretByval => {
                    let s = self.alloc_entry_slot("{ ptr, i32 }", 4);
                    (
                        "void".to_string(),
                        Some((format!("ptr sret({{ ptr, i32 }}) align 4 {s}"), s)),
                    )
                }
            },
            NirType::Scalar(s) => (
                format!(
                    "{}{}",
                    scalar_ext_attr(*s),
                    llvm_ssa_scalar_ty(*s, self.target)
                ),
                None,
            ),
            NirType::Vec(e, l) => (llvm_vec_ty(*e, *l, self.target), None),
            NirType::Void => ("void".to_string(), None),
            _ => ("void".to_string(), None),
        };

        let mut call_args = Vec::new();
        if let Some((ref sret_arg, _)) = sret_slot {
            call_args.push(sret_arg.clone());
        }

        for (arg, param) in args.iter().zip(callee.params.iter()) {
            match &param.ty {
                NirType::Scalar(s) => {
                    let ty = llvm_ssa_scalar_ty(*s, self.target);
                    let ext = scalar_ext_attr(*s);
                    let v = self.fmt_operand(*arg);
                    call_args.push(format!("{ty} {ext}{v}"));
                }
                NirType::Vec(e, l) => {
                    let ty = llvm_vec_ty(*e, *l, self.target);
                    let v = self.fmt_operand(*arg);
                    call_args.push(format!("{ty} {v}"));
                }
                NirType::RoSlice(_) | NirType::MutSlice(_) => {
                    let NirOperand::Value(av) = *arg else {
                        return Err(LlvmError::Unsupported(
                            "slice call arg must be value".to_string(),
                        ));
                    };
                    let (p, l) = self.slice_ptr_len(av)?;
                    call_args.push(format!("ptr {p}"));
                    call_args.push(format!("{u_ty} {l}"));
                }
                NirType::SoaRo(_) | NirType::SoaMut(_) => {
                    let NirOperand::Value(av) = *arg else {
                        return Err(LlvmError::Unsupported(
                            "SoA call arg must be value".to_string(),
                        ));
                    };
                    match self.caps.get(&av).cloned() {
                        Some(CapBinding::Soa { cols, len, .. }) => {
                            for (_, p) in cols {
                                call_args.push(format!("ptr {p}"));
                            }
                            call_args.push(format!("{u_ty} {len}"));
                        }
                        _ => {
                            return Err(LlvmError::Unsupported(format!(
                                "non-SoA arg %v{} passed as SoA",
                                av.0
                            )));
                        }
                    }
                }
                NirType::Arena => {
                    let NirOperand::Value(av) = *arg else {
                        return Err(LlvmError::Unsupported(
                            "arena call arg must be value".to_string(),
                        ));
                    };
                    let (aptr, alen, off_slot) = match self.caps.get(&av).cloned() {
                        Some(CapBinding::Arena { ptr, len, off_slot }) => (ptr, len, off_slot),
                        _ => {
                            return Err(LlvmError::Unsupported(format!(
                                "non-arena arg %v{} passed as arena",
                                av.0
                            )));
                        }
                    };
                    let off = self.next_tmp("ca_off");
                    let is_z = self.next_tmp("ca_z");
                    let gep = self.next_tmp("ca_gep");
                    let rp = self.next_tmp("ca_rp");
                    let rl = self.next_tmp("ca_rl");
                    self.body_ir.push_str(&format!(
                        "  {off} = load {u_ty}, ptr {off_slot}, align {ptr_align}\n\
                         {is_z} = icmp eq {u_ty} {off}, 0\n\
                         {gep} = getelementptr inbounds i8, ptr {aptr}, {u_ty} {off}\n\
                         {rp} = select i1 {is_z}, ptr {aptr}, ptr {gep}\n\
                         {rl} = sub {u_ty} {alen}, {off}\n"
                    ));
                    call_args.push(format!("ptr {rp}"));
                    call_args.push(format!("{u_ty} {rl}"));
                }
                NirType::Res(ok, err) => {
                    let v = self.fmt_operand(*arg);
                    let abi = classify_res_abi(*ok, *err, self.target);
                    match abi.kind {
                        ResAbiKind::SretByval { use_byval } => {
                            let tmp = self.alloc_entry_slot(&abi.mem_ty, abi.align);
                            self.body_ir.push_str(&format!(
                                "  store {} {v}, ptr {tmp}, align {}\n",
                                abi.mem_ty, abi.align
                            ));
                            if use_byval {
                                call_args.push(format!(
                                    "ptr byval({}) align {} {tmp}",
                                    abi.mem_ty, abi.align
                                ));
                            } else {
                                call_args.push(format!("ptr {tmp}"));
                            }
                        }
                        ResAbiKind::DirectInt { param_bits, .. } => {
                            let (tmp, st_align) = if (param_bits / 8) > abi.size {
                                (self.alloc_entry_slot("i64", 8), 8)
                            } else {
                                (
                                    self.alloc_entry_slot(&abi.mem_ty, abi.align.max(8)),
                                    abi.align,
                                )
                            };
                            let raw = self.next_tmp("carg_ri");
                            self.body_ir.push_str(&format!(
                                "  store {} zeroinitializer, ptr {tmp}, align {st_align}\n\
                                 store {} {v}, ptr {tmp}, align {}\n\
                                 {raw} = load i{param_bits}, ptr {tmp}, align {st_align}\n",
                                if (param_bits / 8) > abi.size {
                                    "i64"
                                } else {
                                    &abi.mem_ty
                                },
                                abi.mem_ty,
                                abi.align
                            ));
                            call_args.push(format!("i{param_bits} {raw}"));
                        }
                        ResAbiKind::X86Pair { hi_ty } => {
                            let tmp = self.alloc_entry_slot(&abi.mem_ty, abi.align.max(8));
                            let lo = self.next_tmp("carg_lo");
                            let hip = self.next_tmp("carg_hip");
                            let hi = self.next_tmp("carg_hi");
                            self.body_ir.push_str(&format!(
                                "  store {} zeroinitializer, ptr {tmp}, align {}\n\
                                 store {} {v}, ptr {tmp}, align {}\n\
                                 {lo} = load i64, ptr {tmp}, align 8\n\
                                 {hip} = getelementptr inbounds i8, ptr {tmp}, i64 8\n\
                                 {hi} = load {hi_ty}, ptr {hip}, align 8\n",
                                abi.mem_ty,
                                abi.align.max(8),
                                abi.mem_ty,
                                abi.align.max(8)
                            ));
                            call_args.push(format!("i64 {lo}"));
                            call_args.push(format!("{hi_ty} {hi}"));
                        }
                        ResAbiKind::Aarch64Array2I64 => {
                            let tmp = self.alloc_entry_slot("[2 x i64]", 8);
                            let arr = self.next_tmp("carg_arr");
                            self.body_ir.push_str(&format!(
                                "  store [2 x i64] zeroinitializer, ptr {tmp}, align 8\n\
                                 store {} {v}, ptr {tmp}, align 8\n\
                                 {arr} = load [2 x i64], ptr {tmp}, align 8\n",
                                abi.mem_ty
                            ));
                            call_args.push(format!("[2 x i64] {arr}"));
                        }
                    }
                }
                NirType::Own(_) => {
                    let NirOperand::Value(av) = *arg else {
                        return Err(LlvmError::Unsupported(
                            "own call arg must be value".to_string(),
                        ));
                    };
                    let (p_slot, l_slot) = match self.caps.get(&av).cloned() {
                        Some(CapBinding::Own { ptr_slot, len_slot }) => (ptr_slot, len_slot),
                        _ => {
                            return Err(LlvmError::Unsupported(format!(
                                "non-own arg %v{} passed as own",
                                av.0
                            )));
                        }
                    };
                    let p = self.next_tmp("cown_p");
                    let l = self.next_tmp("cown_l");
                    // Ownership transfers to callee: null out caller's slot!
                    self.body_ir.push_str(&format!(
                        "  {p} = load ptr, ptr {p_slot}, align {ptr_align}\n\
                         {l} = load {u_ty}, ptr {l_slot}, align {ptr_align}\n\
                         store ptr null, ptr {p_slot}, align {ptr_align}\n"
                    ));
                    match classify_own_abi(self.target) {
                        OwnAbiKind::X86Pair => {
                            call_args.push(format!("ptr {p}"));
                            call_args.push(format!("i64 {l}"));
                        }
                        OwnAbiKind::Aarch64Array2I64 => {
                            let tmp = self.alloc_entry_slot("[2 x i64]", 8);
                            let s0 = self.next_tmp("co_s0");
                            let s1 = self.next_tmp("co_s1");
                            let arr = self.next_tmp("co_arr");
                            self.body_ir.push_str(&format!(
                                "  {s0} = insertvalue {{ ptr, i64 }} undef, ptr {p}, 0\n\
                                 {s1} = insertvalue {{ ptr, i64 }} {s0}, i64 {l}, 1\n\
                                 store {{ ptr, i64 }} {s1}, ptr {tmp}, align 8\n\
                                 {arr} = load [2 x i64], ptr {tmp}, align 8\n"
                            ));
                            call_args.push(format!("[2 x i64] {arr}"));
                        }
                        OwnAbiKind::WasmSretByval => {
                            let tmp = self.alloc_entry_slot("{ ptr, i32 }", 4);
                            let s0 = self.next_tmp("co_s0");
                            let s1 = self.next_tmp("co_s1");
                            self.body_ir.push_str(&format!(
                                "  {s0} = insertvalue {{ ptr, i32 }} undef, ptr {p}, 0\n\
                                 {s1} = insertvalue {{ ptr, i32 }} {s0}, i32 {l}, 1\n\
                                 store {{ ptr, i32 }} {s1}, ptr {tmp}, align 4\n"
                            ));
                            call_args.push(format!("ptr byval({{ ptr, i32 }}) align 4 {tmp}"));
                        }
                    }
                }
                _ => {}
            }
        }

        // Emit call instruction and unpack return value according to target C ABI.
        let args_str = call_args.join(", ");
        match (dst, &callee.ret_type) {
            (None, _) | (_, NirType::Void) => {
                self.body_ir
                    .push_str(&format!("  call {ret_sig} @{sym}({args_str})\n"));
            }
            (Some(d), NirType::Scalar(_) | NirType::Vec(_, _)) => {
                let dst_s = self.val_name(d);
                self.body_ir
                    .push_str(&format!("  {dst_s} = call {ret_sig} @{sym}({args_str})\n"));
            }
            (Some(d), NirType::Res(ok, err)) => {
                let dst_s = self.val_name(d);
                let abi = classify_res_abi(*ok, *err, self.target);
                match abi.kind {
                    ResAbiKind::SretByval { .. } => {
                        let (_, s_ptr) = sret_slot.unwrap();
                        self.body_ir.push_str(&format!(
                            "  call void @{sym}({args_str})\n\
                             {dst_s} = load {}, ptr {s_ptr}, align {}\n",
                            abi.mem_ty, abi.align
                        ));
                    }
                    ResAbiKind::DirectInt { ret_bits, .. } => {
                        let raw = self.next_tmp("cres_i");
                        let tmp = self.alloc_entry_slot(&abi.mem_ty, abi.align.max(8));
                        self.body_ir.push_str(&format!(
                            "  {raw} = call i{ret_bits} @{sym}({args_str})\n\
                             store {} zeroinitializer, ptr {tmp}, align {}\n\
                             store i{ret_bits} {raw}, ptr {tmp}, align {}\n\
                             {dst_s} = load {}, ptr {tmp}, align {}\n",
                            abi.mem_ty, abi.align, abi.align, abi.mem_ty, abi.align
                        ));
                    }
                    ResAbiKind::X86Pair { hi_ty } => {
                        let raw = self.next_tmp("cres_p");
                        let lo = self.next_tmp("cres_lo");
                        let hi = self.next_tmp("cres_hi");
                        let tmp = self.alloc_entry_slot(&abi.mem_ty, abi.align.max(8));
                        let hip = self.next_tmp("cres_hip");
                        self.body_ir.push_str(&format!(
                            "  {raw} = call {{ i64, {hi_ty} }} @{sym}({args_str})\n\
                             {lo} = extractvalue {{ i64, {hi_ty} }} {raw}, 0\n\
                             {hi} = extractvalue {{ i64, {hi_ty} }} {raw}, 1\n\
                             store {} zeroinitializer, ptr {tmp}, align {}\n\
                             store i64 {lo}, ptr {tmp}, align 8\n\
                             {hip} = getelementptr inbounds i8, ptr {tmp}, i64 8\n\
                             store {hi_ty} {hi}, ptr {hip}, align 8\n\
                             {dst_s} = load {}, ptr {tmp}, align {}\n",
                            abi.mem_ty,
                            abi.align.max(8),
                            abi.mem_ty,
                            abi.align.max(8)
                        ));
                    }
                    ResAbiKind::Aarch64Array2I64 => {
                        let raw = self.next_tmp("cres_a");
                        let tmp = self.alloc_entry_slot("[2 x i64]", 8);
                        self.body_ir.push_str(&format!(
                            "  {raw} = call [2 x i64] @{sym}({args_str})\n\
                             store [2 x i64] {raw}, ptr {tmp}, align 8\n\
                             {dst_s} = load {}, ptr {tmp}, align {}\n",
                            abi.mem_ty, abi.align
                        ));
                    }
                }
            }
            (Some(d), NirType::Own(_)) => {
                let (p_slot, l_slot) = match self.caps.get(&d).cloned() {
                    Some(CapBinding::Own { ptr_slot, len_slot }) => (ptr_slot, len_slot),
                    _ => {
                        return Err(LlvmError::Unsupported(format!(
                            "missing own slot for call dst %v{}",
                            d.0
                        )));
                    }
                };
                match classify_own_abi(self.target) {
                    OwnAbiKind::X86Pair => {
                        let raw = self.next_tmp("cown_r");
                        let p = self.next_tmp("cown_rp");
                        let l = self.next_tmp("cown_rl");
                        self.body_ir.push_str(&format!(
                            "  {raw} = call {{ ptr, i64 }} @{sym}({args_str})\n\
                             {p} = extractvalue {{ ptr, i64 }} {raw}, 0\n\
                             {l} = extractvalue {{ ptr, i64 }} {raw}, 1\n\
                             store ptr {p}, ptr {p_slot}, align 8\n\
                             store i64 {l}, ptr {l_slot}, align 8\n"
                        ));
                    }
                    OwnAbiKind::Aarch64Array2I64 => {
                        let raw = self.next_tmp("cown_a");
                        let tmp = self.alloc_entry_slot("[2 x i64]", 8);
                        let agg = self.next_tmp("cown_agg");
                        let p = self.next_tmp("cown_rp");
                        let l = self.next_tmp("cown_rl");
                        self.body_ir.push_str(&format!(
                            "  {raw} = call [2 x i64] @{sym}({args_str})\n\
                             store [2 x i64] {raw}, ptr {tmp}, align 8\n\
                             {agg} = load {{ ptr, i64 }}, ptr {tmp}, align 8\n\
                             {p} = extractvalue {{ ptr, i64 }} {agg}, 0\n\
                             {l} = extractvalue {{ ptr, i64 }} {agg}, 1\n\
                             store ptr {p}, ptr {p_slot}, align 8\n\
                             store i64 {l}, ptr {l_slot}, align 8\n"
                        ));
                    }
                    OwnAbiKind::WasmSretByval => {
                        let (_, s_ptr) = sret_slot.unwrap();
                        let agg = self.next_tmp("cown_agg");
                        let p = self.next_tmp("cown_rp");
                        let l = self.next_tmp("cown_rl");
                        self.body_ir.push_str(&format!(
                            "  call void @{sym}({args_str})\n\
                             {agg} = load {{ ptr, i32 }}, ptr {s_ptr}, align 4\n\
                             {p} = extractvalue {{ ptr, i32 }} {agg}, 0\n\
                             {l} = extractvalue {{ ptr, i32 }} {agg}, 1\n\
                             store ptr {p}, ptr {p_slot}, align 4\n\
                             store i32 {l}, ptr {l_slot}, align 4\n"
                        ));
                    }
                }
            }
            (Some(_), other) => {
                return Err(LlvmError::Unsupported(format!(
                    "unsupported call return type `{}`",
                    other.display_name()
                )));
            }
        }
        Ok(())
    }
}

fn signed_int_min_str(st: ScalarType) -> &'static str {
    match st {
        ScalarType::I8 => "-128",
        ScalarType::I16 => "-32768",
        ScalarType::I32 => "-2147483648",
        ScalarType::I64 => "-9223372036854775808",
        ScalarType::I128 => "-170141183460469231731687303715884105728",
        _ => "0",
    }
}

fn splat_int_vec_const(elem_ty: &str, lanes: u16, val: &str) -> String {
    let items: Vec<String> = (0..lanes).map(|_| format!("{elem_ty} {val}")).collect();
    format!("<{}>", items.join(", "))
}

fn natural_loop_blocks(
    header: usize,
    latch: usize,
    preds: &[Vec<usize>],
    reachable: &[bool],
) -> BTreeSet<usize> {
    let mut body = BTreeSet::new();
    body.insert(header);
    if latch == header {
        return body;
    }
    body.insert(latch);
    let mut stack = vec![latch];
    while let Some(u) = stack.pop() {
        for &p in &preds[u] {
            if reachable[p] && body.insert(p) {
                stack.push(p);
            }
        }
    }
    body
}

fn dfs_postorder(u: usize, succs: &[Vec<usize>], visited: &mut [bool], out: &mut Vec<usize>) {
    visited[u] = true;
    for &v in &succs[u] {
        if !visited[v] {
            dfs_postorder(v, succs, visited, out);
        }
    }
    out.push(u);
}

fn function_has_i128_abs(func: &NirFunction) -> bool {
    func.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            matches!(
                inst,
                NirInst::UnaryOp {
                    dst,
                    op: NirUnaryOp::Abs,
                    ..
                } if func.value_types.get(dst.0 as usize) == Some(&NirType::Scalar(ScalarType::I128))
            )
        })
    })
}
