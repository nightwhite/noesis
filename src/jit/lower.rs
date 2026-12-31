//! Direct Single-Pass `NIR -> x86_64` Machine-Code Compiler.
//!
//! Compiles validated [`NirModule`]s directly into in-memory System V AMD64 x86_64
//! machine code with zero external compiler invocations, zero disk I/O, and
//! sub-millisecond compilation latency.

use std::collections::HashMap;

use crate::jit::abi::{
    align_up, frame_slot_size, res_layout, scalar_size, ArgLoc, EightbyteClass, FnAbi,
    ParamPassing, ResLayout, ReturnPassing, StructAbiClass,
};
use crate::jit::memory::ExecMemory;
use crate::jit::runtime;
use crate::jit::x86_64::{Assembler, Cond, Label, Reg, Scale, Xmm};
use crate::nir::{
    NirBinOp, NirConst, NirFunction, NirInst, NirModule, NirOperand, NirTerminator, NirType,
    NirUnaryOp, ValueId,
};
use crate::sys::ast::{CmpOp, ScalarType, SimdBinOp, SimdCmpOp, SimdReduceOp};

/// Compiled function metadata returned from lowering.
#[derive(Debug, Clone)]
pub struct CompiledFunction {
    pub name: String,
    pub code_offset: usize,
    pub code_size: usize,
    pub params: Vec<NirType>,
    pub ret_type: NirType,
    pub abi: FnAbi,
}

/// Output of compiling a [`NirModule`] into W^X-protected executable memory.
pub struct CompiledModule {
    pub memory: ExecMemory,
    pub functions: Vec<CompiledFunction>,
    pub fn_index: HashMap<String, usize>,
    pub dyn_trampoline_offset: usize,
}

/// Host CPU feature capabilities probed once per module compile.
#[derive(Debug, Clone, Copy)]
struct CpuFeatures {
    popcnt: bool,
    lzcnt: bool,
    bmi1: bool,
}

impl CpuFeatures {
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                popcnt: std::arch::is_x86_feature_detected!("popcnt"),
                lzcnt: std::arch::is_x86_feature_detected!("lzcnt"),
                bmi1: std::arch::is_x86_feature_detected!("bmi1"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                popcnt: false,
                lzcnt: false,
                bmi1: false,
            }
        }
    }
}

/// Portable raw x86_64 machine-code output without OS `mmap` allocation.
///
/// Used by the zero-LLVM multi-arch emitter to package x86_64 native code directly into
/// macOS Mach-O `.dylib`, Windows PE32+ `.dll`/`.exe`, or Linux ELF64 `.so` binaries on
/// any host OS/CPU without LLVM, clang, or external linkers.
#[derive(Debug, Clone)]
pub struct RawX64Module {
    pub code: Vec<u8>,
    pub rodata: Vec<u8>,
    pub functions: Vec<(String, usize, usize)>,
}

/// Compiles a validated [`NirModule`] directly to raw x86_64 machine code bytes on any host.
pub fn compile_nir_to_raw_x86_64(module: &NirModule) -> Result<RawX64Module, String> {
    module.validate()?;
    let cpu = CpuFeatures::detect();
    let est_bytes = (module.total_insts().saturating_mul(36) + 256).max(512);
    let mut asm = Assembler::with_capacity(est_bytes);

    let mut rodata: Vec<u8> = Vec::new();
    let mut cell_rodata_offs: HashMap<u16, usize> = HashMap::with_capacity(module.cells.len());
    for cell in &module.cells {
        while (rodata.len() & 63) != 0 {
            rodata.push(0);
        }
        cell_rodata_offs.insert(cell.id, rodata.len());
        rodata.extend_from_slice(&cell.weights);
    }

    let mut fn_abis: Vec<FnAbi> = Vec::with_capacity(module.functions.len());
    let mut fn_labels: Vec<Label> = Vec::with_capacity(module.functions.len());
    let mut fn_map: HashMap<String, usize> = HashMap::with_capacity(module.functions.len());
    for (idx, func) in module.functions.iter().enumerate() {
        let abi = FnAbi::compute(module, func)?;
        fn_abis.push(abi);
        fn_labels.push(asm.create_label());
        fn_map.insert(func.name.clone(), idx);
    }

    let mut functions = Vec::with_capacity(module.functions.len());
    for (idx, func) in module.functions.iter().enumerate() {
        asm.align_code(16);
        let start_off = asm.pos();
        asm.bind_label(fn_labels[idx]);
        let mut lowerer = FnLowering::new(
            module,
            func,
            &fn_abis[idx],
            &fn_abis,
            &fn_labels,
            &fn_map,
            &cell_rodata_offs,
            cpu,
            &mut asm,
        )?;
        lowerer.emit_function()?;
        let end_off = asm.pos();
        functions.push((func.name.clone(), start_off, end_off - start_off));
    }

    let (code, _rodata_relocs) = asm.finish()?;
    Ok(RawX64Module {
        code,
        rodata,
        functions,
    })
}

/// Compiles a validated [`NirModule`] directly to W^X-safe x86_64 machine code.
pub fn compile_nir_module(module: &NirModule) -> Result<CompiledModule, String> {
    module.validate()?;
    let cpu = CpuFeatures::detect();

    // Estimate code capacity to avoid Vec reallocations during single-pass emission.
    let est_bytes = (module.total_insts().saturating_mul(36) + 256).max(512);
    let mut asm = Assembler::with_capacity(est_bytes);

    // Emit 64-byte aligned `@Q8` ReflexCell weight tables into `.rodata`.
    let mut rodata: Vec<u8> = Vec::new();
    let mut cell_rodata_offs: HashMap<u16, usize> = HashMap::with_capacity(module.cells.len());
    for cell in &module.cells {
        while (rodata.len() & 63) != 0 {
            rodata.push(0);
        }
        cell_rodata_offs.insert(cell.id, rodata.len());
        rodata.extend_from_slice(&cell.weights);
    }

    // Precompute System V AMD64 ABI & entry labels for every function so internal calls
    // (including forward & recursive calls) can target direct relative `call rel32`.
    let mut fn_abis: Vec<FnAbi> = Vec::with_capacity(module.functions.len());
    let mut fn_labels: Vec<Label> = Vec::with_capacity(module.functions.len());
    let mut fn_map: HashMap<String, usize> = HashMap::with_capacity(module.functions.len());
    for (idx, func) in module.functions.iter().enumerate() {
        let abi = FnAbi::compute(module, func)?;
        fn_abis.push(abi);
        fn_labels.push(asm.create_label());
        fn_map.insert(func.name.clone(), idx);
    }

    // Emit universal System V AMD64 dynamic-call trampoline first.
    let dyn_trampoline_offset = asm.pos();
    emit_dynamic_call_trampoline(&mut asm);

    // Compile every function in a single pass.
    let mut fn_code_ranges: Vec<(usize, usize)> = Vec::with_capacity(module.functions.len());
    for (idx, func) in module.functions.iter().enumerate() {
        asm.align_code(16);
        let start_off = asm.pos();
        asm.bind_label(fn_labels[idx]);
        let mut lowerer = FnLowering::new(
            module,
            func,
            &fn_abis[idx],
            &fn_abis,
            &fn_labels,
            &fn_map,
            &cell_rodata_offs,
            cpu,
            &mut asm,
        )?;
        lowerer.emit_function()?;
        let end_off = asm.pos();
        fn_code_ranges.push((start_off, end_off - start_off));
    }

    let (code, rodata_relocs) = asm.finish()?;
    let memory = ExecMemory::allocate(&code, &rodata, &rodata_relocs)?;

    let mut functions = Vec::with_capacity(module.functions.len());
    for (idx, func) in module.functions.iter().enumerate() {
        let (code_offset, code_size) = fn_code_ranges[idx];
        functions.push(CompiledFunction {
            name: func.name.clone(),
            code_offset,
            code_size,
            params: func.params.iter().map(|p| p.ty.clone()).collect(),
            ret_type: func.ret_type.clone(),
            abi: fn_abis[idx].clone(),
        });
    }

    Ok(CompiledModule {
        memory,
        functions,
        fn_index: fn_map,
        dyn_trampoline_offset,
    })
}

/// Emits the universal System V AMD64 dynamic-call trampoline with C signature:
/// ```c
/// void trampoline(
///     const void *fn_ptr,      // RDI
///     const uint64_t *gp_args, // RSI (6 elements)
///     const uint64_t *xmm_args,// RDX (8 elements)
///     const uint64_t *stk_args,// RCX (stk_count elements)
///     size_t stk_count,        // R8
///     DynRetRegs *ret_out      // R9  ({ rax, rdx, xmm0, xmm1 })
/// );
/// ```
fn emit_dynamic_call_trampoline(asm: &mut Assembler) {
    // Prologue: maintain strict 16-byte stack alignment.
    asm.push(Reg::Rbp);
    asm.mov_rr(Reg::Rbp, Reg::Rsp);
    asm.push(Reg::Rbx);
    asm.push(Reg::R12);
    // RSP == RBP - 16 (16-byte aligned).

    asm.mov_rr(Reg::Rbx, Reg::Rdi); // fn_ptr
    asm.mov_rr(Reg::R12, Reg::R9); // ret_out

    // Allocate 16-byte aligned stack space for overflow arguments.
    let copy_done = asm.create_label();
    let copy_loop = asm.create_label();
    asm.test64(Reg::R8, Reg::R8);
    asm.jcc(Cond::E, copy_done);

    asm.mov_rr(Reg::Rax, Reg::R8);
    asm.add64_imm(Reg::Rax, 1);
    asm.and64_imm(Reg::Rax, -2); // round count up to even for 16-byte stack alignment
    asm.shl64_imm(Reg::Rax, 3); // bytes = even_count * 8
    asm.sub64(Reg::Rsp, Reg::Rax);

    // Copy `R8` qwords from `[RCX + R10*8]` to `[RSP + R10*8]`.
    asm.xor32(Reg::R10, Reg::R10);
    asm.bind_label(copy_loop);
    asm.load64_idx(Reg::R11, Reg::Rcx, Reg::R10, Scale::S8, 0);
    asm.store64_idx(Reg::Rsp, Reg::R10, Scale::S8, 0, Reg::R11);
    asm.add64_imm(Reg::R10, 1);
    asm.cmp64(Reg::R10, Reg::R8);
    asm.jcc(Cond::B, copy_loop);

    asm.bind_label(copy_done);

    // Load XMM0..XMM7 from `[RDX + i*8]`.
    for (i, &xmm) in Xmm::SYSV_ARGS.iter().enumerate() {
        asm.movsd_load(xmm, Reg::Rdx, (i * 8) as i32);
    }

    // Load RDI, RDX, RCX, R8, R9, and finally RSI from `[RSI + i*8]`.
    asm.load64(Reg::Rdi, Reg::Rsi, 0);
    asm.load64(Reg::Rdx, Reg::Rsi, 16);
    asm.load64(Reg::Rcx, Reg::Rsi, 24);
    asm.load64(Reg::R8, Reg::Rsi, 32);
    asm.load64(Reg::R9, Reg::Rsi, 40);
    asm.load64(Reg::Rsi, Reg::Rsi, 8);

    // Invoke target function!
    asm.call_reg(Reg::Rbx);

    // Capture return registers into `ret_out`.
    asm.store64(Reg::R12, 0, Reg::Rax);
    asm.store64(Reg::R12, 8, Reg::Rdx);
    asm.movsd_store(Reg::R12, 16, Xmm::Xmm0);
    asm.movsd_store(Reg::R12, 24, Xmm::Xmm1);

    // Restore RSP past dynamically-allocated stack args and return.
    asm.lea(Reg::Rsp, Reg::Rbp, -16);
    asm.pop(Reg::R12);
    asm.pop(Reg::Rbx);
    asm.pop(Reg::Rbp);
    asm.ret();
}

// ============================================================================
// Per-Function Single-Pass NIR -> x86_64 Compiler
// ============================================================================

struct FnLowering<'a> {
    module: &'a NirModule,
    func: &'a NirFunction,
    abi: &'a FnAbi,
    all_abis: &'a [FnAbi],
    all_fn_labels: &'a [Label],
    fn_map: &'a HashMap<String, usize>,
    cell_rodata_offs: &'a HashMap<u16, usize>,
    cpu: CpuFeatures,
    asm: &'a mut Assembler,

    /// Negative `RBP` displacement for every `ValueId`.
    val_disp: Vec<i32>,
    /// Negative `RBP` displacement for every `SlotId`.
    slot_disp: Vec<i32>,
    /// Optional hidden `sret` pointer stack displacement (`abi.has_sret`).
    sret_disp: Option<i32>,
    /// Overflow-tracking boolean stack displacement for `usize` values defined by
    /// `add base K` (`K >= 1`) or copies thereof, matching `src/sys/codegen.rs`.
    noovf_disp: HashMap<ValueId, i32>,
    /// All `ValueId`s of type `NirType::Own(_)` so OOM/guard cleanup can free live owners.
    own_values: Vec<ValueId>,
    /// Scratch stack slot for discarded `sret` calls (if any).
    discard_sret_disp: Option<i32>,
    /// Total 16-byte aligned stack frame size.
    frame_size: usize,

    /// Basic block labels indexed by `BlockId.0`.
    bb_labels: Vec<Label>,
    /// Shared early-exit default-return label (for guards, `MulChecked`, OOM).
    default_ret_label: Label,
}

impl<'a> FnLowering<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        module: &'a NirModule,
        func: &'a NirFunction,
        abi: &'a FnAbi,
        all_abis: &'a [FnAbi],
        all_fn_labels: &'a [Label],
        fn_map: &'a HashMap<String, usize>,
        cell_rodata_offs: &'a HashMap<u16, usize>,
        cpu: CpuFeatures,
        asm: &'a mut Assembler,
    ) -> Result<Self, String> {
        let mut frame_used: usize = 0;
        let alloc_frame = |used: &mut usize, sz: usize, align: usize| -> i32 {
            let new_used = align_up(*used + sz, align);
            *used = new_used;
            -(new_used as i32)
        };

        let sret_disp = if abi.has_sret {
            Some(alloc_frame(&mut frame_used, 8, 8))
        } else {
            None
        };

        let mut val_disp = Vec::with_capacity(func.value_types.len());
        let mut own_values = Vec::new();
        for (i, ty) in func.value_types.iter().enumerate() {
            let (sz, align) = frame_slot_size(module, ty)?;
            val_disp.push(alloc_frame(&mut frame_used, sz, align));
            if matches!(ty, NirType::Own(_)) {
                own_values.push(ValueId(i as u32));
            }
        }

        let mut slot_disp = Vec::with_capacity(func.slots.len());
        for slot in &func.slots {
            let (sz, align) = frame_slot_size(module, &slot.ty)?;
            slot_disp.push(alloc_frame(&mut frame_used, sz, align));
        }

        // Pre-scan for `usize` constant additions (`add base K`, `K >= 1`) to track wraparound
        // overflow flags on `GuardLe` and `Cmp`, matching `src/sys/codegen.rs` memory safety.
        let mut noovf_disp: HashMap<ValueId, i32> = HashMap::new();
        let mut max_discard_sret = 0usize;
        for block in &func.blocks {
            for inst in &block.insts {
                match inst {
                    NirInst::BinOp {
                        dst,
                        op: NirBinOp::Add,
                        lhs,
                        rhs,
                    } if func.value_types[dst.0 as usize] == NirType::Scalar(ScalarType::Usize) => {
                        let is_pos_const = matches!(
                            (lhs, rhs),
                            (_, NirOperand::Const(NirConst::Usize(k)))
                                | (NirOperand::Const(NirConst::Usize(k)), _)
                                if *k >= 1
                        );
                        if is_pos_const {
                            noovf_disp
                                .entry(*dst)
                                .or_insert_with(|| alloc_frame(&mut frame_used, 8, 8));
                        }
                    }
                    NirInst::Call {
                        dst: None, callee, ..
                    } => {
                        if let Some(&ci) = fn_map.get(callee) {
                            if let ReturnPassing::ResSret(layout) = all_abis[ci].ret {
                                max_discard_sret = max_discard_sret.max(align_up(layout.size, 8));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Propagate `noovf` through `Copy` chains to a fixed point (order-independent across CFG).
        loop {
            let mut added = false;
            for block in &func.blocks {
                for inst in &block.insts {
                    if let NirInst::Copy {
                        dst,
                        src: NirOperand::Value(sr),
                    } = inst
                    {
                        if noovf_disp.contains_key(sr) && !noovf_disp.contains_key(dst) {
                            noovf_disp.insert(*dst, alloc_frame(&mut frame_used, 8, 8));
                            added = true;
                        }
                    }
                }
            }
            if !added {
                break;
            }
        }

        let discard_sret_disp = if max_discard_sret > 0 {
            Some(alloc_frame(&mut frame_used, max_discard_sret, 16))
        } else {
            None
        };

        let frame_size = align_up(frame_used, 16);
        if i32::try_from(frame_size).is_err() {
            return Err(format!(
                "stack frame size {frame_size} exceeds i32::MAX in `{}`",
                func.name
            ));
        }
        let bb_labels: Vec<Label> = (0..func.blocks.len()).map(|_| asm.create_label()).collect();
        let default_ret_label = asm.create_label();

        Ok(Self {
            module,
            func,
            abi,
            all_abis,
            all_fn_labels,
            fn_map,
            cell_rodata_offs,
            cpu,
            asm,
            val_disp,
            slot_disp,
            sret_disp,
            noovf_disp,
            own_values,
            discard_sret_disp,
            frame_size,
            bb_labels,
            default_ret_label,
        })
    }

    fn emit_function(&mut self) -> Result<(), String> {
        // 1. Prologue
        self.asm.push(Reg::Rbp);
        self.asm.mov_rr(Reg::Rbp, Reg::Rsp);
        if self.frame_size > 0 {
            let sz = i32::try_from(self.frame_size)
                .map_err(|_| format!("stack frame too large in `{}`", self.func.name))?;
            self.asm.sub64_imm(Reg::Rsp, sz);
        }

        // Save hidden sret pointer (passed in RDI).
        if let Some(sret_d) = self.sret_disp {
            self.asm.store64(Reg::Rbp, sret_d, Reg::Rdi);
        }

        // Zero-initialize `ptr` field of all local `own<T>` slots so OOM cleanup is always safe.
        if !self.own_values.is_empty() {
            self.asm.xor32(Reg::Rax, Reg::Rax);
            for i in 0..self.own_values.len() {
                let d = self.val_disp[self.own_values[i].0 as usize];
                self.asm.store64(Reg::Rbp, d, Reg::Rax);
            }
        }

        // Spill all incoming System V AMD64 parameters into their frame slots.
        self.emit_param_spills();

        // 2. Emit every CFG basic block in linear order.
        let n_blocks = self.func.blocks.len();
        for bb_idx in 0..n_blocks {
            self.asm.bind_label(self.bb_labels[bb_idx]);
            let block = &self.func.blocks[bb_idx];
            for inst in &block.insts {
                self.emit_inst(inst)?;
            }
            let next_bb = (bb_idx + 1 < n_blocks).then_some((bb_idx + 1) as u32);
            self.emit_terminator(&block.terminator, next_bb)?;
        }

        // 3. Emit shared default-return / OOM / guard-failure epilogue.
        self.emit_default_return();

        Ok(())
    }

    fn emit_param_spills(&mut self) {
        for (p_idx, param) in self.func.params.iter().enumerate() {
            let dst_d = self.val_disp[param.value.0 as usize];
            match &self.abi.params[p_idx] {
                ParamPassing::Scalar { ty, loc } => {
                    self.spill_scalar_arg(*ty, *loc, dst_d);
                }
                ParamPassing::Int128 { lo, hi } => {
                    self.spill_arg_qword(*lo, dst_d);
                    self.spill_arg_qword(*hi, dst_d + 8);
                }
                ParamPassing::SlicePair { ptr, len } => {
                    self.spill_arg_qword(*ptr, dst_d);
                    self.spill_arg_qword(*len, dst_d + 8);
                    if param.ty == NirType::Arena {
                        self.asm.xor32(Reg::Rax, Reg::Rax);
                        self.asm.store64(Reg::Rbp, dst_d + 16, Reg::Rax);
                    }
                }
                ParamPassing::OwnPair { ptr, len } => {
                    self.spill_arg_qword(*ptr, dst_d);
                    self.spill_arg_qword(*len, dst_d + 8);
                }
                ParamPassing::SoaCols { col_ptrs, len } => {
                    for (ci, &col_loc) in col_ptrs.iter().enumerate() {
                        self.spill_arg_qword(col_loc, dst_d + (ci * 8) as i32);
                    }
                    self.spill_arg_qword(*len, dst_d + (col_ptrs.len() * 8) as i32);
                }
                ParamPassing::ResRegs { locs, .. } => {
                    for (eb_idx, &(cls, loc)) in locs.iter().enumerate() {
                        let off = dst_d + (eb_idx * 8) as i32;
                        match (cls, loc) {
                            (EightbyteClass::Integer, ArgLoc::GpReg(g)) => {
                                self.asm.store64(Reg::Rbp, off, Reg::SYSV_ARGS[g as usize]);
                            }
                            (EightbyteClass::Sse, ArgLoc::XmmReg(x)) => {
                                self.asm
                                    .movsd_store(Reg::Rbp, off, Xmm::SYSV_ARGS[x as usize]);
                            }
                            _ => self.spill_arg_qword(loc, off),
                        }
                    }
                }
                ParamPassing::ResStack { layout, stack_off } => {
                    let qwords = align_up(layout.size, 8) / 8;
                    for q in 0..qwords {
                        let src_off = 16 + (*stack_off + q * 8) as i32;
                        self.asm.load64(Reg::Rax, Reg::Rbp, src_off);
                        self.asm.store64(Reg::Rbp, dst_d + (q * 8) as i32, Reg::Rax);
                    }
                }
            }
        }
    }

    fn spill_arg_qword(&mut self, loc: ArgLoc, dst_disp: i32) {
        match loc {
            ArgLoc::GpReg(g) => {
                self.asm
                    .store64(Reg::Rbp, dst_disp, Reg::SYSV_ARGS[g as usize]);
            }
            ArgLoc::XmmReg(x) => {
                self.asm
                    .movsd_store(Reg::Rbp, dst_disp, Xmm::SYSV_ARGS[x as usize]);
            }
            ArgLoc::Stack(stk_off) => {
                self.asm.load64(Reg::Rax, Reg::Rbp, 16 + stk_off as i32);
                self.asm.store64(Reg::Rbp, dst_disp, Reg::Rax);
            }
        }
    }

    fn spill_scalar_arg(&mut self, ty: ScalarType, loc: ArgLoc, dst_disp: i32) {
        match ty {
            ScalarType::F32 => match loc {
                ArgLoc::XmmReg(x) => {
                    self.asm
                        .movss_store(Reg::Rbp, dst_disp, Xmm::SYSV_ARGS[x as usize]);
                }
                ArgLoc::Stack(stk_off) => {
                    self.asm.load32_zx(Reg::Rax, Reg::Rbp, 16 + stk_off as i32);
                    self.asm.store64(Reg::Rbp, dst_disp, Reg::Rax);
                }
                ArgLoc::GpReg(g) => {
                    self.asm
                        .store64(Reg::Rbp, dst_disp, Reg::SYSV_ARGS[g as usize]);
                }
            },
            ScalarType::F64 => self.spill_arg_qword(loc, dst_disp),
            _ => {
                match loc {
                    ArgLoc::GpReg(g) => {
                        self.asm.mov_rr(Reg::Rax, Reg::SYSV_ARGS[g as usize]);
                    }
                    ArgLoc::Stack(stk_off) => {
                        self.asm.load64(Reg::Rax, Reg::Rbp, 16 + stk_off as i32);
                    }
                    ArgLoc::XmmReg(x) => {
                        self.asm.movq_r64_xmm(Reg::Rax, Xmm::SYSV_ARGS[x as usize]);
                    }
                }
                // Canonicalize incoming integer parameter (System V leaves upper bytes undefined).
                self.canonicalize_gp(Reg::Rax, ty);
                self.asm.store64(Reg::Rbp, dst_disp, Reg::Rax);
            }
        }
    }

    fn emit_epilogue_ret(&mut self) {
        self.asm.mov_rr(Reg::Rsp, Reg::Rbp);
        self.asm.pop(Reg::Rbp);
        self.asm.ret();
    }

    fn emit_default_return(&mut self) {
        self.asm.bind_label(self.default_ret_label);
        // Free any live `own<T>` heap allocations on early guard / OOM failure.
        for i in 0..self.own_values.len() {
            let d = self.val_disp[self.own_values[i].0 as usize];
            self.asm.load64(Reg::Rdi, Reg::Rbp, d);
            let skip = self.asm.create_label();
            self.asm.test64(Reg::Rdi, Reg::Rdi);
            self.asm.jcc(Cond::E, skip);
            self.emit_call_rust_helper(runtime::jit_own_free as *const () as usize);
            self.asm.xor32(Reg::Rax, Reg::Rax);
            self.asm.store64(Reg::Rbp, d, Reg::Rax);
            self.asm.bind_label(skip);
        }

        match self.abi.ret {
            ReturnPassing::Void => {}
            ReturnPassing::GpScalar(_) => {
                self.asm.xor32(Reg::Rax, Reg::Rax);
            }
            ReturnPassing::SseScalar(_) => {
                self.asm.xorpd(Xmm::Xmm0, Xmm::Xmm0);
            }
            ReturnPassing::Int128 | ReturnPassing::OwnPair => {
                self.asm.xor32(Reg::Rax, Reg::Rax);
                self.asm.xor32(Reg::Rdx, Reg::Rdx);
            }
            ReturnPassing::ResRegs(_) => {
                self.asm.xor32(Reg::Rax, Reg::Rax);
                self.asm.xor32(Reg::Rdx, Reg::Rdx);
                self.asm.xorpd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.xorpd(Xmm::Xmm1, Xmm::Xmm1);
            }
            ReturnPassing::ResSret(layout) => {
                let sret_d = self.sret_disp.expect("sret slot must exist");
                self.asm.load64(Reg::Rax, Reg::Rbp, sret_d);
                self.asm.xor32(Reg::Rcx, Reg::Rcx);
                let qwords = align_up(layout.size, 8) / 8;
                for q in 0..qwords {
                    self.asm.store64(Reg::Rax, (q * 8) as i32, Reg::Rcx);
                }
            }
        }
        self.emit_epilogue_ret();
    }

    // ------------------------------------------------------------------------
    // Helpers: Types, Canonicalization, Operand Loading & Rust Helper Calls
    // ------------------------------------------------------------------------

    fn operand_ty(&self, op: NirOperand) -> NirType {
        match op {
            NirOperand::Value(v) => self.func.value_types[v.0 as usize].clone(),
            NirOperand::Const(c) => c.ty(),
        }
    }

    fn operand_scalar_ty(&self, op: NirOperand) -> Result<ScalarType, String> {
        match self.operand_ty(op) {
            NirType::Scalar(s) => Ok(s),
            other => Err(format!(
                "expected scalar operand in `{}`, got `{}`",
                self.func.name,
                other.display_name()
            )),
        }
    }

    /// Canonicalizes a 64-bit GP register according to `ty`:
    /// - Signed sub-64-bit (`i8/i16/i32`): sign-extended to 64-bit
    /// - Unsigned sub-64-bit (`u8/u16/u32/f16/bf16`): zero-extended to 64-bit
    /// - `bool`: masked to `0` or `1`
    /// - `i64/u64/usize`: unchanged
    fn canonicalize_gp(&mut self, reg: Reg, ty: ScalarType) {
        match ty {
            ScalarType::I8 => self.asm.movsx64_r8(reg, reg),
            ScalarType::I16 => self.asm.movsx64_r16(reg, reg),
            ScalarType::I32 => self.asm.movsxd(reg, reg),
            ScalarType::U8 => self.asm.movzx64_r8(reg, reg),
            ScalarType::Bool => self.asm.and64_imm(reg, 1),
            ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => self.asm.movzx64_r16(reg, reg),
            ScalarType::U32 => self.asm.mov32_rr(reg, reg),
            ScalarType::I64 | ScalarType::U64 | ScalarType::Usize => {}
            _ => {}
        }
    }

    /// Loads any scalar `<= 64-bit` integer/bool/soft-float operand into `dst` (canonicalized).
    fn load_gp_operand(&mut self, dst: Reg, op: NirOperand) -> Result<(), String> {
        match op {
            NirOperand::Value(v) => {
                let d = self.val_disp[v.0 as usize];
                self.asm.load64(dst, Reg::Rbp, d);
            }
            NirOperand::Const(c) => {
                let raw: u64 = match c {
                    NirConst::I8(v) => i64::from(v) as u64,
                    NirConst::I16(v) => i64::from(v) as u64,
                    NirConst::I32(v) => i64::from(v) as u64,
                    NirConst::I64(v) => v as u64,
                    NirConst::U8(v) => u64::from(v),
                    NirConst::U16(v) => u64::from(v),
                    NirConst::U32(v) => u64::from(v),
                    NirConst::U64(v) | NirConst::Usize(v) => v,
                    NirConst::F16(b) | NirConst::BF16(b) => u64::from(b),
                    NirConst::Bool(b) => u64::from(b),
                    NirConst::F32(f) => u64::from(f.to_bits()),
                    NirConst::F64(f) => f.to_bits(),
                    NirConst::I128(_) | NirConst::U128(_) => {
                        return Err(format!(
                            "128-bit constant loaded via 64-bit helper in `{}`",
                            self.func.name
                        ));
                    }
                };
                self.asm.mov_ri64(dst, raw);
            }
        }
        Ok(())
    }

    /// Loads a 128-bit integer operand into `(lo_reg, hi_reg)`.
    fn load_128_operand(&mut self, lo: Reg, hi: Reg, op: NirOperand) -> Result<(), String> {
        match op {
            NirOperand::Value(v) => {
                let d = self.val_disp[v.0 as usize];
                self.asm.load64(lo, Reg::Rbp, d);
                self.asm.load64(hi, Reg::Rbp, d + 8);
            }
            NirOperand::Const(c) => {
                let bits: u128 = match c {
                    NirConst::I128(v) => v as u128,
                    NirConst::U128(v) => v,
                    other => {
                        return Err(format!(
                            "non-128-bit constant `{}` used as 128-bit operand in `{}`",
                            other.format_short(),
                            self.func.name
                        ));
                    }
                };
                self.asm.mov_ri64(lo, bits as u64);
                self.asm.mov_ri64(hi, (bits >> 64) as u64);
            }
        }
        Ok(())
    }

    /// Loads an `f32` operand into `dst`. Clobbers `scratch_gp` only for constants.
    fn load_f32_operand(
        &mut self,
        dst: Xmm,
        op: NirOperand,
        scratch_gp: Reg,
    ) -> Result<(), String> {
        match op {
            NirOperand::Value(v) => {
                let d = self.val_disp[v.0 as usize];
                self.asm.movss_load(dst, Reg::Rbp, d);
            }
            NirOperand::Const(NirConst::F32(f)) => {
                if f.to_bits() == 0 {
                    self.asm.xorps(dst, dst);
                } else {
                    self.asm.mov_ri32(scratch_gp, f.to_bits());
                    self.asm.movd_xmm_r32(dst, scratch_gp);
                }
            }
            NirOperand::Const(other) => {
                return Err(format!(
                    "expected f32 constant, got `{}` in `{}`",
                    other.format_short(),
                    self.func.name
                ));
            }
        }
        Ok(())
    }

    /// Loads an `f64` operand into `dst`. Clobbers `scratch_gp` only for constants.
    fn load_f64_operand(
        &mut self,
        dst: Xmm,
        op: NirOperand,
        scratch_gp: Reg,
    ) -> Result<(), String> {
        match op {
            NirOperand::Value(v) => {
                let d = self.val_disp[v.0 as usize];
                self.asm.movsd_load(dst, Reg::Rbp, d);
            }
            NirOperand::Const(NirConst::F64(f)) => {
                if f.to_bits() == 0 {
                    self.asm.xorpd(dst, dst);
                } else {
                    self.asm.mov_ri64(scratch_gp, f.to_bits());
                    self.asm.movq_xmm_r64(dst, scratch_gp);
                }
            }
            NirOperand::Const(other) => {
                return Err(format!(
                    "expected f64 constant, got `{}` in `{}`",
                    other.format_short(),
                    self.func.name
                ));
            }
        }
        Ok(())
    }

    /// Calls a Rust `extern "C"` helper function at absolute address `fn_addr`.
    /// Note: caller's `RSP` is already 16-byte aligned; clobbers `R11` and caller-saved regs.
    fn emit_call_rust_helper(&mut self, fn_addr: usize) {
        self.asm.mov_ri64(Reg::R11, fn_addr as u64);
        self.asm.call_reg(Reg::R11);
    }

    /// Converts soft-float (`f16` or `bf16`) bits in `RDI` to `f32` in `XMM0`.
    fn emit_soft_float_to_f32(&mut self, ty: ScalarType) {
        let f = match ty {
            ScalarType::F16 => runtime::jit_f16_to_f32 as *const () as usize,
            ScalarType::BF16 => runtime::jit_bf16_to_f32 as *const () as usize,
            _ => unreachable!(),
        };
        self.emit_call_rust_helper(f);
    }

    /// Converts `f32` in `XMM0` to soft-float (`f16` or `bf16`) bits in `RAX`.
    fn emit_f32_to_soft_float(&mut self, ty: ScalarType) {
        let f = match ty {
            ScalarType::F16 => runtime::jit_f32_to_f16 as *const () as usize,
            ScalarType::BF16 => runtime::jit_f32_to_bf16 as *const () as usize,
            _ => unreachable!(),
        };
        self.emit_call_rust_helper(f);
        self.asm.movzx64_r16(Reg::Rax, Reg::Rax);
    }

    /// Copies `n_bytes` (multiple of 8) from `[RBP + src_disp]` to `[RBP + dst_disp]`.
    fn copy_frame_bytes(&mut self, dst_disp: i32, src_disp: i32, n_bytes: usize) {
        let qwords = align_up(n_bytes, 8) / 8;
        for q in 0..qwords {
            let off = (q * 8) as i32;
            self.asm.load64(Reg::Rax, Reg::Rbp, src_disp + off);
            self.asm.store64(Reg::Rbp, dst_disp + off, Reg::Rax);
        }
    }

    /// Copies a typed operand into a frame slot `[RBP + dst_disp]`.
    fn store_operand_to_frame(
        &mut self,
        dst_disp: i32,
        ty: &NirType,
        op: NirOperand,
    ) -> Result<(), String> {
        match op {
            NirOperand::Value(v) => {
                let src_disp = self.val_disp[v.0 as usize];
                let (sz, _) = frame_slot_size(self.module, ty)?;
                self.copy_frame_bytes(dst_disp, src_disp, sz);
            }
            NirOperand::Const(_) => match ty {
                NirType::Scalar(ScalarType::I128 | ScalarType::U128) => {
                    self.load_128_operand(Reg::Rax, Reg::Rdx, op)?;
                    self.asm.store64(Reg::Rbp, dst_disp, Reg::Rax);
                    self.asm.store64(Reg::Rbp, dst_disp + 8, Reg::Rdx);
                }
                NirType::Scalar(ScalarType::F32) => {
                    self.load_f32_operand(Xmm::Xmm0, op, Reg::Rax)?;
                    self.asm.movss_store(Reg::Rbp, dst_disp, Xmm::Xmm0);
                }
                NirType::Scalar(ScalarType::F64) => {
                    self.load_f64_operand(Xmm::Xmm0, op, Reg::Rax)?;
                    self.asm.movsd_store(Reg::Rbp, dst_disp, Xmm::Xmm0);
                }
                NirType::Scalar(_) => {
                    self.load_gp_operand(Reg::Rax, op)?;
                    self.asm.store64(Reg::Rbp, dst_disp, Reg::Rax);
                }
                other => {
                    return Err(format!(
                        "cannot store constant into non-scalar type `{}`",
                        other.display_name()
                    ));
                }
            },
        }
        Ok(())
    }

    /// Stores a value of exact C width `ty` from `RAX` / `RAX:RDX` / `XMM0` to `[base + disp]`.
    fn store_exact_scalar_field(&mut self, base: Reg, disp: i32, ty: ScalarType) {
        match ty {
            ScalarType::I8 | ScalarType::U8 | ScalarType::Bool => {
                self.asm.store8(base, disp, Reg::Rax);
            }
            ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => {
                self.asm.store16(base, disp, Reg::Rax);
            }
            ScalarType::I32 | ScalarType::U32 => {
                self.asm.store32(base, disp, Reg::Rax);
            }
            ScalarType::I64 | ScalarType::U64 | ScalarType::Usize => {
                self.asm.store64(base, disp, Reg::Rax);
            }
            ScalarType::F32 => {
                self.asm.movss_store(base, disp, Xmm::Xmm0);
            }
            ScalarType::F64 => {
                self.asm.movsd_store(base, disp, Xmm::Xmm0);
            }
            ScalarType::I128 | ScalarType::U128 => {
                self.asm.store64(base, disp, Reg::Rax);
                self.asm.store64(base, disp + 8, Reg::Rdx);
            }
        }
    }

    /// Loads a value of exact C width `ty` from `[base + disp]` into canonical `RAX` / `RAX:RDX` / `XMM0`.
    fn load_exact_scalar_field(&mut self, base: Reg, disp: i32, ty: ScalarType) {
        match ty {
            ScalarType::I8 => self.asm.load8_sx(Reg::Rax, base, disp),
            ScalarType::U8 | ScalarType::Bool => self.asm.load8_zx(Reg::Rax, base, disp),
            ScalarType::I16 => self.asm.load16_sx(Reg::Rax, base, disp),
            ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => {
                self.asm.load16_zx(Reg::Rax, base, disp)
            }
            ScalarType::I32 => self.asm.load32_sx(Reg::Rax, base, disp),
            ScalarType::U32 => self.asm.load32_zx(Reg::Rax, base, disp),
            ScalarType::I64 | ScalarType::U64 | ScalarType::Usize => {
                self.asm.load64(Reg::Rax, base, disp)
            }
            ScalarType::F32 => self.asm.movss_load(Xmm::Xmm0, base, disp),
            ScalarType::F64 => self.asm.movsd_load(Xmm::Xmm0, base, disp),
            ScalarType::I128 | ScalarType::U128 => {
                self.asm.load64(Reg::Rax, base, disp);
                self.asm.load64(Reg::Rdx, base, disp + 8);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Instruction Emission
    // ------------------------------------------------------------------------

    fn emit_inst(&mut self, inst: &NirInst) -> Result<(), String> {
        match inst {
            NirInst::Requires(_) | NirInst::Ensures(_) => {}
            NirInst::Copy { dst, src } => {
                let ty = self.func.value_types[dst.0 as usize].clone();
                let dst_d = self.val_disp[dst.0 as usize];
                self.store_operand_to_frame(dst_d, &ty, *src)?;
                if let (Some(&dst_noovf), NirOperand::Value(sr)) = (self.noovf_disp.get(dst), src) {
                    if let Some(&src_noovf) = self.noovf_disp.get(sr) {
                        self.asm.load64(Reg::Rax, Reg::Rbp, src_noovf);
                        self.asm.store64(Reg::Rbp, dst_noovf, Reg::Rax);
                    }
                }
            }
            NirInst::SlotLoad { dst, slot } => {
                let ty = self.func.value_types[dst.0 as usize].clone();
                let (sz, _) = frame_slot_size(self.module, &ty)?;
                let dst_d = self.val_disp[dst.0 as usize];
                let slot_d = self.slot_disp[slot.0 as usize];
                self.copy_frame_bytes(dst_d, slot_d, sz);
            }
            NirInst::SlotStore { slot, value } => {
                let ty = self.func.slots[slot.0 as usize].ty.clone();
                let slot_d = self.slot_disp[slot.0 as usize];
                self.store_operand_to_frame(slot_d, &ty, *value)?;
            }
            NirInst::Len { dst, src } => {
                let src_d = self.val_disp[src.0 as usize];
                let dst_d = self.val_disp[dst.0 as usize];
                let len_off = match &self.func.value_types[src.0 as usize] {
                    NirType::RoSlice(_)
                    | NirType::MutSlice(_)
                    | NirType::Own(_)
                    | NirType::Arena => 8i32,
                    NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
                        let schema = self
                            .module
                            .schema(sname)
                            .ok_or_else(|| format!("undefined schema `{sname}`"))?;
                        (schema.fields.len() * 8) as i32
                    }
                    other => {
                        return Err(format!(
                            "`len` on non-sized type `{}` in `{}`",
                            other.display_name(),
                            self.func.name
                        ));
                    }
                };
                self.asm.load64(Reg::Rax, Reg::Rbp, src_d + len_off);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            NirInst::MulChecked { dst, lhs, rhs } => {
                self.load_gp_operand(Reg::Rax, *lhs)?;
                self.load_gp_operand(Reg::Rcx, *rhs)?;
                self.asm.mul64(Reg::Rcx); // RDX:RAX = RAX * RCX, OF=1 on overflow
                self.asm.jcc(Cond::O, self.default_ret_label);
                let dst_d = self.val_disp[dst.0 as usize];
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            NirInst::GuardLe { lhs, rhs } => {
                // Check wraparound no-overflow flag on `lhs` if it came from `add base K`.
                let lhs_noovf = match lhs {
                    NirOperand::Value(v) => self.noovf_disp.get(v).copied(),
                    _ => None,
                };
                let rhs_has_noovf =
                    matches!(rhs, NirOperand::Value(v) if self.noovf_disp.contains_key(v));
                if let (Some(noovf_d), false) = (lhs_noovf, rhs_has_noovf) {
                    self.asm.load64(Reg::Rax, Reg::Rbp, noovf_d);
                    self.asm.test64(Reg::Rax, Reg::Rax);
                    self.asm.jcc(Cond::E, self.default_ret_label);
                }
                self.load_gp_operand(Reg::Rax, *lhs)?;
                self.load_gp_operand(Reg::Rcx, *rhs)?;
                self.asm.cmp64(Reg::Rax, Reg::Rcx);
                self.asm.jcc(Cond::A, self.default_ret_label); // unsigned lhs > rhs -> fail
            }
            NirInst::GuardPow2 { op } => {
                self.load_gp_operand(Reg::Rax, *op)?;
                self.asm.test64(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cond::E, self.default_ret_label);
                self.asm.mov_rr(Reg::Rcx, Reg::Rax);
                self.asm.sub64_imm(Reg::Rcx, 1);
                self.asm.test64(Reg::Rax, Reg::Rcx);
                self.asm.jcc(Cond::Ne, self.default_ret_label);
            }
            NirInst::BinOp { dst, op, lhs, rhs } => {
                self.emit_binop(*dst, *op, *lhs, *rhs)?;
            }
            NirInst::Fma { dst, a, b, c } => {
                self.emit_fma(*dst, *a, *b, *c)?;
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
                self.emit_select(*dst, *cond, *on_true, *on_false)?;
            }
            NirInst::Cast { dst, src } => {
                self.emit_cast(*dst, *src)?;
            }
            NirInst::SliceLoad { dst, slice, index } => {
                self.emit_slice_load(*dst, *slice, *index)?;
            }
            NirInst::SliceStore {
                slice,
                index,
                value,
            } => {
                self.emit_slice_store(*slice, *index, *value)?;
            }
            NirInst::Prefetch { slice, index } => {
                self.emit_prefetch(*slice, *index)?;
            }
            NirInst::ArenaAlloc {
                dst,
                arena,
                count,
                align,
            } => {
                self.emit_arena_alloc(*dst, *arena, *count, *align)?;
            }
            NirInst::SplitMut {
                src,
                mid,
                left,
                right,
            } => {
                self.emit_split_mut(*src, *mid, *left, *right)?;
            }
            NirInst::ColRo { dst, table, field } | NirInst::ColMut { dst, table, field } => {
                self.emit_col_proj(*dst, *table, field)?;
            }
            NirInst::OwnAlloc { dst, count, align } => {
                self.emit_own_alloc(*dst, *count, *align)?;
            }
            NirInst::OwnRo { dst, owner } | NirInst::OwnMut { dst, owner } => {
                let dst_d = self.val_disp[dst.0 as usize];
                let own_d = self.val_disp[owner.0 as usize];
                self.copy_frame_bytes(dst_d, own_d, 16);
            }
            NirInst::OwnMove { dst, src } => {
                let dst_d = self.val_disp[dst.0 as usize];
                let src_d = self.val_disp[src.0 as usize];
                self.copy_frame_bytes(dst_d, src_d, 16);
                self.asm.xor32(Reg::Rax, Reg::Rax);
                self.asm.store64(Reg::Rbp, src_d, Reg::Rax); // prevent double-free on OOM
            }
            NirInst::OwnFree { owner } => {
                let own_d = self.val_disp[owner.0 as usize];
                self.asm.load64(Reg::Rdi, Reg::Rbp, own_d);
                self.emit_call_rust_helper(runtime::jit_own_free as *const () as usize);
                self.asm.xor32(Reg::Rax, Reg::Rax);
                self.asm.store64(Reg::Rbp, own_d, Reg::Rax);
            }
            NirInst::ResOk { dst, value } => {
                let NirType::Res(ok_ty, err_ty) = self.func.value_types[dst.0 as usize] else {
                    return Err("ResOk destination is not Res".to_string());
                };
                let layout = res_layout(ok_ty, err_ty);
                let dst_d = self.val_disp[dst.0 as usize];
                self.zero_res_slot(dst_d, layout);
                self.asm.mov_ri32(Reg::Rax, 1);
                self.asm.store8(Reg::Rbp, dst_d, Reg::Rax);
                self.load_scalar_for_field(ok_ty, *value)?;
                self.store_exact_scalar_field(Reg::Rbp, dst_d + layout.off_ok as i32, ok_ty);
            }
            NirInst::ResErr { dst, error } => {
                let NirType::Res(ok_ty, err_ty) = self.func.value_types[dst.0 as usize] else {
                    return Err("ResErr destination is not Res".to_string());
                };
                let layout = res_layout(ok_ty, err_ty);
                let dst_d = self.val_disp[dst.0 as usize];
                self.zero_res_slot(dst_d, layout);
                self.load_scalar_for_field(err_ty, *error)?;
                self.store_exact_scalar_field(Reg::Rbp, dst_d + layout.off_err as i32, err_ty);
            }
            NirInst::ResIsOk { dst, res } => {
                let res_d = self.val_disp[res.0 as usize];
                let dst_d = self.val_disp[dst.0 as usize];
                self.asm.load8_zx(Reg::Rax, Reg::Rbp, res_d);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            NirInst::ResUnwrapOk { dst, res } => {
                let NirType::Res(ok_ty, err_ty) = self.func.value_types[res.0 as usize] else {
                    return Err("ResUnwrapOk source is not Res".to_string());
                };
                let layout = res_layout(ok_ty, err_ty);
                let res_d = self.val_disp[res.0 as usize];
                let dst_d = self.val_disp[dst.0 as usize];
                self.load_exact_scalar_field(Reg::Rbp, res_d + layout.off_ok as i32, ok_ty);
                self.store_loaded_scalar_to_val(dst_d, ok_ty);
            }
            NirInst::ResUnwrapErr { dst, res } => {
                let NirType::Res(ok_ty, err_ty) = self.func.value_types[res.0 as usize] else {
                    return Err("ResUnwrapErr source is not Res".to_string());
                };
                let layout = res_layout(ok_ty, err_ty);
                let res_d = self.val_disp[res.0 as usize];
                let dst_d = self.val_disp[dst.0 as usize];
                self.load_exact_scalar_field(Reg::Rbp, res_d + layout.off_err as i32, err_ty);
                self.store_loaded_scalar_to_val(dst_d, err_ty);
            }
            NirInst::Q8Load {
                dst,
                cell_id,
                row,
                col,
            } => {
                self.emit_q8_load(*dst, *cell_id, *row, *col)?;
            }
            NirInst::Call { dst, callee, args } => {
                self.emit_call(*dst, callee, args)?;
            }
            NirInst::VSplat { dst, value } => {
                self.emit_v_splat(*dst, *value)?;
            }
            NirInst::VLoad { dst, slice, index } => {
                self.emit_v_load(*dst, *slice, *index)?;
            }
            NirInst::VStore {
                slice,
                index,
                value,
            } => {
                self.emit_v_store(*slice, *index, *value)?;
            }
            NirInst::VBinOp { dst, op, lhs, rhs } => {
                self.emit_v_binop(*dst, *op, *lhs, *rhs)?;
            }
            NirInst::VFma { dst, a, b, c } => {
                self.emit_v_fma(*dst, *a, *b, *c)?;
            }
            NirInst::VCmp { dst, op, lhs, rhs } => {
                self.emit_v_cmp(*dst, *op, *lhs, *rhs)?;
            }
            NirInst::VSelect {
                dst,
                mask,
                on_true,
                on_false,
            } => {
                self.emit_v_select(*dst, *mask, *on_true, *on_false)?;
            }
            NirInst::VReduce { dst, op, vec } => {
                self.emit_v_reduce(*dst, *op, *vec)?;
            }
            NirInst::VExtract { dst, vec, lane } => {
                self.emit_v_extract(*dst, *vec, *lane)?;
            }
            NirInst::VShuffle {
                dst,
                lhs,
                rhs,
                indices,
            } => {
                self.emit_v_shuffle(*dst, *lhs, *rhs, indices)?;
            }
            NirInst::CellLookup { .. }
            | NirInst::CellMatVec { .. }
            | NirInst::VecPack { .. }
            | NirInst::SeqBufNew { .. }
            | NirInst::SeqBufPush { .. }
            | NirInst::SeqBufFinish { .. } => {
                return Err(format!(
                    "function `{}` uses dynamic `!N1` reflex vector/sequence instruction not supported by Tier-1 native JIT",
                    self.func.name
                ));
            }
        }
        Ok(())
    }

    fn zero_res_slot(&mut self, dst_d: i32, layout: ResLayout) {
        self.asm.xor32(Reg::Rax, Reg::Rax);
        let qwords = align_up(layout.size, 8) / 8;
        for q in 0..qwords {
            self.asm.store64(Reg::Rbp, dst_d + (q * 8) as i32, Reg::Rax);
        }
    }

    fn load_scalar_for_field(&mut self, ty: ScalarType, op: NirOperand) -> Result<(), String> {
        match ty {
            ScalarType::F32 => self.load_f32_operand(Xmm::Xmm0, op, Reg::Rax),
            ScalarType::F64 => self.load_f64_operand(Xmm::Xmm0, op, Reg::Rax),
            ScalarType::I128 | ScalarType::U128 => self.load_128_operand(Reg::Rax, Reg::Rdx, op),
            _ => self.load_gp_operand(Reg::Rax, op),
        }
    }

    fn store_loaded_scalar_to_val(&mut self, dst_d: i32, ty: ScalarType) {
        match ty {
            ScalarType::F32 => self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0),
            ScalarType::F64 => self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0),
            ScalarType::I128 | ScalarType::U128 => {
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
            }
            _ => self.asm.store64(Reg::Rbp, dst_d, Reg::Rax),
        }
    }

    // ------------------------------------------------------------------------
    // Binary ALU Operations
    // ------------------------------------------------------------------------

    fn emit_binop(
        &mut self,
        dst: ValueId,
        op: NirBinOp,
        lhs: NirOperand,
        rhs: NirOperand,
    ) -> Result<(), String> {
        let NirType::Scalar(ty) = self.func.value_types[dst.0 as usize] else {
            return Err(format!(
                "non-scalar BinOp `{}` in `{}`",
                op.name(),
                self.func.name
            ));
        };
        let dst_d = self.val_disp[dst.0 as usize];

        if ty.is_soft_float() {
            return self.emit_soft_float_binop(dst_d, ty, op, lhs, rhs);
        }
        if matches!(ty, ScalarType::I128 | ScalarType::U128) {
            return self.emit_128_binop(dst_d, ty, op, lhs, rhs);
        }
        if matches!(ty, ScalarType::F32 | ScalarType::F64) {
            return self.emit_float_binop(dst_d, ty, op, lhs, rhs);
        }

        // Standard integer / bool binary operations (<= 64-bit)
        self.load_gp_operand(Reg::Rax, lhs)?;
        self.load_gp_operand(Reg::Rcx, rhs)?;
        let is_signed = ty.is_signed_int();
        let bit_w = (scalar_size(ty) * 8) as u8;

        match op {
            NirBinOp::Add => {
                // Track unsigned wraparound overflow for `add base K` (`usize`).
                if let Some(&noovf_d) = self.noovf_disp.get(&dst) {
                    self.asm.add64(Reg::Rax, Reg::Rcx);
                    self.asm.setcc(Cond::Ae, Reg::Rdx); // CF == 0 => no overflow
                    self.asm.movzx64_r8(Reg::Rdx, Reg::Rdx);
                    // Propagate upstream base no-overflow flag if chained.
                    let base_noovf = match (lhs, rhs) {
                        (NirOperand::Value(v), NirOperand::Const(_))
                        | (NirOperand::Const(_), NirOperand::Value(v)) => {
                            self.noovf_disp.get(&v).copied()
                        }
                        _ => None,
                    };
                    if let Some(base_d) = base_noovf {
                        self.asm.load64(Reg::R8, Reg::Rbp, base_d);
                        self.asm.and64(Reg::Rdx, Reg::R8);
                    }
                    self.asm.store64(Reg::Rbp, noovf_d, Reg::Rdx);
                } else {
                    self.asm.add64(Reg::Rax, Reg::Rcx);
                }
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::Sub => {
                self.asm.sub64(Reg::Rax, Reg::Rcx);
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::Mul => {
                self.asm.imul64_rr(Reg::Rax, Reg::Rcx);
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::Div | NirBinOp::Rem => {
                self.emit_safe_int_div_rem(ty, matches!(op, NirBinOp::Rem));
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::And => {
                self.asm.and64(Reg::Rax, Reg::Rcx);
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::Or => {
                self.asm.or64(Reg::Rax, Reg::Rcx);
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::Xor => {
                self.asm.xor64(Reg::Rax, Reg::Rcx);
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::Min => {
                self.asm.cmp64(Reg::Rax, Reg::Rcx);
                self.asm.cmovcc64(
                    if is_signed { Cond::G } else { Cond::A },
                    Reg::Rax,
                    Reg::Rcx,
                );
            }
            NirBinOp::Max => {
                self.asm.cmp64(Reg::Rax, Reg::Rcx);
                self.asm.cmovcc64(
                    if is_signed { Cond::L } else { Cond::B },
                    Reg::Rax,
                    Reg::Rcx,
                );
            }
            NirBinOp::Shl => {
                self.asm.and64_imm(Reg::Rcx, i32::from(bit_w - 1));
                self.asm.shl64_cl(Reg::Rax);
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::Shr => {
                self.asm.and64_imm(Reg::Rcx, i32::from(bit_w - 1));
                if is_signed {
                    self.asm.sar64_cl(Reg::Rax);
                } else {
                    self.asm.shr64_cl(Reg::Rax);
                }
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::Rotl => {
                match bit_w {
                    8 => self.asm.rol8_cl(Reg::Rax),
                    16 => self.asm.rol16_cl(Reg::Rax),
                    32 => self.asm.rol32_cl(Reg::Rax),
                    _ => self.asm.rol64_cl(Reg::Rax),
                }
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::Rotr => {
                match bit_w {
                    8 => self.asm.ror8_cl(Reg::Rax),
                    16 => self.asm.ror16_cl(Reg::Rax),
                    32 => self.asm.ror32_cl(Reg::Rax),
                    _ => self.asm.ror64_cl(Reg::Rax),
                }
                self.canonicalize_gp(Reg::Rax, ty);
            }
            NirBinOp::AddSat => {
                self.emit_int_add_sat(ty);
            }
            NirBinOp::SubSat => {
                self.emit_int_sub_sat(ty);
            }
            NirBinOp::MulHi => {
                self.emit_int_mul_hi(ty);
            }
            _ => {
                return Err(format!(
                    "unsupported integer BinOp `{}` for `{}` in `{}`",
                    op.name(),
                    ty.name(),
                    self.func.name
                ));
            }
        }

        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
        Ok(())
    }

    /// Zero-safe & `INT_MIN / -1`-safe integer division/remainder: `RAX = RAX op RCX`.
    fn emit_safe_int_div_rem(&mut self, ty: ScalarType, is_rem: bool) {
        let zero_lbl = self.asm.create_label();
        let done_lbl = self.asm.create_label();
        self.asm.test64(Reg::Rcx, Reg::Rcx);
        self.asm.jcc(Cond::E, zero_lbl);

        if ty == ScalarType::I64 {
            let do_div = self.asm.create_label();
            self.asm.cmp64_imm(Reg::Rcx, -1);
            self.asm.jcc(Cond::Ne, do_div);
            self.asm.mov_ri64(Reg::R8, i64::MIN as u64);
            self.asm.cmp64(Reg::Rax, Reg::R8);
            self.asm.jcc(Cond::Ne, do_div);
            // i64::MIN / -1 => i64::MIN, i64::MIN % -1 => 0
            if is_rem {
                self.asm.xor32(Reg::Rax, Reg::Rax);
            }
            self.asm.jmp(done_lbl);
            self.asm.bind_label(do_div);
        }

        if ty.is_signed_int() {
            self.asm.cqo();
            self.asm.idiv64(Reg::Rcx);
        } else {
            self.asm.xor32(Reg::Rdx, Reg::Rdx);
            self.asm.div64(Reg::Rcx);
        }
        if is_rem {
            self.asm.mov_rr(Reg::Rax, Reg::Rdx);
        }
        self.asm.jmp(done_lbl);

        self.asm.bind_label(zero_lbl);
        self.asm.xor32(Reg::Rax, Reg::Rax);
        self.asm.bind_label(done_lbl);
    }

    /// Saturating integer addition: `RAX = add_sat(RAX, RCX)`.
    fn emit_int_add_sat(&mut self, ty: ScalarType) {
        match ty {
            ScalarType::U8 | ScalarType::U16 | ScalarType::U32 => {
                let max_v: u64 = match ty {
                    ScalarType::U8 => u64::from(u8::MAX),
                    ScalarType::U16 => u64::from(u16::MAX),
                    _ => u64::from(u32::MAX),
                };
                self.asm.add64(Reg::Rax, Reg::Rcx);
                self.asm.mov_ri64(Reg::Rdx, max_v);
                self.asm.cmp64(Reg::Rax, Reg::Rdx);
                self.asm.cmovcc64(Cond::A, Reg::Rax, Reg::Rdx);
            }
            ScalarType::U64 | ScalarType::Usize => {
                self.asm.add64(Reg::Rax, Reg::Rcx);
                self.asm.mov_ri64(Reg::Rdx, u64::MAX);
                self.asm.cmovcc64(Cond::B, Reg::Rax, Reg::Rdx); // CF=1 => unsigned overflow
            }
            ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => {
                let (min_v, max_v): (i64, i64) = match ty {
                    ScalarType::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
                    ScalarType::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
                    _ => (i64::from(i32::MIN), i64::from(i32::MAX)),
                };
                self.asm.add64(Reg::Rax, Reg::Rcx);
                self.asm.mov_ri64(Reg::Rdx, max_v as u64);
                self.asm.cmp64(Reg::Rax, Reg::Rdx);
                self.asm.cmovcc64(Cond::G, Reg::Rax, Reg::Rdx);
                self.asm.mov_ri64(Reg::Rdx, min_v as u64);
                self.asm.cmp64(Reg::Rax, Reg::Rdx);
                self.asm.cmovcc64(Cond::L, Reg::Rax, Reg::Rdx);
            }
            ScalarType::I64 => {
                let done = self.asm.create_label();
                self.asm.mov_rr(Reg::R8, Reg::Rax);
                self.asm.add64(Reg::Rax, Reg::Rcx);
                self.asm.jcc(Cond::No, done);
                self.asm.mov_ri64(Reg::Rax, i64::MAX as u64);
                self.asm.mov_ri64(Reg::Rdx, i64::MIN as u64);
                self.asm.test64(Reg::R8, Reg::R8);
                self.asm.cmovcc64(Cond::S, Reg::Rax, Reg::Rdx);
                self.asm.bind_label(done);
            }
            _ => {}
        }
    }

    /// Saturating integer subtraction: `RAX = sub_sat(RAX, RCX)`.
    fn emit_int_sub_sat(&mut self, ty: ScalarType) {
        if ty.is_unsigned() {
            self.asm.sub64(Reg::Rax, Reg::Rcx);
            self.asm.mov_ri64(Reg::Rdx, 0); // does not clobber CF!
            self.asm.cmovcc64(Cond::B, Reg::Rax, Reg::Rdx);
        } else {
            match ty {
                ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => {
                    let (min_v, max_v): (i64, i64) = match ty {
                        ScalarType::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
                        ScalarType::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
                        _ => (i64::from(i32::MIN), i64::from(i32::MAX)),
                    };
                    self.asm.sub64(Reg::Rax, Reg::Rcx);
                    self.asm.mov_ri64(Reg::Rdx, max_v as u64);
                    self.asm.cmp64(Reg::Rax, Reg::Rdx);
                    self.asm.cmovcc64(Cond::G, Reg::Rax, Reg::Rdx);
                    self.asm.mov_ri64(Reg::Rdx, min_v as u64);
                    self.asm.cmp64(Reg::Rax, Reg::Rdx);
                    self.asm.cmovcc64(Cond::L, Reg::Rax, Reg::Rdx);
                }
                ScalarType::I64 => {
                    let done = self.asm.create_label();
                    self.asm.mov_rr(Reg::R8, Reg::Rax);
                    self.asm.sub64(Reg::Rax, Reg::Rcx);
                    self.asm.jcc(Cond::No, done);
                    self.asm.mov_ri64(Reg::Rax, i64::MAX as u64);
                    self.asm.mov_ri64(Reg::Rdx, i64::MIN as u64);
                    self.asm.test64(Reg::R8, Reg::R8);
                    self.asm.cmovcc64(Cond::S, Reg::Rax, Reg::Rdx);
                    self.asm.bind_label(done);
                }
                _ => {}
            }
        }
    }

    /// Widening multiply high half: `RAX = mul_hi(RAX, RCX)`.
    fn emit_int_mul_hi(&mut self, ty: ScalarType) {
        match ty {
            ScalarType::U64 | ScalarType::Usize => {
                self.asm.mul64(Reg::Rcx);
                self.asm.mov_rr(Reg::Rax, Reg::Rdx);
            }
            ScalarType::I64 => {
                self.asm.imul64_full(Reg::Rcx);
                self.asm.mov_rr(Reg::Rax, Reg::Rdx);
            }
            ScalarType::U8 | ScalarType::U16 | ScalarType::U32 => {
                let shift = (scalar_size(ty) * 8) as u8;
                self.asm.imul64_rr(Reg::Rax, Reg::Rcx);
                self.asm.shr64_imm(Reg::Rax, shift);
                self.canonicalize_gp(Reg::Rax, ty);
            }
            ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => {
                let shift = (scalar_size(ty) * 8) as u8;
                self.asm.imul64_rr(Reg::Rax, Reg::Rcx);
                self.asm.sar64_imm(Reg::Rax, shift);
                self.canonicalize_gp(Reg::Rax, ty);
            }
            _ => {}
        }
    }

    fn emit_float_binop(
        &mut self,
        dst_d: i32,
        ty: ScalarType,
        op: NirBinOp,
        lhs: NirOperand,
        rhs: NirOperand,
    ) -> Result<(), String> {
        let is_f32 = ty == ScalarType::F32;
        if is_f32 {
            self.load_f32_operand(Xmm::Xmm0, lhs, Reg::Rax)?;
            self.load_f32_operand(Xmm::Xmm1, rhs, Reg::Rax)?;
        } else {
            self.load_f64_operand(Xmm::Xmm0, lhs, Reg::Rax)?;
            self.load_f64_operand(Xmm::Xmm1, rhs, Reg::Rax)?;
        }

        match op {
            NirBinOp::Add => {
                if is_f32 {
                    self.asm.addss(Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    self.asm.addsd(Xmm::Xmm0, Xmm::Xmm1);
                }
            }
            NirBinOp::Sub => {
                if is_f32 {
                    self.asm.subss(Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    self.asm.subsd(Xmm::Xmm0, Xmm::Xmm1);
                }
            }
            NirBinOp::Mul => {
                if is_f32 {
                    self.asm.mulss(Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    self.asm.mulsd(Xmm::Xmm0, Xmm::Xmm1);
                }
            }
            NirBinOp::Div => {
                if self.func.total_arith && !is_f32 {
                    let zero_lbl = self.asm.create_label();
                    let done_lbl = self.asm.create_label();
                    self.asm.xorpd(Xmm::Xmm2, Xmm::Xmm2);
                    self.asm.ucomisd(Xmm::Xmm1, Xmm::Xmm2);
                    self.asm.jcc(Cond::P, zero_lbl);
                    self.asm.jcc(Cond::E, zero_lbl);
                    self.asm.divsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.asm.jmp(done_lbl);
                    self.asm.bind_label(zero_lbl);
                    self.asm.xorpd(Xmm::Xmm0, Xmm::Xmm0);
                    self.asm.bind_label(done_lbl);
                } else if is_f32 {
                    self.asm.divss(Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    self.asm.divsd(Xmm::Xmm0, Xmm::Xmm1);
                }
            }
            NirBinOp::Min => {
                if is_f32 {
                    self.asm.minss(Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    self.asm.minsd(Xmm::Xmm0, Xmm::Xmm1);
                }
            }
            NirBinOp::Max => {
                if is_f32 {
                    self.asm.maxss(Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    self.asm.maxsd(Xmm::Xmm0, Xmm::Xmm1);
                }
            }
            NirBinOp::Rem => {
                let f = if is_f32 {
                    runtime::jit_fmod_f32 as *const () as usize
                } else {
                    runtime::jit_fmod_f64 as *const () as usize
                };
                self.emit_call_rust_helper(f);
            }
            NirBinOp::Atan2 => {
                let f = if is_f32 {
                    runtime::jit_atan2_f32 as *const () as usize
                } else {
                    runtime::jit_atan2_f64 as *const () as usize
                };
                self.emit_call_rust_helper(f);
            }
            NirBinOp::Pow if !is_f32 => {
                self.emit_call_rust_helper(runtime::jit_pow_f64 as *const () as usize);
            }
            NirBinOp::EuclidMod if !is_f32 => {
                self.emit_call_rust_helper(runtime::jit_euclid_mod_f64 as *const () as usize);
            }
            NirBinOp::GtFloat | NirBinOp::LtFloat if !is_f32 => {
                let cmp = if op == NirBinOp::GtFloat {
                    CmpOp::Gt
                } else {
                    CmpOp::Lt
                };
                self.emit_float_cmp_to_rax(false, cmp);
                self.asm.cvtsi2sd64(Xmm::Xmm0, Reg::Rax);
            }
            _ => {
                return Err(format!(
                    "unsupported float BinOp `{}` for `{}` in `{}`",
                    op.name(),
                    ty.name(),
                    self.func.name
                ));
            }
        }

        if self.func.total_arith && !is_f32 {
            self.emit_call_rust_helper(runtime::jit_sanitize_f64 as *const () as usize);
        }

        if is_f32 {
            self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
        } else {
            self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0);
        }
        Ok(())
    }

    fn emit_soft_float_binop(
        &mut self,
        dst_d: i32,
        ty: ScalarType,
        op: NirBinOp,
        lhs: NirOperand,
        rhs: NirOperand,
    ) -> Result<(), String> {
        self.load_gp_operand(Reg::Rdi, lhs)?;
        self.emit_soft_float_to_f32(ty);
        // Save lhs_f32 in dst_d temporarily while converting rhs.
        self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
        self.load_gp_operand(Reg::Rdi, rhs)?;
        self.emit_soft_float_to_f32(ty);
        self.asm.movaps_rr(Xmm::Xmm1, Xmm::Xmm0);
        self.asm.movss_load(Xmm::Xmm0, Reg::Rbp, dst_d);

        match op {
            NirBinOp::Add => self.asm.addss(Xmm::Xmm0, Xmm::Xmm1),
            NirBinOp::Sub => self.asm.subss(Xmm::Xmm0, Xmm::Xmm1),
            NirBinOp::Mul => self.asm.mulss(Xmm::Xmm0, Xmm::Xmm1),
            NirBinOp::Div => self.asm.divss(Xmm::Xmm0, Xmm::Xmm1),
            NirBinOp::Min => self.asm.minss(Xmm::Xmm0, Xmm::Xmm1),
            NirBinOp::Max => self.asm.maxss(Xmm::Xmm0, Xmm::Xmm1),
            NirBinOp::Rem => {
                self.emit_call_rust_helper(runtime::jit_fmod_f32 as *const () as usize);
            }
            NirBinOp::Atan2 => {
                self.emit_call_rust_helper(runtime::jit_atan2_f32 as *const () as usize);
            }
            _ => {
                return Err(format!(
                    "unsupported soft-float BinOp `{}` in `{}`",
                    op.name(),
                    self.func.name
                ));
            }
        }
        self.emit_f32_to_soft_float(ty);
        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
        Ok(())
    }

    fn emit_128_binop(
        &mut self,
        dst_d: i32,
        ty: ScalarType,
        op: NirBinOp,
        lhs: NirOperand,
        rhs: NirOperand,
    ) -> Result<(), String> {
        let signed = ty == ScalarType::I128;
        self.load_128_operand(Reg::Rdi, Reg::Rsi, lhs)?;
        self.load_128_operand(Reg::Rdx, Reg::Rcx, rhs)?;
        match op {
            NirBinOp::Add => {
                self.asm.add64(Reg::Rdi, Reg::Rdx);
                self.asm.adc64(Reg::Rsi, Reg::Rcx);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                return Ok(());
            }
            NirBinOp::Sub => {
                self.asm.sub64(Reg::Rdi, Reg::Rdx);
                self.asm.sbb64(Reg::Rsi, Reg::Rcx);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                return Ok(());
            }
            NirBinOp::And => {
                self.asm.and64(Reg::Rdi, Reg::Rdx);
                self.asm.and64(Reg::Rsi, Reg::Rcx);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                return Ok(());
            }
            NirBinOp::Or => {
                self.asm.or64(Reg::Rdi, Reg::Rdx);
                self.asm.or64(Reg::Rsi, Reg::Rcx);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                return Ok(());
            }
            NirBinOp::Xor => {
                self.asm.xor64(Reg::Rdi, Reg::Rdx);
                self.asm.xor64(Reg::Rsi, Reg::Rcx);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                return Ok(());
            }
            NirBinOp::Min | NirBinOp::Max => {
                let cmp = if op == NirBinOp::Min {
                    CmpOp::Lt
                } else {
                    CmpOp::Gt
                };
                self.emit_128_cmp_to_rax(signed, cmp);
                let take_lhs = self.asm.create_label();
                let done = self.asm.create_label();
                self.asm.test64(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cond::Ne, take_lhs);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rdx);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rcx);
                self.asm.jmp(done);
                self.asm.bind_label(take_lhs);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                self.asm.bind_label(done);
                return Ok(());
            }
            NirBinOp::Mul => self.emit_call_rust_helper(runtime::jit_mul_128 as *const () as usize),
            NirBinOp::Div => self.emit_call_rust_helper(if signed {
                runtime::jit_div_i128 as *const () as usize
            } else {
                runtime::jit_div_u128 as *const () as usize
            }),
            NirBinOp::Rem => self.emit_call_rust_helper(if signed {
                runtime::jit_rem_i128 as *const () as usize
            } else {
                runtime::jit_rem_u128 as *const () as usize
            }),
            NirBinOp::Shl => self.emit_call_rust_helper(runtime::jit_shl_128 as *const () as usize),
            NirBinOp::Shr => self.emit_call_rust_helper(if signed {
                runtime::jit_shr_i128 as *const () as usize
            } else {
                runtime::jit_shr_u128 as *const () as usize
            }),
            NirBinOp::Rotl => {
                self.emit_call_rust_helper(runtime::jit_rotl_128 as *const () as usize)
            }
            NirBinOp::Rotr => {
                self.emit_call_rust_helper(runtime::jit_rotr_128 as *const () as usize)
            }
            NirBinOp::AddSat => self.emit_call_rust_helper(if signed {
                runtime::jit_add_sat_i128 as *const () as usize
            } else {
                runtime::jit_add_sat_u128 as *const () as usize
            }),
            NirBinOp::SubSat => self.emit_call_rust_helper(if signed {
                runtime::jit_sub_sat_i128 as *const () as usize
            } else {
                runtime::jit_sub_sat_u128 as *const () as usize
            }),
            NirBinOp::MulHi => self.emit_call_rust_helper(if signed {
                runtime::jit_mul_hi_i128 as *const () as usize
            } else {
                runtime::jit_mul_hi_u128 as *const () as usize
            }),
            _ => {
                return Err(format!(
                    "unsupported 128-bit BinOp `{}` in `{}`",
                    op.name(),
                    self.func.name
                ));
            }
        }
        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
        self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
        Ok(())
    }

    // ------------------------------------------------------------------------
    // FMA & Clamp
    // ------------------------------------------------------------------------

    fn emit_fma(
        &mut self,
        dst: ValueId,
        a: NirOperand,
        b: NirOperand,
        c: NirOperand,
    ) -> Result<(), String> {
        let NirType::Scalar(ty) = self.func.value_types[dst.0 as usize] else {
            return Err("non-scalar Fma".to_string());
        };
        let dst_d = self.val_disp[dst.0 as usize];
        match ty {
            ScalarType::F32 => {
                self.load_f32_operand(Xmm::Xmm0, a, Reg::Rax)?;
                self.load_f32_operand(Xmm::Xmm1, b, Reg::Rax)?;
                self.load_f32_operand(Xmm::Xmm2, c, Reg::Rax)?;
                self.asm.mulss(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.addss(Xmm::Xmm0, Xmm::Xmm2);
                self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            }
            ScalarType::F64 => {
                self.load_f64_operand(Xmm::Xmm0, a, Reg::Rax)?;
                self.load_f64_operand(Xmm::Xmm1, b, Reg::Rax)?;
                self.load_f64_operand(Xmm::Xmm2, c, Reg::Rax)?;
                self.asm.mulsd(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.addsd(Xmm::Xmm0, Xmm::Xmm2);
                self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            }
            ScalarType::F16 | ScalarType::BF16 => {
                // Convert a, b, c to f32 using dst_d & stack temp.
                self.asm.sub64_imm(Reg::Rsp, 16);
                self.load_gp_operand(Reg::Rdi, a)?;
                self.emit_soft_float_to_f32(ty);
                self.asm.movss_store(Reg::Rsp, 0, Xmm::Xmm0);
                self.load_gp_operand(Reg::Rdi, b)?;
                self.emit_soft_float_to_f32(ty);
                self.asm.movss_store(Reg::Rsp, 4, Xmm::Xmm0);
                self.load_gp_operand(Reg::Rdi, c)?;
                self.emit_soft_float_to_f32(ty);
                self.asm.movss_load(Xmm::Xmm1, Reg::Rsp, 0);
                self.asm.movss_load(Xmm::Xmm2, Reg::Rsp, 4);
                self.asm.mulss(Xmm::Xmm1, Xmm::Xmm2);
                self.asm.addss(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.add64_imm(Reg::Rsp, 16);
                self.emit_f32_to_soft_float(ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::I128 | ScalarType::U128 => {
                self.load_128_operand(Reg::Rdi, Reg::Rsi, a)?;
                self.load_128_operand(Reg::Rdx, Reg::Rcx, b)?;
                self.emit_call_rust_helper(runtime::jit_mul_128 as *const () as usize);
                self.load_128_operand(Reg::Rcx, Reg::R8, c)?;
                self.asm.add64(Reg::Rax, Reg::Rcx);
                self.asm.adc64(Reg::Rdx, Reg::R8);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
            }
            _ => {
                self.load_gp_operand(Reg::Rax, a)?;
                self.load_gp_operand(Reg::Rcx, b)?;
                self.load_gp_operand(Reg::Rdx, c)?;
                self.asm.imul64_rr(Reg::Rax, Reg::Rcx);
                self.asm.add64(Reg::Rax, Reg::Rdx);
                self.canonicalize_gp(Reg::Rax, ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
        }
        Ok(())
    }

    fn emit_clamp(
        &mut self,
        dst: ValueId,
        x: NirOperand,
        lo: NirOperand,
        hi: NirOperand,
    ) -> Result<(), String> {
        let NirType::Scalar(ty) = self.func.value_types[dst.0 as usize] else {
            return Err("non-scalar Clamp".to_string());
        };
        let dst_d = self.val_disp[dst.0 as usize];
        match ty {
            ScalarType::F32 => {
                self.load_f32_operand(Xmm::Xmm0, x, Reg::Rax)?;
                self.load_f32_operand(Xmm::Xmm1, lo, Reg::Rax)?;
                self.load_f32_operand(Xmm::Xmm2, hi, Reg::Rax)?;
                self.asm.maxss(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.minss(Xmm::Xmm0, Xmm::Xmm2);
                self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            }
            ScalarType::F64 => {
                self.load_f64_operand(Xmm::Xmm0, x, Reg::Rax)?;
                self.load_f64_operand(Xmm::Xmm1, lo, Reg::Rax)?;
                self.load_f64_operand(Xmm::Xmm2, hi, Reg::Rax)?;
                if self.func.total_arith {
                    self.emit_call_rust_helper(runtime::jit_clamp_total_f64 as *const () as usize);
                } else {
                    self.asm.maxsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.asm.minsd(Xmm::Xmm0, Xmm::Xmm2);
                }
                self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            }
            ScalarType::F16 | ScalarType::BF16 => {
                self.asm.sub64_imm(Reg::Rsp, 16);
                self.load_gp_operand(Reg::Rdi, x)?;
                self.emit_soft_float_to_f32(ty);
                self.asm.movss_store(Reg::Rsp, 0, Xmm::Xmm0);
                self.load_gp_operand(Reg::Rdi, lo)?;
                self.emit_soft_float_to_f32(ty);
                self.asm.movss_store(Reg::Rsp, 4, Xmm::Xmm0);
                self.load_gp_operand(Reg::Rdi, hi)?;
                self.emit_soft_float_to_f32(ty);
                self.asm.movaps_rr(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.movss_load(Xmm::Xmm0, Reg::Rsp, 0);
                self.asm.movss_load(Xmm::Xmm1, Reg::Rsp, 4);
                self.asm.add64_imm(Reg::Rsp, 16);
                self.asm.maxss(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.minss(Xmm::Xmm0, Xmm::Xmm2);
                self.emit_f32_to_soft_float(ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::I128 | ScalarType::U128 => {
                let signed = ty == ScalarType::I128;
                // x vs lo -> tmp = max(x, lo)
                self.load_128_operand(Reg::Rdi, Reg::Rsi, x)?;
                self.load_128_operand(Reg::Rdx, Reg::Rcx, lo)?;
                self.emit_128_cmp_to_rax(signed, CmpOp::Lt);
                let keep_x = self.asm.create_label();
                self.asm.test64(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cond::E, keep_x);
                self.asm.mov_rr(Reg::Rdi, Reg::Rdx);
                self.asm.mov_rr(Reg::Rsi, Reg::Rcx);
                self.asm.bind_label(keep_x);
                // tmp vs hi -> min(tmp, hi)
                self.load_128_operand(Reg::Rdx, Reg::Rcx, hi)?;
                self.emit_128_cmp_to_rax(signed, CmpOp::Gt);
                let keep_t = self.asm.create_label();
                self.asm.test64(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cond::E, keep_t);
                self.asm.mov_rr(Reg::Rdi, Reg::Rdx);
                self.asm.mov_rr(Reg::Rsi, Reg::Rcx);
                self.asm.bind_label(keep_t);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
            }
            _ => {
                let is_signed = ty.is_signed_int();
                self.load_gp_operand(Reg::Rax, x)?;
                self.load_gp_operand(Reg::Rcx, lo)?;
                self.load_gp_operand(Reg::Rdx, hi)?;
                self.asm.cmp64(Reg::Rax, Reg::Rcx);
                self.asm.cmovcc64(
                    if is_signed { Cond::L } else { Cond::B },
                    Reg::Rax,
                    Reg::Rcx,
                );
                self.asm.cmp64(Reg::Rax, Reg::Rdx);
                self.asm.cmovcc64(
                    if is_signed { Cond::G } else { Cond::A },
                    Reg::Rax,
                    Reg::Rdx,
                );
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Unary Operations & Bit / Math Intrinsics
    // ------------------------------------------------------------------------

    fn emit_unary(&mut self, dst: ValueId, op: NirUnaryOp, src: NirOperand) -> Result<(), String> {
        let NirType::Scalar(dst_ty) = self.func.value_types[dst.0 as usize] else {
            return Err(format!("non-scalar UnaryOp `{}`", op.name()));
        };
        let src_ty = self.operand_scalar_ty(src)?;
        let dst_d = self.val_disp[dst.0 as usize];

        // Bit-count ops where `src_ty` may differ from `dst_ty` (e.g. `popcnt u64 -> u32`).
        match op {
            NirUnaryOp::Popcnt => {
                if matches!(src_ty, ScalarType::I128 | ScalarType::U128) {
                    self.load_128_operand(Reg::Rax, Reg::Rdx, src)?;
                    if self.cpu.popcnt {
                        self.asm.popcnt64(Reg::Rax, Reg::Rax);
                        self.asm.popcnt64(Reg::Rdx, Reg::Rdx);
                        self.asm.add64(Reg::Rax, Reg::Rdx);
                    } else {
                        self.asm.mov_rr(Reg::Rdi, Reg::Rax);
                        self.asm.store64(Reg::Rbp, dst_d, Reg::Rdx);
                        self.emit_call_rust_helper(runtime::jit_popcnt64 as *const () as usize);
                        self.asm.load64(Reg::Rdi, Reg::Rbp, dst_d);
                        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                        self.emit_call_rust_helper(runtime::jit_popcnt64 as *const () as usize);
                        self.asm.load64(Reg::Rcx, Reg::Rbp, dst_d);
                        self.asm.add64(Reg::Rax, Reg::Rcx);
                    }
                } else {
                    self.load_gp_operand(Reg::Rax, src)?;
                    // Mask signed sub-64-bit types so sign-extension bits are NOT counted!
                    match src_ty {
                        ScalarType::I8 | ScalarType::U8 => self.asm.movzx64_r8(Reg::Rax, Reg::Rax),
                        ScalarType::I16 | ScalarType::U16 => {
                            self.asm.movzx64_r16(Reg::Rax, Reg::Rax)
                        }
                        ScalarType::I32 | ScalarType::U32 => self.asm.mov32_rr(Reg::Rax, Reg::Rax),
                        _ => {}
                    }
                    if self.cpu.popcnt {
                        self.asm.popcnt64(Reg::Rax, Reg::Rax);
                    } else {
                        self.asm.mov_rr(Reg::Rdi, Reg::Rax);
                        self.emit_call_rust_helper(runtime::jit_popcnt64 as *const () as usize);
                    }
                }
                self.canonicalize_gp(Reg::Rax, dst_ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                return Ok(());
            }
            NirUnaryOp::Clz => {
                if matches!(src_ty, ScalarType::I128 | ScalarType::U128) {
                    self.load_128_operand(Reg::Rdi, Reg::Rsi, src)?;
                    self.emit_call_rust_helper(runtime::jit_clz128 as *const () as usize);
                } else {
                    self.load_gp_operand(Reg::Rax, src)?;
                    let w = scalar_size(src_ty) * 8;
                    if self.cpu.lzcnt {
                        match w {
                            8 => {
                                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
                                self.asm.lzcnt32(Reg::Rax, Reg::Rax);
                                self.asm.sub32_imm(Reg::Rax, 24);
                            }
                            16 => {
                                self.asm.movzx64_r16(Reg::Rax, Reg::Rax);
                                self.asm.lzcnt32(Reg::Rax, Reg::Rax);
                                self.asm.sub32_imm(Reg::Rax, 16);
                            }
                            32 => {
                                self.asm.lzcnt32(Reg::Rax, Reg::Rax);
                            }
                            _ => {
                                self.asm.lzcnt64(Reg::Rax, Reg::Rax);
                            }
                        }
                    } else {
                        self.asm.mov_rr(Reg::Rdi, Reg::Rax);
                        self.asm.mov_ri64(Reg::Rsi, w as u64);
                        self.emit_call_rust_helper(runtime::jit_clz64 as *const () as usize);
                    }
                }
                self.canonicalize_gp(Reg::Rax, dst_ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                return Ok(());
            }
            NirUnaryOp::Ctz => {
                if matches!(src_ty, ScalarType::I128 | ScalarType::U128) {
                    self.load_128_operand(Reg::Rdi, Reg::Rsi, src)?;
                    self.emit_call_rust_helper(runtime::jit_ctz128 as *const () as usize);
                } else {
                    self.load_gp_operand(Reg::Rax, src)?;
                    let w = scalar_size(src_ty) * 8;
                    if self.cpu.bmi1 {
                        match w {
                            8 => {
                                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
                                self.asm.or32_imm(Reg::Rax, 0x100);
                                self.asm.tzcnt32(Reg::Rax, Reg::Rax);
                            }
                            16 => {
                                self.asm.movzx64_r16(Reg::Rax, Reg::Rax);
                                self.asm.or32_imm(Reg::Rax, 0x1_0000);
                                self.asm.tzcnt32(Reg::Rax, Reg::Rax);
                            }
                            32 => {
                                self.asm.tzcnt32(Reg::Rax, Reg::Rax);
                            }
                            _ => {
                                self.asm.tzcnt64(Reg::Rax, Reg::Rax);
                            }
                        }
                    } else {
                        self.asm.mov_rr(Reg::Rdi, Reg::Rax);
                        self.asm.mov_ri64(Reg::Rsi, w as u64);
                        self.emit_call_rust_helper(runtime::jit_ctz64 as *const () as usize);
                    }
                }
                self.canonicalize_gp(Reg::Rax, dst_ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                return Ok(());
            }
            _ => {}
        }

        // Soft-float unary ops (`f16` / `bf16`)
        if dst_ty.is_soft_float() {
            self.load_gp_operand(Reg::Rdi, src)?;
            self.emit_soft_float_to_f32(dst_ty);
            self.emit_f32_unary_in_xmm0(op)?;
            self.emit_f32_to_soft_float(dst_ty);
            self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            return Ok(());
        }

        // Hardware float unary ops (`f32` / `f64`)
        if dst_ty == ScalarType::F32 {
            self.load_f32_operand(Xmm::Xmm0, src, Reg::Rax)?;
            self.emit_f32_unary_in_xmm0(op)?;
            self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            return Ok(());
        }
        if dst_ty == ScalarType::F64 {
            self.load_f64_operand(Xmm::Xmm0, src, Reg::Rax)?;
            self.emit_f64_unary_in_xmm0(op)?;
            if self.func.total_arith {
                self.emit_call_rust_helper(runtime::jit_sanitize_f64 as *const () as usize);
            }
            self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            return Ok(());
        }

        // 128-bit integer unary ops
        if matches!(dst_ty, ScalarType::I128 | ScalarType::U128) {
            self.load_128_operand(Reg::Rdi, Reg::Rsi, src)?;
            match op {
                NirUnaryOp::Neg => {
                    self.asm.not64(Reg::Rdi);
                    self.asm.not64(Reg::Rsi);
                    self.asm.add64_imm(Reg::Rdi, 1);
                    self.asm.adc64_imm(Reg::Rsi, 0);
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                    self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                }
                NirUnaryOp::Not => {
                    self.asm.not64(Reg::Rdi);
                    self.asm.not64(Reg::Rsi);
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                    self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                }
                NirUnaryOp::Abs => {
                    if dst_ty == ScalarType::I128 {
                        self.emit_call_rust_helper(runtime::jit_abs_i128 as *const () as usize);
                        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                        self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
                    } else {
                        self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                        self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                    }
                }
                NirUnaryOp::Bswap => {
                    self.asm.bswap64(Reg::Rdi);
                    self.asm.bswap64(Reg::Rsi);
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rsi);
                    self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdi);
                }
                NirUnaryOp::Bitrev => {
                    self.emit_call_rust_helper(runtime::jit_bitrev128 as *const () as usize);
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                    self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
                }
                _ => {
                    return Err(format!(
                        "unsupported 128-bit UnaryOp `{}` in `{}`",
                        op.name(),
                        self.func.name
                    ));
                }
            }
            return Ok(());
        }

        // Standard <= 64-bit integer / bool unary ops
        self.load_gp_operand(Reg::Rax, src)?;
        match op {
            NirUnaryOp::Neg => {
                self.asm.neg64(Reg::Rax);
                self.canonicalize_gp(Reg::Rax, dst_ty);
            }
            NirUnaryOp::Abs => {
                if dst_ty.is_signed_int() {
                    self.asm.mov_rr(Reg::Rcx, Reg::Rax);
                    self.asm.neg64(Reg::Rcx);
                    self.asm.test64(Reg::Rax, Reg::Rax);
                    self.asm.cmovcc64(Cond::S, Reg::Rax, Reg::Rcx);
                    self.canonicalize_gp(Reg::Rax, dst_ty);
                }
            }
            NirUnaryOp::Not => {
                if dst_ty == ScalarType::Bool {
                    self.asm.xor64_imm(Reg::Rax, 1);
                } else {
                    self.asm.not64(Reg::Rax);
                    self.canonicalize_gp(Reg::Rax, dst_ty);
                }
            }
            NirUnaryOp::Bswap => {
                match scalar_size(dst_ty) {
                    1 => {}
                    2 => self.asm.rol16_imm(Reg::Rax, 8),
                    4 => self.asm.bswap32(Reg::Rax),
                    _ => self.asm.bswap64(Reg::Rax),
                }
                self.canonicalize_gp(Reg::Rax, dst_ty);
            }
            NirUnaryOp::Bitrev => {
                self.asm.mov_rr(Reg::Rdi, Reg::Rax);
                let helper = match scalar_size(dst_ty) {
                    1 => runtime::jit_bitrev8 as *const () as usize,
                    2 => runtime::jit_bitrev16 as *const () as usize,
                    4 => runtime::jit_bitrev32 as *const () as usize,
                    _ => runtime::jit_bitrev64 as *const () as usize,
                };
                self.emit_call_rust_helper(helper);
                self.canonicalize_gp(Reg::Rax, dst_ty);
            }
            _ => {
                return Err(format!(
                    "unsupported integer UnaryOp `{}` in `{}`",
                    op.name(),
                    self.func.name
                ));
            }
        }
        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
        Ok(())
    }

    fn emit_f32_unary_in_xmm0(&mut self, op: NirUnaryOp) -> Result<(), String> {
        match op {
            NirUnaryOp::Neg => {
                self.asm.mov_ri32(Reg::Rax, 0x8000_0000);
                self.asm.movd_xmm_r32(Xmm::Xmm1, Reg::Rax);
                self.asm.xorps(Xmm::Xmm0, Xmm::Xmm1);
            }
            NirUnaryOp::Abs => {
                self.asm.mov_ri32(Reg::Rax, 0x7FFF_FFFF);
                self.asm.movd_xmm_r32(Xmm::Xmm1, Reg::Rax);
                self.asm.andps(Xmm::Xmm0, Xmm::Xmm1);
            }
            NirUnaryOp::Sqrt => {
                // Clamp negative inputs to 0.0f matching `codegen.rs`.
                self.asm.xorps(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.maxss(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.sqrtss(Xmm::Xmm0, Xmm::Xmm0);
            }
            NirUnaryOp::Sin => {
                self.emit_call_rust_helper(runtime::jit_sin_f32 as *const () as usize)
            }
            NirUnaryOp::Cos => {
                self.emit_call_rust_helper(runtime::jit_cos_f32 as *const () as usize)
            }
            NirUnaryOp::Tanh => {
                self.emit_call_rust_helper(runtime::jit_tanh_f32 as *const () as usize)
            }
            NirUnaryOp::Exp => {
                self.emit_call_rust_helper(runtime::jit_exp_f32 as *const () as usize)
            }
            NirUnaryOp::Floor => {
                self.emit_call_rust_helper(runtime::jit_floor_f32 as *const () as usize)
            }
            _ => {
                return Err(format!(
                    "unsupported f32 UnaryOp `{}` in `{}`",
                    op.name(),
                    self.func.name
                ));
            }
        }
        Ok(())
    }

    fn emit_f64_unary_in_xmm0(&mut self, op: NirUnaryOp) -> Result<(), String> {
        match op {
            NirUnaryOp::Neg => {
                self.asm.mov_ri64(Reg::Rax, 0x8000_0000_0000_0000);
                self.asm.movq_xmm_r64(Xmm::Xmm1, Reg::Rax);
                self.asm.xorpd(Xmm::Xmm0, Xmm::Xmm1);
            }
            NirUnaryOp::Abs => {
                self.asm.mov_ri64(Reg::Rax, 0x7FFF_FFFF_FFFF_FFFF);
                self.asm.movq_xmm_r64(Xmm::Xmm1, Reg::Rax);
                self.asm.andpd(Xmm::Xmm0, Xmm::Xmm1);
            }
            NirUnaryOp::Sqrt => {
                self.asm.xorpd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.maxsd(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.sqrtsd(Xmm::Xmm0, Xmm::Xmm0);
            }
            NirUnaryOp::Sin => {
                self.emit_call_rust_helper(runtime::jit_sin_f64 as *const () as usize)
            }
            NirUnaryOp::Cos => {
                self.emit_call_rust_helper(runtime::jit_cos_f64 as *const () as usize)
            }
            NirUnaryOp::Tanh => {
                self.emit_call_rust_helper(runtime::jit_tanh_f64 as *const () as usize)
            }
            NirUnaryOp::Exp => {
                let f = if self.func.total_arith {
                    runtime::jit_exp_total_f64 as *const () as usize
                } else {
                    runtime::jit_exp_f64 as *const () as usize
                };
                self.emit_call_rust_helper(f)
            }
            NirUnaryOp::Floor => {
                self.emit_call_rust_helper(runtime::jit_floor_f64 as *const () as usize)
            }
            _ => {
                return Err(format!(
                    "unsupported f64 UnaryOp `{}` in `{}`",
                    op.name(),
                    self.func.name
                ));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Comparisons & Select
    // ------------------------------------------------------------------------

    /// NaN-safe SSE2 comparison of `XMM0` vs `XMM1`, producing `0` or `1` in `RAX`.
    fn emit_float_cmp_to_rax(&mut self, is_f32: bool, op: CmpOp) {
        let ucomi = |asm: &mut Assembler, a: Xmm, b: Xmm| {
            if is_f32 {
                asm.ucomiss(a, b);
            } else {
                asm.ucomisd(a, b);
            }
        };
        match op {
            CmpOp::Gt => {
                ucomi(self.asm, Xmm::Xmm0, Xmm::Xmm1);
                self.asm.setcc(Cond::A, Reg::Rax);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
            }
            CmpOp::Ge => {
                ucomi(self.asm, Xmm::Xmm0, Xmm::Xmm1);
                self.asm.setcc(Cond::Ae, Reg::Rax);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
            }
            CmpOp::Lt => {
                // Swap operands so NaN (CF=1, ZF=1, PF=1) evaluates to false under `seta`!
                ucomi(self.asm, Xmm::Xmm1, Xmm::Xmm0);
                self.asm.setcc(Cond::A, Reg::Rax);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
            }
            CmpOp::Le => {
                ucomi(self.asm, Xmm::Xmm1, Xmm::Xmm0);
                self.asm.setcc(Cond::Ae, Reg::Rax);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
            }
            CmpOp::Eq => {
                ucomi(self.asm, Xmm::Xmm0, Xmm::Xmm1);
                self.asm.setcc(Cond::E, Reg::Rax);
                self.asm.setcc(Cond::Np, Reg::Rcx);
                self.asm.and64(Reg::Rax, Reg::Rcx);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
            }
            CmpOp::Ne => {
                ucomi(self.asm, Xmm::Xmm0, Xmm::Xmm1);
                self.asm.setcc(Cond::Ne, Reg::Rax);
                self.asm.setcc(Cond::P, Reg::Rcx);
                self.asm.or64(Reg::Rax, Reg::Rcx);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
            }
        }
    }

    /// Compares 128-bit `(RDI:RSI)` vs `(RDX:RCX)` producing `0` or `1` in `RAX`.
    /// Preserves `RDI, RSI, RDX, RCX`.
    fn emit_128_cmp_to_rax(&mut self, signed: bool, op: CmpOp) {
        match op {
            CmpOp::Eq => {
                self.asm.mov_rr(Reg::R8, Reg::Rdi);
                self.asm.xor64(Reg::R8, Reg::Rdx);
                self.asm.mov_rr(Reg::R9, Reg::Rsi);
                self.asm.xor64(Reg::R9, Reg::Rcx);
                self.asm.or64(Reg::R8, Reg::R9);
                self.asm.setcc(Cond::E, Reg::Rax);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
            }
            CmpOp::Ne => {
                self.asm.mov_rr(Reg::R8, Reg::Rdi);
                self.asm.xor64(Reg::R8, Reg::Rdx);
                self.asm.mov_rr(Reg::R9, Reg::Rsi);
                self.asm.xor64(Reg::R9, Reg::Rcx);
                self.asm.or64(Reg::R8, Reg::R9);
                self.asm.setcc(Cond::Ne, Reg::Rax);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
            }
            CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge => {
                let hi_cond = match (signed, op) {
                    (true, CmpOp::Lt | CmpOp::Le) => Cond::L,
                    (true, CmpOp::Gt | CmpOp::Ge) => Cond::G,
                    (false, CmpOp::Lt | CmpOp::Le) => Cond::B,
                    (false, CmpOp::Gt | CmpOp::Ge) => Cond::A,
                    _ => unreachable!(),
                };
                let lo_cond = match op {
                    CmpOp::Lt => Cond::B,
                    CmpOp::Le => Cond::Be,
                    CmpOp::Gt => Cond::A,
                    CmpOp::Ge => Cond::Ae,
                    _ => unreachable!(),
                };
                let cmp_lo = self.asm.create_label();
                let done = self.asm.create_label();
                self.asm.cmp64(Reg::Rsi, Reg::Rcx);
                self.asm.jcc(Cond::E, cmp_lo);
                self.asm.setcc(hi_cond, Reg::Rax);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
                self.asm.jmp(done);
                self.asm.bind_label(cmp_lo);
                self.asm.cmp64(Reg::Rdi, Reg::Rdx);
                self.asm.setcc(lo_cond, Reg::Rax);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
                self.asm.bind_label(done);
            }
        }
    }

    fn emit_cmp(
        &mut self,
        dst: ValueId,
        op: CmpOp,
        lhs: NirOperand,
        rhs: NirOperand,
    ) -> Result<(), String> {
        let ty = self.operand_scalar_ty(lhs)?;
        let dst_d = self.val_disp[dst.0 as usize];

        if ty == ScalarType::F32 {
            self.load_f32_operand(Xmm::Xmm0, lhs, Reg::Rax)?;
            self.load_f32_operand(Xmm::Xmm1, rhs, Reg::Rax)?;
            self.emit_float_cmp_to_rax(true, op);
        } else if ty == ScalarType::F64 {
            self.load_f64_operand(Xmm::Xmm0, lhs, Reg::Rax)?;
            self.load_f64_operand(Xmm::Xmm1, rhs, Reg::Rax)?;
            self.emit_float_cmp_to_rax(false, op);
        } else if ty.is_soft_float() {
            self.load_gp_operand(Reg::Rdi, lhs)?;
            self.emit_soft_float_to_f32(ty);
            self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            self.load_gp_operand(Reg::Rdi, rhs)?;
            self.emit_soft_float_to_f32(ty);
            self.asm.movaps_rr(Xmm::Xmm1, Xmm::Xmm0);
            self.asm.movss_load(Xmm::Xmm0, Reg::Rbp, dst_d);
            self.emit_float_cmp_to_rax(true, op);
        } else if matches!(ty, ScalarType::I128 | ScalarType::U128) {
            self.load_128_operand(Reg::Rdi, Reg::Rsi, lhs)?;
            self.load_128_operand(Reg::Rdx, Reg::Rcx, rhs)?;
            self.emit_128_cmp_to_rax(ty == ScalarType::I128, op);
        } else {
            self.load_gp_operand(Reg::Rax, lhs)?;
            self.load_gp_operand(Reg::Rcx, rhs)?;
            self.asm.cmp64(Reg::Rax, Reg::Rcx);
            let cond = match (ty.is_signed_int(), op) {
                (_, CmpOp::Eq) => Cond::E,
                (_, CmpOp::Ne) => Cond::Ne,
                (true, CmpOp::Lt) => Cond::L,
                (true, CmpOp::Le) => Cond::Le,
                (true, CmpOp::Gt) => Cond::G,
                (true, CmpOp::Ge) => Cond::Ge,
                (false, CmpOp::Lt) => Cond::B,
                (false, CmpOp::Le) => Cond::Be,
                (false, CmpOp::Gt) => Cond::A,
                (false, CmpOp::Ge) => Cond::Ae,
            };
            self.asm.setcc(cond, Reg::Rax);
            self.asm.movzx64_r8(Reg::Rax, Reg::Rax);

            // Apply `usize` lookahead addition wraparound guard matching `src/sys/codegen.rs`.
            if ty == ScalarType::Usize {
                let l_noovf = match lhs {
                    NirOperand::Value(v) => self.noovf_disp.get(&v).copied(),
                    _ => None,
                };
                let r_noovf = match rhs {
                    NirOperand::Value(v) => self.noovf_disp.get(&v).copied(),
                    _ => None,
                };
                match (l_noovf, r_noovf, op) {
                    (Some(nd), None, CmpOp::Lt | CmpOp::Le)
                    | (None, Some(nd), CmpOp::Gt | CmpOp::Ge) => {
                        self.asm.load64(Reg::Rcx, Reg::Rbp, nd);
                        self.asm.and64(Reg::Rax, Reg::Rcx);
                    }
                    (Some(nd), None, CmpOp::Gt | CmpOp::Ge)
                    | (None, Some(nd), CmpOp::Lt | CmpOp::Le) => {
                        self.asm.load64(Reg::Rcx, Reg::Rbp, nd);
                        self.asm.xor64_imm(Reg::Rcx, 1);
                        self.asm.or64(Reg::Rax, Reg::Rcx);
                    }
                    _ => {}
                }
            }
        }

        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
        Ok(())
    }

    fn emit_select(
        &mut self,
        dst: ValueId,
        cond: NirOperand,
        on_true: NirOperand,
        on_false: NirOperand,
    ) -> Result<(), String> {
        let ty = self.func.value_types[dst.0 as usize].clone();
        let dst_d = self.val_disp[dst.0 as usize];

        match &ty {
            NirType::Scalar(s) if !matches!(s, ScalarType::I128 | ScalarType::U128) => {
                // Truly branchless select for all <= 64-bit scalars (both integer and float bits!).
                self.load_gp_operand(Reg::Rax, on_false)?;
                self.load_gp_operand(Reg::Rcx, on_true)?;
                self.load_gp_operand(Reg::Rdx, cond)?;
                self.asm.test8_imm(Reg::Rdx, 1);
                self.asm.cmovcc64(Cond::Ne, Reg::Rax, Reg::Rcx);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            _ => {
                // Multi-word values (`i128`, `u128`, `res<T,E>`, `vec<T,L>`).
                let else_lbl = self.asm.create_label();
                let done_lbl = self.asm.create_label();
                self.load_gp_operand(Reg::Rdx, cond)?;
                self.asm.test8_imm(Reg::Rdx, 1);
                self.asm.jcc(Cond::E, else_lbl);
                self.store_operand_to_frame(dst_d, &ty, on_true)?;
                self.asm.jmp(done_lbl);
                self.asm.bind_label(else_lbl);
                self.store_operand_to_frame(dst_d, &ty, on_false)?;
                self.asm.bind_label(done_lbl);
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Explicit Scalar Casts
    // ------------------------------------------------------------------------

    fn emit_cast(&mut self, dst: ValueId, src: NirOperand) -> Result<(), String> {
        let NirType::Scalar(dst_ty) = self.func.value_types[dst.0 as usize] else {
            return Err("Cast destination is not scalar".to_string());
        };
        let src_ty = self.operand_scalar_ty(src)?;
        let dst_d = self.val_disp[dst.0 as usize];

        if src_ty == dst_ty {
            return self.store_operand_to_frame(dst_d, &NirType::Scalar(dst_ty), src);
        }

        // Soft-float sources or destinations route cleanly through `f32`.
        if src_ty.is_soft_float() {
            self.load_gp_operand(Reg::Rdi, src)?;
            self.emit_soft_float_to_f32(src_ty);
            return self.emit_cast_from_f32_in_xmm0(dst_d, dst_ty);
        }
        if dst_ty.is_soft_float() {
            self.emit_cast_to_f32_in_xmm0(src_ty, src)?;
            self.emit_f32_to_soft_float(dst_ty);
            self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            return Ok(());
        }

        // 128-bit integer casts
        if matches!(src_ty, ScalarType::I128 | ScalarType::U128) {
            self.load_128_operand(Reg::Rdi, Reg::Rsi, src)?;
            match dst_ty {
                ScalarType::I128 | ScalarType::U128 => {
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rdi);
                    self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rsi);
                }
                ScalarType::Bool => {
                    self.asm.or64(Reg::Rdi, Reg::Rsi);
                    self.asm.setcc(Cond::Ne, Reg::Rax);
                    self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                }
                ScalarType::F32 => {
                    let f = if src_ty == ScalarType::I128 {
                        runtime::jit_i128_to_f32 as *const () as usize
                    } else {
                        runtime::jit_u128_to_f32 as *const () as usize
                    };
                    self.emit_call_rust_helper(f);
                    self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
                }
                ScalarType::F64 => {
                    let f = if src_ty == ScalarType::I128 {
                        runtime::jit_i128_to_f64 as *const () as usize
                    } else {
                        runtime::jit_u128_to_f64 as *const () as usize
                    };
                    self.emit_call_rust_helper(f);
                    self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0);
                }
                _ => {
                    self.asm.mov_rr(Reg::Rax, Reg::Rdi);
                    self.canonicalize_gp(Reg::Rax, dst_ty);
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                }
            }
            return Ok(());
        }

        if matches!(dst_ty, ScalarType::I128 | ScalarType::U128) {
            match src_ty {
                ScalarType::F32 => {
                    self.load_f32_operand(Xmm::Xmm0, src, Reg::Rax)?;
                    let f = if dst_ty == ScalarType::I128 {
                        runtime::jit_f32_to_i128 as *const () as usize
                    } else {
                        runtime::jit_f32_to_u128 as *const () as usize
                    };
                    self.emit_call_rust_helper(f);
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                    self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
                }
                ScalarType::F64 => {
                    self.load_f64_operand(Xmm::Xmm0, src, Reg::Rax)?;
                    let f = if dst_ty == ScalarType::I128 {
                        runtime::jit_f64_to_i128 as *const () as usize
                    } else {
                        runtime::jit_f64_to_u128 as *const () as usize
                    };
                    self.emit_call_rust_helper(f);
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                    self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
                }
                _ => {
                    self.load_gp_operand(Reg::Rax, src)?;
                    if src_ty.is_signed_int() {
                        self.asm.cqo();
                    } else {
                        self.asm.xor32(Reg::Rdx, Reg::Rdx);
                    }
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                    self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
                }
            }
            return Ok(());
        }

        // Standard <= 64-bit casts
        match (src_ty, dst_ty) {
            (ScalarType::F32, _) => {
                self.load_f32_operand(Xmm::Xmm0, src, Reg::Rax)?;
                self.emit_cast_from_f32_in_xmm0(dst_d, dst_ty)
            }
            (ScalarType::F64, _) => {
                self.load_f64_operand(Xmm::Xmm0, src, Reg::Rax)?;
                self.emit_cast_from_f64_in_xmm0(dst_d, dst_ty)
            }
            (_, ScalarType::F32) => {
                self.emit_cast_to_f32_in_xmm0(src_ty, src)?;
                self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
                Ok(())
            }
            (_, ScalarType::F64) => {
                self.load_gp_operand(Reg::Rax, src)?;
                if matches!(src_ty, ScalarType::U64 | ScalarType::Usize) {
                    self.asm.mov_rr(Reg::Rdi, Reg::Rax);
                    self.emit_call_rust_helper(runtime::jit_u64_to_f64 as *const () as usize);
                } else {
                    self.asm.cvtsi2sd64(Xmm::Xmm0, Reg::Rax);
                }
                self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0);
                Ok(())
            }
            (_, ScalarType::Bool) => {
                self.load_gp_operand(Reg::Rax, src)?;
                self.asm.test64(Reg::Rax, Reg::Rax);
                self.asm.setcc(Cond::Ne, Reg::Rax);
                self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                Ok(())
            }
            _ => {
                // Int/Bool -> Int: canonical 64-bit slot already has exact sign/zero extension!
                self.load_gp_operand(Reg::Rax, src)?;
                self.canonicalize_gp(Reg::Rax, dst_ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                Ok(())
            }
        }
    }

    fn emit_cast_to_f32_in_xmm0(
        &mut self,
        src_ty: ScalarType,
        src: NirOperand,
    ) -> Result<(), String> {
        match src_ty {
            ScalarType::F32 => self.load_f32_operand(Xmm::Xmm0, src, Reg::Rax),
            ScalarType::F64 => {
                self.load_f64_operand(Xmm::Xmm0, src, Reg::Rax)?;
                self.asm.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
                Ok(())
            }
            ScalarType::F16 | ScalarType::BF16 => {
                self.load_gp_operand(Reg::Rdi, src)?;
                self.emit_soft_float_to_f32(src_ty);
                Ok(())
            }
            ScalarType::I128 | ScalarType::U128 => {
                self.load_128_operand(Reg::Rdi, Reg::Rsi, src)?;
                let f = if src_ty == ScalarType::I128 {
                    runtime::jit_i128_to_f32 as *const () as usize
                } else {
                    runtime::jit_u128_to_f32 as *const () as usize
                };
                self.emit_call_rust_helper(f);
                Ok(())
            }
            ScalarType::U64 | ScalarType::Usize => {
                self.load_gp_operand(Reg::Rdi, src)?;
                self.emit_call_rust_helper(runtime::jit_u64_to_f32 as *const () as usize);
                Ok(())
            }
            _ => {
                self.load_gp_operand(Reg::Rax, src)?;
                self.asm.cvtsi2ss64(Xmm::Xmm0, Reg::Rax);
                Ok(())
            }
        }
    }

    fn emit_cast_from_f32_in_xmm0(&mut self, dst_d: i32, dst_ty: ScalarType) -> Result<(), String> {
        match dst_ty {
            ScalarType::F32 => self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0),
            ScalarType::F64 => {
                self.asm.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            }
            ScalarType::F16 | ScalarType::BF16 => {
                self.emit_f32_to_soft_float(dst_ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::Bool => {
                self.asm.xorps(Xmm::Xmm1, Xmm::Xmm1);
                self.emit_float_cmp_to_rax(true, CmpOp::Ne);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::U64 | ScalarType::Usize => {
                self.emit_call_rust_helper(runtime::jit_f32_to_u64 as *const () as usize);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::I128 => {
                self.emit_call_rust_helper(runtime::jit_f32_to_i128 as *const () as usize);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
            }
            ScalarType::U128 => {
                self.emit_call_rust_helper(runtime::jit_f32_to_u128 as *const () as usize);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
            }
            _ => {
                self.asm.cvttss2si64(Reg::Rax, Xmm::Xmm0);
                self.canonicalize_gp(Reg::Rax, dst_ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
        }
        Ok(())
    }

    fn emit_cast_from_f64_in_xmm0(&mut self, dst_d: i32, dst_ty: ScalarType) -> Result<(), String> {
        match dst_ty {
            ScalarType::F64 => self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0),
            ScalarType::F32 => {
                self.asm.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            }
            ScalarType::Bool => {
                self.asm.xorpd(Xmm::Xmm1, Xmm::Xmm1);
                self.emit_float_cmp_to_rax(false, CmpOp::Ne);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::U64 | ScalarType::Usize => {
                self.emit_call_rust_helper(runtime::jit_f64_to_u64 as *const () as usize);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            _ => {
                self.asm.cvttsd2si64(Reg::Rax, Xmm::Xmm0);
                self.canonicalize_gp(Reg::Rax, dst_ty);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Linear Memory Capabilities: Slices, Prefetch, Arena, SplitMut, SoA, Own, Q8
    // ------------------------------------------------------------------------

    fn emit_slice_load(
        &mut self,
        dst: ValueId,
        slice: ValueId,
        index: NirOperand,
    ) -> Result<(), String> {
        let elem_ty = self.func.value_types[slice.0 as usize]
            .slice_elem()
            .ok_or_else(|| "SliceLoad on non-slice".to_string())?;
        let slice_d = self.val_disp[slice.0 as usize];
        let dst_d = self.val_disp[dst.0 as usize];

        self.asm.load64(Reg::Rax, Reg::Rbp, slice_d); // base ptr
        self.load_gp_operand(Reg::Rcx, index)?; // idx

        match elem_ty {
            ScalarType::I8 => {
                self.asm
                    .load8_sx_idx(Reg::Rax, Reg::Rax, Reg::Rcx, Scale::S1, 0);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::U8 | ScalarType::Bool => {
                self.asm
                    .load8_zx_idx(Reg::Rax, Reg::Rax, Reg::Rcx, Scale::S1, 0);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::I16 => {
                self.asm
                    .load16_sx_idx(Reg::Rax, Reg::Rax, Reg::Rcx, Scale::S2, 0);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => {
                self.asm
                    .load16_zx_idx(Reg::Rax, Reg::Rax, Reg::Rcx, Scale::S2, 0);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::I32 => {
                self.asm
                    .load32_sx_idx(Reg::Rax, Reg::Rax, Reg::Rcx, Scale::S4, 0);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::U32 => {
                self.asm
                    .load32_zx_idx(Reg::Rax, Reg::Rax, Reg::Rcx, Scale::S4, 0);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::I64 | ScalarType::U64 | ScalarType::Usize => {
                self.asm
                    .load64_idx(Reg::Rax, Reg::Rax, Reg::Rcx, Scale::S8, 0);
                self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
            }
            ScalarType::F32 => {
                self.asm
                    .movss_load_idx(Xmm::Xmm0, Reg::Rax, Reg::Rcx, Scale::S4, 0);
                self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            }
            ScalarType::F64 => {
                self.asm
                    .movsd_load_idx(Xmm::Xmm0, Reg::Rax, Reg::Rcx, Scale::S8, 0);
                self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0);
            }
            ScalarType::I128 | ScalarType::U128 => {
                self.asm.shl64_imm(Reg::Rcx, 4);
                self.asm.add64(Reg::Rax, Reg::Rcx);
                self.asm.load64(Reg::R8, Reg::Rax, 0);
                self.asm.load64(Reg::R9, Reg::Rax, 8);
                self.asm.store64(Reg::Rbp, dst_d, Reg::R8);
                self.asm.store64(Reg::Rbp, dst_d + 8, Reg::R9);
            }
        }
        Ok(())
    }

    fn emit_slice_store(
        &mut self,
        slice: ValueId,
        index: NirOperand,
        value: NirOperand,
    ) -> Result<(), String> {
        let elem_ty = self.func.value_types[slice.0 as usize]
            .slice_elem()
            .ok_or_else(|| "SliceStore on non-slice".to_string())?;
        let slice_d = self.val_disp[slice.0 as usize];

        self.asm.load64(Reg::Rax, Reg::Rbp, slice_d); // base ptr
        self.load_gp_operand(Reg::Rcx, index)?; // idx

        match elem_ty {
            ScalarType::I8 | ScalarType::U8 | ScalarType::Bool => {
                self.load_gp_operand(Reg::Rdx, value)?;
                self.asm
                    .store8_idx(Reg::Rax, Reg::Rcx, Scale::S1, 0, Reg::Rdx);
            }
            ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => {
                self.load_gp_operand(Reg::Rdx, value)?;
                self.asm
                    .store16_idx(Reg::Rax, Reg::Rcx, Scale::S2, 0, Reg::Rdx);
            }
            ScalarType::I32 | ScalarType::U32 => {
                self.load_gp_operand(Reg::Rdx, value)?;
                self.asm
                    .store32_idx(Reg::Rax, Reg::Rcx, Scale::S4, 0, Reg::Rdx);
            }
            ScalarType::I64 | ScalarType::U64 | ScalarType::Usize => {
                self.load_gp_operand(Reg::Rdx, value)?;
                self.asm
                    .store64_idx(Reg::Rax, Reg::Rcx, Scale::S8, 0, Reg::Rdx);
            }
            ScalarType::F32 => {
                self.load_f32_operand(Xmm::Xmm0, value, Reg::Rdx)?;
                self.asm
                    .movss_store_idx(Reg::Rax, Reg::Rcx, Scale::S4, 0, Xmm::Xmm0);
            }
            ScalarType::F64 => {
                self.load_f64_operand(Xmm::Xmm0, value, Reg::Rdx)?;
                self.asm
                    .movsd_store_idx(Reg::Rax, Reg::Rcx, Scale::S8, 0, Xmm::Xmm0);
            }
            ScalarType::I128 | ScalarType::U128 => {
                self.load_128_operand(Reg::R8, Reg::R9, value)?;
                self.asm.shl64_imm(Reg::Rcx, 4);
                self.asm.add64(Reg::Rax, Reg::Rcx);
                self.asm.store64(Reg::Rax, 0, Reg::R8);
                self.asm.store64(Reg::Rax, 8, Reg::R9);
            }
        }
        Ok(())
    }

    fn emit_prefetch(&mut self, slice: ValueId, index: NirOperand) -> Result<(), String> {
        let elem_ty = self.func.value_types[slice.0 as usize]
            .slice_elem()
            .ok_or_else(|| "Prefetch on non-slice".to_string())?;
        let slice_d = self.val_disp[slice.0 as usize];
        self.asm.load64(Reg::Rax, Reg::Rbp, slice_d);
        self.load_gp_operand(Reg::Rcx, index)?;
        let sz = scalar_size(elem_ty);
        if let Some(scale) = Scale::from_bytes(sz) {
            self.asm.prefetcht0_idx(Reg::Rax, Reg::Rcx, scale, 0);
        } else {
            self.asm.shl64_imm(Reg::Rcx, 4);
            self.asm.add64(Reg::Rax, Reg::Rcx);
            self.asm.prefetcht0(Reg::Rax, 0);
        }
        Ok(())
    }

    fn emit_arena_alloc(
        &mut self,
        dst: ValueId,
        arena: ValueId,
        count: NirOperand,
        align: Option<u16>,
    ) -> Result<(), String> {
        let elem_ty = self.func.value_types[dst.0 as usize]
            .slice_elem()
            .ok_or_else(|| "ArenaAlloc dst is not a slice".to_string())?;
        let elem_sz = scalar_size(elem_ty) as u64;
        let eff_align = u64::from(align.unwrap_or(64).max(1));
        let align_mask = eff_align - 1;

        let arena_d = self.val_disp[arena.0 as usize];
        let dst_d = self.val_disp[dst.0 as usize];

        let zero_lbl = self.asm.create_label();
        let done_lbl = self.asm.create_label();

        // R8 = count
        self.load_gp_operand(Reg::R8, count)?;
        self.asm.test64(Reg::R8, Reg::R8);
        self.asm.jcc(Cond::E, zero_lbl);

        // R9 = arena.ptr, R10 = arena.len, R11 = arena.off
        self.asm.load64(Reg::R9, Reg::Rbp, arena_d);
        self.asm.load64(Reg::R10, Reg::Rbp, arena_d + 8);
        self.asm.load64(Reg::R11, Reg::Rbp, arena_d + 16);

        // pad = (eff_align - ((arena.ptr + arena.off) & align_mask)) & align_mask
        self.asm.mov_rr(Reg::Rcx, Reg::R9);
        self.asm.add64(Reg::Rcx, Reg::R11);
        self.asm.and64_imm(Reg::Rcx, align_mask as i32);
        self.asm.mov_ri64(Reg::Rdx, eff_align);
        self.asm.sub64(Reg::Rdx, Reg::Rcx);
        self.asm.and64_imm(Reg::Rdx, align_mask as i32); // RDX = pad

        // alloc_off = checked_add(arena.off, pad)
        self.asm.add64(Reg::R11, Reg::Rdx); // R11 = alloc_off
        self.asm.jcc(Cond::B, self.default_ret_label); // CF => unsigned overflow

        // alloc_bytes = checked_mul(count, elem_sz)
        self.asm.mov_rr(Reg::Rax, Reg::R8);
        self.asm.mov_ri64(Reg::Rcx, elem_sz);
        self.asm.mul64(Reg::Rcx);
        self.asm.jcc(Cond::O, self.default_ret_label); // RAX = alloc_bytes

        // alloc_end = checked_add(alloc_off, alloc_bytes)
        self.asm.mov_rr(Reg::Rdx, Reg::R11);
        self.asm.add64(Reg::Rdx, Reg::Rax); // RDX = alloc_end
        self.asm.jcc(Cond::B, self.default_ret_label);

        // Check alloc_end <= arena.len
        self.asm.cmp64(Reg::Rdx, Reg::R10);
        self.asm.jcc(Cond::A, self.default_ret_label);

        // Commit: dst.ptr = arena.ptr + alloc_off, dst.len = count, arena.off = alloc_end
        self.asm.add64(Reg::R9, Reg::R11);
        self.asm.store64(Reg::Rbp, dst_d, Reg::R9);
        self.asm.store64(Reg::Rbp, dst_d + 8, Reg::R8);
        self.asm.store64(Reg::Rbp, arena_d + 16, Reg::Rdx);
        self.asm.jmp(done_lbl);

        // Zero-count fast path: dst = (null, 0), arena.off unchanged.
        self.asm.bind_label(zero_lbl);
        self.asm.xor32(Reg::Rax, Reg::Rax);
        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
        self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rax);
        self.asm.bind_label(done_lbl);
        Ok(())
    }

    fn emit_split_mut(
        &mut self,
        src: ValueId,
        mid: NirOperand,
        left: ValueId,
        right: ValueId,
    ) -> Result<(), String> {
        let elem_ty = self.func.value_types[src.0 as usize]
            .slice_elem()
            .ok_or_else(|| "SplitMut on non-slice".to_string())?;
        let elem_sz = scalar_size(elem_ty) as u64;

        let src_d = self.val_disp[src.0 as usize];
        let left_d = self.val_disp[left.0 as usize];
        let right_d = self.val_disp[right.0 as usize];

        self.asm.load64(Reg::R8, Reg::Rbp, src_d); // src_ptr
        self.asm.load64(Reg::R9, Reg::Rbp, src_d + 8); // src_len
        self.load_gp_operand(Reg::Rax, mid)?; // mid
                                              // m = min(mid, src_len)
        self.asm.cmp64(Reg::Rax, Reg::R9);
        self.asm.cmovcc64(Cond::A, Reg::Rax, Reg::R9);

        // left = (src_ptr, m)
        self.asm.store64(Reg::Rbp, left_d, Reg::R8);
        self.asm.store64(Reg::Rbp, left_d + 8, Reg::Rax);

        // right_len = src_len - m
        self.asm.mov_rr(Reg::Rcx, Reg::R9);
        self.asm.sub64(Reg::Rcx, Reg::Rax);

        // right_ptr = src_ptr + m * elem_sz
        self.asm.mov_ri64(Reg::Rdx, elem_sz);
        self.asm.imul64_rr(Reg::Rax, Reg::Rdx);
        self.asm.add64(Reg::R8, Reg::Rax);

        self.asm.store64(Reg::Rbp, right_d, Reg::R8);
        self.asm.store64(Reg::Rbp, right_d + 8, Reg::Rcx);
        Ok(())
    }

    fn emit_col_proj(&mut self, dst: ValueId, table: ValueId, field: &str) -> Result<(), String> {
        let schema_name = match &self.func.value_types[table.0 as usize] {
            NirType::SoaRo(s) | NirType::SoaMut(s) => s.as_str(),
            other => {
                return Err(format!(
                    "ColRo/ColMut on non-SoA type `{}`",
                    other.display_name()
                ));
            }
        };
        let schema = self
            .module
            .schema(schema_name)
            .ok_or_else(|| format!("undefined schema `{schema_name}`"))?;
        let field_idx = schema
            .fields
            .iter()
            .position(|f| f.name == field)
            .ok_or_else(|| format!("unknown field `{field}` on schema `{schema_name}`"))?;

        let tbl_d = self.val_disp[table.0 as usize];
        let dst_d = self.val_disp[dst.0 as usize];
        let len_off = (schema.fields.len() * 8) as i32;

        self.asm
            .load64(Reg::Rax, Reg::Rbp, tbl_d + (field_idx * 8) as i32);
        self.asm.load64(Reg::Rcx, Reg::Rbp, tbl_d + len_off);
        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
        self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rcx);
        Ok(())
    }

    fn emit_own_alloc(
        &mut self,
        dst: ValueId,
        count: NirOperand,
        align: Option<u16>,
    ) -> Result<(), String> {
        let elem_ty = self.func.value_types[dst.0 as usize]
            .slice_elem()
            .ok_or_else(|| "OwnAlloc dst is not Own<T>".to_string())?;
        let elem_sz = scalar_size(elem_ty) as u64;
        let dst_d = self.val_disp[dst.0 as usize];

        self.load_gp_operand(Reg::Rdi, count)?;
        // Save count into dst.len before the call (caller-saved RDI will be clobbered).
        self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdi);
        self.asm.mov_ri64(Reg::Rsi, elem_sz);
        self.asm.mov_ri64(Reg::Rdx, u64::from(align.unwrap_or(0)));
        self.emit_call_rust_helper(runtime::jit_own_alloc as *const () as usize);

        // If count != 0 && ptr == null => OOM early return (frees previous live own<T>s).
        let ok_lbl = self.asm.create_label();
        self.asm.test64(Reg::Rax, Reg::Rax);
        self.asm.jcc(Cond::Ne, ok_lbl);
        self.asm.load64(Reg::Rcx, Reg::Rbp, dst_d + 8);
        self.asm.test64(Reg::Rcx, Reg::Rcx);
        self.asm.jcc(Cond::Ne, self.default_ret_label);

        self.asm.bind_label(ok_lbl);
        self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
        Ok(())
    }

    fn emit_q8_load(
        &mut self,
        dst: ValueId,
        cell_id: u16,
        row: NirOperand,
        col: NirOperand,
    ) -> Result<(), String> {
        let cell = self
            .module
            .cell(cell_id)
            .ok_or_else(|| format!("undefined @Q8 cell ~{cell_id}"))?;
        let rodata_off = *self
            .cell_rodata_offs
            .get(&cell_id)
            .ok_or_else(|| format!("missing rodata offset for cell ~{cell_id}"))?;
        let dst_d = self.val_disp[dst.0 as usize];

        self.load_gp_operand(Reg::Rax, row)?;
        self.asm.mov_ri64(Reg::Rcx, u64::from(cell.cols));
        self.asm.imul64_rr(Reg::Rax, Reg::Rcx);
        self.load_gp_operand(Reg::Rcx, col)?;
        self.asm.add64(Reg::Rax, Reg::Rcx);

        self.asm.lea_rip_rodata(Reg::Rdx, rodata_off);
        self.asm
            .load8_zx_idx(Reg::Rax, Reg::Rdx, Reg::Rax, Scale::S1, 0);
        self.asm.cvtsi2ss32(Xmm::Xmm0, Reg::Rax);

        self.asm.mov_ri32(Reg::Rax, (cell.bias as f32).to_bits());
        self.asm.movd_xmm_r32(Xmm::Xmm1, Reg::Rax);
        self.asm.addss(Xmm::Xmm0, Xmm::Xmm1);

        self.asm.mov_ri32(Reg::Rax, (cell.scale as f32).to_bits());
        self.asm.movd_xmm_r32(Xmm::Xmm1, Reg::Rax);
        self.asm.mulss(Xmm::Xmm0, Xmm::Xmm1);

        self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Internal Function Calls (Full System V AMD64 ABI)
    // ------------------------------------------------------------------------

    fn emit_call(
        &mut self,
        dst: Option<ValueId>,
        callee: &str,
        args: &[NirOperand],
    ) -> Result<(), String> {
        let callee_idx = *self
            .fn_map
            .get(callee)
            .ok_or_else(|| format!("call to undefined function `{callee}`"))?;
        let callee_abi = self.all_abis[callee_idx].clone();
        let callee_label = self.all_fn_labels[callee_idx];
        let callee_param_tys: Vec<NirType> = self.module.functions[callee_idx]
            .params
            .iter()
            .map(|p| p.ty.clone())
            .collect();

        // Allocate 16-byte aligned stack argument area if callee takes stack arguments.
        let aligned_stk = if callee_abi.stack_arg_bytes > 0 {
            align_up(callee_abi.stack_arg_bytes, 16)
        } else {
            0
        };
        let aligned_stk_i32 = i32::try_from(aligned_stk)
            .map_err(|_| format!("stack argument area too large calling `{callee}`"))?;
        if aligned_stk_i32 > 0 {
            self.asm.sub64_imm(Reg::Rsp, aligned_stk_i32);
        }

        // Phase 1: Write ALL stack-passed arguments to `[RSP + stack_off]`.
        for (i, (&arg, passing)) in args.iter().zip(callee_abi.params.iter()).enumerate() {
            match passing {
                ParamPassing::Scalar {
                    ty,
                    loc: ArgLoc::Stack(off),
                } => {
                    self.write_scalar_to_stack(*ty, arg, *off as i32)?;
                }
                ParamPassing::Int128 { lo, hi } => {
                    if let (ArgLoc::Stack(lo_off), ArgLoc::Stack(hi_off)) = (*lo, *hi) {
                        self.load_128_operand(Reg::Rax, Reg::Rdx, arg)?;
                        self.asm.store64(Reg::Rsp, lo_off as i32, Reg::Rax);
                        self.asm.store64(Reg::Rsp, hi_off as i32, Reg::Rdx);
                    }
                }
                ParamPassing::SlicePair { ptr, len } => {
                    let NirOperand::Value(v) = arg else {
                        return Err("slice/arena call argument must be a value".to_string());
                    };
                    let d = self.val_disp[v.0 as usize];
                    let is_arena = callee_param_tys[i] == NirType::Arena;
                    if let ArgLoc::Stack(off) = *ptr {
                        self.asm.load64(Reg::Rax, Reg::Rbp, d);
                        if is_arena {
                            self.asm.load64(Reg::Rcx, Reg::Rbp, d + 16);
                            self.asm.add64(Reg::Rax, Reg::Rcx);
                        }
                        self.asm.store64(Reg::Rsp, off as i32, Reg::Rax);
                    }
                    if let ArgLoc::Stack(off) = *len {
                        self.asm.load64(Reg::Rax, Reg::Rbp, d + 8);
                        if is_arena {
                            self.asm.load64(Reg::Rcx, Reg::Rbp, d + 16);
                            self.asm.sub64(Reg::Rax, Reg::Rcx);
                        }
                        self.asm.store64(Reg::Rsp, off as i32, Reg::Rax);
                    }
                }
                ParamPassing::OwnPair { ptr, len } => {
                    let NirOperand::Value(v) = arg else {
                        return Err("own call argument must be a value".to_string());
                    };
                    let d = self.val_disp[v.0 as usize];
                    if let ArgLoc::Stack(off) = *ptr {
                        self.asm.load64(Reg::Rax, Reg::Rbp, d);
                        self.asm.store64(Reg::Rsp, off as i32, Reg::Rax);
                    }
                    if let ArgLoc::Stack(off) = *len {
                        self.asm.load64(Reg::Rax, Reg::Rbp, d + 8);
                        self.asm.store64(Reg::Rsp, off as i32, Reg::Rax);
                    }
                }
                ParamPassing::SoaCols { col_ptrs, len } => {
                    let NirOperand::Value(v) = arg else {
                        return Err("SoA call argument must be a value".to_string());
                    };
                    let d = self.val_disp[v.0 as usize];
                    for (ci, &loc) in col_ptrs.iter().enumerate() {
                        if let ArgLoc::Stack(off) = loc {
                            self.asm.load64(Reg::Rax, Reg::Rbp, d + (ci * 8) as i32);
                            self.asm.store64(Reg::Rsp, off as i32, Reg::Rax);
                        }
                    }
                    if let ArgLoc::Stack(off) = *len {
                        self.asm
                            .load64(Reg::Rax, Reg::Rbp, d + (col_ptrs.len() * 8) as i32);
                        self.asm.store64(Reg::Rsp, off as i32, Reg::Rax);
                    }
                }
                ParamPassing::ResStack { layout, stack_off } => {
                    let NirOperand::Value(v) = arg else {
                        return Err("Res call argument must be a value".to_string());
                    };
                    let d = self.val_disp[v.0 as usize];
                    let qwords = align_up(layout.size, 8) / 8;
                    for q in 0..qwords {
                        self.asm.load64(Reg::Rax, Reg::Rbp, d + (q * 8) as i32);
                        self.asm
                            .store64(Reg::Rsp, (*stack_off + q * 8) as i32, Reg::Rax);
                    }
                }
                ParamPassing::Scalar { .. } | ParamPassing::ResRegs { .. } => {}
            }
        }

        // Phase 2: Load ALL XMM register arguments (`XMM0..XMM7`).
        for (&arg, passing) in args.iter().zip(callee_abi.params.iter()) {
            match passing {
                ParamPassing::Scalar {
                    ty,
                    loc: ArgLoc::XmmReg(x),
                } => {
                    let xmm = Xmm::SYSV_ARGS[*x as usize];
                    if *ty == ScalarType::F32 {
                        self.load_f32_operand(xmm, arg, Reg::Rax)?;
                    } else {
                        self.load_f64_operand(xmm, arg, Reg::Rax)?;
                    }
                }
                ParamPassing::ResRegs { locs, .. } => {
                    let NirOperand::Value(v) = arg else {
                        return Err("Res call argument must be a value".to_string());
                    };
                    let d = self.val_disp[v.0 as usize];
                    for (eb_idx, &(_, loc)) in locs.iter().enumerate() {
                        if let ArgLoc::XmmReg(x) = loc {
                            self.asm.movsd_load(
                                Xmm::SYSV_ARGS[x as usize],
                                Reg::Rbp,
                                d + (eb_idx * 8) as i32,
                            );
                        }
                    }
                }
                _ => {}
            }
        }

        // Phase 3: Load ALL GP register arguments (`RDI..R9`).
        // STRICT INVARIANT: Only use `RAX, R10, R11` as temporaries here so no GP arg reg is clobbered!
        if callee_abi.has_sret {
            let sret_target_d = match dst {
                Some(v) => self.val_disp[v.0 as usize],
                None => self
                    .discard_sret_disp
                    .expect("discard sret slot must exist"),
            };
            self.asm.lea(Reg::Rdi, Reg::Rbp, sret_target_d);
        }

        let mut moved_owns: Vec<i32> = Vec::new();
        for (i, (&arg, passing)) in args.iter().zip(callee_abi.params.iter()).enumerate() {
            match passing {
                ParamPassing::Scalar {
                    loc: ArgLoc::GpReg(g),
                    ..
                } => {
                    self.load_gp_operand(Reg::SYSV_ARGS[*g as usize], arg)?;
                }
                ParamPassing::Int128 { lo, hi } => {
                    if let (ArgLoc::GpReg(g_lo), ArgLoc::GpReg(g_hi)) = (*lo, *hi) {
                        self.load_128_operand(
                            Reg::SYSV_ARGS[g_lo as usize],
                            Reg::SYSV_ARGS[g_hi as usize],
                            arg,
                        )?;
                    }
                }
                ParamPassing::SlicePair { ptr, len } => {
                    let NirOperand::Value(v) = arg else {
                        return Err("slice/arena call argument must be a value".to_string());
                    };
                    let d = self.val_disp[v.0 as usize];
                    let is_arena = callee_param_tys[i] == NirType::Arena;
                    if let ArgLoc::GpReg(g) = *ptr {
                        self.asm.load64(Reg::R10, Reg::Rbp, d);
                        if is_arena {
                            self.asm.load64(Reg::R11, Reg::Rbp, d + 16);
                            self.asm.add64(Reg::R10, Reg::R11);
                        }
                        self.asm.mov_rr(Reg::SYSV_ARGS[g as usize], Reg::R10);
                    }
                    if let ArgLoc::GpReg(g) = *len {
                        self.asm.load64(Reg::R10, Reg::Rbp, d + 8);
                        if is_arena {
                            self.asm.load64(Reg::R11, Reg::Rbp, d + 16);
                            self.asm.sub64(Reg::R10, Reg::R11);
                        }
                        self.asm.mov_rr(Reg::SYSV_ARGS[g as usize], Reg::R10);
                    }
                }
                ParamPassing::OwnPair { ptr, len } => {
                    let NirOperand::Value(v) = arg else {
                        return Err("own call argument must be a value".to_string());
                    };
                    let d = self.val_disp[v.0 as usize];
                    if let ArgLoc::GpReg(g) = *ptr {
                        self.asm.load64(Reg::SYSV_ARGS[g as usize], Reg::Rbp, d);
                    }
                    if let ArgLoc::GpReg(g) = *len {
                        self.asm.load64(Reg::SYSV_ARGS[g as usize], Reg::Rbp, d + 8);
                    }
                    moved_owns.push(d);
                }
                ParamPassing::SoaCols { col_ptrs, len } => {
                    let NirOperand::Value(v) = arg else {
                        return Err("SoA call argument must be a value".to_string());
                    };
                    let d = self.val_disp[v.0 as usize];
                    for (ci, &loc) in col_ptrs.iter().enumerate() {
                        if let ArgLoc::GpReg(g) = loc {
                            self.asm.load64(
                                Reg::SYSV_ARGS[g as usize],
                                Reg::Rbp,
                                d + (ci * 8) as i32,
                            );
                        }
                    }
                    if let ArgLoc::GpReg(g) = *len {
                        self.asm.load64(
                            Reg::SYSV_ARGS[g as usize],
                            Reg::Rbp,
                            d + (col_ptrs.len() * 8) as i32,
                        );
                    }
                }
                ParamPassing::ResRegs { locs, .. } => {
                    let NirOperand::Value(v) = arg else {
                        return Err("Res call argument must be a value".to_string());
                    };
                    let d = self.val_disp[v.0 as usize];
                    for (eb_idx, &(_, loc)) in locs.iter().enumerate() {
                        if let ArgLoc::GpReg(g) = loc {
                            self.asm.load64(
                                Reg::SYSV_ARGS[g as usize],
                                Reg::Rbp,
                                d + (eb_idx * 8) as i32,
                            );
                        }
                    }
                }
                _ => {}
            }
        }

        // Null out moved `own<T>` pointers in caller's frame (using RAX only, safe!).
        if !moved_owns.is_empty() {
            self.asm.xor32(Reg::Rax, Reg::Rax);
            for d in moved_owns {
                self.asm.store64(Reg::Rbp, d, Reg::Rax);
            }
        }

        // Phase 4: Direct relative call!
        self.asm.call_label(callee_label);

        if aligned_stk_i32 > 0 {
            self.asm.add64_imm(Reg::Rsp, aligned_stk_i32);
        }

        // Phase 5: Store return value into `dst` slot.
        if let Some(dst_v) = dst {
            let dst_d = self.val_disp[dst_v.0 as usize];
            match callee_abi.ret {
                ReturnPassing::Void | ReturnPassing::ResSret(_) => {}
                ReturnPassing::GpScalar(s) => {
                    self.canonicalize_gp(Reg::Rax, s);
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                }
                ReturnPassing::SseScalar(ScalarType::F32) => {
                    self.asm.movss_store(Reg::Rbp, dst_d, Xmm::Xmm0);
                }
                ReturnPassing::SseScalar(_) => {
                    self.asm.movsd_store(Reg::Rbp, dst_d, Xmm::Xmm0);
                }
                ReturnPassing::Int128 | ReturnPassing::OwnPair => {
                    self.asm.store64(Reg::Rbp, dst_d, Reg::Rax);
                    self.asm.store64(Reg::Rbp, dst_d + 8, Reg::Rdx);
                }
                ReturnPassing::ResRegs(layout) => {
                    let StructAbiClass::Regs { count, classes } = layout.abi_class else {
                        unreachable!();
                    };
                    let mut gp_ret = 0usize;
                    let mut xmm_ret = 0usize;
                    for (eb_idx, &cls) in classes[..usize::from(count)].iter().enumerate() {
                        let off = dst_d + (eb_idx * 8) as i32;
                        match cls {
                            EightbyteClass::Integer => {
                                let reg = if gp_ret == 0 { Reg::Rax } else { Reg::Rdx };
                                gp_ret += 1;
                                self.asm.store64(Reg::Rbp, off, reg);
                            }
                            EightbyteClass::Sse => {
                                let xmm = if xmm_ret == 0 { Xmm::Xmm0 } else { Xmm::Xmm1 };
                                xmm_ret += 1;
                                self.asm.movsd_store(Reg::Rbp, off, xmm);
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn write_scalar_to_stack(
        &mut self,
        ty: ScalarType,
        arg: NirOperand,
        rsp_off: i32,
    ) -> Result<(), String> {
        match ty {
            ScalarType::F32 => {
                self.load_f32_operand(Xmm::Xmm0, arg, Reg::Rax)?;
                self.asm.movss_store(Reg::Rsp, rsp_off, Xmm::Xmm0);
            }
            ScalarType::F64 => {
                self.load_f64_operand(Xmm::Xmm0, arg, Reg::Rax)?;
                self.asm.movsd_store(Reg::Rsp, rsp_off, Xmm::Xmm0);
            }
            _ => {
                self.load_gp_operand(Reg::Rax, arg)?;
                self.asm.store64(Reg::Rsp, rsp_off, Reg::Rax);
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Portable Fixed-Width SIMD Vector Operations (`vec<T, Lanes>`)
    // ------------------------------------------------------------------------

    fn vec_spec_of(&self, v: ValueId) -> Result<(ScalarType, u16), String> {
        match self.func.value_types[v.0 as usize] {
            NirType::Vec(elem, lanes) => Ok((elem, lanes)),
            ref other => Err(format!(
                "expected SIMD vector type, got `{}`",
                other.display_name()
            )),
        }
    }

    fn load_lane_idx(&mut self, base: Reg, idx: Reg, elem: ScalarType, dst_gp: Reg, dst_xmm: Xmm) {
        let scale = Scale::from_bytes(scalar_size(elem)).expect("valid SIMD lane scale");
        match elem {
            ScalarType::I8 => self.asm.load8_sx_idx(dst_gp, base, idx, scale, 0),
            ScalarType::U8 => self.asm.load8_zx_idx(dst_gp, base, idx, scale, 0),
            ScalarType::I16 => self.asm.load16_sx_idx(dst_gp, base, idx, scale, 0),
            ScalarType::U16 => self.asm.load16_zx_idx(dst_gp, base, idx, scale, 0),
            ScalarType::I32 => self.asm.load32_sx_idx(dst_gp, base, idx, scale, 0),
            ScalarType::U32 => self.asm.load32_zx_idx(dst_gp, base, idx, scale, 0),
            ScalarType::I64 | ScalarType::U64 => self.asm.load64_idx(dst_gp, base, idx, scale, 0),
            ScalarType::F32 => self.asm.movss_load_idx(dst_xmm, base, idx, scale, 0),
            ScalarType::F64 => self.asm.movsd_load_idx(dst_xmm, base, idx, scale, 0),
            _ => unreachable!("invalid SIMD lane type"),
        }
    }

    fn store_lane_idx(&mut self, base: Reg, idx: Reg, elem: ScalarType, src_gp: Reg, src_xmm: Xmm) {
        let scale = Scale::from_bytes(scalar_size(elem)).expect("valid SIMD lane scale");
        match elem {
            ScalarType::I8 | ScalarType::U8 => self.asm.store8_idx(base, idx, scale, 0, src_gp),
            ScalarType::I16 | ScalarType::U16 => self.asm.store16_idx(base, idx, scale, 0, src_gp),
            ScalarType::I32 | ScalarType::U32 => self.asm.store32_idx(base, idx, scale, 0, src_gp),
            ScalarType::I64 | ScalarType::U64 => self.asm.store64_idx(base, idx, scale, 0, src_gp),
            ScalarType::F32 => self.asm.movss_store_idx(base, idx, scale, 0, src_xmm),
            ScalarType::F64 => self.asm.movsd_store_idx(base, idx, scale, 0, src_xmm),
            _ => unreachable!("invalid SIMD lane type"),
        }
    }

    fn emit_v_splat(&mut self, dst: ValueId, value: NirOperand) -> Result<(), String> {
        let (elem, lanes) = self.vec_spec_of(dst)?;
        let dst_d = self.val_disp[dst.0 as usize];
        match elem {
            ScalarType::F32 => self.load_f32_operand(Xmm::Xmm0, value, Reg::Rax)?,
            ScalarType::F64 => self.load_f64_operand(Xmm::Xmm0, value, Reg::Rax)?,
            _ => self.load_gp_operand(Reg::Rax, value)?,
        }
        self.asm.lea(Reg::R8, Reg::Rbp, dst_d);
        self.asm.xor32(Reg::R9, Reg::R9);
        let loop_lbl = self.asm.create_label();
        self.asm.bind_label(loop_lbl);
        self.store_lane_idx(Reg::R8, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);
        self.asm.add64_imm(Reg::R9, 1);
        self.asm.cmp64_imm(Reg::R9, i32::from(lanes));
        self.asm.jcc(Cond::B, loop_lbl);
        Ok(())
    }

    fn emit_v_load(
        &mut self,
        dst: ValueId,
        slice: ValueId,
        index: NirOperand,
    ) -> Result<(), String> {
        let (elem, lanes) = self.vec_spec_of(dst)?;
        let elem_sz = scalar_size(elem) as u64;
        let slice_d = self.val_disp[slice.0 as usize];
        let dst_d = self.val_disp[dst.0 as usize];

        self.asm.load64(Reg::R10, Reg::Rbp, slice_d);
        self.load_gp_operand(Reg::Rax, index)?;
        self.asm.mov_ri64(Reg::Rcx, elem_sz);
        self.asm.imul64_rr(Reg::Rax, Reg::Rcx);
        self.asm.add64(Reg::R10, Reg::Rax); // R10 = &slice[index]
        self.asm.lea(Reg::R8, Reg::Rbp, dst_d); // R8 = &dst[0]

        self.asm.xor32(Reg::R9, Reg::R9);
        let loop_lbl = self.asm.create_label();
        self.asm.bind_label(loop_lbl);
        self.load_lane_idx(Reg::R10, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);
        self.store_lane_idx(Reg::R8, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);
        self.asm.add64_imm(Reg::R9, 1);
        self.asm.cmp64_imm(Reg::R9, i32::from(lanes));
        self.asm.jcc(Cond::B, loop_lbl);
        Ok(())
    }

    fn emit_v_store(
        &mut self,
        slice: ValueId,
        index: NirOperand,
        value: NirOperand,
    ) -> Result<(), String> {
        let NirOperand::Value(val_v) = value else {
            return Err("VStore value must be a SIMD register".to_string());
        };
        let (elem, lanes) = self.vec_spec_of(val_v)?;
        let elem_sz = scalar_size(elem) as u64;
        let slice_d = self.val_disp[slice.0 as usize];
        let val_d = self.val_disp[val_v.0 as usize];

        self.asm.load64(Reg::R8, Reg::Rbp, slice_d);
        self.load_gp_operand(Reg::Rax, index)?;
        self.asm.mov_ri64(Reg::Rcx, elem_sz);
        self.asm.imul64_rr(Reg::Rax, Reg::Rcx);
        self.asm.add64(Reg::R8, Reg::Rax); // R8 = &slice[index]
        self.asm.lea(Reg::R10, Reg::Rbp, val_d); // R10 = &val[0]

        self.asm.xor32(Reg::R9, Reg::R9);
        let loop_lbl = self.asm.create_label();
        self.asm.bind_label(loop_lbl);
        self.load_lane_idx(Reg::R10, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);
        self.store_lane_idx(Reg::R8, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);
        self.asm.add64_imm(Reg::R9, 1);
        self.asm.cmp64_imm(Reg::R9, i32::from(lanes));
        self.asm.jcc(Cond::B, loop_lbl);
        Ok(())
    }

    fn emit_v_binop(
        &mut self,
        dst: ValueId,
        op: SimdBinOp,
        lhs: NirOperand,
        rhs: NirOperand,
    ) -> Result<(), String> {
        let (NirOperand::Value(lv), NirOperand::Value(rv)) = (lhs, rhs) else {
            return Err("VBinOp operands must be SIMD values".to_string());
        };
        let (elem, lanes) = self.vec_spec_of(dst)?;
        self.asm
            .lea(Reg::R8, Reg::Rbp, self.val_disp[dst.0 as usize]);
        self.asm
            .lea(Reg::R10, Reg::Rbp, self.val_disp[lv.0 as usize]);
        self.asm
            .lea(Reg::R11, Reg::Rbp, self.val_disp[rv.0 as usize]);
        self.asm.xor32(Reg::R9, Reg::R9);

        let loop_lbl = self.asm.create_label();
        self.asm.bind_label(loop_lbl);
        self.load_lane_idx(Reg::R10, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);
        self.load_lane_idx(Reg::R11, Reg::R9, elem, Reg::Rcx, Xmm::Xmm1);

        if elem == ScalarType::F32 {
            match op {
                SimdBinOp::Add => self.asm.addss(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Sub => self.asm.subss(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Mul => self.asm.mulss(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Div => self.asm.divss(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Min => self.asm.minss(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Max => self.asm.maxss(Xmm::Xmm0, Xmm::Xmm1),
                _ => return Err(format!("invalid float SIMD op `{}`", op.name())),
            }
        } else if elem == ScalarType::F64 {
            match op {
                SimdBinOp::Add => self.asm.addsd(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Sub => self.asm.subsd(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Mul => self.asm.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Div => self.asm.divsd(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Min => self.asm.minsd(Xmm::Xmm0, Xmm::Xmm1),
                SimdBinOp::Max => self.asm.maxsd(Xmm::Xmm0, Xmm::Xmm1),
                _ => return Err(format!("invalid float SIMD op `{}`", op.name())),
            }
        } else {
            let is_signed = elem.is_signed_int();
            match op {
                SimdBinOp::Add => self.asm.add64(Reg::Rax, Reg::Rcx),
                SimdBinOp::Sub => self.asm.sub64(Reg::Rax, Reg::Rcx),
                SimdBinOp::Mul => self.asm.imul64_rr(Reg::Rax, Reg::Rcx),
                SimdBinOp::Div => {
                    // Save R8 before `emit_safe_int_div_rem` (which uses R8 for i64::MIN).
                    self.asm.mov_rr(Reg::Rsi, Reg::R8);
                    self.emit_safe_int_div_rem(elem, false);
                    self.asm.mov_rr(Reg::R8, Reg::Rsi);
                }
                SimdBinOp::Min => {
                    self.asm.cmp64(Reg::Rax, Reg::Rcx);
                    self.asm.cmovcc64(
                        if is_signed { Cond::G } else { Cond::A },
                        Reg::Rax,
                        Reg::Rcx,
                    );
                }
                SimdBinOp::Max => {
                    self.asm.cmp64(Reg::Rax, Reg::Rcx);
                    self.asm.cmovcc64(
                        if is_signed { Cond::L } else { Cond::B },
                        Reg::Rax,
                        Reg::Rcx,
                    );
                }
                SimdBinOp::And => self.asm.and64(Reg::Rax, Reg::Rcx),
                SimdBinOp::Or => self.asm.or64(Reg::Rax, Reg::Rcx),
                SimdBinOp::Xor => self.asm.xor64(Reg::Rax, Reg::Rcx),
            }
        }

        self.store_lane_idx(Reg::R8, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);
        self.asm.add64_imm(Reg::R9, 1);
        self.asm.cmp64_imm(Reg::R9, i32::from(lanes));
        self.asm.jcc(Cond::B, loop_lbl);
        Ok(())
    }

    fn emit_v_fma(
        &mut self,
        dst: ValueId,
        a: NirOperand,
        b: NirOperand,
        c: NirOperand,
    ) -> Result<(), String> {
        let (NirOperand::Value(av), NirOperand::Value(bv), NirOperand::Value(cv)) = (a, b, c)
        else {
            return Err("VFma operands must be SIMD values".to_string());
        };
        let (elem, lanes) = self.vec_spec_of(dst)?;
        self.asm
            .lea(Reg::R8, Reg::Rbp, self.val_disp[dst.0 as usize]);
        self.asm
            .lea(Reg::R10, Reg::Rbp, self.val_disp[av.0 as usize]);
        self.asm
            .lea(Reg::R11, Reg::Rbp, self.val_disp[bv.0 as usize]);
        self.asm
            .lea(Reg::Rdi, Reg::Rbp, self.val_disp[cv.0 as usize]);
        self.asm.xor32(Reg::R9, Reg::R9);

        let loop_lbl = self.asm.create_label();
        self.asm.bind_label(loop_lbl);
        self.load_lane_idx(Reg::R10, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);
        self.load_lane_idx(Reg::R11, Reg::R9, elem, Reg::Rcx, Xmm::Xmm1);
        self.load_lane_idx(Reg::Rdi, Reg::R9, elem, Reg::Rdx, Xmm::Xmm2);
        match elem {
            ScalarType::F32 => {
                self.asm.mulss(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.addss(Xmm::Xmm0, Xmm::Xmm2);
            }
            ScalarType::F64 => {
                self.asm.mulsd(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.addsd(Xmm::Xmm0, Xmm::Xmm2);
            }
            _ => {
                self.asm.imul64_rr(Reg::Rax, Reg::Rcx);
                self.asm.add64(Reg::Rax, Reg::Rdx);
            }
        }
        self.store_lane_idx(Reg::R8, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);
        self.asm.add64_imm(Reg::R9, 1);
        self.asm.cmp64_imm(Reg::R9, i32::from(lanes));
        self.asm.jcc(Cond::B, loop_lbl);
        Ok(())
    }

    fn emit_v_cmp(
        &mut self,
        dst: ValueId,
        op: SimdCmpOp,
        lhs: NirOperand,
        rhs: NirOperand,
    ) -> Result<(), String> {
        let (NirOperand::Value(lv), NirOperand::Value(rv)) = (lhs, rhs) else {
            return Err("VCmp operands must be SIMD values".to_string());
        };
        let (src_elem, lanes) = self.vec_spec_of(lv)?;
        let (mask_elem, _) = self.vec_spec_of(dst)?;
        let cmp_op = match op {
            SimdCmpOp::Lt => CmpOp::Lt,
            SimdCmpOp::Le => CmpOp::Le,
            SimdCmpOp::Eq => CmpOp::Eq,
            SimdCmpOp::Gt => CmpOp::Gt,
        };

        self.asm
            .lea(Reg::R8, Reg::Rbp, self.val_disp[dst.0 as usize]);
        self.asm
            .lea(Reg::R10, Reg::Rbp, self.val_disp[lv.0 as usize]);
        self.asm
            .lea(Reg::R11, Reg::Rbp, self.val_disp[rv.0 as usize]);
        self.asm.xor32(Reg::R9, Reg::R9);

        let loop_lbl = self.asm.create_label();
        self.asm.bind_label(loop_lbl);
        self.load_lane_idx(Reg::R10, Reg::R9, src_elem, Reg::Rax, Xmm::Xmm0);
        self.load_lane_idx(Reg::R11, Reg::R9, src_elem, Reg::Rcx, Xmm::Xmm1);

        if src_elem == ScalarType::F32 {
            self.emit_float_cmp_to_rax(true, cmp_op);
        } else if src_elem == ScalarType::F64 {
            self.emit_float_cmp_to_rax(false, cmp_op);
        } else {
            self.asm.cmp64(Reg::Rax, Reg::Rcx);
            let cond = match (src_elem.is_signed_int(), cmp_op) {
                (_, CmpOp::Eq) => Cond::E,
                (true, CmpOp::Lt) => Cond::L,
                (true, CmpOp::Le) => Cond::Le,
                (true, CmpOp::Gt) => Cond::G,
                (false, CmpOp::Lt) => Cond::B,
                (false, CmpOp::Le) => Cond::Be,
                (false, CmpOp::Gt) => Cond::A,
                _ => unreachable!(),
            };
            self.asm.setcc(cond, Reg::Rax);
            self.asm.movzx64_r8(Reg::Rax, Reg::Rax);
        }
        // Convert 0/1 boolean into 0/-1 all-ones lane mask!
        self.asm.neg64(Reg::Rax);
        self.store_lane_idx(Reg::R8, Reg::R9, mask_elem, Reg::Rax, Xmm::Xmm0);
        self.asm.add64_imm(Reg::R9, 1);
        self.asm.cmp64_imm(Reg::R9, i32::from(lanes));
        self.asm.jcc(Cond::B, loop_lbl);
        Ok(())
    }

    fn emit_v_select(
        &mut self,
        dst: ValueId,
        mask: NirOperand,
        on_true: NirOperand,
        on_false: NirOperand,
    ) -> Result<(), String> {
        let (NirOperand::Value(mv), NirOperand::Value(tv), NirOperand::Value(fv)) =
            (mask, on_true, on_false)
        else {
            return Err("VSelect operands must be SIMD values".to_string());
        };
        let (elem, lanes) = self.vec_spec_of(dst)?;
        let (mask_elem, _) = self.vec_spec_of(mv)?;

        self.asm
            .lea(Reg::R8, Reg::Rbp, self.val_disp[dst.0 as usize]);
        self.asm
            .lea(Reg::Rdi, Reg::Rbp, self.val_disp[mv.0 as usize]);
        self.asm
            .lea(Reg::R10, Reg::Rbp, self.val_disp[tv.0 as usize]);
        self.asm
            .lea(Reg::R11, Reg::Rbp, self.val_disp[fv.0 as usize]);
        self.asm.xor32(Reg::R9, Reg::R9);

        let loop_lbl = self.asm.create_label();
        self.asm.bind_label(loop_lbl);
        self.load_lane_idx(Reg::Rdi, Reg::R9, mask_elem, Reg::Rdx, Xmm::Xmm2);
        // Load raw bits of on_false into RAX and on_true into RCX (works for both int and float!).
        let raw_elem = match scalar_size(elem) {
            1 => ScalarType::U8,
            2 => ScalarType::U16,
            4 => ScalarType::U32,
            _ => ScalarType::U64,
        };
        self.load_lane_idx(Reg::R11, Reg::R9, raw_elem, Reg::Rax, Xmm::Xmm0);
        self.load_lane_idx(Reg::R10, Reg::R9, raw_elem, Reg::Rcx, Xmm::Xmm1);
        self.asm.test64(Reg::Rdx, Reg::Rdx);
        self.asm.cmovcc64(Cond::Ne, Reg::Rax, Reg::Rcx);
        self.store_lane_idx(Reg::R8, Reg::R9, raw_elem, Reg::Rax, Xmm::Xmm0);

        self.asm.add64_imm(Reg::R9, 1);
        self.asm.cmp64_imm(Reg::R9, i32::from(lanes));
        self.asm.jcc(Cond::B, loop_lbl);
        Ok(())
    }

    fn emit_v_reduce(
        &mut self,
        dst: ValueId,
        op: SimdReduceOp,
        vec: NirOperand,
    ) -> Result<(), String> {
        let NirOperand::Value(vv) = vec else {
            return Err("VReduce operand must be a SIMD value".to_string());
        };
        let (elem, lanes) = self.vec_spec_of(vv)?;
        let dst_d = self.val_disp[dst.0 as usize];

        self.asm
            .lea(Reg::R10, Reg::Rbp, self.val_disp[vv.0 as usize]);
        self.asm.xor32(Reg::R9, Reg::R9);
        self.load_lane_idx(Reg::R10, Reg::R9, elem, Reg::Rax, Xmm::Xmm0);

        if lanes > 1 {
            self.asm.mov_ri64(Reg::R9, 1);

            let loop_lbl = self.asm.create_label();
            self.asm.bind_label(loop_lbl);
            self.load_lane_idx(Reg::R10, Reg::R9, elem, Reg::Rcx, Xmm::Xmm1);
            match elem {
                ScalarType::F32 => match op {
                    SimdReduceOp::Add => self.asm.addss(Xmm::Xmm0, Xmm::Xmm1),
                    SimdReduceOp::Max => self.asm.maxss(Xmm::Xmm0, Xmm::Xmm1),
                    SimdReduceOp::Min => self.asm.minss(Xmm::Xmm0, Xmm::Xmm1),
                },
                ScalarType::F64 => match op {
                    SimdReduceOp::Add => self.asm.addsd(Xmm::Xmm0, Xmm::Xmm1),
                    SimdReduceOp::Max => self.asm.maxsd(Xmm::Xmm0, Xmm::Xmm1),
                    SimdReduceOp::Min => self.asm.minsd(Xmm::Xmm0, Xmm::Xmm1),
                },
                _ => {
                    let is_signed = elem.is_signed_int();
                    match op {
                        SimdReduceOp::Add => {
                            self.asm.add64(Reg::Rax, Reg::Rcx);
                            self.canonicalize_gp(Reg::Rax, elem);
                        }
                        SimdReduceOp::Max => {
                            self.asm.cmp64(Reg::Rax, Reg::Rcx);
                            self.asm.cmovcc64(
                                if is_signed { Cond::L } else { Cond::B },
                                Reg::Rax,
                                Reg::Rcx,
                            );
                        }
                        SimdReduceOp::Min => {
                            self.asm.cmp64(Reg::Rax, Reg::Rcx);
                            self.asm.cmovcc64(
                                if is_signed { Cond::G } else { Cond::A },
                                Reg::Rax,
                                Reg::Rcx,
                            );
                        }
                    }
                }
            }
            self.asm.add64_imm(Reg::R9, 1);
            self.asm.cmp64_imm(Reg::R9, i32::from(lanes));
            self.asm.jcc(Cond::B, loop_lbl);
        }

        self.store_loaded_scalar_to_val(dst_d, elem);
        Ok(())
    }

    fn emit_v_extract(&mut self, dst: ValueId, vec: NirOperand, lane: u16) -> Result<(), String> {
        let NirOperand::Value(vv) = vec else {
            return Err("VExtract operand must be a SIMD value".to_string());
        };
        let (elem, _) = self.vec_spec_of(vv)?;
        let elem_sz = scalar_size(elem);
        let src_off = self.val_disp[vv.0 as usize] + (usize::from(lane) * elem_sz) as i32;
        let dst_d = self.val_disp[dst.0 as usize];
        self.load_exact_scalar_field(Reg::Rbp, src_off, elem);
        self.store_loaded_scalar_to_val(dst_d, elem);
        Ok(())
    }

    fn emit_v_shuffle(
        &mut self,
        dst: ValueId,
        lhs: NirOperand,
        rhs: NirOperand,
        indices: &[u16],
    ) -> Result<(), String> {
        let (NirOperand::Value(lv), NirOperand::Value(rv)) = (lhs, rhs) else {
            return Err("VShuffle operands must be SIMD values".to_string());
        };
        let (elem, lanes) = self.vec_spec_of(dst)?;
        let elem_sz = scalar_size(elem);
        let raw_ty = match elem_sz {
            1 => ScalarType::U8,
            2 => ScalarType::U16,
            4 => ScalarType::U32,
            _ => ScalarType::U64,
        };
        let dst_d = self.val_disp[dst.0 as usize];
        let lhs_d = self.val_disp[lv.0 as usize];
        let rhs_d = self.val_disp[rv.0 as usize];

        for (out_lane, &idx) in indices.iter().enumerate() {
            let src_off = if idx < lanes {
                lhs_d + (usize::from(idx) * elem_sz) as i32
            } else {
                rhs_d + (usize::from(idx - lanes) * elem_sz) as i32
            };
            self.load_exact_scalar_field(Reg::Rbp, src_off, raw_ty);
            self.store_exact_scalar_field(Reg::Rbp, dst_d + (out_lane * elem_sz) as i32, raw_ty);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // CFG Terminators
    // ------------------------------------------------------------------------

    fn emit_terminator(
        &mut self,
        term: &NirTerminator,
        next_bb: Option<u32>,
    ) -> Result<(), String> {
        match term {
            NirTerminator::Jump(target) => {
                if next_bb != Some(target.0) {
                    self.asm.jmp(self.bb_labels[target.0 as usize]);
                }
            }
            NirTerminator::CondBranch {
                cond,
                then_bb,
                else_bb,
            } => {
                let cond_ty = self.operand_scalar_ty(*cond)?;
                if cond_ty == ScalarType::F64 {
                    self.load_f64_operand(Xmm::Xmm0, *cond, Reg::Rax)?;
                    self.asm.xorpd(Xmm::Xmm1, Xmm::Xmm1);
                    self.emit_float_cmp_to_rax(false, CmpOp::Ne);
                } else if cond_ty == ScalarType::F32 {
                    self.load_f32_operand(Xmm::Xmm0, *cond, Reg::Rax)?;
                    self.asm.xorps(Xmm::Xmm1, Xmm::Xmm1);
                    self.emit_float_cmp_to_rax(true, CmpOp::Ne);
                } else {
                    self.load_gp_operand(Reg::Rax, *cond)?;
                }
                self.asm.test64(Reg::Rax, Reg::Rax);

                let then_lbl = self.bb_labels[then_bb.0 as usize];
                let else_lbl = self.bb_labels[else_bb.0 as usize];
                if next_bb == Some(else_bb.0) {
                    self.asm.jcc(Cond::Ne, then_lbl);
                } else if next_bb == Some(then_bb.0) {
                    self.asm.jcc(Cond::E, else_lbl);
                } else {
                    self.asm.jcc(Cond::Ne, then_lbl);
                    self.asm.jmp(else_lbl);
                }
            }
            NirTerminator::Return(opt_op) => {
                if let Some(op) = opt_op {
                    match self.abi.ret {
                        ReturnPassing::Void => {}
                        ReturnPassing::GpScalar(s) => {
                            self.load_gp_operand(Reg::Rax, *op)?;
                            self.canonicalize_gp(Reg::Rax, s);
                        }
                        ReturnPassing::SseScalar(ScalarType::F32) => {
                            self.load_f32_operand(Xmm::Xmm0, *op, Reg::Rax)?;
                        }
                        ReturnPassing::SseScalar(_) => {
                            self.load_f64_operand(Xmm::Xmm0, *op, Reg::Rax)?;
                        }
                        ReturnPassing::Int128 => {
                            self.load_128_operand(Reg::Rax, Reg::Rdx, *op)?;
                        }
                        ReturnPassing::OwnPair => {
                            let NirOperand::Value(v) = op else {
                                return Err("Return of Own must be a value".to_string());
                            };
                            let d = self.val_disp[v.0 as usize];
                            self.asm.load64(Reg::Rax, Reg::Rbp, d);
                            self.asm.load64(Reg::Rdx, Reg::Rbp, d + 8);
                        }
                        ReturnPassing::ResRegs(layout) => {
                            let NirOperand::Value(v) = op else {
                                return Err("Return of Res must be a value".to_string());
                            };
                            let d = self.val_disp[v.0 as usize];
                            let StructAbiClass::Regs { count, classes } = layout.abi_class else {
                                unreachable!();
                            };
                            let mut gp_ret = 0usize;
                            let mut xmm_ret = 0usize;
                            for (eb_idx, &cls) in classes[..usize::from(count)].iter().enumerate() {
                                let off = d + (eb_idx * 8) as i32;
                                match cls {
                                    EightbyteClass::Integer => {
                                        let reg = if gp_ret == 0 { Reg::Rax } else { Reg::Rdx };
                                        gp_ret += 1;
                                        self.asm.load64(reg, Reg::Rbp, off);
                                    }
                                    EightbyteClass::Sse => {
                                        let xmm = if xmm_ret == 0 { Xmm::Xmm0 } else { Xmm::Xmm1 };
                                        xmm_ret += 1;
                                        self.asm.movsd_load(xmm, Reg::Rbp, off);
                                    }
                                }
                            }
                        }
                        ReturnPassing::ResSret(layout) => {
                            let NirOperand::Value(v) = op else {
                                return Err("Return of Res must be a value".to_string());
                            };
                            let d = self.val_disp[v.0 as usize];
                            let sret_d = self.sret_disp.expect("sret slot must exist");
                            self.asm.load64(Reg::Rdi, Reg::Rbp, sret_d);
                            let qwords = align_up(layout.size, 8) / 8;
                            for q in 0..qwords {
                                let off = (q * 8) as i32;
                                self.asm.load64(Reg::Rax, Reg::Rbp, d + off);
                                self.asm.store64(Reg::Rdi, off, Reg::Rax);
                            }
                            self.asm.mov_rr(Reg::Rax, Reg::Rdi);
                        }
                    }
                }
                self.emit_epilogue_ret();
            }
            NirTerminator::Unreachable => {
                self.asm.ud2();
            }
        }
        Ok(())
    }
}
