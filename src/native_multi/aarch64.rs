//! Zero-LLVM Pure-Rust ARMv8-A (`aarch64`) + 128-Bit NEON Machine-Code Compiler
//! and Bit-Exact ARM64 ISA Verification Emulator.
//!
//! Compiles formally verified `!N2` (and lowered `!N3`) [`SysModule`]s directly into
//! authentic 32-bit fixed-width little-endian ARMv8-A + NEON machine code with zero
//! external compiler or assembler dependencies:
//! - Full AAPCS64 calling convention (`x0..x7`, `v0..v7`, 16-byte stack alignment)
//! - Auto-vectorizes `f32` `reduce_add` dot-product & sum kernels into 4-wide 128-bit
//!   NEON loops (`ldr q`, `fmla v.4s`, `fadd v.4s`, `faddp v.4s`) + scalar tail
//! - Includes [`Aarch64Emulator`], a strict bit-level ARMv8-A + NEON decoder/executor
//!   that verifies emitted `.text` machine code directly from ELF64/Mach-O/PE binaries.

use std::collections::HashMap;
use std::time::Instant;

use crate::sys::ast::{
    BinAluOp, CmpOp, Function, Operand, ReduceKind, Rhs, ScalarType, Stmt, SysModule, SysType,
    UnaryAluOp,
};
use crate::sys::{parse_sys_noe, verify_sys_module};

/// Compiled function symbol inside a native machine-code buffer.
#[derive(Debug, Clone)]
pub struct CompiledSymbol {
    pub name: String,
    pub offset: usize,
    pub size: usize,
}

/// Raw native machine code + `.rodata` + exported symbol table.
#[derive(Debug, Clone)]
pub struct CompiledNativeCode {
    pub code: Vec<u8>,
    pub rodata: Vec<u8>,
    pub symbols: Vec<CompiledSymbol>,
    pub neon_insts: usize,
    pub compile_us: u64,
}

impl CompiledNativeCode {
    pub fn fn_offset(&self, name: &str) -> Option<usize> {
        self.symbols
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.offset)
    }
}

/// Parses, formally verifies (`verify_sys_module`), and compiles `!N2` source directly
/// into ARMv8-A + 128-bit NEON machine code.
pub fn compile_n2_aarch64(n2_src: &str) -> Result<CompiledNativeCode, String> {
    let t0 = Instant::now();
    let module = parse_sys_noe(n2_src).map_err(|e| e.to_string())?;
    verify_sys_module(&module).map_err(|e| e.to_string())?;
    let mut out = compile_sys_module_aarch64(&module)?;
    out.compile_us = t0.elapsed().as_micros() as u64;
    Ok(out)
}

/// Compiles a verified [`SysModule`] into ARMv8-A + 128-bit NEON machine code.
pub fn compile_sys_module_aarch64(module: &SysModule) -> Result<CompiledNativeCode, String> {
    let t0 = Instant::now();
    let mut asm = Aarch64Asm::new();
    let mut rodata = Vec::new();
    let mut symbols = Vec::with_capacity(module.functions.len());

    // Pre-create labels for every function so internal calls can target `bl rel26`.
    let mut fn_labels: HashMap<String, usize> = HashMap::with_capacity(module.functions.len());
    for f in &module.functions {
        fn_labels.insert(f.name.clone(), asm.new_label());
    }

    // Store any `@Q8` weight tables in `.rodata` (64-byte aligned).
    for cell in &module.cells {
        while (rodata.len() & 63) != 0 {
            rodata.push(0);
        }
        rodata.extend_from_slice(&cell.weights);
    }

    for func in &module.functions {
        asm.align16();
        let start = asm.pos();
        let lbl = fn_labels[&func.name];
        asm.bind_label(lbl);
        emit_function(func, &fn_labels, &mut asm)?;
        let end = asm.pos();
        symbols.push(CompiledSymbol {
            name: func.name.clone(),
            offset: start,
            size: end - start,
        });
    }

    let neon_insts = asm.neon_insts;
    let code = asm.finish()?;
    Ok(CompiledNativeCode {
        code,
        rodata,
        symbols,
        neon_insts,
        compile_us: t0.elapsed().as_micros() as u64,
    })
}

// =============================================================================
// ARMv8-A + 128-bit NEON Machine-Code Assembler
// =============================================================================

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
enum Cond {
    Eq = 0x0,
    Ne = 0x1,
    Cs = 0x2, // unsigned >= (HS)
    Cc = 0x3, // unsigned <  (LO)
    Hi = 0x8, // unsigned >
    Ls = 0x9, // unsigned <=
    Ge = 0xA, // signed >=
    Lt = 0xB, // signed <
    Gt = 0xC, // signed >
    Le = 0xD, // signed <=
}

impl Cond {
    fn invert(self) -> u32 {
        (self as u32) ^ 1
    }
}

#[derive(Debug, Clone, Copy)]
enum FixupKind {
    B26,
    Bl26,
    BCond19(u32),
    Cbz19(u32),
}

struct Aarch64Asm {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize, FixupKind)>,
    neon_insts: usize,
}

impl Aarch64Asm {
    fn new() -> Self {
        Self {
            words: Vec::with_capacity(512),
            labels: Vec::new(),
            fixups: Vec::new(),
            neon_insts: 0,
        }
    }

    fn pos(&self) -> usize {
        self.words.len() * 4
    }

    fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    fn emit_neon(&mut self, word: u32) {
        self.neon_insts += 1;
        self.words.push(word);
    }

    fn align16(&mut self) {
        while (self.pos() & 15) != 0 {
            self.emit(0xD503_201F); // NOP
        }
    }

    fn new_label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }

    fn bind_label(&mut self, id: usize) {
        self.labels[id] = Some(self.words.len());
    }

    // --- Prologue / Epilogue / Stack ---
    fn stp_pre(&mut self, rt1: u32, rt2: u32, rn: u32, imm7_words: i32) {
        let imm7 = (imm7_words as u32) & 0x7F;
        self.emit(0xA980_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1);
    }

    fn ldp_post(&mut self, rt1: u32, rt2: u32, rn: u32, imm7_words: i32) {
        let imm7 = (imm7_words as u32) & 0x7F;
        self.emit(0xA8C0_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1);
    }

    fn add_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.emit(0x9100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd);
    }

    fn sub_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.emit(0xD100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd);
    }

    // --- GP Register ALU ---
    fn mov_imm64(&mut self, rd: u32, val: u64) {
        let p0 = (val & 0xFFFF) as u32;
        let p1 = ((val >> 16) & 0xFFFF) as u32;
        let p2 = ((val >> 32) & 0xFFFF) as u32;
        let p3 = ((val >> 48) & 0xFFFF) as u32;
        self.emit(0xD280_0000 | (p0 << 5) | rd); // MOVZ Xd, #p0
        if p1 != 0 {
            self.emit(0xF2A0_0000 | (p1 << 5) | rd); // MOVK Xd, #p1, LSL #16
        }
        if p2 != 0 {
            self.emit(0xF2C0_0000 | (p2 << 5) | rd); // MOVK Xd, #p2, LSL #32
        }
        if p3 != 0 {
            self.emit(0xF2E0_0000 | (p3 << 5) | rd); // MOVK Xd, #p3, LSL #48
        }
    }

    fn add_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x8B00_0000 | (rm << 16) | (rn << 5) | rd);
    }

    fn sub_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xCB00_0000 | (rm << 16) | (rn << 5) | rd);
    }

    fn mul_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9B00_7C00 | (rm << 16) | (rn << 5) | rd);
    }

    fn sdiv_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9AC0_0C00 | (rm << 16) | (rn << 5) | rd);
    }

    fn udiv_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9AC0_0800 | (rm << 16) | (rn << 5) | rd);
    }

    fn msub(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
        self.emit(0x9B00_8000 | (rm << 16) | (ra << 10) | (rn << 5) | rd);
    }

    fn and_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x8A00_0000 | (rm << 16) | (rn << 5) | rd);
    }

    fn orr_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xAA00_0000 | (rm << 16) | (rn << 5) | rd);
    }

    fn eor_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xCA00_0000 | (rm << 16) | (rn << 5) | rd);
    }

    fn lslv_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9AC0_2000 | (rm << 16) | (rn << 5) | rd);
    }

    fn lsrv_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9AC0_2400 | (rm << 16) | (rn << 5) | rd);
    }

    fn asrv_rr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9AC0_2800 | (rm << 16) | (rn << 5) | rd);
    }

    fn cmp_rr(&mut self, rn: u32, rm: u32) {
        self.emit(0xEB00_001F | (rm << 16) | (rn << 5)); // SUBS XZR, Xn, Xm
    }

    fn csel(&mut self, rd: u32, rn: u32, rm: u32, cond: Cond) {
        self.emit(0x9A80_0000 | (rm << 16) | ((cond as u32) << 12) | (rn << 5) | rd);
    }

    fn cset(&mut self, rd: u32, cond: Cond) {
        let inv = cond.invert();
        self.emit(0x9A9F_07E0 | (inv << 12) | rd); // CSINC Xd, XZR, XZR, inv(cond)
    }

    // --- Memory (unsigned offset) ---
    fn str_x_uoff(&mut self, rt: u32, rn: u32, byte_off: usize) {
        let imm12 = ((byte_off / 8) as u32) & 0xFFF;
        self.emit(0xF900_0000 | (imm12 << 10) | (rn << 5) | rt);
    }

    fn ldr_x_uoff(&mut self, rt: u32, rn: u32, byte_off: usize) {
        let imm12 = ((byte_off / 8) as u32) & 0xFFF;
        self.emit(0xF940_0000 | (imm12 << 10) | (rn << 5) | rt);
    }

    fn ldrb(&mut self, rt: u32, rn: u32) {
        self.emit(0x3940_0000 | (rn << 5) | rt);
    }

    fn strb(&mut self, rt: u32, rn: u32) {
        self.emit(0x3900_0000 | (rn << 5) | rt);
    }

    fn ldrh(&mut self, rt: u32, rn: u32) {
        self.emit(0x7940_0000 | (rn << 5) | rt);
    }

    fn strh(&mut self, rt: u32, rn: u32) {
        self.emit(0x7900_0000 | (rn << 5) | rt);
    }

    fn ldr_w(&mut self, rt: u32, rn: u32) {
        self.emit(0xB940_0000 | (rn << 5) | rt);
    }

    fn str_w(&mut self, rt: u32, rn: u32) {
        self.emit(0xB900_0000 | (rn << 5) | rt);
    }

    fn ldr_s(&mut self, rt: u32, rn: u32) {
        self.emit(0xBD40_0000 | (rn << 5) | rt);
    }

    fn str_s(&mut self, rt: u32, rn: u32) {
        self.emit(0xBD00_0000 | (rn << 5) | rt);
    }

    fn ldr_d(&mut self, rt: u32, rn: u32) {
        self.emit(0xFD40_0000 | (rn << 5) | rt);
    }

    fn str_d(&mut self, rt: u32, rn: u32) {
        self.emit(0xFD00_0000 | (rn << 5) | rt);
    }

    // --- Scalar FP ---
    fn fmov_s_from_w(&mut self, sd: u32, wn: u32) {
        self.emit(0x1E27_0000 | (wn << 5) | sd);
    }

    fn fmov_w_from_s(&mut self, wd: u32, sn: u32) {
        self.emit(0x1E26_0000 | (sn << 5) | wd);
    }

    fn fmov_d_from_x(&mut self, dd: u32, xn: u32) {
        self.emit(0x9E67_0000 | (xn << 5) | dd);
    }

    fn fmov_x_from_d(&mut self, xd: u32, dn: u32) {
        self.emit(0x9E66_0000 | (dn << 5) | xd);
    }

    fn fadd_s(&mut self, sd: u32, sn: u32, sm: u32) {
        self.emit(0x1E20_2800 | (sm << 16) | (sn << 5) | sd);
    }

    fn fsub_s(&mut self, sd: u32, sn: u32, sm: u32) {
        self.emit(0x1E20_3800 | (sm << 16) | (sn << 5) | sd);
    }

    fn fmul_s(&mut self, sd: u32, sn: u32, sm: u32) {
        self.emit(0x1E20_0800 | (sm << 16) | (sn << 5) | sd);
    }

    fn fdiv_s(&mut self, sd: u32, sn: u32, sm: u32) {
        self.emit(0x1E20_1800 | (sm << 16) | (sn << 5) | sd);
    }

    fn fmadd_s(&mut self, sd: u32, sn: u32, sm: u32, sa: u32) {
        self.emit(0x1F00_0000 | (sm << 16) | (sa << 10) | (sn << 5) | sd);
    }

    fn fmax_s(&mut self, sd: u32, sn: u32, sm: u32) {
        self.emit(0x1E20_4800 | (sm << 16) | (sn << 5) | sd);
    }

    fn fmin_s(&mut self, sd: u32, sn: u32, sm: u32) {
        self.emit(0x1E20_5800 | (sm << 16) | (sn << 5) | sd);
    }

    fn fneg_s(&mut self, sd: u32, sn: u32) {
        self.emit(0x1E21_4000 | (sn << 5) | sd);
    }

    fn fabs_s(&mut self, sd: u32, sn: u32) {
        self.emit(0x1E20_C000 | (sn << 5) | sd);
    }

    fn fsqrt_s(&mut self, sd: u32, sn: u32) {
        self.emit(0x1E21_C000 | (sn << 5) | sd);
    }

    fn fcmp_s(&mut self, sn: u32, sm: u32) {
        self.emit(0x1E20_2000 | (sm << 16) | (sn << 5));
    }

    fn fadd_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1E60_2800 | (dm << 16) | (dn << 5) | dd);
    }

    fn fsub_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1E60_3800 | (dm << 16) | (dn << 5) | dd);
    }

    fn fmul_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1E60_0800 | (dm << 16) | (dn << 5) | dd);
    }

    fn fdiv_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1E60_1800 | (dm << 16) | (dn << 5) | dd);
    }

    fn fneg_d(&mut self, dd: u32, dn: u32) {
        self.emit(0x1E61_4000 | (dn << 5) | dd);
    }

    fn fabs_d(&mut self, dd: u32, dn: u32) {
        self.emit(0x1E60_C000 | (dn << 5) | dd);
    }

    fn fsqrt_d(&mut self, dd: u32, dn: u32) {
        self.emit(0x1E61_C000 | (dn << 5) | dd);
    }

    fn fcmp_d(&mut self, dn: u32, dm: u32) {
        self.emit(0x1E60_2000 | (dm << 16) | (dn << 5));
    }

    fn scvtf_s_x(&mut self, sd: u32, xn: u32) {
        self.emit(0x9E22_0000 | (xn << 5) | sd);
    }

    fn ucvtf_s_x(&mut self, sd: u32, xn: u32) {
        self.emit(0x9E23_0000 | (xn << 5) | sd);
    }

    fn scvtf_d_x(&mut self, dd: u32, xn: u32) {
        self.emit(0x9E62_0000 | (xn << 5) | dd);
    }

    fn ucvtf_d_x(&mut self, dd: u32, xn: u32) {
        self.emit(0x9E63_0000 | (xn << 5) | dd);
    }

    fn fcvtzs_x_s(&mut self, xd: u32, sn: u32) {
        self.emit(0x9E38_0000 | (sn << 5) | xd);
    }

    fn fcvtzu_x_s(&mut self, xd: u32, sn: u32) {
        self.emit(0x9E39_0000 | (sn << 5) | xd);
    }

    fn fcvtzs_x_d(&mut self, xd: u32, dn: u32) {
        self.emit(0x9E78_0000 | (dn << 5) | xd);
    }

    fn fcvtzu_x_d(&mut self, xd: u32, dn: u32) {
        self.emit(0x9E79_0000 | (dn << 5) | xd);
    }

    fn fcvt_d_s(&mut self, dd: u32, sn: u32) {
        self.emit(0x1E22_C000 | (sn << 5) | dd);
    }

    fn fcvt_s_d(&mut self, sd: u32, dn: u32) {
        self.emit(0x1E62_4000 | (dn << 5) | sd);
    }

    // --- 128-bit ARM64 NEON SIMD ---
    fn neon_eor_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit_neon(0x6E20_1C00 | (vm << 16) | (vn << 5) | vd);
    }

    fn neon_ldr_q(&mut self, vt: u32, rn: u32) {
        self.emit_neon(0x3DC0_0000 | (rn << 5) | vt);
    }

    fn neon_fmla_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit_neon(0x4E20_CC00 | (vm << 16) | (vn << 5) | vd);
    }

    fn neon_fadd_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit_neon(0x4E20_D400 | (vm << 16) | (vn << 5) | vd);
    }

    fn neon_faddp_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit_neon(0x6E20_D400 | (vm << 16) | (vn << 5) | vd);
    }

    // --- Branches ---
    fn b(&mut self, label: usize) {
        let idx = self.words.len();
        self.emit(0x1400_0000);
        self.fixups.push((idx, label, FixupKind::B26));
    }

    fn bl(&mut self, label: usize) {
        let idx = self.words.len();
        self.emit(0x9400_0000);
        self.fixups.push((idx, label, FixupKind::Bl26));
    }

    fn b_cond(&mut self, cond: Cond, label: usize) {
        let idx = self.words.len();
        self.emit(0x5400_0000 | (cond as u32));
        self.fixups
            .push((idx, label, FixupKind::BCond19(cond as u32)));
    }

    fn cbz(&mut self, rt: u32, label: usize) {
        let idx = self.words.len();
        self.emit(0xB400_0000 | rt);
        self.fixups.push((idx, label, FixupKind::Cbz19(rt)));
    }

    fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    fn finish(mut self) -> Result<Vec<u8>, String> {
        for (idx, lbl, kind) in self.fixups {
            let target = self.labels[lbl].ok_or_else(|| format!("unbound AArch64 label #{lbl}"))?;
            let delta = (target as isize) - (idx as isize);
            match kind {
                FixupKind::B26 => {
                    self.words[idx] = 0x1400_0000 | ((delta as u32) & 0x03FF_FFFF);
                }
                FixupKind::Bl26 => {
                    self.words[idx] = 0x9400_0000 | ((delta as u32) & 0x03FF_FFFF);
                }
                FixupKind::BCond19(c) => {
                    self.words[idx] = 0x5400_0000 | (((delta as u32) & 0x7FFFF) << 5) | c;
                }
                FixupKind::Cbz19(rt) => {
                    self.words[idx] = 0xB400_0000 | (((delta as u32) & 0x7FFFF) << 5) | rt;
                }
            }
        }
        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Ok(bytes)
    }
}

// =============================================================================
// SysModule -> AArch64 + NEON Function Compiler
// =============================================================================

struct FnCtx<'a> {
    slots: HashMap<u32, usize>,
    types: HashMap<u32, SysType>,
    fn_labels: &'a HashMap<String, usize>,
    ret_type: SysType,
    epilogue_label: usize,
    loop_stack: Vec<(usize, usize)>, // (continue_lbl, break_lbl)
}

impl<'a> FnCtx<'a> {
    fn slot(&self, reg: u32) -> Result<usize, String> {
        self.slots
            .get(&reg)
            .copied()
            .ok_or_else(|| format!("unallocated AArch64 register slot %{reg}"))
    }

    fn load_op_x(&self, op: &Operand, dst: u32, asm: &mut Aarch64Asm) -> Result<(), String> {
        match *op {
            Operand::Reg(r) => {
                asm.ldr_x_uoff(dst, 31, self.slot(r)?);
            }
            Operand::IntLit(v) => asm.mov_imm64(dst, v as i64 as u64),
            Operand::UIntLit(v) => asm.mov_imm64(dst, v as u64),
            Operand::BoolLit(b) => asm.mov_imm64(dst, u64::from(b)),
            Operand::FloatLit(f) => asm.mov_imm64(dst, f.to_bits()),
        }
        Ok(())
    }

    fn load_op_f32(
        &self,
        op: &Operand,
        sd: u32,
        tmp_x: u32,
        asm: &mut Aarch64Asm,
    ) -> Result<(), String> {
        match *op {
            Operand::Reg(r) => {
                asm.ldr_x_uoff(tmp_x, 31, self.slot(r)?);
                asm.fmov_s_from_w(sd, tmp_x);
            }
            Operand::FloatLit(f) => {
                asm.mov_imm64(tmp_x, (f as f32).to_bits() as u64);
                asm.fmov_s_from_w(sd, tmp_x);
            }
            Operand::IntLit(v) => {
                asm.mov_imm64(tmp_x, (v as f32).to_bits() as u64);
                asm.fmov_s_from_w(sd, tmp_x);
            }
            Operand::UIntLit(v) => {
                asm.mov_imm64(tmp_x, (v as f32).to_bits() as u64);
                asm.fmov_s_from_w(sd, tmp_x);
            }
            Operand::BoolLit(b) => {
                asm.mov_imm64(tmp_x, (if b { 1.0f32 } else { 0.0f32 }).to_bits() as u64);
                asm.fmov_s_from_w(sd, tmp_x);
            }
        }
        Ok(())
    }

    fn load_op_f64(
        &self,
        op: &Operand,
        dd: u32,
        tmp_x: u32,
        asm: &mut Aarch64Asm,
    ) -> Result<(), String> {
        match *op {
            Operand::Reg(r) => {
                asm.ldr_x_uoff(tmp_x, 31, self.slot(r)?);
                asm.fmov_d_from_x(dd, tmp_x);
            }
            Operand::FloatLit(f) => {
                asm.mov_imm64(tmp_x, f.to_bits());
                asm.fmov_d_from_x(dd, tmp_x);
            }
            Operand::IntLit(v) => {
                asm.mov_imm64(tmp_x, (v as f64).to_bits());
                asm.fmov_d_from_x(dd, tmp_x);
            }
            Operand::UIntLit(v) => {
                asm.mov_imm64(tmp_x, (v as f64).to_bits());
                asm.fmov_d_from_x(dd, tmp_x);
            }
            Operand::BoolLit(b) => {
                asm.mov_imm64(tmp_x, (if b { 1.0f64 } else { 0.0f64 }).to_bits());
                asm.fmov_d_from_x(dd, tmp_x);
            }
        }
        Ok(())
    }

    fn op_scalar_ty(&self, op: &Operand) -> Option<ScalarType> {
        match op {
            Operand::Reg(r) => match self.types.get(r) {
                Some(SysType::Scalar(s)) => Some(*s),
                _ => None,
            },
            Operand::FloatLit(_) => Some(ScalarType::F64),
            Operand::BoolLit(_) => Some(ScalarType::Bool),
            _ => None,
        }
    }
}

fn alloc_reg_slot(
    r: u32,
    ty: SysType,
    slots: &mut HashMap<u32, usize>,
    types: &mut HashMap<u32, SysType>,
    next_off: &mut usize,
) {
    types.entry(r).or_insert_with(|| ty.clone());
    if let std::collections::hash_map::Entry::Vacant(e) = slots.entry(r) {
        e.insert(*next_off);
        let words = if ty.has_len() { 2 } else { 1 };
        *next_off += words * 8;
    }
}

fn collect_regs_in_stmts(
    stmts: &[Stmt],
    slots: &mut HashMap<u32, usize>,
    types: &mut HashMap<u32, SysType>,
    next_off: &mut usize,
) {
    for s in stmts {
        match s {
            Stmt::Let { reg, ty, rhs } => {
                alloc_reg_slot(*reg, ty.clone(), slots, types, next_off);
                if let Rhs::Reduce { idx_reg, body, .. } = rhs {
                    alloc_reg_slot(
                        *idx_reg,
                        SysType::Scalar(ScalarType::Usize),
                        slots,
                        types,
                        next_off,
                    );
                    collect_regs_in_stmts(body, slots, types, next_off);
                }
            }
            Stmt::Var { reg, ty, .. } => {
                alloc_reg_slot(*reg, ty.clone(), slots, types, next_off);
            }
            Stmt::ForRange { idx_reg, body, .. } => {
                alloc_reg_slot(
                    *idx_reg,
                    SysType::Scalar(ScalarType::Usize),
                    slots,
                    types,
                    next_off,
                );
                collect_regs_in_stmts(body, slots, types, next_off);
            }
            Stmt::WhileLt { body, .. } => collect_regs_in_stmts(body, slots, types, next_off),
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_regs_in_stmts(then_body, slots, types, next_off);
                collect_regs_in_stmts(else_body, slots, types, next_off);
            }
            _ => {}
        }
    }
}

fn emit_function(
    func: &Function,
    fn_labels: &HashMap<String, usize>,
    asm: &mut Aarch64Asm,
) -> Result<(), String> {
    let mut slots: HashMap<u32, usize> = HashMap::new();
    let mut types: HashMap<u32, SysType> = HashMap::new();
    let mut next_off = 0usize;

    for p in &func.params {
        types.insert(p.reg, p.ty.clone());
        slots.insert(p.reg, next_off);
        let words = if p.ty.has_len() { 2 } else { 1 };
        next_off += words * 8;
    }
    collect_regs_in_stmts(&func.body, &mut slots, &mut types, &mut next_off);

    let frame_size = (next_off + 15) & !15;
    let epilogue_label = asm.new_label();

    // Prologue: stp x29, x30, [sp, #-16]!; mov x29, sp; sub sp, sp, #frame_size
    asm.stp_pre(29, 30, 31, -2);
    asm.add_imm(29, 31, 0);
    if frame_size > 0 {
        if frame_size <= 4080 {
            asm.sub_imm(31, 31, frame_size as u32);
        } else {
            asm.mov_imm64(16, frame_size as u64);
            asm.sub_rr(31, 31, 16);
        }
    }

    // Spill incoming AAPCS64 parameters (`x0..x7`, `v0..v7`) into stack slots.
    let mut gp_idx = 0u32;
    let mut fp_idx = 0u32;
    for p in &func.params {
        let slot = slots[&p.reg];
        match &p.ty {
            SysType::RoSlice(_) | SysType::MutSlice(_) => {
                if gp_idx + 1 >= 8 {
                    return Err(format!(
                        "AArch64 backend: function `{}` exceeds 8 GP argument registers",
                        func.name
                    ));
                }
                asm.str_x_uoff(gp_idx, 31, slot);
                asm.str_x_uoff(gp_idx + 1, 31, slot + 8);
                gp_idx += 2;
            }
            SysType::Scalar(ScalarType::F32) => {
                if fp_idx >= 8 {
                    return Err("exceeded 8 FP argument registers".to_string());
                }
                asm.fmov_w_from_s(9, fp_idx);
                asm.str_x_uoff(9, 31, slot);
                fp_idx += 1;
            }
            SysType::Scalar(ScalarType::F64) => {
                if fp_idx >= 8 {
                    return Err("exceeded 8 FP argument registers".to_string());
                }
                asm.fmov_x_from_d(9, fp_idx);
                asm.str_x_uoff(9, 31, slot);
                fp_idx += 1;
            }
            _ => {
                if gp_idx >= 8 {
                    return Err(format!(
                        "AArch64 backend: function `{}` exceeds 8 GP argument registers",
                        func.name
                    ));
                }
                asm.str_x_uoff(gp_idx, 31, slot);
                gp_idx += 1;
            }
        }
    }

    let mut ctx = FnCtx {
        slots,
        types,
        fn_labels,
        ret_type: func.ret_type.clone(),
        epilogue_label,
        loop_stack: Vec::new(),
    };

    for stmt in &func.body {
        emit_stmt(stmt, &mut ctx, asm)?;
    }

    // Epilogue
    asm.bind_label(epilogue_label);
    if frame_size > 0 {
        if frame_size <= 4080 {
            asm.add_imm(31, 31, frame_size as u32);
        } else {
            asm.mov_imm64(16, frame_size as u64);
            asm.add_rr(31, 31, 16);
        }
    }
    asm.ldp_post(29, 30, 31, 2);
    asm.ret();
    Ok(())
}

fn emit_stmt(stmt: &Stmt, ctx: &mut FnCtx<'_>, asm: &mut Aarch64Asm) -> Result<(), String> {
    match stmt {
        Stmt::Requires(_) | Stmt::Ensures(_) | Stmt::Prefetch { .. } => Ok(()),
        Stmt::GuardLe { lhs, rhs } => {
            let l_ok = asm.new_label();
            ctx.load_op_x(lhs, 9, asm)?;
            ctx.load_op_x(rhs, 10, asm)?;
            asm.cmp_rr(9, 10);
            asm.b_cond(Cond::Ls, l_ok); // unsigned lhs <= rhs -> ok
                                        // Early return 0 (both x0 and v0 zeroed)
            asm.mov_imm64(0, 0);
            asm.fmov_s_from_w(0, 0);
            asm.b(ctx.epilogue_label);
            asm.bind_label(l_ok);
            Ok(())
        }
        Stmt::GuardPow2 { op } => {
            let l_fail = asm.new_label();
            let l_ok = asm.new_label();
            ctx.load_op_x(op, 9, asm)?;
            asm.cbz(9, l_fail);
            asm.sub_imm(10, 9, 1);
            asm.and_rr(11, 9, 10);
            asm.cbz(11, l_ok);
            asm.bind_label(l_fail);
            asm.mov_imm64(0, 0);
            asm.fmov_s_from_w(0, 0);
            asm.b(ctx.epilogue_label);
            asm.bind_label(l_ok);
            Ok(())
        }
        Stmt::Var { reg, ty, init } => {
            let slot = ctx.slot(*reg)?;
            match ty {
                SysType::Scalar(ScalarType::F32) => {
                    ctx.load_op_f32(init, 0, 9, asm)?;
                    asm.fmov_w_from_s(9, 0);
                    asm.str_x_uoff(9, 31, slot);
                }
                SysType::Scalar(ScalarType::F64) => {
                    ctx.load_op_f64(init, 0, 9, asm)?;
                    asm.fmov_x_from_d(9, 0);
                    asm.str_x_uoff(9, 31, slot);
                }
                _ => {
                    ctx.load_op_x(init, 9, asm)?;
                    asm.str_x_uoff(9, 31, slot);
                }
            }
            Ok(())
        }
        Stmt::Set { reg, value } => {
            let slot = ctx.slot(*reg)?;
            match ctx.types.get(reg) {
                Some(SysType::Scalar(ScalarType::F32)) => {
                    ctx.load_op_f32(value, 0, 9, asm)?;
                    asm.fmov_w_from_s(9, 0);
                    asm.str_x_uoff(9, 31, slot);
                }
                Some(SysType::Scalar(ScalarType::F64)) => {
                    ctx.load_op_f64(value, 0, 9, asm)?;
                    asm.fmov_x_from_d(9, 0);
                    asm.str_x_uoff(9, 31, slot);
                }
                _ => {
                    ctx.load_op_x(value, 9, asm)?;
                    asm.str_x_uoff(9, 31, slot);
                }
            }
            Ok(())
        }
        Stmt::Let { reg, ty, rhs } => emit_let(*reg, ty, rhs, ctx, asm),
        Stmt::Store {
            slice_reg,
            index,
            value,
        } => {
            let elem = ctx
                .types
                .get(slice_reg)
                .and_then(|t| t.slice_elem())
                .ok_or_else(|| format!("store target %{slice_reg} is not a slice"))?;
            asm.ldr_x_uoff(9, 31, ctx.slot(*slice_reg)?); // ptr
            ctx.load_op_x(index, 10, asm)?;
            let scale = scalar_bytes(elem);
            if scale > 1 {
                asm.mov_imm64(11, scale as u64);
                asm.mul_rr(10, 10, 11);
            }
            asm.add_rr(9, 9, 10);
            match elem {
                ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => {
                    ctx.load_op_x(value, 11, asm)?;
                    asm.strb(11, 9);
                }
                ScalarType::U16 | ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => {
                    ctx.load_op_x(value, 11, asm)?;
                    asm.strh(11, 9);
                }
                ScalarType::U32 | ScalarType::I32 => {
                    ctx.load_op_x(value, 11, asm)?;
                    asm.str_w(11, 9);
                }
                ScalarType::F32 => {
                    ctx.load_op_f32(value, 0, 11, asm)?;
                    asm.str_s(0, 9);
                }
                ScalarType::F64 => {
                    ctx.load_op_f64(value, 0, 11, asm)?;
                    asm.str_d(0, 9);
                }
                _ => {
                    ctx.load_op_x(value, 11, asm)?;
                    asm.str_x_uoff(11, 9, 0);
                }
            }
            Ok(())
        }
        Stmt::ForRange {
            idx_reg,
            start,
            end,
            body,
            ..
        } => {
            let idx_slot = ctx.slot(*idx_reg)?;
            ctx.load_op_x(start, 9, asm)?;
            asm.str_x_uoff(9, 31, idx_slot);

            let l_head = asm.new_label();
            let l_cont = asm.new_label();
            let l_exit = asm.new_label();

            asm.bind_label(l_head);
            asm.ldr_x_uoff(9, 31, idx_slot);
            ctx.load_op_x(end, 10, asm)?;
            asm.cmp_rr(9, 10);
            asm.b_cond(Cond::Cs, l_exit); // unsigned idx >= end -> exit

            ctx.loop_stack.push((l_cont, l_exit));
            for s in body {
                emit_stmt(s, ctx, asm)?;
            }
            ctx.loop_stack.pop();

            asm.bind_label(l_cont);
            asm.ldr_x_uoff(9, 31, idx_slot);
            asm.add_imm(9, 9, 1);
            asm.str_x_uoff(9, 31, idx_slot);
            asm.b(l_head);
            asm.bind_label(l_exit);
            Ok(())
        }
        Stmt::WhileLt { lhs, rhs, body } => {
            let l_head = asm.new_label();
            let l_exit = asm.new_label();
            let is_signed = matches!(
                ctx.op_scalar_ty(lhs).or_else(|| ctx.op_scalar_ty(rhs)),
                Some(ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64)
            );

            asm.bind_label(l_head);
            ctx.load_op_x(lhs, 9, asm)?;
            ctx.load_op_x(rhs, 10, asm)?;
            asm.cmp_rr(9, 10);
            asm.b_cond(if is_signed { Cond::Ge } else { Cond::Cs }, l_exit);

            ctx.loop_stack.push((l_head, l_exit));
            for s in body {
                emit_stmt(s, ctx, asm)?;
            }
            ctx.loop_stack.pop();

            asm.b(l_head);
            asm.bind_label(l_exit);
            Ok(())
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let l_else = asm.new_label();
            let l_end = asm.new_label();
            ctx.load_op_x(cond, 9, asm)?;
            asm.cbz(9, if else_body.is_empty() { l_end } else { l_else });
            for s in then_body {
                emit_stmt(s, ctx, asm)?;
            }
            if !else_body.is_empty() {
                asm.b(l_end);
                asm.bind_label(l_else);
                for s in else_body {
                    emit_stmt(s, ctx, asm)?;
                }
            }
            asm.bind_label(l_end);
            Ok(())
        }
        Stmt::Break => {
            let (_, l_exit) = *ctx.loop_stack.last().ok_or("break_loop outside loop")?;
            asm.b(l_exit);
            Ok(())
        }
        Stmt::Continue => {
            let (l_cont, _) = *ctx.loop_stack.last().ok_or("continue_loop outside loop")?;
            asm.b(l_cont);
            Ok(())
        }
        Stmt::Return(val_opt) => {
            if let Some(op) = val_opt {
                match ctx.ret_type {
                    SysType::Scalar(ScalarType::F32) => {
                        ctx.load_op_f32(op, 0, 9, asm)?;
                    }
                    SysType::Scalar(ScalarType::F64) => {
                        ctx.load_op_f64(op, 0, 9, asm)?;
                    }
                    _ => {
                        ctx.load_op_x(op, 0, asm)?;
                    }
                }
            }
            asm.b(ctx.epilogue_label);
            Ok(())
        }
        Stmt::CallVoid { callee, args } => emit_call_args_and_bl(callee, args, ctx, asm),
        other => Err(format!(
            "AArch64 zero-LLVM backend does not yet support statement `{other:?}`"
        )),
    }
}

fn emit_call_args_and_bl(
    callee: &str,
    args: &[Operand],
    ctx: &FnCtx<'_>,
    asm: &mut Aarch64Asm,
) -> Result<(), String> {
    let lbl = *ctx
        .fn_labels
        .get(callee)
        .ok_or_else(|| format!("unknown internal callee `{callee}`"))?;
    let mut gp = 0u32;
    let mut fp = 0u32;
    for arg in args {
        match arg {
            Operand::Reg(r) if ctx.types.get(r).map(|t| t.has_len()).unwrap_or(false) => {
                let sl = ctx.slot(*r)?;
                asm.ldr_x_uoff(gp, 31, sl);
                asm.ldr_x_uoff(gp + 1, 31, sl + 8);
                gp += 2;
            }
            _ => match ctx.op_scalar_ty(arg) {
                Some(ScalarType::F32) => {
                    ctx.load_op_f32(arg, fp, 9, asm)?;
                    fp += 1;
                }
                Some(ScalarType::F64) => {
                    ctx.load_op_f64(arg, fp, 9, asm)?;
                    fp += 1;
                }
                _ => {
                    ctx.load_op_x(arg, gp, asm)?;
                    gp += 1;
                }
            },
        }
    }
    asm.bl(lbl);
    Ok(())
}

fn emit_let(
    dst_reg: u32,
    ty: &SysType,
    rhs: &Rhs,
    ctx: &mut FnCtx<'_>,
    asm: &mut Aarch64Asm,
) -> Result<(), String> {
    let dst_slot = ctx.slot(dst_reg)?;
    match rhs {
        Rhs::Const(op) => match ty {
            SysType::Scalar(ScalarType::F32) => {
                ctx.load_op_f32(op, 0, 9, asm)?;
                asm.fmov_w_from_s(9, 0);
                asm.str_x_uoff(9, 31, dst_slot);
            }
            SysType::Scalar(ScalarType::F64) => {
                ctx.load_op_f64(op, 0, 9, asm)?;
                asm.fmov_x_from_d(9, 0);
                asm.str_x_uoff(9, 31, dst_slot);
            }
            _ => {
                ctx.load_op_x(op, 9, asm)?;
                asm.str_x_uoff(9, 31, dst_slot);
            }
        },
        Rhs::Len(sreg) => {
            asm.ldr_x_uoff(9, 31, ctx.slot(*sreg)? + 8);
            asm.str_x_uoff(9, 31, dst_slot);
        }
        Rhs::MulChecked(a, b) => {
            ctx.load_op_x(a, 9, asm)?;
            ctx.load_op_x(b, 10, asm)?;
            asm.mul_rr(9, 9, 10);
            asm.str_x_uoff(9, 31, dst_slot);
        }
        Rhs::Load { slice_reg, index } => {
            let elem = ctx
                .types
                .get(slice_reg)
                .and_then(|t| t.slice_elem())
                .ok_or_else(|| format!("load source %{slice_reg} is not a slice"))?;
            asm.ldr_x_uoff(9, 31, ctx.slot(*slice_reg)?);
            ctx.load_op_x(index, 10, asm)?;
            let scale = scalar_bytes(elem);
            if scale > 1 {
                asm.mov_imm64(11, scale as u64);
                asm.mul_rr(10, 10, 11);
            }
            asm.add_rr(9, 9, 10);
            match elem {
                ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => {
                    asm.ldrb(11, 9);
                    asm.str_x_uoff(11, 31, dst_slot);
                }
                ScalarType::U16 | ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => {
                    asm.ldrh(11, 9);
                    asm.str_x_uoff(11, 31, dst_slot);
                }
                ScalarType::U32 | ScalarType::I32 => {
                    asm.ldr_w(11, 9);
                    asm.str_x_uoff(11, 31, dst_slot);
                }
                ScalarType::F32 => {
                    asm.ldr_s(0, 9);
                    asm.fmov_w_from_s(11, 0);
                    asm.str_x_uoff(11, 31, dst_slot);
                }
                ScalarType::F64 => {
                    asm.ldr_d(0, 9);
                    asm.fmov_x_from_d(11, 0);
                    asm.str_x_uoff(11, 31, dst_slot);
                }
                _ => {
                    asm.ldr_x_uoff(11, 9, 0);
                    asm.str_x_uoff(11, 31, dst_slot);
                }
            }
        }
        Rhs::BinOp(op, a, b) => match ty {
            SysType::Scalar(ScalarType::F32) => {
                ctx.load_op_f32(a, 0, 9, asm)?;
                ctx.load_op_f32(b, 1, 10, asm)?;
                match op {
                    BinAluOp::Add => asm.fadd_s(0, 0, 1),
                    BinAluOp::Sub => asm.fsub_s(0, 0, 1),
                    BinAluOp::Mul => asm.fmul_s(0, 0, 1),
                    BinAluOp::Div => asm.fdiv_s(0, 0, 1),
                    BinAluOp::Max => asm.fmax_s(0, 0, 1),
                    BinAluOp::Min => asm.fmin_s(0, 0, 1),
                    other => return Err(format!("unsupported f32 binop `{other:?}`")),
                }
                asm.fmov_w_from_s(9, 0);
                asm.str_x_uoff(9, 31, dst_slot);
            }
            SysType::Scalar(ScalarType::F64) => {
                ctx.load_op_f64(a, 0, 9, asm)?;
                ctx.load_op_f64(b, 1, 10, asm)?;
                match op {
                    BinAluOp::Add => asm.fadd_d(0, 0, 1),
                    BinAluOp::Sub => asm.fsub_d(0, 0, 1),
                    BinAluOp::Mul => asm.fmul_d(0, 0, 1),
                    BinAluOp::Div => asm.fdiv_d(0, 0, 1),
                    other => return Err(format!("unsupported f64 binop `{other:?}`")),
                }
                asm.fmov_x_from_d(9, 0);
                asm.str_x_uoff(9, 31, dst_slot);
            }
            _ => {
                let is_signed = matches!(
                    ty,
                    SysType::Scalar(
                        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64
                    )
                );
                ctx.load_op_x(a, 9, asm)?;
                ctx.load_op_x(b, 10, asm)?;
                match op {
                    BinAluOp::Add => asm.add_rr(11, 9, 10),
                    BinAluOp::Sub => asm.sub_rr(11, 9, 10),
                    BinAluOp::Mul => asm.mul_rr(11, 9, 10),
                    BinAluOp::Div => {
                        if is_signed {
                            asm.sdiv_rr(11, 9, 10);
                        } else {
                            asm.udiv_rr(11, 9, 10);
                        }
                    }
                    BinAluOp::Rem => {
                        if is_signed {
                            asm.sdiv_rr(12, 9, 10);
                        } else {
                            asm.udiv_rr(12, 9, 10);
                        }
                        asm.msub(11, 12, 10, 9);
                    }
                    BinAluOp::And => asm.and_rr(11, 9, 10),
                    BinAluOp::Or => asm.orr_rr(11, 9, 10),
                    BinAluOp::Xor => asm.eor_rr(11, 9, 10),
                    BinAluOp::Shl => asm.lslv_rr(11, 9, 10),
                    BinAluOp::Shr => {
                        if is_signed {
                            asm.asrv_rr(11, 9, 10);
                        } else {
                            asm.lsrv_rr(11, 9, 10);
                        }
                    }
                    BinAluOp::Min => {
                        asm.cmp_rr(9, 10);
                        asm.csel(11, 9, 10, if is_signed { Cond::Lt } else { Cond::Cc });
                    }
                    BinAluOp::Max => {
                        asm.cmp_rr(9, 10);
                        asm.csel(11, 9, 10, if is_signed { Cond::Gt } else { Cond::Hi });
                    }
                    other => return Err(format!("unsupported int binop `{other:?}`")),
                }
                asm.str_x_uoff(11, 31, dst_slot);
            }
        },
        Rhs::Fma(a, b, c) => {
            ctx.load_op_f32(a, 0, 9, asm)?;
            ctx.load_op_f32(b, 1, 10, asm)?;
            ctx.load_op_f32(c, 2, 11, asm)?;
            asm.fmadd_s(0, 0, 1, 2);
            asm.fmov_w_from_s(9, 0);
            asm.str_x_uoff(9, 31, dst_slot);
        }
        Rhs::UnaryOp(op, a) => match ty {
            SysType::Scalar(ScalarType::F32) => {
                ctx.load_op_f32(a, 0, 9, asm)?;
                match op {
                    UnaryAluOp::Neg => asm.fneg_s(0, 0),
                    UnaryAluOp::Abs => asm.fabs_s(0, 0),
                    UnaryAluOp::Sqrt => asm.fsqrt_s(0, 0),
                    other => return Err(format!("unsupported f32 unary `{other:?}`")),
                }
                asm.fmov_w_from_s(9, 0);
                asm.str_x_uoff(9, 31, dst_slot);
            }
            SysType::Scalar(ScalarType::F64) => {
                ctx.load_op_f64(a, 0, 9, asm)?;
                match op {
                    UnaryAluOp::Neg => asm.fneg_d(0, 0),
                    UnaryAluOp::Abs => asm.fabs_d(0, 0),
                    UnaryAluOp::Sqrt => asm.fsqrt_d(0, 0),
                    other => return Err(format!("unsupported f64 unary `{other:?}`")),
                }
                asm.fmov_x_from_d(9, 0);
                asm.str_x_uoff(9, 31, dst_slot);
            }
            _ => {
                ctx.load_op_x(a, 9, asm)?;
                match op {
                    UnaryAluOp::Neg => asm.sub_rr(10, 31, 9), // XZR - X9 (sub with rn=31 in shifted reg uses XZR)
                    UnaryAluOp::Not => {
                        if matches!(ty, SysType::Scalar(ScalarType::Bool)) {
                            asm.mov_imm64(11, 1);
                            asm.eor_rr(10, 9, 11);
                        } else {
                            asm.mov_imm64(11, u64::MAX);
                            asm.eor_rr(10, 9, 11);
                        }
                    }
                    other => return Err(format!("unsupported int unary `{other:?}`")),
                }
                asm.str_x_uoff(10, 31, dst_slot);
            }
        },
        Rhs::Cmp(op, a, b) => {
            let op_ty = ctx.op_scalar_ty(a).or_else(|| ctx.op_scalar_ty(b));
            match op_ty {
                Some(ScalarType::F32) => {
                    ctx.load_op_f32(a, 0, 9, asm)?;
                    ctx.load_op_f32(b, 1, 10, asm)?;
                    asm.fcmp_s(0, 1);
                    let cond = match op {
                        CmpOp::Eq => Cond::Eq,
                        CmpOp::Ne => Cond::Ne,
                        CmpOp::Lt => Cond::Cc,
                        CmpOp::Le => Cond::Ls,
                        CmpOp::Gt => Cond::Gt,
                        CmpOp::Ge => Cond::Ge,
                    };
                    asm.cset(11, cond);
                    asm.str_x_uoff(11, 31, dst_slot);
                }
                Some(ScalarType::F64) => {
                    ctx.load_op_f64(a, 0, 9, asm)?;
                    ctx.load_op_f64(b, 1, 10, asm)?;
                    asm.fcmp_d(0, 1);
                    let cond = match op {
                        CmpOp::Eq => Cond::Eq,
                        CmpOp::Ne => Cond::Ne,
                        CmpOp::Lt => Cond::Cc,
                        CmpOp::Le => Cond::Ls,
                        CmpOp::Gt => Cond::Gt,
                        CmpOp::Ge => Cond::Ge,
                    };
                    asm.cset(11, cond);
                    asm.str_x_uoff(11, 31, dst_slot);
                }
                _ => {
                    let is_signed = matches!(
                        op_ty,
                        Some(ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64)
                    );
                    ctx.load_op_x(a, 9, asm)?;
                    ctx.load_op_x(b, 10, asm)?;
                    asm.cmp_rr(9, 10);
                    let cond = match (op, is_signed) {
                        (CmpOp::Eq, _) => Cond::Eq,
                        (CmpOp::Ne, _) => Cond::Ne,
                        (CmpOp::Lt, true) => Cond::Lt,
                        (CmpOp::Le, true) => Cond::Le,
                        (CmpOp::Gt, true) => Cond::Gt,
                        (CmpOp::Ge, true) => Cond::Ge,
                        (CmpOp::Lt, false) => Cond::Cc,
                        (CmpOp::Le, false) => Cond::Ls,
                        (CmpOp::Gt, false) => Cond::Hi,
                        (CmpOp::Ge, false) => Cond::Cs,
                    };
                    asm.cset(11, cond);
                    asm.str_x_uoff(11, 31, dst_slot);
                }
            }
        }
        Rhs::Select(cond, t_op, f_op) => {
            ctx.load_op_x(cond, 9, asm)?;
            ctx.load_op_x(t_op, 10, asm)?;
            ctx.load_op_x(f_op, 11, asm)?;
            asm.mov_imm64(12, 0);
            asm.cmp_rr(9, 12);
            asm.csel(13, 10, 11, Cond::Ne);
            asm.str_x_uoff(13, 31, dst_slot);
        }
        Rhs::Cast(dst_ty, src_op) => {
            let src_ty = ctx.op_scalar_ty(src_op).unwrap_or(ScalarType::I64);
            match (src_ty, dst_ty) {
                (ScalarType::F32, ScalarType::F64) => {
                    ctx.load_op_f32(src_op, 0, 9, asm)?;
                    asm.fcvt_d_s(0, 0);
                    asm.fmov_x_from_d(9, 0);
                    asm.str_x_uoff(9, 31, dst_slot);
                }
                (ScalarType::F64, ScalarType::F32) => {
                    ctx.load_op_f64(src_op, 0, 9, asm)?;
                    asm.fcvt_s_d(0, 0);
                    asm.fmov_w_from_s(9, 0);
                    asm.str_x_uoff(9, 31, dst_slot);
                }
                (ScalarType::F32, dst) if !matches!(dst, ScalarType::F32 | ScalarType::F64) => {
                    ctx.load_op_f32(src_op, 0, 9, asm)?;
                    if is_signed_scalar(*dst) {
                        asm.fcvtzs_x_s(9, 0);
                    } else {
                        asm.fcvtzu_x_s(9, 0);
                    }
                    asm.str_x_uoff(9, 31, dst_slot);
                }
                (ScalarType::F64, dst) if !matches!(dst, ScalarType::F32 | ScalarType::F64) => {
                    ctx.load_op_f64(src_op, 0, 9, asm)?;
                    if is_signed_scalar(*dst) {
                        asm.fcvtzs_x_d(9, 0);
                    } else {
                        asm.fcvtzu_x_d(9, 0);
                    }
                    asm.str_x_uoff(9, 31, dst_slot);
                }
                (src, ScalarType::F32) if !matches!(src, ScalarType::F32 | ScalarType::F64) => {
                    ctx.load_op_x(src_op, 9, asm)?;
                    if is_signed_scalar(src) {
                        asm.scvtf_s_x(0, 9);
                    } else {
                        asm.ucvtf_s_x(0, 9);
                    }
                    asm.fmov_w_from_s(9, 0);
                    asm.str_x_uoff(9, 31, dst_slot);
                }
                (src, ScalarType::F64) if !matches!(src, ScalarType::F32 | ScalarType::F64) => {
                    ctx.load_op_x(src_op, 9, asm)?;
                    if is_signed_scalar(src) {
                        asm.scvtf_d_x(0, 9);
                    } else {
                        asm.ucvtf_d_x(0, 9);
                    }
                    asm.fmov_x_from_d(9, 0);
                    asm.str_x_uoff(9, 31, dst_slot);
                }
                _ => {
                    ctx.load_op_x(src_op, 9, asm)?;
                    if *dst_ty == ScalarType::U8 {
                        asm.mov_imm64(10, 0xFF);
                        asm.and_rr(9, 9, 10);
                    } else if *dst_ty == ScalarType::U16 {
                        asm.mov_imm64(10, 0xFFFF);
                        asm.and_rr(9, 9, 10);
                    } else if *dst_ty == ScalarType::U32 {
                        asm.mov_imm64(10, 0xFFFF_FFFF);
                        asm.and_rr(9, 9, 10);
                    }
                    asm.str_x_uoff(9, 31, dst_slot);
                }
            }
        }
        Rhs::Call { callee, args } => {
            emit_call_args_and_bl(callee, args, ctx, asm)?;
            match ty {
                SysType::Scalar(ScalarType::F32) => {
                    asm.fmov_w_from_s(9, 0);
                    asm.str_x_uoff(9, 31, dst_slot);
                }
                SysType::Scalar(ScalarType::F64) => {
                    asm.fmov_x_from_d(9, 0);
                    asm.str_x_uoff(9, 31, dst_slot);
                }
                _ => asm.str_x_uoff(0, 31, dst_slot),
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
            // Try 128-bit NEON auto-vectorization for `f32` `reduce_add` dot-product or sum!
            if *kind == ReduceKind::Add && *acc_type == ScalarType::F32 {
                if let Some((a_reg, b_reg_opt)) =
                    detect_f32_neon_pattern(*idx_reg, body, yield_op, ctx)
                {
                    emit_neon_f32_reduce(dst_slot, init, count, a_reg, b_reg_opt, ctx, asm)?;
                    return Ok(());
                }
            }
            // General scalar reduction loop fallback
            emit_scalar_reduce(
                dst_slot, *kind, *acc_type, init, count, *idx_reg, body, yield_op, ctx, asm,
            )?;
        }
        other => {
            return Err(format!(
                "AArch64 zero-LLVM backend does not yet support RHS `{other:?}`"
            ));
        }
    }
    Ok(())
}

/// Detects `f32` `reduce_add` dot-product (`a[i] * b[i]`) or sum (`a[i]`) for 128-bit NEON emission.
fn detect_f32_neon_pattern(
    idx_reg: u32,
    body: &[Stmt],
    yield_op: &Operand,
    ctx: &FnCtx<'_>,
) -> Option<(u32, Option<u32>)> {
    let Operand::Reg(yreg) = *yield_op else {
        return None;
    };
    let mut load_slices: HashMap<u32, u32> = HashMap::new();
    let mut prod_pair: Option<(u32, u32)> = None;

    for s in body {
        match s {
            Stmt::Let {
                reg,
                rhs: Rhs::Load { slice_reg, index },
                ..
            } => {
                if *index == Operand::Reg(idx_reg)
                    && ctx.types.get(slice_reg).and_then(|t| t.slice_elem())
                        == Some(ScalarType::F32)
                {
                    load_slices.insert(*reg, *slice_reg);
                }
            }
            Stmt::Let {
                reg,
                rhs: Rhs::BinOp(BinAluOp::Mul, Operand::Reg(l), Operand::Reg(r)),
                ..
            } if *reg == yreg => {
                if let (Some(&sa), Some(&sb)) = (load_slices.get(l), load_slices.get(r)) {
                    prod_pair = Some((sa, sb));
                }
            }
            _ => {}
        }
    }

    if let Some((sa, sb)) = prod_pair {
        return Some((sa, Some(sb)));
    }
    if let Some(&sa) = load_slices.get(&yreg) {
        return Some((sa, None));
    }
    None
}

/// Emits a real 4-wide 128-bit ARM64 NEON loop (`ldr q`, `fmla v0.4s, v1.4s, v2.4s`, `faddp`)
/// plus scalar tail for `n % 4`.
fn emit_neon_f32_reduce(
    dst_slot: usize,
    init: &Operand,
    count: &Operand,
    a_slice: u32,
    b_slice_opt: Option<u32>,
    ctx: &FnCtx<'_>,
    asm: &mut Aarch64Asm,
) -> Result<(), String> {
    // x13 = a_ptr, x14 = b_ptr (if dot), x15 = count, x11 = idx (0)
    asm.ldr_x_uoff(13, 31, ctx.slot(a_slice)?);
    if let Some(b_slice) = b_slice_opt {
        asm.ldr_x_uoff(14, 31, ctx.slot(b_slice)?);
    }
    ctx.load_op_x(count, 15, asm)?;
    asm.mov_imm64(11, 0);

    // Zero 128-bit NEON accumulator v0 (`eor v0.16b, v0.16b, v0.16b`)
    asm.neon_eor_16b(0, 0, 0);

    let l_vec_loop = asm.new_label();
    let l_vec_done = asm.new_label();
    let l_tail_loop = asm.new_label();
    let l_tail_done = asm.new_label();

    // 4-wide 128-bit NEON loop: while idx + 4 <= count
    asm.bind_label(l_vec_loop);
    asm.add_imm(12, 11, 4);
    asm.cmp_rr(12, 15);
    asm.b_cond(Cond::Hi, l_vec_done);

    asm.neon_ldr_q(1, 13); // ldr q1, [x13]
    asm.add_imm(13, 13, 16);
    if b_slice_opt.is_some() {
        asm.neon_ldr_q(2, 14); // ldr q2, [x14]
        asm.add_imm(14, 14, 16);
        asm.neon_fmla_4s(0, 1, 2); // fmla v0.4s, v1.4s, v2.4s
    } else {
        asm.neon_fadd_4s(0, 0, 1); // fadd v0.4s, v0.4s, v1.4s
    }
    asm.add_imm(11, 11, 4);
    asm.b(l_vec_loop);

    // Horizontal pairwise NEON reduction: 4 lanes -> 2 -> 1 in s0
    asm.bind_label(l_vec_done);
    asm.neon_faddp_4s(0, 0, 0);
    asm.neon_faddp_4s(0, 0, 0);
    ctx.load_op_f32(init, 3, 9, asm)?;
    asm.fadd_s(0, 0, 3);

    // Scalar tail loop for remaining elements (`count % 4`)
    asm.bind_label(l_tail_loop);
    asm.cmp_rr(11, 15);
    asm.b_cond(Cond::Cs, l_tail_done);
    asm.ldr_s(1, 13);
    asm.add_imm(13, 13, 4);
    if b_slice_opt.is_some() {
        asm.ldr_s(2, 14);
        asm.add_imm(14, 14, 4);
        asm.fmadd_s(0, 1, 2, 0);
    } else {
        asm.fadd_s(0, 0, 1);
    }
    asm.add_imm(11, 11, 1);
    asm.b(l_tail_loop);

    asm.bind_label(l_tail_done);
    asm.fmov_w_from_s(9, 0);
    asm.str_x_uoff(9, 31, dst_slot);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_scalar_reduce(
    dst_slot: usize,
    kind: ReduceKind,
    acc_type: ScalarType,
    init: &Operand,
    count: &Operand,
    idx_reg: u32,
    body: &[Stmt],
    yield_op: &Operand,
    ctx: &mut FnCtx<'_>,
    asm: &mut Aarch64Asm,
) -> Result<(), String> {
    let idx_slot = ctx.slot(idx_reg)?;
    // Initialize accumulator in dst_slot
    match acc_type {
        ScalarType::F32 => {
            ctx.load_op_f32(init, 0, 9, asm)?;
            asm.fmov_w_from_s(9, 0);
            asm.str_x_uoff(9, 31, dst_slot);
        }
        ScalarType::F64 => {
            ctx.load_op_f64(init, 0, 9, asm)?;
            asm.fmov_x_from_d(9, 0);
            asm.str_x_uoff(9, 31, dst_slot);
        }
        _ => {
            ctx.load_op_x(init, 9, asm)?;
            asm.str_x_uoff(9, 31, dst_slot);
        }
    }
    asm.mov_imm64(9, 0);
    asm.str_x_uoff(9, 31, idx_slot);

    let l_head = asm.new_label();
    let l_exit = asm.new_label();
    asm.bind_label(l_head);
    asm.ldr_x_uoff(9, 31, idx_slot);
    ctx.load_op_x(count, 10, asm)?;
    asm.cmp_rr(9, 10);
    asm.b_cond(Cond::Cs, l_exit);

    for s in body {
        emit_stmt(s, ctx, asm)?;
    }

    match acc_type {
        ScalarType::F32 => {
            asm.ldr_x_uoff(9, 31, dst_slot);
            asm.fmov_s_from_w(0, 9);
            ctx.load_op_f32(yield_op, 1, 10, asm)?;
            match kind {
                ReduceKind::Add => asm.fadd_s(0, 0, 1),
                ReduceKind::Max => asm.fmax_s(0, 0, 1),
                ReduceKind::Min => asm.fmin_s(0, 0, 1),
                ReduceKind::Xor => return Err("xor unsupported for f32 reduce".to_string()),
            }
            asm.fmov_w_from_s(9, 0);
            asm.str_x_uoff(9, 31, dst_slot);
        }
        ScalarType::F64 => {
            asm.ldr_x_uoff(9, 31, dst_slot);
            asm.fmov_d_from_x(0, 9);
            ctx.load_op_f64(yield_op, 1, 10, asm)?;
            match kind {
                ReduceKind::Add => asm.fadd_d(0, 0, 1),
                other => return Err(format!("unsupported f64 reduce `{other:?}`")),
            }
            asm.fmov_x_from_d(9, 0);
            asm.str_x_uoff(9, 31, dst_slot);
        }
        _ => {
            let signed = is_signed_scalar(acc_type);
            asm.ldr_x_uoff(9, 31, dst_slot);
            ctx.load_op_x(yield_op, 10, asm)?;
            match kind {
                ReduceKind::Add => asm.add_rr(11, 9, 10),
                ReduceKind::Xor => asm.eor_rr(11, 9, 10),
                ReduceKind::Max => {
                    asm.cmp_rr(9, 10);
                    asm.csel(11, 9, 10, if signed { Cond::Gt } else { Cond::Hi });
                }
                ReduceKind::Min => {
                    asm.cmp_rr(9, 10);
                    asm.csel(11, 9, 10, if signed { Cond::Lt } else { Cond::Cc });
                }
            }
            asm.str_x_uoff(11, 31, dst_slot);
        }
    }

    asm.ldr_x_uoff(9, 31, idx_slot);
    asm.add_imm(9, 9, 1);
    asm.str_x_uoff(9, 31, idx_slot);
    asm.b(l_head);
    asm.bind_label(l_exit);
    Ok(())
}

fn scalar_bytes(ty: ScalarType) -> usize {
    match ty {
        ScalarType::I8 | ScalarType::U8 | ScalarType::Bool => 1,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => 2,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 4,
        ScalarType::I64 | ScalarType::U64 | ScalarType::Usize | ScalarType::F64 => 8,
        ScalarType::I128 | ScalarType::U128 => 16,
    }
}

fn is_signed_scalar(ty: ScalarType) -> bool {
    matches!(
        ty,
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 | ScalarType::I128
    )
}

// =============================================================================
// Bit-Exact ARMv8-A + 128-bit NEON ISA Emulator (Verification Oracle)
// =============================================================================

/// Strict bit-level ARMv8-A + 128-bit NEON instruction decoder and executor.
///
/// Decodes raw 32-bit little-endian ARM64 machine-code bytes directly (including bytes
/// extracted back out of emitted ELF64 `.so`, Mach-O `.dylib`, and Windows PE32+ `.dll`
/// binaries) to prove instruction encoding correctness and numerical parity without
/// requiring physical ARM64 hardware.
pub struct Aarch64Emulator {
    code: Vec<u8>,
    mem: Vec<u8>,
    heap_cursor: usize,
    pub insts_executed: u64,
    pub neon_insts_executed: u64,
}

const EMU_MEM_SIZE: usize = 512 * 1024;
const EMU_STACK_TOP: usize = EMU_MEM_SIZE - 64;
const EMU_RET_SENTINEL: u64 = 0xFFFF_FFFF_FFFF_FFFC;

impl Aarch64Emulator {
    pub fn new(code: &[u8], rodata: &[u8]) -> Self {
        let mut mem = vec![0u8; EMU_MEM_SIZE];
        let rlen = rodata.len().min(64 * 1024);
        mem[0x1000..0x1000 + rlen].copy_from_slice(&rodata[..rlen]);
        Self {
            code: code.to_vec(),
            mem,
            heap_cursor: 0x20000,
            insts_executed: 0,
            neon_insts_executed: 0,
        }
    }

    pub fn alloc_zeroed(&mut self, len: usize) -> u64 {
        self.heap_cursor = (self.heap_cursor + 15) & !15;
        let addr = self.heap_cursor;
        self.heap_cursor += len.max(16);
        addr as u64
    }

    pub fn alloc_bytes(&mut self, data: &[u8]) -> u64 {
        let addr = self.alloc_zeroed(data.len()) as usize;
        self.mem[addr..addr + data.len()].copy_from_slice(data);
        addr as u64
    }

    pub fn alloc_f32s(&mut self, data: &[f32]) -> u64 {
        let addr = self.alloc_zeroed(data.len() * 4) as usize;
        for (i, &v) in data.iter().enumerate() {
            self.mem[addr + i * 4..addr + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        addr as u64
    }

    pub fn read_bytes(&self, addr: u64, len: usize) -> &[u8] {
        let a = addr as usize;
        &self.mem[a..a + len]
    }

    pub fn call_i64(&mut self, fn_offset: usize, gp_args: &[u64]) -> Result<i64, String> {
        let (x0, _) = self.run(fn_offset, gp_args, &[])?;
        Ok(x0 as i64)
    }

    pub fn call_f32(&mut self, fn_offset: usize, gp_args: &[u64]) -> Result<f32, String> {
        let (_, v0) = self.run(fn_offset, gp_args, &[])?;
        Ok(f32::from_bits(v0[0]))
    }

    fn run(
        &mut self,
        entry_off: usize,
        gp_args: &[u64],
        fp_args: &[u64],
    ) -> Result<(u64, [u32; 4]), String> {
        let mut x = [0u64; 32]; // x[31] = SP
        let mut v = [[0u32; 4]; 32]; // 32 x 128-bit NEON Q registers (4 x u32 lanes)
        let (mut fl_n, mut fl_z, mut fl_c, mut fl_v) = (false, false, false, false);

        x[31] = EMU_STACK_TOP as u64;
        x[30] = EMU_RET_SENTINEL;
        for (i, &a) in gp_args.iter().take(8).enumerate() {
            x[i] = a;
        }
        for (i, &a) in fp_args.iter().take(8).enumerate() {
            v[i][0] = a as u32;
            v[i][1] = (a >> 32) as u32;
        }

        let mut pc = entry_off as u64;
        let max_steps = 500_000u64;

        for _ in 0..max_steps {
            if pc == EMU_RET_SENTINEL {
                return Ok((x[0], v[0]));
            }
            let idx = pc as usize;
            if idx + 4 > self.code.len() || (idx & 3) != 0 {
                return Err(format!("invalid ARM64 PC 0x{pc:x}"));
            }
            let inst = u32::from_le_bytes(self.code[idx..idx + 4].try_into().unwrap());
            self.insts_executed += 1;
            let mut next_pc = pc + 4;

            let rd = (inst & 31) as usize;
            let rn = ((inst >> 5) & 31) as usize;
            let rm = ((inst >> 16) & 31) as usize;
            let ra = ((inst >> 10) & 31) as usize;

            let read_x_zr = |r: usize, regs: &[u64; 32]| if r == 31 { 0 } else { regs[r] };
            let write_x_zr = |r: usize, val: u64, regs: &mut [u64; 32]| {
                if r != 31 {
                    regs[r] = val;
                }
            };

            if inst == 0xD503_201F {
                // NOP
            } else if inst == 0xD65F_03C0 {
                // RET
                next_pc = x[30];
            } else if (inst & 0xFC00_0000) == 0x1400_0000 {
                // B imm26
                let imm26 = sign_extend(inst & 0x03FF_FFFF, 26);
                next_pc = (pc as i64 + imm26 * 4) as u64;
            } else if (inst & 0xFC00_0000) == 0x9400_0000 {
                // BL imm26
                x[30] = pc + 4;
                let imm26 = sign_extend(inst & 0x03FF_FFFF, 26);
                next_pc = (pc as i64 + imm26 * 4) as u64;
            } else if (inst & 0xFF00_0010) == 0x5400_0000 {
                // B.cond imm19
                let cond = inst & 0xF;
                if eval_cond(cond, fl_n, fl_z, fl_c, fl_v) {
                    let imm19 = sign_extend((inst >> 5) & 0x7FFFF, 19);
                    next_pc = (pc as i64 + imm19 * 4) as u64;
                }
            } else if (inst & 0xFF00_0000) == 0xB400_0000 {
                // CBZ Xt, imm19
                if read_x_zr(rd, &x) == 0 {
                    let imm19 = sign_extend((inst >> 5) & 0x7FFFF, 19);
                    next_pc = (pc as i64 + imm19 * 4) as u64;
                }
            } else if (inst & 0xFF00_0000) == 0xB500_0000 {
                // CBNZ Xt, imm19
                if read_x_zr(rd, &x) != 0 {
                    let imm19 = sign_extend((inst >> 5) & 0x7FFFF, 19);
                    next_pc = (pc as i64 + imm19 * 4) as u64;
                }
            } else if (inst & 0xFFC0_0000) == 0xA980_0000 {
                // STP Xt1, Xt2, [Xn, #imm7*8]!
                let imm7 = sign_extend((inst >> 15) & 0x7F, 7) * 8;
                let addr = (x[rn] as i64 + imm7) as usize;
                x[rn] = addr as u64;
                self.write_u64(addr, read_x_zr(rd, &x))?;
                self.write_u64(addr + 8, read_x_zr(ra, &x))?;
            } else if (inst & 0xFFC0_0000) == 0xA8C0_0000 {
                // LDP Xt1, Xt2, [Xn], #imm7*8
                let imm7 = sign_extend((inst >> 15) & 0x7F, 7) * 8;
                let addr = x[rn] as usize;
                write_x_zr(rd, self.read_u64(addr)?, &mut x);
                write_x_zr(ra, self.read_u64(addr + 8)?, &mut x);
                x[rn] = (addr as i64 + imm7) as u64;
            } else if (inst & 0xFFC0_0000) == 0x9100_0000 {
                // ADD Xd, Xn, #imm12 (SP-aware)
                let imm12 = ((inst >> 10) & 0xFFF) as u64;
                x[rd] = x[rn].wrapping_add(imm12);
            } else if (inst & 0xFFC0_0000) == 0xD100_0000 {
                // SUB Xd, Xn, #imm12 (SP-aware)
                let imm12 = ((inst >> 10) & 0xFFF) as u64;
                x[rd] = x[rn].wrapping_sub(imm12);
            } else if (inst & 0xFF80_0000) == 0xD280_0000 {
                // MOVZ Xd, #imm16, LSL #(hw*16)
                let hw = ((inst >> 21) & 3) * 16;
                let imm16 = ((inst >> 5) & 0xFFFF) as u64;
                write_x_zr(rd, imm16 << hw, &mut x);
            } else if (inst & 0xFF80_0000) == 0xF280_0000 {
                // MOVK Xd, #imm16, LSL #(hw*16)
                let hw = ((inst >> 21) & 3) * 16;
                let imm16 = ((inst >> 5) & 0xFFFF) as u64;
                let mask = !(0xFFFFu64 << hw);
                let cur = read_x_zr(rd, &x);
                write_x_zr(rd, (cur & mask) | (imm16 << hw), &mut x);
            } else if (inst & 0xFFE0_FC00) == 0x8B00_0000 {
                // ADD Xd, Xn, Xm
                let a = if rn == 31 { x[31] } else { x[rn] };
                let b = read_x_zr(rm, &x);
                x[rd] = a.wrapping_add(b);
            } else if (inst & 0xFFE0_FC00) == 0xCB00_0000 {
                // SUB Xd, Xn, Xm
                let a = if rn == 31 && rd == 31 {
                    x[31]
                } else {
                    read_x_zr(rn, &x)
                };
                let b = read_x_zr(rm, &x);
                if rd == 31 {
                    x[31] = x[31].wrapping_sub(b);
                } else {
                    x[rd] = a.wrapping_sub(b);
                }
            } else if (inst & 0xFFE0_FC00) == 0xEB00_0000 {
                // SUBS Xd, Xn, Xm (CMP when rd=31)
                let a = read_x_zr(rn, &x);
                let b = read_x_zr(rm, &x);
                let (res, borrow) = a.overflowing_sub(b);
                let (_, s_ovf) = (a as i64).overflowing_sub(b as i64);
                fl_n = (res as i64) < 0;
                fl_z = res == 0;
                fl_c = !borrow;
                fl_v = s_ovf;
                write_x_zr(rd, res, &mut x);
            } else if (inst & 0xFFE0_FC00) == 0x8A00_0000 {
                write_x_zr(rd, read_x_zr(rn, &x) & read_x_zr(rm, &x), &mut x);
            } else if (inst & 0xFFE0_FC00) == 0xAA00_0000 {
                write_x_zr(rd, read_x_zr(rn, &x) | read_x_zr(rm, &x), &mut x);
            } else if (inst & 0xFFE0_FC00) == 0xCA00_0000 {
                write_x_zr(rd, read_x_zr(rn, &x) ^ read_x_zr(rm, &x), &mut x);
            } else if (inst & 0xFFE0_FC00) == 0x9B00_7C00 {
                // MUL
                write_x_zr(
                    rd,
                    read_x_zr(rn, &x).wrapping_mul(read_x_zr(rm, &x)),
                    &mut x,
                );
            } else if (inst & 0xFFE0_8000) == 0x9B00_8000 {
                // MSUB
                let prod = read_x_zr(rn, &x).wrapping_mul(read_x_zr(rm, &x));
                write_x_zr(rd, read_x_zr(ra, &x).wrapping_sub(prod), &mut x);
            } else if (inst & 0xFFE0_FC00) == 0x9AC0_0C00 {
                let b = read_x_zr(rm, &x) as i64;
                let r = if b == 0 {
                    0
                } else {
                    (read_x_zr(rn, &x) as i64).wrapping_div(b)
                };
                write_x_zr(rd, r as u64, &mut x);
            } else if (inst & 0xFFE0_FC00) == 0x9AC0_0800 {
                let b = read_x_zr(rm, &x);
                let r = read_x_zr(rn, &x).checked_div(b).unwrap_or(0);
                write_x_zr(rd, r, &mut x);
            } else if (inst & 0xFFE0_FC00) == 0x9AC0_2000 {
                write_x_zr(
                    rd,
                    read_x_zr(rn, &x).wrapping_shl(read_x_zr(rm, &x) as u32),
                    &mut x,
                );
            } else if (inst & 0xFFE0_FC00) == 0x9AC0_2400 {
                write_x_zr(
                    rd,
                    read_x_zr(rn, &x).wrapping_shr(read_x_zr(rm, &x) as u32),
                    &mut x,
                );
            } else if (inst & 0xFFE0_FC00) == 0x9AC0_2800 {
                write_x_zr(
                    rd,
                    ((read_x_zr(rn, &x) as i64).wrapping_shr(read_x_zr(rm, &x) as u32)) as u64,
                    &mut x,
                );
            } else if (inst & 0xFFE0_0C00) == 0x9A80_0000 {
                // CSEL
                let cond = (inst >> 12) & 0xF;
                let val = if eval_cond(cond, fl_n, fl_z, fl_c, fl_v) {
                    read_x_zr(rn, &x)
                } else {
                    read_x_zr(rm, &x)
                };
                write_x_zr(rd, val, &mut x);
            } else if (inst & 0xFFE0_0C00) == 0x9A80_0400 {
                // CSINC / CSET
                let cond = (inst >> 12) & 0xF;
                let val = if eval_cond(cond, fl_n, fl_z, fl_c, fl_v) {
                    read_x_zr(rn, &x)
                } else {
                    read_x_zr(rm, &x).wrapping_add(1)
                };
                write_x_zr(rd, val, &mut x);
            } else if (inst & 0xFFC0_0000) == 0xF900_0000 {
                // STR Xt, [Xn, #imm12*8]
                let off = (((inst >> 10) & 0xFFF) as usize) * 8;
                self.write_u64(x[rn] as usize + off, read_x_zr(rd, &x))?;
            } else if (inst & 0xFFC0_0000) == 0xF940_0000 {
                // LDR Xt, [Xn, #imm12*8]
                let off = (((inst >> 10) & 0xFFF) as usize) * 8;
                let val = self.read_u64(x[rn] as usize + off)?;
                write_x_zr(rd, val, &mut x);
            } else if (inst & 0xFFC0_0000) == 0x3940_0000 {
                let off = ((inst >> 10) & 0xFFF) as usize;
                write_x_zr(rd, u64::from(self.mem[x[rn] as usize + off]), &mut x);
            } else if (inst & 0xFFC0_0000) == 0x3900_0000 {
                let off = ((inst >> 10) & 0xFFF) as usize;
                self.mem[x[rn] as usize + off] = read_x_zr(rd, &x) as u8;
            } else if (inst & 0xFFC0_0000) == 0x7940_0000 {
                let off = (((inst >> 10) & 0xFFF) as usize) * 2;
                let a = x[rn] as usize + off;
                let val = u16::from_le_bytes(self.mem[a..a + 2].try_into().unwrap());
                write_x_zr(rd, u64::from(val), &mut x);
            } else if (inst & 0xFFC0_0000) == 0x7900_0000 {
                let off = (((inst >> 10) & 0xFFF) as usize) * 2;
                let a = x[rn] as usize + off;
                self.mem[a..a + 2].copy_from_slice(&(read_x_zr(rd, &x) as u16).to_le_bytes());
            } else if (inst & 0xFFC0_0000) == 0xB940_0000 {
                let off = (((inst >> 10) & 0xFFF) as usize) * 4;
                let a = x[rn] as usize + off;
                let val = u32::from_le_bytes(self.mem[a..a + 4].try_into().unwrap());
                write_x_zr(rd, u64::from(val), &mut x);
            } else if (inst & 0xFFC0_0000) == 0xB900_0000 {
                let off = (((inst >> 10) & 0xFFF) as usize) * 4;
                let a = x[rn] as usize + off;
                self.mem[a..a + 4].copy_from_slice(&(read_x_zr(rd, &x) as u32).to_le_bytes());
            } else if (inst & 0xFFC0_0000) == 0xBD40_0000 {
                // LDR St, [Xn]
                let off = (((inst >> 10) & 0xFFF) as usize) * 4;
                let a = x[rn] as usize + off;
                v[rd] = [
                    u32::from_le_bytes(self.mem[a..a + 4].try_into().unwrap()),
                    0,
                    0,
                    0,
                ];
            } else if (inst & 0xFFC0_0000) == 0xBD00_0000 {
                let off = (((inst >> 10) & 0xFFF) as usize) * 4;
                let a = x[rn] as usize + off;
                self.mem[a..a + 4].copy_from_slice(&v[rd][0].to_le_bytes());
            } else if (inst & 0xFFC0_0000) == 0xFD40_0000 {
                let off = (((inst >> 10) & 0xFFF) as usize) * 8;
                let bits = self.read_u64(x[rn] as usize + off)?;
                v[rd] = [bits as u32, (bits >> 32) as u32, 0, 0];
            } else if (inst & 0xFFC0_0000) == 0xFD00_0000 {
                let off = (((inst >> 10) & 0xFFF) as usize) * 8;
                let bits = u64::from(v[rd][0]) | (u64::from(v[rd][1]) << 32);
                self.write_u64(x[rn] as usize + off, bits)?;
            } else if (inst & 0xFFFF_FC00) == 0x1E27_0000 {
                // FMOV Sd, Wn
                v[rd] = [read_x_zr(rn, &x) as u32, 0, 0, 0];
            } else if (inst & 0xFFFF_FC00) == 0x1E26_0000 {
                // FMOV Wd, Sn
                write_x_zr(rd, u64::from(v[rn][0]), &mut x);
            } else if (inst & 0xFFFF_FC00) == 0x9E67_0000 {
                let val = read_x_zr(rn, &x);
                v[rd] = [val as u32, (val >> 32) as u32, 0, 0];
            } else if (inst & 0xFFFF_FC00) == 0x9E66_0000 {
                let val = u64::from(v[rn][0]) | (u64::from(v[rn][1]) << 32);
                write_x_zr(rd, val, &mut x);
            } else if (inst & 0xFFE0_FC00) == 0x1E20_2800 {
                v[rd][0] = (f32::from_bits(v[rn][0]) + f32::from_bits(v[rm][0])).to_bits();
            } else if (inst & 0xFFE0_FC00) == 0x1E20_3800 {
                v[rd][0] = (f32::from_bits(v[rn][0]) - f32::from_bits(v[rm][0])).to_bits();
            } else if (inst & 0xFFE0_FC00) == 0x1E20_0800 {
                v[rd][0] = (f32::from_bits(v[rn][0]) * f32::from_bits(v[rm][0])).to_bits();
            } else if (inst & 0xFFE0_FC00) == 0x1E20_1800 {
                v[rd][0] = (f32::from_bits(v[rn][0]) / f32::from_bits(v[rm][0])).to_bits();
            } else if (inst & 0xFFE0_8000) == 0x1F00_0000 {
                // FMADD Sd, Sn, Sm, Sa
                let r = f32::from_bits(v[rn][0])
                    .mul_add(f32::from_bits(v[rm][0]), f32::from_bits(v[ra][0]));
                v[rd][0] = r.to_bits();
            } else if (inst & 0xFFE0_FC00) == 0x1E20_4800 {
                v[rd][0] = f32::from_bits(v[rn][0])
                    .max(f32::from_bits(v[rm][0]))
                    .to_bits();
            } else if (inst & 0xFFE0_FC00) == 0x1E20_5800 {
                v[rd][0] = f32::from_bits(v[rn][0])
                    .min(f32::from_bits(v[rm][0]))
                    .to_bits();
            } else if (inst & 0xFFFF_FC00) == 0x9E22_0000 {
                v[rd][0] = ((read_x_zr(rn, &x) as i64) as f32).to_bits();
            } else if (inst & 0xFFFF_FC00) == 0x9E23_0000 {
                v[rd][0] = (read_x_zr(rn, &x) as f32).to_bits();
            } else if (inst & 0xFFC0_0000) == 0x3DC0_0000 {
                // 128-bit NEON LDR Qt, [Xn, #imm12*16]
                self.neon_insts_executed += 1;
                let off = (((inst >> 10) & 0xFFF) as usize) * 16;
                let a = x[rn] as usize + off;
                for lane in 0..4 {
                    v[rd][lane] = u32::from_le_bytes(
                        self.mem[a + lane * 4..a + lane * 4 + 4].try_into().unwrap(),
                    );
                }
            } else if (inst & 0xFFE0_FC00) == 0x6E20_1C00 {
                // 128-bit NEON EOR Vd.16B, Vn.16B, Vm.16B
                self.neon_insts_executed += 1;
                for lane in 0..4 {
                    v[rd][lane] = v[rn][lane] ^ v[rm][lane];
                }
            } else if (inst & 0xFFE0_FC00) == 0x4E20_CC00 {
                // 128-bit NEON FMLA Vd.4S, Vn.4S, Vm.4S
                self.neon_insts_executed += 1;
                for lane in 0..4 {
                    let acc = f32::from_bits(v[rd][lane]);
                    let a = f32::from_bits(v[rn][lane]);
                    let b = f32::from_bits(v[rm][lane]);
                    v[rd][lane] = a.mul_add(b, acc).to_bits();
                }
            } else if (inst & 0xFFE0_FC00) == 0x4E20_D400 {
                // 128-bit NEON FADD Vd.4S, Vn.4S, Vm.4S
                self.neon_insts_executed += 1;
                for lane in 0..4 {
                    v[rd][lane] =
                        (f32::from_bits(v[rn][lane]) + f32::from_bits(v[rm][lane])).to_bits();
                }
            } else if (inst & 0xFFE0_FC00) == 0x6E20_D400 {
                // 128-bit NEON FADDP Vd.4S, Vn.4S, Vm.4S
                self.neon_insts_executed += 1;
                let a0 = f32::from_bits(v[rn][0]) + f32::from_bits(v[rn][1]);
                let a1 = f32::from_bits(v[rn][2]) + f32::from_bits(v[rn][3]);
                let b0 = f32::from_bits(v[rm][0]) + f32::from_bits(v[rm][1]);
                let b1 = f32::from_bits(v[rm][2]) + f32::from_bits(v[rm][3]);
                v[rd] = [a0.to_bits(), a1.to_bits(), b0.to_bits(), b1.to_bits()];
            } else {
                return Err(format!(
                    "unimplemented ARM64 instruction 0x{inst:08x} at PC 0x{pc:x}"
                ));
            }

            pc = next_pc;
        }
        Err("AArch64 emulator exceeded instruction budget".to_string())
    }

    fn read_u64(&self, addr: usize) -> Result<u64, String> {
        if addr + 8 > self.mem.len() {
            return Err(format!("ARM64 memory read OOB at 0x{addr:x}"));
        }
        Ok(u64::from_le_bytes(
            self.mem[addr..addr + 8].try_into().unwrap(),
        ))
    }

    fn write_u64(&mut self, addr: usize, val: u64) -> Result<(), String> {
        if addr + 8 > self.mem.len() {
            return Err(format!("ARM64 memory write OOB at 0x{addr:x}"));
        }
        self.mem[addr..addr + 8].copy_from_slice(&val.to_le_bytes());
        Ok(())
    }
}

fn sign_extend(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as u64) << shift) as i64 >> shift
}

fn eval_cond(cond: u32, n: bool, z: bool, c: bool, v: bool) -> bool {
    match cond & 0xF {
        0x0 => z,              // EQ
        0x1 => !z,             // NE
        0x2 => c,              // CS/HS
        0x3 => !c,             // CC/LO
        0x8 => c && !z,        // HI
        0x9 => !c || z,        // LS
        0xA => n == v,         // GE
        0xB => n != v,         // LT
        0xC => !z && (n == v), // GT
        0xD => z || (n != v),  // LE
        _ => false,
    }
}
