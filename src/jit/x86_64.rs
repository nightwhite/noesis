//! Pure-Rust Strongly-Typed `x86_64` Machine-Code Assembler with Label Backpatching.
//!
//! Zero external dependencies. Encodes System V AMD64 machine code directly into a
//! contiguous byte buffer with support for:
//! - Forward & backward label backpatching (`jmp`, `jcc`, direct `call_label`, indirect `call_reg`)
//! - RIP-relative `.rodata` relocations (`lea_rip_rodata`)
//! - Full GP64/32/16/8 ALU, shifts, rotates, multiply/divide, bit manipulation
//!   (`bswap`, `popcnt`, `lzcnt`, `tzcnt`), `cmp`, `test`, `setcc`, `cmovcc`, `movzx`/`movsx`
//! - SSE2 scalar `f32`/`f64` arithmetic, comparisons, and conversions
//! - Indexed memory addressing (`[base + disp]` and `[base + index * scale + disp]`)
//!   and architectural `prefetcht0`

use crate::jit::memory::RodataReloc;

/// 64-bit General-Purpose x86_64 Register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    /// System V AMD64 integer argument register order (`RDI, RSI, RDX, RCX, R8, R9`).
    pub const SYSV_ARGS: [Reg; 6] = [Reg::Rdi, Reg::Rsi, Reg::Rdx, Reg::Rcx, Reg::R8, Reg::R9];

    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn low(self) -> u8 {
        (self as u8) & 7
    }

    #[inline]
    pub const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
}

/// 128-bit SSE2 XMM Register (`XMM0..XMM15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Xmm {
    Xmm0 = 0,
    Xmm1 = 1,
    Xmm2 = 2,
    Xmm3 = 3,
    Xmm4 = 4,
    Xmm5 = 5,
    Xmm6 = 6,
    Xmm7 = 7,
    Xmm8 = 8,
    Xmm9 = 9,
    Xmm10 = 10,
    Xmm11 = 11,
    Xmm12 = 12,
    Xmm13 = 13,
    Xmm14 = 14,
    Xmm15 = 15,
}

impl Xmm {
    /// System V AMD64 SSE argument register order (`XMM0..XMM7`).
    pub const SYSV_ARGS: [Xmm; 8] = [
        Xmm::Xmm0,
        Xmm::Xmm1,
        Xmm::Xmm2,
        Xmm::Xmm3,
        Xmm::Xmm4,
        Xmm::Xmm5,
        Xmm::Xmm6,
        Xmm::Xmm7,
    ];

    #[inline]
    pub const fn low(self) -> u8 {
        (self as u8) & 7
    }

    #[inline]
    pub const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
}

/// x86_64 Condition Code (`cc` nibble for `jcc`, `setcc`, `cmovcc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    /// Overflow (`OF == 1`)
    O = 0x0,
    /// Not overflow (`OF == 0`)
    No = 0x1,
    /// Below / carry (`CF == 1`, unsigned `<`)
    B = 0x2,
    /// Above or equal / not carry (`CF == 0`, unsigned `>=`)
    Ae = 0x3,
    /// Equal / zero (`ZF == 1`)
    E = 0x4,
    /// Not equal / not zero (`ZF == 0`)
    Ne = 0x5,
    /// Below or equal (`CF == 1 || ZF == 1`, unsigned `<=`)
    Be = 0x6,
    /// Above (`CF == 0 && ZF == 0`, unsigned `>`)
    A = 0x7,
    /// Sign / negative (`SF == 1`)
    S = 0x8,
    /// Not sign / non-negative (`SF == 0`)
    Ns = 0x9,
    /// Parity / unordered NaN (`PF == 1`)
    P = 0xA,
    /// Not parity / ordered (`PF == 0`)
    Np = 0xB,
    /// Signed less (`SF != OF`)
    L = 0xC,
    /// Signed greater or equal (`SF == OF`)
    Ge = 0xD,
    /// Signed less or equal (`ZF == 1 || SF != OF`)
    Le = 0xE,
    /// Signed greater (`ZF == 0 && SF == OF`)
    G = 0xF,
}

/// SIB scale factor for indexed memory operands `[base + index * scale + disp]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Scale {
    S1 = 0,
    S2 = 1,
    S4 = 2,
    S8 = 3,
}

impl Scale {
    pub fn from_bytes(bytes: usize) -> Option<Self> {
        match bytes {
            1 => Some(Self::S1),
            2 => Some(Self::S2),
            4 => Some(Self::S4),
            8 => Some(Self::S8),
            _ => None,
        }
    }
}

/// Opaque code label identifier for control-flow and function-entry backpatching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub usize);

#[derive(Debug, Clone, Copy)]
struct LabelFixup {
    /// Offset of the 4-byte `rel32` field in `buf`.
    disp_offset: usize,
    /// Target label whose bound offset will be patched into `disp_offset`.
    target: Label,
}

/// Direct single-pass `x86_64` machine-code encoder.
pub struct Assembler {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<LabelFixup>,
    rodata_relocs: Vec<RodataReloc>,
}

impl Assembler {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            labels: Vec::new(),
            fixups: Vec::new(),
            rodata_relocs: Vec::new(),
        }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn create_label(&mut self) -> Label {
        let id = Label(self.labels.len());
        self.labels.push(None);
        id
    }

    #[inline]
    pub fn bind_label(&mut self, label: Label) {
        debug_assert!(
            self.labels[label.0].is_none(),
            "label {:?} bound more than once",
            label
        );
        self.labels[label.0] = Some(self.buf.len());
    }

    #[inline]
    pub fn label_offset(&self, label: Label) -> Option<usize> {
        self.labels.get(label.0).copied().flatten()
    }

    /// Resolves all recorded `jmp` / `jcc` / `call_label` relative displacements
    /// and returns `(code_bytes, rodata_relocs)`.
    pub fn finish(mut self) -> Result<(Vec<u8>, Vec<RodataReloc>), String> {
        for fix in &self.fixups {
            let target_off = self.labels[fix.target.0]
                .ok_or_else(|| format!("unbound x86_64 label {:?}", fix.target))?;
            let next_ip = fix.disp_offset + 4;
            let rel = (target_off as isize) - (next_ip as isize);
            let rel32 = i32::try_from(rel)
                .map_err(|_| format!("x86_64 branch displacement {rel} exceeds i32 range"))?;
            self.buf[fix.disp_offset..fix.disp_offset + 4].copy_from_slice(&rel32.to_le_bytes());
        }
        Ok((self.buf, self.rodata_relocs))
    }

    // ------------------------------------------------------------------------
    // Low-Level Encoding Helpers
    // ------------------------------------------------------------------------

    #[inline]
    fn emit_u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline]
    fn emit_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_rex(&mut self, w: u8, r: u8, x: u8, b: u8, force: bool) {
        let bits = (w << 3) | (r << 2) | (x << 1) | b;
        if force || bits != 0 {
            self.emit_u8(0x40 | bits);
        }
    }

    #[inline]
    fn emit_modrm_rr(&mut self, reg_low: u8, rm_low: u8) {
        self.emit_u8(0xC0 | ((reg_low & 7) << 3) | (rm_low & 7));
    }

    /// Emits ModRM (+ SIB if needed + disp8/disp32) for `[base + disp]`.
    fn emit_mem_base_disp(&mut self, reg_low: u8, base: Reg, disp: i32) {
        let reg_field = (reg_low & 7) << 3;
        let base_low = base.low();
        let needs_sib = base_low == 4; // RSP or R12

        if disp == 0 && base_low != 5 {
            // mod = 00
            self.emit_u8(reg_field | base_low);
            if needs_sib {
                self.emit_u8(0x24); // [rsp/r12]
            }
        } else if (-128..=127).contains(&disp) {
            // mod = 01 + disp8
            self.emit_u8(0x40 | reg_field | base_low);
            if needs_sib {
                self.emit_u8(0x24);
            }
            self.emit_u8(disp as i8 as u8);
        } else {
            // mod = 10 + disp32
            self.emit_u8(0x80 | reg_field | base_low);
            if needs_sib {
                self.emit_u8(0x24);
            }
            self.emit_i32(disp);
        }
    }

    /// Emits ModRM + SIB (+ disp) for `[base + index * scale + disp]`.
    /// `index` MUST NOT be `Reg::Rsp`.
    fn emit_mem_sib(&mut self, reg_low: u8, base: Reg, index: Reg, scale: Scale, disp: i32) {
        debug_assert_ne!(index, Reg::Rsp, "RSP cannot be used as SIB index register");
        let reg_field = (reg_low & 7) << 3;
        let base_low = base.low();
        let sib = ((scale as u8) << 6) | (index.low() << 3) | base_low;

        if disp == 0 && base_low != 5 {
            self.emit_u8(reg_field | 0x04);
            self.emit_u8(sib);
        } else if (-128..=127).contains(&disp) {
            self.emit_u8(0x40 | reg_field | 0x04);
            self.emit_u8(sib);
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_u8(0x80 | reg_field | 0x04);
            self.emit_u8(sib);
            self.emit_i32(disp);
        }
    }

    // ------------------------------------------------------------------------
    // Control Flow & Stack Frame
    // ------------------------------------------------------------------------

    pub fn nop(&mut self) {
        self.emit_u8(0x90);
    }

    pub fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    pub fn ud2(&mut self) {
        self.emit_u8(0x0F);
        self.emit_u8(0x0B);
    }

    /// Aligns the current code offset to `align` (power of 2) using NOP bytes.
    pub fn align_code(&mut self, align: usize) {
        debug_assert!(align.is_power_of_two());
        while (self.buf.len() & (align - 1)) != 0 {
            self.emit_u8(0x90);
        }
    }

    pub fn push(&mut self, reg: Reg) {
        self.emit_rex(0, 0, 0, reg.hi(), false);
        self.emit_u8(0x50 + reg.low());
    }

    pub fn pop(&mut self, reg: Reg) {
        self.emit_rex(0, 0, 0, reg.hi(), false);
        self.emit_u8(0x58 + reg.low());
    }

    pub fn jmp(&mut self, target: Label) {
        self.emit_u8(0xE9);
        let disp_offset = self.buf.len();
        self.emit_i32(0);
        self.fixups.push(LabelFixup {
            disp_offset,
            target,
        });
    }

    pub fn jcc(&mut self, cond: Cond, target: Label) {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 + (cond as u8));
        let disp_offset = self.buf.len();
        self.emit_i32(0);
        self.fixups.push(LabelFixup {
            disp_offset,
            target,
        });
    }

    pub fn call_label(&mut self, target: Label) {
        self.emit_u8(0xE8);
        let disp_offset = self.buf.len();
        self.emit_i32(0);
        self.fixups.push(LabelFixup {
            disp_offset,
            target,
        });
    }

    pub fn call_reg(&mut self, target: Reg) {
        self.emit_rex(0, 0, 0, target.hi(), false);
        self.emit_u8(0xFF);
        self.emit_modrm_rr(2, target.low());
    }

    // ------------------------------------------------------------------------
    // GP Moves, Immediates & Address Calculation
    // ------------------------------------------------------------------------

    /// `mov dst, src` (64-bit). Does not modify flags.
    pub fn mov_rr(&mut self, dst: Reg, src: Reg) {
        if dst == src {
            return;
        }
        self.emit_rex(1, src.hi(), 0, dst.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_rr(src.low(), dst.low());
    }

    /// `mov dst32, src32` (32-bit, zero-extends to 64-bit!). Does not modify flags.
    pub fn mov32_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(0, src.hi(), 0, dst.hi(), false);
        self.emit_u8(0x89);
        self.emit_modrm_rr(src.low(), dst.low());
    }

    /// `mov dst, imm64`. NEVER modifies CPU flags (safe between `cmp` and `cmovcc`).
    pub fn mov_ri64(&mut self, dst: Reg, imm: u64) {
        if imm <= u64::from(u32::MAX) {
            // `mov r32, imm32` zero-extends to 64-bit and does not touch flags.
            self.mov_ri32(dst, imm as u32);
        } else if (imm as i64) >= i64::from(i32::MIN) && (imm as i64) <= i64::from(i32::MAX) {
            // `mov r/m64, sign-extended imm32`
            self.emit_rex(1, 0, 0, dst.hi(), false);
            self.emit_u8(0xC7);
            self.emit_modrm_rr(0, dst.low());
            self.emit_i32(imm as i32);
        } else {
            self.emit_rex(1, 0, 0, dst.hi(), false);
            self.emit_u8(0xB8 + dst.low());
            self.emit_u64(imm);
        }
    }

    /// `mov dst32, imm32` (zero-extends to 64-bit). Does not modify flags.
    pub fn mov_ri32(&mut self, dst: Reg, imm: u32) {
        self.emit_rex(0, 0, 0, dst.hi(), false);
        self.emit_u8(0xB8 + dst.low());
        self.emit_u32(imm);
    }

    /// `lea dst, [base + disp]` (64-bit).
    pub fn lea(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(1, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x8D);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    /// `lea dst, [base + index * scale + disp]` (64-bit).
    pub fn lea_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: Scale, disp: i32) {
        self.emit_rex(1, dst.hi(), index.hi(), base.hi(), false);
        self.emit_u8(0x8D);
        self.emit_mem_sib(dst.low(), base, index, scale, disp);
    }

    /// `lea dst, [rip + rodata_off]` — patched when `ExecMemory` is finalized.
    pub fn lea_rip_rodata(&mut self, dst: Reg, rodata_offset: usize) {
        self.emit_rex(1, dst.hi(), 0, 0, false);
        self.emit_u8(0x8D);
        self.emit_u8((dst.low() << 3) | 0x05); // mod=00, rm=101 => [rip + disp32]
        let disp_offset = self.buf.len();
        self.emit_i32(0);
        self.rodata_relocs.push(RodataReloc {
            disp_offset,
            next_ip_offset: disp_offset + 4,
            rodata_offset,
        });
    }

    // ------------------------------------------------------------------------
    // GP Memory Loads & Stores (`[base + disp]` and `[base + idx*scale + disp]`)
    // ------------------------------------------------------------------------

    pub fn load64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(1, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x8B);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    /// Loads `u32` zero-extended into 64-bit `dst`.
    pub fn load32_zx(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x8B);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    /// Loads `i32` sign-extended into 64-bit `dst` (`movsxd`).
    pub fn load32_sx(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(1, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x63);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    pub fn load16_zx(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    pub fn load16_sx(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(1, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    pub fn load8_zx(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    pub fn load8_sx(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(1, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    pub fn store64(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex(1, src.hi(), 0, base.hi(), false);
        self.emit_u8(0x89);
        self.emit_mem_base_disp(src.low(), base, disp);
    }

    pub fn store32(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex(0, src.hi(), 0, base.hi(), false);
        self.emit_u8(0x89);
        self.emit_mem_base_disp(src.low(), base, disp);
    }

    pub fn store16(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(0, src.hi(), 0, base.hi(), false);
        self.emit_u8(0x89);
        self.emit_mem_base_disp(src.low(), base, disp);
    }

    pub fn store8(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex(0, src.hi(), 0, base.hi(), src.code() >= 4);
        self.emit_u8(0x88);
        self.emit_mem_base_disp(src.low(), base, disp);
    }

    // Indexed loads & stores `[base + idx * scale + disp]`

    pub fn load64_idx(&mut self, dst: Reg, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_rex(1, dst.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x8B);
        self.emit_mem_sib(dst.low(), base, idx, scale, disp);
    }

    pub fn load32_zx_idx(&mut self, dst: Reg, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_rex(0, dst.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x8B);
        self.emit_mem_sib(dst.low(), base, idx, scale, disp);
    }

    pub fn load32_sx_idx(&mut self, dst: Reg, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_rex(1, dst.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x63);
        self.emit_mem_sib(dst.low(), base, idx, scale, disp);
    }

    pub fn load16_zx_idx(&mut self, dst: Reg, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_rex(0, dst.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_mem_sib(dst.low(), base, idx, scale, disp);
    }

    pub fn load16_sx_idx(&mut self, dst: Reg, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_rex(1, dst.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_mem_sib(dst.low(), base, idx, scale, disp);
    }

    pub fn load8_zx_idx(&mut self, dst: Reg, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_rex(0, dst.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_mem_sib(dst.low(), base, idx, scale, disp);
    }

    pub fn load8_sx_idx(&mut self, dst: Reg, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_rex(1, dst.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_mem_sib(dst.low(), base, idx, scale, disp);
    }

    pub fn store64_idx(&mut self, base: Reg, idx: Reg, scale: Scale, disp: i32, src: Reg) {
        self.emit_rex(1, src.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x89);
        self.emit_mem_sib(src.low(), base, idx, scale, disp);
    }

    pub fn store32_idx(&mut self, base: Reg, idx: Reg, scale: Scale, disp: i32, src: Reg) {
        self.emit_rex(0, src.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x89);
        self.emit_mem_sib(src.low(), base, idx, scale, disp);
    }

    pub fn store16_idx(&mut self, base: Reg, idx: Reg, scale: Scale, disp: i32, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(0, src.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x89);
        self.emit_mem_sib(src.low(), base, idx, scale, disp);
    }

    pub fn store8_idx(&mut self, base: Reg, idx: Reg, scale: Scale, disp: i32, src: Reg) {
        self.emit_rex(0, src.hi(), idx.hi(), base.hi(), src.code() >= 4);
        self.emit_u8(0x88);
        self.emit_mem_sib(src.low(), base, idx, scale, disp);
    }

    /// `prefetcht0 [base + idx * scale + disp]` (non-faulting L1 cache prefetch).
    pub fn prefetcht0_idx(&mut self, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_rex(0, 0, idx.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x18);
        self.emit_mem_sib(1, base, idx, scale, disp);
    }

    /// `prefetcht0 [base + disp]`.
    pub fn prefetcht0(&mut self, base: Reg, disp: i32) {
        self.emit_rex(0, 0, 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x18);
        self.emit_mem_base_disp(1, base, disp);
    }

    // ------------------------------------------------------------------------
    // GP Integer ALU (64-bit & 32-bit)
    // ------------------------------------------------------------------------

    fn emit_alu64_rr(&mut self, opcode: u8, dst: Reg, src: Reg) {
        self.emit_rex(1, src.hi(), 0, dst.hi(), false);
        self.emit_u8(opcode);
        self.emit_modrm_rr(src.low(), dst.low());
    }

    fn emit_alu32_rr(&mut self, opcode: u8, dst: Reg, src: Reg) {
        self.emit_rex(0, src.hi(), 0, dst.hi(), false);
        self.emit_u8(opcode);
        self.emit_modrm_rr(src.low(), dst.low());
    }

    fn emit_alu64_imm(&mut self, slash: u8, dst: Reg, imm: i32) {
        self.emit_rex(1, 0, 0, dst.hi(), false);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm_rr(slash, dst.low());
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_rr(slash, dst.low());
            self.emit_i32(imm);
        }
    }

    fn emit_alu32_imm(&mut self, slash: u8, dst: Reg, imm: i32) {
        self.emit_rex(0, 0, 0, dst.hi(), false);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm_rr(slash, dst.low());
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_rr(slash, dst.low());
            self.emit_i32(imm);
        }
    }

    pub fn add64(&mut self, dst: Reg, src: Reg) {
        self.emit_alu64_rr(0x01, dst, src);
    }
    pub fn add64_imm(&mut self, dst: Reg, imm: i32) {
        self.emit_alu64_imm(0, dst, imm);
    }
    pub fn adc64(&mut self, dst: Reg, src: Reg) {
        self.emit_alu64_rr(0x11, dst, src);
    }
    pub fn adc64_imm(&mut self, dst: Reg, imm: i32) {
        self.emit_alu64_imm(2, dst, imm);
    }
    pub fn sub64(&mut self, dst: Reg, src: Reg) {
        self.emit_alu64_rr(0x29, dst, src);
    }
    pub fn sub64_imm(&mut self, dst: Reg, imm: i32) {
        self.emit_alu64_imm(5, dst, imm);
    }
    pub fn sbb64(&mut self, dst: Reg, src: Reg) {
        self.emit_alu64_rr(0x19, dst, src);
    }
    pub fn and64(&mut self, dst: Reg, src: Reg) {
        self.emit_alu64_rr(0x21, dst, src);
    }
    pub fn and64_imm(&mut self, dst: Reg, imm: i32) {
        self.emit_alu64_imm(4, dst, imm);
    }
    pub fn or64(&mut self, dst: Reg, src: Reg) {
        self.emit_alu64_rr(0x09, dst, src);
    }
    pub fn or64_imm(&mut self, dst: Reg, imm: i32) {
        self.emit_alu64_imm(1, dst, imm);
    }
    pub fn xor64(&mut self, dst: Reg, src: Reg) {
        self.emit_alu64_rr(0x31, dst, src);
    }
    pub fn xor64_imm(&mut self, dst: Reg, imm: i32) {
        self.emit_alu64_imm(6, dst, imm);
    }
    pub fn cmp64(&mut self, lhs: Reg, rhs: Reg) {
        self.emit_alu64_rr(0x39, lhs, rhs);
    }
    pub fn cmp64_imm(&mut self, lhs: Reg, imm: i32) {
        self.emit_alu64_imm(7, lhs, imm);
    }
    pub fn test64(&mut self, lhs: Reg, rhs: Reg) {
        self.emit_alu64_rr(0x85, lhs, rhs);
    }

    pub fn add32(&mut self, dst: Reg, src: Reg) {
        self.emit_alu32_rr(0x01, dst, src);
    }
    pub fn sub32(&mut self, dst: Reg, src: Reg) {
        self.emit_alu32_rr(0x29, dst, src);
    }
    pub fn sub32_imm(&mut self, dst: Reg, imm: i32) {
        self.emit_alu32_imm(5, dst, imm);
    }
    pub fn or32_imm(&mut self, dst: Reg, imm: i32) {
        self.emit_alu32_imm(1, dst, imm);
    }
    pub fn xor32(&mut self, dst: Reg, src: Reg) {
        self.emit_alu32_rr(0x31, dst, src);
    }
    pub fn cmp32(&mut self, lhs: Reg, rhs: Reg) {
        self.emit_alu32_rr(0x39, lhs, rhs);
    }
    pub fn test32(&mut self, lhs: Reg, rhs: Reg) {
        self.emit_alu32_rr(0x85, lhs, rhs);
    }

    /// `test reg8, imm8`
    pub fn test8_imm(&mut self, reg: Reg, imm: u8) {
        self.emit_rex(0, 0, 0, reg.hi(), reg.code() >= 4);
        self.emit_u8(0xF6);
        self.emit_modrm_rr(0, reg.low());
        self.emit_u8(imm);
    }

    pub fn neg64(&mut self, dst: Reg) {
        self.emit_rex(1, 0, 0, dst.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(3, dst.low());
    }

    pub fn not64(&mut self, dst: Reg) {
        self.emit_rex(1, 0, 0, dst.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(2, dst.low());
    }

    /// `imul dst64, src64` (signed/unsigned low 64 bits).
    pub fn imul64_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    /// Unsigned full widening multiply `RDX:RAX = RAX * src`. Sets `OF=CF=(RDX != 0)`.
    pub fn mul64(&mut self, src: Reg) {
        self.emit_rex(1, 0, 0, src.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(4, src.low());
    }

    /// Signed full widening multiply `RDX:RAX = RAX * src`.
    pub fn imul64_full(&mut self, src: Reg) {
        self.emit_rex(1, 0, 0, src.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(5, src.low());
    }

    /// Sign-extend `RAX` into `RDX:RAX`.
    pub fn cqo(&mut self) {
        self.emit_u8(0x48);
        self.emit_u8(0x99);
    }

    /// Unsigned divide `RDX:RAX / src` -> quotient in `RAX`, remainder in `RDX`.
    pub fn div64(&mut self, src: Reg) {
        self.emit_rex(1, 0, 0, src.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(6, src.low());
    }

    /// Signed divide `RDX:RAX / src` -> quotient in `RAX`, remainder in `RDX`.
    pub fn idiv64(&mut self, src: Reg) {
        self.emit_rex(1, 0, 0, src.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(7, src.low());
    }

    // ------------------------------------------------------------------------
    // Shifts & Rotates (64/32/16/8-bit by CL and imm8)
    // ------------------------------------------------------------------------

    fn emit_shift64_cl(&mut self, slash: u8, dst: Reg) {
        self.emit_rex(1, 0, 0, dst.hi(), false);
        self.emit_u8(0xD3);
        self.emit_modrm_rr(slash, dst.low());
    }

    fn emit_shift32_cl(&mut self, slash: u8, dst: Reg) {
        self.emit_rex(0, 0, 0, dst.hi(), false);
        self.emit_u8(0xD3);
        self.emit_modrm_rr(slash, dst.low());
    }

    fn emit_shift16_cl(&mut self, slash: u8, dst: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(0, 0, 0, dst.hi(), false);
        self.emit_u8(0xD3);
        self.emit_modrm_rr(slash, dst.low());
    }

    fn emit_shift8_cl(&mut self, slash: u8, dst: Reg) {
        self.emit_rex(0, 0, 0, dst.hi(), dst.code() >= 4);
        self.emit_u8(0xD2);
        self.emit_modrm_rr(slash, dst.low());
    }

    fn emit_shift64_imm(&mut self, slash: u8, dst: Reg, imm: u8) {
        self.emit_rex(1, 0, 0, dst.hi(), false);
        self.emit_u8(0xC1);
        self.emit_modrm_rr(slash, dst.low());
        self.emit_u8(imm);
    }

    pub fn shl64_cl(&mut self, dst: Reg) {
        self.emit_shift64_cl(4, dst);
    }
    pub fn shr64_cl(&mut self, dst: Reg) {
        self.emit_shift64_cl(5, dst);
    }
    pub fn sar64_cl(&mut self, dst: Reg) {
        self.emit_shift64_cl(7, dst);
    }
    pub fn rol64_cl(&mut self, dst: Reg) {
        self.emit_shift64_cl(0, dst);
    }
    pub fn ror64_cl(&mut self, dst: Reg) {
        self.emit_shift64_cl(1, dst);
    }
    pub fn rol32_cl(&mut self, dst: Reg) {
        self.emit_shift32_cl(0, dst);
    }
    pub fn ror32_cl(&mut self, dst: Reg) {
        self.emit_shift32_cl(1, dst);
    }
    pub fn rol16_cl(&mut self, dst: Reg) {
        self.emit_shift16_cl(0, dst);
    }
    pub fn ror16_cl(&mut self, dst: Reg) {
        self.emit_shift16_cl(1, dst);
    }
    pub fn rol8_cl(&mut self, dst: Reg) {
        self.emit_shift8_cl(0, dst);
    }
    pub fn ror8_cl(&mut self, dst: Reg) {
        self.emit_shift8_cl(1, dst);
    }

    pub fn shl64_imm(&mut self, dst: Reg, imm: u8) {
        self.emit_shift64_imm(4, dst, imm);
    }
    pub fn shr64_imm(&mut self, dst: Reg, imm: u8) {
        self.emit_shift64_imm(5, dst, imm);
    }
    pub fn sar64_imm(&mut self, dst: Reg, imm: u8) {
        self.emit_shift64_imm(7, dst, imm);
    }

    /// `rol r16, imm8` (used for 16-bit byte swap with `imm = 8`).
    pub fn rol16_imm(&mut self, dst: Reg, imm: u8) {
        self.emit_u8(0x66);
        self.emit_rex(0, 0, 0, dst.hi(), false);
        self.emit_u8(0xC1);
        self.emit_modrm_rr(0, dst.low());
        self.emit_u8(imm);
    }

    // ------------------------------------------------------------------------
    // Conditional Set, Conditional Move, Extensions & Bit Manipulation
    // ------------------------------------------------------------------------

    /// `setcc dst8` (always emits REX when `dst >= 4` to avoid AH/CH/DH/BH).
    pub fn setcc(&mut self, cond: Cond, dst: Reg) {
        self.emit_rex(0, 0, 0, dst.hi(), dst.code() >= 4);
        self.emit_u8(0x0F);
        self.emit_u8(0x90 + (cond as u8));
        self.emit_modrm_rr(0, dst.low());
    }

    /// `cmovcc dst64, src64`
    pub fn cmovcc64(&mut self, cond: Cond, dst: Reg, src: Reg) {
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x40 + (cond as u8));
        self.emit_modrm_rr(dst.low(), src.low());
    }

    /// Zero-extend low 8 bits of `src` into 64-bit `dst`. Does not modify flags.
    pub fn movzx64_r8(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(0, dst.hi(), 0, src.hi(), src.code() >= 4);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    /// Zero-extend low 16 bits of `src` into 64-bit `dst`. Does not modify flags.
    pub fn movzx64_r16(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    /// Sign-extend low 8 bits of `src` into 64-bit `dst`. Does not modify flags.
    pub fn movsx64_r8(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    /// Sign-extend low 16 bits of `src` into 64-bit `dst`. Does not modify flags.
    pub fn movsx64_r16(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    /// Sign-extend low 32 bits of `src` into 64-bit `dst` (`movsxd`). Does not modify flags.
    pub fn movsxd(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x63);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn bswap64(&mut self, dst: Reg) {
        self.emit_rex(1, 0, 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xC8 + dst.low());
    }

    pub fn bswap32(&mut self, dst: Reg) {
        self.emit_rex(0, 0, 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xC8 + dst.low());
    }

    pub fn popcnt64(&mut self, dst: Reg, src: Reg) {
        self.emit_u8(0xF3);
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB8);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn lzcnt64(&mut self, dst: Reg, src: Reg) {
        self.emit_u8(0xF3);
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBD);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn lzcnt32(&mut self, dst: Reg, src: Reg) {
        self.emit_u8(0xF3);
        self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBD);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn tzcnt64(&mut self, dst: Reg, src: Reg) {
        self.emit_u8(0xF3);
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBC);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn tzcnt32(&mut self, dst: Reg, src: Reg) {
        self.emit_u8(0xF3);
        self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBC);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    // ------------------------------------------------------------------------
    // SSE2 Scalar Float (`f32` / `f64`) Moves, Arithmetic & Conversions
    // ------------------------------------------------------------------------

    fn emit_sse_rr(&mut self, prefix: Option<u8>, opcode: u8, dst: Xmm, src: Xmm) {
        if let Some(p) = prefix {
            self.emit_u8(p);
        }
        self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(opcode);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn movaps_rr(&mut self, dst: Xmm, src: Xmm) {
        if dst == src {
            return;
        }
        self.emit_sse_rr(None, 0x28, dst, src);
    }

    pub fn movss_load(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_u8(0xF3);
        self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    pub fn movss_store(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_rex(0, src.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_mem_base_disp(src.low(), base, disp);
    }

    pub fn movsd_load(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_u8(0xF2);
        self.emit_rex(0, dst.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_mem_base_disp(dst.low(), base, disp);
    }

    pub fn movsd_store(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_rex(0, src.hi(), 0, base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_mem_base_disp(src.low(), base, disp);
    }

    pub fn movss_load_idx(&mut self, dst: Xmm, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_u8(0xF3);
        self.emit_rex(0, dst.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_mem_sib(dst.low(), base, idx, scale, disp);
    }

    pub fn movss_store_idx(&mut self, base: Reg, idx: Reg, scale: Scale, disp: i32, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_rex(0, src.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_mem_sib(src.low(), base, idx, scale, disp);
    }

    pub fn movsd_load_idx(&mut self, dst: Xmm, base: Reg, idx: Reg, scale: Scale, disp: i32) {
        self.emit_u8(0xF2);
        self.emit_rex(0, dst.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_mem_sib(dst.low(), base, idx, scale, disp);
    }

    pub fn movsd_store_idx(&mut self, base: Reg, idx: Reg, scale: Scale, disp: i32, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_rex(0, src.hi(), idx.hi(), base.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_mem_sib(src.low(), base, idx, scale, disp);
    }

    /// `movd dst_xmm, src_gp32`
    pub fn movd_xmm_r32(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    /// `movd dst_gp32, src_xmm`
    pub fn movd_r32_xmm(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(0, src.hi(), 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_modrm_rr(src.low(), dst.low());
    }

    /// `movq dst_xmm, src_gp64`
    pub fn movq_xmm_r64(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    /// `movq dst_gp64, src_xmm`
    pub fn movq_r64_xmm(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(1, src.hi(), 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_modrm_rr(src.low(), dst.low());
    }

    pub fn addss(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF3), 0x58, dst, src);
    }
    pub fn addsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF2), 0x58, dst, src);
    }
    pub fn subss(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF3), 0x5C, dst, src);
    }
    pub fn subsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF2), 0x5C, dst, src);
    }
    pub fn mulss(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF3), 0x59, dst, src);
    }
    pub fn mulsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF2), 0x59, dst, src);
    }
    pub fn divss(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF3), 0x5E, dst, src);
    }
    pub fn divsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF2), 0x5E, dst, src);
    }
    pub fn sqrtss(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF3), 0x51, dst, src);
    }
    pub fn sqrtsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF2), 0x51, dst, src);
    }
    pub fn minss(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF3), 0x5D, dst, src);
    }
    pub fn minsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF2), 0x5D, dst, src);
    }
    pub fn maxss(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF3), 0x5F, dst, src);
    }
    pub fn maxsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF2), 0x5F, dst, src);
    }
    pub fn ucomiss(&mut self, lhs: Xmm, rhs: Xmm) {
        self.emit_sse_rr(None, 0x2E, lhs, rhs);
    }
    pub fn ucomisd(&mut self, lhs: Xmm, rhs: Xmm) {
        self.emit_sse_rr(Some(0x66), 0x2E, lhs, rhs);
    }
    pub fn xorps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(None, 0x57, dst, src);
    }
    pub fn xorpd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0x66), 0x57, dst, src);
    }
    pub fn andps(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(None, 0x54, dst, src);
    }
    pub fn andpd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0x66), 0x54, dst, src);
    }

    pub fn cvtsi2ss32(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0xF3);
        self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn cvtsi2ss64(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0xF3);
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn cvtsi2sd32(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0xF2);
        self.emit_rex(0, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn cvtsi2sd64(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0xF2);
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn cvttss2si64(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn cvttsd2si64(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_rex(1, dst.hi(), 0, src.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_modrm_rr(dst.low(), src.low());
    }

    pub fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF3), 0x5A, dst, src);
    }

    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(Some(0xF2), 0x5A, dst, src);
    }
}
