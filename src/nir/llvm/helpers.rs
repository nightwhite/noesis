//! On-Demand LLVM 18 External Declarations & Internal Freestanding Runtime Helpers.
//!
//! Emits declarations and `internal fastcc` helper functions **only when actually
//! referenced** by the lowered `NirModule`, guaranteeing that bare-metal `no_std`
//! modules stay 100% free of libc / libm symbols.

use std::collections::BTreeSet;

use crate::nir::llvm::target::TargetTriple;

/// Tracks all module-level LLVM intrinsics, external libc/libm declarations,
/// and internal helper functions needed by a compiled `NirModule`.
#[derive(Debug, Default)]
pub struct ModuleDecls {
    intrinsics: BTreeSet<String>,
    libm_decls: BTreeSet<String>,
    libc_alloc_decls: BTreeSet<String>,
    extern_decls: BTreeSet<String>,
    pub uses_libm: bool,
    pub uses_libc_alloc: bool,
    pub need_f16: bool,
    pub need_bf16: bool,
    pub need_aligned_alloc: bool,
    pub need_mul_hi_u128: bool,
    pub need_mul_hi_i128: bool,
}

impl ModuleDecls {
    /// Registers an LLVM intrinsic declaration line (e.g. `declare i32 @llvm.ctlz.i32(i32, i1 immarg)`).
    pub fn add_intrinsic(&mut self, decl: impl Into<String>) {
        self.intrinsics.insert(decl.into());
    }

    /// Registers an external libm math declaration (e.g. `declare float @atan2f(float, float)`).
    pub fn add_libm(&mut self, decl: impl Into<String>) {
        self.uses_libm = true;
        self.libm_decls.insert(decl.into());
    }

    /// Marks that an LLVM math intrinsic (e.g. `sin`, `cos`, `exp`) may lower to libm.
    pub fn note_libm_needed(&mut self) {
        self.uses_libm = true;
    }

    /// Registers an external libc allocator declaration (`calloc`, `posix_memalign`, `free`).
    pub fn add_libc_alloc(&mut self, decl: impl Into<String>) {
        self.uses_libc_alloc = true;
        self.libc_alloc_decls.insert(decl.into());
    }

    /// Registers an unmangled C-ABI `extern fn` or runtime declaration.
    pub fn add_extern(&mut self, decl: impl Into<String>) {
        self.extern_decls.insert(decl.into());
    }

    pub fn require_f16(&mut self) {
        self.need_f16 = true;
        self.add_intrinsic("declare i32 @llvm.ctlz.i32(i32, i1 immarg)");
    }

    pub fn require_bf16(&mut self) {
        self.need_bf16 = true;
    }

    pub fn require_aligned_alloc(&mut self, target: TargetTriple) {
        let u = target.usize_llvm_ty();
        self.need_aligned_alloc = true;
        self.add_libc_alloc(format!(
            "declare i32 @posix_memalign(ptr, {u}, {u}) nounwind"
        ));
        self.add_intrinsic(format!(
            "declare {{ {u}, i1 }} @llvm.umul.with.overflow.{u}({u}, {u})"
        ));
        self.add_intrinsic(format!(
            "declare void @llvm.memset.p0.{u}(ptr nocapture writeonly, i8, {u}, i1 immarg)"
        ));
    }

    pub fn require_mul_hi_u128(&mut self) {
        self.need_mul_hi_u128 = true;
    }

    pub fn require_mul_hi_i128(&mut self) {
        self.need_mul_hi_u128 = true;
        self.need_mul_hi_i128 = true;
    }

    /// Appends all external declarations and internal helpers into `out` in deterministic order.
    pub fn emit_into(&self, out: &mut String, target: TargetTriple) {
        let has_decls = !self.intrinsics.is_empty()
            || !self.libm_decls.is_empty()
            || !self.libc_alloc_decls.is_empty()
            || !self.extern_decls.is_empty();

        if has_decls {
            out.push_str("; --- External & Intrinsic Declarations ---\n");
            for d in &self.intrinsics {
                out.push_str(d);
                out.push('\n');
            }
            for d in &self.libm_decls {
                out.push_str(d);
                out.push('\n');
            }
            for d in &self.libc_alloc_decls {
                out.push_str(d);
                out.push('\n');
            }
            for d in &self.extern_decls {
                out.push_str(d);
                out.push('\n');
            }
            out.push('\n');
        }

        if self.need_f16 {
            emit_f16_helpers(out);
        }
        if self.need_bf16 {
            emit_bf16_helpers(out);
        }
        if self.need_aligned_alloc {
            emit_aligned_alloc_helper(out, target);
        }
        if self.need_mul_hi_u128 {
            emit_mul_hi_u128_helper(out);
        }
        if self.need_mul_hi_i128 {
            emit_mul_hi_i128_helper(out);
        }
    }
}

fn emit_f16_helpers(out: &mut String) {
    out.push_str(
        r#"; --- Freestanding IEEE-754 binary16 (f16) Conversion Helpers ---
define internal fastcc float @__noesis_f16_to_f32(i16 %h) alwaysinline nounwind {
entry:
  %h32 = zext i16 %h to i32
  %sign_raw = and i32 %h32, 32768
  %sign = shl i32 %sign_raw, 16
  %exp_raw = lshr i32 %h32, 10
  %exp = and i32 %exp_raw, 31
  %frac = and i32 %h32, 1023
  %is_zero_exp = icmp eq i32 %exp, 0
  br i1 %is_zero_exp, label %exp_zero, label %check_inf

exp_zero:
  %is_zero_frac = icmp eq i32 %frac, 0
  br i1 %is_zero_frac, label %ret_zero, label %subnormal

ret_zero:
  %zf = bitcast i32 %sign to float
  ret float %zf

subnormal:
  %lz = call i32 @llvm.ctlz.i32(i32 %frac, i1 false)
  %shift = sub i32 %lz, 21
  %sh_frac = shl i32 %frac, %shift
  %norm_frac = and i32 %sh_frac, 1023
  %e_sub = sub i32 113, %shift
  %e_bits = shl i32 %e_sub, 23
  %f_bits = shl i32 %norm_frac, 13
  %u_sub0 = or i32 %sign, %e_bits
  %u_sub = or i32 %u_sub0, %f_bits
  %sf = bitcast i32 %u_sub to float
  ret float %sf

check_inf:
  %is_inf_exp = icmp eq i32 %exp, 31
  br i1 %is_inf_exp, label %exp_inf, label %normal

exp_inf:
  %inf_frac = shl i32 %frac, 13
  %u_inf0 = or i32 %sign, 2139095040
  %u_inf1 = or i32 %u_inf0, %inf_frac
  %u_qnan = or i32 %u_inf1, 4194304
  %has_nan = icmp ne i32 %frac, 0
  %u_inf = select i1 %has_nan, i32 %u_qnan, i32 %u_inf1
  %inf_f = bitcast i32 %u_inf to float
  ret float %inf_f

normal:
  %e_norm = add i32 %exp, 112
  %e_norm_bits = shl i32 %e_norm, 23
  %f_norm_bits = shl i32 %frac, 13
  %u_norm0 = or i32 %sign, %e_norm_bits
  %u_norm = or i32 %u_norm0, %f_norm_bits
  %nf = bitcast i32 %u_norm to float
  ret float %nf
}

define internal fastcc i16 @__noesis_f32_to_f16(float %f) alwaysinline nounwind {
entry:
  %u = bitcast float %f to i32
  %u_hi = lshr i32 %u, 16
  %sign = and i32 %u_hi, 32768
  %exp_sh = lshr i32 %u, 23
  %exp = and i32 %exp_sh, 255
  %frac = and i32 %u, 8388607
  %is_inf_nan = icmp eq i32 %exp, 255
  br i1 %is_inf_nan, label %inf_nan, label %finite

inf_nan:
  %has_frac = icmp ne i32 %frac, 0
  %nan_mant = lshr i32 %frac, 13
  %nan_0 = or i32 %sign, 32256
  %nan_bits = or i32 %nan_0, %nan_mant
  %inf_bits = or i32 %sign, 31744
  %in_res = select i1 %has_frac, i32 %nan_bits, i32 %inf_bits
  %in_16 = trunc i32 %in_res to i16
  ret i16 %in_16

finite:
  %h_exp = sub i32 %exp, 112
  %is_ovf = icmp sge i32 %h_exp, 31
  br i1 %is_ovf, label %ret_inf, label %check_sub

ret_inf:
  %ovf_bits = or i32 %sign, 31744
  %ovf_16 = trunc i32 %ovf_bits to i16
  ret i16 %ovf_16

check_sub:
  %is_sub = icmp sle i32 %h_exp, 0
  br i1 %is_sub, label %subnormal, label %normal

subnormal:
  %too_small = icmp slt i32 %h_exp, -10
  br i1 %too_small, label %ret_sign, label %do_sub

ret_sign:
  %sign_16 = trunc i32 %sign to i16
  ret i16 %sign_16

do_sub:
  %mant = or i32 %frac, 8388608
  %shift = sub i32 14, %h_exp
  %shift_m1 = sub i32 %shift, 1
  %half_lsb = shl i32 1, %shift_m1
  %one_sh = shl i32 1, %shift
  %rem_mask = sub i32 %one_sh, 1
  %rem = and i32 %mant, %rem_mask
  %res0 = lshr i32 %mant, %shift
  %gt_half = icmp ugt i32 %rem, %half_lsb
  %eq_half = icmp eq i32 %rem, %half_lsb
  %lsb_bit = and i32 %res0, 1
  %is_odd = icmp ne i32 %lsb_bit, 0
  %tie_up = and i1 %eq_half, %is_odd
  %round_up = or i1 %gt_half, %tie_up
  %inc = zext i1 %round_up to i32
  %res1 = add i32 %res0, %inc
  %sub_bits = or i32 %sign, %res1
  %sub_16 = trunc i32 %sub_bits to i16
  ret i16 %sub_16

normal:
  %round_bits = and i32 %frac, 8191
  %h_mant0 = lshr i32 %frac, 13
  %n_gt = icmp ugt i32 %round_bits, 4096
  %n_eq = icmp eq i32 %round_bits, 4096
  %n_lsb = and i32 %h_mant0, 1
  %n_odd = icmp ne i32 %n_lsb, 0
  %n_tie = and i1 %n_eq, %n_odd
  %n_up = or i1 %n_gt, %n_tie
  %n_inc = zext i1 %n_up to i32
  %h_mant1 = add i32 %h_mant0, %n_inc
  %carry = icmp eq i32 %h_mant1, 1024
  %h_mant = select i1 %carry, i32 0, i32 %h_mant1
  %carry_i = zext i1 %carry to i32
  %h_exp1 = add i32 %h_exp, %carry_i
  %n_ovf = icmp sge i32 %h_exp1, 31
  %exp_sh10 = shl i32 %h_exp1, 10
  %norm0 = or i32 %sign, %exp_sh10
  %norm1 = or i32 %norm0, %h_mant
  %n_inf = or i32 %sign, 31744
  %final_bits = select i1 %n_ovf, i32 %n_inf, i32 %norm1
  %final_16 = trunc i32 %final_bits to i16
  ret i16 %final_16
}

"#,
    );
}

fn emit_bf16_helpers(out: &mut String) {
    out.push_str(
        r#"; --- Freestanding BFloat16 (bf16) Conversion Helpers ---
define internal fastcc float @__noesis_bf16_to_f32(i16 %h) alwaysinline nounwind {
entry:
  %ext = zext i16 %h to i32
  %shl = shl i32 %ext, 16
  %f = bitcast i32 %shl to float
  ret float %f
}

define internal fastcc i16 @__noesis_f32_to_bf16(float %f) alwaysinline nounwind {
entry:
  %u = bitcast float %f to i32
  %exp = and i32 %u, 2139095040
  %frac = and i32 %u, 8388607
  %is_inf_exp = icmp eq i32 %exp, 2139095040
  %has_frac = icmp ne i32 %frac, 0
  %is_nan = and i1 %is_inf_exp, %has_frac
  %shifted = lshr i32 %u, 16
  %nan_bits = or i32 %shifted, 64
  %lsb = and i32 %shifted, 1
  %bias = add i32 %lsb, 32767
  %rounded = add i32 %u, %bias
  %norm_bits = lshr i32 %rounded, 16
  %sel = select i1 %is_nan, i32 %nan_bits, i32 %norm_bits
  %res = trunc i32 %sel to i16
  ret i16 %res
}

"#,
    );
}

fn emit_aligned_alloc_helper(out: &mut String, target: TargetTriple) {
    let u = target.usize_llvm_ty();
    let ptr_align = target.pointer_width_bytes();
    out.push_str(&format!(
        r#"; --- Cache-Line Aligned Zeroed Heap Allocation Helper ---
define internal fastcc ptr @__noesis_alloc_aligned_zeroed({u} %align, {u} %count, {u} %elem_size) nounwind {{
entry:
  %out_slot = alloca ptr, align {ptr_align}
  %is_zero = icmp eq {u} %count, 0
  br i1 %is_zero, label %ret_null, label %check_mul

check_mul:
  %mul_res = call {{ {u}, i1 }} @llvm.umul.with.overflow.{u}({u} %count, {u} %elem_size)
  %bytes = extractvalue {{ {u}, i1 }} %mul_res, 0
  %ovf = extractvalue {{ {u}, i1 }} %mul_res, 1
  br i1 %ovf, label %ret_null, label %do_alloc

do_alloc:
  store ptr null, ptr %out_slot, align {ptr_align}
  %rc = call i32 @posix_memalign(ptr %out_slot, {u} %align, {u} %bytes)
  %failed = icmp ne i32 %rc, 0
  br i1 %failed, label %ret_null, label %zero_mem

zero_mem:
  %p = load ptr, ptr %out_slot, align {ptr_align}
  call void @llvm.memset.p0.{u}(ptr %p, i8 0, {u} %bytes, i1 false)
  ret ptr %p

ret_null:
  ret ptr null
}}

"#
    ));
}

fn emit_mul_hi_u128_helper(out: &mut String) {
    out.push_str(
        r#"; --- Portable 128x128 -> High-128 Unsigned Widening Multiplication ---
define internal fastcc i128 @__noesis_mul_hi_u128(i128 %a, i128 %b) alwaysinline nounwind {
entry:
  %a0 = and i128 %a, 18446744073709551615
  %a1 = lshr i128 %a, 64
  %b0 = and i128 %b, 18446744073709551615
  %b1 = lshr i128 %b, 64
  %p00 = mul i128 %a0, %b0
  %p01 = mul i128 %a0, %b1
  %p10 = mul i128 %a1, %b0
  %p11 = mul i128 %a1, %b1
  %p00_hi = lshr i128 %p00, 64
  %p01_lo = and i128 %p01, 18446744073709551615
  %p10_lo = and i128 %p10, 18446744073709551615
  %mid0 = add i128 %p00_hi, %p01_lo
  %mid = add i128 %mid0, %p10_lo
  %p01_hi = lshr i128 %p01, 64
  %p10_hi = lshr i128 %p10, 64
  %mid_hi = lshr i128 %mid, 64
  %r0 = add i128 %p11, %p01_hi
  %r1 = add i128 %r0, %p10_hi
  %r2 = add i128 %r1, %mid_hi
  ret i128 %r2
}

"#,
    );
}

fn emit_mul_hi_i128_helper(out: &mut String) {
    out.push_str(
        r#"; --- Portable 128x128 -> High-128 Signed Widening Multiplication ---
define internal fastcc i128 @__noesis_mul_hi_i128(i128 %a, i128 %b) alwaysinline nounwind {
entry:
  %u0 = call fastcc i128 @__noesis_mul_hi_u128(i128 %a, i128 %b)
  %a_neg = icmp slt i128 %a, 0
  %u_sub_b = sub i128 %u0, %b
  %u1 = select i1 %a_neg, i128 %u_sub_b, i128 %u0
  %b_neg = icmp slt i128 %b, 0
  %u_sub_a = sub i128 %u1, %a
  %u2 = select i1 %b_neg, i128 %u_sub_a, i128 %u1
  ret i128 %u2
}

"#,
    );
}
