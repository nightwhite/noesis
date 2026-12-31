//! Safe `extern "C"` Rust Runtime Trampoline Helpers Invoked by JIT-Compiled Machine Code.
//!
//! Keeps the pure-Rust x86_64 backend zero-dependency while providing bit-exact
//! implementations of libm transcendentals (`sin`, `cos`, `tanh`, `exp`, `floor`,
//! `atan2`, `fmod`, `pow`), IEEE-754 `f16`/`bf16` conversions, linear `own<T>`
//! zeroed/aligned heap allocation (`calloc`/`posix_memalign`/`free`), bit reversal,
//! and 128-bit integer helpers.

use std::ffi::{c_int, c_void};
use std::ptr;

use crate::sys::ast::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};

unsafe extern "C" {
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

#[cfg(unix)]
unsafe extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int;
}

#[cfg(not(unix))]
unsafe fn posix_memalign(_memptr: *mut *mut c_void, _alignment: usize, _size: usize) -> c_int {
    -1
}

/// System V AMD64 128-bit register pair returned in `(RAX, RDX)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct U128Pair {
    pub lo: u64,
    pub hi: u64,
}

impl U128Pair {
    #[inline]
    fn from_u128(v: u128) -> Self {
        Self {
            lo: v as u64,
            hi: (v >> 64) as u64,
        }
    }

    #[inline]
    fn from_i128(v: i128) -> Self {
        Self::from_u128(v as u128)
    }

    #[inline]
    fn to_u128(lo: u64, hi: u64) -> u128 {
        u128::from(lo) | (u128::from(hi) << 64)
    }

    #[inline]
    fn to_i128(lo: u64, hi: u64) -> i128 {
        Self::to_u128(lo, hi) as i128
    }
}

// ============================================================================
// Linear Heap Ownership (`own<T>`) Allocator Trampolines
// ============================================================================

/// Zero-initialized heap allocator for `own_alloc` (aligned when `align != 0`).
/// Returns null for `count == 0`, multiplication overflow, or OOM.
pub extern "C" fn jit_own_alloc(count: usize, elem_size: usize, align: usize) -> *mut u8 {
    if count == 0 {
        return ptr::null_mut();
    }
    if align == 0 {
        unsafe { calloc(count, elem_size) as *mut u8 }
    } else {
        let Some(bytes) = count.checked_mul(elem_size) else {
            return ptr::null_mut();
        };
        let eff_align = align.max(std::mem::size_of::<usize>());
        let mut raw: *mut c_void = ptr::null_mut();
        let rc = unsafe { posix_memalign(&mut raw, eff_align, bytes) };
        if rc != 0 || raw.is_null() {
            return ptr::null_mut();
        }
        unsafe {
            ptr::write_bytes(raw as *mut u8, 0, bytes);
        }
        raw as *mut u8
    }
}

/// Deterministic heap deallocator for `own_free` (null-safe).
pub extern "C" fn jit_own_free(ptr: *mut u8) {
    if !ptr.is_null() {
        unsafe {
            free(ptr as *mut c_void);
        }
    }
}

// ============================================================================
// Scalar Float Math Intrinsics (`f32` / `f64`)
// ============================================================================

pub extern "C" fn jit_sin_f32(x: f32) -> f32 {
    x.sin()
}
pub extern "C" fn jit_cos_f32(x: f32) -> f32 {
    x.cos()
}
pub extern "C" fn jit_tanh_f32(x: f32) -> f32 {
    x.tanh()
}
pub extern "C" fn jit_exp_f32(x: f32) -> f32 {
    x.exp()
}
pub extern "C" fn jit_floor_f32(x: f32) -> f32 {
    x.floor()
}
pub extern "C" fn jit_atan2_f32(y: f32, x: f32) -> f32 {
    y.atan2(x)
}
pub extern "C" fn jit_fmod_f32(a: f32, b: f32) -> f32 {
    a % b
}

pub extern "C" fn jit_sin_f64(x: f64) -> f64 {
    x.sin()
}
pub extern "C" fn jit_cos_f64(x: f64) -> f64 {
    x.cos()
}
pub extern "C" fn jit_tanh_f64(x: f64) -> f64 {
    x.tanh()
}
pub extern "C" fn jit_exp_f64(x: f64) -> f64 {
    x.exp()
}
pub extern "C" fn jit_floor_f64(x: f64) -> f64 {
    x.floor()
}
pub extern "C" fn jit_atan2_f64(y: f64, x: f64) -> f64 {
    y.atan2(x)
}
pub extern "C" fn jit_fmod_f64(a: f64, b: f64) -> f64 {
    a % b
}

/// `!N1` clamped exponential `exp(clamp(x, -80, 80))` matching `NoesisVm` / `NirInterp`.
pub extern "C" fn jit_exp_total_f64(x: f64) -> f64 {
    crate::ir::sanitize_f64(x.clamp(-80.0, 80.0).exp())
}

/// `!N1` total clamp handling swapped bounds (`lo > hi`) and total sanitization.
pub extern "C" fn jit_clamp_total_f64(x: f64, lo: f64, hi: f64) -> f64 {
    let (min_b, max_b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    crate::ir::sanitize_f64(x.clamp(min_b, max_b))
}

/// Safe power `pow(a, b)` with `!N1` total sanitization matching `NoesisVm` / `NirInterp`.
pub extern "C" fn jit_pow_f64(a: f64, b: f64) -> f64 {
    if a < 0.0 && b.fract() != 0.0 {
        0.0
    } else {
        crate::ir::sanitize_f64(a.powf(b))
    }
}

/// `!N1` Euclidean floor modulo in `[0, |b|)` returning 0.0 when `b == 0.0`.
pub extern "C" fn jit_euclid_mod_f64(a: f64, b: f64) -> f64 {
    let m = b.abs();
    if m == 0.0 || !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    let r = a.rem_euclid(m);
    if r >= m || !r.is_finite() {
        0.0
    } else {
        crate::ir::sanitize_f64(r)
    }
}

/// Sanitize `!N1` total arithmetic result (`NaN -> 0.0`, `±Inf -> ±1e150`, `-0.0 -> +0.0`).
pub extern "C" fn jit_sanitize_f64(x: f64) -> f64 {
    crate::ir::sanitize_f64(x)
}

// ============================================================================
// IEEE-754 `f16` & `bf16` Soft-Float Conversion Trampolines
// ============================================================================

pub extern "C" fn jit_f16_to_f32(bits: u16) -> f32 {
    f16_bits_to_f32(bits)
}
pub extern "C" fn jit_f32_to_f16(v: f32) -> u16 {
    f32_to_f16_bits(v)
}
pub extern "C" fn jit_bf16_to_f32(bits: u16) -> f32 {
    bf16_bits_to_f32(bits)
}
pub extern "C" fn jit_f32_to_bf16(v: f32) -> u16 {
    f32_to_bf16_bits(v)
}

// ============================================================================
// Bit-Manipulation & Fallback Trampolines
// ============================================================================

pub extern "C" fn jit_bitrev8(x: u8) -> u8 {
    x.reverse_bits()
}
pub extern "C" fn jit_bitrev16(x: u16) -> u16 {
    x.reverse_bits()
}
pub extern "C" fn jit_bitrev32(x: u32) -> u32 {
    x.reverse_bits()
}
pub extern "C" fn jit_bitrev64(x: u64) -> u64 {
    x.reverse_bits()
}
pub extern "C" fn jit_bitrev128(lo: u64, hi: u64) -> U128Pair {
    U128Pair::from_u128(U128Pair::to_u128(lo, hi).reverse_bits())
}

pub extern "C" fn jit_popcnt64(x: u64) -> u64 {
    u64::from(x.count_ones())
}
pub extern "C" fn jit_clz64(x: u64, width: u64) -> u64 {
    let lz = match width {
        8 => (x as u8).leading_zeros(),
        16 => (x as u16).leading_zeros(),
        32 => (x as u32).leading_zeros(),
        _ => x.leading_zeros(),
    };
    u64::from(lz)
}
pub extern "C" fn jit_ctz64(x: u64, width: u64) -> u64 {
    let tz = match width {
        8 => (x as u8).trailing_zeros(),
        16 => (x as u16).trailing_zeros(),
        32 => (x as u32).trailing_zeros(),
        _ => x.trailing_zeros(),
    };
    u64::from(tz)
}
pub extern "C" fn jit_clz128(lo: u64, hi: u64) -> u64 {
    u64::from(U128Pair::to_u128(lo, hi).leading_zeros())
}
pub extern "C" fn jit_ctz128(lo: u64, hi: u64) -> u64 {
    u64::from(U128Pair::to_u128(lo, hi).trailing_zeros())
}

// ============================================================================
// Unsigned 64-bit <-> Float Conversion Helpers
// ============================================================================

pub extern "C" fn jit_u64_to_f32(x: u64) -> f32 {
    x as f32
}
pub extern "C" fn jit_u64_to_f64(x: u64) -> f64 {
    x as f64
}
pub extern "C" fn jit_f32_to_u64(x: f32) -> u64 {
    x as u64
}
pub extern "C" fn jit_f64_to_u64(x: f64) -> u64 {
    x as u64
}

// ============================================================================
// 128-bit Integer Arithmetic Helpers (`i128` / `u128`)
// ============================================================================

pub extern "C" fn jit_mul_128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    let a = U128Pair::to_u128(a_lo, a_hi);
    let b = U128Pair::to_u128(b_lo, b_hi);
    U128Pair::from_u128(a.wrapping_mul(b))
}

pub extern "C" fn jit_div_u128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    let a = U128Pair::to_u128(a_lo, a_hi);
    let b = U128Pair::to_u128(b_lo, b_hi);
    U128Pair::from_u128(a.checked_div(b).unwrap_or(0))
}

pub extern "C" fn jit_div_i128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    let a = U128Pair::to_i128(a_lo, a_hi);
    let b = U128Pair::to_i128(b_lo, b_hi);
    let res = if a == i128::MIN && b == -1 {
        i128::MIN
    } else {
        a.checked_div(b).unwrap_or(0)
    };
    U128Pair::from_i128(res)
}

pub extern "C" fn jit_rem_u128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    let a = U128Pair::to_u128(a_lo, a_hi);
    let b = U128Pair::to_u128(b_lo, b_hi);
    U128Pair::from_u128(a.checked_rem(b).unwrap_or(0))
}

pub extern "C" fn jit_rem_i128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    let a = U128Pair::to_i128(a_lo, a_hi);
    let b = U128Pair::to_i128(b_lo, b_hi);
    let res = a.checked_rem(b).unwrap_or(0);
    U128Pair::from_i128(res)
}

pub extern "C" fn jit_shl_128(a_lo: u64, a_hi: u64, shift: u64) -> U128Pair {
    let a = U128Pair::to_u128(a_lo, a_hi);
    U128Pair::from_u128(a.wrapping_shl((shift & 127) as u32))
}

pub extern "C" fn jit_shr_u128(a_lo: u64, a_hi: u64, shift: u64) -> U128Pair {
    let a = U128Pair::to_u128(a_lo, a_hi);
    U128Pair::from_u128(a.wrapping_shr((shift & 127) as u32))
}

pub extern "C" fn jit_shr_i128(a_lo: u64, a_hi: u64, shift: u64) -> U128Pair {
    let a = U128Pair::to_i128(a_lo, a_hi);
    U128Pair::from_i128(a.wrapping_shr((shift & 127) as u32))
}

pub extern "C" fn jit_rotl_128(a_lo: u64, a_hi: u64, shift: u64) -> U128Pair {
    let a = U128Pair::to_u128(a_lo, a_hi);
    U128Pair::from_u128(a.rotate_left((shift & 127) as u32))
}

pub extern "C" fn jit_rotr_128(a_lo: u64, a_hi: u64, shift: u64) -> U128Pair {
    let a = U128Pair::to_u128(a_lo, a_hi);
    U128Pair::from_u128(a.rotate_right((shift & 127) as u32))
}

pub extern "C" fn jit_add_sat_u128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    U128Pair::from_u128(U128Pair::to_u128(a_lo, a_hi).saturating_add(U128Pair::to_u128(b_lo, b_hi)))
}

pub extern "C" fn jit_sub_sat_u128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    U128Pair::from_u128(U128Pair::to_u128(a_lo, a_hi).saturating_sub(U128Pair::to_u128(b_lo, b_hi)))
}

pub extern "C" fn jit_add_sat_i128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    U128Pair::from_i128(U128Pair::to_i128(a_lo, a_hi).saturating_add(U128Pair::to_i128(b_lo, b_hi)))
}

pub extern "C" fn jit_sub_sat_i128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    U128Pair::from_i128(U128Pair::to_i128(a_lo, a_hi).saturating_sub(U128Pair::to_i128(b_lo, b_hi)))
}

pub extern "C" fn jit_mul_hi_u128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    let p00 = u128::from(a_lo) * u128::from(b_lo);
    let p01 = u128::from(a_lo) * u128::from(b_hi);
    let p10 = u128::from(a_hi) * u128::from(b_lo);
    let p11 = u128::from(a_hi) * u128::from(b_hi);
    let mid = (p00 >> 64) + u128::from(p01 as u64) + u128::from(p10 as u64);
    let res = p11
        .wrapping_add(p01 >> 64)
        .wrapping_add(p10 >> 64)
        .wrapping_add(mid >> 64);
    U128Pair::from_u128(res)
}

pub extern "C" fn jit_mul_hi_i128(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> U128Pair {
    let a = U128Pair::to_i128(a_lo, a_hi);
    let b = U128Pair::to_i128(b_lo, b_hi);
    let u_pair = jit_mul_hi_u128(a_lo, a_hi, b_lo, b_hi);
    let mut u = U128Pair::to_u128(u_pair.lo, u_pair.hi);
    if a < 0 {
        u = u.wrapping_sub(b as u128);
    }
    if b < 0 {
        u = u.wrapping_sub(a as u128);
    }
    U128Pair::from_u128(u)
}

pub extern "C" fn jit_abs_i128(a_lo: u64, a_hi: u64) -> U128Pair {
    U128Pair::from_i128(U128Pair::to_i128(a_lo, a_hi).wrapping_abs())
}

pub extern "C" fn jit_i128_to_f32(lo: u64, hi: u64) -> f32 {
    U128Pair::to_i128(lo, hi) as f32
}
pub extern "C" fn jit_i128_to_f64(lo: u64, hi: u64) -> f64 {
    U128Pair::to_i128(lo, hi) as f64
}
pub extern "C" fn jit_u128_to_f32(lo: u64, hi: u64) -> f32 {
    U128Pair::to_u128(lo, hi) as f32
}
pub extern "C" fn jit_u128_to_f64(lo: u64, hi: u64) -> f64 {
    U128Pair::to_u128(lo, hi) as f64
}
pub extern "C" fn jit_f32_to_i128(v: f32) -> U128Pair {
    U128Pair::from_i128(v as i128)
}
pub extern "C" fn jit_f64_to_i128(v: f64) -> U128Pair {
    U128Pair::from_i128(v as i128)
}
pub extern "C" fn jit_f32_to_u128(v: f32) -> U128Pair {
    U128Pair::from_u128(v as u128)
}
pub extern "C" fn jit_f64_to_u128(v: f64) -> U128Pair {
    U128Pair::from_u128(v as u128)
}
