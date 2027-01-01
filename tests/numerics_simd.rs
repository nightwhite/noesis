use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use noesis::nir::{decode_noeb_v2, encode_noeb_v2, lower_n2_module};
use noesis::sys::ast::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, Function, ScalarType,
    SchemaDef, SchemaField, Stmt, SysModule, SysType,
};
use noesis::sys::{
    check_source_report, compile_shared_lib, emit_llm_prompt_card, emit_n2_gbnf, parse_sys_noe,
    verify_sys_module, NativeBuildArtifacts,
};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

fn tmp_so_path(tag: &str) -> PathBuf {
    PathBuf::from(format!(
        "/tmp/libnoesis_m4_simd_{tag}_{}.so",
        std::process::id()
    ))
}

struct LoadedLib {
    handle: *mut c_void,
    path: PathBuf,
}

impl LoadedLib {
    fn compile_and_load(src: &str, tag: &str, prefix: &str) -> (Self, NativeBuildArtifacts) {
        let module = parse_sys_noe(src).expect("parse failed");
        let path = tmp_so_path(tag);
        let art = compile_shared_lib(&module, prefix, &path).expect("native compile failed");
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        assert!(!handle.is_null(), "dlopen failed for {}", path.display());
        (Self { handle, path }, art)
    }

    unsafe fn sym<T>(&self, name: &str) -> T {
        let c_name = CString::new(name).unwrap();
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        assert!(!ptr.is_null(), "missing symbol `{name}`");
        unsafe { std::mem::transmute_copy(&ptr) }
    }
}

impl Drop for LoadedLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.path);
    }
}

#[repr(C)]
struct OwnF32 {
    ptr: *mut f32,
    len: usize,
}

// ===========================================================================
// 1. i128 / u128 Full-Range Arithmetic & Native Execution
// ===========================================================================

#[test]
fn i128_u128_full_range_arithmetic_and_native_execution() {
    let src = r#"!N2
fn i128_ops %0:i128 %1:i128 -> i128
  %2:i128 = add %0 %1
  %3:i128 = sub %2 1000000000000000000000000
  %4:i128 = abs %3
  ret %4
end

fn u128_max_xor %0:u128 -> u128
  %1:u128 = const 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF
  %2:u128 = xor %0 %1
  ret %2
end

fn u128_popcnt %0:u128 -> u32
  %1:u32 = popcnt %0
  ret %1
end

fn u128_shift_div %0:u128 %1:u128 -> u128
  %2:u128 = shl %0 70
  %3:u128 = shr %2 68
  %4:u128 = div %3 %1
  ret %4
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "int128", "m4");
    let f_i128: extern "C" fn(i128, i128) -> i128 = unsafe { lib.sym("m4_i128_ops") };
    let f_xor: extern "C" fn(u128) -> u128 = unsafe { lib.sym("m4_u128_max_xor") };
    let f_pop: extern "C" fn(u128) -> u32 = unsafe { lib.sym("m4_u128_popcnt") };
    let f_sd: extern "C" fn(u128, u128) -> u128 = unsafe { lib.sym("m4_u128_shift_div") };

    let big_a: i128 = -5_000_000_000_000_000_000_000_000_i128;
    let big_b: i128 = 2_000_000_000_000_000_000_000_000_i128;
    assert_eq!(f_i128(big_a, big_b), 4_000_000_000_000_000_000_000_000_i128);

    let val: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
    assert_eq!(f_xor(val), !val);
    assert_eq!(f_pop(u128::MAX), 128);
    assert_eq!(f_pop(0), 0);
    assert_eq!(f_pop(1u128 << 127 | 1u128 << 64 | 1u128), 3);
    assert_eq!(f_sd(7, 2), 14);
    assert_eq!(f_sd(7, 0), 0); // zero-safe division
}

// ===========================================================================
// 2. IEEE-754 f16 & bfloat16 Conversions, Arithmetic, Reductions & Slices
// ===========================================================================

#[test]
fn f16_bf16_conversions_arithmetic_and_native_execution() {
    let src = r#"!N2
fn f16_fma_roundtrip %0:f16 %1:f16 %2:f16 -> f16
  %3:f16 = fma %0 %1 %2
  ret %3
end

fn f16_to_f32_and_back %0:f32 -> f16
  %1:f16 = cast f16 %0
  ret %1
end

fn f16_slice_sum %0:ro<f16> -> f32
  %1:usize = len %0
  %2:f32 = reduce_add 0.0 %1 %3
    %4:f16 = ld %0 %3
    %5:f32 = cast f32 %4
    yield %5
  ret %2
end

fn bf16_ops %0:bf16 %1:bf16 -> f32
  %2:bf16 = add %0 %1
  %3:bf16 = clamp %2 -10.0 10.0
  %4:f32 = cast f32 %3
  ret %4
end

fn f16_to_bf16 %0:f16 -> bf16
  %1:bf16 = cast bf16 %0
  ret %1
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "fp16", "m4");
    let f_fma: extern "C" fn(u16, u16, u16) -> u16 = unsafe { lib.sym("m4_f16_fma_roundtrip") };
    let f_cast: extern "C" fn(f32) -> u16 = unsafe { lib.sym("m4_f16_to_f32_and_back") };
    let f_sum: extern "C" fn(*const u16, usize) -> f32 = unsafe { lib.sym("m4_f16_slice_sum") };
    let f_bf16: extern "C" fn(u16, u16) -> f32 = unsafe { lib.sym("m4_bf16_ops") };
    let f_cross: extern "C" fn(u16) -> u16 = unsafe { lib.sym("m4_f16_to_bf16") };

    // Exact IEEE-754 binary16 bit patterns: 1.5 = 0x3E00, 2.0 = 0x4000, 0.25 = 0x3400
    assert_eq!(f_cast(1.5), 0x3E00);
    assert_eq!(f_cast(-2.0), 0xC000);
    assert_eq!(f_cast(0.0), 0x0000);
    assert_eq!(f_cast(f32::INFINITY), 0x7C00);
    // Smallest positive f16 subnormal: 2^-24 == 5.9604645e-8
    assert_eq!(f_cast(2.0_f32.powi(-24)), 0x0001);
    assert_eq!(f16_bits_to_f32(0x0001), 2.0_f32.powi(-24));

    // fma(1.5, 2.0, 0.25) == 3.25 == 0x4280
    let res_bits = f_fma(
        f32_to_f16_bits(1.5),
        f32_to_f16_bits(2.0),
        f32_to_f16_bits(0.25),
    );
    assert_eq!(f16_bits_to_f32(res_bits), 3.25);

    // Slice sum of f16 values
    let data: Vec<u16> = [1.0f32, 2.5, -0.5, 4.0]
        .iter()
        .map(|&x| f32_to_f16_bits(x))
        .collect();
    assert!((f_sum(data.as_ptr(), data.len()) - 7.0).abs() < 1e-6);

    // bfloat16 arithmetic & clamp
    let bf_a = f32_to_bf16_bits(6.5);
    let bf_b = f32_to_bf16_bits(7.0);
    assert_eq!(f_bf16(bf_a, bf_b), 10.0); // clamped from 13.5 to 10.0
    assert_eq!(f_bf16(f32_to_bf16_bits(1.5), f32_to_bf16_bits(2.25)), 3.75);

    // Cross-cast f16 -> bf16
    let cross_bits = f_cross(f32_to_f16_bits(3.5));
    assert_eq!(bf16_bits_to_f32(cross_bits), 3.5);
}

// ===========================================================================
// 3. Bit Intrinsics: clz, ctz, bswap, bitrev (Zero-UB Edge Cases)
// ===========================================================================

#[test]
fn bit_intrinsics_clz_ctz_bswap_bitrev_zero_ub_native_execution() {
    let src = r#"!N2
fn clz_u8 %0:u8 -> u32
  %1:u32 = clz %0
  ret %1
end

fn clz_u32 %0:u32 -> u32
  %1:u32 = clz %0
  ret %1
end

fn clz_u64 %0:u64 -> u32
  %1:u32 = clz %0
  ret %1
end

fn clz_u128 %0:u128 -> u32
  %1:u32 = clz %0
  ret %1
end

fn ctz_u8 %0:u8 -> u32
  %1:u32 = ctz %0
  ret %1
end

fn ctz_u64 %0:u64 -> u32
  %1:u32 = ctz %0
  ret %1
end

fn ctz_u128 %0:u128 -> u32
  %1:u32 = ctz %0
  ret %1
end

fn bswap_u16 %0:u16 -> u16
  %1:u16 = bswap %0
  ret %1
end

fn bswap_u32 %0:u32 -> u32
  %1:u32 = bswap %0
  ret %1
end

fn bswap_u64 %0:u64 -> u64
  %1:u64 = bswap %0
  ret %1
end

fn bswap_u128 %0:u128 -> u128
  %1:u128 = bswap %0
  ret %1
end

fn bitrev_u8 %0:u8 -> u8
  %1:u8 = bitrev %0
  ret %1
end

fn bitrev_u32 %0:u32 -> u32
  %1:u32 = bitrev %0
  ret %1
end

fn bitrev_u64 %0:u64 -> u64
  %1:u64 = bitrev %0
  ret %1
end

fn bitrev_u128 %0:u128 -> u128
  %1:u128 = bitrev %0
  ret %1
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "bitops", "m4");
    let clz8: extern "C" fn(u8) -> u32 = unsafe { lib.sym("m4_clz_u8") };
    let clz32: extern "C" fn(u32) -> u32 = unsafe { lib.sym("m4_clz_u32") };
    let clz64: extern "C" fn(u64) -> u32 = unsafe { lib.sym("m4_clz_u64") };
    let clz128: extern "C" fn(u128) -> u32 = unsafe { lib.sym("m4_clz_u128") };
    let ctz8: extern "C" fn(u8) -> u32 = unsafe { lib.sym("m4_ctz_u8") };
    let ctz64: extern "C" fn(u64) -> u32 = unsafe { lib.sym("m4_ctz_u64") };
    let ctz128: extern "C" fn(u128) -> u32 = unsafe { lib.sym("m4_ctz_u128") };
    let bswap16: extern "C" fn(u16) -> u16 = unsafe { lib.sym("m4_bswap_u16") };
    let bswap32: extern "C" fn(u32) -> u32 = unsafe { lib.sym("m4_bswap_u32") };
    let bswap64: extern "C" fn(u64) -> u64 = unsafe { lib.sym("m4_bswap_u64") };
    let bswap128: extern "C" fn(u128) -> u128 = unsafe { lib.sym("m4_bswap_u128") };
    let bitrev8: extern "C" fn(u8) -> u8 = unsafe { lib.sym("m4_bitrev_u8") };
    let bitrev32: extern "C" fn(u32) -> u32 = unsafe { lib.sym("m4_bitrev_u32") };
    let bitrev64: extern "C" fn(u64) -> u64 = unsafe { lib.sym("m4_bitrev_u64") };
    let bitrev128: extern "C" fn(u128) -> u128 = unsafe { lib.sym("m4_bitrev_u128") };

    // Zero-UB edge cases: clz(0) == W, ctz(0) == W
    assert_eq!(clz8(0), 8);
    assert_eq!(clz8(0x10), 3);
    assert_eq!(clz32(0), 32);
    assert_eq!(clz32(1), 31);
    assert_eq!(clz64(0), 64);
    assert_eq!(clz64(0x00FF_0000_0000_0000), 8);
    assert_eq!(clz128(0), 128);
    assert_eq!(clz128(1), 127);
    assert_eq!(clz128(1u128 << 64), 63);

    assert_eq!(ctz8(0), 8);
    assert_eq!(ctz8(0x40), 6);
    assert_eq!(ctz64(0), 64);
    assert_eq!(ctz64(0x8000_0000_0000_0000), 63);
    assert_eq!(ctz128(0), 128);
    assert_eq!(ctz128(1u128 << 95), 95);

    assert_eq!(bswap16(0x1234), 0x3412);
    assert_eq!(bswap32(0x1234_5678), 0x7856_3412);
    assert_eq!(bswap64(0x0123_4567_89AB_CDEF), 0xEFCD_AB89_6745_2301);
    assert_eq!(
        bswap128(0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10),
        0x100F_0E0D_0C0B_0A09_0807_0605_0403_0201
    );

    assert_eq!(bitrev8(0b1011_0001), 0b1000_1101);
    assert_eq!(bitrev32(0x1234_5678), 0x1234_5678_u32.reverse_bits());
    assert_eq!(
        bitrev64(0xCAFE_BABE_1234_5678),
        0xCAFE_BABE_1234_5678_u64.reverse_bits()
    );
    assert_eq!(
        bitrev128(0x0123_4567_89AB_CDEF_F0E1_D2C3_B4A5_9687),
        0x0123_4567_89AB_CDEF_F0E1_D2C3_B4A5_9687_u128.reverse_bits()
    );
}

// ===========================================================================
// 4. Bitwise Rotate (rotl / rotr) Zero-UB Across Widths & Edge Shifts
// ===========================================================================

#[test]
fn rotl_rotr_edge_shifts_native_execution() {
    let src = r#"!N2
fn rotl_u32 %0:u32 %1:u32 -> u32
  %2:u32 = rotl %0 %1
  ret %2
end

fn rotr_u64 %0:u64 %1:u64 -> u64
  %2:u64 = rotr %0 %1
  ret %2
end

fn rotl_u128 %0:u128 %1:u128 -> u128
  %2:u128 = rotl %0 %1
  ret %2
end

fn rotr_u8 %0:u8 %1:u8 -> u8
  %2:u8 = rotr %0 %1
  ret %2
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "rot", "m4");
    let rotl32: extern "C" fn(u32, u32) -> u32 = unsafe { lib.sym("m4_rotl_u32") };
    let rotr64: extern "C" fn(u64, u64) -> u64 = unsafe { lib.sym("m4_rotr_u64") };
    let rotl128: extern "C" fn(u128, u128) -> u128 = unsafe { lib.sym("m4_rotl_u128") };
    let rotr8: extern "C" fn(u8, u8) -> u8 = unsafe { lib.sym("m4_rotr_u8") };

    let x32 = 0x1234_5678_u32;
    for s in [0u32, 1, 7, 31, 32, 33, 64, 99] {
        assert_eq!(rotl32(x32, s), x32.rotate_left(s));
    }

    let x64 = 0x0123_4567_89AB_CDEF_u64;
    for s in [0u64, 1, 13, 63, 64, 65, 131] {
        assert_eq!(rotr64(x64, s), x64.rotate_right(s as u32));
    }

    let x128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210_u128;
    for s in [0u128, 1, 64, 127, 128, 129, 255] {
        assert_eq!(rotl128(x128, s), x128.rotate_left(s as u32));
    }

    for s in [0u8, 1, 7, 8, 9, 255] {
        assert_eq!(rotr8(0xA5, s), 0xA5u8.rotate_right(u32::from(s)));
    }
}

// ===========================================================================
// 5. Saturating Addition & Subtraction (Signed & Unsigned, All Widths)
// ===========================================================================

#[test]
fn saturating_add_sub_signed_and_unsigned_native_execution() {
    let src = r#"!N2
fn sat_u8 %0:u8 %1:u8 -> u8
  %2:u8 = add_sat %0 %1
  ret %2
end

fn sub_sat_u32 %0:u32 %1:u32 -> u32
  %2:u32 = sub_sat %0 %1
  ret %2
end

fn sat_i32_add %0:i32 %1:i32 -> i32
  %2:i32 = add_sat %0 %1
  ret %2
end

fn sat_i32_sub %0:i32 %1:i32 -> i32
  %2:i32 = sub_sat %0 %1
  ret %2
end

fn sat_i128_add %0:i128 %1:i128 -> i128
  %2:i128 = add_sat %0 %1
  ret %2
end

fn sat_u128_sub %0:u128 %1:u128 -> u128
  %2:u128 = sub_sat %0 %1
  ret %2
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "sat", "m4");
    let sat_u8: extern "C" fn(u8, u8) -> u8 = unsafe { lib.sym("m4_sat_u8") };
    let sub_u32: extern "C" fn(u32, u32) -> u32 = unsafe { lib.sym("m4_sub_sat_u32") };
    let add_i32: extern "C" fn(i32, i32) -> i32 = unsafe { lib.sym("m4_sat_i32_add") };
    let sub_i32: extern "C" fn(i32, i32) -> i32 = unsafe { lib.sym("m4_sat_i32_sub") };
    let add_i128: extern "C" fn(i128, i128) -> i128 = unsafe { lib.sym("m4_sat_i128_add") };
    let sub_u128: extern "C" fn(u128, u128) -> u128 = unsafe { lib.sym("m4_sat_u128_sub") };

    assert_eq!(sat_u8(200, 100), 255);
    assert_eq!(sat_u8(100, 50), 150);
    assert_eq!(sub_u32(10, 50), 0);
    assert_eq!(sub_u32(50, 10), 40);

    assert_eq!(add_i32(i32::MAX, 10), i32::MAX);
    assert_eq!(add_i32(i32::MIN, -10), i32::MIN);
    assert_eq!(sub_i32(i32::MIN, 5), i32::MIN);
    assert_eq!(sub_i32(i32::MAX, -5), i32::MAX);

    assert_eq!(add_i128(i128::MAX, 1), i128::MAX);
    assert_eq!(add_i128(i128::MIN, -1), i128::MIN);
    assert_eq!(sub_u128(5, 100), 0);
    assert_eq!(sub_u128(u128::MAX, 1), u128::MAX - 1);
}

// ===========================================================================
// 6. Widening Multiplication High Half (`mul_hi`) Across Widths
// ===========================================================================

#[test]
fn mul_hi_signed_and_unsigned_widths_native_execution() {
    let src = r#"!N2
fn mul_hi_u64 %0:u64 %1:u64 -> u64
  %2:u64 = mul_hi %0 %1
  ret %2
end

fn mul_hi_i64 %0:i64 %1:i64 -> i64
  %2:i64 = mul_hi %0 %1
  ret %2
end

fn mul_hi_u128 %0:u128 %1:u128 -> u128
  %2:u128 = mul_hi %0 %1
  ret %2
end

fn mul_hi_i128 %0:i128 %1:i128 -> i128
  %2:i128 = mul_hi %0 %1
  ret %2
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "mulhi", "m4");
    let mh_u64: extern "C" fn(u64, u64) -> u64 = unsafe { lib.sym("m4_mul_hi_u64") };
    let mh_i64: extern "C" fn(i64, i64) -> i64 = unsafe { lib.sym("m4_mul_hi_i64") };
    let mh_u128: extern "C" fn(u128, u128) -> u128 = unsafe { lib.sym("m4_mul_hi_u128") };
    let mh_i128: extern "C" fn(i128, i128) -> i128 = unsafe { lib.sym("m4_mul_hi_i128") };

    assert_eq!(mh_u64(u64::MAX, u64::MAX), u64::MAX - 1);
    assert_eq!(mh_u64(1u64 << 40, 1u64 << 30), 1u64 << 6);

    assert_eq!(mh_i64(-1, 1), -1);
    assert_eq!(mh_i64(i64::MIN, i64::MIN), 1i64 << 62);
    assert_eq!(mh_i64(i64::MIN, 2), -1);

    assert_eq!(mh_u128(u128::MAX, u128::MAX), u128::MAX - 1);
    assert_eq!(mh_u128(1u128 << 100, 1u128 << 40), 1u128 << 12);

    assert_eq!(mh_i128(-1, 1), -1);
    assert_eq!(mh_i128(i128::MIN, i128::MIN), 1i128 << 126);
    assert_eq!(mh_i128(i128::MIN, 2), -1);
}

// ===========================================================================
// 7. Cache-Line & SIMD Alignment Hints (own_alloc, arena_alloc, schema)
// ===========================================================================

#[test]
fn alignment_own_alloc_arena_alloc_and_schema_native_execution() {
    let src = r#"!N2
schema align(64) Particle
  x:f32
  vx:f32
end

fn make_aligned_own %0:usize -> own<f32>
  own_alloc align(64) %1:own<f32> %0
  ret %1
end

fn free_aligned_own %0:own<f32> -> void
  own_free %0
  ret
end

fn arena_aligned_sum %0:arena %1:usize -> f32
  arena_alloc align(64) %2:mut<f32> %0 %1
  for_range %3 0 %1
    %4:f32 = cast f32 %3
    st %2 %3 %4
  end
  %5:f32 = reduce_add 0.0 %1 %6
    %7:f32 = ld %2 %6
    yield %7
  ret %5
end

fn step_particles %0:soa_mut<Particle> %1:f32 -> void
  col_mut %2:mut<f32> %0 x
  col_ro %3:ro<f32> %0 vx
  %4:usize = len %0
  %5:usize = div %4 8
  %6:vec<f32, 8> = v_splat f32 8 %1
  for_range %7 0 %5
    %8:usize = mul %7 8
    %9:vec<f32, 8> = v_load %2 %8
    %10:vec<f32, 8> = v_load %3 %8
    %11:vec<f32, 8> = v_fma %10 %6 %9
    v_store %2 %8 %11
  end
  ret
end
"#;

    let (lib, art) = LoadedLib::compile_and_load(src, "align", "m4");
    assert!(art.c_source.contains("noesis_alloc_aligned_zeroed(64ULL"));
    assert!(art.c_source.contains("__builtin_assume_aligned"));

    let make_own: extern "C" fn(usize) -> OwnF32 = unsafe { lib.sym("m4_make_aligned_own") };
    let free_own: extern "C" fn(OwnF32) = unsafe { lib.sym("m4_free_aligned_own") };
    let arena_sum: extern "C" fn(*mut u8, usize, usize) -> f32 =
        unsafe { lib.sym("m4_arena_aligned_sum") };
    let step_p: extern "C" fn(*mut f32, *mut f32, usize, f32) =
        unsafe { lib.sym("m4_step_particles") };

    let buf = make_own(32);
    assert_eq!(buf.len, 32);
    assert!(!buf.ptr.is_null());
    assert_eq!(
        (buf.ptr as usize) % 64,
        0,
        "own_alloc align(64) must return 64-byte aligned pointer"
    );
    let slice = unsafe { std::slice::from_raw_parts(buf.ptr, buf.len) };
    assert!(
        slice.iter().all(|&v| v == 0.0),
        "aligned own_alloc must be zero-initialized"
    );
    free_own(buf);

    // Deliberately pass an unaligned (+3 byte offset) arena buffer to prove bump padding works
    let mut raw_arena = vec![0u8; 4096];
    let unaligned_ptr = unsafe { raw_arena.as_mut_ptr().add(3) };
    let s = arena_sum(unaligned_ptr, 4093, 10);
    assert!((s - 45.0).abs() < 1e-6);

    // Test aligned schema SoA SIMD kernel with 64-byte aligned buffers
    let own_x = make_own(16);
    let own_vx = make_own(16);
    unsafe {
        let xs = std::slice::from_raw_parts_mut(own_x.ptr, 16);
        let vxs = std::slice::from_raw_parts_mut(own_vx.ptr, 16);
        for i in 0..16 {
            xs[i] = i as f32;
            vxs[i] = 2.0;
        }
    }
    step_p(own_x.ptr, own_vx.ptr, 16, 0.5);
    let xs_after = unsafe { std::slice::from_raw_parts(own_x.ptr, 16) };
    for (i, &v) in xs_after.iter().enumerate() {
        assert!((v - (i as f32 + 1.0)).abs() < 1e-6);
    }
    free_own(own_x);
    free_own(own_vx);
}

// ===========================================================================
// 8. Invalid Alignment Rejection (Parse + Prover)
// ===========================================================================

#[test]
fn invalid_alignment_rejected_at_parse_and_prover() {
    for bad in ["align(0)", "align(1)", "align(3)", "align(7)", "align(128)"] {
        let s_schema = format!("!N2\nschema {bad} S\n  a:f32\nend\nfn f -> void\n  ret\nend\n");
        assert!(
            parse_sys_noe(&s_schema).is_err(),
            "schema {bad} must be rejected"
        );
        let s_own = format!(
            "!N2\nfn f -> void\n  own_alloc {bad} %0:own<f32> 4\n  own_free %0\n  ret\nend\n"
        );
        assert!(
            parse_sys_noe(&s_own).is_err(),
            "own_alloc {bad} must be rejected"
        );
        let s_arena = format!(
            "!N2\nfn f %0:arena -> void\n  arena_alloc {bad} %1:mut<f32> %0 4\n  ret\nend\n"
        );
        assert!(
            parse_sys_noe(&s_arena).is_err(),
            "arena_alloc {bad} must be rejected"
        );
    }

    // Programmatic AST check: prover rejects invalid alignment even if parser is bypassed
    let bad_mod = SysModule {
        schemas: vec![SchemaDef {
            name: "Bad".to_string(),
            align: Some(12),
            fields: vec![SchemaField {
                name: "x".to_string(),
                ty: ScalarType::F32,
            }],
        }],
        cells: vec![],
        extern_fns: vec![],
        functions: vec![Function {
            name: "f".to_string(),
            params: vec![],
            ret_type: SysType::Void,
            body: vec![Stmt::Return(None)],
        }],
    };
    let err = verify_sys_module(&bad_mod).unwrap_err();
    assert!(err.message.contains("unsupported alignment"));
}

// ===========================================================================
// 9. SIMD vec<f32, 8> Dot Product (v_splat, v_load, v_fma, v_hadd + tail)
// ===========================================================================

#[test]
fn simd_dot_f32_vec8_vload_vfma_vhadd_plus_scalar_tail_native() {
    let src = r#"!N2
fn simd_dot_f32 %0:ro<f32> %1:ro<f32> -> f32
  %2:usize = len %0
  %3:usize = len %1
  %4:usize = min %2 %3
  %5:usize = div %4 8
  %6:vec<f32, 8> = v_splat f32 8 0.0
  var %7:vec<f32, 8> = %6
  for_range %8 0 %5
    %9:usize = mul %8 8
    %10:vec<f32, 8> = v_load %0 %9
    %11:vec<f32, 8> = v_load %1 %9
    %12:vec<f32, 8> = v_fma %10 %11 %7
    set %7 = %12
  end
  %13:f32 = v_hadd %7
  var %14:f32 = %13
  %15:usize = mul %5 8
  for_range %16 %15 %4
    %17:f32 = ld %0 %16
    %18:f32 = ld %1 %16
    %19:f32 = fma %17 %18 %14
    set %14 = %19
  end
  ret %14
end
"#;

    let module = parse_sys_noe(src).expect("parse failed");
    let cert = verify_sys_module(&module).expect("prover failed");
    assert_eq!(cert.functions[0].proven_loads, 4); // 2 SIMD v_load + 2 scalar ld

    let (lib, art) = LoadedLib::compile_and_load(src, "simd_dot8", "m4");
    assert!(art
        .c_source
        .contains("typedef float noesis_v8_f32 __attribute__((vector_size(32)));"));

    let dot: extern "C" fn(*const f32, usize, *const f32, usize) -> f32 =
        unsafe { lib.sym("m4_simd_dot_f32") };

    for n in [0usize, 1, 7, 8, 9, 15, 16, 37, 1029] {
        let a: Vec<f32> = (0..n).map(|i| ((i % 13) as f32) * 0.25 - 1.0).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i % 7) as f32) * 0.5 + 0.1).collect();
        let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let got = dot(a.as_ptr(), a.len(), b.as_ptr(), b.len());
        assert!(
            (got - expected).abs() < 1e-3,
            "n={n}: got={got}, expected={expected}"
        );
    }
}

// ===========================================================================
// 10. 512-bit SIMD vec<f32, 16> SAXPY (v_load, v_fma, v_store)
// ===========================================================================

#[test]
fn simd_vec16_f32_avx512_saxpy_vload_vstore_native() {
    let src = r#"!N2
fn saxpy_v16 %0:f32 %1:ro<f32> %2:ro<f32> %3:mut<f32> -> void
  %4:usize = len %1
  %5:usize = len %2
  %6:usize = len %3
  %7:usize = min %4 %5
  %8:usize = min %7 %6
  %9:usize = div %8 16
  %10:vec<f32, 16> = v_splat f32 16 %0
  for_range %11 0 %9
    %12:usize = mul %11 16
    %13:vec<f32, 16> = v_load %1 %12
    %14:vec<f32, 16> = v_load %2 %12
    %15:vec<f32, 16> = v_fma %10 %13 %14
    v_store %3 %12 %15
  end
  %16:usize = mul %9 16
  for_range %17 %16 %8
    %18:f32 = ld %1 %17
    %19:f32 = ld %2 %17
    %20:f32 = fma %0 %18 %19
    st %3 %17 %20
  end
  ret
end
"#;

    let (lib, art) = LoadedLib::compile_and_load(src, "saxpy16", "m4");
    assert!(art
        .c_source
        .contains("typedef float noesis_v16_f32 __attribute__((vector_size(64)));"));

    let saxpy: extern "C" fn(f32, *const f32, usize, *const f32, usize, *mut f32, usize) =
        unsafe { lib.sym("m4_saxpy_v16") };

    let n = 53usize;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let y: Vec<f32> = (0..n).map(|i| (n - i) as f32).collect();
    let mut out = vec![0.0f32; n];
    saxpy(2.5, x.as_ptr(), n, y.as_ptr(), n, out.as_mut_ptr(), n);
    for i in 0..n {
        let exp = 2.5 * x[i] + y[i];
        assert!((out[i] - exp).abs() < 1e-5, "lane {i}: {} != {exp}", out[i]);
    }
}

// ===========================================================================
// 11. SIMD vec<f64, 4> ALU (v_add/sub/mul/div/min/max) & Reductions
// ===========================================================================

#[test]
fn simd_vec4_f64_arithmetic_div_min_max_hmin_hmax_native() {
    let src = r#"!N2
fn vec4_f64_kernel %0:ro<f64> %1:ro<f64> %2:mut<f64> -> f64
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 4 %3
  guard <= 4 %4
  guard <= 4 %5
  %6:vec<f64, 4> = v_load %0 0
  %7:vec<f64, 4> = v_load %1 0
  %8:vec<f64, 4> = v_add %6 %7
  %9:vec<f64, 4> = v_sub %6 %7
  %10:vec<f64, 4> = v_mul %8 %9
  %11:vec<f64, 4> = v_div %10 %7
  %12:vec<f64, 4> = v_min %11 %8
  %13:vec<f64, 4> = v_max %12 %9
  v_store %2 0 %13
  %14:f64 = v_hmax %13
  %15:f64 = v_hmin %13
  %16:f64 = v_extract %13 2
  %17:f64 = add %14 %15
  %18:f64 = add %17 %16
  ret %18
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "v4f64", "m4");
    let f: extern "C" fn(*const f64, usize, *const f64, usize, *mut f64, usize) -> f64 =
        unsafe { lib.sym("m4_vec4_f64_kernel") };

    let a = [10.0, 6.0, 8.0, 4.0];
    let b = [2.0, 3.0, 4.0, 2.0];
    let mut out = [0.0f64; 4];
    let got = f(a.as_ptr(), 4, b.as_ptr(), 4, out.as_mut_ptr(), 4);

    let mut exp_out = [0.0f64; 4];
    for i in 0..4 {
        let sum = a[i] + b[i];
        let diff = a[i] - b[i];
        let div = (sum * diff) / b[i];
        exp_out[i] = div.min(sum).max(diff);
        assert!((out[i] - exp_out[i]).abs() < 1e-12);
    }
    let exp_ret = exp_out.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        + exp_out.iter().copied().fold(f64::INFINITY, f64::min)
        + exp_out[2];
    assert!((got - exp_ret).abs() < 1e-12);
}

// ===========================================================================
// 12. SIMD vec<i32, 8> Comparisons, v_select, Bitwise & Zero-Safe v_div
// ===========================================================================

#[test]
fn simd_vec8_i32_vcmp_vselect_bitwise_div_zero_safe_native() {
    let src = r#"!N2
fn vec8_i32_blend %0:ro<i32> %1:ro<i32> %2:mut<i32> -> i32
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 8 %3
  guard <= 8 %4
  guard <= 8 %5
  %6:vec<i32, 8> = v_load %0 0
  %7:vec<i32, 8> = v_load %1 0
  %8:vec<i32, 8> = v_cmp_lt %6 %7
  %9:vec<i32, 8> = v_add %6 %7
  %10:vec<i32, 8> = v_div %6 %7
  %11:vec<i32, 8> = v_select %8 %9 %10
  %12:vec<i32, 8> = v_splat i32 8 255
  %13:vec<i32, 8> = v_and %11 %12
  %14:vec<i32, 8> = v_or %13 %13
  %15:vec<i32, 8> = v_xor %14 %13
  %16:vec<i32, 8> = v_add %11 %15
  v_store %2 0 %16
  %17:i32 = v_hadd %16
  ret %17
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "v8i32", "m4");
    let f: extern "C" fn(*const i32, usize, *const i32, usize, *mut i32, usize) -> i32 =
        unsafe { lib.sym("m4_vec8_i32_blend") };

    // Test v_cmp_lt, v_select, v_and/v_or/v_xor, and zero-safe v_div (including b=0 and INT32_MIN/-1!)
    let a = [1, 20, -5, 100, -100, 50, -10, 7];
    let b = [10, 4, 2, 0, -25, 10, -20, 7];
    let mut out = [0i32; 8];
    let sum = f(a.as_ptr(), 8, b.as_ptr(), 8, out.as_mut_ptr(), 8);

    // 0: 1<10 -> 11; 1: 20/4 -> 5; 2: -5<2 -> -3; 3: 100/0 -> 0;
    // 4: -100<-25 -> -125; 5: 50/10 -> 5; 6: -10/-20 -> 0; 7: 7/7 -> 1
    assert_eq!(out, [11, 5, -3, 0, -125, 5, 0, 1]);
    assert_eq!(sum, out.iter().sum::<i32>());

    // Also verify INT32_MIN / -1 via v_div does not SIGFPE
    let div_src = r#"!N2
fn vdiv_i32_edge %0:ro<i32> %1:ro<i32> %2:mut<i32> -> void
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 4 %3
  guard <= 4 %4
  guard <= 4 %5
  %6:vec<i32, 4> = v_load %0 0
  %7:vec<i32, 4> = v_load %1 0
  %8:vec<i32, 4> = v_div %6 %7
  v_store %2 0 %8
  ret
end
"#;
    let (div_lib, _) = LoadedLib::compile_and_load(div_src, "vdiv_edge", "m4d");
    let f_div: extern "C" fn(*const i32, usize, *const i32, usize, *mut i32, usize) =
        unsafe { div_lib.sym("m4d_vdiv_i32_edge") };
    let da = [i32::MIN, 42, -15, 9];
    let db = [-1, 0, 3, -3];
    let mut dout = [0i32; 4];
    f_div(da.as_ptr(), 4, db.as_ptr(), 4, dout.as_mut_ptr(), 4);
    assert_eq!(dout, [i32::MIN, 0, -5, -3]);
}

// ===========================================================================
// 13. SIMD vec<u8, 16> Byte Search, Masking, v_hmax, v_hmin, v_extract
// ===========================================================================

#[test]
fn simd_vec16_u8_byte_search_vhmax_vhmin_vextract_native() {
    let src = r#"!N2
fn count_byte_matches_16 %0:ro<u8> %1:u8 -> u32
  %2:usize = len %0
  %3:usize = div %2 16
  %4:vec<u8, 16> = v_splat u8 16 %1
  %5:vec<u8, 16> = v_splat u8 16 1
  %6:vec<u8, 16> = v_splat u8 16 0
  var %7:u32 = 0
  for_range %8 0 %3
    %9:usize = mul %8 16
    %10:vec<u8, 16> = v_load %0 %9
    %11:vec<i8, 16> = v_cmp_eq %10 %4
    %12:vec<u8, 16> = v_select %11 %5 %6
    %13:u8 = v_hadd %12
    %14:u32 = cast u32 %13
    %15:u32 = add %7 %14
    set %7 = %15
  end
  ret %7
end

fn byte16_extremes %0:ro<u8> -> u32
  %1:usize = len %0
  guard <= 16 %1
  %2:vec<u8, 16> = v_load %0 0
  %3:u8 = v_hmax %2
  %4:u8 = v_hmin %2
  %5:u8 = v_extract %2 15
  %6:u32 = cast u32 %3
  %7:u32 = cast u32 %4
  %8:u32 = cast u32 %5
  %9:u32 = shl %6 16
  %10:u32 = shl %7 8
  %11:u32 = or %9 %10
  %12:u32 = or %11 %8
  ret %12
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "v16u8", "m4");
    let count_fn: extern "C" fn(*const u8, usize, u8) -> u32 =
        unsafe { lib.sym("m4_count_byte_matches_16") };
    let ext_fn: extern "C" fn(*const u8, usize) -> u32 = unsafe { lib.sym("m4_byte16_extremes") };

    let haystack = b"noesis_simd_16B!noesis_simd_16B!";
    assert_eq!(haystack.len(), 32);
    assert_eq!(count_fn(haystack.as_ptr(), haystack.len(), b's'), 6);
    assert_eq!(count_fn(haystack.as_ptr(), haystack.len(), b'z'), 0);

    let block: [u8; 16] = [
        42, 99, 7, 250, 13, 88, 4, 19, 200, 12, 33, 44, 55, 66, 77, 123,
    ];
    let packed = ext_fn(block.as_ptr(), 16);
    assert_eq!((packed >> 16) & 0xFF, 250); // hmax
    assert_eq!((packed >> 8) & 0xFF, 4); // hmin
    assert_eq!(packed & 0xFF, 123); // lane 15
}

// ===========================================================================
// 14. SIMD v_shuffle (Two-Vector Interleave & Single-Vector Reverse)
// ===========================================================================

#[test]
fn simd_vshuffle_interleave_and_reverse_native() {
    let src = r#"!N2
fn interleave_i32_4 %0:ro<i32> %1:ro<i32> %2:mut<i32> -> void
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 4 %3
  guard <= 4 %4
  guard <= 8 %5
  %6:vec<i32, 4> = v_load %0 0
  %7:vec<i32, 4> = v_load %1 0
  %8:vec<i32, 4> = v_shuffle %6 %7 0,4,1,5
  %9:vec<i32, 4> = v_shuffle %6 %7 2,6,3,7
  v_store %2 0 %8
  v_store %2 4 %9
  ret
end

fn reverse_f32_8 %0:ro<f32> %1:mut<f32> -> void
  %2:usize = len %0
  %3:usize = len %1
  guard <= 8 %2
  guard <= 8 %3
  %4:vec<f32, 8> = v_load %0 0
  %5:vec<f32, 8> = v_shuffle %4 %4 7,6,5,4,3,2,1,0
  v_store %1 0 %5
  ret
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "shuf", "m4");
    let interleave: extern "C" fn(*const i32, usize, *const i32, usize, *mut i32, usize) =
        unsafe { lib.sym("m4_interleave_i32_4") };
    let rev8: extern "C" fn(*const f32, usize, *mut f32, usize) =
        unsafe { lib.sym("m4_reverse_f32_8") };

    let a = [1, 2, 3, 4];
    let b = [10, 20, 30, 40];
    let mut out = [0i32; 8];
    interleave(a.as_ptr(), 4, b.as_ptr(), 4, out.as_mut_ptr(), 8);
    assert_eq!(out, [1, 10, 2, 20, 3, 30, 4, 40]);

    let inp = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut rev = [0.0f32; 8];
    rev8(inp.as_ptr(), 8, rev.as_mut_ptr(), 8);
    assert_eq!(rev, [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
}

// ===========================================================================
// 15. SIMD Static Bounds Proof Idioms (shr/shl, 2x Unrolled, while_lt, if_cond)
// ===========================================================================

#[test]
fn simd_bounds_proof_patterns_while_lt_unrolled_and_guarded_if() {
    let src = r#"!N2
fn shr_shl_sum %0:ro<f32> -> f32
  %1:usize = len %0
  %2:usize = shr %1 3
  %3:vec<f32, 8> = v_splat f32 8 0.0
  var %4:vec<f32, 8> = %3
  for_range %5 0 %2
    %6:usize = shl %5 3
    %7:vec<f32, 8> = v_load %0 %6
    %8:vec<f32, 8> = v_add %4 %7
    set %4 = %8
  end
  %9:f32 = v_hadd %4
  ret %9
end

fn unrolled_2x_sum %0:ro<f32> -> f32
  %1:usize = len %0
  %2:usize = div %1 16
  %3:vec<f32, 8> = v_splat f32 8 0.0
  var %4:vec<f32, 8> = %3
  for_range %5 0 %2
    %6:usize = mul %5 16
    %7:usize = add %6 8
    %8:vec<f32, 8> = v_load %0 %6
    %9:vec<f32, 8> = v_load %0 %7
    %10:vec<f32, 8> = v_add %8 %9
    %11:vec<f32, 8> = v_add %4 %10
    set %4 = %11
  end
  %12:f32 = v_hadd %4
  ret %12
end

fn while_lt_simd_sum %0:ro<f32> -> f32
  %1:usize = len %0
  guard <= 7 %1
  %2:usize = sub %1 7
  %3:vec<f32, 8> = v_splat f32 8 0.0
  var %4:vec<f32, 8> = %3
  var %5:usize = 0
  while_lt %5 %2
    %6:vec<f32, 8> = v_load %0 %5
    %7:vec<f32, 8> = v_add %4 %6
    set %4 = %7
    %8:usize = add %5 8
    set %5 = %8
  end
  %9:f32 = v_hadd %4
  ret %9
end

fn guarded_if_load %0:ro<f32> %1:usize -> f32
  %2:usize = len %0
  %3:usize = add %1 8
  %4:bool = le %3 %2
  if_cond %4
    %5:vec<f32, 8> = v_load %0 %1
    %6:f32 = v_hadd %5
    ret %6
  end
  ret 0.0
end
"#;

    let (lib, _art) = LoadedLib::compile_and_load(src, "proofs", "m4");
    let f_shr: extern "C" fn(*const f32, usize) -> f32 = unsafe { lib.sym("m4_shr_shl_sum") };
    let f_unr: extern "C" fn(*const f32, usize) -> f32 = unsafe { lib.sym("m4_unrolled_2x_sum") };
    let f_whl: extern "C" fn(*const f32, usize) -> f32 = unsafe { lib.sym("m4_while_lt_simd_sum") };
    let f_if: extern "C" fn(*const f32, usize, usize) -> f32 =
        unsafe { lib.sym("m4_guarded_if_load") };

    let data: Vec<f32> = (1..=32).map(|x| x as f32).collect();
    let total32: f32 = data.iter().sum();
    assert!((f_shr(data.as_ptr(), 32) - total32).abs() < 1e-4);
    assert!((f_unr(data.as_ptr(), 32) - total32).abs() < 1e-4);
    assert!((f_whl(data.as_ptr(), 32) - total32).abs() < 1e-4);
    assert!((f_whl(data.as_ptr(), 8) - 36.0).abs() < 1e-4); // exact boundary len == 8!
    assert!((f_whl(data.as_ptr(), 7) - 0.0).abs() < 1e-4); // len < 8 -> 0 full vectors
    assert!((f_if(data.as_ptr(), 32, 24) - data[24..32].iter().sum::<f32>()).abs() < 1e-4);
    assert_eq!(f_if(data.as_ptr(), 32, 25), 0.0);
    // Overflow wraparound check at runtime: usize::MAX - 2 + 8 wraps to 5 <= 32, MUST return 0.0!
    assert_eq!(f_if(data.as_ptr(), 32, usize::MAX - 2), 0.0);
}

// ===========================================================================
// 16. Adversarial SIMD Bounds & Overflow Rejection Tests
// ===========================================================================

#[test]
fn simd_unproven_bounds_and_overflow_wraparound_rejected() {
    // 1. Only proves `i < len`, NOT `i + 8 <= len`!
    let bad_scalar_bound = r#"!N2
fn bad_load %0:ro<f32> -> f32
  %1:usize = len %0
  var %2:f32 = 0.0
  for_range %3 0 %1
    %4:vec<f32, 8> = v_load %0 %3
    %5:f32 = v_hadd %4
    set %2 = %5
  end
  ret %2
end
"#;
    let rep = check_source_report("bad_load.noe", bad_scalar_bound);
    assert!(!rep.ok);
    assert_eq!(rep.diagnostics[0].code, "E3001");
    assert!(rep.diagnostics[0].message.contains("UNPROVEN BOUNDS"));
    assert!(rep.diagnostics[0].message.contains("counterexample"));

    // 2. Guard checks 7 <= len, then tries vec<f32, 8> v_load at 0
    let bad_off_by_one = r#"!N2
fn bad_guard %0:ro<f32> -> f32
  %1:usize = len %0
  guard <= 7 %1
  %2:vec<f32, 8> = v_load %0 0
  %3:f32 = v_hadd %2
  ret %3
end
"#;
    let rep2 = check_source_report("bad_guard.noe", bad_off_by_one);
    assert!(!rep2.ok);
    assert_eq!(rep2.diagnostics[0].code, "E3001");

    // 3. Stride mismatch: div len 4 + mul k 4 only proves idx + 4 <= len, NOT idx + 8 <= len!
    let bad_stride = r#"!N2
fn bad_stride %0:ro<f32> -> f32
  %1:usize = len %0
  %2:usize = div %1 4
  var %3:f32 = 0.0
  for_range %4 0 %2
    %5:usize = mul %4 4
    %6:vec<f32, 8> = v_load %0 %5
    %7:f32 = v_hadd %6
    set %3 = %7
  end
  ret %3
end
"#;
    assert!(!check_source_report("bad_stride.noe", bad_stride).ok);

    // 4. v_store to ro<f32> rejected with E3004
    let bad_ro_store = r#"!N2
fn bad_ro %0:ro<f32> -> void
  %1:usize = len %0
  guard <= 8 %1
  %2:vec<f32, 8> = v_splat f32 8 1.0
  v_store %0 0 %2
  ret
end
"#;
    let rep4 = check_source_report("bad_ro.noe", bad_ro_store);
    assert!(!rep4.ok);
    assert_eq!(rep4.diagnostics[0].code, "E3004");

    // 5. v_store unproven bounds rejected with E3001
    let bad_vstore_bounds = r#"!N2
fn bad_vst %0:mut<f32> %1:usize -> void
  %2:usize = len %0
  guard <= %1 %2
  %3:vec<f32, 8> = v_splat f32 8 1.0
  v_store %0 %1 %3
  ret
end
"#;
    let rep5 = check_source_report("bad_vst.noe", bad_vstore_bounds);
    assert!(!rep5.ok);
    assert_eq!(rep5.diagnostics[0].code, "E3001");
}

// ===========================================================================
// 17. Adversarial SIMD Lane Indices, Lane Counts & Type Rules Rejected
// ===========================================================================

#[test]
fn simd_static_lane_extract_shuffle_and_type_errors_rejected() {
    // 1. v_extract lane >= L
    let bad_extract = r#"!N2
fn f -> f32
  %0:vec<f32, 8> = v_splat f32 8 1.0
  %1:f32 = v_extract %0 8
  ret %1
end
"#;
    let r1 = check_source_report("bad_ext.noe", bad_extract);
    assert!(!r1.ok);
    assert!(r1.diagnostics[0]
        .message
        .contains("out-of-range `v_extract`"));

    // 2. v_shuffle index >= 2*L
    let bad_shuf_idx = r#"!N2
fn f -> f32
  %0:vec<f32, 4> = v_splat f32 4 1.0
  %1:vec<f32, 4> = v_shuffle %0 %0 0,1,2,8
  %2:f32 = v_extract %1 0
  ret %2
end
"#;
    let r2 = check_source_report("bad_shuf_idx.noe", bad_shuf_idx);
    assert!(!r2.ok);
    assert!(r2.diagnostics[0]
        .message
        .contains("out-of-range `v_shuffle`"));

    // 3. v_shuffle wrong lane count
    let bad_shuf_len = r#"!N2
fn f -> f32
  %0:vec<f32, 8> = v_splat f32 8 1.0
  %1:vec<f32, 8> = v_shuffle %0 %0 0,1,2,3
  %2:f32 = v_extract %1 0
  ret %2
end
"#;
    let r3 = check_source_report("bad_shuf_len.noe", bad_shuf_len);
    assert!(!r3.ok);
    assert!(r3.diagnostics[0].message.contains("lane count mismatch"));

    // 4. Invalid SIMD lane counts / element types rejected at parse
    for bad_ty in [
        "vec<f32, 3>",
        "vec<f32, 128>",
        "vec<bool, 8>",
        "vec<f16, 8>",
    ] {
        let s = format!("!N2\nfn f -> void\n  %0:{bad_ty} = v_splat f32 8 0.0\n  ret\nend\n");
        assert!(parse_sys_noe(&s).is_err(), "{bad_ty} must be rejected");
    }

    // 5. Bitwise SIMD op on float vector rejected
    let bad_bit_float = r#"!N2
fn f -> f32
  %0:vec<f32, 8> = v_splat f32 8 1.0
  %1:vec<f32, 8> = v_and %0 %0
  %2:f32 = v_hadd %1
  ret %2
end
"#;
    assert!(!check_source_report("bad_bit_f.noe", bad_bit_float).ok);

    // 6. v_fma on integer vector rejected
    let bad_int_fma = r#"!N2
fn f -> i32
  %0:vec<i32, 8> = v_splat i32 8 1
  %1:vec<i32, 8> = v_fma %0 %0 %0
  %2:i32 = v_hadd %1
  ret %2
end
"#;
    assert!(!check_source_report("bad_int_fma.noe", bad_int_fma).ok);

    // 7. vec<T, L> forbidden across FFI fn parameter/return boundaries
    let bad_param = "!N2\nfn f %0:vec<f32, 8> -> void\n  ret\nend\n";
    assert!(!check_source_report("bad_param.noe", bad_param).ok);
    let bad_ret = "!N2\nfn f -> vec<f32, 8>\n  %0:vec<f32, 8> = v_splat f32 8 1.0\n  ret %0\nend\n";
    assert!(!check_source_report("bad_ret.noe", bad_ret).ok);

    // 8. v_store forbidden inside reduce_add
    let bad_reduce = r#"!N2
fn f %0:mut<f32> -> f32
  %1:usize = len %0
  %2:usize = div %1 8
  %3:vec<f32, 8> = v_splat f32 8 1.0
  %4:f32 = reduce_add 0.0 %2 %5
    %6:usize = mul %5 8
    v_store %0 %6 %3
    yield 1.0
  ret %4
end
"#;
    assert!(parse_sys_noe(bad_reduce).is_err());
}

// ===========================================================================
// 18. Linear Ownership (`own<T>`) + Aligned SIMD NLL Borrow Safety
// ===========================================================================

#[test]
fn simd_and_aligned_own_nll_borrow_safety() {
    let valid_src = r#"!N2
fn own_simd_roundtrip -> f32
  own_alloc align(64) %0:own<f32> 16
  own_mut %1:mut<f32> %0
  %2:vec<f32, 8> = v_splat f32 8 3.5
  v_store %1 0 %2
  v_store %1 8 %2
  own_ro %3:ro<f32> %0
  %4:vec<f32, 8> = v_load %3 0
  %5:vec<f32, 8> = v_load %3 8
  %6:vec<f32, 8> = v_add %4 %5
  %7:f32 = v_hadd %6
  own_free %0
  ret %7
end
"#;
    let (lib, _art) = LoadedLib::compile_and_load(valid_src, "own_simd", "m4");
    let f: extern "C" fn() -> f32 = unsafe { lib.sym("m4_own_simd_roundtrip") };
    assert!((f() - 56.0).abs() < 1e-5);

    // Dangling SIMD v_load after own_free MUST be rejected with E3006!
    let dangling_src = r#"!N2
fn bad_dangling -> f32
  own_alloc align(64) %0:own<f32> 8
  own_ro %1:ro<f32> %0
  own_free %0
  %2:vec<f32, 8> = v_load %1 0
  %3:f32 = v_hadd %2
  ret %3
end
"#;
    let rep = check_source_report("dangling.noe", dangling_src);
    assert!(!rep.ok);
    assert_eq!(rep.diagnostics[0].code, "E3006");
}

// ===========================================================================
// 19. Lossless NIR Lowering & `.noeb` v2 Binary Roundtrip (All New Features)
// ===========================================================================

#[test]
fn nir_lowering_and_noeb_v2_lossless_roundtrip_all_new_features() {
    let src = r#"!N2
schema align(64) AlignedRec
  x:f32
  y:f16
  z:bf16
  big:i128
end

fn full_feature_roundtrip %0:ro<f32> %1:mut<f32> %2:arena %3:u128 %4:i128 %5:f16 %6:bf16 -> f32
  %7:usize = len %0
  %8:usize = len %1
  guard <= 8 %7
  guard <= 8 %8
  arena_alloc align(32) %10:mut<f32> %2 8
  own_alloc align(64) %9:own<f32> 8
  %11:u128 = const 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF
  %12:u128 = xor %3 %11
  %13:u128 = rotl %12 17
  %14:u128 = rotr %13 5
  %15:u128 = add_sat %14 1
  %16:u128 = sub_sat %15 2
  %17:u128 = mul_hi %16 %3
  %18:u32 = clz %17
  %19:u32 = ctz %17
  %20:u128 = bswap %17
  %21:u128 = bitrev %20
  %22:i128 = const -170141183460469231731687303715884105727
  %23:i128 = add_sat %4 %22
  %24:f16 = add %5 1.5
  %25:bf16 = mul %6 2.0
  %26:f32 = cast f32 %24
  %27:f32 = cast f32 %25
  %28:vec<f32, 8> = v_splat f32 8 %26
  %29:vec<f32, 8> = v_load %0 0
  %30:vec<f32, 8> = v_fma %29 %28 %29
  %31:vec<i32, 8> = v_cmp_lt %29 %30
  %32:vec<f32, 8> = v_select %31 %30 %29
  %33:vec<f32, 8> = v_shuffle %29 %32 0,8,1,9,2,10,3,11
  v_store %1 0 %33
  v_store %10 0 %33
  %34:f32 = v_hadd %33
  %35:f32 = v_hmax %33
  %36:f32 = v_hmin %33
  %37:f32 = v_extract %33 3
  %38:f32 = add %34 %35
  %39:f32 = add %38 %36
  %40:f32 = add %39 %37
  %41:f32 = add %40 %27
  own_free %9
  ret %41
end
"#;

    let ast = parse_sys_noe(src).expect("parse failed");
    verify_sys_module(&ast).expect("prover failed");

    let nir = lower_n2_module(&ast).expect("NIR lowering failed");
    nir.validate().expect("NIR validation failed");

    let bytes = encode_noeb_v2(&nir);
    let decoded = decode_noeb_v2(&bytes).expect("decode_noeb_v2 failed");
    decoded.validate().expect("decoded NIR validation failed");

    assert_eq!(nir, decoded, "NIR roundtrip mismatch");
    assert_eq!(
        nir.structural_hash(),
        decoded.structural_hash(),
        "structural hash mismatch after roundtrip"
    );
    assert_eq!(nir.format_text(), decoded.format_text());
    assert!(nir.format_text().contains("schema align(64) AlignedRec"));
    assert!(nir.format_text().contains("own_alloc align(64)"));
    assert!(nir.format_text().contains("arena_alloc align(32)"));
    assert!(nir.format_text().contains("v_shuffle"));
}

// ===========================================================================
// 20. Safe Rust FFI Wrapper Compilation & GBNF / Prompt Card Completeness
// ===========================================================================

#[test]
fn rust_ffi_wrapper_and_gbnf_prompt_card_cover_numerics_and_simd() {
    let src = r#"!N2
schema align(64) Packet
  a:f32
  h:f16
  b:bf16
end

fn ffi_mix %0:ro<f32> %1:i128 %2:u128 %3:f16 %4:bf16 -> u128
  %5:usize = len %0
  %6:usize = div %5 8
  %7:vec<f32, 8> = v_splat f32 8 1.0
  var %8:vec<f32, 8> = %7
  for_range %9 0 %6
    %10:usize = mul %9 8
    %11:vec<f32, 8> = v_load %0 %10
    %12:vec<f32, 8> = v_add %8 %11
    set %8 = %12
  end
  %13:u128 = add_sat %2 1
  ret %13
end
"#;

    let module = parse_sys_noe(src).expect("parse failed");
    let so_path = tmp_so_path("ffi_mix");
    let art = compile_shared_lib(&module, "m4ffi", &so_path).expect("compile failed");
    let _ = fs::remove_file(&so_path);

    // Compile generated Safe Rust FFI bindings with rustc to verify zero type/syntax errors
    let rs_path = PathBuf::from(format!("/tmp/noesis_m4_ffi_{}.rs", std::process::id()));
    let rlib_path = PathBuf::from(format!("/tmp/libnoesis_m4_ffi_{}.rlib", std::process::id()));
    fs::write(&rs_path, &art.rust_ffi).expect("write rust_ffi");
    let status = Command::new("rustc")
        .args(["--crate-type=lib", "--edition=2021", "-D", "warnings", "-o"])
        .arg(&rlib_path)
        .arg(&rs_path)
        .output()
        .expect("run rustc");
    let _ = fs::remove_file(&rs_path);
    let _ = fs::remove_file(&rlib_path);
    assert!(
        status.status.success(),
        "rustc failed on generated Rust FFI wrapper:\n{}\n--- code ---\n{}",
        String::from_utf8_lossy(&status.stderr),
        art.rust_ffi
    );

    // Verify GBNF grammar & LLM prompt card include all new features and meet compactness limits
    let gbnf = emit_n2_gbnf();
    for tok in [
        "\"i128\"",
        "\"u128\"",
        "\"f16\"",
        "\"bf16\"",
        "\"align(\"",
        "\"vec<\"",
        "\"v_splat \"",
        "\"v_load \"",
        "\"v_store \"",
        "\"v_add\"",
        "\"v_fma \"",
        "\"v_cmp_lt\"",
        "\"v_select \"",
        "\"v_hadd\"",
        "\"v_extract \"",
        "\"v_shuffle \"",
        "\"clz\"",
        "\"ctz\"",
        "\"bswap\"",
        "\"bitrev\"",
        "\"rotl\"",
        "\"rotr\"",
        "\"add_sat\"",
        "\"sub_sat\"",
        "\"mul_hi\"",
    ] {
        assert!(gbnf.contains(tok), "GBNF missing token {tok}");
    }

    let card = emit_llm_prompt_card();
    assert!(
        card.len() < 3_000,
        "prompt card too long: {} chars",
        card.len()
    );
    let words = card.split_whitespace().count();
    assert!(words < 420, "prompt card too verbose: {words} words");
    for kw in [
        "i128",
        "u128",
        "f16",
        "bf16",
        "vec<T, L>",
        "align(",
        "v_load",
        "v_store",
        "v_fma",
        "v_shuffle",
        "clz",
        "mul_hi",
    ] {
        assert!(card.contains(kw), "prompt card missing `{kw}`");
    }
}
