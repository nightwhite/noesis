//! Exact C-ABI Type Mapping & Struct Coercion Rules for Direct LLVM 18 IR.
//!
//! Guarantees 100% binary compatibility with `src/sys/codegen.rs` and Rust `extern "C"`
//! across `x86_64-pc-linux-gnu` (System V AMD64 ABI), `aarch64-unknown-linux-gnu`
//! (AAPCS64), `wasm32-unknown-unknown` (Wasm C ABI), and `x86_64-unknown-none-elf`.

use crate::nir::llvm::target::TargetTriple;
use crate::sys::ast::ScalarType;

/// LLVM SSA register type string for a Noesis [`ScalarType`].
///
/// Note: `Bool` uses `i1` in SSA registers (and `i8` in memory), while `F16`/`BF16`
/// use `i16` matching `codegen.rs`'s `uint16_t` ABI representation.
pub const fn llvm_ssa_scalar_ty(st: ScalarType, target: TargetTriple) -> &'static str {
    match st {
        ScalarType::Bool => "i1",
        ScalarType::I8 | ScalarType::U8 => "i8",
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "i16",
        ScalarType::I32 | ScalarType::U32 => "i32",
        ScalarType::I64 | ScalarType::U64 => "i64",
        ScalarType::Usize => target.usize_llvm_ty(),
        ScalarType::I128 | ScalarType::U128 => "i128",
        ScalarType::F32 => "float",
        ScalarType::F64 => "double",
    }
}

/// LLVM in-memory storage type string for a Noesis [`ScalarType`] (slices, structs, stack).
///
/// In C (`stdbool.h`) and Rust (`bool`), booleans occupy 1 byte (`i8`) in memory.
pub const fn llvm_mem_scalar_ty(st: ScalarType, target: TargetTriple) -> &'static str {
    match st {
        ScalarType::Bool => "i8",
        _ => llvm_ssa_scalar_ty(st, target),
    }
}

/// Exact integer/storage bit width of an integral, boolean, or soft-float scalar on `target`.
pub const fn scalar_bit_width(st: ScalarType, target: TargetTriple) -> u32 {
    match st {
        ScalarType::Bool => 1,
        ScalarType::I8 | ScalarType::U8 => 8,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => 16,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 32,
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => 64,
        ScalarType::Usize => target.pointer_width_bits(),
        ScalarType::I128 | ScalarType::U128 => 128,
    }
}

/// Exact C `(byte_size, byte_align)` of a scalar type on `target`.
pub const fn scalar_size_align(st: ScalarType, target: TargetTriple) -> (u32, u32) {
    match st {
        ScalarType::Bool | ScalarType::I8 | ScalarType::U8 => (1, 1),
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => (2, 2),
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => (4, 4),
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => (8, 8),
        ScalarType::Usize => {
            let b = target.pointer_width_bytes();
            (b, b)
        }
        ScalarType::I128 | ScalarType::U128 => (16, 16),
    }
}

/// C-ABI integer extension attribute for sub-32-bit scalar parameters & return values.
pub const fn scalar_ext_attr(st: ScalarType) -> &'static str {
    match st {
        ScalarType::Bool
        | ScalarType::U8
        | ScalarType::U16
        | ScalarType::F16
        | ScalarType::BF16 => "zeroext ",
        ScalarType::I8 | ScalarType::I16 => "signext ",
        _ => "",
    }
}

/// Suffix used by LLVM typed intrinsics (`@llvm.ctlz.<suffix>`, `@llvm.fma.<suffix>`, etc.).
pub const fn llvm_intrinsic_scalar_suffix(st: ScalarType, target: TargetTriple) -> &'static str {
    match st {
        ScalarType::Bool => "i1",
        ScalarType::I8 | ScalarType::U8 => "i8",
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "i16",
        ScalarType::I32 | ScalarType::U32 => "i32",
        ScalarType::I64 | ScalarType::U64 => "i64",
        ScalarType::Usize => target.usize_llvm_ty(),
        ScalarType::I128 | ScalarType::U128 => "i128",
        ScalarType::F32 => "f32",
        ScalarType::F64 => "f64",
    }
}

/// Formats an LLVM vector type `<L x T>` for `NirType::Vec(elem, lanes)`.
pub fn llvm_vec_ty(elem: ScalarType, lanes: u16, target: TargetTriple) -> String {
    format!("<{lanes} x {}>", llvm_ssa_scalar_ty(elem, target))
}

/// Suffix used by LLVM vector intrinsics (`v8f32`, `v16f32`, `v4i64`, etc.).
pub fn llvm_intrinsic_vec_suffix(elem: ScalarType, lanes: u16, target: TargetTriple) -> String {
    format!("v{lanes}{}", llvm_intrinsic_scalar_suffix(elem, target))
}

/// Exact LLVM IR float literal string using IEEE-754 double hex encoding (`0x...`)
/// so every finite, subnormal, `-0.0`, and `inf` value round-trips with zero precision loss.
pub fn llvm_f32_const(v: f32) -> String {
    // LLVM IR requires `float` hex constants to be written as the 64-bit `double`
    // bit pattern of `(v as f64)` (guaranteed exact for every `f32` value!).
    format!("0x{:016X}", (v as f64).to_bits())
}

/// Exact LLVM IR double literal string using IEEE-754 64-bit hex encoding (`0x...`).
pub fn llvm_f64_const(v: f64) -> String {
    format!("0x{:016X}", v.to_bits())
}

/// Helper rounding `offset` up to the next multiple of power-of-two `align`.
const fn align_up(offset: u32, align: u32) -> u32 {
    (offset + (align - 1)) & !(align - 1)
}

/// Target-specific C-ABI lowering strategy for `res<T, E>` (`struct { bool is_ok; T ok; E err; }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResAbiKind {
    /// Indirect passing: hidden `sret` pointer for returns and `byval` (or indirect ptr on AArch64)
    /// for parameters.
    SretByval {
        /// Whether parameter uses `byval(...)` (x86_64, wasm32) vs plain indirect `ptr readonly` (aarch64).
        use_byval: bool,
    },
    /// Packed into a single scalar integer (`i24`, `i32`, `i40`, `i48`, `i64`).
    DirectInt {
        /// Exact integer width in bits for return value.
        ret_bits: u32,
        /// Exact integer width in bits for parameter value (e.g. `i64` on AArch64, `ret_bits` on x86_64).
        param_bits: u32,
    },
    /// System V AMD64 two-register coerced struct: returns `{ i64, <hi_ty> }`,
    /// takes two arguments `(i64, <hi_ty>)`.
    X86Pair { hi_ty: &'static str },
    /// AAPCS64 two-register coerced aggregate: `[2 x i64]` for both params and returns.
    Aarch64Array2I64,
}

/// Complete layout & C-ABI classification for a `res<T, E>` struct on a given target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResAbiInfo {
    pub ok: ScalarType,
    pub err: ScalarType,
    /// In-memory LLVM struct type `{ i8, <ok_mem>, <err_mem> }`.
    pub mem_ty: String,
    pub size: u32,
    pub align: u32,
    pub kind: ResAbiKind,
}

/// Classifies `typedef struct { bool is_ok; T ok; E err; }` according to the target's exact C ABI.
pub fn classify_res_abi(ok: ScalarType, err: ScalarType, target: TargetTriple) -> ResAbiInfo {
    let (s_ok, a_ok) = scalar_size_align(ok, target);
    let (s_err, a_err) = scalar_size_align(err, target);
    let o_ok = align_up(1, a_ok);
    let o_err = align_up(o_ok + s_ok, a_err);
    let end = o_err + s_err;
    let align = a_ok.max(a_err).max(1);
    let size = align_up(end, align);
    let mem_ty = format!(
        "{{ i8, {}, {} }}",
        llvm_mem_scalar_ty(ok, target),
        llvm_mem_scalar_ty(err, target)
    );

    let kind = match target {
        TargetTriple::Wasm32Simd128 => ResAbiKind::SretByval { use_byval: true },
        TargetTriple::X86_64Linux | TargetTriple::NoStdX86_64 => {
            if size > 16 {
                ResAbiKind::SretByval { use_byval: true }
            } else if end <= 8 {
                let bits = end * 8;
                ResAbiKind::DirectInt {
                    ret_bits: bits,
                    param_bits: bits,
                }
            } else {
                // `size <= 16` and `end > 8`: eightbyte 0 starts with `is_ok: i8` -> INTEGER (`i64`),
                // eightbyte 1 contains exclusively `err` (`o_err == 8`).
                let hi_ty = match err {
                    ScalarType::F32 => "float",
                    ScalarType::F64 => "double",
                    _ => match end - 8 {
                        1 => "i8",
                        2 => "i16",
                        4 => "i32",
                        8 => "i64",
                        _ => "i64",
                    },
                };
                ResAbiKind::X86Pair { hi_ty }
            }
        }
        TargetTriple::Aarch64Linux => {
            if size > 16 {
                ResAbiKind::SretByval { use_byval: false }
            } else if size <= 8 {
                ResAbiKind::DirectInt {
                    ret_bits: end * 8,
                    param_bits: 64,
                }
            } else {
                ResAbiKind::Aarch64Array2I64
            }
        }
    };

    ResAbiInfo {
        ok,
        err,
        mem_ty,
        size,
        align,
        kind,
    }
}

/// Target-specific C-ABI lowering strategy for `own<T>` (`struct { T *ptr; size_t len; }`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnAbiKind {
    /// System V AMD64: returns `{ ptr, i64 }`, takes `(ptr, i64)` in two GP registers.
    X86Pair,
    /// AAPCS64: `[2 x i64]` for both params and returns.
    Aarch64Array2I64,
    /// WebAssembly C ABI: `sret({ ptr, i32 })` / `byval({ ptr, i32 })`.
    WasmSretByval,
}

/// Classifies `typedef struct { T *ptr; size_t len; }` according to the target's exact C ABI.
pub const fn classify_own_abi(target: TargetTriple) -> OwnAbiKind {
    match target {
        TargetTriple::X86_64Linux | TargetTriple::NoStdX86_64 => OwnAbiKind::X86Pair,
        TargetTriple::Aarch64Linux => OwnAbiKind::Aarch64Array2I64,
        TargetTriple::Wasm32Simd128 => OwnAbiKind::WasmSretByval,
    }
}

/// In-memory LLVM struct type string for `own<T>` on `target`.
pub const fn own_mem_ty(target: TargetTriple) -> &'static str {
    match target {
        TargetTriple::Wasm32Simd128 => "{ ptr, i32 }",
        TargetTriple::X86_64Linux | TargetTriple::Aarch64Linux | TargetTriple::NoStdX86_64 => {
            "{ ptr, i64 }"
        }
    }
}
