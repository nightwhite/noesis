//! System V AMD64 C-ABI Layout & Calling Convention Classifier for Noesis NIR.
//!
//! Matches the exact C-ABI emitted by `src/sys/codegen.rs` so that every compiled
//! JIT function pointer can be called directly from Rust via `unsafe extern "C" fn(...)`
//! AND internally across JIT functions with zero wrapper overhead:
//! - `ro<T>` / `mut<T>` / `arena`: expanded into two separate `INTEGER` args `(ptr, len)`
//! - `soa_ro<S>` / `soa_mut<S>`: expanded into `K + 1` separate `INTEGER` args `(col0_ptr, ..., len)`
//! - `own<T>`: 16-byte struct `{ T *ptr; size_t len; }` (2 GP regs or stack; returned in `RAX:RDX`)
//! - `res<T, E>`: `#[repr(C)] struct { bool is_ok; T ok; E err; }` classified via exact
//!   System V AMD64 eightbyte rules (register-returned for `<= 16 B`, hidden `sret` in `RDI`
//!   for `> 16 B`).

use crate::nir::{NirFunction, NirModule, NirSchema, NirType};
use crate::sys::ast::ScalarType;

/// Number of System V AMD64 integer/pointer argument registers (`RDI, RSI, RDX, RCX, R8, R9`).
pub const SYSV_GP_ARG_REGS: usize = 6;
/// Number of System V AMD64 floating-point argument registers (`XMM0..XMM7`).
pub const SYSV_XMM_ARG_REGS: usize = 8;

/// Alignment helper (power-of-two `align`).
#[inline]
pub fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

/// Byte size of a scalar type on x86_64 Linux.
#[inline]
pub fn scalar_size(ty: ScalarType) -> usize {
    match ty {
        ScalarType::I8 | ScalarType::U8 | ScalarType::Bool => 1,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => 2,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 4,
        ScalarType::I64 | ScalarType::U64 | ScalarType::Usize | ScalarType::F64 => 8,
        ScalarType::I128 | ScalarType::U128 => 16,
    }
}

/// ABI alignment of a scalar type on x86_64 Linux.
#[inline]
pub fn scalar_align(ty: ScalarType) -> usize {
    scalar_size(ty)
}

/// Returns `true` if a scalar type belongs to the System V AMD64 `SSE` class (`f32`/`f64`).
#[inline]
pub fn scalar_is_sse(ty: ScalarType) -> bool {
    matches!(ty, ScalarType::F32 | ScalarType::F64)
}

/// Exact `#[repr(C)]` memory layout of `typedef struct { bool is_ok; OK ok; ERR err; }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResLayout {
    pub ok_ty: ScalarType,
    pub err_ty: ScalarType,
    pub off_is_ok: usize,
    pub off_ok: usize,
    pub off_err: usize,
    pub size: usize,
    pub align: usize,
    pub abi_class: StructAbiClass,
}

/// System V AMD64 eightbyte register class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EightbyteClass {
    Integer,
    Sse,
}

/// System V AMD64 aggregate classification for structs (`<= 16 B` in registers, `> 16 B` in memory).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructAbiClass {
    /// Passed/returned in 1 or 2 registers (`count` is 1 or 2).
    Regs {
        count: u8,
        classes: [EightbyteClass; 2],
    },
    /// Passed on caller's stack / returned via hidden `sret` pointer in `RDI`.
    Memory,
}

/// Computes the exact C layout and System V AMD64 classification of `res<ok_ty, err_ty>`.
pub fn res_layout(ok_ty: ScalarType, err_ty: ScalarType) -> ResLayout {
    let ok_sz = scalar_size(ok_ty);
    let ok_al = scalar_align(ok_ty);
    let err_sz = scalar_size(err_ty);
    let err_al = scalar_align(err_ty);

    let off_is_ok = 0usize;
    let off_ok = align_up(1, ok_al);
    let off_err = align_up(off_ok + ok_sz, err_al);
    let align = ok_al.max(err_al).max(1);
    let size = align_up(off_err + err_sz, align);

    let abi_class = if size > 16 {
        StructAbiClass::Memory
    } else {
        let mut eb: [Option<EightbyteClass>; 2] = [None, None];
        let mut merge = |off: usize, sz: usize, cls: EightbyteClass| {
            let start_eb = off / 8;
            let end_eb = (off + sz - 1) / 8;
            for slot in eb.iter_mut().take(end_eb + 1).skip(start_eb) {
                *slot = match (*slot, cls) {
                    (None, c) => Some(c),
                    (Some(EightbyteClass::Integer), _) | (_, EightbyteClass::Integer) => {
                        Some(EightbyteClass::Integer)
                    }
                    (Some(EightbyteClass::Sse), EightbyteClass::Sse) => Some(EightbyteClass::Sse),
                };
            }
        };
        merge(off_is_ok, 1, EightbyteClass::Integer);
        merge(
            off_ok,
            ok_sz,
            if scalar_is_sse(ok_ty) {
                EightbyteClass::Sse
            } else {
                EightbyteClass::Integer
            },
        );
        merge(
            off_err,
            err_sz,
            if scalar_is_sse(err_ty) {
                EightbyteClass::Sse
            } else {
                EightbyteClass::Integer
            },
        );
        let count = if size > 8 { 2u8 } else { 1u8 };
        StructAbiClass::Regs {
            count,
            classes: [
                eb[0].unwrap_or(EightbyteClass::Integer),
                eb[1].unwrap_or(EightbyteClass::Integer),
            ],
        }
    };

    ResLayout {
        ok_ty,
        err_ty,
        off_is_ok,
        off_ok,
        off_err,
        size,
        align,
        abi_class,
    }
}

/// Physical location of one 8-byte argument piece in System V AMD64 calling convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgLoc {
    /// Passed in GP argument register index `0..6` (`RDI, RSI, RDX, RCX, R8, R9`).
    GpReg(u8),
    /// Passed in XMM argument register index `0..8` (`XMM0..XMM7`).
    XmmReg(u8),
    /// Passed on the stack at byte offset `stack_off` above the call return address
    /// (callee sees `[rbp + 16 + stack_off]`; caller writes `[rsp + stack_off]`).
    Stack(usize),
}

/// Passing convention for a single NIR formal parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamPassing {
    /// Single 64-bit-or-smaller scalar passed in one GP/XMM register or 8-byte stack slot.
    Scalar { ty: ScalarType, loc: ArgLoc },
    /// 128-bit integer passed in two GP registers or 16-byte-aligned stack slot.
    Int128 { lo: ArgLoc, hi: ArgLoc },
    /// `ro<T>`, `mut<T>`, or `arena` expanded into two independent `INTEGER` args `(ptr, len)`.
    SlicePair { ptr: ArgLoc, len: ArgLoc },
    /// `own<T>` struct `{ ptr, len }` passed in 2 GP regs or 2 contiguous stack slots.
    OwnPair { ptr: ArgLoc, len: ArgLoc },
    /// `soa_ro<S>` / `soa_mut<S>` expanded into `K` column pointer args + 1 shared `len` arg.
    SoaCols { col_ptrs: Vec<ArgLoc>, len: ArgLoc },
    /// `res<T, E>` passed in 1..2 registers (each covering an 8-byte slice of the struct).
    ResRegs {
        layout: ResLayout,
        locs: Vec<(EightbyteClass, ArgLoc)>,
    },
    /// `res<T, E>` (`> 16 B` or register overflow) passed by value on the stack at `stack_off`.
    ResStack { layout: ResLayout, stack_off: usize },
}

/// Return value convention for a NIR function under System V AMD64 ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReturnPassing {
    Void,
    /// Scalar returned in `RAX`.
    GpScalar(ScalarType),
    /// Float scalar (`f32`/`f64`) returned in `XMM0`.
    SseScalar(ScalarType),
    /// `i128` / `u128` returned in `RAX` (lo) and `RDX` (hi).
    Int128,
    /// `own<T>` returned in `RAX` (ptr) and `RDX` (len).
    OwnPair,
    /// `res<T, E>` (`<= 16 B`) returned in 1..2 registers.
    ResRegs(ResLayout),
    /// `res<T, E>` (`> 16 B`) returned via hidden `sret` pointer passed in `RDI` (and echoed in `RAX`).
    ResSret(ResLayout),
}

/// Complete System V AMD64 ABI signature for a compiled NIR function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnAbi {
    pub has_sret: bool,
    pub params: Vec<ParamPassing>,
    pub ret: ReturnPassing,
    /// Total number of stack-argument bytes required by callers (8-byte multiple; callers align to 16).
    pub stack_arg_bytes: usize,
}

impl FnAbi {
    /// Computes the exact System V AMD64 ABI matching `src/sys/codegen.rs` for `func`.
    pub fn compute(module: &NirModule, func: &NirFunction) -> Result<Self, String> {
        let ret = match &func.ret_type {
            NirType::Void => ReturnPassing::Void,
            NirType::Scalar(s) => match s {
                ScalarType::F32 | ScalarType::F64 => ReturnPassing::SseScalar(*s),
                ScalarType::I128 | ScalarType::U128 => ReturnPassing::Int128,
                _ => ReturnPassing::GpScalar(*s),
            },
            NirType::Own(_) => ReturnPassing::OwnPair,
            NirType::Res(ok, err) => {
                let layout = res_layout(*ok, *err);
                match layout.abi_class {
                    StructAbiClass::Regs { .. } => ReturnPassing::ResRegs(layout),
                    StructAbiClass::Memory => ReturnPassing::ResSret(layout),
                }
            }
            other => {
                return Err(format!(
                    "function `{}` has unsupported JIT return type `{}`",
                    func.name,
                    other.display_name()
                ));
            }
        };

        let has_sret = matches!(ret, ReturnPassing::ResSret(_));
        let mut gp_idx: usize = usize::from(has_sret); // hidden sret consumes RDI (index 0)
        let mut xmm_idx: usize = 0;
        let mut stack_off: usize = 0;

        let alloc_gp = |gp: &mut usize, stk: &mut usize| -> ArgLoc {
            if *gp < SYSV_GP_ARG_REGS {
                let r = *gp as u8;
                *gp += 1;
                ArgLoc::GpReg(r)
            } else {
                let off = *stk;
                *stk += 8;
                ArgLoc::Stack(off)
            }
        };

        let alloc_xmm = |xmm: &mut usize, stk: &mut usize| -> ArgLoc {
            if *xmm < SYSV_XMM_ARG_REGS {
                let r = *xmm as u8;
                *xmm += 1;
                ArgLoc::XmmReg(r)
            } else {
                let off = *stk;
                *stk += 8;
                ArgLoc::Stack(off)
            }
        };

        let mut params = Vec::with_capacity(func.params.len());
        for p in &func.params {
            let passing = match &p.ty {
                NirType::Scalar(s) => match s {
                    ScalarType::F32 | ScalarType::F64 => ParamPassing::Scalar {
                        ty: *s,
                        loc: alloc_xmm(&mut xmm_idx, &mut stack_off),
                    },
                    ScalarType::I128 | ScalarType::U128 => {
                        if gp_idx + 2 <= SYSV_GP_ARG_REGS {
                            let lo = ArgLoc::GpReg(gp_idx as u8);
                            let hi = ArgLoc::GpReg((gp_idx + 1) as u8);
                            gp_idx += 2;
                            ParamPassing::Int128 { lo, hi }
                        } else {
                            // System V AMD64: __int128 on stack is 16-byte aligned.
                            stack_off = align_up(stack_off, 16);
                            let lo = ArgLoc::Stack(stack_off);
                            let hi = ArgLoc::Stack(stack_off + 8);
                            stack_off += 16;
                            ParamPassing::Int128 { lo, hi }
                        }
                    }
                    _ => ParamPassing::Scalar {
                        ty: *s,
                        loc: alloc_gp(&mut gp_idx, &mut stack_off),
                    },
                },
                NirType::RoSlice(_) | NirType::MutSlice(_) | NirType::Arena => {
                    let ptr = alloc_gp(&mut gp_idx, &mut stack_off);
                    let len = alloc_gp(&mut gp_idx, &mut stack_off);
                    ParamPassing::SlicePair { ptr, len }
                }
                NirType::Own(_) => {
                    // C struct `{ T *ptr; size_t len; }`: atomic 2-GP-reg allocation or stack.
                    if gp_idx + 2 <= SYSV_GP_ARG_REGS {
                        let ptr = ArgLoc::GpReg(gp_idx as u8);
                        let len = ArgLoc::GpReg((gp_idx + 1) as u8);
                        gp_idx += 2;
                        ParamPassing::OwnPair { ptr, len }
                    } else {
                        let ptr = ArgLoc::Stack(stack_off);
                        let len = ArgLoc::Stack(stack_off + 8);
                        stack_off += 16;
                        ParamPassing::OwnPair { ptr, len }
                    }
                }
                NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
                    let schema: &NirSchema = module.schema(sname).ok_or_else(|| {
                        format!(
                            "function `{}` references undefined schema `{sname}`",
                            func.name
                        )
                    })?;
                    let mut col_ptrs = Vec::with_capacity(schema.fields.len());
                    for _ in &schema.fields {
                        col_ptrs.push(alloc_gp(&mut gp_idx, &mut stack_off));
                    }
                    let len = alloc_gp(&mut gp_idx, &mut stack_off);
                    ParamPassing::SoaCols { col_ptrs, len }
                }
                NirType::Res(ok, err) => {
                    let layout = res_layout(*ok, *err);
                    match layout.abi_class {
                        StructAbiClass::Memory => {
                            let st_align = layout.align.max(8);
                            stack_off = align_up(stack_off, st_align);
                            let base = stack_off;
                            stack_off += align_up(layout.size, 8);
                            ParamPassing::ResStack {
                                layout,
                                stack_off: base,
                            }
                        }
                        StructAbiClass::Regs { count, classes } => {
                            let slice = &classes[..usize::from(count)];
                            let need_gp = slice
                                .iter()
                                .filter(|&&c| c == EightbyteClass::Integer)
                                .count();
                            let need_xmm =
                                slice.iter().filter(|&&c| c == EightbyteClass::Sse).count();
                            if gp_idx + need_gp <= SYSV_GP_ARG_REGS
                                && xmm_idx + need_xmm <= SYSV_XMM_ARG_REGS
                            {
                                let mut locs = Vec::with_capacity(slice.len());
                                for &c in slice {
                                    let loc = match c {
                                        EightbyteClass::Integer => {
                                            let r = ArgLoc::GpReg(gp_idx as u8);
                                            gp_idx += 1;
                                            r
                                        }
                                        EightbyteClass::Sse => {
                                            let r = ArgLoc::XmmReg(xmm_idx as u8);
                                            xmm_idx += 1;
                                            r
                                        }
                                    };
                                    locs.push((c, loc));
                                }
                                ParamPassing::ResRegs { layout, locs }
                            } else {
                                let st_align = layout.align.max(8);
                                stack_off = align_up(stack_off, st_align);
                                let base = stack_off;
                                stack_off += align_up(layout.size, 8);
                                ParamPassing::ResStack {
                                    layout,
                                    stack_off: base,
                                }
                            }
                        }
                    }
                }
                other => {
                    return Err(format!(
                        "function `{}` has unsupported JIT parameter type `{}`",
                        func.name,
                        other.display_name()
                    ));
                }
            };
            params.push(passing);
        }

        Ok(Self {
            has_sret,
            params,
            ret,
            stack_arg_bytes: stack_off,
        })
    }
}

/// Byte size of an SSA value or local slot in the JIT stack frame.
pub fn frame_slot_size(module: &NirModule, ty: &NirType) -> Result<(usize, usize), String> {
    match ty {
        NirType::Scalar(ScalarType::I128 | ScalarType::U128) => Ok((16, 16)),
        NirType::Scalar(_) => Ok((8, 8)),
        NirType::RoSlice(_) | NirType::MutSlice(_) | NirType::Own(_) => Ok((16, 8)),
        NirType::Arena => Ok((24, 8)),
        NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
            let schema = module
                .schema(sname)
                .ok_or_else(|| format!("undefined schema `{sname}`"))?;
            Ok(((schema.fields.len() + 1) * 8, 8))
        }
        NirType::Res(ok, err) => {
            let layout = res_layout(*ok, *err);
            Ok((align_up(layout.size, 8), layout.align.max(8)))
        }
        NirType::Vec(elem, lanes) => {
            let elem_sz = scalar_size(*elem);
            let total = align_up(elem_sz * usize::from(*lanes), 16);
            Ok((total.max(16), 16))
        }
        NirType::Void => Ok((8, 8)),
        other => Err(format!(
            "unsupported NIR frame value type `{}` in Tier-1 JIT",
            other.display_name()
        )),
    }
}
