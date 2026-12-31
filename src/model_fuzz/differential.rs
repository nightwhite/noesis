//! Multi-Backend Differential Execution Oracle, Pure-Rust `!N2` Reference Interpreter,
//! Real AddressSanitizer / UBSan Harness, and Stage-2 Self-Hosted `noesisc` Parity Checker.
//!
//! Compares execution results across:
//! 1. Static Formal Prover (`verify_sys_module`)
//! 2. Pure-Rust `!N2` Reference Interpreter (`SysRefInterp`) with explicit runtime bounds &
//!    linear-ownership checking (zero silent OOB or use-after-free!)
//! 3. Unoptimized `NIR` -> Tier-1 `JitModule`
//! 4. E-Graph Superoptimized `NIR` (`optimize_nir_module`) -> Tier-1 `JitModule`
//! 5. Tier-2 Direct LLVM 18 IR (`compile_nir_llvm`, `-O3`) via `dlopen`
//! 6. Real AddressSanitizer & UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`) on
//!    BOTH Direct LLVM 18 IR (`sanitize_address`) AND C11 (`emit_native_sources`)
//! 7. Stage-2 Self-Hosted `noesisc` (`crate::selfhost::LoadedNoesisc`)
//!
//! And for `!N1` reflex capsules, proves bit-exact 4-way parity:
//! `NoesisVm` == `NirInterp` (unopt) == `NirInterp` (E-Graph opt) == `JitModule` (unopt & opt)!

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::jit::{JitArg, JitModule, JitValue};
use crate::model_fuzz::generator::{AdversarialMutant, GeneratedN1Program, GeneratedN2Program};
use crate::nir::llvm::driver::detect_llvm_clang;
use crate::nir::{
    compile_nir_llvm, emit_llvm_ir_detailed, lower_n1_module, lower_n2_module, optimize_nir_module,
    CrateType, LlvmBuildOptions, NirInterp, OptConfig, TargetTriple,
};
use crate::parser::parse_noe;
use crate::selfhost::LoadedNoesisc;
use crate::sys::ast::{
    BinAluOp, CmpOp, Function, Operand, ReduceKind, Rhs, ScalarType, SimdBinOp, SimdCmpOp,
    SimdReduceOp, Stmt, SysModule, SysType, UnaryAluOp,
};
use crate::sys::{emit_native_sources, parse_sys_noe, verify_sys_module};
use crate::vm::NoesisVm;

const RTLD_NOW: c_int = 2;
static DIFF_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(not(unix))]
unsafe fn dlopen(_filename: *const c_char, _flags: c_int) -> *mut c_void {
    std::ptr::null_mut()
}

#[cfg(not(unix))]
unsafe fn dlsym(_handle: *mut c_void, _symbol: *const c_char) -> *mut c_void {
    std::ptr::null_mut()
}

#[cfg(not(unix))]
unsafe fn dlclose(_handle: *mut c_void) -> c_int {
    -1
}

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = DIFF_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    if ext.is_empty() {
        std::env::temp_dir().join(format!("noesis_fuzz_{tag}_{pid}_{seq}"))
    } else {
        std::env::temp_dir().join(format!("noesis_fuzz_{tag}_{pid}_{seq}.{ext}"))
    }
}

// ============================================================================
// Typed Differential Argument, Value, and Outcome Model
// ============================================================================

/// Owned concrete argument supplied to every backend during differential testing.
#[derive(Debug, Clone, PartialEq)]
pub enum FuzzArg {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    Usize(usize),
    F32(f32),
    F64(f64),
    Bool(bool),
    RoU8(Vec<u8>),
    RoI32(Vec<i32>),
    RoU32(Vec<u32>),
    RoI64(Vec<i64>),
    RoU64(Vec<u64>),
    RoF32(Vec<f32>),
    RoF64(Vec<f64>),
    MutU8(Vec<u8>),
    MutI32(Vec<i32>),
    MutU32(Vec<u32>),
    MutI64(Vec<i64>),
    MutU64(Vec<u64>),
    MutF32(Vec<f32>),
    MutF64(Vec<f64>),
    /// Linear bump-allocator arena capacity in bytes.
    Arena(usize),
}

/// Owned concrete return value normalized across all execution backends.
#[derive(Debug, Clone, PartialEq)]
pub enum FuzzValue {
    Void,
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    Usize(usize),
    F32(f32),
    F64(f64),
    Bool(bool),
    ResOk(Box<FuzzValue>),
    ResErr(Box<FuzzValue>),
}

impl FuzzValue {
    fn from_jit(val: JitValue) -> Result<Self, String> {
        Ok(match val {
            JitValue::Void => Self::Void,
            JitValue::I8(v) => Self::I8(v),
            JitValue::I16(v) => Self::I16(v),
            JitValue::I32(v) => Self::I32(v),
            JitValue::I64(v) => Self::I64(v),
            JitValue::U8(v) => Self::U8(v),
            JitValue::U16(v) => Self::U16(v),
            JitValue::U32(v) => Self::U32(v),
            JitValue::U64(v) => Self::U64(v),
            JitValue::Usize(v) => Self::Usize(v),
            JitValue::F32(v) => Self::F32(v),
            JitValue::F64(v) => Self::F64(v),
            JitValue::Bool(v) => Self::Bool(v),
            JitValue::ResOk(inner) => Self::ResOk(Box::new(Self::from_jit(*inner)?)),
            JitValue::ResErr(inner) => Self::ResErr(Box::new(Self::from_jit(*inner)?)),
            other => {
                return Err(format!(
                    "unsupported JitValue in differential oracle: {other}"
                ))
            }
        })
    }

    fn equivalent(&self, other: &Self, float_tol: Option<f64>) -> bool {
        match (self, other) {
            (Self::Void, Self::Void) => true,
            (Self::I8(a), Self::I8(b)) => a == b,
            (Self::I16(a), Self::I16(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::U16(a), Self::U16(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::Usize(a), Self::Usize(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => float_eq(f64::from(*a), f64::from(*b), float_tol),
            (Self::F64(a), Self::F64(b)) => float_eq(*a, *b, float_tol),
            (Self::ResOk(a), Self::ResOk(b)) | (Self::ResErr(a), Self::ResErr(b)) => {
                a.equivalent(b, float_tol)
            }
            _ => false,
        }
    }
}

fn float_eq(a: f64, b: f64, tol: Option<f64>) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    match tol {
        None => a.to_bits() == b.to_bits(),
        Some(eps) => (a - b).abs() <= eps * (1.0 + a.abs().max(b.abs())),
    }
}

/// Complete observable execution effect: return value + post-call `mut<T>` slice contents.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecOutcome {
    pub ret: FuzzValue,
    pub mut_outputs: Vec<MutOutput>,
}

/// Snapshot of a `mut<T>` slice after execution.
#[derive(Debug, Clone, PartialEq)]
pub enum MutOutput {
    U8(Vec<u8>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl MutOutput {
    fn equivalent(&self, other: &Self, float_tol: Option<f64>) -> bool {
        match (self, other) {
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(&x, &y)| float_eq(f64::from(x), f64::from(y), float_tol))
            }
            (Self::F64(a), Self::F64(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(&x, &y)| float_eq(x, y, float_tol))
            }
            _ => false,
        }
    }
}

impl ExecOutcome {
    pub fn equivalent(&self, other: &Self, float_tol: Option<f64>) -> bool {
        self.ret.equivalent(&other.ret, float_tol)
            && self.mut_outputs.len() == other.mut_outputs.len()
            && self
                .mut_outputs
                .iter()
                .zip(other.mut_outputs.iter())
                .all(|(a, b)| a.equivalent(b, float_tol))
    }
}

// ============================================================================
// Pure-Rust `!N2` Reference Interpreter (`SysRefInterp`)
// ============================================================================

/// Pure-Rust semantic reference interpreter for `!N2` [`SysModule`] ASTs.
///
/// Performs explicit runtime bounds checks on every `ld`, `st`, `v_load`, `v_store`,
/// `split_mut`, and `arena_alloc`, and explicit runtime tracking of `own<T>` allocations
/// so any prover soundness bug manifests immediately as an interpreter error.
#[derive(Debug, Clone)]
pub struct SysRefInterp {
    pub fuel_limit: u64,
}

impl Default for SysRefInterp {
    fn default() -> Self {
        Self {
            fuel_limit: 500_000,
        }
    }
}

#[derive(Debug, Clone)]
enum RefScalar {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    Usize(usize),
    F32(f32),
    F64(f64),
    Bool(bool),
}

impl RefScalar {
    fn zero(ty: ScalarType) -> Result<Self, String> {
        Ok(match ty {
            ScalarType::I8 => Self::I8(0),
            ScalarType::I16 => Self::I16(0),
            ScalarType::I32 => Self::I32(0),
            ScalarType::I64 => Self::I64(0),
            ScalarType::U8 => Self::U8(0),
            ScalarType::U16 => Self::U16(0),
            ScalarType::U32 => Self::U32(0),
            ScalarType::U64 => Self::U64(0),
            ScalarType::Usize => Self::Usize(0),
            ScalarType::F32 => Self::F32(0.0),
            ScalarType::F64 => Self::F64(0.0),
            ScalarType::Bool => Self::Bool(false),
            other => {
                return Err(format!(
                    "unsupported scalar type `{}` in SysRefInterp",
                    other.name()
                ))
            }
        })
    }

    fn from_operand_lit(op: &Operand, ty: ScalarType) -> Result<Self, String> {
        match op {
            Operand::IntLit(v) => Ok(match ty {
                ScalarType::I8 => Self::I8(*v as i8),
                ScalarType::I16 => Self::I16(*v as i16),
                ScalarType::I32 => Self::I32(*v as i32),
                ScalarType::I64 => Self::I64(*v as i64),
                ScalarType::U8 => Self::U8(*v as u8),
                ScalarType::U16 => Self::U16(*v as u16),
                ScalarType::U32 => Self::U32(*v as u32),
                ScalarType::U64 => Self::U64(*v as u64),
                ScalarType::Usize => Self::Usize(*v as usize),
                ScalarType::F32 => Self::F32(*v as f32),
                ScalarType::F64 => Self::F64(*v as f64),
                ScalarType::Bool => Self::Bool(*v != 0),
                other => return Err(format!("unsupported int lit type `{}`", other.name())),
            }),
            Operand::UIntLit(v) => Ok(match ty {
                ScalarType::U64 => Self::U64(*v as u64),
                ScalarType::Usize => Self::Usize(*v as usize),
                ScalarType::U32 => Self::U32(*v as u32),
                ScalarType::U16 => Self::U16(*v as u16),
                ScalarType::U8 => Self::U8(*v as u8),
                ScalarType::I64 => Self::I64(*v as i64),
                other => return Err(format!("unsupported uint lit type `{}`", other.name())),
            }),
            Operand::FloatLit(v) => Ok(match ty {
                ScalarType::F32 => Self::F32(*v as f32),
                ScalarType::F64 => Self::F64(*v),
                other => return Err(format!("float lit for non-float type `{}`", other.name())),
            }),
            Operand::BoolLit(b) => Ok(Self::Bool(*b)),
            Operand::Reg(_) => Err("expected literal operand".to_string()),
        }
    }

    fn ty(&self) -> ScalarType {
        match self {
            Self::I8(_) => ScalarType::I8,
            Self::I16(_) => ScalarType::I16,
            Self::I32(_) => ScalarType::I32,
            Self::I64(_) => ScalarType::I64,
            Self::U8(_) => ScalarType::U8,
            Self::U16(_) => ScalarType::U16,
            Self::U32(_) => ScalarType::U32,
            Self::U64(_) => ScalarType::U64,
            Self::Usize(_) => ScalarType::Usize,
            Self::F32(_) => ScalarType::F32,
            Self::F64(_) => ScalarType::F64,
            Self::Bool(_) => ScalarType::Bool,
        }
    }

    fn as_usize(&self) -> Result<usize, String> {
        match *self {
            Self::Usize(v) => Ok(v),
            _ => Err(format!("expected usize, got `{self:?}`")),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match *self {
            Self::Bool(b) => Ok(b),
            _ => Err(format!("expected bool, got `{self:?}`")),
        }
    }

    fn into_fuzz(self) -> FuzzValue {
        match self {
            Self::I8(v) => FuzzValue::I8(v),
            Self::I16(v) => FuzzValue::I16(v),
            Self::I32(v) => FuzzValue::I32(v),
            Self::I64(v) => FuzzValue::I64(v),
            Self::U8(v) => FuzzValue::U8(v),
            Self::U16(v) => FuzzValue::U16(v),
            Self::U32(v) => FuzzValue::U32(v),
            Self::U64(v) => FuzzValue::U64(v),
            Self::Usize(v) => FuzzValue::Usize(v),
            Self::F32(v) => FuzzValue::F32(v),
            Self::F64(v) => FuzzValue::F64(v),
            Self::Bool(v) => FuzzValue::Bool(v),
        }
    }
}

#[derive(Debug, Clone)]
struct SliceRef {
    buf_id: usize,
    offset: usize,
    len: usize,
    elem_ty: ScalarType,
    mutable: bool,
    owner_buf: Option<usize>,
}

#[derive(Debug, Clone)]
enum RefVal {
    Scalar(RefScalar),
    Vec(ScalarType, Vec<RefScalar>),
    Slice(SliceRef),
    Arena {
        cap_bytes: usize,
        cursor_bytes: usize,
    },
    Own {
        buf_id: usize,
        len: usize,
        elem_ty: ScalarType,
    },
    Res {
        is_ok: bool,
        ok: RefScalar,
        err: RefScalar,
    },
    Void,
}

impl RefVal {
    fn into_fuzz(self) -> Result<FuzzValue, String> {
        Ok(match self {
            Self::Void => FuzzValue::Void,
            Self::Scalar(s) => s.into_fuzz(),
            Self::Res { is_ok, ok, err } => {
                if is_ok {
                    FuzzValue::ResOk(Box::new(ok.into_fuzz()))
                } else {
                    FuzzValue::ResErr(Box::new(err.into_fuzz()))
                }
            }
            other => return Err(format!("non-returnable RefVal: {other:?}")),
        })
    }
}

#[derive(Debug, Clone)]
struct MemBuf {
    elem_ty: ScalarType,
    elems: Vec<RefScalar>,
    freed: bool,
    is_owned: bool,
}

enum Flow {
    Next,
    Break,
    Continue,
    Return(RefVal),
}

struct InterpHeap {
    bufs: Vec<MemBuf>,
    steps: u64,
    fuel_limit: u64,
}

impl InterpHeap {
    fn burn(&mut self) -> Result<(), String> {
        self.steps += 1;
        if self.steps > self.fuel_limit {
            Err(format!(
                "SysRefInterp fuel limit {} exceeded",
                self.fuel_limit
            ))
        } else {
            Ok(())
        }
    }

    fn alloc_buf(&mut self, elem_ty: ScalarType, elems: Vec<RefScalar>, is_owned: bool) -> usize {
        let id = self.bufs.len();
        self.bufs.push(MemBuf {
            elem_ty,
            elems,
            freed: false,
            is_owned,
        });
        id
    }

    fn load(&self, s: &SliceRef, idx: usize) -> Result<RefScalar, String> {
        if let Some(oid) = s.owner_buf {
            if self.bufs[oid].freed {
                return Err("SOUNDNESS BUG: use-after-free on owned buffer!".to_string());
            }
        }
        if idx >= s.len {
            return Err(format!(
                "SOUNDNESS BUG: out-of-bounds slice load idx={idx} >= len={}",
                s.len
            ));
        }
        let buf = &self.bufs[s.buf_id];
        if buf.freed {
            return Err("SOUNDNESS BUG: load from freed buffer!".to_string());
        }
        if buf.elem_ty != s.elem_ty {
            return Err(format!(
                "SOUNDNESS BUG: slice load type mismatch {:?} vs {:?}",
                s.elem_ty, buf.elem_ty
            ));
        }
        let abs = s.offset + idx;
        buf.elems.get(abs).cloned().ok_or_else(|| {
            format!(
                "SOUNDNESS BUG: backing buffer OOB {abs} >= {}",
                buf.elems.len()
            )
        })
    }

    fn store(&mut self, s: &SliceRef, idx: usize, val: RefScalar) -> Result<(), String> {
        if !s.mutable {
            return Err("SOUNDNESS BUG: write to read-only slice!".to_string());
        }
        if let Some(oid) = s.owner_buf {
            if self.bufs[oid].freed {
                return Err("SOUNDNESS BUG: write-after-free on owned buffer!".to_string());
            }
        }
        if idx >= s.len {
            return Err(format!(
                "SOUNDNESS BUG: out-of-bounds slice store idx={idx} >= len={}",
                s.len
            ));
        }
        let buf = &mut self.bufs[s.buf_id];
        if buf.freed {
            return Err("SOUNDNESS BUG: store to freed buffer!".to_string());
        }
        if buf.elem_ty != s.elem_ty {
            return Err(format!(
                "SOUNDNESS BUG: slice store type mismatch {:?} vs {:?}",
                s.elem_ty, buf.elem_ty
            ));
        }
        let abs = s.offset + idx;
        if abs >= buf.elems.len() {
            return Err(format!(
                "SOUNDNESS BUG: backing buffer store OOB {abs} >= {}",
                buf.elems.len()
            ));
        }
        buf.elems[abs] = val;
        Ok(())
    }
}

impl SysRefInterp {
    /// Executes `fn_name` inside `module` with `args`, returning return value and mutated slices.
    pub fn eval(
        &self,
        module: &SysModule,
        fn_name: &str,
        args: &[FuzzArg],
    ) -> Result<ExecOutcome, String> {
        let func = module
            .functions
            .iter()
            .find(|f| f.name == fn_name)
            .ok_or_else(|| format!("function `{fn_name}` not found"))?;
        if func.params.len() != args.len() {
            return Err(format!(
                "function `{fn_name}` expects {} args, got {}",
                func.params.len(),
                args.len()
            ));
        }

        let mut heap = InterpHeap {
            bufs: Vec::new(),
            steps: 0,
            fuel_limit: self.fuel_limit,
        };
        let mut call_args = Vec::with_capacity(args.len());
        let mut mut_track: Vec<(usize, ScalarType)> = Vec::new();

        for arg in args {
            let rv = match arg {
                FuzzArg::I8(v) => RefVal::Scalar(RefScalar::I8(*v)),
                FuzzArg::I16(v) => RefVal::Scalar(RefScalar::I16(*v)),
                FuzzArg::I32(v) => RefVal::Scalar(RefScalar::I32(*v)),
                FuzzArg::I64(v) => RefVal::Scalar(RefScalar::I64(*v)),
                FuzzArg::U8(v) => RefVal::Scalar(RefScalar::U8(*v)),
                FuzzArg::U16(v) => RefVal::Scalar(RefScalar::U16(*v)),
                FuzzArg::U32(v) => RefVal::Scalar(RefScalar::U32(*v)),
                FuzzArg::U64(v) => RefVal::Scalar(RefScalar::U64(*v)),
                FuzzArg::Usize(v) => RefVal::Scalar(RefScalar::Usize(*v)),
                FuzzArg::F32(v) => RefVal::Scalar(RefScalar::F32(*v)),
                FuzzArg::F64(v) => RefVal::Scalar(RefScalar::F64(*v)),
                FuzzArg::Bool(v) => RefVal::Scalar(RefScalar::Bool(*v)),
                FuzzArg::RoU8(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::U8,
                        v.iter().map(|&x| RefScalar::U8(x)).collect(),
                        false,
                    );
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::U8,
                        mutable: false,
                        owner_buf: None,
                    })
                }
                FuzzArg::RoI32(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::I32,
                        v.iter().map(|&x| RefScalar::I32(x)).collect(),
                        false,
                    );
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::I32,
                        mutable: false,
                        owner_buf: None,
                    })
                }
                FuzzArg::RoU32(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::U32,
                        v.iter().map(|&x| RefScalar::U32(x)).collect(),
                        false,
                    );
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::U32,
                        mutable: false,
                        owner_buf: None,
                    })
                }
                FuzzArg::RoI64(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::I64,
                        v.iter().map(|&x| RefScalar::I64(x)).collect(),
                        false,
                    );
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::I64,
                        mutable: false,
                        owner_buf: None,
                    })
                }
                FuzzArg::RoU64(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::U64,
                        v.iter().map(|&x| RefScalar::U64(x)).collect(),
                        false,
                    );
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::U64,
                        mutable: false,
                        owner_buf: None,
                    })
                }
                FuzzArg::RoF32(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::F32,
                        v.iter().map(|&x| RefScalar::F32(x)).collect(),
                        false,
                    );
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::F32,
                        mutable: false,
                        owner_buf: None,
                    })
                }
                FuzzArg::RoF64(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::F64,
                        v.iter().map(|&x| RefScalar::F64(x)).collect(),
                        false,
                    );
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::F64,
                        mutable: false,
                        owner_buf: None,
                    })
                }
                FuzzArg::MutU8(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::U8,
                        v.iter().map(|&x| RefScalar::U8(x)).collect(),
                        false,
                    );
                    mut_track.push((id, ScalarType::U8));
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::U8,
                        mutable: true,
                        owner_buf: None,
                    })
                }
                FuzzArg::MutI32(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::I32,
                        v.iter().map(|&x| RefScalar::I32(x)).collect(),
                        false,
                    );
                    mut_track.push((id, ScalarType::I32));
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::I32,
                        mutable: true,
                        owner_buf: None,
                    })
                }
                FuzzArg::MutU32(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::U32,
                        v.iter().map(|&x| RefScalar::U32(x)).collect(),
                        false,
                    );
                    mut_track.push((id, ScalarType::U32));
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::U32,
                        mutable: true,
                        owner_buf: None,
                    })
                }
                FuzzArg::MutI64(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::I64,
                        v.iter().map(|&x| RefScalar::I64(x)).collect(),
                        false,
                    );
                    mut_track.push((id, ScalarType::I64));
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::I64,
                        mutable: true,
                        owner_buf: None,
                    })
                }
                FuzzArg::MutU64(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::U64,
                        v.iter().map(|&x| RefScalar::U64(x)).collect(),
                        false,
                    );
                    mut_track.push((id, ScalarType::U64));
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::U64,
                        mutable: true,
                        owner_buf: None,
                    })
                }
                FuzzArg::MutF32(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::F32,
                        v.iter().map(|&x| RefScalar::F32(x)).collect(),
                        false,
                    );
                    mut_track.push((id, ScalarType::F32));
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::F32,
                        mutable: true,
                        owner_buf: None,
                    })
                }
                FuzzArg::MutF64(v) => {
                    let id = heap.alloc_buf(
                        ScalarType::F64,
                        v.iter().map(|&x| RefScalar::F64(x)).collect(),
                        false,
                    );
                    mut_track.push((id, ScalarType::F64));
                    RefVal::Slice(SliceRef {
                        buf_id: id,
                        offset: 0,
                        len: v.len(),
                        elem_ty: ScalarType::F64,
                        mutable: true,
                        owner_buf: None,
                    })
                }
                FuzzArg::Arena(cap) => RefVal::Arena {
                    cap_bytes: *cap,
                    cursor_bytes: 0,
                },
            };
            call_args.push(rv);
        }

        let ret_val = self.eval_fn(module, func, call_args, &mut heap)?;

        // Verify zero linear own<T> memory leaks!
        for (i, b) in heap.bufs.iter().enumerate() {
            if b.is_owned && !b.freed {
                return Err(format!("SOUNDNESS BUG: linear own<T> buffer #{i} leaked!"));
            }
        }

        let mut mut_outputs = Vec::with_capacity(mut_track.len());
        for (buf_id, ty) in mut_track {
            let elems = &heap.bufs[buf_id].elems;
            let snap = match ty {
                ScalarType::U8 => MutOutput::U8(
                    elems
                        .iter()
                        .map(|e| match *e {
                            RefScalar::U8(x) => x,
                            _ => 0,
                        })
                        .collect(),
                ),
                ScalarType::I32 => MutOutput::I32(
                    elems
                        .iter()
                        .map(|e| match *e {
                            RefScalar::I32(x) => x,
                            _ => 0,
                        })
                        .collect(),
                ),
                ScalarType::U32 => MutOutput::U32(
                    elems
                        .iter()
                        .map(|e| match *e {
                            RefScalar::U32(x) => x,
                            _ => 0,
                        })
                        .collect(),
                ),
                ScalarType::I64 => MutOutput::I64(
                    elems
                        .iter()
                        .map(|e| match *e {
                            RefScalar::I64(x) => x,
                            _ => 0,
                        })
                        .collect(),
                ),
                ScalarType::U64 => MutOutput::U64(
                    elems
                        .iter()
                        .map(|e| match *e {
                            RefScalar::U64(x) => x,
                            _ => 0,
                        })
                        .collect(),
                ),
                ScalarType::F32 => MutOutput::F32(
                    elems
                        .iter()
                        .map(|e| match *e {
                            RefScalar::F32(x) => x,
                            _ => 0.0,
                        })
                        .collect(),
                ),
                ScalarType::F64 => MutOutput::F64(
                    elems
                        .iter()
                        .map(|e| match *e {
                            RefScalar::F64(x) => x,
                            _ => 0.0,
                        })
                        .collect(),
                ),
                other => return Err(format!("unsupported mut output type `{}`", other.name())),
            };
            mut_outputs.push(snap);
        }

        Ok(ExecOutcome {
            ret: ret_val.into_fuzz()?,
            mut_outputs,
        })
    }

    fn eval_fn(
        &self,
        module: &SysModule,
        func: &Function,
        args: Vec<RefVal>,
        heap: &mut InterpHeap,
    ) -> Result<RefVal, String> {
        let mut env: HashMap<u32, RefVal> = HashMap::new();
        for (p, v) in func.params.iter().zip(args) {
            env.insert(p.reg, v);
        }
        match self.eval_block(module, func, &func.body, &mut env, heap)? {
            Flow::Return(v) => Ok(v),
            Flow::Next => Ok(zero_return_val(&func.ret_type)?),
            Flow::Break | Flow::Continue => Err("loop control outside loop".to_string()),
        }
    }

    fn eval_block(
        &self,
        module: &SysModule,
        func: &Function,
        stmts: &[Stmt],
        env: &mut HashMap<u32, RefVal>,
        heap: &mut InterpHeap,
    ) -> Result<Flow, String> {
        for stmt in stmts {
            heap.burn()?;
            match stmt {
                Stmt::Requires(_) | Stmt::Ensures(_) | Stmt::Prefetch { .. } => {}
                Stmt::GuardLe { lhs, rhs } => {
                    let a = eval_scalar_op(lhs, ScalarType::Usize, env)?.as_usize()?;
                    let b = eval_scalar_op(rhs, ScalarType::Usize, env)?.as_usize()?;
                    if a > b {
                        return Ok(Flow::Return(zero_return_val(&func.ret_type)?));
                    }
                }
                Stmt::GuardPow2 { op } => {
                    let v = eval_scalar_op(op, ScalarType::Usize, env)?.as_usize()?;
                    if v == 0 || (v & (v - 1)) != 0 {
                        return Ok(Flow::Return(zero_return_val(&func.ret_type)?));
                    }
                }
                Stmt::ArenaAlloc {
                    dst_reg,
                    elem_ty,
                    arena_reg,
                    count,
                    align,
                } => {
                    let cnt = eval_scalar_op(count, ScalarType::Usize, env)?.as_usize()?;
                    let elem_sz = elem_ty
                        .byte_size()
                        .map(usize::from)
                        .unwrap_or(std::mem::size_of::<usize>());
                    let eff_align = usize::from(align.unwrap_or(64));
                    let Some(bytes) = cnt.checked_mul(elem_sz) else {
                        return Ok(Flow::Return(zero_return_val(&func.ret_type)?));
                    };
                    let (cap, cur) = match env.get(arena_reg) {
                        Some(RefVal::Arena {
                            cap_bytes,
                            cursor_bytes,
                        }) => (*cap_bytes, *cursor_bytes),
                        _ => return Err(format!("arena_alloc on non-arena %{arena_reg}")),
                    };
                    let rem = cur % eff_align;
                    let pad = if rem == 0 { 0 } else { eff_align - rem };
                    let Some(aligned_off) = cur.checked_add(pad) else {
                        return Ok(Flow::Return(zero_return_val(&func.ret_type)?));
                    };
                    let Some(end_off) = aligned_off.checked_add(bytes) else {
                        return Ok(Flow::Return(zero_return_val(&func.ret_type)?));
                    };
                    if end_off > cap {
                        return Ok(Flow::Return(zero_return_val(&func.ret_type)?));
                    }
                    env.insert(
                        *arena_reg,
                        RefVal::Arena {
                            cap_bytes: cap,
                            cursor_bytes: end_off,
                        },
                    );
                    let zero_elem = RefScalar::zero(*elem_ty)?;
                    let buf_id = heap.alloc_buf(*elem_ty, vec![zero_elem; cnt], false);
                    env.insert(
                        *dst_reg,
                        RefVal::Slice(SliceRef {
                            buf_id,
                            offset: 0,
                            len: cnt,
                            elem_ty: *elem_ty,
                            mutable: true,
                            owner_buf: None,
                        }),
                    );
                }
                Stmt::OwnAlloc {
                    dst_reg,
                    elem_ty,
                    count,
                    ..
                } => {
                    let cnt = eval_scalar_op(count, ScalarType::Usize, env)?.as_usize()?;
                    let zero_elem = RefScalar::zero(*elem_ty)?;
                    let buf_id = heap.alloc_buf(*elem_ty, vec![zero_elem; cnt], true);
                    env.insert(
                        *dst_reg,
                        RefVal::Own {
                            buf_id,
                            len: cnt,
                            elem_ty: *elem_ty,
                        },
                    );
                }
                Stmt::OwnRo {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                } => {
                    let (buf_id, len, own_ty) = match env.get(owner_reg) {
                        Some(RefVal::Own {
                            buf_id,
                            len,
                            elem_ty,
                        }) => (*buf_id, *len, *elem_ty),
                        _ => return Err(format!("own_ro on non-own %{owner_reg}")),
                    };
                    if own_ty != *elem_ty {
                        return Err(format!(
                            "SOUNDNESS BUG: own_ro type mismatch {:?} vs {:?}",
                            elem_ty, own_ty
                        ));
                    }
                    env.insert(
                        *dst_reg,
                        RefVal::Slice(SliceRef {
                            buf_id,
                            offset: 0,
                            len,
                            elem_ty: *elem_ty,
                            mutable: false,
                            owner_buf: Some(buf_id),
                        }),
                    );
                }
                Stmt::OwnMut {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                } => {
                    let (buf_id, len, own_ty) = match env.get(owner_reg) {
                        Some(RefVal::Own {
                            buf_id,
                            len,
                            elem_ty,
                        }) => (*buf_id, *len, *elem_ty),
                        _ => return Err(format!("own_mut on non-own %{owner_reg}")),
                    };
                    if own_ty != *elem_ty {
                        return Err(format!(
                            "SOUNDNESS BUG: own_mut type mismatch {:?} vs {:?}",
                            elem_ty, own_ty
                        ));
                    }
                    env.insert(
                        *dst_reg,
                        RefVal::Slice(SliceRef {
                            buf_id,
                            offset: 0,
                            len,
                            elem_ty: *elem_ty,
                            mutable: true,
                            owner_buf: Some(buf_id),
                        }),
                    );
                }
                Stmt::OwnMove {
                    dst_reg, src_reg, ..
                } => {
                    let val = env
                        .remove(src_reg)
                        .ok_or_else(|| format!("own_move from missing/moved %{src_reg}"))?;
                    env.insert(*dst_reg, val);
                }
                Stmt::OwnFree { owner_reg } => {
                    let val = env
                        .remove(owner_reg)
                        .ok_or_else(|| format!("own_free on missing/moved %{owner_reg}"))?;
                    let RefVal::Own { buf_id, .. } = val else {
                        return Err(format!("own_free on non-own %{owner_reg}"));
                    };
                    if heap.bufs[buf_id].freed {
                        return Err("SOUNDNESS BUG: double-free of own<T>!".to_string());
                    }
                    heap.bufs[buf_id].freed = true;
                }
                Stmt::SplitMut {
                    src_reg,
                    mid,
                    left_reg,
                    right_reg,
                } => {
                    let m = eval_scalar_op(mid, ScalarType::Usize, env)?.as_usize()?;
                    let src = match env.remove(src_reg) {
                        Some(RefVal::Slice(s)) if s.mutable => s,
                        _ => return Err(format!("split_mut on non-mut slice %{src_reg}")),
                    };
                    if m > src.len {
                        return Err(format!(
                            "SOUNDNESS BUG: split_mut mid={m} > len={}",
                            src.len
                        ));
                    }
                    let left = SliceRef {
                        buf_id: src.buf_id,
                        offset: src.offset,
                        len: m,
                        elem_ty: src.elem_ty,
                        mutable: true,
                        owner_buf: src.owner_buf,
                    };
                    let right = SliceRef {
                        buf_id: src.buf_id,
                        offset: src.offset + m,
                        len: src.len - m,
                        elem_ty: src.elem_ty,
                        mutable: true,
                        owner_buf: src.owner_buf,
                    };
                    env.insert(*left_reg, RefVal::Slice(left));
                    env.insert(*right_reg, RefVal::Slice(right));
                }
                Stmt::TryRet {
                    dst_reg, res_reg, ..
                } => {
                    let (is_ok, ok, err) = match env.get(res_reg) {
                        Some(RefVal::Res { is_ok, ok, err }) => (*is_ok, ok.clone(), err.clone()),
                        _ => return Err(format!("try_ret on non-res %{res_reg}")),
                    };
                    if !is_ok {
                        let SysType::Res(ret_ok_ty, _) = func.ret_type else {
                            return Err("try_ret in non-res function".to_string());
                        };
                        return Ok(Flow::Return(RefVal::Res {
                            is_ok: false,
                            ok: RefScalar::zero(ret_ok_ty)?,
                            err,
                        }));
                    }
                    env.insert(*dst_reg, RefVal::Scalar(ok));
                }
                Stmt::CallVoid { callee, args } => {
                    let callee_fn = module
                        .functions
                        .iter()
                        .find(|f| f.name == *callee)
                        .ok_or_else(|| format!("callee `{callee}` not found"))?;
                    let vals = eval_call_args(callee_fn, args, env)?;
                    let _ = self.eval_fn(module, callee_fn, vals, heap)?;
                }
                Stmt::Var { reg, ty, init } => {
                    let val = eval_typed_operand(init, ty, env)?;
                    env.insert(*reg, val);
                }
                Stmt::Set { reg, value } => {
                    let cur_ty = match env.get(reg) {
                        Some(RefVal::Scalar(s)) => SysType::Scalar(s.ty()),
                        Some(RefVal::Vec(t, v)) => SysType::Vec(*t, v.len() as u16),
                        Some(RefVal::Res { ok, err, .. }) => SysType::Res(ok.ty(), err.ty()),
                        _ => return Err(format!("set on unknown var %{reg}")),
                    };
                    let val = eval_typed_operand(value, &cur_ty, env)?;
                    env.insert(*reg, val);
                }
                Stmt::Store {
                    slice_reg,
                    index,
                    value,
                } => {
                    let s = match env.get(slice_reg) {
                        Some(RefVal::Slice(s)) => s.clone(),
                        _ => return Err(format!("st on non-slice %{slice_reg}")),
                    };
                    let idx = eval_scalar_op(index, ScalarType::Usize, env)?.as_usize()?;
                    let val = eval_scalar_op(value, s.elem_ty, env)?;
                    heap.store(&s, idx, val)?;
                }
                Stmt::VStore {
                    slice_reg,
                    index,
                    value,
                } => {
                    let s = match env.get(slice_reg) {
                        Some(RefVal::Slice(s)) => s.clone(),
                        _ => return Err(format!("v_store on non-slice %{slice_reg}")),
                    };
                    let idx = eval_scalar_op(index, ScalarType::Usize, env)?.as_usize()?;
                    let Operand::Reg(vr) = value else {
                        return Err("v_store requires vector register".to_string());
                    };
                    let lanes = match env.get(vr) {
                        Some(RefVal::Vec(_, ls)) => ls.clone(),
                        _ => return Err(format!("v_store non-vec %{vr}")),
                    };
                    for (lane_i, elem) in lanes.into_iter().enumerate() {
                        heap.store(&s, idx + lane_i, elem)?;
                    }
                }
                Stmt::Let { reg, ty, rhs } => {
                    let val = match rhs {
                        Rhs::Const(op) => eval_typed_operand(op, ty, env)?,
                        Rhs::Len(r) => {
                            let len = match env.get(r) {
                                Some(RefVal::Slice(s)) => s.len,
                                Some(RefVal::Own { len, .. }) => *len,
                                _ => return Err(format!("len on non-slice %{r}")),
                            };
                            RefVal::Scalar(RefScalar::Usize(len))
                        }
                        Rhs::MulChecked(a, b) => {
                            let av = eval_scalar_op(a, ScalarType::Usize, env)?.as_usize()?;
                            let bv = eval_scalar_op(b, ScalarType::Usize, env)?.as_usize()?;
                            match av.checked_mul(bv) {
                                Some(p) => RefVal::Scalar(RefScalar::Usize(p)),
                                None => {
                                    return Ok(Flow::Return(zero_return_val(&func.ret_type)?));
                                }
                            }
                        }
                        Rhs::BinOp(op, lhs, rhs_op) => {
                            let SysType::Scalar(st) = *ty else {
                                return Err("BinOp non-scalar dst".to_string());
                            };
                            let a = eval_scalar_op(lhs, st, env)?;
                            let b = eval_scalar_op(rhs_op, st, env)?;
                            RefVal::Scalar(eval_bin_alu(*op, a, b)?)
                        }
                        Rhs::Fma(a, b, c) => {
                            let SysType::Scalar(st) = *ty else {
                                return Err("Fma non-scalar dst".to_string());
                            };
                            let av = eval_scalar_op(a, st, env)?;
                            let bv = eval_scalar_op(b, st, env)?;
                            let cv = eval_scalar_op(c, st, env)?;
                            RefVal::Scalar(match (av, bv, cv) {
                                (RefScalar::F32(x), RefScalar::F32(y), RefScalar::F32(z)) => {
                                    RefScalar::F32(x.mul_add(y, z))
                                }
                                (RefScalar::F64(x), RefScalar::F64(y), RefScalar::F64(z)) => {
                                    RefScalar::F64(x.mul_add(y, z))
                                }
                                _ => return Err("Fma expects f32 or f64".to_string()),
                            })
                        }
                        Rhs::Clamp(x, lo, hi) => {
                            let SysType::Scalar(st) = *ty else {
                                return Err("Clamp non-scalar dst".to_string());
                            };
                            let xv = eval_scalar_op(x, st, env)?;
                            let lov = eval_scalar_op(lo, st, env)?;
                            let hiv = eval_scalar_op(hi, st, env)?;
                            let hi_clamped = eval_bin_alu(BinAluOp::Min, xv, hiv)?;
                            RefVal::Scalar(eval_bin_alu(BinAluOp::Max, hi_clamped, lov)?)
                        }
                        Rhs::UnaryOp(op, src) => {
                            let SysType::Scalar(st) = *ty else {
                                return Err("UnaryOp non-scalar dst".to_string());
                            };
                            let v = eval_scalar_op(src, st, env)?;
                            RefVal::Scalar(eval_unary_alu(*op, v)?)
                        }
                        Rhs::Cmp(op, lhs, rhs_op) => {
                            let op_ty = infer_cmp_scalar_ty(lhs, rhs_op, env)?;
                            let a = eval_scalar_op(lhs, op_ty, env)?;
                            let b = eval_scalar_op(rhs_op, op_ty, env)?;
                            RefVal::Scalar(RefScalar::Bool(eval_cmp_op(*op, a, b)?))
                        }
                        Rhs::Select(cond, t, f) => {
                            let c = eval_scalar_op(cond, ScalarType::Bool, env)?.as_bool()?;
                            if c {
                                eval_typed_operand(t, ty, env)?
                            } else {
                                eval_typed_operand(f, ty, env)?
                            }
                        }
                        Rhs::Cast(dst_st, src) => {
                            let src_val = match src {
                                Operand::Reg(r) => match env.get(r) {
                                    Some(RefVal::Scalar(s)) => s.clone(),
                                    _ => return Err(format!("cast non-scalar %{r}")),
                                },
                                lit => RefScalar::from_operand_lit(lit, *dst_st)?,
                            };
                            RefVal::Scalar(eval_cast_scalar(src_val, *dst_st)?)
                        }
                        Rhs::Load { slice_reg, index } => {
                            let s = match env.get(slice_reg) {
                                Some(RefVal::Slice(s)) => s,
                                _ => return Err(format!("ld on non-slice %{slice_reg}")),
                            };
                            let idx = eval_scalar_op(index, ScalarType::Usize, env)?.as_usize()?;
                            RefVal::Scalar(heap.load(s, idx)?)
                        }
                        Rhs::VSplat {
                            elem_ty,
                            lanes,
                            value,
                        } => {
                            let s = eval_scalar_op(value, *elem_ty, env)?;
                            RefVal::Vec(*elem_ty, vec![s; usize::from(*lanes)])
                        }
                        Rhs::VLoad { slice_reg, index } => {
                            let SysType::Vec(elem_ty, lanes) = *ty else {
                                return Err("v_load non-vec dst".to_string());
                            };
                            let s = match env.get(slice_reg) {
                                Some(RefVal::Slice(s)) => s,
                                _ => return Err(format!("v_load on non-slice %{slice_reg}")),
                            };
                            let idx = eval_scalar_op(index, ScalarType::Usize, env)?.as_usize()?;
                            let mut elems = Vec::with_capacity(usize::from(lanes));
                            for lane_i in 0..usize::from(lanes) {
                                elems.push(heap.load(s, idx + lane_i)?);
                            }
                            RefVal::Vec(elem_ty, elems)
                        }
                        Rhs::VBinOp(op, a, b) => {
                            let (et, va) = get_vec_operand(a, env)?;
                            let (_, vb) = get_vec_operand(b, env)?;
                            let alu = match op {
                                SimdBinOp::Add => BinAluOp::Add,
                                SimdBinOp::Sub => BinAluOp::Sub,
                                SimdBinOp::Mul => BinAluOp::Mul,
                                SimdBinOp::Div => BinAluOp::Div,
                                SimdBinOp::Min => BinAluOp::Min,
                                SimdBinOp::Max => BinAluOp::Max,
                                SimdBinOp::And => BinAluOp::And,
                                SimdBinOp::Or => BinAluOp::Or,
                                SimdBinOp::Xor => BinAluOp::Xor,
                            };
                            let mut out = Vec::with_capacity(va.len());
                            for (x, y) in va.into_iter().zip(vb) {
                                out.push(eval_bin_alu(alu, x, y)?);
                            }
                            RefVal::Vec(et, out)
                        }
                        Rhs::VFma(a, b, c) => {
                            let (et, va) = get_vec_operand(a, env)?;
                            let (_, vb) = get_vec_operand(b, env)?;
                            let (_, vc) = get_vec_operand(c, env)?;
                            let mut out = Vec::with_capacity(va.len());
                            for ((x, y), z) in va.into_iter().zip(vb).zip(vc) {
                                let v = match (x, y, z) {
                                    (
                                        RefScalar::F32(fx),
                                        RefScalar::F32(fy),
                                        RefScalar::F32(fz),
                                    ) => RefScalar::F32(fx.mul_add(fy, fz)),
                                    (
                                        RefScalar::F64(fx),
                                        RefScalar::F64(fy),
                                        RefScalar::F64(fz),
                                    ) => RefScalar::F64(fx.mul_add(fy, fz)),
                                    _ => return Err("v_fma expects f32 or f64 vec".to_string()),
                                };
                                out.push(v);
                            }
                            RefVal::Vec(et, out)
                        }
                        Rhs::VCmp(op, a, b) => {
                            let SysType::Vec(mask_ty, _) = *ty else {
                                return Err("v_cmp non-vec dst".to_string());
                            };
                            let (_, va) = get_vec_operand(a, env)?;
                            let (_, vb) = get_vec_operand(b, env)?;
                            let cmp = match op {
                                SimdCmpOp::Lt => CmpOp::Lt,
                                SimdCmpOp::Le => CmpOp::Le,
                                SimdCmpOp::Eq => CmpOp::Eq,
                                SimdCmpOp::Gt => CmpOp::Gt,
                            };
                            let mut out = Vec::with_capacity(va.len());
                            for (x, y) in va.into_iter().zip(vb) {
                                let cond = eval_cmp_op(cmp, x, y)?;
                                let lane = match mask_ty {
                                    ScalarType::I8 => RefScalar::I8(if cond { -1 } else { 0 }),
                                    ScalarType::I16 => RefScalar::I16(if cond { -1 } else { 0 }),
                                    ScalarType::I32 => RefScalar::I32(if cond { -1 } else { 0 }),
                                    ScalarType::I64 => RefScalar::I64(if cond { -1 } else { 0 }),
                                    _ => return Err("invalid simd mask type".to_string()),
                                };
                                out.push(lane);
                            }
                            RefVal::Vec(mask_ty, out)
                        }
                        Rhs::VSelect(mask, t, f) => {
                            let (_, vm) = get_vec_operand(mask, env)?;
                            let (et, vt) = get_vec_operand(t, env)?;
                            let (_, vf) = get_vec_operand(f, env)?;
                            let mut out = Vec::with_capacity(vt.len());
                            for ((m, x), y) in vm.into_iter().zip(vt).zip(vf) {
                                let pick_t = match m {
                                    RefScalar::I8(v) => v != 0,
                                    RefScalar::I16(v) => v != 0,
                                    RefScalar::I32(v) => v != 0,
                                    RefScalar::I64(v) => v != 0,
                                    _ => return Err("invalid simd select mask".to_string()),
                                };
                                out.push(if pick_t { x } else { y });
                            }
                            RefVal::Vec(et, out)
                        }
                        Rhs::VReduce(op, v) => {
                            let (_, elems) = get_vec_operand(v, env)?;
                            let mut it = elems.into_iter();
                            let mut acc = it.next().ok_or("empty simd vector")?;
                            let alu = match op {
                                SimdReduceOp::Add => BinAluOp::Add,
                                SimdReduceOp::Max => BinAluOp::Max,
                                SimdReduceOp::Min => BinAluOp::Min,
                            };
                            for e in it {
                                acc = eval_bin_alu(alu, acc, e)?;
                            }
                            RefVal::Scalar(acc)
                        }
                        Rhs::VExtract { vec, lane } => {
                            let (_, elems) = get_vec_operand(vec, env)?;
                            let elem = elems
                                .get(usize::from(*lane))
                                .cloned()
                                .ok_or_else(|| format!("v_extract lane {lane} OOB"))?;
                            RefVal::Scalar(elem)
                        }
                        Rhs::VShuffle { lhs, rhs, indices } => {
                            let (et, va) = get_vec_operand(lhs, env)?;
                            let (_, vb) = get_vec_operand(rhs, env)?;
                            let n = va.len();
                            let mut out = Vec::with_capacity(indices.len());
                            for &i in indices {
                                let idx = usize::from(i);
                                if idx < n {
                                    out.push(va[idx].clone());
                                } else {
                                    out.push(vb[idx - n].clone());
                                }
                            }
                            RefVal::Vec(et, out)
                        }
                        Rhs::Ok(v) => {
                            let SysType::Res(ok_ty, err_ty) = *ty else {
                                return Err("ok non-res dst".to_string());
                            };
                            RefVal::Res {
                                is_ok: true,
                                ok: eval_scalar_op(v, ok_ty, env)?,
                                err: RefScalar::zero(err_ty)?,
                            }
                        }
                        Rhs::Err(e) => {
                            let SysType::Res(ok_ty, err_ty) = *ty else {
                                return Err("err non-res dst".to_string());
                            };
                            RefVal::Res {
                                is_ok: false,
                                ok: RefScalar::zero(ok_ty)?,
                                err: eval_scalar_op(e, err_ty, env)?,
                            }
                        }
                        Rhs::IsOk(r) => match env.get(r) {
                            Some(RefVal::Res { is_ok, .. }) => {
                                RefVal::Scalar(RefScalar::Bool(*is_ok))
                            }
                            _ => return Err(format!("is_ok non-res %{r}")),
                        },
                        Rhs::UnwrapOk(r) => match env.get(r) {
                            Some(RefVal::Res { ok, .. }) => RefVal::Scalar(ok.clone()),
                            _ => return Err(format!("unwrap_ok non-res %{r}")),
                        },
                        Rhs::UnwrapErr(r) => match env.get(r) {
                            Some(RefVal::Res { err, .. }) => RefVal::Scalar(err.clone()),
                            _ => return Err(format!("unwrap_err non-res %{r}")),
                        },
                        Rhs::Call { callee, args } => {
                            let callee_fn = module
                                .functions
                                .iter()
                                .find(|f| f.name == *callee)
                                .ok_or_else(|| format!("callee `{callee}` not found"))?;
                            let vals = eval_call_args(callee_fn, args, env)?;
                            self.eval_fn(module, callee_fn, vals, heap)?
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
                            let mut acc = eval_scalar_op(init, *acc_type, env)?;
                            let n = eval_scalar_op(count, ScalarType::Usize, env)?.as_usize()?;
                            let alu = match kind {
                                ReduceKind::Add => BinAluOp::Add,
                                ReduceKind::Max => BinAluOp::Max,
                                ReduceKind::Min => BinAluOp::Min,
                                ReduceKind::Xor => BinAluOp::Xor,
                            };
                            for i in 0..n {
                                heap.burn()?;
                                env.insert(*idx_reg, RefVal::Scalar(RefScalar::Usize(i)));
                                match self.eval_block(module, func, body, env, heap)? {
                                    Flow::Next => {}
                                    Flow::Return(v) => return Ok(Flow::Return(v)),
                                    Flow::Break | Flow::Continue => {
                                        return Err("loop control in reduce".to_string());
                                    }
                                }
                                let y = eval_scalar_op(yield_op, *acc_type, env)?;
                                acc = eval_bin_alu(alu, acc, y)?;
                            }
                            RefVal::Scalar(acc)
                        }
                        other => {
                            return Err(format!("unsupported Rhs `{other:?}` in SysRefInterp"));
                        }
                    };
                    env.insert(*reg, val);
                }
                Stmt::ForRange {
                    idx_reg,
                    start,
                    end,
                    body,
                    ..
                } => {
                    let lo = eval_scalar_op(start, ScalarType::Usize, env)?.as_usize()?;
                    let hi = eval_scalar_op(end, ScalarType::Usize, env)?.as_usize()?;
                    for i in lo..hi {
                        heap.burn()?;
                        env.insert(*idx_reg, RefVal::Scalar(RefScalar::Usize(i)));
                        match self.eval_block(module, func, body, env, heap)? {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            Flow::Return(v) => return Ok(Flow::Return(v)),
                        }
                    }
                }
                Stmt::WhileLt { lhs, rhs, body } => {
                    let cmp_ty = infer_cmp_scalar_ty(lhs, rhs, env)?;
                    loop {
                        heap.burn()?;
                        let a = eval_scalar_op(lhs, cmp_ty, env)?;
                        let b = eval_scalar_op(rhs, cmp_ty, env)?;
                        if !eval_cmp_op(CmpOp::Lt, a, b)? {
                            break;
                        }
                        match self.eval_block(module, func, body, env, heap)? {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            Flow::Return(v) => return Ok(Flow::Return(v)),
                        }
                    }
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = eval_scalar_op(cond, ScalarType::Bool, env)?.as_bool()?;
                    let branch = if c { then_body } else { else_body };
                    let flow = self.eval_block(module, func, branch, env, heap)?;
                    if !matches!(flow, Flow::Next) {
                        return Ok(flow);
                    }
                }
                Stmt::Break => return Ok(Flow::Break),
                Stmt::Continue => return Ok(Flow::Continue),
                Stmt::Return(opt_op) => {
                    let rv = match opt_op {
                        None => RefVal::Void,
                        Some(op) => eval_typed_operand(op, &func.ret_type, env)?,
                    };
                    return Ok(Flow::Return(rv));
                }
                other => {
                    return Err(format!("unsupported Stmt `{other:?}` in SysRefInterp"));
                }
            }
        }
        Ok(Flow::Next)
    }
}

fn zero_return_val(ret_ty: &SysType) -> Result<RefVal, String> {
    Ok(match *ret_ty {
        SysType::Void => RefVal::Void,
        SysType::Scalar(st) => RefVal::Scalar(RefScalar::zero(st)?),
        SysType::Res(ok_ty, err_ty) => RefVal::Res {
            is_ok: false,
            ok: RefScalar::zero(ok_ty)?,
            err: RefScalar::zero(err_ty)?,
        },
        ref other => {
            return Err(format!(
                "unsupported zero return type `{}`",
                other.display_name()
            ))
        }
    })
}

fn eval_scalar_op(
    op: &Operand,
    expected_ty: ScalarType,
    env: &HashMap<u32, RefVal>,
) -> Result<RefScalar, String> {
    match op {
        Operand::Reg(r) => match env.get(r) {
            Some(RefVal::Scalar(s)) => Ok(s.clone()),
            _ => Err(format!("register %{r} is not a scalar")),
        },
        lit => RefScalar::from_operand_lit(lit, expected_ty),
    }
}

fn eval_typed_operand(
    op: &Operand,
    ty: &SysType,
    env: &HashMap<u32, RefVal>,
) -> Result<RefVal, String> {
    match op {
        Operand::Reg(r) => env
            .get(r)
            .cloned()
            .ok_or_else(|| format!("undefined register %{r}")),
        lit => match *ty {
            SysType::Scalar(st) => Ok(RefVal::Scalar(RefScalar::from_operand_lit(lit, st)?)),
            _ => Err(format!(
                "literal operand for non-scalar type `{}`",
                ty.display_name()
            )),
        },
    }
}

fn eval_call_args(
    callee: &Function,
    args: &[Operand],
    env: &HashMap<u32, RefVal>,
) -> Result<Vec<RefVal>, String> {
    let mut out = Vec::with_capacity(args.len());
    for (p, a) in callee.params.iter().zip(args.iter()) {
        out.push(eval_typed_operand(a, &p.ty, env)?);
    }
    Ok(out)
}

fn get_vec_operand(
    op: &Operand,
    env: &HashMap<u32, RefVal>,
) -> Result<(ScalarType, Vec<RefScalar>), String> {
    let Operand::Reg(r) = op else {
        return Err("expected SIMD vector register".to_string());
    };
    match env.get(r) {
        Some(RefVal::Vec(t, v)) => Ok((*t, v.clone())),
        _ => Err(format!("register %{r} is not a SIMD vector")),
    }
}

fn infer_cmp_scalar_ty(
    lhs: &Operand,
    rhs: &Operand,
    env: &HashMap<u32, RefVal>,
) -> Result<ScalarType, String> {
    for op in [lhs, rhs] {
        if let Operand::Reg(r) = op {
            if let Some(RefVal::Scalar(s)) = env.get(r) {
                return Ok(s.ty());
            }
        }
    }
    Ok(ScalarType::Usize)
}

fn eval_bin_alu(op: BinAluOp, a: RefScalar, b: RefScalar) -> Result<RefScalar, String> {
    macro_rules! int_bin {
        ($variant:ident, $ty:ty, $uty:ty, $bits:expr, $x:expr, $y:expr) => {{
            let x: $ty = $x;
            let y: $ty = $y;
            let r: $ty = match op {
                BinAluOp::Add => x.wrapping_add(y),
                BinAluOp::Sub => x.wrapping_sub(y),
                BinAluOp::Mul => x.wrapping_mul(y),
                BinAluOp::Div => {
                    if y == 0 {
                        0
                    } else {
                        x.wrapping_div(y)
                    }
                }
                BinAluOp::Rem => {
                    if y == 0 {
                        0
                    } else {
                        x.wrapping_rem(y)
                    }
                }
                BinAluOp::Min => x.min(y),
                BinAluOp::Max => x.max(y),
                BinAluOp::And => x & y,
                BinAluOp::Or => x | y,
                BinAluOp::Xor => x ^ y,
                BinAluOp::Shl => x.wrapping_shl((y as u32) & ($bits - 1)),
                BinAluOp::Shr => x.wrapping_shr((y as u32) & ($bits - 1)),
                BinAluOp::Rotl => x.rotate_left((y as u32) & ($bits - 1)),
                BinAluOp::Rotr => x.rotate_right((y as u32) & ($bits - 1)),
                BinAluOp::AddSat => x.saturating_add(y),
                BinAluOp::SubSat => x.saturating_sub(y),
                BinAluOp::MulHi => {
                    let prod = (x as i128).wrapping_mul(y as i128);
                    // Wait: handle unsigned vs signed accurately below!
                    let _ = prod;
                    0
                }
                BinAluOp::Atan2 => return Err("atan2 on integer".to_string()),
            };
            RefScalar::$variant(r)
        }};
    }

    // Handle `MulHi` cleanly with exact signed/unsigned widening
    if op == BinAluOp::MulHi {
        return Ok(match (a, b) {
            (RefScalar::I8(x), RefScalar::I8(y)) => {
                RefScalar::I8(((i16::from(x) * i16::from(y)) >> 8) as i8)
            }
            (RefScalar::I16(x), RefScalar::I16(y)) => {
                RefScalar::I16(((i32::from(x) * i32::from(y)) >> 16) as i16)
            }
            (RefScalar::I32(x), RefScalar::I32(y)) => {
                RefScalar::I32(((i64::from(x) * i64::from(y)) >> 32) as i32)
            }
            (RefScalar::I64(x), RefScalar::I64(y)) => {
                RefScalar::I64(((i128::from(x) * i128::from(y)) >> 64) as i64)
            }
            (RefScalar::U8(x), RefScalar::U8(y)) => {
                RefScalar::U8(((u16::from(x) * u16::from(y)) >> 8) as u8)
            }
            (RefScalar::U16(x), RefScalar::U16(y)) => {
                RefScalar::U16(((u32::from(x) * u32::from(y)) >> 16) as u16)
            }
            (RefScalar::U32(x), RefScalar::U32(y)) => {
                RefScalar::U32(((u64::from(x) * u64::from(y)) >> 32) as u32)
            }
            (RefScalar::U64(x), RefScalar::U64(y)) => {
                RefScalar::U64(((u128::from(x) * u128::from(y)) >> 64) as u64)
            }
            (RefScalar::Usize(x), RefScalar::Usize(y)) => {
                RefScalar::Usize(((u128::from(x as u64) * u128::from(y as u64)) >> 64) as usize)
            }
            _ => return Err("mul_hi type mismatch".to_string()),
        });
    }

    Ok(match (a, b) {
        (RefScalar::I8(x), RefScalar::I8(y)) => int_bin!(I8, i8, u8, 8, x, y),
        (RefScalar::I16(x), RefScalar::I16(y)) => int_bin!(I16, i16, u16, 16, x, y),
        (RefScalar::I32(x), RefScalar::I32(y)) => int_bin!(I32, i32, u32, 32, x, y),
        (RefScalar::I64(x), RefScalar::I64(y)) => int_bin!(I64, i64, u64, 64, x, y),
        (RefScalar::U8(x), RefScalar::U8(y)) => int_bin!(U8, u8, u8, 8, x, y),
        (RefScalar::U16(x), RefScalar::U16(y)) => int_bin!(U16, u16, u16, 16, x, y),
        (RefScalar::U32(x), RefScalar::U32(y)) => int_bin!(U32, u32, u32, 32, x, y),
        (RefScalar::U64(x), RefScalar::U64(y)) => int_bin!(U64, u64, u64, 64, x, y),
        (RefScalar::Usize(x), RefScalar::Usize(y)) => {
            int_bin!(Usize, usize, usize, usize::BITS, x, y)
        }
        (RefScalar::Bool(x), RefScalar::Bool(y)) => RefScalar::Bool(match op {
            BinAluOp::And => x && y,
            BinAluOp::Or => x || y,
            BinAluOp::Xor => x ^ y,
            _ => return Err(format!("invalid bool binop `{op:?}`")),
        }),
        (RefScalar::F32(x), RefScalar::F32(y)) => RefScalar::F32(match op {
            BinAluOp::Add => x + y,
            BinAluOp::Sub => x - y,
            BinAluOp::Mul => x * y,
            BinAluOp::Div => x / y,
            BinAluOp::Rem => x % y,
            BinAluOp::Min => {
                if x < y {
                    x
                } else {
                    y
                }
            }
            BinAluOp::Max => {
                if x > y {
                    x
                } else {
                    y
                }
            }
            BinAluOp::Atan2 => x.atan2(y),
            _ => return Err(format!("invalid f32 binop `{op:?}`")),
        }),
        (RefScalar::F64(x), RefScalar::F64(y)) => RefScalar::F64(match op {
            BinAluOp::Add => x + y,
            BinAluOp::Sub => x - y,
            BinAluOp::Mul => x * y,
            BinAluOp::Div => x / y,
            BinAluOp::Rem => x % y,
            BinAluOp::Min => {
                if x < y {
                    x
                } else {
                    y
                }
            }
            BinAluOp::Max => {
                if x > y {
                    x
                } else {
                    y
                }
            }
            BinAluOp::Atan2 => x.atan2(y),
            _ => return Err(format!("invalid f64 binop `{op:?}`")),
        }),
        (x, y) => return Err(format!("binop `{op:?}` type mismatch: {x:?} vs {y:?}")),
    })
}

fn eval_unary_alu(op: UnaryAluOp, v: RefScalar) -> Result<RefScalar, String> {
    macro_rules! int_un {
        ($variant:ident, $ty:ty, $x:expr) => {{
            let x: $ty = $x;
            let r: $ty = match op {
                UnaryAluOp::Neg => x.wrapping_neg(),
                UnaryAluOp::Not => !x,
                UnaryAluOp::Popcnt => x.count_ones() as $ty,
                UnaryAluOp::Clz => x.leading_zeros() as $ty,
                UnaryAluOp::Ctz => x.trailing_zeros() as $ty,
                UnaryAluOp::Bswap => x.swap_bytes(),
                UnaryAluOp::Bitrev => x.reverse_bits(),
                _ => return Err(format!("unsupported int unary op `{op:?}`")),
            };
            RefScalar::$variant(r)
        }};
    }
    if op == UnaryAluOp::Abs {
        return Ok(match v {
            RefScalar::I8(x) => RefScalar::I8(x.wrapping_abs()),
            RefScalar::I16(x) => RefScalar::I16(x.wrapping_abs()),
            RefScalar::I32(x) => RefScalar::I32(x.wrapping_abs()),
            RefScalar::I64(x) => RefScalar::I64(x.wrapping_abs()),
            RefScalar::F32(x) => RefScalar::F32(x.abs()),
            RefScalar::F64(x) => RefScalar::F64(x.abs()),
            other => other,
        });
    }
    Ok(match v {
        RefScalar::I8(x) => int_un!(I8, i8, x),
        RefScalar::I16(x) => int_un!(I16, i16, x),
        RefScalar::I32(x) => int_un!(I32, i32, x),
        RefScalar::I64(x) => int_un!(I64, i64, x),
        RefScalar::U8(x) => int_un!(U8, u8, x),
        RefScalar::U16(x) => int_un!(U16, u16, x),
        RefScalar::U32(x) => int_un!(U32, u32, x),
        RefScalar::U64(x) => int_un!(U64, u64, x),
        RefScalar::Usize(x) => int_un!(Usize, usize, x),
        RefScalar::Bool(b) => match op {
            UnaryAluOp::Not => RefScalar::Bool(!b),
            _ => return Err(format!("unsupported bool unary op `{op:?}`")),
        },
        RefScalar::F32(x) => RefScalar::F32(match op {
            UnaryAluOp::Neg => -x,
            UnaryAluOp::Sqrt => x.sqrt(),
            UnaryAluOp::Sin => x.sin(),
            UnaryAluOp::Cos => x.cos(),
            UnaryAluOp::Tanh => x.tanh(),
            UnaryAluOp::Exp => x.exp(),
            UnaryAluOp::Floor => x.floor(),
            _ => return Err(format!("unsupported f32 unary op `{op:?}`")),
        }),
        RefScalar::F64(x) => RefScalar::F64(match op {
            UnaryAluOp::Neg => -x,
            UnaryAluOp::Sqrt => x.sqrt(),
            UnaryAluOp::Sin => x.sin(),
            UnaryAluOp::Cos => x.cos(),
            UnaryAluOp::Tanh => x.tanh(),
            UnaryAluOp::Exp => x.exp(),
            UnaryAluOp::Floor => x.floor(),
            _ => return Err(format!("unsupported f64 unary op `{op:?}`")),
        }),
    })
}

fn eval_cmp_op(op: CmpOp, a: RefScalar, b: RefScalar) -> Result<bool, String> {
    macro_rules! cmp_ord {
        ($x:expr, $y:expr) => {
            match op {
                CmpOp::Eq => $x == $y,
                CmpOp::Ne => $x != $y,
                CmpOp::Lt => $x < $y,
                CmpOp::Le => $x <= $y,
                CmpOp::Gt => $x > $y,
                CmpOp::Ge => $x >= $y,
            }
        };
    }
    Ok(match (a, b) {
        (RefScalar::I8(x), RefScalar::I8(y)) => cmp_ord!(x, y),
        (RefScalar::I16(x), RefScalar::I16(y)) => cmp_ord!(x, y),
        (RefScalar::I32(x), RefScalar::I32(y)) => cmp_ord!(x, y),
        (RefScalar::I64(x), RefScalar::I64(y)) => cmp_ord!(x, y),
        (RefScalar::U8(x), RefScalar::U8(y)) => cmp_ord!(x, y),
        (RefScalar::U16(x), RefScalar::U16(y)) => cmp_ord!(x, y),
        (RefScalar::U32(x), RefScalar::U32(y)) => cmp_ord!(x, y),
        (RefScalar::U64(x), RefScalar::U64(y)) => cmp_ord!(x, y),
        (RefScalar::Usize(x), RefScalar::Usize(y)) => cmp_ord!(x, y),
        (RefScalar::Bool(x), RefScalar::Bool(y)) => cmp_ord!(x, y),
        (RefScalar::F32(x), RefScalar::F32(y)) => cmp_ord!(x, y),
        (RefScalar::F64(x), RefScalar::F64(y)) => cmp_ord!(x, y),
        (x, y) => return Err(format!("cmp type mismatch: {x:?} vs {y:?}")),
    })
}

fn eval_cast_scalar(src: RefScalar, dst: ScalarType) -> Result<RefScalar, String> {
    if let RefScalar::F32(f) = src {
        return Ok(match dst {
            ScalarType::F32 => RefScalar::F32(f),
            ScalarType::F64 => RefScalar::F64(f64::from(f)),
            ScalarType::I8 => RefScalar::I8(f as i8),
            ScalarType::I16 => RefScalar::I16(f as i16),
            ScalarType::I32 => RefScalar::I32(f as i32),
            ScalarType::I64 => RefScalar::I64(f as i64),
            ScalarType::U8 => RefScalar::U8(f as u8),
            ScalarType::U16 => RefScalar::U16(f as u16),
            ScalarType::U32 => RefScalar::U32(f as u32),
            ScalarType::U64 => RefScalar::U64(f as u64),
            ScalarType::Usize => RefScalar::Usize(f as usize),
            ScalarType::Bool => RefScalar::Bool(f != 0.0),
            _ => return Err(format!("unsupported float cast to `{}`", dst.name())),
        });
    }
    if let RefScalar::F64(f) = src {
        return Ok(match dst {
            ScalarType::F32 => RefScalar::F32(f as f32),
            ScalarType::F64 => RefScalar::F64(f),
            ScalarType::I8 => RefScalar::I8(f as i8),
            ScalarType::I16 => RefScalar::I16(f as i16),
            ScalarType::I32 => RefScalar::I32(f as i32),
            ScalarType::I64 => RefScalar::I64(f as i64),
            ScalarType::U8 => RefScalar::U8(f as u8),
            ScalarType::U16 => RefScalar::U16(f as u16),
            ScalarType::U32 => RefScalar::U32(f as u32),
            ScalarType::U64 => RefScalar::U64(f as u64),
            ScalarType::Usize => RefScalar::Usize(f as usize),
            ScalarType::Bool => RefScalar::Bool(f != 0.0),
            _ => return Err(format!("unsupported f64 cast to `{}`", dst.name())),
        });
    }

    // Integer/Bool widening/narrowing preserving signedness on extension
    let (as_i128, as_u128, is_signed) = match src {
        RefScalar::I8(v) => (i128::from(v), v as u128, true),
        RefScalar::I16(v) => (i128::from(v), v as u128, true),
        RefScalar::I32(v) => (i128::from(v), v as u128, true),
        RefScalar::I64(v) => (i128::from(v), v as u128, true),
        RefScalar::U8(v) => (i128::from(v), u128::from(v), false),
        RefScalar::U16(v) => (i128::from(v), u128::from(v), false),
        RefScalar::U32(v) => (i128::from(v), u128::from(v), false),
        RefScalar::U64(v) => (i128::from(v), u128::from(v), false),
        RefScalar::Usize(v) => (i128::from(v as u64), u128::from(v as u64), false),
        RefScalar::Bool(b) => (i128::from(b), u128::from(b), false),
        RefScalar::F32(_) | RefScalar::F64(_) => unreachable!(),
    };

    Ok(match dst {
        ScalarType::I8 => RefScalar::I8(as_u128 as i8),
        ScalarType::I16 => RefScalar::I16(as_u128 as i16),
        ScalarType::I32 => RefScalar::I32(as_u128 as i32),
        ScalarType::I64 => RefScalar::I64(as_u128 as i64),
        ScalarType::U8 => RefScalar::U8(as_u128 as u8),
        ScalarType::U16 => RefScalar::U16(as_u128 as u16),
        ScalarType::U32 => RefScalar::U32(as_u128 as u32),
        ScalarType::U64 => RefScalar::U64(as_u128 as u64),
        ScalarType::Usize => RefScalar::Usize(as_u128 as usize),
        ScalarType::Bool => RefScalar::Bool(as_u128 != 0),
        ScalarType::F32 => {
            if is_signed {
                RefScalar::F32(as_i128 as f32)
            } else {
                RefScalar::F32(as_u128 as f32)
            }
        }
        ScalarType::F64 => {
            if is_signed {
                RefScalar::F64(as_i128 as f64)
            } else {
                RefScalar::F64(as_u128 as f64)
            }
        }
        other => return Err(format!("unsupported cast target `{}`", other.name())),
    })
}

// ============================================================================
// Tier-1 JIT Execution Helper
// ============================================================================

fn run_jit_module(jit: &JitModule, fn_name: &str, args: &[FuzzArg]) -> Result<ExecOutcome, String> {
    let mut work = args.to_vec();
    let mut arena_bufs: Vec<Vec<u8>> = Vec::new();
    for a in &work {
        if let FuzzArg::Arena(cap) = a {
            // Allocate 64-byte-aligned backing buffer so arena alignment matches C11/LLVM.
            arena_bufs.push(vec![0u8; *cap + 64]);
        }
    }

    let mut arena_idx = 0usize;
    let mut jit_args = Vec::with_capacity(work.len());
    for a in &mut work {
        let ja = match a {
            FuzzArg::I8(v) => JitArg::I8(*v),
            FuzzArg::I16(v) => JitArg::I16(*v),
            FuzzArg::I32(v) => JitArg::I32(*v),
            FuzzArg::I64(v) => JitArg::I64(*v),
            FuzzArg::U8(v) => JitArg::U8(*v),
            FuzzArg::U16(v) => JitArg::U16(*v),
            FuzzArg::U32(v) => JitArg::U32(*v),
            FuzzArg::U64(v) => JitArg::U64(*v),
            FuzzArg::Usize(v) => JitArg::Usize(*v),
            FuzzArg::F32(v) => JitArg::F32(*v),
            FuzzArg::F64(v) => JitArg::F64(*v),
            FuzzArg::Bool(v) => JitArg::Bool(*v),
            FuzzArg::RoU8(v) => JitArg::ro_slice(v),
            FuzzArg::RoI32(v) => JitArg::ro_slice(v),
            FuzzArg::RoU32(v) => JitArg::ro_slice(v),
            FuzzArg::RoI64(v) => JitArg::ro_slice(v),
            FuzzArg::RoU64(v) => JitArg::ro_slice(v),
            FuzzArg::RoF32(v) => JitArg::ro_slice(v),
            FuzzArg::RoF64(v) => JitArg::ro_slice(v),
            FuzzArg::MutU8(v) => JitArg::mut_slice(v),
            FuzzArg::MutI32(v) => JitArg::mut_slice(v),
            FuzzArg::MutU32(v) => JitArg::mut_slice(v),
            FuzzArg::MutI64(v) => JitArg::mut_slice(v),
            FuzzArg::MutU64(v) => JitArg::mut_slice(v),
            FuzzArg::MutF32(v) => JitArg::mut_slice(v),
            FuzzArg::MutF64(v) => JitArg::mut_slice(v),
            FuzzArg::Arena(cap) => {
                let buf = &mut arena_bufs[arena_idx];
                arena_idx += 1;
                let base = buf.as_mut_ptr() as usize;
                let aligned = (base + 63) & !63;
                let off = aligned - base;
                JitArg::arena(&mut buf[off..off + *cap])
            }
        };
        jit_args.push(ja);
    }

    let jval = jit
        .call_dynamic(fn_name, &jit_args)
        .map_err(|e| format!("JIT call `{fn_name}` failed: {e}"))?;
    let ret = FuzzValue::from_jit(jval)?;

    let mut mut_outputs = Vec::new();
    for a in work {
        match a {
            FuzzArg::MutU8(v) => mut_outputs.push(MutOutput::U8(v)),
            FuzzArg::MutI32(v) => mut_outputs.push(MutOutput::I32(v)),
            FuzzArg::MutU32(v) => mut_outputs.push(MutOutput::U32(v)),
            FuzzArg::MutI64(v) => mut_outputs.push(MutOutput::I64(v)),
            FuzzArg::MutU64(v) => mut_outputs.push(MutOutput::U64(v)),
            FuzzArg::MutF32(v) => mut_outputs.push(MutOutput::F32(v)),
            FuzzArg::MutF64(v) => mut_outputs.push(MutOutput::F64(v)),
            _ => {}
        }
    }

    Ok(ExecOutcome { ret, mut_outputs })
}

// ============================================================================
// Tier-2 Direct LLVM 18 IR & Stage-2 `noesisc` Dynamic Native Invocation
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CResU64U32 {
    is_ok: bool,
    ok: u64,
    err: u32,
}

struct LoadedSharedLib {
    handle: *mut c_void,
    path: PathBuf,
}

impl LoadedSharedLib {
    fn open(path: PathBuf) -> Result<Self, String> {
        let c_path =
            CString::new(path.to_str().ok_or("non-UTF-8 .so path")?).map_err(|e| e.to_string())?;
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let _ = fs::remove_file(&path);
            return Err(format!("dlopen failed on `{}`", path.display()));
        }
        Ok(Self { handle, path })
    }

    fn raw_sym(&self, sym_name: &str) -> Result<*mut c_void, String> {
        let c_name = CString::new(sym_name).map_err(|e| e.to_string())?;
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        if ptr.is_null() {
            return Err(format!(
                "missing symbol `{sym_name}` in `{}`",
                self.path.display()
            ));
        }
        Ok(ptr)
    }
}

impl Drop for LoadedSharedLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.path);
    }
}

/// Calls a `dlsym`-resolved C-ABI native function pointer matching any generated `!N2` signature.
unsafe fn call_native_sym(
    ptr: *mut c_void,
    ret_ty: &SysType,
    args: &[FuzzArg],
) -> Result<ExecOutcome, String> {
    let mut work = args.to_vec();
    let ret = match (work.as_mut_slice(), ret_ty) {
        ([FuzzArg::U64(a), FuzzArg::U64(b)], SysType::Scalar(ScalarType::U64)) => {
            let f: unsafe extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(ptr) };
            FuzzValue::U64(unsafe { f(*a, *b) })
        }
        ([FuzzArg::I64(a), FuzzArg::I64(b)], SysType::Scalar(ScalarType::I64)) => {
            let f: unsafe extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
            FuzzValue::I64(unsafe { f(*a, *b) })
        }
        ([FuzzArg::U32(a), FuzzArg::U32(b)], SysType::Scalar(ScalarType::U32)) => {
            let f: unsafe extern "C" fn(u32, u32) -> u32 = unsafe { std::mem::transmute(ptr) };
            FuzzValue::U32(unsafe { f(*a, *b) })
        }
        ([FuzzArg::Usize(a)], SysType::Scalar(ScalarType::U64)) => {
            let f: unsafe extern "C" fn(usize) -> u64 = unsafe { std::mem::transmute(ptr) };
            FuzzValue::U64(unsafe { f(*a) })
        }
        ([FuzzArg::RoU8(a)], SysType::Scalar(ScalarType::U64)) => {
            let f: unsafe extern "C" fn(*const u8, usize) -> u64 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::U64(unsafe { f(a.as_ptr(), a.len()) })
        }
        ([FuzzArg::RoU64(a)], SysType::Scalar(ScalarType::U64)) => {
            let f: unsafe extern "C" fn(*const u64, usize) -> u64 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::U64(unsafe { f(a.as_ptr(), a.len()) })
        }
        ([FuzzArg::RoI64(a)], SysType::Scalar(ScalarType::I64)) => {
            let f: unsafe extern "C" fn(*const i64, usize) -> i64 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::I64(unsafe { f(a.as_ptr(), a.len()) })
        }
        ([FuzzArg::RoU64(a), FuzzArg::RoU64(b)], SysType::Scalar(ScalarType::U64)) => {
            let f: unsafe extern "C" fn(*const u64, usize, *const u64, usize) -> u64 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::U64(unsafe { f(a.as_ptr(), a.len(), b.as_ptr(), b.len()) })
        }
        ([FuzzArg::RoU64(a), FuzzArg::MutU64(b)], SysType::Scalar(ScalarType::U64)) => {
            let f: unsafe extern "C" fn(*const u64, usize, *mut u64, usize) -> u64 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::U64(unsafe { f(a.as_ptr(), a.len(), b.as_mut_ptr(), b.len()) })
        }
        ([FuzzArg::RoU32(a), FuzzArg::MutU32(b)], SysType::Scalar(ScalarType::U32)) => {
            let f: unsafe extern "C" fn(*const u32, usize, *mut u32, usize) -> u32 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::U32(unsafe { f(a.as_ptr(), a.len(), b.as_mut_ptr(), b.len()) })
        }
        ([FuzzArg::RoF32(a), FuzzArg::MutF32(b)], SysType::Scalar(ScalarType::F32)) => {
            let f: unsafe extern "C" fn(*const f32, usize, *mut f32, usize) -> f32 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::F32(unsafe { f(a.as_ptr(), a.len(), b.as_mut_ptr(), b.len()) })
        }
        ([FuzzArg::RoU64(a), FuzzArg::Usize(idx)], SysType::Scalar(ScalarType::U64)) => {
            let f: unsafe extern "C" fn(*const u64, usize, usize) -> u64 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::U64(unsafe { f(a.as_ptr(), a.len(), *idx) })
        }
        (
            [FuzzArg::RoU64(a), FuzzArg::Usize(r), FuzzArg::Usize(c)],
            SysType::Scalar(ScalarType::U64),
        ) => {
            let f: unsafe extern "C" fn(*const u64, usize, usize, usize) -> u64 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::U64(unsafe { f(a.as_ptr(), a.len(), *r, *c) })
        }
        (
            [FuzzArg::RoU64(a), FuzzArg::Usize(i1), FuzzArg::Usize(i2)],
            SysType::Res(ScalarType::U64, ScalarType::U32),
        ) => {
            let f: unsafe extern "C" fn(*const u64, usize, usize, usize) -> CResU64U32 =
                unsafe { std::mem::transmute(ptr) };
            let r = unsafe { f(a.as_ptr(), a.len(), *i1, *i2) };
            if r.is_ok {
                FuzzValue::ResOk(Box::new(FuzzValue::U64(r.ok)))
            } else {
                FuzzValue::ResErr(Box::new(FuzzValue::U32(r.err)))
            }
        }
        (
            [FuzzArg::Usize(a), FuzzArg::Usize(b), FuzzArg::Arena(cap)],
            SysType::Scalar(ScalarType::U64),
        ) => {
            let mut raw = vec![0u8; *cap + 64];
            let base = raw.as_mut_ptr() as usize;
            let aligned = (base + 63) & !63;
            let off = aligned - base;
            let f: unsafe extern "C" fn(usize, usize, *mut u8, usize) -> u64 =
                unsafe { std::mem::transmute(ptr) };
            FuzzValue::U64(unsafe { f(*a, *b, raw[off..].as_mut_ptr(), *cap) })
        }
        _ => {
            return Err(format!(
                "unsupported native C-ABI signature for args={work:?}, ret={}",
                ret_ty.display_name()
            ));
        }
    };

    let mut mut_outputs = Vec::new();
    for a in work {
        match a {
            FuzzArg::MutU8(v) => mut_outputs.push(MutOutput::U8(v)),
            FuzzArg::MutI32(v) => mut_outputs.push(MutOutput::I32(v)),
            FuzzArg::MutU32(v) => mut_outputs.push(MutOutput::U32(v)),
            FuzzArg::MutI64(v) => mut_outputs.push(MutOutput::I64(v)),
            FuzzArg::MutU64(v) => mut_outputs.push(MutOutput::U64(v)),
            FuzzArg::MutF32(v) => mut_outputs.push(MutOutput::F32(v)),
            FuzzArg::MutF64(v) => mut_outputs.push(MutOutput::F64(v)),
            _ => {}
        }
    }
    Ok(ExecOutcome { ret, mut_outputs })
}

/// Merges multiple `!N2` programs (with unique function names) into a single `!N2` source module
/// so batch Tier-2 LLVM 18 / ASan / Stage-2 compilations amortize compiler startup cleanly.
pub fn merge_n2_sources(programs: &[GeneratedN2Program]) -> String {
    let mut merged = String::from("!N2\n");
    for prog in programs {
        for line in prog.source.lines() {
            if line.trim() == "!N2" {
                continue;
            }
            merged.push_str(line);
            merged.push('\n');
        }
        merged.push('\n');
    }
    merged
}

// ============================================================================
// Multi-Backend Differential Reports & Oracle
// ============================================================================

/// Configuration for [`DifferentialOracle`].
#[derive(Debug, Clone)]
pub struct DifferentialConfig {
    /// Maximum number of `!N2` programs to merge per Tier-2 LLVM 18 batch compile.
    pub llvm_batch_size: usize,
    /// Enable Tier-2 Direct LLVM 18 IR (`clang-18 -O3`) comparison.
    pub run_llvm: bool,
    /// Enable E-Graph superoptimization (`optimize_nir_module`) comparison.
    pub run_egraph_opt: bool,
}

impl Default for DifferentialConfig {
    fn default() -> Self {
        Self {
            llvm_batch_size: 40,
            run_llvm: true,
            run_egraph_opt: true,
        }
    }
}

/// Recorded divergence between two backends on a specific program and test vector.
#[derive(Debug, Clone)]
pub struct BackendMismatch {
    pub seed: u64,
    pub fn_name: String,
    pub test_case_idx: usize,
    pub backend_a: String,
    pub backend_b: String,
    pub detail: String,
}

impl fmt::Display for BackendMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DIVERGENCE on `{}` (seed={}, case #{}): {} vs {}: {}",
            self.fn_name,
            self.seed,
            self.test_case_idx,
            self.backend_a,
            self.backend_b,
            self.detail
        )
    }
}

/// Aggregate report from running [`DifferentialOracle::verify_n2_batch`].
#[derive(Debug, Clone, Default)]
pub struct DifferentialReport {
    pub programs_verified: usize,
    pub total_executions: usize,
    pub prover_eliminated_bounds_checks: usize,
    pub egraph_rewrites_total: usize,
    pub llvm_batches_compiled: usize,
    pub mismatches: Vec<BackendMismatch>,
}

/// Aggregate report from verifying adversarial mutants against `verify_sys_module`.
#[derive(Debug, Clone, Default)]
pub struct AdversarialReport {
    pub total_mutants: usize,
    pub parsed_ok: usize,
    pub rejected_by_prover: usize,
    pub unsound_accepts: Vec<String>,
    pub parse_failures: Vec<String>,
}

/// Aggregate report from running 4-way bit-exact `!N1` differential verification.
#[derive(Debug, Clone, Default)]
pub struct N1DifferentialReport {
    pub programs_verified: usize,
    pub total_evaluations: usize,
    pub egraph_rewrites_total: usize,
    pub mismatches: Vec<BackendMismatch>,
}

/// Aggregate report from Stage-2 self-hosted `noesisc` vs Stage-0 differential testing.
#[derive(Debug, Clone, Default)]
pub struct Stage2DifferentialReport {
    pub programs_verified: usize,
    pub total_executions: usize,
    pub stage2_ir_bytes: usize,
    pub mismatches: Vec<BackendMismatch>,
}

/// Sanitizer instrumentation mode for [`DifferentialOracle::run_asan_ubsan_batch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsanMode {
    /// Instruments Tier-2 Direct LLVM 18 IR (`sanitize_address` attribute + `clang-18 -x ir -O1 -fsanitize=address`)
    /// linked with an exact-sized `malloc` C11 ASan/UBSan test harness.
    DirectLlvmIrAsan,
    /// Compiles `emit_native_sources` C11 code + exact-sized `malloc` C11 test harness with
    /// `-O1 -fsanitize=address,undefined -fno-omit-frame-pointer`.
    C11AsanUbsan,
}

/// Report returned by real ASan/UBSan compilation and execution.
#[derive(Debug, Clone)]
pub struct AsanRunReport {
    pub mode: AsanMode,
    pub compiler_used: String,
    pub programs_tested: usize,
    pub executions_tested: usize,
    pub sanitizer_errors: usize,
    pub value_mismatches: Vec<String>,
    pub stderr: String,
}

/// Multi-backend differential soundness oracle for Noesis `!N2` & `!N1`.
#[derive(Default)]
pub struct DifferentialOracle {
    pub config: DifferentialConfig,
    pub interp: SysRefInterp,
}

impl DifferentialOracle {
    pub fn new(config: DifferentialConfig) -> Self {
        Self {
            config,
            interp: SysRefInterp::default(),
        }
    }

    /// Runs full multi-backend differential verification across a slice of valid `!N2` programs:
    /// Prover (`verify_sys_module`) + `SysRefInterp` + Unoptimized Tier-1 `JitModule` +
    /// E-Graph Optimized Tier-1 `JitModule` + Tier-2 Direct LLVM 18 IR (`-O3`).
    pub fn verify_n2_batch(&self, programs: &[GeneratedN2Program]) -> DifferentialReport {
        let mut report = DifferentialReport::default();

        // Phase 1: Per-program Prover + NIR + E-Graph + Tier-1 JIT (unopt & opt) + SysRefInterp.
        let mut ref_outcomes: Vec<Vec<ExecOutcome>> = Vec::with_capacity(programs.len());
        let mut ret_types: Vec<SysType> = Vec::with_capacity(programs.len());

        for prog in programs {
            let sys_mod = match parse_sys_noe(&prog.source) {
                Ok(m) => m,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: prog.entry_fn.clone(),
                        test_case_idx: 0,
                        backend_a: "generator".to_string(),
                        backend_b: "parser".to_string(),
                        detail: format!(
                            "failed to parse generated valid !N2: {e}\n{}",
                            prog.source
                        ),
                    });
                    ref_outcomes.push(Vec::new());
                    ret_types.push(SysType::Void);
                    continue;
                }
            };

            let cert = match verify_sys_module(&sys_mod) {
                Ok(c) => c,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: prog.entry_fn.clone(),
                        test_case_idx: 0,
                        backend_a: "generator".to_string(),
                        backend_b: "prover".to_string(),
                        detail: format!(
                            "generated valid !N2 rejected by prover: {e}\n{}",
                            prog.source
                        ),
                    });
                    ref_outcomes.push(Vec::new());
                    ret_types.push(SysType::Void);
                    continue;
                }
            };
            report.prover_eliminated_bounds_checks += cert.total_eliminated_bounds_checks();

            let entry_ret = sys_mod
                .functions
                .iter()
                .find(|f| f.name == prog.entry_fn)
                .map(|f| f.ret_type.clone())
                .unwrap_or(SysType::Void);
            ret_types.push(entry_ret);

            let nir = match lower_n2_module(&sys_mod) {
                Ok(n) => n,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: prog.entry_fn.clone(),
                        test_case_idx: 0,
                        backend_a: "prover".to_string(),
                        backend_b: "lower_n2".to_string(),
                        detail: e,
                    });
                    ref_outcomes.push(Vec::new());
                    continue;
                }
            };
            if let Err(e) = nir.validate() {
                report.mismatches.push(BackendMismatch {
                    seed: prog.seed,
                    fn_name: prog.entry_fn.clone(),
                    test_case_idx: 0,
                    backend_a: "lower_n2".to_string(),
                    backend_b: "nir.validate".to_string(),
                    detail: e,
                });
                ref_outcomes.push(Vec::new());
                continue;
            }

            let jit_unopt = match JitModule::compile(&nir) {
                Ok(j) => j,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: prog.entry_fn.clone(),
                        test_case_idx: 0,
                        backend_a: "nir".to_string(),
                        backend_b: "jit_unopt".to_string(),
                        detail: e.to_string(),
                    });
                    ref_outcomes.push(Vec::new());
                    continue;
                }
            };

            let jit_opt = if self.config.run_egraph_opt {
                match optimize_nir_module(&nir, &OptConfig::default()) {
                    Ok((opt_nir, opt_rep)) => {
                        report.egraph_rewrites_total += opt_rep.total_egraph_rewrites;
                        match JitModule::compile(&opt_nir) {
                            Ok(j) => Some(j),
                            Err(e) => {
                                report.mismatches.push(BackendMismatch {
                                    seed: prog.seed,
                                    fn_name: prog.entry_fn.clone(),
                                    test_case_idx: 0,
                                    backend_a: "egraph_opt".to_string(),
                                    backend_b: "jit_opt".to_string(),
                                    detail: e.to_string(),
                                });
                                None
                            }
                        }
                    }
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: prog.seed,
                            fn_name: prog.entry_fn.clone(),
                            test_case_idx: 0,
                            backend_a: "nir".to_string(),
                            backend_b: "egraph_opt".to_string(),
                            detail: e,
                        });
                        None
                    }
                }
            } else {
                None
            };

            let mut prog_refs = Vec::with_capacity(prog.test_inputs.len());
            for (tc_idx, args) in prog.test_inputs.iter().enumerate() {
                let ref_res = match self.interp.eval(&sys_mod, &prog.entry_fn, args) {
                    Ok(o) => o,
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: prog.seed,
                            fn_name: prog.entry_fn.clone(),
                            test_case_idx: tc_idx,
                            backend_a: "prover".to_string(),
                            backend_b: "sys_ref_interp".to_string(),
                            detail: e,
                        });
                        continue;
                    }
                };
                report.total_executions += 1;

                match run_jit_module(&jit_unopt, &prog.entry_fn, args) {
                    Ok(jit_res) => {
                        if !ref_res.equivalent(&jit_res, prog.float_tolerance) {
                            report.mismatches.push(BackendMismatch {
                                seed: prog.seed,
                                fn_name: prog.entry_fn.clone(),
                                test_case_idx: tc_idx,
                                backend_a: "sys_ref_interp".to_string(),
                                backend_b: "jit_unopt".to_string(),
                                detail: format!("ref={ref_res:?} != jit_unopt={jit_res:?}"),
                            });
                        }
                    }
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: prog.seed,
                            fn_name: prog.entry_fn.clone(),
                            test_case_idx: tc_idx,
                            backend_a: "sys_ref_interp".to_string(),
                            backend_b: "jit_unopt".to_string(),
                            detail: e,
                        });
                    }
                }

                if let Some(ref jo) = jit_opt {
                    match run_jit_module(jo, &prog.entry_fn, args) {
                        Ok(opt_res) => {
                            if !ref_res.equivalent(&opt_res, prog.float_tolerance) {
                                report.mismatches.push(BackendMismatch {
                                    seed: prog.seed,
                                    fn_name: prog.entry_fn.clone(),
                                    test_case_idx: tc_idx,
                                    backend_a: "sys_ref_interp".to_string(),
                                    backend_b: "jit_egraph_opt".to_string(),
                                    detail: format!("ref={ref_res:?} != jit_opt={opt_res:?}"),
                                });
                            }
                        }
                        Err(e) => {
                            report.mismatches.push(BackendMismatch {
                                seed: prog.seed,
                                fn_name: prog.entry_fn.clone(),
                                test_case_idx: tc_idx,
                                backend_a: "sys_ref_interp".to_string(),
                                backend_b: "jit_egraph_opt".to_string(),
                                detail: e,
                            });
                        }
                    }
                }

                prog_refs.push(ref_res);
            }

            ref_outcomes.push(prog_refs);
            report.programs_verified += 1;
        }

        // Phase 2: Batched Tier-2 Direct LLVM 18 IR (`clang-18 -O3`) differential parity!
        if self.config.run_llvm && !programs.is_empty() {
            let chunk_size = self.config.llvm_batch_size.max(1);
            for (batch_idx, chunk) in programs.chunks(chunk_size).enumerate() {
                let start = batch_idx * chunk_size;
                let merged_src = merge_n2_sources(chunk);
                let sys_mod = match parse_sys_noe(&merged_src) {
                    Ok(m) => m,
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: chunk[0].seed,
                            fn_name: format!("llvm_batch_{batch_idx}"),
                            test_case_idx: 0,
                            backend_a: "merge".to_string(),
                            backend_b: "parse".to_string(),
                            detail: e.to_string(),
                        });
                        continue;
                    }
                };
                if let Err(e) = verify_sys_module(&sys_mod) {
                    report.mismatches.push(BackendMismatch {
                        seed: chunk[0].seed,
                        fn_name: format!("llvm_batch_{batch_idx}"),
                        test_case_idx: 0,
                        backend_a: "merge".to_string(),
                        backend_b: "verify".to_string(),
                        detail: e.to_string(),
                    });
                    continue;
                }
                let nir = match lower_n2_module(&sys_mod) {
                    Ok(n) => n,
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: chunk[0].seed,
                            fn_name: format!("llvm_batch_{batch_idx}"),
                            test_case_idx: 0,
                            backend_a: "merge".to_string(),
                            backend_b: "lower_n2".to_string(),
                            detail: e,
                        });
                        continue;
                    }
                };
                let so_path = tmp_path(&format!("llvm_b{batch_idx}"), "so");
                let opts =
                    LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib)
                        .with_prefix("noesis");
                if let Err(e) = compile_nir_llvm(&nir, &opts, &so_path) {
                    report.mismatches.push(BackendMismatch {
                        seed: chunk[0].seed,
                        fn_name: format!("llvm_batch_{batch_idx}"),
                        test_case_idx: 0,
                        backend_a: "nir".to_string(),
                        backend_b: "tier2_llvm".to_string(),
                        detail: e.to_string(),
                    });
                    let _ = fs::remove_file(&so_path);
                    continue;
                }
                let lib = match LoadedSharedLib::open(so_path) {
                    Ok(l) => l,
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: chunk[0].seed,
                            fn_name: format!("llvm_batch_{batch_idx}"),
                            test_case_idx: 0,
                            backend_a: "tier2_llvm".to_string(),
                            backend_b: "dlopen".to_string(),
                            detail: e,
                        });
                        continue;
                    }
                };
                report.llvm_batches_compiled += 1;

                for (local_i, prog) in chunk.iter().enumerate() {
                    let global_i = start + local_i;
                    let sym_name = format!("noesis_{}", prog.entry_fn);
                    let sym_ptr = match lib.raw_sym(&sym_name) {
                        Ok(p) => p,
                        Err(e) => {
                            report.mismatches.push(BackendMismatch {
                                seed: prog.seed,
                                fn_name: prog.entry_fn.clone(),
                                test_case_idx: 0,
                                backend_a: "tier2_llvm".to_string(),
                                backend_b: "dlsym".to_string(),
                                detail: e,
                            });
                            continue;
                        }
                    };
                    let ret_ty = &ret_types[global_i];
                    for (tc_idx, args) in prog.test_inputs.iter().enumerate() {
                        let Some(expected) = ref_outcomes[global_i].get(tc_idx) else {
                            continue;
                        };
                        match unsafe { call_native_sym(sym_ptr, ret_ty, args) } {
                            Ok(llvm_res) => {
                                if !expected.equivalent(&llvm_res, prog.float_tolerance) {
                                    report.mismatches.push(BackendMismatch {
                                        seed: prog.seed,
                                        fn_name: prog.entry_fn.clone(),
                                        test_case_idx: tc_idx,
                                        backend_a: "sys_ref_interp".to_string(),
                                        backend_b: "tier2_llvm_O3".to_string(),
                                        detail: format!(
                                            "ref={expected:?} != tier2_llvm={llvm_res:?}"
                                        ),
                                    });
                                }
                            }
                            Err(e) => {
                                report.mismatches.push(BackendMismatch {
                                    seed: prog.seed,
                                    fn_name: prog.entry_fn.clone(),
                                    test_case_idx: tc_idx,
                                    backend_a: "sys_ref_interp".to_string(),
                                    backend_b: "tier2_llvm_O3".to_string(),
                                    detail: e,
                                });
                            }
                        }
                    }
                }
            }
        }

        report
    }

    /// Verifies that EVERY adversarial mutant parses cleanly via `parse_sys_noe` AND is
    /// soundly REJECTED by `verify_sys_module` (0 unsound accepts!).
    pub fn verify_adversarial_mutants(&self, mutants: &[AdversarialMutant]) -> AdversarialReport {
        let mut report = AdversarialReport {
            total_mutants: mutants.len(),
            ..Default::default()
        };
        for (i, mutant) in mutants.iter().enumerate() {
            match parse_sys_noe(&mutant.source) {
                Err(e) => {
                    report.parse_failures.push(format!(
                        "mutant #{i} ({:?}, {}): failed to parse: {e}\n{}",
                        mutant.mutation, mutant.description, mutant.source
                    ));
                }
                Ok(sys_mod) => {
                    report.parsed_ok += 1;
                    match verify_sys_module(&sys_mod) {
                        Err(_) => {
                            report.rejected_by_prover += 1;
                        }
                        Ok(cert) => {
                            report.unsound_accepts.push(format!(
                                "UNSOUND ACCEPT on mutant #{i} ({:?}, seed={}, {}): prover accepted with {} eliminated bounds checks!\n{}",
                                mutant.mutation,
                                mutant.seed,
                                mutant.description,
                                cert.total_eliminated_bounds_checks(),
                                mutant.source
                            ));
                        }
                    }
                }
            }
        }
        report
    }

    /// Verifies 4-way bit-exact parity for `!N1` reflex capsules:
    /// `NoesisVm` == `NirInterp` (unopt) == `NirInterp` (E-Graph opt) == Tier-1 `JitModule` (unopt & opt).
    pub fn verify_n1_batch(&self, programs: &[GeneratedN1Program]) -> N1DifferentialReport {
        let mut report = N1DifferentialReport::default();
        let vm = NoesisVm::with_fuel(500_000);
        let nir_interp = NirInterp::with_fuel(500_000);

        for (prog_idx, prog) in programs.iter().enumerate() {
            let n1_mod = match parse_noe(&prog.source) {
                Ok(m) => m,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: format!("n1_{prog_idx}"),
                        test_case_idx: 0,
                        backend_a: "generator".to_string(),
                        backend_b: "parse_noe".to_string(),
                        detail: format!("{e}\n{}", prog.source),
                    });
                    continue;
                }
            };
            let nir_unopt = match lower_n1_module(&n1_mod) {
                Ok(n) => n,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: format!("n1_{prog_idx}"),
                        test_case_idx: 0,
                        backend_a: "parse_noe".to_string(),
                        backend_b: "lower_n1".to_string(),
                        detail: e,
                    });
                    continue;
                }
            };
            let (nir_opt, opt_rep) = match optimize_nir_module(&nir_unopt, &OptConfig::default()) {
                Ok(res) => res,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: format!("n1_{prog_idx}"),
                        test_case_idx: 0,
                        backend_a: "lower_n1".to_string(),
                        backend_b: "optimize_nir".to_string(),
                        detail: e,
                    });
                    continue;
                }
            };
            report.egraph_rewrites_total += opt_rep.total_egraph_rewrites;

            let jit_unopt = match JitModule::compile(&nir_unopt) {
                Ok(j) => j,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: format!("n1_{prog_idx}"),
                        test_case_idx: 0,
                        backend_a: "nir_unopt".to_string(),
                        backend_b: "jit_n1_unopt".to_string(),
                        detail: e.to_string(),
                    });
                    continue;
                }
            };
            let jit_opt = match JitModule::compile(&nir_opt) {
                Ok(j) => j,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: format!("n1_{prog_idx}"),
                        test_case_idx: 0,
                        backend_a: "nir_opt".to_string(),
                        backend_b: "jit_n1_opt".to_string(),
                        detail: e.to_string(),
                    });
                    continue;
                }
            };

            for (tc_idx, inputs) in prog.test_inputs.iter().enumerate() {
                let vm_v = match vm.eval(&n1_mod, inputs).and_then(|v| {
                    v.as_scalar()
                        .ok_or_else(|| crate::vm::VmError("non-scalar !N1".to_string()))
                }) {
                    Ok(v) => v,
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: prog.seed,
                            fn_name: format!("n1_{prog_idx}"),
                            test_case_idx: tc_idx,
                            backend_a: "generator".to_string(),
                            backend_b: "NoesisVm".to_string(),
                            detail: e.to_string(),
                        });
                        continue;
                    }
                };

                let interp_unopt = nir_interp
                    .eval_reflex(&nir_unopt, inputs)
                    .ok()
                    .and_then(|v| v.as_scalar());
                let interp_opt = nir_interp
                    .eval_reflex(&nir_opt, inputs)
                    .ok()
                    .and_then(|v| v.as_scalar());
                let jargs: Vec<JitArg> = inputs.iter().copied().map(JitArg::F64).collect();
                let jit_u = jit_unopt.call_f64("reflex_entry", &jargs).ok();
                let jit_o = jit_opt.call_f64("reflex_entry", &jargs).ok();

                report.total_evaluations += 1;

                let checks = [
                    ("NirInterp(unopt)", interp_unopt),
                    ("NirInterp(egraph)", interp_opt),
                    ("JitModule(unopt)", jit_u),
                    ("JitModule(egraph)", jit_o),
                ];
                for (name, got_opt) in checks {
                    match got_opt {
                        Some(got) if got.to_bits() == vm_v.to_bits() => {}
                        Some(got) => {
                            report.mismatches.push(BackendMismatch {
                                seed: prog.seed,
                                fn_name: format!("n1_{prog_idx}"),
                                test_case_idx: tc_idx,
                                backend_a: "NoesisVm".to_string(),
                                backend_b: name.to_string(),
                                detail: format!(
                                    "bit mismatch on inputs={inputs:?}: vm={vm_v} (0x{:016x}) != {name}={got} (0x{:016x})\nsrc:\n{}",
                                    vm_v.to_bits(),
                                    got.to_bits(),
                                    prog.source
                                ),
                            });
                        }
                        None => {
                            report.mismatches.push(BackendMismatch {
                                seed: prog.seed,
                                fn_name: format!("n1_{prog_idx}"),
                                test_case_idx: tc_idx,
                                backend_a: "NoesisVm".to_string(),
                                backend_b: name.to_string(),
                                detail: format!("backend `{name}` failed on inputs={inputs:?}"),
                            });
                        }
                    }
                }
            }
            report.programs_verified += 1;
        }

        report
    }

    /// Runs real AddressSanitizer / UBSan compilation and execution on a batch of verified `!N2`
    /// programs using an exact-sized `malloc`/`calloc` C11 driver (placing ASan redzones
    /// immediately adjacent to every slice boundary!) and verifies:
    /// 1. ZERO sanitizer errors (exit status == 0, clean stderr)
    /// 2. 100% output parity with `SysRefInterp`!
    pub fn run_asan_ubsan_batch(
        &self,
        programs: &[GeneratedN2Program],
        mode: AsanMode,
    ) -> Result<AsanRunReport, String> {
        let merged_src = merge_n2_sources(programs);
        let sys_mod = parse_sys_noe(&merged_src).map_err(|e| format!("parse merged: {e}"))?;
        verify_sys_module(&sys_mod).map_err(|e| format!("verify merged: {e}"))?;

        let (c_harness, expected_lines, executions_tested) =
            build_asan_c_harness(programs, &sys_mod, &self.interp)?;
        let asan_cc = detect_asan_c_compiler()?;

        let exe_path = tmp_path("asan_runner", "");
        let harness_c = tmp_path("asan_harness", "c");
        fs::write(&harness_c, &c_harness).map_err(|e| format!("write harness: {e}"))?;

        let compile_res = match mode {
            AsanMode::DirectLlvmIrAsan => {
                let nir = lower_n2_module(&sys_mod)?;
                let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Obj)
                    .with_prefix("noesis");
                let emitted = emit_llvm_ir_detailed(&nir, &opts).map_err(|e| e.to_string())?;
                // Inject LLVM `sanitize_address` attribute on every emitted function group!
                let asan_ir = emitted
                    .llvm_ir
                    .replace("attributes #0 = { ", "attributes #0 = { sanitize_address ");
                if !asan_ir.contains("sanitize_address") {
                    let _ = fs::remove_file(&harness_c);
                    return Err("failed to inject sanitize_address into LLVM IR".to_string());
                }

                let clang_ir = detect_llvm_clang().map_err(|e| e.to_string())?;
                let obj_path = tmp_path("asan_ir", "o");
                let mut child = Command::new(&clang_ir)
                    .args([
                        "-x",
                        "ir",
                        "-",
                        "--target=x86_64-pc-linux-gnu",
                        "-O1",
                        "-fsanitize=address",
                        "-c",
                        "-o",
                    ])
                    .arg(&obj_path)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|e| format!("spawn `{clang_ir}`: {e}"))?;
                if let Some(mut stdin) = child.stdin.take() {
                    stdin
                        .write_all(asan_ir.as_bytes())
                        .map_err(|e| format!("write LLVM IR: {e}"))?;
                }
                let out1 = child
                    .wait_with_output()
                    .map_err(|e| format!("wait `{clang_ir}`: {e}"))?;
                if !out1.status.success() {
                    let _ = fs::remove_file(&harness_c);
                    let _ = fs::remove_file(&obj_path);
                    return Err(format!(
                        "`{clang_ir} -x ir -fsanitize=address` failed:\n{}",
                        String::from_utf8_lossy(&out1.stderr)
                    ));
                }

                let out2 = Command::new(&asan_cc)
                    .args([
                        "-std=gnu11",
                        "-O1",
                        "-fsanitize=address,undefined",
                        "-fno-omit-frame-pointer",
                    ])
                    .arg(&harness_c)
                    .arg(&obj_path)
                    .args(["-lm", "-o"])
                    .arg(&exe_path)
                    .output()
                    .map_err(|e| format!("link ASan binary via `{asan_cc}`: {e}"))?;
                let _ = fs::remove_file(&obj_path);
                out2
            }
            AsanMode::C11AsanUbsan => {
                let artifacts = emit_native_sources(&sys_mod, "noesis")?;
                let gen_c = tmp_path("asan_gen", "c");
                fs::write(&gen_c, &artifacts.c_source)
                    .map_err(|e| format!("write generated C11: {e}"))?;
                let out = Command::new(&asan_cc)
                    .args([
                        "-std=gnu11",
                        "-O1",
                        "-fsanitize=address,undefined",
                        "-fno-omit-frame-pointer",
                    ])
                    .arg(&gen_c)
                    .arg(&harness_c)
                    .args(["-lm", "-o"])
                    .arg(&exe_path)
                    .output()
                    .map_err(|e| format!("compile C11 ASan/UBSan via `{asan_cc}`: {e}"))?;
                let _ = fs::remove_file(&gen_c);
                out
            }
        };

        let _ = fs::remove_file(&harness_c);

        if !compile_res.status.success() {
            let _ = fs::remove_file(&exe_path);
            return Err(format!(
                "ASan/UBSan build ({mode:?}) failed:\n{}",
                String::from_utf8_lossy(&compile_res.stderr)
            ));
        }

        let run_out = Command::new(&exe_path)
            .env(
                "ASAN_OPTIONS",
                "detect_leaks=0:halt_on_error=1:abort_on_error=1",
            )
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
            .output()
            .map_err(|e| format!("execute ASan binary: {e}"))?;
        let _ = fs::remove_file(&exe_path);

        let stderr = String::from_utf8_lossy(&run_out.stderr).into_owned();
        let stdout = String::from_utf8_lossy(&run_out.stdout).into_owned();
        let has_san_err = !run_out.status.success()
            || stderr.contains("ERROR: AddressSanitizer")
            || stderr.contains("runtime error:");

        let mut value_mismatches = Vec::new();
        if !has_san_err {
            let actual_lines: Vec<&str> = stdout.lines().collect();
            if actual_lines.len() != expected_lines.len() {
                value_mismatches.push(format!(
                    "expected {} output lines, got {}",
                    expected_lines.len(),
                    actual_lines.len()
                ));
            } else {
                for (idx, (exp, got)) in expected_lines.iter().zip(actual_lines.iter()).enumerate()
                {
                    if !exp.matches(got) {
                        value_mismatches.push(format!(
                            "line #{idx} (`{}`): expected `{}` got `{got}`",
                            exp.label, exp.expected_repr
                        ));
                    }
                }
            }
        }

        Ok(AsanRunReport {
            mode,
            compiler_used: asan_cc,
            programs_tested: programs.len(),
            executions_tested,
            sanitizer_errors: usize::from(has_san_err),
            value_mismatches,
            stderr,
        })
    }

    /// Negative-control self-test proving that our Direct LLVM 18 IR ASan harness genuinely
    /// traps an intentional 1-element heap buffer overflow (`heap-buffer-overflow`).
    pub fn verify_asan_catches_deliberate_oob(&self) -> Result<bool, String> {
        let clang_ir = detect_llvm_clang().map_err(|e| e.to_string())?;
        let asan_cc = detect_asan_c_compiler()?;
        let obj_path = tmp_path("asan_oob", "o");
        let harness_c = tmp_path("asan_oob", "c");
        let exe_path = tmp_path("asan_oob_exe", "");

        let oob_ll = r#"target triple = "x86_64-pc-linux-gnu"
define i64 @noesis_oob_probe(ptr %p, i64 %idx) sanitize_address {
entry:
  %gep = getelementptr inbounds i64, ptr %p, i64 %idx
  %v = load i64, ptr %gep, align 8
  ret i64 %v
}
"#;
        let harness = r#"#include <stdint.h>
#include <stdlib.h>
extern int64_t noesis_oob_probe(const int64_t *p, int64_t idx);
int main(void) {
    int64_t *p = (int64_t *)calloc(4, sizeof(int64_t));
    int64_t v = noesis_oob_probe(p, 4);
    free(p);
    return (int)(v & 1);
}
"#;
        fs::write(&harness_c, harness).map_err(|e| e.to_string())?;

        let mut child = Command::new(&clang_ir)
            .args([
                "-x",
                "ir",
                "-",
                "--target=x86_64-pc-linux-gnu",
                "-O1",
                "-fsanitize=address",
                "-c",
                "-o",
            ])
            .arg(&obj_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(oob_ll.as_bytes())
                .map_err(|e| e.to_string())?;
        }
        let out1 = child.wait_with_output().map_err(|e| e.to_string())?;
        if !out1.status.success() {
            let _ = fs::remove_file(&harness_c);
            let _ = fs::remove_file(&obj_path);
            return Err(String::from_utf8_lossy(&out1.stderr).into_owned());
        }

        let out2 = Command::new(&asan_cc)
            .args(["-std=gnu11", "-O1", "-fsanitize=address,undefined"])
            .arg(&harness_c)
            .arg(&obj_path)
            .args(["-o"])
            .arg(&exe_path)
            .output()
            .map_err(|e| e.to_string())?;
        let _ = fs::remove_file(&harness_c);
        let _ = fs::remove_file(&obj_path);
        if !out2.status.success() {
            let _ = fs::remove_file(&exe_path);
            return Err(String::from_utf8_lossy(&out2.stderr).into_owned());
        }

        let run = Command::new(&exe_path)
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
            .output()
            .map_err(|e| e.to_string())?;
        let _ = fs::remove_file(&exe_path);
        let stderr = String::from_utf8_lossy(&run.stderr);
        Ok(!run.status.success() && stderr.contains("heap-buffer-overflow"))
    }

    /// Runs differential parity between Stage-2 Self-Hosted `noesisc`, Stage-0 Direct LLVM 18 IR,
    /// Tier-1 `JitModule`, and `SysRefInterp` on a batch of selfhost-compatible `!N2` programs!
    pub fn verify_stage2_parity_batch(
        &self,
        stage2: &LoadedNoesisc,
        programs: &[GeneratedN2Program],
    ) -> Stage2DifferentialReport {
        let mut report = Stage2DifferentialReport::default();
        let merged = merge_n2_sources(programs);

        let sys_mod = match parse_sys_noe(&merged) {
            Ok(m) => m,
            Err(e) => {
                report.mismatches.push(BackendMismatch {
                    seed: 0,
                    fn_name: "stage2_merged".to_string(),
                    test_case_idx: 0,
                    backend_a: "generator".to_string(),
                    backend_b: "parse".to_string(),
                    detail: e.to_string(),
                });
                return report;
            }
        };
        if let Err(e) = verify_sys_module(&sys_mod) {
            report.mismatches.push(BackendMismatch {
                seed: 0,
                fn_name: "stage2_merged".to_string(),
                test_case_idx: 0,
                backend_a: "generator".to_string(),
                backend_b: "prover".to_string(),
                detail: e.to_string(),
            });
            return report;
        }
        let nir = match lower_n2_module(&sys_mod) {
            Ok(n) => n,
            Err(e) => {
                report.mismatches.push(BackendMismatch {
                    seed: 0,
                    fn_name: "stage2_merged".to_string(),
                    test_case_idx: 0,
                    backend_a: "prover".to_string(),
                    backend_b: "lower_n2".to_string(),
                    detail: e,
                });
                return report;
            }
        };

        // Compile via Stage-0 Direct LLVM 18 IR
        let s0_so = tmp_path("s0_diff", "so");
        let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib)
            .with_prefix("noesis");
        if let Err(e) = compile_nir_llvm(&nir, &opts, &s0_so) {
            report.mismatches.push(BackendMismatch {
                seed: 0,
                fn_name: "stage2_merged".to_string(),
                test_case_idx: 0,
                backend_a: "stage0".to_string(),
                backend_b: "tier2_llvm".to_string(),
                detail: e.to_string(),
            });
            return report;
        }
        let s0_lib = match LoadedSharedLib::open(s0_so) {
            Ok(l) => l,
            Err(e) => {
                report.mismatches.push(BackendMismatch {
                    seed: 0,
                    fn_name: "stage2_merged".to_string(),
                    test_case_idx: 0,
                    backend_a: "stage0".to_string(),
                    backend_b: "dlopen".to_string(),
                    detail: e,
                });
                return report;
            }
        };

        // Compile via Stage-2 Self-Hosted `noesisc`!
        let s2_lib = match stage2.compile_to_shared_lib(&merged, "fuzz_stage2_batch") {
            Ok(l) => l,
            Err(e) => {
                report.mismatches.push(BackendMismatch {
                    seed: 0,
                    fn_name: "stage2_merged".to_string(),
                    test_case_idx: 0,
                    backend_a: "stage0".to_string(),
                    backend_b: "stage2_noesisc".to_string(),
                    detail: e.to_string(),
                });
                return report;
            }
        };
        report.stage2_ir_bytes = s2_lib.llvm_ir().len();

        for prog in programs {
            let ret_ty = sys_mod
                .functions
                .iter()
                .find(|f| f.name == prog.entry_fn)
                .map(|f| f.ret_type.clone())
                .unwrap_or(SysType::Void);
            let sym_name = format!("noesis_{}", prog.entry_fn);

            let s0_ptr = match s0_lib.raw_sym(&sym_name) {
                Ok(p) => p,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: prog.entry_fn.clone(),
                        test_case_idx: 0,
                        backend_a: "stage0".to_string(),
                        backend_b: "dlsym".to_string(),
                        detail: e,
                    });
                    continue;
                }
            };
            let s2_ptr: *mut c_void = match unsafe { s2_lib.sym::<*mut c_void>(&sym_name) } {
                Ok(p) => p,
                Err(e) => {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: prog.entry_fn.clone(),
                        test_case_idx: 0,
                        backend_a: "stage2_noesisc".to_string(),
                        backend_b: "dlsym".to_string(),
                        detail: e.to_string(),
                    });
                    continue;
                }
            };

            for (tc_idx, args) in prog.test_inputs.iter().enumerate() {
                let ref_res = match self.interp.eval(&sys_mod, &prog.entry_fn, args) {
                    Ok(o) => o,
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: prog.seed,
                            fn_name: prog.entry_fn.clone(),
                            test_case_idx: tc_idx,
                            backend_a: "prover".to_string(),
                            backend_b: "sys_ref_interp".to_string(),
                            detail: e,
                        });
                        continue;
                    }
                };
                let s0_res = match unsafe { call_native_sym(s0_ptr, &ret_ty, args) } {
                    Ok(o) => o,
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: prog.seed,
                            fn_name: prog.entry_fn.clone(),
                            test_case_idx: tc_idx,
                            backend_a: "sys_ref_interp".to_string(),
                            backend_b: "stage0_llvm".to_string(),
                            detail: e,
                        });
                        continue;
                    }
                };
                let s2_res = match unsafe { call_native_sym(s2_ptr, &ret_ty, args) } {
                    Ok(o) => o,
                    Err(e) => {
                        report.mismatches.push(BackendMismatch {
                            seed: prog.seed,
                            fn_name: prog.entry_fn.clone(),
                            test_case_idx: tc_idx,
                            backend_a: "stage0_llvm".to_string(),
                            backend_b: "stage2_noesisc".to_string(),
                            detail: e,
                        });
                        continue;
                    }
                };
                report.total_executions += 1;

                if !ref_res.equivalent(&s0_res, prog.float_tolerance) {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: prog.entry_fn.clone(),
                        test_case_idx: tc_idx,
                        backend_a: "sys_ref_interp".to_string(),
                        backend_b: "stage0_llvm".to_string(),
                        detail: format!("{ref_res:?} != {s0_res:?}"),
                    });
                }
                if !s0_res.equivalent(&s2_res, prog.float_tolerance) {
                    report.mismatches.push(BackendMismatch {
                        seed: prog.seed,
                        fn_name: prog.entry_fn.clone(),
                        test_case_idx: tc_idx,
                        backend_a: "stage0_llvm".to_string(),
                        backend_b: "stage2_noesisc".to_string(),
                        detail: format!("stage0={s0_res:?} != stage2={s2_res:?}"),
                    });
                }
            }
            report.programs_verified += 1;
        }

        report
    }
}

// ============================================================================
// ASan / UBSan C11 Harness Generator & Compiler Auto-Detection
// ============================================================================

/// Detects a host C compiler capable of compiling and linking `-fsanitize=address,undefined`
/// (prefers `detect_llvm_clang()`, falls back to `clang`, then `gcc`).
pub fn detect_asan_c_compiler() -> Result<String, String> {
    let probe_c = tmp_path("asan_probe", "c");
    let probe_exe = tmp_path("asan_probe_exe", "");
    fs::write(&probe_c, "int main(void) { return 0; }\n").map_err(|e| e.to_string())?;

    let mut candidates: Vec<String> = Vec::new();
    if let Ok(llvm_cc) = detect_llvm_clang() {
        candidates.push(llvm_cc);
    }
    for fallback in ["clang", "gcc"] {
        if !candidates.iter().any(|c| c == fallback) {
            candidates.push(fallback.to_string());
        }
    }

    let mut found = None;
    for candidate in &candidates {
        if let Ok(out) = Command::new(candidate)
            .args(["-O1", "-fsanitize=address,undefined"])
            .arg(&probe_c)
            .arg("-o")
            .arg(&probe_exe)
            .output()
        {
            if out.status.success() {
                found = Some(candidate.clone());
                break;
            }
        }
    }
    let _ = fs::remove_file(&probe_c);
    let _ = fs::remove_file(&probe_exe);

    found.ok_or_else(|| {
        "no host C compiler with working `-fsanitize=address,undefined` runtime found".to_string()
    })
}

struct ExpectedLine {
    label: String,
    expected_repr: String,
    float_check: Option<(f64, f64)>,
}

impl ExpectedLine {
    fn matches(&self, actual: &str) -> bool {
        if let Some((exp_f, tol)) = self.float_check {
            if let Ok(got_f) = actual.trim().parse::<f64>() {
                return float_eq(exp_f, got_f, Some(tol));
            }
            return false;
        }
        actual.trim() == self.expected_repr
    }
}

fn c_param_decls(func: &Function) -> Result<String, String> {
    let mut parts = Vec::new();
    for p in &func.params {
        match &p.ty {
            SysType::Scalar(st) => parts.push(st.c_type().to_string()),
            SysType::RoSlice(st) => {
                parts.push(format!("const {} *", st.c_type()));
                parts.push("size_t".to_string());
            }
            SysType::MutSlice(st) => {
                parts.push(format!("{} *", st.c_type()));
                parts.push("size_t".to_string());
            }
            SysType::Arena => {
                parts.push("uint8_t *".to_string());
                parts.push("size_t".to_string());
            }
            other => {
                return Err(format!(
                    "unsupported ASan C param type `{}`",
                    other.display_name()
                ))
            }
        }
    }
    Ok(if parts.is_empty() {
        "void".to_string()
    } else {
        parts.join(", ")
    })
}

fn c_ret_decl(ret_ty: &SysType) -> Result<String, String> {
    match ret_ty {
        SysType::Void => Ok("void".to_string()),
        SysType::Scalar(st) => Ok(st.c_type().to_string()),
        SysType::Res(ScalarType::U64, ScalarType::U32) => Ok("fuzz_res_u64_u32".to_string()),
        other => Err(format!(
            "unsupported ASan C ret type `{}`",
            other.display_name()
        )),
    }
}

fn build_asan_c_harness(
    programs: &[GeneratedN2Program],
    merged_sys: &SysModule,
    interp: &SysRefInterp,
) -> Result<(String, Vec<ExpectedLine>, usize), String> {
    let mut c = String::new();
    c.push_str("#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\n");
    c.push_str("typedef struct { bool is_ok; uint64_t ok; uint32_t err; } fuzz_res_u64_u32;\n\n");

    for prog in programs {
        let func = merged_sys
            .functions
            .iter()
            .find(|f| f.name == prog.entry_fn)
            .ok_or_else(|| format!("missing fn `{}`", prog.entry_fn))?;
        let ret_s = c_ret_decl(&func.ret_type)?;
        let params_s = c_param_decls(func)?;
        c.push_str(&format!(
            "extern {ret_s} noesis_{}({params_s});\n",
            prog.entry_fn
        ));
    }

    c.push_str("\nint main(void) {\n");
    let mut expected = Vec::new();
    let mut executions = 0usize;

    for (pi, prog) in programs.iter().enumerate() {
        let func = merged_sys
            .functions
            .iter()
            .find(|f| f.name == prog.entry_fn)
            .unwrap();
        for (ti, args) in prog.test_inputs.iter().enumerate() {
            let outcome = interp.eval(merged_sys, &prog.entry_fn, args)?;
            executions += 1;

            c.push_str("  {\n");
            let mut call_args = Vec::new();
            let mut frees = Vec::new();

            for (ai, arg) in args.iter().enumerate() {
                let var = format!("a_{pi}_{ti}_{ai}");
                match arg {
                    FuzzArg::I8(v) => call_args.push(format!("(int8_t){v}")),
                    FuzzArg::I16(v) => call_args.push(format!("(int16_t){v}")),
                    FuzzArg::I32(v) => call_args.push(format!("(int32_t){v}")),
                    FuzzArg::I64(v) => call_args.push(format!("(int64_t){v}LL")),
                    FuzzArg::U8(v) => call_args.push(format!("(uint8_t){v}U")),
                    FuzzArg::U16(v) => call_args.push(format!("(uint16_t){v}U")),
                    FuzzArg::U32(v) => call_args.push(format!("(uint32_t){v}U")),
                    FuzzArg::U64(v) => call_args.push(format!("(uint64_t){v}ULL")),
                    FuzzArg::Usize(v) => call_args.push(format!("(size_t){v}ULL")),
                    FuzzArg::F32(v) => call_args.push(format!("(float){v:.9e}")),
                    FuzzArg::F64(v) => call_args.push(format!("(double){v:.17e}")),
                    FuzzArg::Bool(v) => {
                        call_args.push(if *v { "true" } else { "false" }.to_string())
                    }
                    FuzzArg::RoU8(v) | FuzzArg::MutU8(v) => {
                        let n = v.len();
                        c.push_str(&format!(
                            "    uint8_t *{var} = (uint8_t *)malloc({n} ? {n} : 1);\n"
                        ));
                        for (k, &val) in v.iter().enumerate() {
                            c.push_str(&format!("    {var}[{k}] = {val}U;\n"));
                        }
                        call_args.push(var.clone());
                        call_args.push(format!("(size_t){n}ULL"));
                        frees.push(var);
                    }
                    FuzzArg::RoU32(v) | FuzzArg::MutU32(v) => {
                        let n = v.len();
                        c.push_str(&format!(
                            "    uint32_t *{var} = (uint32_t *)malloc({n} ? {n} * sizeof(uint32_t) : 4);\n"
                        ));
                        for (k, &val) in v.iter().enumerate() {
                            c.push_str(&format!("    {var}[{k}] = {val}U;\n"));
                        }
                        call_args.push(var.clone());
                        call_args.push(format!("(size_t){n}ULL"));
                        frees.push(var);
                    }
                    FuzzArg::RoI32(v) | FuzzArg::MutI32(v) => {
                        let n = v.len();
                        c.push_str(&format!(
                            "    int32_t *{var} = (int32_t *)malloc({n} ? {n} * sizeof(int32_t) : 4);\n"
                        ));
                        for (k, &val) in v.iter().enumerate() {
                            c.push_str(&format!("    {var}[{k}] = {val};\n"));
                        }
                        call_args.push(var.clone());
                        call_args.push(format!("(size_t){n}ULL"));
                        frees.push(var);
                    }
                    FuzzArg::RoU64(v) | FuzzArg::MutU64(v) => {
                        let n = v.len();
                        c.push_str(&format!(
                            "    uint64_t *{var} = (uint64_t *)malloc({n} ? {n} * sizeof(uint64_t) : 8);\n"
                        ));
                        for (k, &val) in v.iter().enumerate() {
                            c.push_str(&format!("    {var}[{k}] = {val}ULL;\n"));
                        }
                        call_args.push(var.clone());
                        call_args.push(format!("(size_t){n}ULL"));
                        frees.push(var);
                    }
                    FuzzArg::RoI64(v) | FuzzArg::MutI64(v) => {
                        let n = v.len();
                        c.push_str(&format!(
                            "    int64_t *{var} = (int64_t *)malloc({n} ? {n} * sizeof(int64_t) : 8);\n"
                        ));
                        for (k, &val) in v.iter().enumerate() {
                            c.push_str(&format!("    {var}[{k}] = {val}LL;\n"));
                        }
                        call_args.push(var.clone());
                        call_args.push(format!("(size_t){n}ULL"));
                        frees.push(var);
                    }
                    FuzzArg::RoF32(v) | FuzzArg::MutF32(v) => {
                        let n = v.len();
                        c.push_str(&format!(
                            "    float *{var} = (float *)malloc({n} ? {n} * sizeof(float) : 4);\n"
                        ));
                        for (k, &val) in v.iter().enumerate() {
                            c.push_str(&format!("    {var}[{k}] = {val:.9e}f;\n"));
                        }
                        call_args.push(var.clone());
                        call_args.push(format!("(size_t){n}ULL"));
                        frees.push(var);
                    }
                    FuzzArg::RoF64(v) | FuzzArg::MutF64(v) => {
                        let n = v.len();
                        c.push_str(&format!(
                            "    double *{var} = (double *)malloc({n} ? {n} * sizeof(double) : 8);\n"
                        ));
                        for (k, &val) in v.iter().enumerate() {
                            c.push_str(&format!("    {var}[{k}] = {val:.17e};\n"));
                        }
                        call_args.push(var.clone());
                        call_args.push(format!("(size_t){n}ULL"));
                        frees.push(var);
                    }
                    FuzzArg::Arena(cap) => {
                        let alloc_sz = (*cap).max(64);
                        let padded = alloc_sz.div_ceil(64) * 64;
                        c.push_str(&format!(
                            "    void *{var}_raw = NULL;\n    if (posix_memalign(&{var}_raw, 64, {padded}) != 0) return 99;\n    memset({var}_raw, 0, {padded});\n    uint8_t *{var} = (uint8_t *){var}_raw;\n"
                        ));
                        call_args.push(var.clone());
                        call_args.push(format!("(size_t){cap}ULL"));
                        frees.push(var);
                    }
                }
            }

            let call_expr = format!("noesis_{}({})", prog.entry_fn, call_args.join(", "));
            let label = format!("{}[case {ti}]", prog.entry_fn);
            match (&func.ret_type, &outcome.ret) {
                (SysType::Scalar(ScalarType::U64), FuzzValue::U64(v)) => {
                    c.push_str(&format!("    uint64_t r = {call_expr};\n    printf(\"%llu\\n\", (unsigned long long)r);\n"));
                    expected.push(ExpectedLine {
                        label,
                        expected_repr: v.to_string(),
                        float_check: None,
                    });
                }
                (SysType::Scalar(ScalarType::I64), FuzzValue::I64(v)) => {
                    c.push_str(&format!(
                        "    int64_t r = {call_expr};\n    printf(\"%lld\\n\", (long long)r);\n"
                    ));
                    expected.push(ExpectedLine {
                        label,
                        expected_repr: v.to_string(),
                        float_check: None,
                    });
                }
                (SysType::Scalar(ScalarType::U32), FuzzValue::U32(v)) => {
                    c.push_str(&format!(
                        "    uint32_t r = {call_expr};\n    printf(\"%u\\n\", (unsigned)r);\n"
                    ));
                    expected.push(ExpectedLine {
                        label,
                        expected_repr: v.to_string(),
                        float_check: None,
                    });
                }
                (SysType::Scalar(ScalarType::F32), FuzzValue::F32(v)) => {
                    c.push_str(&format!(
                        "    float r = {call_expr};\n    printf(\"%.9e\\n\", (double)r);\n"
                    ));
                    expected.push(ExpectedLine {
                        label,
                        expected_repr: format!("{v:.9e}"),
                        float_check: Some((f64::from(*v), prog.float_tolerance.unwrap_or(1e-4))),
                    });
                }
                (SysType::Res(ScalarType::U64, ScalarType::U32), FuzzValue::ResOk(inner)) => {
                    let FuzzValue::U64(v) = **inner else {
                        return Err("expected ResOk(U64)".to_string());
                    };
                    c.push_str(&format!(
                        "    fuzz_res_u64_u32 r = {call_expr};\n    printf(\"%d:%llu:%u\\n\", r.is_ok ? 1 : 0, (unsigned long long)r.ok, (unsigned)r.err);\n"
                    ));
                    expected.push(ExpectedLine {
                        label,
                        expected_repr: format!("1:{v}:0"),
                        float_check: None,
                    });
                }
                (SysType::Res(ScalarType::U64, ScalarType::U32), FuzzValue::ResErr(inner)) => {
                    let FuzzValue::U32(e) = **inner else {
                        return Err("expected ResErr(U32)".to_string());
                    };
                    c.push_str(&format!(
                        "    fuzz_res_u64_u32 r = {call_expr};\n    printf(\"%d:%llu:%u\\n\", r.is_ok ? 1 : 0, (unsigned long long)r.ok, (unsigned)r.err);\n"
                    ));
                    expected.push(ExpectedLine {
                        label,
                        expected_repr: format!("0:0:{e}"),
                        float_check: None,
                    });
                }
                (SysType::Void, FuzzValue::Void) => {
                    c.push_str(&format!("    {call_expr};\n    printf(\"void\\n\");\n"));
                    expected.push(ExpectedLine {
                        label,
                        expected_repr: "void".to_string(),
                        float_check: None,
                    });
                }
                (rt, rv) => {
                    return Err(format!(
                        "unsupported ASan harness return combination: ret_ty={} val={rv:?}",
                        rt.display_name()
                    ));
                }
            }

            for f in frees {
                c.push_str(&format!("    free({f});\n"));
            }
            c.push_str("  }\n");
        }
    }

    c.push_str("  return 0;\n}\n");
    Ok((c, expected, executions))
}
