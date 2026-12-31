//! Tier-1 Sub-Millisecond Pure-Rust Native `x86_64` JIT Backend for Noesis `NIR`.
//!
//! Compiles validated [`NirModule`]s directly into W^X-protected in-memory
//! System V AMD64 machine code with **zero external dependencies**, **zero C compiler
//! subprocesses**, and **zero disk I/O**.
//!
//! ## Architecture
//! - [`memory`]: Linux `mmap` / `mprotect` / `munmap` W^X memory manager (`PROT_READ|PROT_EXEC`
//!   code pages + separate `PROT_READ` `.rodata` / `@Q8` pages).
//! - [`x86_64`]: Pure-Rust strongly-typed `x86_64` assembler with label backpatching & SSE2.
//! - [`abi`]: Exact System V AMD64 C-ABI matching `src/sys/codegen.rs` (slices, `arena`,
//!   `soa_ro`/`soa_mut`, `own<T>`, register/sret `res<T, E>`, `i128`/`u128`, stack args).
//! - [`lower`]: Direct single-pass `NIR -> x86_64` code generator & universal dynamic-call trampoline.
//! - [`runtime`]: Safe `extern "C"` Rust trampoline helpers for libm math, soft floats,
//!   `own<T>` allocator, and 128-bit integer ops.

pub mod abi;
pub mod lower;
pub mod memory;
pub mod runtime;
pub mod x86_64;

use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

use crate::is_sys_dialect;
use crate::jit::abi::{
    align_up, scalar_size, ArgLoc, EightbyteClass, FnAbi, ParamPassing, ResLayout, ReturnPassing,
    StructAbiClass,
};
use crate::jit::lower::{compile_nir_module, CompiledFunction};
use crate::jit::memory::ExecMemory;
use crate::nir::{lower_n1_module, lower_n2_module, NirModule, NirType};
use crate::parser::parse_noe;
use crate::sys::ast::ScalarType;
use crate::sys::{parse_sys_noe, verify_sys_module};

/// Errors produced during JIT compilation or dynamic invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JitError {
    /// Failed to parse, verify, or validate the input module.
    Validation(String),
    /// Unsupported target platform or NIR feature.
    Compile(String),
    /// Requested function name does not exist in the compiled module.
    FunctionNotFound(String),
    /// Dynamic invocation argument count or type mismatch.
    AbiMismatch(String),
}

impl fmt::Display for JitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(msg) => write!(f, "JIT validation error: {msg}"),
            Self::Compile(msg) => write!(f, "JIT compile error: {msg}"),
            Self::FunctionNotFound(name) => write!(f, "JIT function `{name}` not found"),
            Self::AbiMismatch(msg) => write!(f, "JIT ABI mismatch: {msg}"),
        }
    }
}

impl std::error::Error for JitError {}

/// Metadata describing a single compiled function inside a [`JitModule`].
#[derive(Debug, Clone)]
pub struct JitFunctionMeta {
    pub name: String,
    pub code_offset: usize,
    pub code_size: usize,
    pub params: Vec<NirType>,
    pub ret_type: NirType,
    pub abi: FnAbi,
}

impl From<CompiledFunction> for JitFunctionMeta {
    fn from(cf: CompiledFunction) -> Self {
        Self {
            name: cf.name,
            code_offset: cf.code_offset,
            code_size: cf.code_size,
            params: cf.params,
            ret_type: cf.ret_type,
            abi: cf.abi,
        }
    }
}

/// Typed argument passed to [`JitModule::call_dynamic`] and typed call helpers.
#[derive(Debug, Clone, PartialEq)]
pub enum JitArg {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    I128(i128),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    U128(u128),
    Usize(usize),
    F16(u16),
    BF16(u16),
    F32(f32),
    F64(f64),
    Bool(bool),
    /// Read-only linear slice `(ptr, len)` for `ro<T>`.
    RoSlice {
        ptr: *const u8,
        len: usize,
    },
    /// Mutable linear slice `(ptr, len)` for `mut<T>`.
    MutSlice {
        ptr: *mut u8,
        len: usize,
    },
    /// Linear bump-allocation arena buffer `(ptr, len)` for `arena`.
    Arena {
        ptr: *mut u8,
        len: usize,
    },
    /// Owned heap buffer `(ptr, len)` for `own<T>`.
    Own {
        ptr: *mut u8,
        len: usize,
    },
    /// Columnar SoA table `(col_ptrs, len)` for `soa_ro<S>` / `soa_mut<S>`.
    Soa {
        cols: Vec<*const u8>,
        len: usize,
    },
    /// Algebraic `res<T, E>` value passed by value.
    Res {
        is_ok: bool,
        ok: Box<JitValue>,
        err: Box<JitValue>,
    },
}

impl JitArg {
    /// Creates a [`JitArg::RoSlice`] from a Rust shared slice `&[T]`.
    pub fn ro_slice<T>(slice: &[T]) -> Self {
        Self::RoSlice {
            ptr: slice.as_ptr() as *const u8,
            len: slice.len(),
        }
    }

    /// Creates a [`JitArg::MutSlice`] from a Rust exclusive slice `&mut [T]`.
    pub fn mut_slice<T>(slice: &mut [T]) -> Self {
        Self::MutSlice {
            ptr: slice.as_mut_ptr() as *mut u8,
            len: slice.len(),
        }
    }

    /// Creates a [`JitArg::Arena`] from a mutable byte backing buffer.
    pub fn arena(buf: &mut [u8]) -> Self {
        Self::Arena {
            ptr: buf.as_mut_ptr(),
            len: buf.len(),
        }
    }

    /// Creates a [`JitArg::Soa`] from column pointers and shared row length.
    pub fn soa(cols: Vec<*const u8>, len: usize) -> Self {
        Self::Soa { cols, len }
    }

    /// Creates a [`JitArg::Res`] holding `Ok(val)`.
    pub fn res_ok(val: JitValue) -> Self {
        Self::Res {
            is_ok: true,
            ok: Box::new(val),
            err: Box::new(JitValue::U64(0)),
        }
    }

    /// Creates a [`JitArg::Res`] holding `Err(err)`.
    pub fn res_err(err: JitValue) -> Self {
        Self::Res {
            is_ok: false,
            ok: Box::new(JitValue::U64(0)),
            err: Box::new(err),
        }
    }
}

/// Typed value returned from [`JitModule::call_dynamic`].
#[derive(Debug, Clone, PartialEq)]
pub enum JitValue {
    Void,
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    I128(i128),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    U128(u128),
    Usize(usize),
    F16(u16),
    BF16(u16),
    F32(f32),
    F64(f64),
    Bool(bool),
    ResOk(Box<JitValue>),
    ResErr(Box<JitValue>),
    Own { ptr: *mut u8, len: usize },
}

impl JitValue {
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I8(v) => Some(i64::from(v)),
            Self::I16(v) => Some(i64::from(v)),
            Self::I32(v) => Some(i64::from(v)),
            Self::I64(v) => Some(v),
            Self::U8(v) => Some(i64::from(v)),
            Self::U16(v) => Some(i64::from(v)),
            Self::U32(v) => Some(i64::from(v)),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::Usize(v) => i64::try_from(v).ok(),
            Self::Bool(b) => Some(i64::from(b)),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::Usize(v) => Some(v as u64),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            Self::Bool(b) => Some(u64::from(b)),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F64(v) => Some(v),
            Self::F32(v) => Some(f64::from(v)),
            _ => None,
        }
    }
}

impl fmt::Display for JitValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Void => write!(f, "void"),
            Self::I8(v) => write!(f, "{v}"),
            Self::I16(v) => write!(f, "{v}"),
            Self::I32(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::I128(v) => write!(f, "{v}"),
            Self::U8(v) => write!(f, "{v}"),
            Self::U16(v) => write!(f, "{v}"),
            Self::U32(v) => write!(f, "{v}"),
            Self::U64(v) => write!(f, "{v}"),
            Self::U128(v) => write!(f, "{v}"),
            Self::Usize(v) => write!(f, "{v}"),
            Self::F16(bits) => write!(f, "0x{bits:04x}f16"),
            Self::BF16(bits) => write!(f, "0x{bits:04x}bf16"),
            Self::F32(v) => write!(f, "{v}"),
            Self::F64(v) => write!(f, "{v}"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::ResOk(v) => write!(f, "ok({v})"),
            Self::ResErr(e) => write!(f, "err({e})"),
            Self::Own { ptr, len } => write!(f, "own({ptr:p}, len={len})"),
        }
    }
}

/// Output register capture block filled by the universal System V AMD64 trampoline.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct DynRetRegs {
    rax: u64,
    rdx: u64,
    xmm0: u64,
    xmm1: u64,
}

type DynTrampolineFn = unsafe extern "C" fn(
    fn_ptr: *const u8,
    gp_args: *const u64,
    xmm_args: *const u64,
    stk_args: *const u64,
    stk_count: usize,
    ret_out: *mut DynRetRegs,
);

/// Compiled in-memory native x86_64 JIT module backed by W^X-protected [`ExecMemory`].
pub struct JitModule {
    memory: ExecMemory,
    functions: Vec<JitFunctionMeta>,
    fn_index: HashMap<String, usize>,
    entry_idx: Option<usize>,
    dyn_trampoline_offset: usize,
    /// Wall-clock JIT compilation time in microseconds (pure `NIR -> x86_64` + W^X finalize).
    pub compile_time_us: u64,
    /// Exact number of emitted native machine-code bytes.
    pub code_bytes: usize,
    /// Exact number of emitted read-only `.rodata` bytes (e.g. `@Q8` weight tables).
    pub rodata_bytes: usize,
}

impl JitModule {
    /// Compiles a validated [`NirModule`] directly into W^X-safe native x86_64 machine code.
    pub fn compile(module: &NirModule) -> Result<Self, JitError> {
        let t0 = Instant::now();
        let compiled = compile_nir_module(module).map_err(JitError::Compile)?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        let code_bytes = compiled.memory.code_len();
        let rodata_bytes = compiled.memory.rodata_len();
        let functions: Vec<JitFunctionMeta> = compiled
            .functions
            .into_iter()
            .map(JitFunctionMeta::from)
            .collect();
        let entry_idx = module
            .entry
            .map(|i| i as usize)
            .filter(|&i| i < functions.len())
            .or_else(|| (!functions.is_empty()).then_some(0));

        Ok(Self {
            memory: compiled.memory,
            functions,
            fn_index: compiled.fn_index,
            entry_idx,
            dyn_trampoline_offset: compiled.dyn_trampoline_offset,
            compile_time_us: elapsed_us,
            code_bytes,
            rodata_bytes,
        })
    }

    /// Parses, formally verifies (`!N2` bounds & alias prover), lowers to NIR,
    /// and JIT-compiles a `.noe` source string directly to native x86_64 machine code.
    pub fn compile_source(src: &str) -> Result<Self, JitError> {
        let nir = if is_sys_dialect(src) {
            let sys_mod = parse_sys_noe(src).map_err(|e| JitError::Validation(e.to_string()))?;
            verify_sys_module(&sys_mod).map_err(|e| JitError::Validation(e.to_string()))?;
            lower_n2_module(&sys_mod).map_err(JitError::Validation)?
        } else {
            let n1_mod = parse_noe(src).map_err(|e| JitError::Validation(e.to_string()))?;
            lower_n1_module(&n1_mod).map_err(JitError::Validation)?
        };
        Self::compile(&nir)
    }

    /// Looks up the executable System V AMD64 C-ABI function pointer for `fn_name`.
    ///
    /// The returned pointer remains valid for the lifetime of `&self` and matches the
    /// exact C-ABI of `src/sys/codegen.rs`, so callers may transmute it directly to
    /// `unsafe extern "C" fn(...)`.
    pub fn lookup_ptr(&self, fn_name: &str) -> Option<*const u8> {
        let &idx = self.fn_index.get(fn_name)?;
        self.memory.entry_ptr(self.functions[idx].code_offset)
    }

    /// Alias for [`Self::lookup_ptr`]: retrieves the raw executable System V AMD64 C-ABI
    /// function pointer for `name`, if present.
    pub fn fn_ptr(&self, name: &str) -> Option<*const u8> {
        self.lookup_ptr(name)
    }

    /// Safely invokes a Stage-0 compiler C-ABI entrypoint with signature
    /// `fn(ro<u8>, mut<u8>, arena) -> i64` directly via its native function pointer
    /// `(src_ptr, src_len, out_ptr, out_len, arena_ptr, arena_len) -> i64`.
    ///
    /// Verifies exact NIR parameter and return types before calling so no ABI mismatch
    /// can occur.
    pub fn call_compiler_entry(
        &self,
        fn_name: &str,
        src: &[u8],
        out: &mut [u8],
        arena: &mut [u8],
    ) -> Result<i64, JitError> {
        let &idx = self
            .fn_index
            .get(fn_name)
            .ok_or_else(|| JitError::FunctionNotFound(fn_name.to_string()))?;
        let meta = &self.functions[idx];
        let expected_params = [
            NirType::RoSlice(ScalarType::U8),
            NirType::MutSlice(ScalarType::U8),
            NirType::Arena,
        ];
        if meta.params.as_slice() != expected_params
            || meta.ret_type != NirType::Scalar(ScalarType::I64)
        {
            return Err(JitError::AbiMismatch(format!(
                "function `{fn_name}` does not match compiler entry ABI `(ro<u8>, mut<u8>, arena) -> i64`"
            )));
        }
        let raw_ptr = self
            .memory
            .entry_ptr(meta.code_offset)
            .ok_or_else(|| JitError::FunctionNotFound(fn_name.to_string()))?;
        type CompilerEntryFn =
            unsafe extern "C" fn(*const u8, usize, *mut u8, usize, *mut u8, usize) -> i64;
        // SAFETY: `raw_ptr` points to W^X-finalized System V AMD64 machine code owned by
        // `self.memory`, and we verified exact `(ro<u8>, mut<u8>, arena) -> i64` C-ABI parity
        // (`RDI=src_ptr, RSI=src_len, RDX=out_ptr, RCX=out_len, R8=arena_ptr, R9=arena_len`).
        let ret = unsafe {
            let f: CompilerEntryFn = std::mem::transmute(raw_ptr);
            f(
                src.as_ptr(),
                src.len(),
                out.as_mut_ptr(),
                out.len(),
                arena.as_mut_ptr(),
                arena.len(),
            )
        };
        Ok(ret)
    }

    /// Compilation latency in microseconds.
    pub fn compile_time_us(&self) -> u64 {
        self.compile_time_us
    }

    /// Emitted machine code size in bytes.
    pub fn code_bytes(&self) -> usize {
        self.code_bytes
    }

    /// Emitted `.rodata` size in bytes.
    pub fn rodata_bytes(&self) -> usize {
        self.rodata_bytes
    }

    /// Total page-aligned virtual memory mapped for this module.
    pub fn mapped_bytes(&self) -> usize {
        self.memory.mapped_bytes()
    }

    /// Returns metadata for `fn_name`, if present.
    pub fn function_meta(&self, fn_name: &str) -> Option<&JitFunctionMeta> {
        let &idx = self.fn_index.get(fn_name)?;
        self.functions.get(idx)
    }

    /// Lists all compiled function names in module order.
    pub fn function_names(&self) -> Vec<&str> {
        self.functions.iter().map(|f| f.name.as_str()).collect()
    }

    /// Returns the default entry function name, if any.
    pub fn entry_name(&self) -> Option<&str> {
        self.entry_idx
            .and_then(|idx| self.functions.get(idx))
            .map(|f| f.name.as_str())
    }

    /// Invokes any compiled function dynamically using typed [`JitArg`]s and returns a [`JitValue`].
    pub fn call_dynamic(&self, fn_name: &str, args: &[JitArg]) -> Result<JitValue, JitError> {
        let &idx = self
            .fn_index
            .get(fn_name)
            .ok_or_else(|| JitError::FunctionNotFound(fn_name.to_string()))?;
        let meta = &self.functions[idx];
        let fn_ptr = self
            .memory
            .entry_ptr(meta.code_offset)
            .ok_or_else(|| JitError::FunctionNotFound(fn_name.to_string()))?;
        let tramp_ptr = self
            .memory
            .entry_ptr(self.dyn_trampoline_offset)
            .ok_or_else(|| JitError::Compile("missing dynamic trampoline".to_string()))?;

        if args.len() != meta.params.len() {
            return Err(JitError::AbiMismatch(format!(
                "function `{fn_name}` expects {} arg(s), got {}",
                meta.params.len(),
                args.len()
            )));
        }

        let mut gp_args = [0u64; 6];
        let mut xmm_args = [0u64; 8];
        let mut stk_args = vec![0u64; align_up(meta.abi.stack_arg_bytes, 8) / 8];
        let mut sret_buf = [0u64; 8]; // 64 bytes suffices for every `res<T, E>` (max 48 B)

        if meta.abi.has_sret {
            gp_args[0] = sret_buf.as_mut_ptr() as u64;
        }

        let place_word =
            |loc: ArgLoc, word: u64, gp: &mut [u64; 6], xmm: &mut [u64; 8], stk: &mut [u64]| {
                match loc {
                    ArgLoc::GpReg(g) => gp[g as usize] = word,
                    ArgLoc::XmmReg(x) => xmm[x as usize] = word,
                    ArgLoc::Stack(off) => stk[off / 8] = word,
                }
            };

        for (i, (arg, (param_ty, passing))) in args
            .iter()
            .zip(meta.params.iter().zip(meta.abi.params.iter()))
            .enumerate()
        {
            match (param_ty, passing, arg) {
                (NirType::Scalar(ty), ParamPassing::Scalar { loc, .. }, a) => {
                    let word = encode_scalar_arg(*ty, a).map_err(|e| {
                        JitError::AbiMismatch(format!("arg #{i} of `{fn_name}`: {e}"))
                    })?;
                    place_word(*loc, word, &mut gp_args, &mut xmm_args, &mut stk_args);
                }
                (NirType::Scalar(ty), ParamPassing::Int128 { lo, hi }, a) => {
                    let bits: u128 = match (*ty, a) {
                        (ScalarType::I128, JitArg::I128(v)) => *v as u128,
                        (ScalarType::U128, JitArg::U128(v)) => *v,
                        _ => {
                            return Err(JitError::AbiMismatch(format!(
                                "arg #{i} of `{fn_name}` expects `{}`",
                                ty.name()
                            )));
                        }
                    };
                    place_word(*lo, bits as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                    place_word(
                        *hi,
                        (bits >> 64) as u64,
                        &mut gp_args,
                        &mut xmm_args,
                        &mut stk_args,
                    );
                }
                (
                    NirType::RoSlice(_),
                    ParamPassing::SlicePair { ptr, len },
                    JitArg::RoSlice { ptr: p, len: l },
                ) => {
                    place_word(*ptr, *p as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                    place_word(*len, *l as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                }
                (
                    NirType::MutSlice(_),
                    ParamPassing::SlicePair { ptr, len },
                    JitArg::MutSlice { ptr: p, len: l },
                ) => {
                    place_word(*ptr, *p as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                    place_word(*len, *l as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                }
                (
                    NirType::Arena,
                    ParamPassing::SlicePair { ptr, len },
                    JitArg::Arena { ptr: p, len: l },
                ) => {
                    place_word(*ptr, *p as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                    place_word(*len, *l as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                }
                (
                    NirType::Own(_),
                    ParamPassing::OwnPair { ptr, len },
                    JitArg::Own { ptr: p, len: l },
                ) => {
                    place_word(*ptr, *p as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                    place_word(*len, *l as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                }
                (
                    NirType::SoaRo(_) | NirType::SoaMut(_),
                    ParamPassing::SoaCols { col_ptrs, len },
                    JitArg::Soa { cols, len: l },
                ) => {
                    if cols.len() != col_ptrs.len() {
                        return Err(JitError::AbiMismatch(format!(
                            "arg #{i} of `{fn_name}` expects {} SoA columns, got {}",
                            col_ptrs.len(),
                            cols.len()
                        )));
                    }
                    for (&loc, &cptr) in col_ptrs.iter().zip(cols.iter()) {
                        place_word(loc, cptr as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                    }
                    place_word(*len, *l as u64, &mut gp_args, &mut xmm_args, &mut stk_args);
                }
                (
                    NirType::Res(_, _),
                    ParamPassing::ResRegs { layout, locs },
                    JitArg::Res { is_ok, ok, err },
                ) => {
                    let bytes = pack_res_bytes(*layout, *is_ok, ok, err)?;
                    for (eb_idx, &(_, loc)) in locs.iter().enumerate() {
                        let mut word_bytes = [0u8; 8];
                        word_bytes.copy_from_slice(&bytes[eb_idx * 8..(eb_idx + 1) * 8]);
                        place_word(
                            loc,
                            u64::from_le_bytes(word_bytes),
                            &mut gp_args,
                            &mut xmm_args,
                            &mut stk_args,
                        );
                    }
                }
                (
                    NirType::Res(_, _),
                    ParamPassing::ResStack { layout, stack_off },
                    JitArg::Res { is_ok, ok, err },
                ) => {
                    let bytes = pack_res_bytes(*layout, *is_ok, ok, err)?;
                    let qwords = align_up(layout.size, 8) / 8;
                    for q in 0..qwords {
                        let mut wb = [0u8; 8];
                        wb.copy_from_slice(&bytes[q * 8..(q + 1) * 8]);
                        stk_args[(stack_off / 8) + q] = u64::from_le_bytes(wb);
                    }
                }
                _ => {
                    return Err(JitError::AbiMismatch(format!(
                        "arg #{i} of `{fn_name}` expects `{}`",
                        param_ty.display_name()
                    )));
                }
            }
        }

        let mut ret_regs = DynRetRegs::default();
        unsafe {
            let trampoline: DynTrampolineFn = std::mem::transmute(tramp_ptr);
            trampoline(
                fn_ptr,
                gp_args.as_ptr(),
                xmm_args.as_ptr(),
                stk_args.as_ptr(),
                stk_args.len(),
                &mut ret_regs,
            );
        }

        Ok(decode_return(
            &meta.ret_type,
            meta.abi.ret,
            &ret_regs,
            &sret_buf,
        ))
    }

    /// Invokes `fn_name` and extracts an `i64` result (accepts any signed/unsigned integer <= 64-bit).
    pub fn call_i64(&self, fn_name: &str, args: &[JitArg]) -> Result<i64, JitError> {
        let val = self.call_dynamic(fn_name, args)?;
        val.as_i64().ok_or_else(|| {
            JitError::AbiMismatch(format!(
                "function `{fn_name}` returned `{val}`, expected i64-compatible integer"
            ))
        })
    }

    /// Invokes `fn_name` and extracts a `u64` result (accepts any integer <= 64-bit).
    pub fn call_u64(&self, fn_name: &str, args: &[JitArg]) -> Result<u64, JitError> {
        let val = self.call_dynamic(fn_name, args)?;
        val.as_u64().ok_or_else(|| {
            JitError::AbiMismatch(format!(
                "function `{fn_name}` returned `{val}`, expected u64-compatible integer"
            ))
        })
    }

    /// Invokes `fn_name` and extracts an `f64` result (widens `f32` if needed).
    pub fn call_f64(&self, fn_name: &str, args: &[JitArg]) -> Result<f64, JitError> {
        let val = self.call_dynamic(fn_name, args)?;
        val.as_f64().ok_or_else(|| {
            JitError::AbiMismatch(format!(
                "function `{fn_name}` returned `{val}`, expected f64"
            ))
        })
    }

    /// Invokes `fn_name` and extracts an `f32` result.
    pub fn call_f32(&self, fn_name: &str, args: &[JitArg]) -> Result<f32, JitError> {
        let val = self.call_dynamic(fn_name, args)?;
        val.as_f32().ok_or_else(|| {
            JitError::AbiMismatch(format!(
                "function `{fn_name}` returned `{val}`, expected f32"
            ))
        })
    }
}

fn encode_scalar_arg(expected: ScalarType, arg: &JitArg) -> Result<u64, String> {
    match (expected, arg) {
        (ScalarType::I8, JitArg::I8(v)) => Ok(i64::from(*v) as u64),
        (ScalarType::I16, JitArg::I16(v)) => Ok(i64::from(*v) as u64),
        (ScalarType::I32, JitArg::I32(v)) => Ok(i64::from(*v) as u64),
        (ScalarType::I64, JitArg::I64(v)) => Ok(*v as u64),
        (ScalarType::U8, JitArg::U8(v)) => Ok(u64::from(*v)),
        (ScalarType::U16, JitArg::U16(v)) => Ok(u64::from(*v)),
        (ScalarType::U32, JitArg::U32(v)) => Ok(u64::from(*v)),
        (ScalarType::U64, JitArg::U64(v)) => Ok(*v),
        (ScalarType::Usize, JitArg::Usize(v)) => Ok(*v as u64),
        (ScalarType::F16, JitArg::F16(b)) => Ok(u64::from(*b)),
        (ScalarType::BF16, JitArg::BF16(b)) => Ok(u64::from(*b)),
        (ScalarType::F32, JitArg::F32(v)) => Ok(u64::from(v.to_bits())),
        (ScalarType::F64, JitArg::F64(v)) => Ok(v.to_bits()),
        (ScalarType::Bool, JitArg::Bool(b)) => Ok(u64::from(*b)),
        _ => Err(format!("expected `{}`", expected.name())),
    }
}

fn write_value_to_bytes(
    buf: &mut [u8],
    off: usize,
    ty: ScalarType,
    val: &JitValue,
) -> Result<(), JitError> {
    let sz = scalar_size(ty);
    let dst = &mut buf[off..off + sz];
    match (ty, val) {
        (ScalarType::I8, JitValue::I8(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::I16, JitValue::I16(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::I32, JitValue::I32(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::I64, JitValue::I64(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::I128, JitValue::I128(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::U8, JitValue::U8(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::U16, JitValue::U16(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::U32, JitValue::U32(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::U64, JitValue::U64(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::U128, JitValue::U128(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::Usize, JitValue::Usize(v)) => dst.copy_from_slice(&(*v as u64).to_le_bytes()),
        (ScalarType::F16, JitValue::F16(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::BF16, JitValue::BF16(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::F32, JitValue::F32(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::F64, JitValue::F64(v)) => dst.copy_from_slice(&v.to_le_bytes()),
        (ScalarType::Bool, JitValue::Bool(v)) => dst[0] = u8::from(*v),
        _ => {
            return Err(JitError::AbiMismatch(format!(
                "res payload `{val}` does not match `{}`",
                ty.name()
            )));
        }
    }
    Ok(())
}

fn read_value_from_bytes(buf: &[u8], off: usize, ty: ScalarType) -> JitValue {
    match ty {
        ScalarType::I8 => JitValue::I8(buf[off] as i8),
        ScalarType::I16 => JitValue::I16(i16::from_le_bytes([buf[off], buf[off + 1]])),
        ScalarType::I32 => JitValue::I32(i32::from_le_bytes(buf[off..off + 4].try_into().unwrap())),
        ScalarType::I64 => JitValue::I64(i64::from_le_bytes(buf[off..off + 8].try_into().unwrap())),
        ScalarType::I128 => {
            JitValue::I128(i128::from_le_bytes(buf[off..off + 16].try_into().unwrap()))
        }
        ScalarType::U8 => JitValue::U8(buf[off]),
        ScalarType::U16 => JitValue::U16(u16::from_le_bytes([buf[off], buf[off + 1]])),
        ScalarType::U32 => JitValue::U32(u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())),
        ScalarType::U64 => JitValue::U64(u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())),
        ScalarType::U128 => {
            JitValue::U128(u128::from_le_bytes(buf[off..off + 16].try_into().unwrap()))
        }
        ScalarType::Usize => {
            JitValue::Usize(u64::from_le_bytes(buf[off..off + 8].try_into().unwrap()) as usize)
        }
        ScalarType::F16 => JitValue::F16(u16::from_le_bytes([buf[off], buf[off + 1]])),
        ScalarType::BF16 => JitValue::BF16(u16::from_le_bytes([buf[off], buf[off + 1]])),
        ScalarType::F32 => JitValue::F32(f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())),
        ScalarType::F64 => JitValue::F64(f64::from_le_bytes(buf[off..off + 8].try_into().unwrap())),
        ScalarType::Bool => JitValue::Bool(buf[off] != 0),
    }
}

fn pack_res_bytes(
    layout: ResLayout,
    is_ok: bool,
    ok: &JitValue,
    err: &JitValue,
) -> Result<Vec<u8>, JitError> {
    let mut buf = vec![0u8; align_up(layout.size, 8)];
    buf[layout.off_is_ok] = u8::from(is_ok);
    if is_ok {
        write_value_to_bytes(&mut buf, layout.off_ok, layout.ok_ty, ok)?;
    } else {
        write_value_to_bytes(&mut buf, layout.off_err, layout.err_ty, err)?;
    }
    Ok(buf)
}

fn decode_res_bytes(layout: ResLayout, buf: &[u8]) -> JitValue {
    let is_ok = buf[layout.off_is_ok] != 0;
    if is_ok {
        JitValue::ResOk(Box::new(read_value_from_bytes(
            buf,
            layout.off_ok,
            layout.ok_ty,
        )))
    } else {
        JitValue::ResErr(Box::new(read_value_from_bytes(
            buf,
            layout.off_err,
            layout.err_ty,
        )))
    }
}

fn decode_return(
    ret_ty: &NirType,
    passing: ReturnPassing,
    regs: &DynRetRegs,
    sret_buf: &[u64; 8],
) -> JitValue {
    match (ret_ty, passing) {
        (_, ReturnPassing::Void) => JitValue::Void,
        (NirType::Scalar(s), ReturnPassing::GpScalar(_)) => match s {
            ScalarType::I8 => JitValue::I8(regs.rax as i8),
            ScalarType::I16 => JitValue::I16(regs.rax as i16),
            ScalarType::I32 => JitValue::I32(regs.rax as i32),
            ScalarType::I64 => JitValue::I64(regs.rax as i64),
            ScalarType::U8 => JitValue::U8(regs.rax as u8),
            ScalarType::U16 => JitValue::U16(regs.rax as u16),
            ScalarType::U32 => JitValue::U32(regs.rax as u32),
            ScalarType::U64 => JitValue::U64(regs.rax),
            ScalarType::Usize => JitValue::Usize(regs.rax as usize),
            ScalarType::F16 => JitValue::F16(regs.rax as u16),
            ScalarType::BF16 => JitValue::BF16(regs.rax as u16),
            ScalarType::Bool => JitValue::Bool((regs.rax & 1) != 0),
            _ => JitValue::U64(regs.rax),
        },
        (NirType::Scalar(ScalarType::F32), ReturnPassing::SseScalar(_)) => {
            JitValue::F32(f32::from_bits(regs.xmm0 as u32))
        }
        (NirType::Scalar(ScalarType::F64), ReturnPassing::SseScalar(_)) => {
            JitValue::F64(f64::from_bits(regs.xmm0))
        }
        (NirType::Scalar(ScalarType::I128), ReturnPassing::Int128) => {
            JitValue::I128((u128::from(regs.rax) | (u128::from(regs.rdx) << 64)) as i128)
        }
        (NirType::Scalar(ScalarType::U128), ReturnPassing::Int128) => {
            JitValue::U128(u128::from(regs.rax) | (u128::from(regs.rdx) << 64))
        }
        (NirType::Own(_), ReturnPassing::OwnPair) => JitValue::Own {
            ptr: regs.rax as *mut u8,
            len: regs.rdx as usize,
        },
        (NirType::Res(_, _), ReturnPassing::ResRegs(layout)) => {
            let StructAbiClass::Regs { count, classes } = layout.abi_class else {
                unreachable!();
            };
            let mut buf = [0u8; 16];
            let mut gp_i = 0usize;
            let mut xmm_i = 0usize;
            for (eb_idx, &cls) in classes[..usize::from(count)].iter().enumerate() {
                let word = match cls {
                    EightbyteClass::Integer => {
                        let w = if gp_i == 0 { regs.rax } else { regs.rdx };
                        gp_i += 1;
                        w
                    }
                    EightbyteClass::Sse => {
                        let w = if xmm_i == 0 { regs.xmm0 } else { regs.xmm1 };
                        xmm_i += 1;
                        w
                    }
                };
                buf[eb_idx * 8..(eb_idx + 1) * 8].copy_from_slice(&word.to_le_bytes());
            }
            decode_res_bytes(layout, &buf)
        }
        (NirType::Res(_, _), ReturnPassing::ResSret(layout)) => {
            let mut buf = [0u8; 64];
            for (q, &w) in sret_buf.iter().enumerate() {
                buf[q * 8..(q + 1) * 8].copy_from_slice(&w.to_le_bytes());
            }
            decode_res_bytes(layout, &buf)
        }
        _ => JitValue::Void,
    }
}
