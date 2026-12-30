//! Miri-Grade Dynamic UB-Checking `NIR` Interpreter (`UbOracle`).
//!
//! Executes unified `!N2` and `!N1` [`NirModule`]s instruction-by-instruction on top of
//! [`AbstractMemory`], verifying every memory load/store, SIMD vector access, `@Q8` cell
//! lookup, linear `own<T>` lifecycle, `arena_alloc`/`split_mut` disjointness invariant,
//! `ro<T>`/`mut<T>`/`soa_*` provenance & alignment rule, `bool` byte validity, and
//! vector-clock concurrency happens-before order.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::ir::{sanitize_f64, Value};
use crate::nir::ir::{
    BlockId, NirBinOp, NirConst, NirFunction, NirInst, NirLoopKind, NirModule, NirOperand,
    NirTerminator, NirType, NirUnaryOp, ValueId,
};
use crate::parallel::atomic::MemOrder;
use crate::sys::ast::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, CmpOp, ScalarType,
    SimdBinOp, SimdCmpOp, SimdReduceOp,
};
use crate::ub_oracle::memory::{
    scalar_byte_size, scalar_natural_align, AbstractMemory, AllocId, AllocationKind, AtomicId,
    AtomicRmwOp, InitState, MemUbFault, Perm, TagId, ThreadId, UbAuditReport, UbEvent, UbKind,
};

/// Structural/invocation error from [`UbOracle`] (distinct from dynamic [`UbEvent`]s).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UbOracleError(pub String);

impl fmt::Display for UbOracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "noesis ub_oracle error: {}", self.0)
    }
}

impl std::error::Error for UbOracleError {}

/// Configuration parameters for [`UbOracle`].
#[derive(Debug, Clone)]
pub struct UbOracleConfig {
    /// Maximum instruction steps allowed per evaluation (guards against infinite loops).
    pub fuel_limit: u64,
    /// Maximum call-frame recursion depth.
    pub max_call_depth: usize,
    /// When `false` (strict Miri default), `own_alloc` bytes begin as `InitState::Uninit`
    /// so reading before writing catches [`UbKind::UninitializedRead`].
    /// When `true`, models the runtime `calloc` zero-initialization hardening layer.
    pub zero_init_own_alloc: bool,
    /// Halt execution immediately after recording the first UB event (default `true`).
    pub stop_on_first_ub: bool,
    /// Automatically run per-iteration vector-clock race detection on `par_for` loops.
    pub check_par_for_races: bool,
}

impl Default for UbOracleConfig {
    fn default() -> Self {
        Self {
            fuel_limit: 50_000_000,
            max_call_depth: 256,
            zero_init_own_alloc: false,
            stop_on_first_ub: true,
            check_par_for_races: true,
        }
    }
}

/// Strictly typed scalar value covering all 16 Noesis `!N2` scalar types.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OracleScalar {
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
    Usize(u64),
    /// Raw IEEE-754 binary16 bit pattern.
    F16(u16),
    /// Raw BFloat16 bit pattern.
    BF16(u16),
    F32(f32),
    F64(f64),
    Bool(bool),
}

impl OracleScalar {
    pub fn ty(self) -> ScalarType {
        match self {
            Self::I8(_) => ScalarType::I8,
            Self::I16(_) => ScalarType::I16,
            Self::I32(_) => ScalarType::I32,
            Self::I64(_) => ScalarType::I64,
            Self::I128(_) => ScalarType::I128,
            Self::U8(_) => ScalarType::U8,
            Self::U16(_) => ScalarType::U16,
            Self::U32(_) => ScalarType::U32,
            Self::U64(_) => ScalarType::U64,
            Self::U128(_) => ScalarType::U128,
            Self::Usize(_) => ScalarType::Usize,
            Self::F16(_) => ScalarType::F16,
            Self::BF16(_) => ScalarType::BF16,
            Self::F32(_) => ScalarType::F32,
            Self::F64(_) => ScalarType::F64,
            Self::Bool(_) => ScalarType::Bool,
        }
    }

    pub fn zero(ty: ScalarType) -> Self {
        match ty {
            ScalarType::I8 => Self::I8(0),
            ScalarType::I16 => Self::I16(0),
            ScalarType::I32 => Self::I32(0),
            ScalarType::I64 => Self::I64(0),
            ScalarType::I128 => Self::I128(0),
            ScalarType::U8 => Self::U8(0),
            ScalarType::U16 => Self::U16(0),
            ScalarType::U32 => Self::U32(0),
            ScalarType::U64 => Self::U64(0),
            ScalarType::U128 => Self::U128(0),
            ScalarType::Usize => Self::Usize(0),
            ScalarType::F16 => Self::F16(0),
            ScalarType::BF16 => Self::BF16(0),
            ScalarType::F32 => Self::F32(0.0),
            ScalarType::F64 => Self::F64(0.0),
            ScalarType::Bool => Self::Bool(false),
        }
    }

    pub fn from_const(c: NirConst) -> Self {
        match c {
            NirConst::I8(v) => Self::I8(v),
            NirConst::I16(v) => Self::I16(v),
            NirConst::I32(v) => Self::I32(v),
            NirConst::I64(v) => Self::I64(v),
            NirConst::I128(v) => Self::I128(v),
            NirConst::U8(v) => Self::U8(v),
            NirConst::U16(v) => Self::U16(v),
            NirConst::U32(v) => Self::U32(v),
            NirConst::U64(v) => Self::U64(v),
            NirConst::U128(v) => Self::U128(v),
            NirConst::Usize(v) => Self::Usize(v),
            NirConst::F16(v) => Self::F16(v),
            NirConst::BF16(v) => Self::BF16(v),
            NirConst::F32(v) => Self::F32(v),
            NirConst::F64(v) => Self::F64(v),
            NirConst::Bool(v) => Self::Bool(v),
        }
    }

    pub fn to_le_bytes(self) -> Vec<u8> {
        match self {
            Self::I8(v) => v.to_le_bytes().to_vec(),
            Self::I16(v) => v.to_le_bytes().to_vec(),
            Self::I32(v) => v.to_le_bytes().to_vec(),
            Self::I64(v) => v.to_le_bytes().to_vec(),
            Self::I128(v) => v.to_le_bytes().to_vec(),
            Self::U8(v) => v.to_le_bytes().to_vec(),
            Self::U16(v) => v.to_le_bytes().to_vec(),
            Self::U32(v) => v.to_le_bytes().to_vec(),
            Self::U64(v) => v.to_le_bytes().to_vec(),
            Self::U128(v) => v.to_le_bytes().to_vec(),
            Self::Usize(v) => v.to_le_bytes().to_vec(),
            Self::F16(v) => v.to_le_bytes().to_vec(),
            Self::BF16(v) => v.to_le_bytes().to_vec(),
            Self::F32(v) => v.to_le_bytes().to_vec(),
            Self::F64(v) => v.to_le_bytes().to_vec(),
            Self::Bool(v) => vec![u8::from(v)],
        }
    }

    /// Decodes little-endian bytes into an [`OracleScalar`], rejecting invalid `bool` bytes (`∉ {0, 1}`).
    pub fn from_le_bytes(ty: ScalarType, bytes: &[u8]) -> Result<Self, UbKind> {
        match ty {
            ScalarType::I8 => Ok(Self::I8(i8::from_le_bytes([bytes[0]]))),
            ScalarType::I16 => Ok(Self::I16(i16::from_le_bytes(
                bytes[..2].try_into().unwrap(),
            ))),
            ScalarType::I32 => Ok(Self::I32(i32::from_le_bytes(
                bytes[..4].try_into().unwrap(),
            ))),
            ScalarType::I64 => Ok(Self::I64(i64::from_le_bytes(
                bytes[..8].try_into().unwrap(),
            ))),
            ScalarType::I128 => Ok(Self::I128(i128::from_le_bytes(
                bytes[..16].try_into().unwrap(),
            ))),
            ScalarType::U8 => Ok(Self::U8(bytes[0])),
            ScalarType::U16 => Ok(Self::U16(u16::from_le_bytes(
                bytes[..2].try_into().unwrap(),
            ))),
            ScalarType::U32 => Ok(Self::U32(u32::from_le_bytes(
                bytes[..4].try_into().unwrap(),
            ))),
            ScalarType::U64 => Ok(Self::U64(u64::from_le_bytes(
                bytes[..8].try_into().unwrap(),
            ))),
            ScalarType::U128 => Ok(Self::U128(u128::from_le_bytes(
                bytes[..16].try_into().unwrap(),
            ))),
            ScalarType::Usize => Ok(Self::Usize(u64::from_le_bytes(
                bytes[..8].try_into().unwrap(),
            ))),
            ScalarType::F16 => Ok(Self::F16(u16::from_le_bytes(
                bytes[..2].try_into().unwrap(),
            ))),
            ScalarType::BF16 => Ok(Self::BF16(u16::from_le_bytes(
                bytes[..2].try_into().unwrap(),
            ))),
            ScalarType::F32 => Ok(Self::F32(f32::from_le_bytes(
                bytes[..4].try_into().unwrap(),
            ))),
            ScalarType::F64 => Ok(Self::F64(f64::from_le_bytes(
                bytes[..8].try_into().unwrap(),
            ))),
            ScalarType::Bool => match bytes[0] {
                0 => Ok(Self::Bool(false)),
                1 => Ok(Self::Bool(true)),
                _ => Err(UbKind::InvalidBool),
            },
        }
    }

    pub fn as_usize(self) -> Option<usize> {
        match self {
            Self::Usize(v) | Self::U64(v) => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::U16(v) => Some(usize::from(v)),
            Self::U8(v) => Some(usize::from(v)),
            _ => None,
        }
    }

    pub fn as_u64(self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) | Self::Usize(v) => Some(v),
            Self::Bool(b) => Some(u64::from(b)),
            _ => None,
        }
    }

    pub fn as_i64(self) -> Option<i64> {
        match self {
            Self::I8(v) => Some(i64::from(v)),
            Self::I16(v) => Some(i64::from(v)),
            Self::I32(v) => Some(i64::from(v)),
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32(self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(v),
            Self::F32(v) => Some(f64::from(v)),
            _ => None,
        }
    }

    pub fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    fn is_nonzero_int(self) -> bool {
        match self {
            Self::I8(v) => v != 0,
            Self::I16(v) => v != 0,
            Self::I32(v) => v != 0,
            Self::I64(v) => v != 0,
            Self::I128(v) => v != 0,
            Self::U8(v) => v != 0,
            Self::U16(v) => v != 0,
            Self::U32(v) => v != 0,
            Self::U64(v) | Self::Usize(v) => v != 0,
            Self::U128(v) => v != 0,
            Self::Bool(b) => b,
            _ => false,
        }
    }

    fn mask_from_bool(mask_elem: ScalarType, pred: bool) -> Self {
        match mask_elem {
            ScalarType::I8 => Self::I8(if pred { -1 } else { 0 }),
            ScalarType::I16 => Self::I16(if pred { -1 } else { 0 }),
            ScalarType::I32 => Self::I32(if pred { -1 } else { 0 }),
            ScalarType::I64 => Self::I64(if pred { -1 } else { 0 }),
            other => Self::zero(other),
        }
    }
}

/// Trait enabling zero-boilerplate slice conversion to/from [`OracleArg`] and [`OracleEvalOutput`].
pub trait ScalarPod: Copy + 'static {
    const SCALAR_TYPE: ScalarType;
    fn write_le(self, out: &mut Vec<u8>);
    fn read_le(bytes: &[u8]) -> Self;
}

macro_rules! impl_scalar_pod {
    ($rust_ty:ty, $st:expr, $size:expr) => {
        impl ScalarPod for $rust_ty {
            const SCALAR_TYPE: ScalarType = $st;
            fn write_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn read_le(bytes: &[u8]) -> Self {
                <$rust_ty>::from_le_bytes(bytes[..$size].try_into().unwrap())
            }
        }
    };
}

impl_scalar_pod!(i8, ScalarType::I8, 1);
impl_scalar_pod!(i16, ScalarType::I16, 2);
impl_scalar_pod!(i32, ScalarType::I32, 4);
impl_scalar_pod!(i64, ScalarType::I64, 8);
impl_scalar_pod!(i128, ScalarType::I128, 16);
impl_scalar_pod!(u8, ScalarType::U8, 1);
impl_scalar_pod!(u16, ScalarType::U16, 2);
impl_scalar_pod!(u32, ScalarType::U32, 4);
impl_scalar_pod!(u64, ScalarType::U64, 8);
impl_scalar_pod!(u128, ScalarType::U128, 16);
impl_scalar_pod!(f32, ScalarType::F32, 4);
impl_scalar_pod!(f64, ScalarType::F64, 8);

impl ScalarPod for usize {
    const SCALAR_TYPE: ScalarType = ScalarType::Usize;
    fn write_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self as u64).to_le_bytes());
    }
    fn read_le(bytes: &[u8]) -> Self {
        u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize
    }
}

impl ScalarPod for bool {
    const SCALAR_TYPE: ScalarType = ScalarType::Bool;
    fn write_le(self, out: &mut Vec<u8>) {
        out.push(u8::from(self));
    }
    fn read_le(bytes: &[u8]) -> Self {
        bytes[0] != 0
    }
}

/// Typed argument passed to [`UbOracle::eval_function`] / [`UbOracle::check_module_with_inputs`].
#[derive(Debug, Clone)]
pub enum OracleArg {
    Scalar(OracleScalar),
    Vec {
        elem: ScalarType,
        lanes: Vec<OracleScalar>,
    },
    RoSlice {
        elem: ScalarType,
        bytes: Vec<u8>,
        required_align: usize,
        base_addr: Option<usize>,
    },
    MutSlice {
        elem: ScalarType,
        bytes: Vec<u8>,
        required_align: usize,
        base_addr: Option<usize>,
    },
    /// Raw shadow-byte slice allowing partially uninitialized bytes, invalid `bool` bytes,
    /// or misaligned virtual addresses for adversarial UB oracle tests.
    RawSlice {
        elem: ScalarType,
        states: Vec<InitState>,
        is_mut: bool,
        required_align: usize,
        base_addr: Option<usize>,
    },
    /// Deliberately aliases the backing `AllocId` of an earlier slice argument (`existing_arg_index`)
    /// to test dynamic `noalias` / `AliasingViolation` enforcement.
    AliasedSlice {
        existing_arg_index: usize,
        is_mut: bool,
    },
    Arena {
        len: usize,
        base_addr: Option<usize>,
    },
    SoaRo {
        schema: String,
        cols: Vec<(String, ScalarType, Vec<u8>)>,
        len: usize,
        col_addrs: Option<Vec<usize>>,
    },
    SoaMut {
        schema: String,
        cols: Vec<(String, ScalarType, Vec<u8>)>,
        len: usize,
        col_addrs: Option<Vec<usize>>,
    },
    Own {
        elem: ScalarType,
        bytes: Vec<u8>,
        align: usize,
    },
    Res {
        is_ok: bool,
        ok: OracleScalar,
        err: OracleScalar,
    },
}

impl OracleArg {
    pub fn i8(v: i8) -> Self {
        Self::Scalar(OracleScalar::I8(v))
    }
    pub fn i16(v: i16) -> Self {
        Self::Scalar(OracleScalar::I16(v))
    }
    pub fn i32(v: i32) -> Self {
        Self::Scalar(OracleScalar::I32(v))
    }
    pub fn i64(v: i64) -> Self {
        Self::Scalar(OracleScalar::I64(v))
    }
    pub fn i128(v: i128) -> Self {
        Self::Scalar(OracleScalar::I128(v))
    }
    pub fn u8(v: u8) -> Self {
        Self::Scalar(OracleScalar::U8(v))
    }
    pub fn u16(v: u16) -> Self {
        Self::Scalar(OracleScalar::U16(v))
    }
    pub fn u32(v: u32) -> Self {
        Self::Scalar(OracleScalar::U32(v))
    }
    pub fn u64(v: u64) -> Self {
        Self::Scalar(OracleScalar::U64(v))
    }
    pub fn u128(v: u128) -> Self {
        Self::Scalar(OracleScalar::U128(v))
    }
    pub fn usize(v: usize) -> Self {
        Self::Scalar(OracleScalar::Usize(v as u64))
    }
    pub fn f16_bits(bits: u16) -> Self {
        Self::Scalar(OracleScalar::F16(bits))
    }
    pub fn bf16_bits(bits: u16) -> Self {
        Self::Scalar(OracleScalar::BF16(bits))
    }
    pub fn f32(v: f32) -> Self {
        Self::Scalar(OracleScalar::F32(v))
    }
    pub fn f64(v: f64) -> Self {
        Self::Scalar(OracleScalar::F64(v))
    }
    pub fn bool(v: bool) -> Self {
        Self::Scalar(OracleScalar::Bool(v))
    }

    pub fn ro_slice<T: ScalarPod>(slice: &[T]) -> Self {
        let mut bytes = Vec::with_capacity(slice.len() * scalar_byte_size(T::SCALAR_TYPE));
        for &v in slice {
            v.write_le(&mut bytes);
        }
        Self::RoSlice {
            elem: T::SCALAR_TYPE,
            bytes,
            required_align: scalar_natural_align(T::SCALAR_TYPE),
            base_addr: None,
        }
    }

    pub fn mut_slice<T: ScalarPod>(slice: &[T]) -> Self {
        let mut bytes = Vec::with_capacity(slice.len() * scalar_byte_size(T::SCALAR_TYPE));
        for &v in slice {
            v.write_le(&mut bytes);
        }
        Self::MutSlice {
            elem: T::SCALAR_TYPE,
            bytes,
            required_align: scalar_natural_align(T::SCALAR_TYPE),
            base_addr: None,
        }
    }

    pub fn mut_slice_aligned<T: ScalarPod>(
        slice: &[T],
        required_align: usize,
        base_addr: Option<usize>,
    ) -> Self {
        let mut bytes = Vec::with_capacity(slice.len() * scalar_byte_size(T::SCALAR_TYPE));
        for &v in slice {
            v.write_le(&mut bytes);
        }
        Self::MutSlice {
            elem: T::SCALAR_TYPE,
            bytes,
            required_align,
            base_addr,
        }
    }

    pub fn ro_slice_aligned<T: ScalarPod>(
        slice: &[T],
        required_align: usize,
        base_addr: Option<usize>,
    ) -> Self {
        let mut bytes = Vec::with_capacity(slice.len() * scalar_byte_size(T::SCALAR_TYPE));
        for &v in slice {
            v.write_le(&mut bytes);
        }
        Self::RoSlice {
            elem: T::SCALAR_TYPE,
            bytes,
            required_align,
            base_addr,
        }
    }

    pub fn arena(len: usize) -> Self {
        Self::Arena {
            len,
            base_addr: None,
        }
    }

    pub fn arena_at(len: usize, base_addr: usize) -> Self {
        Self::Arena {
            len,
            base_addr: Some(base_addr),
        }
    }
}

/// Typed value returned from [`UbOracle::eval_function`].
#[derive(Debug, Clone, PartialEq)]
pub enum OracleValue {
    Void,
    Scalar(OracleScalar),
    Vec {
        elem: ScalarType,
        lanes: Vec<OracleScalar>,
    },
    ResOk(OracleScalar),
    ResErr(OracleScalar),
    Own {
        alloc_id: AllocId,
        elem_ty: ScalarType,
        len: usize,
        bytes: Vec<u8>,
    },
    Reflex(Value),
}

impl OracleValue {
    pub fn as_scalar(&self) -> Option<OracleScalar> {
        match *self {
            Self::Scalar(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        self.as_scalar().and_then(OracleScalar::as_u64)
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_scalar().and_then(OracleScalar::as_i64)
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_scalar().and_then(OracleScalar::as_usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        self.as_scalar().and_then(OracleScalar::as_f32)
    }

    pub fn as_f64(&self) -> Option<f64> {
        self.as_scalar().and_then(OracleScalar::as_f64)
    }

    pub fn as_bool(&self) -> Option<bool> {
        self.as_scalar().and_then(OracleScalar::as_bool)
    }

    pub fn is_res_ok(&self) -> bool {
        matches!(self, Self::ResOk(_))
    }

    pub fn res_ok_scalar(&self) -> Option<OracleScalar> {
        match *self {
            Self::ResOk(s) => Some(s),
            _ => None,
        }
    }

    pub fn res_err_scalar(&self) -> Option<OracleScalar> {
        match *self {
            Self::ResErr(s) => Some(s),
            _ => None,
        }
    }
}

/// Result of executing a function under [`UbOracle`], containing the return value,
/// mutated output slices, and the full [`UbAuditReport`].
#[derive(Debug, Clone)]
pub struct OracleEvalOutput {
    pub value: OracleValue,
    pub mut_outputs: BTreeMap<usize, Vec<u8>>,
    pub soa_outputs: BTreeMap<(usize, String), Vec<u8>>,
    pub report: UbAuditReport,
}

impl OracleEvalOutput {
    /// Decodes the final bytes of mutable slice argument `param_idx` as a `Vec<T>`.
    pub fn output_slice<T: ScalarPod>(&self, param_idx: usize) -> Option<Vec<T>> {
        let raw = self.mut_outputs.get(&param_idx)?;
        let sz = scalar_byte_size(T::SCALAR_TYPE);
        if raw.len() % sz != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(raw.len() / sz);
        for chunk in raw.chunks_exact(sz) {
            out.push(T::read_le(chunk));
        }
        Some(out)
    }

    /// Decodes the final bytes of a mutable SoA column `(param_idx, field)` as a `Vec<T>`.
    pub fn output_soa_col<T: ScalarPod>(&self, param_idx: usize, field: &str) -> Option<Vec<T>> {
        let raw = self.soa_outputs.get(&(param_idx, field.to_string()))?;
        let sz = scalar_byte_size(T::SCALAR_TYPE);
        if raw.len() % sz != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(raw.len() / sz);
        for chunk in raw.chunks_exact(sz) {
            out.push(T::read_le(chunk));
        }
        Some(out)
    }

    /// Returns `Ok(self)` iff `report.is_clean()`, else `Err(report.ub_events)`.
    pub fn into_clean_result(self) -> Result<Self, Vec<UbEvent>> {
        if self.report.is_clean() {
            Ok(self)
        } else {
            Err(self.report.ub_events)
        }
    }
}

/// Miri-grade dynamic UB-checking `NIR` interpreter.
#[derive(Debug, Clone, Default)]
pub struct UbOracle {
    pub config: UbOracleConfig,
}

impl UbOracle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: UbOracleConfig) -> Self {
        Self { config }
    }

    pub fn with_fuel(mut self, fuel_limit: u64) -> Self {
        self.config.fuel_limit = fuel_limit;
        self
    }

    pub fn with_zero_init_own_alloc(mut self, zero_init: bool) -> Self {
        self.config.zero_init_own_alloc = zero_init;
        self
    }

    /// Executes `fn_name` inside `module` with `args`, performing Miri-grade UB verification
    /// on every instruction and returning the value, mutated output buffers, and [`UbAuditReport`].
    pub fn eval_function(
        &self,
        module: &NirModule,
        fn_name: &str,
        args: &[OracleArg],
    ) -> Result<OracleEvalOutput, UbOracleError> {
        let func = module
            .function(fn_name)
            .ok_or_else(|| UbOracleError(format!("function `{fn_name}` not found in NirModule")))?;
        if args.len() != func.params.len() {
            return Err(UbOracleError(format!(
                "function `{fn_name}` expects {} arguments, got {}",
                func.params.len(),
                args.len()
            )));
        }

        let mut mem = AbstractMemory::new();
        let mut report = UbAuditReport::default();
        let mut entry_vals: Vec<RtVal> = Vec::with_capacity(args.len());
        let mut arg_primary_tags: Vec<Option<TagId>> = vec![None; args.len()];
        let mut mut_track: Vec<(usize, AllocId)> = Vec::new();
        let mut soa_track: Vec<(usize, String, AllocId)> = Vec::new();
        let mut noalias_caps: Vec<(TagId, bool)> = Vec::new();

        for (idx, (param, arg)) in func.params.iter().zip(args.iter()).enumerate() {
            match (&param.ty, arg) {
                (NirType::Scalar(expected_st), OracleArg::Scalar(sc)) => {
                    if sc.ty() != *expected_st {
                        return Err(UbOracleError(format!(
                            "param #{idx} expects `{}`, got `{}`",
                            expected_st.name(),
                            sc.ty().name()
                        )));
                    }
                    entry_vals.push(RtVal::Scalar(*sc));
                }
                (NirType::Vec(exp_elem, exp_lanes), OracleArg::Vec { elem, lanes }) => {
                    if elem != exp_elem || lanes.len() != usize::from(*exp_lanes) {
                        return Err(UbOracleError(format!(
                            "param #{idx} expects vec<{}, {exp_lanes}>",
                            exp_elem.name()
                        )));
                    }
                    entry_vals.push(RtVal::SimdVec {
                        elem: *elem,
                        lanes: lanes.clone(),
                    });
                }
                (
                    NirType::RoSlice(exp_elem),
                    OracleArg::RoSlice {
                        elem,
                        bytes,
                        required_align,
                        base_addr,
                    },
                ) => {
                    if elem != exp_elem {
                        return Err(UbOracleError(format!(
                            "param #{idx} expects ro<{}>, got ro<{}>",
                            exp_elem.name(),
                            elem.name()
                        )));
                    }
                    let elem_sz = scalar_byte_size(*elem);
                    let (_aid, tid) = mem.alloc_caller_init(
                        AllocationKind::CallerRo,
                        bytes,
                        *required_align,
                        *base_addr,
                        Perm::ReadOnly,
                    );
                    arg_primary_tags[idx] = Some(tid);
                    noalias_caps.push((tid, false));
                    entry_vals.push(RtVal::Slice {
                        tag: tid,
                        elem: *elem,
                        elem_len: bytes.len() / elem_sz,
                    });
                }
                (
                    NirType::MutSlice(exp_elem),
                    OracleArg::MutSlice {
                        elem,
                        bytes,
                        required_align,
                        base_addr,
                    },
                ) => {
                    if elem != exp_elem {
                        return Err(UbOracleError(format!(
                            "param #{idx} expects mut<{}>, got mut<{}>",
                            exp_elem.name(),
                            elem.name()
                        )));
                    }
                    let elem_sz = scalar_byte_size(*elem);
                    let (aid, tid) = mem.alloc_caller_init(
                        AllocationKind::CallerMut,
                        bytes,
                        *required_align,
                        *base_addr,
                        Perm::ReadWrite,
                    );
                    arg_primary_tags[idx] = Some(tid);
                    mut_track.push((idx, aid));
                    noalias_caps.push((tid, true));
                    entry_vals.push(RtVal::Slice {
                        tag: tid,
                        elem: *elem,
                        elem_len: bytes.len() / elem_sz,
                    });
                }
                (
                    NirType::RoSlice(exp_elem) | NirType::MutSlice(exp_elem),
                    OracleArg::RawSlice {
                        elem,
                        states,
                        is_mut,
                        required_align,
                        base_addr,
                    },
                ) => {
                    if elem != exp_elem {
                        return Err(UbOracleError(format!(
                            "param #{idx} raw slice element mismatch: expected {}, got {}",
                            exp_elem.name(),
                            elem.name()
                        )));
                    }
                    let elem_sz = scalar_byte_size(*elem);
                    let perm = if *is_mut {
                        Perm::ReadWrite
                    } else {
                        Perm::ReadOnly
                    };
                    let kind = if *is_mut {
                        AllocationKind::CallerMut
                    } else {
                        AllocationKind::CallerRo
                    };
                    let (aid, tid) = mem.alloc_raw_states(
                        kind,
                        states.clone(),
                        *required_align,
                        *base_addr,
                        perm,
                        false,
                    );
                    arg_primary_tags[idx] = Some(tid);
                    if *is_mut {
                        mut_track.push((idx, aid));
                    }
                    noalias_caps.push((tid, *is_mut));
                    entry_vals.push(RtVal::Slice {
                        tag: tid,
                        elem: *elem,
                        elem_len: states.len() / elem_sz,
                    });
                }
                (
                    NirType::RoSlice(exp_elem) | NirType::MutSlice(exp_elem),
                    OracleArg::AliasedSlice {
                        existing_arg_index,
                        is_mut,
                    },
                ) => {
                    let prev_tag = arg_primary_tags
                        .get(*existing_arg_index)
                        .and_then(|o| *o)
                        .ok_or_else(|| {
                            UbOracleError(format!(
                                "param #{idx} AliasedSlice references invalid earlier arg #{existing_arg_index}"
                            ))
                        })?;
                    let tid = mem
                        .mint_caller_alias_tag(prev_tag, *is_mut)
                        .ok_or_else(|| UbOracleError("failed to mint alias tag".to_string()))?;
                    let tag_info = mem.tag(tid).unwrap();
                    let elem_sz = scalar_byte_size(*exp_elem);
                    arg_primary_tags[idx] = Some(tid);
                    if *is_mut {
                        mut_track.push((idx, tag_info.alloc_id));
                    }
                    noalias_caps.push((tid, *is_mut));
                    entry_vals.push(RtVal::Slice {
                        tag: tid,
                        elem: *exp_elem,
                        elem_len: tag_info.len / elem_sz,
                    });
                }
                (NirType::Arena, OracleArg::Arena { len, base_addr }) => {
                    let (_aid, tid) = mem.alloc_caller_uninit(
                        AllocationKind::CallerArena,
                        *len,
                        1,
                        *base_addr,
                        Perm::ReadWrite,
                    );
                    arg_primary_tags[idx] = Some(tid);
                    noalias_caps.push((tid, true));
                    entry_vals.push(RtVal::Arena { tag: tid });
                }
                (
                    NirType::SoaRo(exp_schema),
                    OracleArg::SoaRo {
                        schema,
                        cols,
                        len,
                        col_addrs,
                    },
                ) => {
                    if schema != exp_schema {
                        return Err(UbOracleError(format!(
                            "param #{idx} expects soa_ro<{exp_schema}>, got soa_ro<{schema}>"
                        )));
                    }
                    let schema_align = module
                        .schema(schema)
                        .and_then(|s| s.align)
                        .map(usize::from)
                        .unwrap_or(1);
                    let mut col_map = BTreeMap::new();
                    for (ci, (fname, fty, fbytes)) in cols.iter().enumerate() {
                        let req_align = schema_align.max(scalar_natural_align(*fty));
                        let addr_ov = col_addrs.as_ref().and_then(|v| v.get(ci).copied());
                        let (_aid, tid) = mem.alloc_caller_init(
                            AllocationKind::CallerSoa,
                            fbytes,
                            req_align,
                            addr_ov,
                            Perm::ReadOnly,
                        );
                        noalias_caps.push((tid, false));
                        col_map.insert(fname.clone(), (tid, *fty));
                    }
                    entry_vals.push(RtVal::Soa {
                        schema: schema.clone(),
                        cols: col_map,
                        len: *len,
                    });
                }
                (
                    NirType::SoaMut(exp_schema),
                    OracleArg::SoaMut {
                        schema,
                        cols,
                        len,
                        col_addrs,
                    },
                ) => {
                    if schema != exp_schema {
                        return Err(UbOracleError(format!(
                            "param #{idx} expects soa_mut<{exp_schema}>, got soa_mut<{schema}>"
                        )));
                    }
                    let schema_align = module
                        .schema(schema)
                        .and_then(|s| s.align)
                        .map(usize::from)
                        .unwrap_or(1);
                    let mut col_map = BTreeMap::new();
                    for (ci, (fname, fty, fbytes)) in cols.iter().enumerate() {
                        let req_align = schema_align.max(scalar_natural_align(*fty));
                        let addr_ov = col_addrs.as_ref().and_then(|v| v.get(ci).copied());
                        let (aid, tid) = mem.alloc_caller_init(
                            AllocationKind::CallerSoa,
                            fbytes,
                            req_align,
                            addr_ov,
                            Perm::ReadWrite,
                        );
                        soa_track.push((idx, fname.clone(), aid));
                        noalias_caps.push((tid, true));
                        col_map.insert(fname.clone(), (tid, *fty));
                    }
                    entry_vals.push(RtVal::Soa {
                        schema: schema.clone(),
                        cols: col_map,
                        len: *len,
                    });
                }
                (NirType::Own(exp_elem), OracleArg::Own { elem, bytes, align }) => {
                    if elem != exp_elem {
                        return Err(UbOracleError(format!(
                            "param #{idx} expects own<{}>, got own<{}>",
                            exp_elem.name(),
                            elem.name()
                        )));
                    }
                    let elem_sz = scalar_byte_size(*elem);
                    let req_align = (*align).max(scalar_natural_align(*elem));
                    let states: Vec<InitState> =
                        bytes.iter().copied().map(InitState::Init).collect();
                    let (_aid, tid) = mem.alloc_raw_states(
                        AllocationKind::OwnedHeap,
                        states,
                        req_align,
                        None,
                        Perm::Owned,
                        true,
                    );
                    mem.allocs_created += 1;
                    arg_primary_tags[idx] = Some(tid);
                    noalias_caps.push((tid, true));
                    entry_vals.push(RtVal::Own {
                        tag: tid,
                        elem: *elem,
                        elem_len: bytes.len() / elem_sz,
                    });
                }
                (NirType::Res(ok_ty, err_ty), OracleArg::Res { is_ok, ok, err }) => {
                    if ok.ty() != *ok_ty || err.ty() != *err_ty {
                        return Err(UbOracleError(format!(
                            "param #{idx} expects res<{}, {}>",
                            ok_ty.name(),
                            err_ty.name()
                        )));
                    }
                    entry_vals.push(RtVal::Res {
                        is_ok: *is_ok,
                        ok: *ok,
                        err: *err,
                    });
                }
                (expected, got) => {
                    return Err(UbOracleError(format!(
                        "param #{idx} type mismatch: expected `{}`, got `{got:?}`",
                        expected.display_name()
                    )));
                }
            }
        }

        // Check entry-boundary `noalias` invariant across caller capability arguments!
        if let Err(fault) = mem.check_call_noalias(&noalias_caps, "entry") {
            report.ub_events.push(UbEvent {
                kind: fault.kind,
                function: fn_name.to_string(),
                block: Some(BlockId(0)),
                inst_index: None,
                alloc_id: fault.alloc_id,
                byte_offset: fault.byte_offset,
                message: fault.message,
            });
            return Ok(OracleEvalOutput {
                value: OracleValue::Void,
                mut_outputs: BTreeMap::new(),
                soa_outputs: BTreeMap::new(),
                report,
            });
        }

        let mut engine = EvalEngine {
            module,
            config: &self.config,
            mem: &mut mem,
            report: &mut report,
        };

        let ret_val = engine.exec_function(func, entry_vals, 0)?;

        // Extract returned `own<T>` allocation if any (excluded from leak check).
        let (returned_alloc, oracle_val) = match ret_val {
            Some(RtVal::Own {
                tag,
                elem,
                elem_len,
            }) => {
                let tag_info = engine.mem.tag(tag);
                if let Some(ti) = tag_info {
                    let bytes = engine
                        .mem
                        .snapshot_allocation_bytes(ti.alloc_id)
                        .unwrap_or_default();
                    (
                        Some(ti.alloc_id),
                        OracleValue::Own {
                            alloc_id: ti.alloc_id,
                            elem_ty: elem,
                            len: elem_len,
                            bytes,
                        },
                    )
                } else {
                    (None, OracleValue::Void)
                }
            }
            Some(v) => (None, v.into_oracle_value()?),
            None => (None, OracleValue::Void),
        };

        // Leak check: verify `allocs_live_at_exit == 0` for all non-returned `own<T>` allocations!
        let leaks = engine.mem.find_leaked_allocs(returned_alloc);
        engine.report.allocs_created = engine.mem.allocs_created;
        engine.report.allocs_freed = engine.mem.allocs_freed;
        engine.report.atomic_ops_checked = engine.mem.atomic_ops_checked;
        engine.report.allocs_live_at_exit = leaks.len();

        if !leaks.is_empty()
            && (!self.config.stop_on_first_ub || engine.report.ub_events.is_empty())
        {
            for aid in leaks {
                engine.report.ub_events.push(UbEvent {
                    kind: UbKind::MemoryLeak,
                    function: fn_name.to_string(),
                    block: None,
                    inst_index: None,
                    alloc_id: Some(aid),
                    byte_offset: None,
                    message: format!(
                        "memory leak: `own<T>` allocation #{} was never freed or returned before exit",
                        aid.0
                    ),
                });
            }
        }

        let mut mut_outputs = BTreeMap::new();
        for (pidx, aid) in mut_track {
            if let Some(bytes) = engine.mem.snapshot_allocation_bytes(aid) {
                mut_outputs.insert(pidx, bytes);
            }
        }
        let mut soa_outputs = BTreeMap::new();
        for (pidx, fname, aid) in soa_track {
            if let Some(bytes) = engine.mem.snapshot_allocation_bytes(aid) {
                soa_outputs.insert((pidx, fname), bytes);
            }
        }

        Ok(OracleEvalOutput {
            value: oracle_val,
            mut_outputs,
            soa_outputs,
            report,
        })
    }

    /// Primary verification entry point checking `fn_name` inside `module` on concrete `inputs`.
    pub fn check_module_with_inputs(
        &self,
        module: &NirModule,
        fn_name: &str,
        inputs: &[OracleArg],
    ) -> Result<OracleEvalOutput, UbOracleError> {
        self.eval_function(module, fn_name, inputs)
    }

    /// Evaluates a `!N1` reflex capsule [`NirModule`] through the UB-checking interpreter,
    /// returning `(Value, UbAuditReport)`.
    pub fn eval_reflex(
        &self,
        module: &NirModule,
        inputs: &[f64],
    ) -> Result<(Value, UbAuditReport), UbOracleError> {
        let entry = module
            .entry_function()
            .ok_or_else(|| UbOracleError("module has no entry function".to_string()))?;
        let args: Vec<OracleArg> = inputs
            .iter()
            .map(|&x| {
                let v = if entry.total_arith {
                    sanitize_f64(x)
                } else {
                    x
                };
                OracleArg::f64(v)
            })
            .collect();
        let out = self.eval_function(module, &entry.name, &args)?;
        let val = match out.value {
            OracleValue::Reflex(v) => v,
            OracleValue::Scalar(OracleScalar::F64(x)) => Value::Scalar(x),
            OracleValue::Void => Value::Scalar(0.0),
            other => {
                return Err(UbOracleError(format!(
                    "unexpected reflex return value `{other:?}`"
                )));
            }
        };
        Ok((val, out.report))
    }
}

// ============================================================================
// Concurrent Schedule & Atomic Vector-Clock Session
// ============================================================================

/// Multi-threaded concurrency testing session over [`AbstractMemory`], allowing exact
/// interleaving of non-atomic loads/stores, ordered atomics (`relaxed`/`acq_rel`/`seq_cst`),
/// thread forks/joins, and `NirModule` kernel invocations under vector-clock race checking.
#[derive(Debug, Clone)]
pub struct ConcurrentOracleSession {
    pub mem: AbstractMemory,
    pub report: UbAuditReport,
}

impl Default for ConcurrentOracleSession {
    fn default() -> Self {
        Self::new()
    }
}

impl ConcurrentOracleSession {
    pub fn new() -> Self {
        let mut mem = AbstractMemory::new();
        mem.enable_concurrency();
        Self {
            mem,
            report: UbAuditReport::default(),
        }
    }

    pub fn main_thread(&self) -> ThreadId {
        ThreadId(0)
    }

    pub fn fork(&mut self, parent: ThreadId) -> ThreadId {
        self.mem.fork_thread(parent)
    }

    pub fn join(&mut self, parent: ThreadId, child: ThreadId) {
        self.mem.join_thread(parent, child);
    }

    pub fn create_shared_buffer<T: ScalarPod>(&mut self, initial: &[T]) -> (AllocId, TagId) {
        let mut bytes = Vec::with_capacity(initial.len() * scalar_byte_size(T::SCALAR_TYPE));
        for &v in initial {
            v.write_le(&mut bytes);
        }
        self.mem.alloc_caller_init(
            AllocationKind::CallerMut,
            &bytes,
            scalar_natural_align(T::SCALAR_TYPE),
            None,
            Perm::ReadWrite,
        )
    }

    pub fn create_atomic(&mut self, initial: u64) -> AtomicId {
        self.mem.create_atomic(initial)
    }

    pub fn thread_store<T: ScalarPod>(&mut self, tid: ThreadId, tag: TagId, idx: usize, val: T) {
        self.mem.set_current_thread(tid);
        let elem_sz = scalar_byte_size(T::SCALAR_TYPE);
        let elem_al = scalar_natural_align(T::SCALAR_TYPE);
        let mut buf = Vec::with_capacity(elem_sz);
        val.write_le(&mut buf);
        self.report.stores_checked += 1;
        if let Err(fault) = self.mem.store_bytes(tag, idx * elem_sz, &buf, elem_al) {
            self.report.ub_events.push(UbEvent {
                kind: fault.kind,
                function: format!("thread#{}", tid.0),
                block: None,
                inst_index: None,
                alloc_id: fault.alloc_id,
                byte_offset: fault.byte_offset,
                message: fault.message,
            });
        }
    }

    pub fn thread_load<T: ScalarPod>(
        &mut self,
        tid: ThreadId,
        tag: TagId,
        idx: usize,
    ) -> Option<T> {
        self.mem.set_current_thread(tid);
        let elem_sz = scalar_byte_size(T::SCALAR_TYPE);
        let elem_al = scalar_natural_align(T::SCALAR_TYPE);
        self.report.loads_checked += 1;
        match self.mem.load_bytes(tag, idx * elem_sz, elem_sz, elem_al) {
            Ok(bytes) => Some(T::read_le(&bytes)),
            Err(fault) => {
                self.report.ub_events.push(UbEvent {
                    kind: fault.kind,
                    function: format!("thread#{}", tid.0),
                    block: None,
                    inst_index: None,
                    alloc_id: fault.alloc_id,
                    byte_offset: fault.byte_offset,
                    message: fault.message,
                });
                None
            }
        }
    }

    pub fn atomic_store(&mut self, tid: ThreadId, atomic: AtomicId, val: u64, order: MemOrder) {
        self.mem.set_current_thread(tid);
        self.mem.atomic_store(atomic, val, order);
        self.report.atomic_ops_checked = self.mem.atomic_ops_checked;
    }

    pub fn atomic_load(&mut self, tid: ThreadId, atomic: AtomicId, order: MemOrder) -> Option<u64> {
        self.mem.set_current_thread(tid);
        let res = self.mem.atomic_load(atomic, order);
        self.report.atomic_ops_checked = self.mem.atomic_ops_checked;
        res
    }

    pub fn atomic_rmw(
        &mut self,
        tid: ThreadId,
        atomic: AtomicId,
        op: AtomicRmwOp,
        val: u64,
        order: MemOrder,
    ) -> Option<u64> {
        self.mem.set_current_thread(tid);
        let res = self.mem.atomic_rmw(atomic, op, val, order);
        self.report.atomic_ops_checked = self.mem.atomic_ops_checked;
        res
    }

    pub fn atomic_cas(
        &mut self,
        tid: ThreadId,
        atomic: AtomicId,
        expected: u64,
        desired: u64,
        order: MemOrder,
    ) -> Option<Result<u64, u64>> {
        self.mem.set_current_thread(tid);
        let res = self.mem.atomic_cas(atomic, expected, desired, order);
        self.report.atomic_ops_checked = self.mem.atomic_ops_checked;
        res
    }

    pub fn split_mut(
        &mut self,
        src: TagId,
        elem_size: usize,
        mid: usize,
    ) -> Result<(TagId, TagId), MemUbFault> {
        self.mem.split_mut(src, elem_size, mid, 0, 0)
    }
}

// ============================================================================
// Internal Runtime Value & Execution Engine
// ============================================================================

#[derive(Debug, Clone)]
enum RtVal {
    Scalar(OracleScalar),
    SimdVec {
        elem: ScalarType,
        lanes: Vec<OracleScalar>,
    },
    Slice {
        tag: TagId,
        elem: ScalarType,
        elem_len: usize,
    },
    Own {
        tag: TagId,
        elem: ScalarType,
        elem_len: usize,
    },
    Arena {
        tag: TagId,
    },
    Soa {
        schema: String,
        cols: BTreeMap<String, (TagId, ScalarType)>,
        len: usize,
    },
    Res {
        is_ok: bool,
        ok: OracleScalar,
        err: OracleScalar,
    },
    ReflexVec(Vec<f64>),
    ReflexSeq(Vec<Vec<f64>>),
    SeqBuf {
        scalars: Vec<f64>,
        vecs: Vec<Vec<f64>>,
    },
}

impl RtVal {
    fn into_oracle_value(self) -> Result<OracleValue, UbOracleError> {
        match self {
            Self::Scalar(s) => Ok(OracleValue::Scalar(s)),
            Self::SimdVec { elem, lanes } => Ok(OracleValue::Vec { elem, lanes }),
            Self::Res { is_ok, ok, err } => {
                if is_ok {
                    Ok(OracleValue::ResOk(ok))
                } else {
                    Ok(OracleValue::ResErr(err))
                }
            }
            Self::ReflexVec(v) => Ok(OracleValue::Reflex(Value::Vec(v))),
            Self::ReflexSeq(s) => Ok(OracleValue::Reflex(Value::Seq(s))),
            other => Err(UbOracleError(format!(
                "cannot return runtime value `{other:?}` from root function"
            ))),
        }
    }

    fn default_for_type(ty: &NirType) -> Option<Self> {
        match ty {
            NirType::Void => None,
            NirType::Scalar(s) => Some(Self::Scalar(OracleScalar::zero(*s))),
            NirType::Vec(elem, lanes) => Some(Self::SimdVec {
                elem: *elem,
                lanes: vec![OracleScalar::zero(*elem); usize::from(*lanes)],
            }),
            NirType::Res(ok, err) => Some(Self::Res {
                is_ok: false,
                ok: OracleScalar::zero(*ok),
                err: OracleScalar::zero(*err),
            }),
            NirType::Own(elem) => Some(Self::Own {
                tag: TagId(0),
                elem: *elem,
                elem_len: 0,
            }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct ActiveLoop {
    header: BlockId,
    exit: BlockId,
    is_parallel: bool,
    parent_thread: ThreadId,
    spawned_threads: Vec<ThreadId>,
}

struct EvalEngine<'a> {
    module: &'a NirModule,
    config: &'a UbOracleConfig,
    mem: &'a mut AbstractMemory,
    report: &'a mut UbAuditReport,
}

impl<'a> EvalEngine<'a> {
    fn record_ub(
        &mut self,
        func: &NirFunction,
        bb: BlockId,
        inst_idx: Option<usize>,
        fault: MemUbFault,
    ) -> bool {
        self.report.ub_events.push(UbEvent {
            kind: fault.kind,
            function: func.name.clone(),
            block: Some(bb),
            inst_index: inst_idx,
            alloc_id: fault.alloc_id,
            byte_offset: fault.byte_offset,
            message: fault.message,
        });
        self.config.stop_on_first_ub
    }

    fn record_ub_simple(
        &mut self,
        func: &NirFunction,
        bb: BlockId,
        inst_idx: Option<usize>,
        kind: UbKind,
        message: impl Into<String>,
    ) -> bool {
        self.report.ub_events.push(UbEvent {
            kind,
            function: func.name.clone(),
            block: Some(bb),
            inst_index: inst_idx,
            alloc_id: None,
            byte_offset: None,
            message: message.into(),
        });
        self.config.stop_on_first_ub
    }

    fn burn_fuel(&mut self, cost: u64) -> Result<(), UbOracleError> {
        self.report.insts_executed = self.report.insts_executed.saturating_add(cost);
        if self.report.insts_executed > self.config.fuel_limit {
            Err(UbOracleError(format!(
                "fuel limit exceeded ({} > {})",
                self.report.insts_executed, self.config.fuel_limit
            )))
        } else {
            Ok(())
        }
    }

    fn exec_function(
        &mut self,
        func: &NirFunction,
        arg_vals: Vec<RtVal>,
        frame_depth: usize,
    ) -> Result<Option<RtVal>, UbOracleError> {
        if frame_depth > self.config.max_call_depth {
            return Err(UbOracleError(format!(
                "call depth limit exceeded ({} > {}) in `{}`",
                frame_depth, self.config.max_call_depth, func.name
            )));
        }
        self.report.calls_executed += 1;

        let mut values: Vec<Option<RtVal>> = vec![None; func.value_types.len()];
        let mut slots: Vec<Option<RtVal>> = vec![None; func.slots.len()];
        let mut arena_cursors: HashMap<ValueId, usize> = HashMap::new();
        let mut noovf_flags: HashMap<ValueId, bool> = HashMap::new();

        for (param, val) in func.params.iter().zip(arg_vals) {
            if matches!(val, RtVal::Arena { .. }) {
                arena_cursors.insert(param.value, 0);
            }
            values[param.value.0 as usize] = Some(val);
        }

        // Index loop hints by header block for O(1) transition tracking.
        let mut loop_by_header: HashMap<BlockId, (BlockId, bool)> = HashMap::new();
        for hint in &func.loop_hints {
            let is_par = matches!(hint.kind, NirLoopKind::ForRange { parallel: true });
            loop_by_header.insert(hint.header, (hint.exit, is_par));
        }

        let mut active_loops: Vec<ActiveLoop> = Vec::new();
        let mut cur_bb = BlockId(0);

        loop {
            let block = func.blocks.get(cur_bb.0 as usize).ok_or_else(|| {
                UbOracleError(format!(
                    "function `{}` jumped to out-of-bounds basic block bb{}",
                    func.name, cur_bb.0
                ))
            })?;
            self.report.blocks_visited += 1;

            // Update structured loop scope stack on block entry.
            // 1. Check if `cur_bb` is the exit of one or more active loops.
            while let Some(pos) = active_loops.iter().rposition(|l| l.exit == cur_bb) {
                while active_loops.len() > pos {
                    let depth = active_loops.len();
                    let lp = active_loops.pop().unwrap();
                    self.mem.pop_loop_iteration_tags(frame_depth, depth);
                    if lp.is_parallel && self.config.check_par_for_races {
                        for child in lp.spawned_threads {
                            self.mem.join_thread(lp.parent_thread, child);
                        }
                        self.mem.set_current_thread(lp.parent_thread);
                    }
                }
            }

            // 2. Check if `cur_bb` is a loop header (entering fresh OR iterating via backedge).
            if let Some(&(exit_bb, is_parallel)) = loop_by_header.get(&cur_bb) {
                if let Some(pos) = active_loops.iter().rposition(|l| l.header == cur_bb) {
                    // Backedge to an active loop header: pop any inner loops, restore iteration tags.
                    while active_loops.len() > pos + 1 {
                        let inner_depth = active_loops.len();
                        let inner = active_loops.pop().unwrap();
                        self.mem.pop_loop_iteration_tags(frame_depth, inner_depth);
                        if inner.is_parallel && self.config.check_par_for_races {
                            for child in inner.spawned_threads {
                                self.mem.join_thread(inner.parent_thread, child);
                            }
                            self.mem.set_current_thread(inner.parent_thread);
                        }
                    }
                    let depth = active_loops.len();
                    self.mem.pop_loop_iteration_tags(frame_depth, depth);
                    if active_loops[pos].is_parallel && self.config.check_par_for_races {
                        let parent = active_loops[pos].parent_thread;
                        self.mem.set_current_thread(parent);
                    }
                } else {
                    let parent_thread = self.mem.current_thread();
                    active_loops.push(ActiveLoop {
                        header: cur_bb,
                        exit: exit_bb,
                        is_parallel,
                        parent_thread,
                        spawned_threads: Vec::new(),
                    });
                }
            }

            let loop_depth = active_loops.len();

            for (inst_idx, inst) in block.insts.iter().enumerate() {
                self.burn_fuel(1)?;
                match inst {
                    NirInst::Requires(_) | NirInst::Ensures(_) => {}
                    NirInst::Copy { dst, src } => {
                        let mut v = self.eval_operand(*src, &values, func, cur_bb, inst_idx)?;
                        if func.total_arith {
                            if let RtVal::Scalar(OracleScalar::F64(x)) = v {
                                v = RtVal::Scalar(OracleScalar::F64(sanitize_f64(x)));
                            }
                        }
                        if let NirOperand::Value(sv) = *src {
                            if let Some(&nf) = noovf_flags.get(&sv) {
                                noovf_flags.insert(*dst, nf);
                            }
                            if let Some(&cur) = arena_cursors.get(&sv) {
                                arena_cursors.insert(*dst, cur);
                            }
                        }
                        values[dst.0 as usize] = Some(v);
                    }
                    NirInst::SlotLoad { dst, slot } => {
                        let Some(val) = slots.get(slot.0 as usize).and_then(Clone::clone) else {
                            if self.record_ub_simple(
                                func,
                                cur_bb,
                                Some(inst_idx),
                                UbKind::UninitializedRead,
                                format!("load from uninitialized stack slot $s{}", slot.0),
                            ) {
                                return Ok(None);
                            }
                            continue;
                        };
                        values[dst.0 as usize] = Some(val);
                    }
                    NirInst::SlotStore { slot, value } => {
                        let v = self.eval_operand(*value, &values, func, cur_bb, inst_idx)?;
                        let entry = slots.get_mut(slot.0 as usize).ok_or_else(|| {
                            UbOracleError(format!("slot $s{} out of bounds", slot.0))
                        })?;
                        *entry = Some(v);
                    }
                    NirInst::Len { dst, src } => {
                        let cap = values
                            .get(src.0 as usize)
                            .and_then(Option::as_ref)
                            .ok_or_else(|| {
                                UbOracleError(format!("undefined capability %v{} in `len`", src.0))
                            })?;
                        let n = match cap {
                            RtVal::Slice { tag, elem_len, .. } => {
                                if let Err(fault) = self.mem.check_tag_usable(*tag, "len") {
                                    if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                        return Ok(None);
                                    }
                                }
                                *elem_len
                            }
                            RtVal::Own { tag, elem_len, .. } => {
                                if let Err(fault) = self.mem.check_tag_usable(*tag, "len") {
                                    if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                        return Ok(None);
                                    }
                                }
                                *elem_len
                            }
                            RtVal::Soa { len, .. } => *len,
                            RtVal::Arena { tag } => match self.mem.check_tag_usable(*tag, "len") {
                                Ok(t) => t.len,
                                Err(fault) => {
                                    if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                        return Ok(None);
                                    }
                                    0
                                }
                            },
                            other => {
                                return Err(UbOracleError(format!(
                                    "`len` on non-capability value `{other:?}`"
                                )));
                            }
                        };
                        values[dst.0 as usize] = Some(RtVal::Scalar(OracleScalar::Usize(n as u64)));
                    }
                    NirInst::MulChecked { dst, lhs, rhs } => {
                        let a = self
                            .eval_scalar(*lhs, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("mul_checked requires usize lhs".to_string())
                            })?;
                        let b = self
                            .eval_scalar(*rhs, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("mul_checked requires usize rhs".to_string())
                            })?;
                        match a.checked_mul(b) {
                            Some(prod) => {
                                values[dst.0 as usize] =
                                    Some(RtVal::Scalar(OracleScalar::Usize(prod)));
                            }
                            None => {
                                self.finish_loops_on_return(&mut active_loops, frame_depth);
                                self.mem.cleanup_frame_owns(frame_depth);
                                return Ok(RtVal::default_for_type(&func.ret_type));
                            }
                        }
                    }
                    NirInst::BinOp { dst, op, lhs, rhs } => {
                        let a = self.eval_operand(*lhs, &values, func, cur_bb, inst_idx)?;
                        let b = self.eval_operand(*rhs, &values, func, cur_bb, inst_idx)?;
                        let res = eval_binop(*op, a, b, func.total_arith)?;

                        // Track wraparound-safe `usize` `add base K` (`K >= 1`) flags matching `emit.rs`.
                        if *op == NirBinOp::Add
                            && func.value_types[dst.0 as usize]
                                == NirType::Scalar(ScalarType::Usize)
                        {
                            let base_op = match (*lhs, *rhs) {
                                (base, NirOperand::Const(NirConst::Usize(k)))
                                | (NirOperand::Const(NirConst::Usize(k)), base)
                                    if k >= 1 =>
                                {
                                    Some(base)
                                }
                                _ => None,
                            };
                            if let (Some(base), RtVal::Scalar(OracleScalar::Usize(dst_u))) =
                                (base_op, &res)
                            {
                                let base_u = self
                                    .eval_scalar(base, &values, func, cur_bb, inst_idx)?
                                    .as_u64()
                                    .unwrap_or(0);
                                let ge_base = *dst_u >= base_u;
                                let prev = match base {
                                    NirOperand::Value(bv) => {
                                        noovf_flags.get(&bv).copied().unwrap_or(true)
                                    }
                                    _ => true,
                                };
                                noovf_flags.insert(*dst, prev && ge_base);
                            }
                        }
                        values[dst.0 as usize] = Some(res);
                    }
                    NirInst::Fma { dst, a, b, c } => {
                        let av = self.eval_scalar(*a, &values, func, cur_bb, inst_idx)?;
                        let bv = self.eval_scalar(*b, &values, func, cur_bb, inst_idx)?;
                        let cv = self.eval_scalar(*c, &values, func, cur_bb, inst_idx)?;
                        let res = eval_fma(av, bv, cv)?;
                        values[dst.0 as usize] = Some(RtVal::Scalar(res));
                    }
                    NirInst::Clamp { dst, x, lo, hi } => {
                        let xv = self.eval_scalar(*x, &values, func, cur_bb, inst_idx)?;
                        let lov = self.eval_scalar(*lo, &values, func, cur_bb, inst_idx)?;
                        let hiv = self.eval_scalar(*hi, &values, func, cur_bb, inst_idx)?;
                        let res = eval_clamp(xv, lov, hiv, func.total_arith)?;
                        values[dst.0 as usize] = Some(RtVal::Scalar(res));
                    }
                    NirInst::UnaryOp { dst, op, src } => {
                        let v = self.eval_operand(*src, &values, func, cur_bb, inst_idx)?;
                        let dst_ty = &func.value_types[dst.0 as usize];
                        let res = eval_unary(*op, v, dst_ty, func.total_arith)?;
                        values[dst.0 as usize] = Some(res);
                    }
                    NirInst::Cmp { dst, op, lhs, rhs } => {
                        let a = self.eval_scalar(*lhs, &values, func, cur_bb, inst_idx)?;
                        let b = self.eval_scalar(*rhs, &values, func, cur_bb, inst_idx)?;
                        let raw = eval_cmp(*op, a, b)?;
                        let a_ovf = if a.ty() == ScalarType::Usize {
                            match *lhs {
                                NirOperand::Value(v) => noovf_flags.get(&v).copied(),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        let b_ovf = if b.ty() == ScalarType::Usize {
                            match *rhs {
                                NirOperand::Value(v) => noovf_flags.get(&v).copied(),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        let final_cmp = match (a_ovf, b_ovf, *op) {
                            (Some(nf), None, CmpOp::Lt | CmpOp::Le)
                            | (None, Some(nf), CmpOp::Gt | CmpOp::Ge) => nf && raw,
                            (Some(nf), None, CmpOp::Gt | CmpOp::Ge)
                            | (None, Some(nf), CmpOp::Lt | CmpOp::Le) => (!nf) || raw,
                            _ => raw,
                        };
                        values[dst.0 as usize] = Some(RtVal::Scalar(OracleScalar::Bool(final_cmp)));
                    }
                    NirInst::Select {
                        dst,
                        cond,
                        on_true,
                        on_false,
                    } => {
                        let c = self
                            .eval_scalar(*cond, &values, func, cur_bb, inst_idx)?
                            .as_bool()
                            .ok_or_else(|| {
                                UbOracleError("select condition must be bool".to_string())
                            })?;
                        let chosen = if c {
                            self.eval_operand(*on_true, &values, func, cur_bb, inst_idx)?
                        } else {
                            self.eval_operand(*on_false, &values, func, cur_bb, inst_idx)?
                        };
                        values[dst.0 as usize] = Some(chosen);
                    }
                    NirInst::Cast { dst, src } => {
                        let v = self.eval_scalar(*src, &values, func, cur_bb, inst_idx)?;
                        let NirType::Scalar(target_st) = func.value_types[dst.0 as usize] else {
                            return Err(UbOracleError(
                                "cast destination must be scalar".to_string(),
                            ));
                        };
                        let casted = eval_cast(v, target_st, func.total_arith);
                        values[dst.0 as usize] = Some(RtVal::Scalar(casted));
                    }
                    NirInst::SliceLoad { dst, slice, index } => {
                        self.report.loads_checked += 1;
                        let NirType::Scalar(elem_ty) = func.value_types[dst.0 as usize] else {
                            return Err(UbOracleError("SliceLoad dst must be scalar".to_string()));
                        };
                        let Some(RtVal::Slice { tag, .. }) =
                            values.get(slice.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!(
                                "SliceLoad on non-slice %v{}",
                                slice.0
                            )));
                        };
                        let tag = *tag;
                        let idx_u64 = self
                            .eval_scalar(*index, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("SliceLoad index must be usize".to_string())
                            })?;
                        let elem_sz = scalar_byte_size(elem_ty);
                        let elem_al = scalar_natural_align(elem_ty);
                        let Some(byte_off) = usize::try_from(idx_u64)
                            .ok()
                            .and_then(|i| i.checked_mul(elem_sz))
                        else {
                            if self.record_ub_simple(
                                func,
                                cur_bb,
                                Some(inst_idx),
                                UbKind::OutOfBounds,
                                format!("index {idx_u64} byte-offset overflow in SliceLoad"),
                            ) {
                                return Ok(None);
                            }
                            values[dst.0 as usize] =
                                Some(RtVal::Scalar(OracleScalar::zero(elem_ty)));
                            continue;
                        };
                        match self.mem.load_bytes(tag, byte_off, elem_sz, elem_al) {
                            Ok(bytes) => match OracleScalar::from_le_bytes(elem_ty, &bytes) {
                                Ok(sc) => values[dst.0 as usize] = Some(RtVal::Scalar(sc)),
                                Err(kind) => {
                                    let aid = self.mem.tag(tag).map(|t| t.alloc_id);
                                    if self.record_ub(
                                        func,
                                        cur_bb,
                                        Some(inst_idx),
                                        MemUbFault {
                                            kind,
                                            alloc_id: aid,
                                            byte_offset: Some(byte_off),
                                            message: format!(
                                                "invalid `bool` byte 0x{:02x} (expected 0x00 or 0x01)",
                                                bytes[0]
                                            ),
                                        },
                                    ) {
                                        return Ok(None);
                                    }
                                    values[dst.0 as usize] =
                                        Some(RtVal::Scalar(OracleScalar::Bool(false)));
                                }
                            },
                            Err(fault) => {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                                values[dst.0 as usize] =
                                    Some(RtVal::Scalar(OracleScalar::zero(elem_ty)));
                            }
                        }
                    }
                    NirInst::SliceStore {
                        slice,
                        index,
                        value,
                    } => {
                        self.report.stores_checked += 1;
                        let Some(RtVal::Slice { tag, elem, .. }) =
                            values.get(slice.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!(
                                "SliceStore on non-slice %v{}",
                                slice.0
                            )));
                        };
                        let (tag, elem_ty) = (*tag, *elem);
                        let idx_u64 = self
                            .eval_scalar(*index, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("SliceStore index must be usize".to_string())
                            })?;
                        let sc = self.eval_scalar(*value, &values, func, cur_bb, inst_idx)?;
                        let elem_sz = scalar_byte_size(elem_ty);
                        let elem_al = scalar_natural_align(elem_ty);
                        let Some(byte_off) = usize::try_from(idx_u64)
                            .ok()
                            .and_then(|i| i.checked_mul(elem_sz))
                        else {
                            if self.record_ub_simple(
                                func,
                                cur_bb,
                                Some(inst_idx),
                                UbKind::OutOfBounds,
                                format!("index {idx_u64} byte-offset overflow in SliceStore"),
                            ) {
                                return Ok(None);
                            }
                            continue;
                        };
                        let bytes = sc.to_le_bytes();
                        if let Err(fault) = self.mem.store_bytes(tag, byte_off, &bytes, elem_al) {
                            if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                return Ok(None);
                            }
                        }
                    }
                    NirInst::Prefetch { slice, index } => {
                        let _ = self.eval_operand(*index, &values, func, cur_bb, inst_idx)?;
                        if let Some(RtVal::Slice { tag, .. }) =
                            values.get(slice.0 as usize).and_then(Option::as_ref)
                        {
                            // Non-faulting cache hint: verify tag is live/unrevoked, no OOB check.
                            if let Err(fault) = self.mem.check_tag_usable(*tag, "prefetch") {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    NirInst::GuardLe { lhs, rhs } => {
                        let a = self
                            .eval_scalar(*lhs, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("guard <= lhs must be usize".to_string())
                            })?;
                        let b = self
                            .eval_scalar(*rhs, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("guard <= rhs must be usize".to_string())
                            })?;
                        let lhs_ovf = match *lhs {
                            NirOperand::Value(v) => noovf_flags.get(&v).copied(),
                            _ => None,
                        };
                        let rhs_has_ovf =
                            matches!(*rhs, NirOperand::Value(v) if noovf_flags.contains_key(&v));
                        let ok = match (lhs_ovf, rhs_has_ovf) {
                            (Some(nf), false) => nf && (a <= b),
                            _ => a <= b,
                        };
                        if !ok {
                            self.finish_loops_on_return(&mut active_loops, frame_depth);
                            self.mem.cleanup_frame_owns(frame_depth);
                            return Ok(RtVal::default_for_type(&func.ret_type));
                        }
                    }
                    NirInst::GuardPow2 { op } => {
                        let v = self
                            .eval_scalar(*op, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("guard_pow2 operand must be usize".to_string())
                            })?;
                        if v == 0 || (v & (v - 1)) != 0 {
                            self.finish_loops_on_return(&mut active_loops, frame_depth);
                            self.mem.cleanup_frame_owns(frame_depth);
                            return Ok(RtVal::default_for_type(&func.ret_type));
                        }
                    }
                    NirInst::ArenaAlloc {
                        dst,
                        arena,
                        count,
                        align,
                    } => {
                        let elem_ty =
                            func.value_types[dst.0 as usize]
                                .slice_elem()
                                .ok_or_else(|| {
                                    UbOracleError("arena_alloc dst must be slice".to_string())
                                })?;
                        let Some(RtVal::Arena { tag: arena_tag }) =
                            values.get(arena.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!(
                                "arena_alloc on non-arena %v{}",
                                arena.0
                            )));
                        };
                        let arena_tag = *arena_tag;
                        let cnt_u64 = self
                            .eval_scalar(*count, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("arena_alloc count must be usize".to_string())
                            })?;
                        let Ok(cnt) = usize::try_from(cnt_u64) else {
                            self.finish_loops_on_return(&mut active_loops, frame_depth);
                            self.mem.cleanup_frame_owns(frame_depth);
                            return Ok(RtVal::default_for_type(&func.ret_type));
                        };
                        let cursor = arena_cursors.entry(*arena).or_insert(0);
                        match self.mem.arena_bump(
                            arena_tag,
                            cursor,
                            scalar_byte_size(elem_ty),
                            cnt,
                            *align,
                            frame_depth,
                            loop_depth,
                        ) {
                            Ok(Some(new_tag)) => {
                                values[dst.0 as usize] = Some(RtVal::Slice {
                                    tag: new_tag,
                                    elem: elem_ty,
                                    elem_len: cnt,
                                });
                            }
                            Ok(None) => {
                                // Safe OOM / overflow early default return!
                                self.finish_loops_on_return(&mut active_loops, frame_depth);
                                self.mem.cleanup_frame_owns(frame_depth);
                                return Ok(RtVal::default_for_type(&func.ret_type));
                            }
                            Err(fault) => {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    NirInst::SplitMut {
                        src,
                        mid,
                        left,
                        right,
                    } => {
                        let Some(RtVal::Slice { tag, elem, .. }) =
                            values.get(src.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!(
                                "split_mut on non-slice %v{}",
                                src.0
                            )));
                        };
                        let (src_tag, elem_ty) = (*tag, *elem);
                        let mid_u64 = self
                            .eval_scalar(*mid, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("split_mut mid must be usize".to_string())
                            })?;
                        let elem_sz = scalar_byte_size(elem_ty);
                        let mid_usize = usize::try_from(mid_u64).unwrap_or(usize::MAX);
                        match self.mem.split_mut(
                            src_tag,
                            elem_sz,
                            mid_usize,
                            frame_depth,
                            loop_depth,
                        ) {
                            Ok((l_tag, r_tag)) => {
                                let l_len = self.mem.tag(l_tag).map_or(0, |t| t.len / elem_sz);
                                let r_len = self.mem.tag(r_tag).map_or(0, |t| t.len / elem_sz);
                                values[left.0 as usize] = Some(RtVal::Slice {
                                    tag: l_tag,
                                    elem: elem_ty,
                                    elem_len: l_len,
                                });
                                values[right.0 as usize] = Some(RtVal::Slice {
                                    tag: r_tag,
                                    elem: elem_ty,
                                    elem_len: r_len,
                                });
                            }
                            Err(fault) => {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    NirInst::ColRo { dst, table, field } => {
                        let Some(RtVal::Soa {
                            schema, cols, len, ..
                        }) = values.get(table.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!("col_ro on non-SoA %v{}", table.0)));
                        };
                        let (schema_name, len) = (schema.clone(), *len);
                        let (col_root, col_ty) = *cols.get(field).ok_or_else(|| {
                            UbOracleError(format!("unknown SoA field `{schema_name}.{field}`"))
                        })?;
                        let req_align = self
                            .module
                            .schema(&schema_name)
                            .and_then(|s| s.align)
                            .map(usize::from)
                            .unwrap_or(1)
                            .max(scalar_natural_align(col_ty));
                        match self
                            .mem
                            .col_borrow_ro(col_root, req_align, frame_depth, loop_depth)
                        {
                            Ok(tid) => {
                                values[dst.0 as usize] = Some(RtVal::Slice {
                                    tag: tid,
                                    elem: col_ty,
                                    elem_len: len,
                                });
                            }
                            Err(fault) => {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    NirInst::ColMut { dst, table, field } => {
                        let Some(RtVal::Soa {
                            schema, cols, len, ..
                        }) = values.get(table.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!("col_mut on non-SoA %v{}", table.0)));
                        };
                        let (schema_name, len) = (schema.clone(), *len);
                        let (col_root, col_ty) = *cols.get(field).ok_or_else(|| {
                            UbOracleError(format!("unknown SoA field `{schema_name}.{field}`"))
                        })?;
                        let req_align = self
                            .module
                            .schema(&schema_name)
                            .and_then(|s| s.align)
                            .map(usize::from)
                            .unwrap_or(1)
                            .max(scalar_natural_align(col_ty));
                        match self
                            .mem
                            .col_borrow_mut(col_root, req_align, frame_depth, loop_depth)
                        {
                            Ok(tid) => {
                                values[dst.0 as usize] = Some(RtVal::Slice {
                                    tag: tid,
                                    elem: col_ty,
                                    elem_len: len,
                                });
                            }
                            Err(fault) => {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    NirInst::OwnAlloc { dst, count, align } => {
                        let elem_ty =
                            func.value_types[dst.0 as usize]
                                .slice_elem()
                                .ok_or_else(|| {
                                    UbOracleError("own_alloc dst must be own<T>".to_string())
                                })?;
                        let cnt_u64 = self
                            .eval_scalar(*count, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("own_alloc count must be usize".to_string())
                            })?;
                        let elem_sz = scalar_byte_size(elem_ty);
                        let Some(byte_len) = usize::try_from(cnt_u64)
                            .ok()
                            .and_then(|c| c.checked_mul(elem_sz))
                        else {
                            self.finish_loops_on_return(&mut active_loops, frame_depth);
                            self.mem.cleanup_frame_owns(frame_depth);
                            return Ok(RtVal::default_for_type(&func.ret_type));
                        };
                        let eff_align = align
                            .map(usize::from)
                            .unwrap_or_else(|| scalar_natural_align(elem_ty));
                        let (_aid, tid) = self.mem.alloc_owned(
                            byte_len,
                            eff_align,
                            self.config.zero_init_own_alloc,
                            frame_depth,
                            loop_depth,
                        );
                        values[dst.0 as usize] = Some(RtVal::Own {
                            tag: tid,
                            elem: elem_ty,
                            elem_len: cnt_u64 as usize,
                        });
                    }
                    NirInst::OwnRo { dst, owner } => {
                        let Some(RtVal::Own {
                            tag,
                            elem,
                            elem_len,
                        }) = values.get(owner.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!("own_ro on non-own %v{}", owner.0)));
                        };
                        let (owner_tag, elem_ty, elem_len) = (*tag, *elem, *elem_len);
                        match self.mem.own_borrow_ro(owner_tag, frame_depth, loop_depth) {
                            Ok(tid) => {
                                values[dst.0 as usize] = Some(RtVal::Slice {
                                    tag: tid,
                                    elem: elem_ty,
                                    elem_len,
                                });
                            }
                            Err(fault) => {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    NirInst::OwnMut { dst, owner } => {
                        let Some(RtVal::Own {
                            tag,
                            elem,
                            elem_len,
                        }) = values.get(owner.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!("own_mut on non-own %v{}", owner.0)));
                        };
                        let (owner_tag, elem_ty, elem_len) = (*tag, *elem, *elem_len);
                        match self.mem.own_borrow_mut(owner_tag, frame_depth, loop_depth) {
                            Ok(tid) => {
                                values[dst.0 as usize] = Some(RtVal::Slice {
                                    tag: tid,
                                    elem: elem_ty,
                                    elem_len,
                                });
                            }
                            Err(fault) => {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    NirInst::OwnMove { dst, src } => {
                        let Some(RtVal::Own {
                            tag,
                            elem,
                            elem_len,
                        }) = values.get(src.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!("own_move on non-own %v{}", src.0)));
                        };
                        let (src_tag, elem_ty, elem_len) = (*tag, *elem, *elem_len);
                        match self.mem.own_move(src_tag, frame_depth, loop_depth) {
                            Ok(new_tag) => {
                                values[dst.0 as usize] = Some(RtVal::Own {
                                    tag: new_tag,
                                    elem: elem_ty,
                                    elem_len,
                                });
                            }
                            Err(fault) => {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    NirInst::OwnFree { owner } => {
                        let Some(RtVal::Own { tag, .. }) =
                            values.get(owner.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!(
                                "own_free on non-own %v{}",
                                owner.0
                            )));
                        };
                        let owner_tag = *tag;
                        if let Err(fault) = self.mem.own_free(owner_tag) {
                            if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                return Ok(None);
                            }
                        }
                    }
                    NirInst::ResOk { dst, value } => {
                        let NirType::Res(_, err_ty) = func.value_types[dst.0 as usize] else {
                            return Err(UbOracleError("ResOk dst must be res<T, E>".to_string()));
                        };
                        let ok = self.eval_scalar(*value, &values, func, cur_bb, inst_idx)?;
                        values[dst.0 as usize] = Some(RtVal::Res {
                            is_ok: true,
                            ok,
                            err: OracleScalar::zero(err_ty),
                        });
                    }
                    NirInst::ResErr { dst, error } => {
                        let NirType::Res(ok_ty, _) = func.value_types[dst.0 as usize] else {
                            return Err(UbOracleError("ResErr dst must be res<T, E>".to_string()));
                        };
                        let err = self.eval_scalar(*error, &values, func, cur_bb, inst_idx)?;
                        values[dst.0 as usize] = Some(RtVal::Res {
                            is_ok: false,
                            ok: OracleScalar::zero(ok_ty),
                            err,
                        });
                    }
                    NirInst::ResIsOk { dst, res } => {
                        let Some(RtVal::Res { is_ok, .. }) =
                            values.get(res.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!("ResIsOk on non-res %v{}", res.0)));
                        };
                        values[dst.0 as usize] = Some(RtVal::Scalar(OracleScalar::Bool(*is_ok)));
                    }
                    NirInst::ResUnwrapOk { dst, res } => {
                        let Some(RtVal::Res { ok, .. }) =
                            values.get(res.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!(
                                "ResUnwrapOk on non-res %v{}",
                                res.0
                            )));
                        };
                        values[dst.0 as usize] = Some(RtVal::Scalar(*ok));
                    }
                    NirInst::ResUnwrapErr { dst, res } => {
                        let Some(RtVal::Res { err, .. }) =
                            values.get(res.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!(
                                "ResUnwrapErr on non-res %v{}",
                                res.0
                            )));
                        };
                        values[dst.0 as usize] = Some(RtVal::Scalar(*err));
                    }
                    NirInst::Call { dst, callee, args } => {
                        let callee_fn = self.module.function(callee).ok_or_else(|| {
                            UbOracleError(format!("call to undefined function `{callee}`"))
                        })?;
                        if args.len() != callee_fn.params.len() {
                            return Err(UbOracleError(format!(
                                "call `{callee}` arity mismatch: got {}, expected {}",
                                args.len(),
                                callee_fn.params.len()
                            )));
                        }

                        // Collect capabilities to verify call-boundary `noalias` invariant.
                        let mut evaluated = Vec::with_capacity(args.len());
                        let mut call_caps: Vec<(TagId, bool)> = Vec::new();
                        for (arg, param) in args.iter().zip(callee_fn.params.iter()) {
                            let val = self.eval_operand(*arg, &values, func, cur_bb, inst_idx)?;
                            match (&val, &param.ty) {
                                (RtVal::Slice { tag, .. }, NirType::RoSlice(_)) => {
                                    call_caps.push((*tag, false));
                                }
                                (RtVal::Slice { tag, .. }, NirType::MutSlice(_)) => {
                                    call_caps.push((*tag, true));
                                }
                                (RtVal::Arena { tag }, NirType::Arena) => {
                                    call_caps.push((*tag, true));
                                }
                                (RtVal::Own { tag, .. }, NirType::Own(_)) => {
                                    call_caps.push((*tag, true));
                                }
                                (RtVal::Soa { cols, .. }, NirType::SoaRo(_)) => {
                                    for &(tid, _) in cols.values() {
                                        call_caps.push((tid, false));
                                    }
                                }
                                (RtVal::Soa { cols, .. }, NirType::SoaMut(_)) => {
                                    for &(tid, _) in cols.values() {
                                        call_caps.push((tid, true));
                                    }
                                }
                                _ => {}
                            }
                            evaluated.push((*arg, val));
                        }

                        if let Err(fault) = self
                            .mem
                            .check_call_noalias(&call_caps, &format!("call {callee}"))
                        {
                            if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                return Ok(None);
                            }
                        }

                        // Mint callee-scoped reborrows / sub-arenas / ownership transfers.
                        let callee_depth = frame_depth + 1;
                        let mut callee_args = Vec::with_capacity(evaluated.len());
                        for ((arg_op, val), param) in
                            evaluated.into_iter().zip(callee_fn.params.iter())
                        {
                            let passed = match (val, &param.ty) {
                                (
                                    RtVal::Slice {
                                        tag,
                                        elem,
                                        elem_len,
                                    },
                                    NirType::RoSlice(_),
                                ) => match self.mem.reborrow_for_call(tag, false, callee_depth) {
                                    Ok(nt) => RtVal::Slice {
                                        tag: nt,
                                        elem,
                                        elem_len,
                                    },
                                    Err(fault) => {
                                        if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                            return Ok(None);
                                        }
                                        RtVal::Slice {
                                            tag,
                                            elem,
                                            elem_len,
                                        }
                                    }
                                },
                                (
                                    RtVal::Slice {
                                        tag,
                                        elem,
                                        elem_len,
                                    },
                                    NirType::MutSlice(_),
                                ) => match self.mem.reborrow_for_call(tag, true, callee_depth) {
                                    Ok(nt) => RtVal::Slice {
                                        tag: nt,
                                        elem,
                                        elem_len,
                                    },
                                    Err(fault) => {
                                        if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                            return Ok(None);
                                        }
                                        RtVal::Slice {
                                            tag,
                                            elem,
                                            elem_len,
                                        }
                                    }
                                },
                                (RtVal::Arena { tag }, NirType::Arena) => {
                                    let caller_cur = match arg_op {
                                        NirOperand::Value(v) => {
                                            arena_cursors.get(&v).copied().unwrap_or(0)
                                        }
                                        _ => 0,
                                    };
                                    match self.mem.sub_arena_for_call(tag, caller_cur, callee_depth)
                                    {
                                        Ok(sub_tag) => RtVal::Arena { tag: sub_tag },
                                        Err(fault) => {
                                            if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                                return Ok(None);
                                            }
                                            RtVal::Arena { tag }
                                        }
                                    }
                                }
                                (
                                    RtVal::Own {
                                        tag,
                                        elem,
                                        elem_len,
                                    },
                                    NirType::Own(_),
                                ) => match self.mem.own_move(tag, callee_depth, 0) {
                                    Ok(moved_tag) => RtVal::Own {
                                        tag: moved_tag,
                                        elem,
                                        elem_len,
                                    },
                                    Err(fault) => {
                                        if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                            return Ok(None);
                                        }
                                        RtVal::Own {
                                            tag,
                                            elem,
                                            elem_len,
                                        }
                                    }
                                },
                                (
                                    RtVal::Soa {
                                        schema, cols, len, ..
                                    },
                                    NirType::SoaRo(_),
                                ) => {
                                    let mut new_cols = BTreeMap::new();
                                    for (fname, (tid, fty)) in cols {
                                        let nt = self
                                            .mem
                                            .reborrow_for_call(tid, false, callee_depth)
                                            .unwrap_or(tid);
                                        new_cols.insert(fname, (nt, fty));
                                    }
                                    RtVal::Soa {
                                        schema,
                                        cols: new_cols,
                                        len,
                                    }
                                }
                                (RtVal::Soa { schema, cols, len }, NirType::SoaMut(_)) => {
                                    let mut new_cols = BTreeMap::new();
                                    for (fname, (tid, fty)) in cols {
                                        let nt = self
                                            .mem
                                            .reborrow_for_call(tid, true, callee_depth)
                                            .unwrap_or(tid);
                                        new_cols.insert(fname, (nt, fty));
                                    }
                                    RtVal::Soa {
                                        schema,
                                        cols: new_cols,
                                        len,
                                    }
                                }
                                (other, _) => other,
                            };
                            callee_args.push(passed);
                        }

                        let call_ret = self.exec_function(callee_fn, callee_args, callee_depth)?;
                        self.mem.pop_frame_tags(callee_depth);
                        if self.config.stop_on_first_ub && !self.report.ub_events.is_empty() {
                            return Ok(None);
                        }
                        if let Some(d) = dst {
                            let v = call_ret.ok_or_else(|| {
                                UbOracleError(format!("non-void call `{callee}` returned no value"))
                            })?;
                            values[d.0 as usize] = Some(v);
                        }
                    }
                    NirInst::Q8Load {
                        dst,
                        cell_id,
                        row,
                        col,
                    } => {
                        self.report.loads_checked += 1;
                        let cell = self.module.cell(*cell_id).ok_or_else(|| {
                            UbOracleError(format!("unknown @Q8 reflex cell ~{cell_id}"))
                        })?;
                        let r = self
                            .eval_scalar(*row, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| UbOracleError("q8_ld row must be usize".to_string()))?;
                        let c = self
                            .eval_scalar(*col, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| UbOracleError("q8_ld col must be usize".to_string()))?;
                        if r >= u64::from(cell.rows) || c >= u64::from(cell.cols) {
                            if self.record_ub_simple(
                                func,
                                cur_bb,
                                Some(inst_idx),
                                UbKind::OutOfBounds,
                                format!(
                                    "q8_ld ~{cell_id} out of bounds: ({r}, {c}) >= ({}, {})",
                                    cell.rows, cell.cols
                                ),
                            ) {
                                return Ok(None);
                            }
                            values[dst.0 as usize] = Some(RtVal::Scalar(OracleScalar::F32(0.0)));
                            continue;
                        }
                        let flat = (r as usize) * usize::from(cell.cols) + (c as usize);
                        let w = cell.weights[flat] as f32;
                        let out = (w + cell.bias as f32) * (cell.scale as f32);
                        values[dst.0 as usize] = Some(RtVal::Scalar(OracleScalar::F32(out)));
                    }
                    // --- Portable Fixed-Width SIMD (`vec<T, L>`) ---
                    NirInst::VSplat { dst, value } => {
                        self.report.simd_ops_checked += 1;
                        let NirType::Vec(elem, lanes) = func.value_types[dst.0 as usize] else {
                            return Err(UbOracleError("VSplat dst must be vec<T, L>".to_string()));
                        };
                        let sc = self.eval_scalar(*value, &values, func, cur_bb, inst_idx)?;
                        values[dst.0 as usize] = Some(RtVal::SimdVec {
                            elem,
                            lanes: vec![sc; usize::from(lanes)],
                        });
                    }
                    NirInst::VLoad { dst, slice, index } => {
                        self.report.loads_checked += 1;
                        self.report.simd_ops_checked += 1;
                        let NirType::Vec(elem, lanes) = func.value_types[dst.0 as usize] else {
                            return Err(UbOracleError("VLoad dst must be vec<T, L>".to_string()));
                        };
                        let Some(RtVal::Slice { tag, .. }) =
                            values.get(slice.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!("VLoad on non-slice %v{}", slice.0)));
                        };
                        let tag = *tag;
                        let idx_u64 = self
                            .eval_scalar(*index, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("VLoad index must be usize".to_string())
                            })?;
                        let elem_sz = scalar_byte_size(elem);
                        let elem_al = scalar_natural_align(elem);
                        let lanes_u = usize::from(lanes);
                        let Some(byte_off) = usize::try_from(idx_u64)
                            .ok()
                            .and_then(|i| i.checked_mul(elem_sz))
                        else {
                            if self.record_ub_simple(
                                func,
                                cur_bb,
                                Some(inst_idx),
                                UbKind::OutOfBounds,
                                format!("VLoad index {idx_u64} overflow"),
                            ) {
                                return Ok(None);
                            }
                            continue;
                        };
                        let total_bytes = lanes_u * elem_sz;
                        match self.mem.load_bytes(tag, byte_off, total_bytes, elem_al) {
                            Ok(raw) => {
                                let mut out_lanes = Vec::with_capacity(lanes_u);
                                for chunk in raw.chunks_exact(elem_sz) {
                                    let sc =
                                        OracleScalar::from_le_bytes(elem, chunk).map_err(|_| {
                                            UbOracleError("invalid SIMD lane byte".to_string())
                                        })?;
                                    out_lanes.push(sc);
                                }
                                values[dst.0 as usize] = Some(RtVal::SimdVec {
                                    elem,
                                    lanes: out_lanes,
                                });
                            }
                            Err(fault) => {
                                if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    NirInst::VStore {
                        slice,
                        index,
                        value,
                    } => {
                        self.report.stores_checked += 1;
                        self.report.simd_ops_checked += 1;
                        let Some(RtVal::Slice { tag, .. }) =
                            values.get(slice.0 as usize).and_then(Option::as_ref)
                        else {
                            return Err(UbOracleError(format!(
                                "VStore on non-slice %v{}",
                                slice.0
                            )));
                        };
                        let tag = *tag;
                        let idx_u64 = self
                            .eval_scalar(*index, &values, func, cur_bb, inst_idx)?
                            .as_u64()
                            .ok_or_else(|| {
                                UbOracleError("VStore index must be usize".to_string())
                            })?;
                        let RtVal::SimdVec { elem, lanes } =
                            self.eval_operand(*value, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError(
                                "VStore value must be vec<T, L>".to_string(),
                            ));
                        };
                        let elem_sz = scalar_byte_size(elem);
                        let elem_al = scalar_natural_align(elem);
                        let Some(byte_off) = usize::try_from(idx_u64)
                            .ok()
                            .and_then(|i| i.checked_mul(elem_sz))
                        else {
                            if self.record_ub_simple(
                                func,
                                cur_bb,
                                Some(inst_idx),
                                UbKind::OutOfBounds,
                                format!("VStore index {idx_u64} overflow"),
                            ) {
                                return Ok(None);
                            }
                            continue;
                        };
                        let mut raw = Vec::with_capacity(lanes.len() * elem_sz);
                        for sc in lanes {
                            raw.extend_from_slice(&sc.to_le_bytes());
                        }
                        if let Err(fault) = self.mem.store_bytes(tag, byte_off, &raw, elem_al) {
                            if self.record_ub(func, cur_bb, Some(inst_idx), fault) {
                                return Ok(None);
                            }
                        }
                    }
                    NirInst::VBinOp { dst, op, lhs, rhs } => {
                        self.report.simd_ops_checked += 1;
                        let RtVal::SimdVec {
                            elem,
                            lanes: a_lanes,
                        } = self.eval_operand(*lhs, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VBinOp lhs must be SIMD vec".to_string()));
                        };
                        let RtVal::SimdVec { lanes: b_lanes, .. } =
                            self.eval_operand(*rhs, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VBinOp rhs must be SIMD vec".to_string()));
                        };
                        let bin_op = match *op {
                            SimdBinOp::Add => NirBinOp::Add,
                            SimdBinOp::Sub => NirBinOp::Sub,
                            SimdBinOp::Mul => NirBinOp::Mul,
                            SimdBinOp::Div => NirBinOp::Div,
                            SimdBinOp::Min => NirBinOp::Min,
                            SimdBinOp::Max => NirBinOp::Max,
                            SimdBinOp::And => NirBinOp::And,
                            SimdBinOp::Or => NirBinOp::Or,
                            SimdBinOp::Xor => NirBinOp::Xor,
                        };
                        let mut out = Vec::with_capacity(a_lanes.len());
                        for (la, lb) in a_lanes.into_iter().zip(b_lanes) {
                            let r = eval_scalar_binop(bin_op, la, lb, false)?;
                            out.push(r);
                        }
                        values[dst.0 as usize] = Some(RtVal::SimdVec { elem, lanes: out });
                    }
                    NirInst::VFma { dst, a, b, c } => {
                        self.report.simd_ops_checked += 1;
                        let RtVal::SimdVec {
                            elem,
                            lanes: a_lanes,
                        } = self.eval_operand(*a, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VFma a must be SIMD vec".to_string()));
                        };
                        let RtVal::SimdVec { lanes: b_lanes, .. } =
                            self.eval_operand(*b, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VFma b must be SIMD vec".to_string()));
                        };
                        let RtVal::SimdVec { lanes: c_lanes, .. } =
                            self.eval_operand(*c, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VFma c must be SIMD vec".to_string()));
                        };
                        let mut out = Vec::with_capacity(a_lanes.len());
                        for ((la, lb), lc) in a_lanes.into_iter().zip(b_lanes).zip(c_lanes) {
                            out.push(eval_fma(la, lb, lc)?);
                        }
                        values[dst.0 as usize] = Some(RtVal::SimdVec { elem, lanes: out });
                    }
                    NirInst::VCmp { dst, op, lhs, rhs } => {
                        self.report.simd_ops_checked += 1;
                        let NirType::Vec(mask_elem, _) = func.value_types[dst.0 as usize] else {
                            return Err(UbOracleError("VCmp dst must be SIMD vec".to_string()));
                        };
                        let RtVal::SimdVec { lanes: a_lanes, .. } =
                            self.eval_operand(*lhs, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VCmp lhs must be SIMD vec".to_string()));
                        };
                        let RtVal::SimdVec { lanes: b_lanes, .. } =
                            self.eval_operand(*rhs, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VCmp rhs must be SIMD vec".to_string()));
                        };
                        let cmp_op = match *op {
                            SimdCmpOp::Lt => CmpOp::Lt,
                            SimdCmpOp::Le => CmpOp::Le,
                            SimdCmpOp::Eq => CmpOp::Eq,
                            SimdCmpOp::Gt => CmpOp::Gt,
                        };
                        let mut out = Vec::with_capacity(a_lanes.len());
                        for (la, lb) in a_lanes.into_iter().zip(b_lanes) {
                            let pred = eval_cmp(cmp_op, la, lb)?;
                            out.push(OracleScalar::mask_from_bool(mask_elem, pred));
                        }
                        values[dst.0 as usize] = Some(RtVal::SimdVec {
                            elem: mask_elem,
                            lanes: out,
                        });
                    }
                    NirInst::VSelect {
                        dst,
                        mask,
                        on_true,
                        on_false,
                    } => {
                        self.report.simd_ops_checked += 1;
                        let RtVal::SimdVec { lanes: m_lanes, .. } =
                            self.eval_operand(*mask, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VSelect mask must be SIMD vec".to_string()));
                        };
                        let RtVal::SimdVec {
                            elem,
                            lanes: t_lanes,
                        } = self.eval_operand(*on_true, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError(
                                "VSelect on_true must be SIMD vec".to_string(),
                            ));
                        };
                        let RtVal::SimdVec { lanes: f_lanes, .. } =
                            self.eval_operand(*on_false, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError(
                                "VSelect on_false must be SIMD vec".to_string(),
                            ));
                        };
                        let out: Vec<OracleScalar> = m_lanes
                            .into_iter()
                            .zip(t_lanes)
                            .zip(f_lanes)
                            .map(|((m, t), f)| if m.is_nonzero_int() { t } else { f })
                            .collect();
                        values[dst.0 as usize] = Some(RtVal::SimdVec { elem, lanes: out });
                    }
                    NirInst::VReduce { dst, op, vec } => {
                        self.report.simd_ops_checked += 1;
                        let RtVal::SimdVec { elem, lanes } =
                            self.eval_operand(*vec, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError(
                                "VReduce operand must be SIMD vec".to_string(),
                            ));
                        };
                        let mut acc = lanes
                            .first()
                            .copied()
                            .unwrap_or_else(|| OracleScalar::zero(elem));
                        let bin_op = match *op {
                            SimdReduceOp::Add => NirBinOp::Add,
                            SimdReduceOp::Max => NirBinOp::Max,
                            SimdReduceOp::Min => NirBinOp::Min,
                        };
                        for &lane in lanes.iter().skip(1) {
                            acc = eval_scalar_binop(bin_op, acc, lane, false)?;
                        }
                        values[dst.0 as usize] = Some(RtVal::Scalar(acc));
                    }
                    NirInst::VExtract { dst, vec, lane } => {
                        self.report.simd_ops_checked += 1;
                        let RtVal::SimdVec { elem, lanes } =
                            self.eval_operand(*vec, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError(
                                "VExtract operand must be SIMD vec".to_string(),
                            ));
                        };
                        let idx = usize::from(*lane);
                        if let Some(&sc) = lanes.get(idx) {
                            values[dst.0 as usize] = Some(RtVal::Scalar(sc));
                        } else {
                            if self.record_ub_simple(
                                func,
                                cur_bb,
                                Some(inst_idx),
                                UbKind::OutOfBounds,
                                format!(
                                    "v_extract lane {idx} out of bounds for vec<{}, {}>",
                                    elem.name(),
                                    lanes.len()
                                ),
                            ) {
                                return Ok(None);
                            }
                            values[dst.0 as usize] = Some(RtVal::Scalar(OracleScalar::zero(elem)));
                        }
                    }
                    NirInst::VShuffle {
                        dst,
                        lhs,
                        rhs,
                        indices,
                    } => {
                        self.report.simd_ops_checked += 1;
                        let RtVal::SimdVec {
                            elem,
                            lanes: a_lanes,
                        } = self.eval_operand(*lhs, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VShuffle lhs must be SIMD vec".to_string()));
                        };
                        let RtVal::SimdVec { lanes: b_lanes, .. } =
                            self.eval_operand(*rhs, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError("VShuffle rhs must be SIMD vec".to_string()));
                        };
                        let total = a_lanes.len() + b_lanes.len();
                        let mut out = Vec::with_capacity(indices.len());
                        for &idx_u16 in indices {
                            let idx = usize::from(idx_u16);
                            if idx < a_lanes.len() {
                                out.push(a_lanes[idx]);
                            } else if idx < total {
                                out.push(b_lanes[idx - a_lanes.len()]);
                            } else {
                                if self.record_ub_simple(
                                    func,
                                    cur_bb,
                                    Some(inst_idx),
                                    UbKind::OutOfBounds,
                                    format!(
                                        "v_shuffle index {idx} out of bounds (total lanes {total})"
                                    ),
                                ) {
                                    return Ok(None);
                                }
                                out.push(OracleScalar::zero(elem));
                            }
                        }
                        values[dst.0 as usize] = Some(RtVal::SimdVec { elem, lanes: out });
                    }
                    // --- !N1 Reflex Capsule Instructions ---
                    NirInst::CellLookup {
                        dst,
                        cell_id,
                        row_index,
                    } => {
                        self.report.loads_checked += 1;
                        let idx_val = self
                            .eval_scalar(*row_index, &values, func, cur_bb, inst_idx)?
                            .as_f64()
                            .ok_or_else(|| {
                                UbOracleError("cell_lookup expects f64 row_index".to_string())
                            })?;
                        let cell = self.module.cell(*cell_id).ok_or_else(|| {
                            UbOracleError(format!("reflex cell ~{cell_id} not found"))
                        })?;
                        let rows = usize::from(cell.rows);
                        let raw_idx = idx_val.floor() as isize;
                        let row = raw_idx.rem_euclid(rows as isize) as usize;
                        values[dst.0 as usize] = Some(RtVal::ReflexVec(cell.decode_row(row)));
                    }
                    NirInst::CellMatVec {
                        dst,
                        cell_id,
                        vector,
                    } => {
                        self.report.loads_checked += 1;
                        let RtVal::ReflexVec(xs) =
                            self.eval_operand(*vector, &values, func, cur_bb, inst_idx)?
                        else {
                            return Err(UbOracleError(
                                "cell_matvec expects ReflexVec operand".to_string(),
                            ));
                        };
                        let cell = self.module.cell(*cell_id).ok_or_else(|| {
                            UbOracleError(format!("reflex cell ~{cell_id} not found"))
                        })?;
                        values[dst.0 as usize] = Some(RtVal::ReflexVec(cell.mat_vec(&xs)));
                    }
                    NirInst::VecPack { dst, items } => {
                        let mut out = Vec::with_capacity(items.len());
                        for item in items {
                            let s = self
                                .eval_scalar(*item, &values, func, cur_bb, inst_idx)?
                                .as_f64()
                                .ok_or_else(|| {
                                    UbOracleError("vec_pack items must be f64".to_string())
                                })?;
                            out.push(s);
                        }
                        values[dst.0 as usize] = Some(RtVal::ReflexVec(out));
                    }
                    NirInst::SeqBufNew { slot, capacity } => {
                        let entry = slots.get_mut(slot.0 as usize).ok_or_else(|| {
                            UbOracleError(format!("slot $s{} out of bounds", slot.0))
                        })?;
                        *entry = Some(RtVal::SeqBuf {
                            scalars: Vec::with_capacity(usize::from(*capacity)),
                            vecs: Vec::new(),
                        });
                    }
                    NirInst::SeqBufPush { slot, elem } => {
                        let val = self.eval_operand(*elem, &values, func, cur_bb, inst_idx)?;
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .and_then(Option::as_mut)
                            .ok_or_else(|| {
                                UbOracleError(format!("uninitialized seq_buf slot $s{}", slot.0))
                            })?;
                        let RtVal::SeqBuf { scalars, vecs } = entry else {
                            return Err(UbOracleError(format!(
                                "slot $s{} is not a seq_buf",
                                slot.0
                            )));
                        };
                        match val {
                            RtVal::Scalar(OracleScalar::F64(s)) => scalars.push(s),
                            RtVal::ReflexVec(v) => vecs.push(v),
                            other => {
                                return Err(UbOracleError(format!(
                                    "unsupported seq_buf_push element `{other:?}`"
                                )));
                            }
                        }
                    }
                    NirInst::SeqBufFinish { dst, slot } => {
                        let entry = slots
                            .get_mut(slot.0 as usize)
                            .and_then(Option::take)
                            .ok_or_else(|| {
                                UbOracleError(format!("uninitialized seq_buf slot $s{}", slot.0))
                            })?;
                        let RtVal::SeqBuf { scalars, vecs } = entry else {
                            return Err(UbOracleError(format!(
                                "slot $s{} is not a seq_buf",
                                slot.0
                            )));
                        };
                        let result = if !vecs.is_empty() {
                            RtVal::ReflexSeq(vecs)
                        } else {
                            RtVal::ReflexVec(scalars)
                        };
                        values[dst.0 as usize] = Some(result);
                    }
                }
            }

            // Execute CFG terminator.
            self.burn_fuel(1)?;
            match &block.terminator {
                NirTerminator::Jump(target) => {
                    cur_bb = *target;
                }
                NirTerminator::CondBranch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let c = self
                        .eval_scalar(*cond, &values, func, cur_bb, block.insts.len())?
                        .as_bool()
                        .ok_or_else(|| {
                            UbOracleError("cond_branch condition must be bool".to_string())
                        })?;
                    let next_bb = if c { *then_bb } else { *else_bb };
                    // If taking the body edge of a `par_for` header, fork a fresh concurrent thread!
                    if c {
                        if let Some(lp) = active_loops.last_mut() {
                            if lp.header == cur_bb
                                && lp.exit != next_bb
                                && lp.is_parallel
                                && self.config.check_par_for_races
                            {
                                let child = self.mem.fork_thread(lp.parent_thread);
                                lp.spawned_threads.push(child);
                                self.mem.set_current_thread(child);
                            }
                        }
                    }
                    cur_bb = next_bb;
                }
                NirTerminator::Return(Some(op)) => {
                    let val = self.eval_operand(*op, &values, func, cur_bb, block.insts.len())?;
                    self.finish_loops_on_return(&mut active_loops, frame_depth);
                    return Ok(Some(val));
                }
                NirTerminator::Return(None) => {
                    self.finish_loops_on_return(&mut active_loops, frame_depth);
                    return Ok(None);
                }
                NirTerminator::Unreachable => {
                    return Err(UbOracleError(format!(
                        "function `{}` reached `unreachable` terminator at bb{}",
                        func.name, cur_bb.0
                    )));
                }
            }
        }
    }

    fn finish_loops_on_return(&mut self, active_loops: &mut Vec<ActiveLoop>, frame_depth: usize) {
        while let Some(lp) = active_loops.pop() {
            let depth = active_loops.len() + 1;
            self.mem.pop_loop_iteration_tags(frame_depth, depth);
            if lp.is_parallel && self.config.check_par_for_races {
                for child in lp.spawned_threads {
                    self.mem.join_thread(lp.parent_thread, child);
                }
                self.mem.set_current_thread(lp.parent_thread);
            }
        }
    }

    fn eval_operand(
        &self,
        op: NirOperand,
        values: &[Option<RtVal>],
        func: &NirFunction,
        bb: BlockId,
        inst_idx: usize,
    ) -> Result<RtVal, UbOracleError> {
        match op {
            NirOperand::Value(ValueId(id)) => values
                .get(id as usize)
                .and_then(Clone::clone)
                .ok_or_else(|| {
                    UbOracleError(format!(
                        "uninitialized SSA value %v{id} in `{}` @bb{}:inst#{inst_idx}",
                        func.name, bb.0
                    ))
                }),
            NirOperand::Const(c) => {
                let mut sc = OracleScalar::from_const(c);
                if func.total_arith {
                    if let OracleScalar::F64(x) = sc {
                        sc = OracleScalar::F64(sanitize_f64(x));
                    }
                }
                Ok(RtVal::Scalar(sc))
            }
        }
    }

    fn eval_scalar(
        &self,
        op: NirOperand,
        values: &[Option<RtVal>],
        func: &NirFunction,
        bb: BlockId,
        inst_idx: usize,
    ) -> Result<OracleScalar, UbOracleError> {
        match self.eval_operand(op, values, func, bb, inst_idx)? {
            RtVal::Scalar(s) => Ok(s),
            other => Err(UbOracleError(format!(
                "expected scalar operand in `{}` @bb{}:inst#{inst_idx}, got `{other:?}`",
                func.name, bb.0
            ))),
        }
    }
}

// ============================================================================
// Total Arithmetic, Bitwise, Float & Cast Helpers (100% Parity with JIT/LLVM)
// ============================================================================

fn mul_hi_u128(a: u128, b: u128) -> u128 {
    let a_lo = a & 0xFFFF_FFFF_FFFF_FFFF;
    let a_hi = a >> 64;
    let b_lo = b & 0xFFFF_FFFF_FFFF_FFFF;
    let b_hi = b >> 64;

    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    let mid = (p0 >> 64) + (p1 & 0xFFFF_FFFF_FFFF_FFFF) + (p2 & 0xFFFF_FFFF_FFFF_FFFF);
    p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64)
}

fn mul_hi_i128(a: i128, b: i128) -> i128 {
    let hi_u = mul_hi_u128(a as u128, b as u128);
    let mut hi = hi_u as i128;
    if a < 0 {
        hi = hi.wrapping_sub(b);
    }
    if b < 0 {
        hi = hi.wrapping_sub(a);
    }
    hi
}

macro_rules! eval_signed_int_binop {
    ($op:expr, $a:expr, $b:expr, $ty:ty, $wide:ty, $bits:expr, $variant:ident) => {{
        let mask = ($bits - 1) as u32;
        let out: $ty = match $op {
            NirBinOp::Add => $a.wrapping_add($b),
            NirBinOp::Sub => $a.wrapping_sub($b),
            NirBinOp::Mul => $a.wrapping_mul($b),
            NirBinOp::Div => {
                if $b == 0 {
                    0
                } else if $a == <$ty>::MIN && $b == -1 {
                    <$ty>::MIN
                } else {
                    $a.wrapping_div($b)
                }
            }
            NirBinOp::Rem => {
                if $b == 0 || ($a == <$ty>::MIN && $b == -1) {
                    0
                } else {
                    $a.wrapping_rem($b)
                }
            }
            NirBinOp::Min => $a.min($b),
            NirBinOp::Max => $a.max($b),
            NirBinOp::And => $a & $b,
            NirBinOp::Or => $a | $b,
            NirBinOp::Xor => $a ^ $b,
            NirBinOp::Shl => $a.wrapping_shl(($b as u32) & mask),
            NirBinOp::Shr => $a.wrapping_shr(($b as u32) & mask),
            NirBinOp::Rotl => $a.rotate_left(($b as u32) & mask),
            NirBinOp::Rotr => $a.rotate_right(($b as u32) & mask),
            NirBinOp::AddSat => $a.saturating_add($b),
            NirBinOp::SubSat => $a.saturating_sub($b),
            NirBinOp::MulHi => (((($a as $wide) * ($b as $wide)) >> $bits) as $ty),
            other => {
                return Err(UbOracleError(format!(
                    "unsupported binary op `{}` on signed integer",
                    other.name()
                )));
            }
        };
        Ok(OracleScalar::$variant(out))
    }};
}

macro_rules! eval_unsigned_int_binop {
    ($op:expr, $a:expr, $b:expr, $ty:ty, $wide:ty, $bits:expr, $variant:ident) => {{
        let mask = ($bits - 1) as u32;
        let out: $ty = match $op {
            NirBinOp::Add => $a.wrapping_add($b),
            NirBinOp::Sub => $a.wrapping_sub($b),
            NirBinOp::Mul => $a.wrapping_mul($b),
            NirBinOp::Div => {
                if $b == 0 {
                    0
                } else {
                    $a / $b
                }
            }
            NirBinOp::Rem => {
                if $b == 0 {
                    0
                } else {
                    $a % $b
                }
            }
            NirBinOp::Min => $a.min($b),
            NirBinOp::Max => $a.max($b),
            NirBinOp::And => $a & $b,
            NirBinOp::Or => $a | $b,
            NirBinOp::Xor => $a ^ $b,
            NirBinOp::Shl => $a.wrapping_shl(($b as u32) & mask),
            NirBinOp::Shr => $a.wrapping_shr(($b as u32) & mask),
            NirBinOp::Rotl => $a.rotate_left(($b as u32) & mask),
            NirBinOp::Rotr => $a.rotate_right(($b as u32) & mask),
            NirBinOp::AddSat => $a.saturating_add($b),
            NirBinOp::SubSat => $a.saturating_sub($b),
            NirBinOp::MulHi => (((($a as $wide) * ($b as $wide)) >> $bits) as $ty),
            other => {
                return Err(UbOracleError(format!(
                    "unsupported binary op `{}` on unsigned integer",
                    other.name()
                )));
            }
        };
        Ok(OracleScalar::$variant(out))
    }};
}

fn eval_f64_binop(op: NirBinOp, a: f64, b: f64, total_arith: bool) -> Result<f64, UbOracleError> {
    let raw = match op {
        NirBinOp::Add => a + b,
        NirBinOp::Sub => a - b,
        NirBinOp::Mul => a * b,
        NirBinOp::Div => {
            if total_arith && b == 0.0 {
                0.0
            } else {
                a / b
            }
        }
        NirBinOp::Rem => {
            if total_arith && b == 0.0 {
                0.0
            } else {
                a % b
            }
        }
        NirBinOp::EuclidMod => {
            let m = b.abs();
            if m == 0.0 {
                0.0
            } else {
                let r = a.rem_euclid(m);
                if r >= m {
                    0.0
                } else {
                    r
                }
            }
        }
        NirBinOp::Pow => {
            if total_arith && a < 0.0 && b.fract() != 0.0 {
                0.0
            } else {
                a.powf(b)
            }
        }
        NirBinOp::Min => {
            if a < b {
                a
            } else {
                b
            }
        }
        NirBinOp::Max => {
            if a > b {
                a
            } else {
                b
            }
        }
        NirBinOp::Atan2 => a.atan2(b),
        NirBinOp::GtFloat => {
            if a > b {
                1.0
            } else {
                0.0
            }
        }
        NirBinOp::LtFloat => {
            if a < b {
                1.0
            } else {
                0.0
            }
        }
        other => {
            return Err(UbOracleError(format!(
                "unsupported binary op `{}` on f64",
                other.name()
            )));
        }
    };
    Ok(if total_arith { sanitize_f64(raw) } else { raw })
}

fn eval_f32_binop(op: NirBinOp, a: f32, b: f32) -> Result<f32, UbOracleError> {
    Ok(match op {
        NirBinOp::Add => a + b,
        NirBinOp::Sub => a - b,
        NirBinOp::Mul => a * b,
        NirBinOp::Div => a / b,
        NirBinOp::Rem => a % b,
        NirBinOp::Min => {
            if a < b {
                a
            } else {
                b
            }
        }
        NirBinOp::Max => {
            if a > b {
                a
            } else {
                b
            }
        }
        NirBinOp::Atan2 => a.atan2(b),
        NirBinOp::Pow => a.powf(b),
        other => {
            return Err(UbOracleError(format!(
                "unsupported binary op `{}` on f32",
                other.name()
            )));
        }
    })
}

fn eval_scalar_binop(
    op: NirBinOp,
    lhs: OracleScalar,
    rhs: OracleScalar,
    total_arith: bool,
) -> Result<OracleScalar, UbOracleError> {
    match (lhs, rhs) {
        (OracleScalar::I8(a), OracleScalar::I8(b)) => {
            eval_signed_int_binop!(op, a, b, i8, i16, 8, I8)
        }
        (OracleScalar::I16(a), OracleScalar::I16(b)) => {
            eval_signed_int_binop!(op, a, b, i16, i32, 16, I16)
        }
        (OracleScalar::I32(a), OracleScalar::I32(b)) => {
            eval_signed_int_binop!(op, a, b, i32, i64, 32, I32)
        }
        (OracleScalar::I64(a), OracleScalar::I64(b)) => {
            eval_signed_int_binop!(op, a, b, i64, i128, 64, I64)
        }
        (OracleScalar::I128(a), OracleScalar::I128(b)) => {
            let out = match op {
                NirBinOp::Add => a.wrapping_add(b),
                NirBinOp::Sub => a.wrapping_sub(b),
                NirBinOp::Mul => a.wrapping_mul(b),
                NirBinOp::Div => {
                    if b == 0 {
                        0
                    } else if a == i128::MIN && b == -1 {
                        i128::MIN
                    } else {
                        a.wrapping_div(b)
                    }
                }
                NirBinOp::Rem => {
                    if b == 0 || (a == i128::MIN && b == -1) {
                        0
                    } else {
                        a.wrapping_rem(b)
                    }
                }
                NirBinOp::Min => a.min(b),
                NirBinOp::Max => a.max(b),
                NirBinOp::And => a & b,
                NirBinOp::Or => a | b,
                NirBinOp::Xor => a ^ b,
                NirBinOp::Shl => a.wrapping_shl((b as u32) & 127),
                NirBinOp::Shr => a.wrapping_shr((b as u32) & 127),
                NirBinOp::Rotl => a.rotate_left((b as u32) & 127),
                NirBinOp::Rotr => a.rotate_right((b as u32) & 127),
                NirBinOp::AddSat => a.saturating_add(b),
                NirBinOp::SubSat => a.saturating_sub(b),
                NirBinOp::MulHi => mul_hi_i128(a, b),
                other => {
                    return Err(UbOracleError(format!(
                        "unsupported binary op `{}` on i128",
                        other.name()
                    )));
                }
            };
            Ok(OracleScalar::I128(out))
        }
        (OracleScalar::U8(a), OracleScalar::U8(b)) => {
            eval_unsigned_int_binop!(op, a, b, u8, u16, 8, U8)
        }
        (OracleScalar::U16(a), OracleScalar::U16(b)) => {
            eval_unsigned_int_binop!(op, a, b, u16, u32, 16, U16)
        }
        (OracleScalar::U32(a), OracleScalar::U32(b)) => {
            eval_unsigned_int_binop!(op, a, b, u32, u64, 32, U32)
        }
        (OracleScalar::U64(a), OracleScalar::U64(b)) => {
            eval_unsigned_int_binop!(op, a, b, u64, u128, 64, U64)
        }
        (OracleScalar::Usize(a), OracleScalar::Usize(b)) => {
            eval_unsigned_int_binop!(op, a, b, u64, u128, 64, Usize)
        }
        (OracleScalar::U128(a), OracleScalar::U128(b)) => {
            let out = match op {
                NirBinOp::Add => a.wrapping_add(b),
                NirBinOp::Sub => a.wrapping_sub(b),
                NirBinOp::Mul => a.wrapping_mul(b),
                NirBinOp::Div => a.checked_div(b).unwrap_or(0),
                NirBinOp::Rem => a.checked_rem(b).unwrap_or(0),
                NirBinOp::Min => a.min(b),
                NirBinOp::Max => a.max(b),
                NirBinOp::And => a & b,
                NirBinOp::Or => a | b,
                NirBinOp::Xor => a ^ b,
                NirBinOp::Shl => a.wrapping_shl((b as u32) & 127),
                NirBinOp::Shr => a.wrapping_shr((b as u32) & 127),
                NirBinOp::Rotl => a.rotate_left((b as u32) & 127),
                NirBinOp::Rotr => a.rotate_right((b as u32) & 127),
                NirBinOp::AddSat => a.saturating_add(b),
                NirBinOp::SubSat => a.saturating_sub(b),
                NirBinOp::MulHi => mul_hi_u128(a, b),
                other => {
                    return Err(UbOracleError(format!(
                        "unsupported binary op `{}` on u128",
                        other.name()
                    )));
                }
            };
            Ok(OracleScalar::U128(out))
        }
        (OracleScalar::F16(a), OracleScalar::F16(b)) => {
            let r = eval_f32_binop(op, f16_bits_to_f32(a), f16_bits_to_f32(b))?;
            Ok(OracleScalar::F16(f32_to_f16_bits(r)))
        }
        (OracleScalar::BF16(a), OracleScalar::BF16(b)) => {
            let r = eval_f32_binop(op, bf16_bits_to_f32(a), bf16_bits_to_f32(b))?;
            Ok(OracleScalar::BF16(f32_to_bf16_bits(r)))
        }
        (OracleScalar::F32(a), OracleScalar::F32(b)) => {
            Ok(OracleScalar::F32(eval_f32_binop(op, a, b)?))
        }
        (OracleScalar::F64(a), OracleScalar::F64(b)) => {
            Ok(OracleScalar::F64(eval_f64_binop(op, a, b, total_arith)?))
        }
        (OracleScalar::Bool(a), OracleScalar::Bool(b)) => {
            let out = match op {
                NirBinOp::And => a && b,
                NirBinOp::Or => a || b,
                NirBinOp::Xor => a ^ b,
                other => {
                    return Err(UbOracleError(format!(
                        "unsupported binary op `{}` on bool",
                        other.name()
                    )));
                }
            };
            Ok(OracleScalar::Bool(out))
        }
        (a, b) => Err(UbOracleError(format!(
            "binary op `{}` operand type mismatch: `{}` vs `{}`",
            op.name(),
            a.ty().name(),
            b.ty().name()
        ))),
    }
}

fn eval_binop(
    op: NirBinOp,
    lhs: RtVal,
    rhs: RtVal,
    total_arith: bool,
) -> Result<RtVal, UbOracleError> {
    if op == NirBinOp::Dot {
        let (RtVal::ReflexVec(a), RtVal::ReflexVec(b)) = (lhs, rhs) else {
            return Err(UbOracleError(
                "dot expects two ReflexVec operands".to_string(),
            ));
        };
        let d: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        return Ok(RtVal::Scalar(OracleScalar::F64(if total_arith {
            sanitize_f64(d)
        } else {
            d
        })));
    }
    if op == NirBinOp::VecIndex {
        let (RtVal::ReflexVec(xs), RtVal::Scalar(OracleScalar::F64(idx))) = (lhs, rhs) else {
            return Err(UbOracleError(
                "vec_index expects (ReflexVec, f64)".to_string(),
            ));
        };
        if xs.is_empty() {
            return Ok(RtVal::Scalar(OracleScalar::F64(0.0)));
        }
        let i = (idx.floor() as isize).rem_euclid(xs.len() as isize) as usize;
        return Ok(RtVal::Scalar(OracleScalar::F64(xs[i])));
    }

    match (lhs, rhs) {
        (RtVal::Scalar(a), RtVal::Scalar(b)) => {
            Ok(RtVal::Scalar(eval_scalar_binop(op, a, b, total_arith)?))
        }
        (RtVal::ReflexVec(xs), RtVal::Scalar(OracleScalar::F64(b))) => {
            let mut out = Vec::with_capacity(xs.len());
            for a in xs {
                out.push(eval_f64_binop(op, a, b, total_arith)?);
            }
            Ok(RtVal::ReflexVec(out))
        }
        (RtVal::Scalar(OracleScalar::F64(a)), RtVal::ReflexVec(ys)) => {
            let mut out = Vec::with_capacity(ys.len());
            for b in ys {
                out.push(eval_f64_binop(op, a, b, total_arith)?);
            }
            Ok(RtVal::ReflexVec(out))
        }
        (RtVal::ReflexVec(xs), RtVal::ReflexVec(ys)) => {
            let mut out = Vec::with_capacity(xs.len().min(ys.len()));
            for (a, b) in xs.into_iter().zip(ys) {
                out.push(eval_f64_binop(op, a, b, total_arith)?);
            }
            Ok(RtVal::ReflexVec(out))
        }
        _ => Err(UbOracleError(format!(
            "binary op `{}` operand rank/type mismatch",
            op.name()
        ))),
    }
}

fn eval_fma(
    a: OracleScalar,
    b: OracleScalar,
    c: OracleScalar,
) -> Result<OracleScalar, UbOracleError> {
    Ok(match (a, b, c) {
        (OracleScalar::F32(x), OracleScalar::F32(y), OracleScalar::F32(z)) => {
            OracleScalar::F32(x.mul_add(y, z))
        }
        (OracleScalar::F64(x), OracleScalar::F64(y), OracleScalar::F64(z)) => {
            OracleScalar::F64(x.mul_add(y, z))
        }
        (OracleScalar::F16(x), OracleScalar::F16(y), OracleScalar::F16(z)) => {
            let r = f16_bits_to_f32(x) * f16_bits_to_f32(y) + f16_bits_to_f32(z);
            OracleScalar::F16(f32_to_f16_bits(r))
        }
        (OracleScalar::BF16(x), OracleScalar::BF16(y), OracleScalar::BF16(z)) => {
            let r = bf16_bits_to_f32(x) * bf16_bits_to_f32(y) + bf16_bits_to_f32(z);
            OracleScalar::BF16(f32_to_bf16_bits(r))
        }
        (OracleScalar::I8(x), OracleScalar::I8(y), OracleScalar::I8(z)) => {
            OracleScalar::I8(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::I16(x), OracleScalar::I16(y), OracleScalar::I16(z)) => {
            OracleScalar::I16(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::I32(x), OracleScalar::I32(y), OracleScalar::I32(z)) => {
            OracleScalar::I32(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::I64(x), OracleScalar::I64(y), OracleScalar::I64(z)) => {
            OracleScalar::I64(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::I128(x), OracleScalar::I128(y), OracleScalar::I128(z)) => {
            OracleScalar::I128(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::U8(x), OracleScalar::U8(y), OracleScalar::U8(z)) => {
            OracleScalar::U8(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::U16(x), OracleScalar::U16(y), OracleScalar::U16(z)) => {
            OracleScalar::U16(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::U32(x), OracleScalar::U32(y), OracleScalar::U32(z)) => {
            OracleScalar::U32(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::U64(x), OracleScalar::U64(y), OracleScalar::U64(z)) => {
            OracleScalar::U64(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::U128(x), OracleScalar::U128(y), OracleScalar::U128(z)) => {
            OracleScalar::U128(x.wrapping_mul(y).wrapping_add(z))
        }
        (OracleScalar::Usize(x), OracleScalar::Usize(y), OracleScalar::Usize(z)) => {
            OracleScalar::Usize(x.wrapping_mul(y).wrapping_add(z))
        }
        _ => return Err(UbOracleError("fma operand type mismatch".to_string())),
    })
}

fn eval_clamp(
    x: OracleScalar,
    lo: OracleScalar,
    hi: OracleScalar,
    total_arith: bool,
) -> Result<OracleScalar, UbOracleError> {
    if total_arith {
        if let (OracleScalar::F64(xv), OracleScalar::F64(lov), OracleScalar::F64(hiv)) = (x, lo, hi)
        {
            let (min_b, max_b) = if lov <= hiv { (lov, hiv) } else { (hiv, lov) };
            return Ok(OracleScalar::F64(sanitize_f64(xv.clamp(min_b, max_b))));
        }
    }
    let hi_cl = if eval_cmp(CmpOp::Gt, x, hi)? { hi } else { x };
    Ok(if eval_cmp(CmpOp::Lt, x, lo)? {
        lo
    } else {
        hi_cl
    })
}

fn int_bit_count_to_scalar(count: u32, dst_st: ScalarType) -> Result<OracleScalar, UbOracleError> {
    Ok(match dst_st {
        ScalarType::I8 => OracleScalar::I8(count as i8),
        ScalarType::I16 => OracleScalar::I16(count as i16),
        ScalarType::I32 => OracleScalar::I32(count as i32),
        ScalarType::I64 => OracleScalar::I64(i64::from(count)),
        ScalarType::I128 => OracleScalar::I128(i128::from(count)),
        ScalarType::U8 => OracleScalar::U8(count as u8),
        ScalarType::U16 => OracleScalar::U16(count as u16),
        ScalarType::U32 => OracleScalar::U32(count),
        ScalarType::U64 => OracleScalar::U64(u64::from(count)),
        ScalarType::U128 => OracleScalar::U128(u128::from(count)),
        ScalarType::Usize => OracleScalar::Usize(u64::from(count)),
        other => {
            return Err(UbOracleError(format!(
                "invalid integer destination `{}` for bit-count op",
                other.name()
            )));
        }
    })
}

fn eval_f32_unary(op: NirUnaryOp, x: f32) -> Result<f32, UbOracleError> {
    Ok(match op {
        NirUnaryOp::Neg => -x,
        NirUnaryOp::Abs => x.abs(),
        NirUnaryOp::Sqrt => (if x > 0.0 { x } else { 0.0 }).sqrt(),
        NirUnaryOp::Sin => x.sin(),
        NirUnaryOp::Cos => x.cos(),
        NirUnaryOp::Tanh => x.tanh(),
        NirUnaryOp::Exp => x.exp(),
        NirUnaryOp::Floor => x.floor(),
        other => {
            return Err(UbOracleError(format!(
                "unsupported unary op `{}` on float",
                other.name()
            )));
        }
    })
}

fn eval_f64_unary(op: NirUnaryOp, x: f64, total_arith: bool) -> Result<f64, UbOracleError> {
    let raw = match op {
        NirUnaryOp::Neg => -x,
        NirUnaryOp::Abs => x.abs(),
        NirUnaryOp::Sqrt => (if x > 0.0 { x } else { 0.0 }).sqrt(),
        NirUnaryOp::Sin => x.sin(),
        NirUnaryOp::Cos => x.cos(),
        NirUnaryOp::Tanh => x.tanh(),
        NirUnaryOp::Exp => {
            if total_arith {
                x.clamp(-80.0, 80.0).exp()
            } else {
                x.exp()
            }
        }
        NirUnaryOp::Floor => x.floor(),
        other => {
            return Err(UbOracleError(format!(
                "unsupported unary op `{}` on f64",
                other.name()
            )));
        }
    };
    Ok(if total_arith { sanitize_f64(raw) } else { raw })
}

fn eval_unary(
    op: NirUnaryOp,
    val: RtVal,
    dst_ty: &NirType,
    total_arith: bool,
) -> Result<RtVal, UbOracleError> {
    match (op, val) {
        (NirUnaryOp::ArgMax, RtVal::ReflexVec(xs)) => {
            let mut best_idx = 0usize;
            let mut best_val = f64::NEG_INFINITY;
            for (idx, &v) in xs.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
            }
            Ok(RtVal::Scalar(OracleScalar::F64(best_idx as f64)))
        }
        (NirUnaryOp::Sum, RtVal::ReflexVec(xs)) => {
            let s: f64 = xs.iter().copied().sum();
            Ok(RtVal::Scalar(OracleScalar::F64(if total_arith {
                sanitize_f64(s)
            } else {
                s
            })))
        }
        (_, RtVal::ReflexVec(xs)) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                out.push(eval_f64_unary(op, x, total_arith)?);
            }
            Ok(RtVal::ReflexVec(out))
        }
        (_, RtVal::Scalar(sc)) => {
            let dst_st = match *dst_ty {
                NirType::Scalar(s) => s,
                _ => sc.ty(),
            };
            if matches!(op, NirUnaryOp::Popcnt | NirUnaryOp::Clz | NirUnaryOp::Ctz) {
                let cnt = match (op, sc) {
                    (NirUnaryOp::Popcnt, OracleScalar::I8(v)) => v.count_ones(),
                    (NirUnaryOp::Popcnt, OracleScalar::I16(v)) => v.count_ones(),
                    (NirUnaryOp::Popcnt, OracleScalar::I32(v)) => v.count_ones(),
                    (NirUnaryOp::Popcnt, OracleScalar::I64(v)) => v.count_ones(),
                    (NirUnaryOp::Popcnt, OracleScalar::I128(v)) => v.count_ones(),
                    (NirUnaryOp::Popcnt, OracleScalar::U8(v)) => v.count_ones(),
                    (NirUnaryOp::Popcnt, OracleScalar::U16(v)) => v.count_ones(),
                    (NirUnaryOp::Popcnt, OracleScalar::U32(v)) => v.count_ones(),
                    (NirUnaryOp::Popcnt, OracleScalar::U64(v) | OracleScalar::Usize(v)) => {
                        v.count_ones()
                    }
                    (NirUnaryOp::Popcnt, OracleScalar::U128(v)) => v.count_ones(),

                    (NirUnaryOp::Clz, OracleScalar::I8(v)) => v.leading_zeros(),
                    (NirUnaryOp::Clz, OracleScalar::I16(v)) => v.leading_zeros(),
                    (NirUnaryOp::Clz, OracleScalar::I32(v)) => v.leading_zeros(),
                    (NirUnaryOp::Clz, OracleScalar::I64(v)) => v.leading_zeros(),
                    (NirUnaryOp::Clz, OracleScalar::I128(v)) => v.leading_zeros(),
                    (NirUnaryOp::Clz, OracleScalar::U8(v)) => v.leading_zeros(),
                    (NirUnaryOp::Clz, OracleScalar::U16(v)) => v.leading_zeros(),
                    (NirUnaryOp::Clz, OracleScalar::U32(v)) => v.leading_zeros(),
                    (NirUnaryOp::Clz, OracleScalar::U64(v) | OracleScalar::Usize(v)) => {
                        v.leading_zeros()
                    }
                    (NirUnaryOp::Clz, OracleScalar::U128(v)) => v.leading_zeros(),

                    (NirUnaryOp::Ctz, OracleScalar::I8(v)) => v.trailing_zeros(),
                    (NirUnaryOp::Ctz, OracleScalar::I16(v)) => v.trailing_zeros(),
                    (NirUnaryOp::Ctz, OracleScalar::I32(v)) => v.trailing_zeros(),
                    (NirUnaryOp::Ctz, OracleScalar::I64(v)) => v.trailing_zeros(),
                    (NirUnaryOp::Ctz, OracleScalar::I128(v)) => v.trailing_zeros(),
                    (NirUnaryOp::Ctz, OracleScalar::U8(v)) => v.trailing_zeros(),
                    (NirUnaryOp::Ctz, OracleScalar::U16(v)) => v.trailing_zeros(),
                    (NirUnaryOp::Ctz, OracleScalar::U32(v)) => v.trailing_zeros(),
                    (NirUnaryOp::Ctz, OracleScalar::U64(v) | OracleScalar::Usize(v)) => {
                        v.trailing_zeros()
                    }
                    (NirUnaryOp::Ctz, OracleScalar::U128(v)) => v.trailing_zeros(),
                    _ => {
                        return Err(UbOracleError(format!(
                            "bit-count op `{}` unsupported on `{}`",
                            op.name(),
                            sc.ty().name()
                        )));
                    }
                };
                return Ok(RtVal::Scalar(int_bit_count_to_scalar(cnt, dst_st)?));
            }

            let res = match sc {
                OracleScalar::F16(bits) => {
                    let f = eval_f32_unary(op, f16_bits_to_f32(bits))?;
                    OracleScalar::F16(f32_to_f16_bits(f))
                }
                OracleScalar::BF16(bits) => {
                    let f = eval_f32_unary(op, bf16_bits_to_f32(bits))?;
                    OracleScalar::BF16(f32_to_bf16_bits(f))
                }
                OracleScalar::F32(x) => OracleScalar::F32(eval_f32_unary(op, x)?),
                OracleScalar::F64(x) => OracleScalar::F64(eval_f64_unary(op, x, total_arith)?),
                OracleScalar::Bool(b) => match op {
                    NirUnaryOp::Not => OracleScalar::Bool(!b),
                    other => {
                        return Err(UbOracleError(format!(
                            "unary op `{}` unsupported on bool",
                            other.name()
                        )));
                    }
                },
                OracleScalar::I8(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::I8(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::I8(v.wrapping_abs()),
                    NirUnaryOp::Not => OracleScalar::I8(!v),
                    NirUnaryOp::Bswap => OracleScalar::I8(v),
                    NirUnaryOp::Bitrev => OracleScalar::I8(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported i8 unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::I16(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::I16(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::I16(v.wrapping_abs()),
                    NirUnaryOp::Not => OracleScalar::I16(!v),
                    NirUnaryOp::Bswap => OracleScalar::I16(v.swap_bytes()),
                    NirUnaryOp::Bitrev => OracleScalar::I16(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported i16 unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::I32(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::I32(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::I32(v.wrapping_abs()),
                    NirUnaryOp::Not => OracleScalar::I32(!v),
                    NirUnaryOp::Bswap => OracleScalar::I32(v.swap_bytes()),
                    NirUnaryOp::Bitrev => OracleScalar::I32(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported i32 unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::I64(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::I64(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::I64(v.wrapping_abs()),
                    NirUnaryOp::Not => OracleScalar::I64(!v),
                    NirUnaryOp::Bswap => OracleScalar::I64(v.swap_bytes()),
                    NirUnaryOp::Bitrev => OracleScalar::I64(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported i64 unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::I128(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::I128(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::I128(v.wrapping_abs()),
                    NirUnaryOp::Not => OracleScalar::I128(!v),
                    NirUnaryOp::Bswap => OracleScalar::I128(v.swap_bytes()),
                    NirUnaryOp::Bitrev => OracleScalar::I128(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported i128 unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::U8(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::U8(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::U8(v),
                    NirUnaryOp::Not => OracleScalar::U8(!v),
                    NirUnaryOp::Bswap => OracleScalar::U8(v),
                    NirUnaryOp::Bitrev => OracleScalar::U8(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported u8 unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::U16(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::U16(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::U16(v),
                    NirUnaryOp::Not => OracleScalar::U16(!v),
                    NirUnaryOp::Bswap => OracleScalar::U16(v.swap_bytes()),
                    NirUnaryOp::Bitrev => OracleScalar::U16(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported u16 unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::U32(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::U32(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::U32(v),
                    NirUnaryOp::Not => OracleScalar::U32(!v),
                    NirUnaryOp::Bswap => OracleScalar::U32(v.swap_bytes()),
                    NirUnaryOp::Bitrev => OracleScalar::U32(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported u32 unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::U64(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::U64(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::U64(v),
                    NirUnaryOp::Not => OracleScalar::U64(!v),
                    NirUnaryOp::Bswap => OracleScalar::U64(v.swap_bytes()),
                    NirUnaryOp::Bitrev => OracleScalar::U64(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported u64 unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::Usize(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::Usize(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::Usize(v),
                    NirUnaryOp::Not => OracleScalar::Usize(!v),
                    NirUnaryOp::Bswap => OracleScalar::Usize(v.swap_bytes()),
                    NirUnaryOp::Bitrev => OracleScalar::Usize(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported usize unary `{}`",
                            op.name()
                        )))
                    }
                },
                OracleScalar::U128(v) => match op {
                    NirUnaryOp::Neg => OracleScalar::U128(v.wrapping_neg()),
                    NirUnaryOp::Abs => OracleScalar::U128(v),
                    NirUnaryOp::Not => OracleScalar::U128(!v),
                    NirUnaryOp::Bswap => OracleScalar::U128(v.swap_bytes()),
                    NirUnaryOp::Bitrev => OracleScalar::U128(v.reverse_bits()),
                    _ => {
                        return Err(UbOracleError(format!(
                            "unsupported u128 unary `{}`",
                            op.name()
                        )))
                    }
                },
            };
            Ok(RtVal::Scalar(res))
        }
        _ => Err(UbOracleError(format!(
            "unsupported unary op `{}` for runtime value",
            op.name()
        ))),
    }
}

macro_rules! cmp_ord {
    ($op:expr, $a:expr, $b:expr) => {
        match $op {
            CmpOp::Eq => $a == $b,
            CmpOp::Ne => $a != $b,
            CmpOp::Lt => $a < $b,
            CmpOp::Le => $a <= $b,
            CmpOp::Gt => $a > $b,
            CmpOp::Ge => $a >= $b,
        }
    };
}

fn eval_cmp(op: CmpOp, lhs: OracleScalar, rhs: OracleScalar) -> Result<bool, UbOracleError> {
    Ok(match (lhs, rhs) {
        (OracleScalar::I8(a), OracleScalar::I8(b)) => cmp_ord!(op, a, b),
        (OracleScalar::I16(a), OracleScalar::I16(b)) => cmp_ord!(op, a, b),
        (OracleScalar::I32(a), OracleScalar::I32(b)) => cmp_ord!(op, a, b),
        (OracleScalar::I64(a), OracleScalar::I64(b)) => cmp_ord!(op, a, b),
        (OracleScalar::I128(a), OracleScalar::I128(b)) => cmp_ord!(op, a, b),
        (OracleScalar::U8(a), OracleScalar::U8(b)) => cmp_ord!(op, a, b),
        (OracleScalar::U16(a), OracleScalar::U16(b)) => cmp_ord!(op, a, b),
        (OracleScalar::U32(a), OracleScalar::U32(b)) => cmp_ord!(op, a, b),
        (OracleScalar::U64(a), OracleScalar::U64(b)) => cmp_ord!(op, a, b),
        (OracleScalar::U128(a), OracleScalar::U128(b)) => cmp_ord!(op, a, b),
        (OracleScalar::Usize(a), OracleScalar::Usize(b)) => cmp_ord!(op, a, b),
        (OracleScalar::F16(a), OracleScalar::F16(b)) => {
            cmp_ord!(op, f16_bits_to_f32(a), f16_bits_to_f32(b))
        }
        (OracleScalar::BF16(a), OracleScalar::BF16(b)) => {
            cmp_ord!(op, bf16_bits_to_f32(a), bf16_bits_to_f32(b))
        }
        (OracleScalar::F32(a), OracleScalar::F32(b)) => cmp_ord!(op, a, b),
        (OracleScalar::F64(a), OracleScalar::F64(b)) => cmp_ord!(op, a, b),
        (OracleScalar::Bool(a), OracleScalar::Bool(b)) => cmp_ord!(op, a, b),
        (a, b) => {
            return Err(UbOracleError(format!(
                "comparison type mismatch: `{}` vs `{}`",
                a.ty().name(),
                b.ty().name()
            )));
        }
    })
}

fn eval_cast(val: OracleScalar, dst: ScalarType, total_arith: bool) -> OracleScalar {
    if val.ty() == dst {
        return val;
    }
    // Promote soft floats (`f16` / `bf16`) via `f32` matching LLVM lowering.
    if let OracleScalar::F16(bits) = val {
        return eval_cast(OracleScalar::F32(f16_bits_to_f32(bits)), dst, total_arith);
    }
    if let OracleScalar::BF16(bits) = val {
        return eval_cast(OracleScalar::F32(bf16_bits_to_f32(bits)), dst, total_arith);
    }
    if dst == ScalarType::F16 {
        let OracleScalar::F32(f) = eval_cast(val, ScalarType::F32, total_arith) else {
            unreachable!()
        };
        return OracleScalar::F16(f32_to_f16_bits(f));
    }
    if dst == ScalarType::BF16 {
        let OracleScalar::F32(f) = eval_cast(val, ScalarType::F32, total_arith) else {
            unreachable!()
        };
        return OracleScalar::BF16(f32_to_bf16_bits(f));
    }

    if dst == ScalarType::Bool {
        let b = match val {
            OracleScalar::F32(f) => f != 0.0,
            OracleScalar::F64(f) => f != 0.0,
            other => other.is_nonzero_int(),
        };
        return OracleScalar::Bool(b);
    }

    if let OracleScalar::F32(f) = val {
        return match dst {
            ScalarType::I8 => OracleScalar::I8(f as i8),
            ScalarType::I16 => OracleScalar::I16(f as i16),
            ScalarType::I32 => OracleScalar::I32(f as i32),
            ScalarType::I64 => OracleScalar::I64(f as i64),
            ScalarType::I128 => OracleScalar::I128(f as i128),
            ScalarType::U8 => OracleScalar::U8(f as u8),
            ScalarType::U16 => OracleScalar::U16(f as u16),
            ScalarType::U32 => OracleScalar::U32(f as u32),
            ScalarType::U64 => OracleScalar::U64(f as u64),
            ScalarType::U128 => OracleScalar::U128(f as u128),
            ScalarType::Usize => OracleScalar::Usize(f as u64),
            ScalarType::F64 => {
                let d = f64::from(f);
                OracleScalar::F64(if total_arith { sanitize_f64(d) } else { d })
            }
            ScalarType::F32 => OracleScalar::F32(f),
            _ => unreachable!(),
        };
    }

    if let OracleScalar::F64(f) = val {
        return match dst {
            ScalarType::I8 => OracleScalar::I8(f as i8),
            ScalarType::I16 => OracleScalar::I16(f as i16),
            ScalarType::I32 => OracleScalar::I32(f as i32),
            ScalarType::I64 => OracleScalar::I64(f as i64),
            ScalarType::I128 => OracleScalar::I128(f as i128),
            ScalarType::U8 => OracleScalar::U8(f as u8),
            ScalarType::U16 => OracleScalar::U16(f as u16),
            ScalarType::U32 => OracleScalar::U32(f as u32),
            ScalarType::U64 => OracleScalar::U64(f as u64),
            ScalarType::U128 => OracleScalar::U128(f as u128),
            ScalarType::Usize => OracleScalar::Usize(f as u64),
            ScalarType::F32 => OracleScalar::F32(f as f32),
            ScalarType::F64 => OracleScalar::F64(if total_arith { sanitize_f64(f) } else { f }),
            _ => unreachable!(),
        };
    }

    // Signed integer source -> target
    if val.ty().is_signed_int() {
        let s: i128 = match val {
            OracleScalar::I8(v) => i128::from(v),
            OracleScalar::I16(v) => i128::from(v),
            OracleScalar::I32(v) => i128::from(v),
            OracleScalar::I64(v) => i128::from(v),
            OracleScalar::I128(v) => v,
            _ => unreachable!(),
        };
        return match dst {
            ScalarType::I8 => OracleScalar::I8(s as i8),
            ScalarType::I16 => OracleScalar::I16(s as i16),
            ScalarType::I32 => OracleScalar::I32(s as i32),
            ScalarType::I64 => OracleScalar::I64(s as i64),
            ScalarType::I128 => OracleScalar::I128(s),
            ScalarType::U8 => OracleScalar::U8(s as u8),
            ScalarType::U16 => OracleScalar::U16(s as u16),
            ScalarType::U32 => OracleScalar::U32(s as u32),
            ScalarType::U64 => OracleScalar::U64(s as u64),
            ScalarType::U128 => OracleScalar::U128(s as u128),
            ScalarType::Usize => OracleScalar::Usize(s as u64),
            ScalarType::F32 => OracleScalar::F32(s as f32),
            ScalarType::F64 => {
                let d = s as f64;
                OracleScalar::F64(if total_arith { sanitize_f64(d) } else { d })
            }
            _ => unreachable!(),
        };
    }

    // Unsigned integer / bool source -> target
    let u: u128 = match val {
        OracleScalar::U8(v) => u128::from(v),
        OracleScalar::U16(v) => u128::from(v),
        OracleScalar::U32(v) => u128::from(v),
        OracleScalar::U64(v) | OracleScalar::Usize(v) => u128::from(v),
        OracleScalar::U128(v) => v,
        OracleScalar::Bool(b) => u128::from(b),
        _ => unreachable!(),
    };
    match dst {
        ScalarType::I8 => OracleScalar::I8(u as i8),
        ScalarType::I16 => OracleScalar::I16(u as i16),
        ScalarType::I32 => OracleScalar::I32(u as i32),
        ScalarType::I64 => OracleScalar::I64(u as i64),
        ScalarType::I128 => OracleScalar::I128(u as i128),
        ScalarType::U8 => OracleScalar::U8(u as u8),
        ScalarType::U16 => OracleScalar::U16(u as u16),
        ScalarType::U32 => OracleScalar::U32(u as u32),
        ScalarType::U64 => OracleScalar::U64(u as u64),
        ScalarType::U128 => OracleScalar::U128(u),
        ScalarType::Usize => OracleScalar::Usize(u as u64),
        ScalarType::F32 => OracleScalar::F32(u as f32),
        ScalarType::F64 => {
            let d = u as f64;
            OracleScalar::F64(if total_arith { sanitize_f64(d) } else { d })
        }
        _ => unreachable!(),
    }
}
