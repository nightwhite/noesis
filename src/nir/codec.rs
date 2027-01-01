//! Lossless `.noeb` v2 (`NOE\x02`) Binary Capsule Codec for Unified `NIR`.
//!
//! Wire format:
//! - `[0..4]`   : Magic header `b"NOE\x02"`
//! - `[4..36]`  : Embedded 32-byte BLAKE3-256 structural hash of the canonical payload
//! - `[36..]`   : Canonical LEB128 payload:
//!   - Dialect & entry metadata
//!   - Deduplicated canonical UTF-8 string table
//!   - Columnar `NirSchema` table
//!   - Inline `@Q8` `ReflexCell` table (bit-exact `scale`/`bias` + raw quantized weights)
//!   - Typed CFG/SSA function table (signatures, dense `value_types`, slots, loop hints,
//!     and dense 1-byte-opcode CFG/SSA bytecode with implicit sequential `dst` elision)
//!
//! On decode, the embedded 32-byte BLAKE3-256 hash is verified BEFORE parsing and
//! again against the decoded module's canonical payload, rejecting any corrupted byte,
//! truncation, trailing garbage, or hash mismatch.

use std::collections::HashMap;
use std::fmt;

use crate::ir::ReflexCell;
use crate::nir::hash::{blake3_256, digest_to_hex};
use crate::nir::ir::{
    BlockId, NirBinOp, NirBlock, NirConst, NirDialect, NirExternFn, NirFunction, NirInst,
    NirLoopHint, NirLoopKind, NirModule, NirOperand, NirParam, NirSchema, NirSchemaField, NirSlot,
    NirTerminator, NirType, NirUnaryOp, SlotId, ValueId,
};
use crate::sys::ast::{
    is_valid_align, CmpOp, ContractClause, ContractCmp, ContractExpr, ReduceKind, ScalarType,
    SimdBinOp, SimdCmpOp, SimdReduceOp,
};

/// 4-byte magic header identifying unified `.noeb` v2 binary capsules.
pub const NOEB_V2_MAGIC: &[u8; 4] = b"NOE\x02";

const HEADER_LEN: usize = 4 + 32;
const FLAG_TOTAL_ARITH: u8 = 0x01;
const FLAG_CANONICAL_PARAMS: u8 = 0x02;
const OP_IMPLICIT_DST: u8 = 0x80;
const EXTERN_FNS_TAG: u8 = 0xEE;

/// Error returned when decoding or verifying a `.noeb` v2 binary capsule fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoebV2Error(pub String);

impl fmt::Display for NoebV2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "noesis .noeb v2 error: {}", self.0)
    }
}

impl std::error::Error for NoebV2Error {}

/// Encodes a [`NirModule`] into a lossless, integrity-checked `.noeb` v2 binary capsule.
pub fn encode_noeb_v2(module: &NirModule) -> Vec<u8> {
    let payload = encode_canonical_payload(module);
    let digest = blake3_256(&payload);

    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(NOEB_V2_MAGIC);
    out.extend_from_slice(&digest);
    out.extend_from_slice(&payload);
    out
}

/// Decodes and integrity-verifies a `.noeb` v2 binary capsule back into a [`NirModule`].
pub fn decode_noeb_v2(bytes: &[u8]) -> Result<NirModule, NoebV2Error> {
    if bytes.len() < HEADER_LEN {
        return Err(NoebV2Error(format!(
            "truncated .noeb v2 capsule: expected at least {HEADER_LEN} bytes, got {}",
            bytes.len()
        )));
    }
    if &bytes[..4] != NOEB_V2_MAGIC {
        return Err(NoebV2Error(
            "invalid or missing NOE\\x02 magic header".to_string(),
        ));
    }

    let mut embedded_hash = [0u8; 32];
    embedded_hash.copy_from_slice(&bytes[4..HEADER_LEN]);
    let payload = &bytes[HEADER_LEN..];

    let computed_hash = blake3_256(payload);
    if computed_hash != embedded_hash {
        return Err(NoebV2Error(format!(
            "BLAKE3-256 integrity mismatch: header={}, computed={}",
            digest_to_hex(&embedded_hash),
            digest_to_hex(&computed_hash)
        )));
    }

    let module = decode_canonical_payload(payload)?;
    module.validate().map_err(NoebV2Error)?;

    let canonical_hash = module.structural_hash();
    if canonical_hash != embedded_hash {
        return Err(NoebV2Error(format!(
            "non-canonical .noeb v2 payload: canonical_hash={}, embedded={}",
            digest_to_hex(&canonical_hash),
            digest_to_hex(&embedded_hash)
        )));
    }

    Ok(module)
}

/// Encodes the deterministic canonical payload of `module` (excluding magic and hash header).
/// Used both by [`encode_noeb_v2`] and [`NirModule::structural_hash`].
pub fn encode_canonical_payload(module: &NirModule) -> Vec<u8> {
    let strings = StringInterner::collect(module);
    let mut buf = Vec::with_capacity(256);

    // 1. Dialect & entry metadata
    buf.push(match module.dialect {
        NirDialect::ReflexN1 => 0,
        NirDialect::SystemsN2 => 1,
    });
    match module.entry {
        None => buf.push(0),
        Some(idx) => {
            buf.push(1);
            write_uleb128_u32(&mut buf, idx);
        }
    }

    // 2. Canonical deduplicated string table
    write_uleb128_u32(&mut buf, strings.table.len() as u32);
    for s in &strings.table {
        write_uleb128_u32(&mut buf, s.len() as u32);
        buf.extend_from_slice(s.as_bytes());
    }

    // 3. Schema table
    write_uleb128_u32(&mut buf, module.schemas.len() as u32);
    for schema in &module.schemas {
        write_uleb128_u32(&mut buf, strings.idx(&schema.name));
        buf.push(schema.align.map_or(0u8, |a| a as u8));
        write_uleb128_u32(&mut buf, schema.fields.len() as u32);
        for f in &schema.fields {
            write_uleb128_u32(&mut buf, strings.idx(&f.name));
            buf.push(encode_scalar_type(f.ty));
        }
    }

    // 4. Inline @Q8 ReflexCell table
    write_uleb128_u32(&mut buf, module.cells.len() as u32);
    for cell in &module.cells {
        write_uleb128_u32(&mut buf, u32::from(cell.id));
        write_uleb128_u32(&mut buf, u32::from(cell.rows));
        write_uleb128_u32(&mut buf, u32::from(cell.cols));
        write_compact_f64(&mut buf, cell.scale);
        write_compact_f64(&mut buf, cell.bias);
        buf.extend_from_slice(&cell.weights);
    }

    // 5. Typed CFG/SSA function table
    write_uleb128_u32(&mut buf, module.functions.len() as u32);
    for func in &module.functions {
        write_uleb128_u32(&mut buf, strings.idx(&func.name));
        let canonical_params = func.params.len() <= func.value_types.len()
            && func
                .params
                .iter()
                .enumerate()
                .all(|(i, p)| p.value.0 as usize == i && func.value_types[i] == p.ty);
        let mut flags = 0u8;
        if func.total_arith {
            flags |= FLAG_TOTAL_ARITH;
        }
        if canonical_params {
            flags |= FLAG_CANONICAL_PARAMS;
        }
        buf.push(flags);
        encode_nir_type(&mut buf, &func.ret_type, &strings);

        write_uleb128_u32(&mut buf, func.params.len() as u32);
        if !canonical_params {
            for p in &func.params {
                write_uleb128_u32(&mut buf, p.value.0);
                encode_nir_type(&mut buf, &p.ty, &strings);
            }
        }

        write_uleb128_u32(&mut buf, func.value_types.len() as u32);
        for ty in &func.value_types {
            encode_nir_type(&mut buf, ty, &strings);
        }

        write_uleb128_u32(&mut buf, func.slots.len() as u32);
        for slot in &func.slots {
            encode_nir_type(&mut buf, &slot.ty, &strings);
        }

        write_uleb128_u32(&mut buf, func.loop_hints.len() as u32);
        for hint in &func.loop_hints {
            write_uleb128_u32(&mut buf, hint.header.0);
            write_uleb128_u32(&mut buf, hint.latch.0);
            write_uleb128_u32(&mut buf, hint.exit.0);
            match hint.kind {
                NirLoopKind::ForRange { parallel: false } => buf.push(0),
                NirLoopKind::ForRange { parallel: true } => buf.push(1),
                NirLoopKind::WhileLt => buf.push(2),
                NirLoopKind::Reduce { kind, acc_type } => {
                    buf.push(3);
                    buf.push(encode_reduce_kind(kind));
                    buf.push(encode_scalar_type(acc_type));
                }
                NirLoopKind::ReflexGenerate { count } => {
                    buf.push(4);
                    write_uleb128_u32(&mut buf, u32::from(count));
                }
            }
        }

        let mut next_val = func.params.len() as u32;
        write_uleb128_u32(&mut buf, func.blocks.len() as u32);
        for block in &func.blocks {
            write_uleb128_u32(&mut buf, block.insts.len() as u32);
            for inst in &block.insts {
                encode_inst(&mut buf, inst, &strings, &mut next_val);
            }
            encode_terminator(&mut buf, &block.terminator);
        }
    }

    // 6. Optional External C-ABI Declarations (omitted when empty for .noeb v2 compat)
    if !module.extern_fns.is_empty() {
        buf.push(EXTERN_FNS_TAG);
        write_uleb128_u32(&mut buf, module.extern_fns.len() as u32);
        for ext in &module.extern_fns {
            write_uleb128_u32(&mut buf, strings.idx(&ext.name));
            write_uleb128_u32(&mut buf, ext.params.len() as u32);
            for p in &ext.params {
                encode_nir_type(&mut buf, p, &strings);
            }
            encode_nir_type(&mut buf, &ext.ret_type, &strings);
        }
    }

    buf
}

fn decode_canonical_payload(bytes: &[u8]) -> Result<NirModule, NoebV2Error> {
    let mut r = Reader::new(bytes);

    let dialect = match r.read_u8()? {
        0 => NirDialect::ReflexN1,
        1 => NirDialect::SystemsN2,
        other => return Err(NoebV2Error(format!("unknown NIR dialect tag {other}"))),
    };
    let entry = match r.read_u8()? {
        0 => None,
        1 => Some(r.read_uleb128_u32()?),
        other => return Err(NoebV2Error(format!("invalid entry flag {other}"))),
    };

    // String table
    let str_count = r.read_uleb128_u32()? as usize;
    let mut strings = Vec::with_capacity(str_count.min(r.remaining()));
    for _ in 0..str_count {
        let len = r.read_uleb128_u32()? as usize;
        let slice = r.read_bytes(len)?;
        let s = std::str::from_utf8(slice)
            .map_err(|e| NoebV2Error(format!("invalid UTF-8 in string table: {e}")))?;
        strings.push(s.to_string());
    }

    // Schema table
    let schema_count = r.read_uleb128_u32()? as usize;
    let mut schemas = Vec::with_capacity(schema_count.min(r.remaining()));
    for _ in 0..schema_count {
        let name = resolve_str(&strings, r.read_uleb128_u32()?)?;
        let align = match r.read_u8()? {
            0 => None,
            a if is_valid_align(u16::from(a)) => Some(u16::from(a)),
            other => return Err(NoebV2Error(format!("invalid schema alignment {other}"))),
        };
        let field_count = r.read_uleb128_u32()? as usize;
        let mut fields = Vec::with_capacity(field_count.min(r.remaining()));
        for _ in 0..field_count {
            let fname = resolve_str(&strings, r.read_uleb128_u32()?)?;
            let ty = decode_scalar_type(r.read_u8()?)?;
            fields.push(NirSchemaField { name: fname, ty });
        }
        schemas.push(NirSchema {
            name,
            align,
            fields,
        });
    }

    // ReflexCell table
    let cell_count = r.read_uleb128_u32()? as usize;
    let mut cells = Vec::with_capacity(cell_count.min(r.remaining()));
    for _ in 0..cell_count {
        let id = u16::try_from(r.read_uleb128_u32()?)
            .map_err(|_| NoebV2Error("reflex cell id exceeds u16".to_string()))?;
        let rows = u16::try_from(r.read_uleb128_u32()?)
            .map_err(|_| NoebV2Error("reflex cell rows exceed u16".to_string()))?;
        let cols = u16::try_from(r.read_uleb128_u32()?)
            .map_err(|_| NoebV2Error("reflex cell cols exceed u16".to_string()))?;
        if rows == 0 || cols == 0 {
            return Err(NoebV2Error("zero dimension in reflex cell".to_string()));
        }
        let scale = read_compact_f64(&mut r)?;
        let bias = read_compact_f64(&mut r)?;
        let w_len = usize::from(rows) * usize::from(cols);
        let weights = r.read_bytes(w_len)?.to_vec();
        cells.push(ReflexCell {
            id,
            rows,
            cols,
            scale,
            bias,
            weights,
        });
    }

    // Function table
    let fn_count = r.read_uleb128_u32()? as usize;
    let mut functions = Vec::with_capacity(fn_count.min(r.remaining()));
    for _ in 0..fn_count {
        let name = resolve_str(&strings, r.read_uleb128_u32()?)?;
        let flags = r.read_u8()?;
        if flags & !(FLAG_TOTAL_ARITH | FLAG_CANONICAL_PARAMS) != 0 {
            return Err(NoebV2Error(format!("unknown function flags 0x{flags:02x}")));
        }
        let total_arith = (flags & FLAG_TOTAL_ARITH) != 0;
        let canonical_params = (flags & FLAG_CANONICAL_PARAMS) != 0;
        let ret_type = decode_nir_type(&mut r, &strings)?;

        let param_count = r.read_uleb128_u32()? as usize;
        let mut explicit_params = Vec::new();
        if !canonical_params {
            explicit_params.reserve(param_count.min(r.remaining()));
            for _ in 0..param_count {
                let value = ValueId(r.read_uleb128_u32()?);
                let ty = decode_nir_type(&mut r, &strings)?;
                explicit_params.push(NirParam { value, ty });
            }
        }

        let val_count = r.read_uleb128_u32()? as usize;
        let mut value_types = Vec::with_capacity(val_count.min(r.remaining()));
        for _ in 0..val_count {
            value_types.push(decode_nir_type(&mut r, &strings)?);
        }

        let params = if canonical_params {
            if param_count > value_types.len() {
                return Err(NoebV2Error(
                    "canonical param count exceeds value_types length".to_string(),
                ));
            }
            (0..param_count)
                .map(|i| NirParam {
                    value: ValueId(i as u32),
                    ty: value_types[i].clone(),
                })
                .collect()
        } else {
            explicit_params
        };

        let slot_count = r.read_uleb128_u32()? as usize;
        let mut slots = Vec::with_capacity(slot_count.min(r.remaining()));
        for idx in 0..slot_count {
            let ty = decode_nir_type(&mut r, &strings)?;
            slots.push(NirSlot {
                id: SlotId(idx as u32),
                ty,
            });
        }

        let hint_count = r.read_uleb128_u32()? as usize;
        let mut loop_hints = Vec::with_capacity(hint_count.min(r.remaining()));
        for _ in 0..hint_count {
            let header = BlockId(r.read_uleb128_u32()?);
            let latch = BlockId(r.read_uleb128_u32()?);
            let exit = BlockId(r.read_uleb128_u32()?);
            let kind = match r.read_u8()? {
                0 => NirLoopKind::ForRange { parallel: false },
                1 => NirLoopKind::ForRange { parallel: true },
                2 => NirLoopKind::WhileLt,
                3 => {
                    let kind = decode_reduce_kind(r.read_u8()?)?;
                    let acc_type = decode_scalar_type(r.read_u8()?)?;
                    NirLoopKind::Reduce { kind, acc_type }
                }
                4 => {
                    let count = u16::try_from(r.read_uleb128_u32()?).map_err(|_| {
                        NoebV2Error("reflex generate count exceeds u16".to_string())
                    })?;
                    NirLoopKind::ReflexGenerate { count }
                }
                other => return Err(NoebV2Error(format!("unknown loop hint kind {other}"))),
            };
            loop_hints.push(NirLoopHint {
                header,
                latch,
                exit,
                kind,
            });
        }

        let mut next_val = params.len() as u32;
        let block_count = r.read_uleb128_u32()? as usize;
        let mut blocks = Vec::with_capacity(block_count.min(r.remaining()));
        for bb_idx in 0..block_count {
            let inst_count = r.read_uleb128_u32()? as usize;
            let mut insts = Vec::with_capacity(inst_count.min(r.remaining()));
            for _ in 0..inst_count {
                insts.push(decode_inst(&mut r, &strings, &mut next_val)?);
            }
            let terminator = decode_terminator(&mut r)?;
            blocks.push(NirBlock {
                id: BlockId(bb_idx as u32),
                insts,
                terminator,
            });
        }

        functions.push(NirFunction {
            name,
            params,
            ret_type,
            total_arith,
            value_types,
            slots,
            blocks,
            loop_hints,
        });
    }

    let mut extern_fns = Vec::new();
    if r.remaining() > 0 && r.peek_u8() == Some(EXTERN_FNS_TAG) {
        let _ = r.read_u8()?;
        let ext_count = r.read_uleb128_u32()? as usize;
        if ext_count == 0 {
            return Err(NoebV2Error(
                "non-canonical empty extern_fns section in .noeb v2".to_string(),
            ));
        }
        extern_fns.reserve(ext_count.min(r.remaining()));
        for _ in 0..ext_count {
            let name = resolve_str(&strings, r.read_uleb128_u32()?)?;
            let param_count = r.read_uleb128_u32()? as usize;
            let mut params = Vec::with_capacity(param_count.min(r.remaining()));
            for _ in 0..param_count {
                params.push(decode_nir_type(&mut r, &strings)?);
            }
            let ret_type = decode_nir_type(&mut r, &strings)?;
            extern_fns.push(NirExternFn {
                name,
                params,
                ret_type,
            });
        }
    }

    if r.remaining() != 0 {
        return Err(NoebV2Error(format!(
            "unexpected {} trailing bytes in .noeb v2 payload",
            r.remaining()
        )));
    }

    Ok(NirModule {
        dialect,
        schemas,
        cells,
        extern_fns,
        functions,
        entry,
    })
}

// ---------------------------------------------------------------------------
// Deterministic Canonical String Interner
// ---------------------------------------------------------------------------

struct StringInterner {
    table: Vec<String>,
    map: HashMap<String, u32>,
}

impl StringInterner {
    fn collect(module: &NirModule) -> Self {
        let mut interner = Self {
            table: Vec::new(),
            map: HashMap::new(),
        };
        for s in &module.schemas {
            interner.intern(&s.name);
            for f in &s.fields {
                interner.intern(&f.name);
            }
        }
        for func in &module.functions {
            interner.intern(&func.name);
            interner.intern_type(&func.ret_type);
            for p in &func.params {
                interner.intern_type(&p.ty);
            }
            for ty in &func.value_types {
                interner.intern_type(ty);
            }
            for slot in &func.slots {
                interner.intern_type(&slot.ty);
            }
            for block in &func.blocks {
                for inst in &block.insts {
                    match inst {
                        NirInst::ColRo { field, .. } | NirInst::ColMut { field, .. } => {
                            interner.intern(field);
                        }
                        NirInst::Call { callee, .. } => {
                            interner.intern(callee);
                        }
                        _ => {}
                    }
                }
            }
        }
        for ext in &module.extern_fns {
            interner.intern(&ext.name);
            interner.intern_type(&ext.ret_type);
            for p in &ext.params {
                interner.intern_type(p);
            }
        }
        interner
    }

    fn intern(&mut self, s: &str) {
        if !self.map.contains_key(s) {
            let idx = self.table.len() as u32;
            self.table.push(s.to_string());
            self.map.insert(s.to_string(), idx);
        }
    }

    fn intern_type(&mut self, ty: &NirType) {
        match ty {
            NirType::SoaRo(s) | NirType::SoaMut(s) => self.intern(s),
            _ => {}
        }
    }

    fn idx(&self, s: &str) -> u32 {
        self.map[s]
    }
}

fn resolve_str(table: &[String], idx: u32) -> Result<String, NoebV2Error> {
    table
        .get(idx as usize)
        .cloned()
        .ok_or_else(|| NoebV2Error(format!("string table index {idx} out of bounds")))
}

// ---------------------------------------------------------------------------
// Scalar, Type, Opcode & Operand Encoding
// ---------------------------------------------------------------------------

fn encode_scalar_type(s: ScalarType) -> u8 {
    match s {
        ScalarType::I8 => 0,
        ScalarType::I16 => 1,
        ScalarType::I32 => 2,
        ScalarType::I64 => 3,
        ScalarType::U8 => 4,
        ScalarType::U16 => 5,
        ScalarType::U32 => 6,
        ScalarType::U64 => 7,
        ScalarType::Usize => 8,
        ScalarType::F32 => 9,
        ScalarType::F64 => 10,
        ScalarType::Bool => 11,
        ScalarType::I128 => 12,
        ScalarType::U128 => 13,
        ScalarType::F16 => 14,
        ScalarType::BF16 => 15,
    }
}

fn decode_scalar_type(b: u8) -> Result<ScalarType, NoebV2Error> {
    match b {
        0 => Ok(ScalarType::I8),
        1 => Ok(ScalarType::I16),
        2 => Ok(ScalarType::I32),
        3 => Ok(ScalarType::I64),
        4 => Ok(ScalarType::U8),
        5 => Ok(ScalarType::U16),
        6 => Ok(ScalarType::U32),
        7 => Ok(ScalarType::U64),
        8 => Ok(ScalarType::Usize),
        9 => Ok(ScalarType::F32),
        10 => Ok(ScalarType::F64),
        11 => Ok(ScalarType::Bool),
        12 => Ok(ScalarType::I128),
        13 => Ok(ScalarType::U128),
        14 => Ok(ScalarType::F16),
        15 => Ok(ScalarType::BF16),
        other => Err(NoebV2Error(format!("unknown scalar type tag {other}"))),
    }
}

fn encode_nir_type(buf: &mut Vec<u8>, ty: &NirType, strings: &StringInterner) {
    match ty {
        NirType::Scalar(s) => buf.push(encode_scalar_type(*s)),
        NirType::RoSlice(s) => buf.push(0x10 | encode_scalar_type(*s)),
        NirType::MutSlice(s) => buf.push(0x20 | encode_scalar_type(*s)),
        NirType::Own(s) => buf.push(0x40 | encode_scalar_type(*s)),
        NirType::SoaRo(name) => {
            buf.push(0x30);
            write_uleb128_u32(buf, strings.idx(name));
        }
        NirType::SoaMut(name) => {
            buf.push(0x31);
            write_uleb128_u32(buf, strings.idx(name));
        }
        NirType::Res(ok, err) => {
            buf.push(0x32);
            buf.push(encode_scalar_type(*ok));
            buf.push(encode_scalar_type(*err));
        }
        NirType::Arena => buf.push(0x33),
        NirType::Void => buf.push(0x34),
        NirType::ReflexVec => buf.push(0x35),
        NirType::ReflexSeq => buf.push(0x36),
        NirType::ReflexBuf => buf.push(0x37),
        NirType::ReflexDyn => buf.push(0x38),
        NirType::Vec(elem, lanes) => {
            buf.push(0x39);
            buf.push(encode_scalar_type(*elem));
            write_uleb128_u32(buf, u32::from(*lanes));
        }
    }
}

fn decode_nir_type(r: &mut Reader<'_>, strings: &[String]) -> Result<NirType, NoebV2Error> {
    let tag = r.read_u8()?;
    match tag {
        0x00..=0x0F => Ok(NirType::Scalar(decode_scalar_type(tag)?)),
        0x10..=0x1F => Ok(NirType::RoSlice(decode_scalar_type(tag & 0x0F)?)),
        0x20..=0x2F => Ok(NirType::MutSlice(decode_scalar_type(tag & 0x0F)?)),
        0x40..=0x4F => Ok(NirType::Own(decode_scalar_type(tag & 0x0F)?)),
        0x30 => Ok(NirType::SoaRo(resolve_str(strings, r.read_uleb128_u32()?)?)),
        0x31 => Ok(NirType::SoaMut(resolve_str(
            strings,
            r.read_uleb128_u32()?,
        )?)),
        0x32 => {
            let ok = decode_scalar_type(r.read_u8()?)?;
            let err = decode_scalar_type(r.read_u8()?)?;
            Ok(NirType::Res(ok, err))
        }
        0x33 => Ok(NirType::Arena),
        0x34 => Ok(NirType::Void),
        0x35 => Ok(NirType::ReflexVec),
        0x36 => Ok(NirType::ReflexSeq),
        0x37 => Ok(NirType::ReflexBuf),
        0x38 => Ok(NirType::ReflexDyn),
        0x39 => {
            let elem = decode_scalar_type(r.read_u8()?)?;
            let lanes = u16::try_from(r.read_uleb128_u32()?)
                .map_err(|_| NoebV2Error("SIMD lane count exceeds u16".to_string()))?;
            Ok(NirType::Vec(elem, lanes))
        }
        other => Err(NoebV2Error(format!("unknown NIR type tag 0x{other:02x}"))),
    }
}

fn encode_reduce_kind(kind: ReduceKind) -> u8 {
    match kind {
        ReduceKind::Add => 0,
        ReduceKind::Max => 1,
        ReduceKind::Min => 2,
        ReduceKind::Xor => 3,
    }
}

fn decode_reduce_kind(b: u8) -> Result<ReduceKind, NoebV2Error> {
    match b {
        0 => Ok(ReduceKind::Add),
        1 => Ok(ReduceKind::Max),
        2 => Ok(ReduceKind::Min),
        3 => Ok(ReduceKind::Xor),
        other => Err(NoebV2Error(format!("unknown reduce kind {other}"))),
    }
}

fn bin_op_opcode(op: NirBinOp) -> u8 {
    0x40 + match op {
        NirBinOp::Add => 0,
        NirBinOp::Sub => 1,
        NirBinOp::Mul => 2,
        NirBinOp::Div => 3,
        NirBinOp::Rem => 4,
        NirBinOp::EuclidMod => 5,
        NirBinOp::Pow => 6,
        NirBinOp::Min => 7,
        NirBinOp::Max => 8,
        NirBinOp::And => 9,
        NirBinOp::Or => 10,
        NirBinOp::Xor => 11,
        NirBinOp::Shl => 12,
        NirBinOp::Shr => 13,
        NirBinOp::Atan2 => 14,
        NirBinOp::Dot => 15,
        NirBinOp::VecIndex => 16,
        NirBinOp::GtFloat => 17,
        NirBinOp::LtFloat => 18,
        NirBinOp::Rotl => 19,
        NirBinOp::Rotr => 20,
        NirBinOp::AddSat => 21,
        NirBinOp::SubSat => 22,
        NirBinOp::MulHi => 23,
    }
}

fn decode_bin_op_from_opcode(base: u8) -> NirBinOp {
    match base - 0x40 {
        0 => NirBinOp::Add,
        1 => NirBinOp::Sub,
        2 => NirBinOp::Mul,
        3 => NirBinOp::Div,
        4 => NirBinOp::Rem,
        5 => NirBinOp::EuclidMod,
        6 => NirBinOp::Pow,
        7 => NirBinOp::Min,
        8 => NirBinOp::Max,
        9 => NirBinOp::And,
        10 => NirBinOp::Or,
        11 => NirBinOp::Xor,
        12 => NirBinOp::Shl,
        13 => NirBinOp::Shr,
        14 => NirBinOp::Atan2,
        15 => NirBinOp::Dot,
        16 => NirBinOp::VecIndex,
        17 => NirBinOp::GtFloat,
        18 => NirBinOp::LtFloat,
        19 => NirBinOp::Rotl,
        20 => NirBinOp::Rotr,
        21 => NirBinOp::AddSat,
        22 => NirBinOp::SubSat,
        _ => NirBinOp::MulHi,
    }
}

fn unary_op_opcode(op: NirUnaryOp) -> u8 {
    0x60 + match op {
        NirUnaryOp::Neg => 0,
        NirUnaryOp::Abs => 1,
        NirUnaryOp::Not => 2,
        NirUnaryOp::Sqrt => 3,
        NirUnaryOp::Sin => 4,
        NirUnaryOp::Cos => 5,
        NirUnaryOp::Tanh => 6,
        NirUnaryOp::Exp => 7,
        NirUnaryOp::Floor => 8,
        NirUnaryOp::Popcnt => 9,
        NirUnaryOp::ArgMax => 10,
        NirUnaryOp::Sum => 11,
        NirUnaryOp::Clz => 12,
        NirUnaryOp::Ctz => 13,
        NirUnaryOp::Bswap => 14,
        NirUnaryOp::Bitrev => 15,
    }
}

fn decode_unary_op_from_opcode(base: u8) -> NirUnaryOp {
    match base - 0x60 {
        0 => NirUnaryOp::Neg,
        1 => NirUnaryOp::Abs,
        2 => NirUnaryOp::Not,
        3 => NirUnaryOp::Sqrt,
        4 => NirUnaryOp::Sin,
        5 => NirUnaryOp::Cos,
        6 => NirUnaryOp::Tanh,
        7 => NirUnaryOp::Exp,
        8 => NirUnaryOp::Floor,
        9 => NirUnaryOp::Popcnt,
        10 => NirUnaryOp::ArgMax,
        11 => NirUnaryOp::Sum,
        12 => NirUnaryOp::Clz,
        13 => NirUnaryOp::Ctz,
        14 => NirUnaryOp::Bswap,
        _ => NirUnaryOp::Bitrev,
    }
}

fn cmp_op_opcode(op: CmpOp) -> u8 {
    0x70 + match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    }
}

fn decode_cmp_op_from_opcode(base: u8) -> CmpOp {
    match base - 0x70 {
        0 => CmpOp::Eq,
        1 => CmpOp::Ne,
        2 => CmpOp::Lt,
        3 => CmpOp::Le,
        4 => CmpOp::Gt,
        _ => CmpOp::Ge,
    }
}

fn encode_simd_bin_op(op: SimdBinOp) -> u8 {
    match op {
        SimdBinOp::Add => 0,
        SimdBinOp::Sub => 1,
        SimdBinOp::Mul => 2,
        SimdBinOp::Div => 3,
        SimdBinOp::Min => 4,
        SimdBinOp::Max => 5,
        SimdBinOp::And => 6,
        SimdBinOp::Or => 7,
        SimdBinOp::Xor => 8,
    }
}

fn decode_simd_bin_op(b: u8) -> Result<SimdBinOp, NoebV2Error> {
    match b {
        0 => Ok(SimdBinOp::Add),
        1 => Ok(SimdBinOp::Sub),
        2 => Ok(SimdBinOp::Mul),
        3 => Ok(SimdBinOp::Div),
        4 => Ok(SimdBinOp::Min),
        5 => Ok(SimdBinOp::Max),
        6 => Ok(SimdBinOp::And),
        7 => Ok(SimdBinOp::Or),
        8 => Ok(SimdBinOp::Xor),
        other => Err(NoebV2Error(format!("unknown SIMD bin op tag {other}"))),
    }
}

fn encode_simd_cmp_op(op: SimdCmpOp) -> u8 {
    match op {
        SimdCmpOp::Lt => 0,
        SimdCmpOp::Le => 1,
        SimdCmpOp::Eq => 2,
        SimdCmpOp::Gt => 3,
    }
}

fn decode_simd_cmp_op(b: u8) -> Result<SimdCmpOp, NoebV2Error> {
    match b {
        0 => Ok(SimdCmpOp::Lt),
        1 => Ok(SimdCmpOp::Le),
        2 => Ok(SimdCmpOp::Eq),
        3 => Ok(SimdCmpOp::Gt),
        other => Err(NoebV2Error(format!("unknown SIMD cmp op tag {other}"))),
    }
}

fn encode_simd_reduce_op(op: SimdReduceOp) -> u8 {
    match op {
        SimdReduceOp::Add => 0,
        SimdReduceOp::Max => 1,
        SimdReduceOp::Min => 2,
    }
}

fn decode_simd_reduce_op(b: u8) -> Result<SimdReduceOp, NoebV2Error> {
    match b {
        0 => Ok(SimdReduceOp::Add),
        1 => Ok(SimdReduceOp::Max),
        2 => Ok(SimdReduceOp::Min),
        other => Err(NoebV2Error(format!("unknown SIMD reduce op tag {other}"))),
    }
}

fn encode_operand(buf: &mut Vec<u8>, op: NirOperand) {
    match op {
        NirOperand::Value(ValueId(v)) if v < 128 => {
            buf.push(0x80 | (v as u8));
        }
        NirOperand::Value(ValueId(v)) => {
            buf.push(0x00);
            write_uleb128_u32(buf, v);
        }
        NirOperand::Const(c) => match c {
            NirConst::I8(v) => {
                buf.push(0x01);
                buf.push(v as u8);
            }
            NirConst::I16(v) => {
                buf.push(0x02);
                write_sleb128_i64(buf, i64::from(v));
            }
            NirConst::I32(v) => {
                buf.push(0x03);
                write_sleb128_i64(buf, i64::from(v));
            }
            NirConst::I64(v) => {
                buf.push(0x04);
                write_sleb128_i64(buf, v);
            }
            NirConst::I128(v) => {
                buf.push(0x0E);
                buf.extend_from_slice(&v.to_le_bytes());
            }
            NirConst::U8(v) => {
                buf.push(0x05);
                buf.push(v);
            }
            NirConst::U16(v) => {
                buf.push(0x06);
                write_uleb128_u32(buf, u32::from(v));
            }
            NirConst::U32(v) => {
                buf.push(0x07);
                write_uleb128_u32(buf, v);
            }
            NirConst::U64(v) => {
                buf.push(0x08);
                write_uleb128_u64(buf, v);
            }
            NirConst::U128(v) => {
                buf.push(0x0F);
                buf.extend_from_slice(&v.to_le_bytes());
            }
            NirConst::Usize(v) if v < 32 => {
                buf.push(0x20 | (v as u8));
            }
            NirConst::Usize(v) => {
                buf.push(0x09);
                write_uleb128_u64(buf, v);
            }
            NirConst::F16(bits) => {
                buf.push(0x10);
                buf.extend_from_slice(&bits.to_le_bytes());
            }
            NirConst::BF16(bits) => {
                buf.push(0x11);
                buf.extend_from_slice(&bits.to_le_bytes());
            }
            NirConst::F32(v) => {
                buf.push(0x0A);
                write_compact_f32(buf, v);
            }
            NirConst::F64(v) => {
                if (0.0..=63.0).contains(&v) {
                    let iv = v as u8;
                    if f64::from(iv).to_bits() == v.to_bits() {
                        buf.push(0x40 | iv);
                        return;
                    }
                }
                buf.push(0x0B);
                write_compact_f64(buf, v);
            }
            NirConst::Bool(false) => buf.push(0x0C),
            NirConst::Bool(true) => buf.push(0x0D),
        },
    }
}

fn decode_operand(r: &mut Reader<'_>) -> Result<NirOperand, NoebV2Error> {
    let tag = r.read_u8()?;
    if tag & 0x80 != 0 {
        return Ok(NirOperand::Value(ValueId(u32::from(tag & 0x7F))));
    }
    if (0x40..=0x7F).contains(&tag) {
        return Ok(NirOperand::Const(NirConst::F64(f64::from(tag & 0x3F))));
    }
    if (0x20..=0x3F).contains(&tag) {
        return Ok(NirOperand::Const(NirConst::Usize(u64::from(tag & 0x1F))));
    }
    match tag {
        0x00 => Ok(NirOperand::Value(ValueId(r.read_uleb128_u32()?))),
        0x01 => Ok(NirOperand::Const(NirConst::I8(r.read_u8()? as i8))),
        0x02 => {
            let v = i16::try_from(r.read_sleb128_i64()?)
                .map_err(|_| NoebV2Error("i16 constant overflow".to_string()))?;
            Ok(NirOperand::Const(NirConst::I16(v)))
        }
        0x03 => {
            let v = i32::try_from(r.read_sleb128_i64()?)
                .map_err(|_| NoebV2Error("i32 constant overflow".to_string()))?;
            Ok(NirOperand::Const(NirConst::I32(v)))
        }
        0x04 => Ok(NirOperand::Const(NirConst::I64(r.read_sleb128_i64()?))),
        0x05 => Ok(NirOperand::Const(NirConst::U8(r.read_u8()?))),
        0x06 => {
            let v = u16::try_from(r.read_uleb128_u32()?)
                .map_err(|_| NoebV2Error("u16 constant overflow".to_string()))?;
            Ok(NirOperand::Const(NirConst::U16(v)))
        }
        0x07 => Ok(NirOperand::Const(NirConst::U32(r.read_uleb128_u32()?))),
        0x08 => Ok(NirOperand::Const(NirConst::U64(r.read_uleb128_u64()?))),
        0x09 => Ok(NirOperand::Const(NirConst::Usize(r.read_uleb128_u64()?))),
        0x0A => Ok(NirOperand::Const(NirConst::F32(read_compact_f32(r)?))),
        0x0B => Ok(NirOperand::Const(NirConst::F64(read_compact_f64(r)?))),
        0x0C => Ok(NirOperand::Const(NirConst::Bool(false))),
        0x0D => Ok(NirOperand::Const(NirConst::Bool(true))),
        0x0E => {
            let b = r.read_bytes(16)?;
            let arr: [u8; 16] = b.try_into().unwrap();
            Ok(NirOperand::Const(NirConst::I128(i128::from_le_bytes(arr))))
        }
        0x0F => {
            let b = r.read_bytes(16)?;
            let arr: [u8; 16] = b.try_into().unwrap();
            Ok(NirOperand::Const(NirConst::U128(u128::from_le_bytes(arr))))
        }
        0x10 => {
            let b = r.read_bytes(2)?;
            let arr: [u8; 2] = b.try_into().unwrap();
            Ok(NirOperand::Const(NirConst::F16(u16::from_le_bytes(arr))))
        }
        0x11 => {
            let b = r.read_bytes(2)?;
            let arr: [u8; 2] = b.try_into().unwrap();
            Ok(NirOperand::Const(NirConst::BF16(u16::from_le_bytes(arr))))
        }
        other => Err(NoebV2Error(format!("unknown operand tag 0x{other:02x}"))),
    }
}

#[inline]
fn write_op_with_dst(buf: &mut Vec<u8>, base_op: u8, dst: ValueId, next_val: &mut u32) {
    if dst.0 == *next_val {
        buf.push(base_op | OP_IMPLICIT_DST);
        *next_val = next_val.wrapping_add(1);
    } else {
        buf.push(base_op);
        write_uleb128_u32(buf, dst.0);
    }
}

#[inline]
fn read_dst(
    r: &mut Reader<'_>,
    implicit: bool,
    next_val: &mut u32,
) -> Result<ValueId, NoebV2Error> {
    if implicit {
        let id = ValueId(*next_val);
        *next_val = next_val.wrapping_add(1);
        Ok(id)
    } else {
        Ok(ValueId(r.read_uleb128_u32()?))
    }
}

fn encode_inst(buf: &mut Vec<u8>, inst: &NirInst, strings: &StringInterner, next_val: &mut u32) {
    match inst {
        NirInst::Copy { dst, src } => {
            write_op_with_dst(buf, 0x01, *dst, next_val);
            encode_operand(buf, *src);
        }
        NirInst::SlotLoad { dst, slot } => {
            write_op_with_dst(buf, 0x02, *dst, next_val);
            write_uleb128_u32(buf, slot.0);
        }
        NirInst::SlotStore { slot, value } => {
            buf.push(0x03);
            write_uleb128_u32(buf, slot.0);
            encode_operand(buf, *value);
        }
        NirInst::Len { dst, src } => {
            write_op_with_dst(buf, 0x04, *dst, next_val);
            write_uleb128_u32(buf, src.0);
        }
        NirInst::MulChecked { dst, lhs, rhs } => {
            write_op_with_dst(buf, 0x05, *dst, next_val);
            encode_operand(buf, *lhs);
            encode_operand(buf, *rhs);
        }
        NirInst::BinOp { dst, op, lhs, rhs } => {
            write_op_with_dst(buf, bin_op_opcode(*op), *dst, next_val);
            encode_operand(buf, *lhs);
            encode_operand(buf, *rhs);
        }
        NirInst::Fma { dst, a, b, c } => {
            write_op_with_dst(buf, 0x07, *dst, next_val);
            encode_operand(buf, *a);
            encode_operand(buf, *b);
            encode_operand(buf, *c);
        }
        NirInst::Clamp { dst, x, lo, hi } => {
            write_op_with_dst(buf, 0x08, *dst, next_val);
            encode_operand(buf, *x);
            encode_operand(buf, *lo);
            encode_operand(buf, *hi);
        }
        NirInst::UnaryOp { dst, op, src } => {
            write_op_with_dst(buf, unary_op_opcode(*op), *dst, next_val);
            encode_operand(buf, *src);
        }
        NirInst::Cmp { dst, op, lhs, rhs } => {
            write_op_with_dst(buf, cmp_op_opcode(*op), *dst, next_val);
            encode_operand(buf, *lhs);
            encode_operand(buf, *rhs);
        }
        NirInst::Select {
            dst,
            cond,
            on_true,
            on_false,
        } => {
            write_op_with_dst(buf, 0x0B, *dst, next_val);
            encode_operand(buf, *cond);
            encode_operand(buf, *on_true);
            encode_operand(buf, *on_false);
        }
        NirInst::Cast { dst, src } => {
            write_op_with_dst(buf, 0x0C, *dst, next_val);
            encode_operand(buf, *src);
        }
        NirInst::SliceLoad { dst, slice, index } => {
            write_op_with_dst(buf, 0x0D, *dst, next_val);
            write_uleb128_u32(buf, slice.0);
            encode_operand(buf, *index);
        }
        NirInst::SliceStore {
            slice,
            index,
            value,
        } => {
            buf.push(0x0E);
            write_uleb128_u32(buf, slice.0);
            encode_operand(buf, *index);
            encode_operand(buf, *value);
        }
        NirInst::Prefetch { slice, index } => {
            buf.push(0x0F);
            write_uleb128_u32(buf, slice.0);
            encode_operand(buf, *index);
        }
        NirInst::GuardLe { lhs, rhs } => {
            buf.push(0x10);
            encode_operand(buf, *lhs);
            encode_operand(buf, *rhs);
        }
        NirInst::GuardPow2 { op } => {
            buf.push(0x11);
            encode_operand(buf, *op);
        }
        NirInst::ArenaAlloc {
            dst,
            arena,
            count,
            align,
        } => {
            if let Some(a) = align {
                write_op_with_dst(buf, 0x2A, *dst, next_val);
                buf.push(*a as u8);
            } else {
                write_op_with_dst(buf, 0x12, *dst, next_val);
            }
            write_uleb128_u32(buf, arena.0);
            encode_operand(buf, *count);
        }
        NirInst::SplitMut {
            src,
            mid,
            left,
            right,
        } => {
            if left.0 == *next_val && right.0 == next_val.wrapping_add(1) {
                buf.push(0x13 | OP_IMPLICIT_DST);
                *next_val = next_val.wrapping_add(2);
                write_uleb128_u32(buf, src.0);
                encode_operand(buf, *mid);
            } else {
                buf.push(0x13);
                write_uleb128_u32(buf, src.0);
                encode_operand(buf, *mid);
                write_uleb128_u32(buf, left.0);
                write_uleb128_u32(buf, right.0);
            }
        }
        NirInst::ColRo { dst, table, field } => {
            write_op_with_dst(buf, 0x14, *dst, next_val);
            write_uleb128_u32(buf, table.0);
            write_uleb128_u32(buf, strings.idx(field));
        }
        NirInst::ColMut { dst, table, field } => {
            write_op_with_dst(buf, 0x15, *dst, next_val);
            write_uleb128_u32(buf, table.0);
            write_uleb128_u32(buf, strings.idx(field));
        }
        NirInst::ResOk { dst, value } => {
            write_op_with_dst(buf, 0x16, *dst, next_val);
            encode_operand(buf, *value);
        }
        NirInst::ResErr { dst, error } => {
            write_op_with_dst(buf, 0x17, *dst, next_val);
            encode_operand(buf, *error);
        }
        NirInst::ResIsOk { dst, res } => {
            write_op_with_dst(buf, 0x18, *dst, next_val);
            write_uleb128_u32(buf, res.0);
        }
        NirInst::ResUnwrapOk { dst, res } => {
            write_op_with_dst(buf, 0x19, *dst, next_val);
            write_uleb128_u32(buf, res.0);
        }
        NirInst::ResUnwrapErr { dst, res } => {
            write_op_with_dst(buf, 0x1A, *dst, next_val);
            write_uleb128_u32(buf, res.0);
        }
        NirInst::Call { dst, callee, args } => {
            match dst {
                Some(d) if d.0 == *next_val => {
                    buf.push(0x1B | OP_IMPLICIT_DST);
                    *next_val = next_val.wrapping_add(1);
                }
                None => {
                    buf.push(0x1B);
                    buf.push(0);
                }
                Some(d) => {
                    buf.push(0x1B);
                    buf.push(1);
                    write_uleb128_u32(buf, d.0);
                }
            }
            write_uleb128_u32(buf, strings.idx(callee));
            write_uleb128_u32(buf, args.len() as u32);
            for arg in args {
                encode_operand(buf, *arg);
            }
        }
        NirInst::Q8Load {
            dst,
            cell_id,
            row,
            col,
        } => {
            write_op_with_dst(buf, 0x1C, *dst, next_val);
            write_uleb128_u32(buf, u32::from(*cell_id));
            encode_operand(buf, *row);
            encode_operand(buf, *col);
        }
        NirInst::CellLookup {
            dst,
            cell_id,
            row_index,
        } => {
            write_op_with_dst(buf, 0x1D, *dst, next_val);
            write_uleb128_u32(buf, u32::from(*cell_id));
            encode_operand(buf, *row_index);
        }
        NirInst::CellMatVec {
            dst,
            cell_id,
            vector,
        } => {
            write_op_with_dst(buf, 0x1E, *dst, next_val);
            write_uleb128_u32(buf, u32::from(*cell_id));
            encode_operand(buf, *vector);
        }
        NirInst::VecPack { dst, items } => {
            write_op_with_dst(buf, 0x1F, *dst, next_val);
            write_uleb128_u32(buf, items.len() as u32);
            for item in items {
                encode_operand(buf, *item);
            }
        }
        NirInst::SeqBufNew { slot, capacity } => {
            buf.push(0x20);
            write_uleb128_u32(buf, slot.0);
            write_uleb128_u32(buf, u32::from(*capacity));
        }
        NirInst::SeqBufPush { slot, elem } => {
            buf.push(0x21);
            write_uleb128_u32(buf, slot.0);
            encode_operand(buf, *elem);
        }
        NirInst::SeqBufFinish { dst, slot } => {
            write_op_with_dst(buf, 0x22, *dst, next_val);
            write_uleb128_u32(buf, slot.0);
        }
        NirInst::Requires(clause) => {
            buf.push(0x23);
            encode_contract_clause(buf, clause);
        }
        NirInst::Ensures(clause) => {
            buf.push(0x24);
            encode_contract_clause(buf, clause);
        }
        NirInst::OwnAlloc { dst, count, align } => {
            if let Some(a) = align {
                write_op_with_dst(buf, 0x2B, *dst, next_val);
                buf.push(*a as u8);
            } else {
                write_op_with_dst(buf, 0x25, *dst, next_val);
            }
            encode_operand(buf, *count);
        }
        NirInst::OwnRo { dst, owner } => {
            write_op_with_dst(buf, 0x26, *dst, next_val);
            write_uleb128_u32(buf, owner.0);
        }
        NirInst::OwnMut { dst, owner } => {
            write_op_with_dst(buf, 0x27, *dst, next_val);
            write_uleb128_u32(buf, owner.0);
        }
        NirInst::OwnMove { dst, src } => {
            write_op_with_dst(buf, 0x28, *dst, next_val);
            write_uleb128_u32(buf, src.0);
        }
        NirInst::OwnFree { owner } => {
            buf.push(0x29);
            write_uleb128_u32(buf, owner.0);
        }
        NirInst::VSplat { dst, value } => {
            write_op_with_dst(buf, 0x2C, *dst, next_val);
            encode_operand(buf, *value);
        }
        NirInst::VLoad { dst, slice, index } => {
            write_op_with_dst(buf, 0x2D, *dst, next_val);
            write_uleb128_u32(buf, slice.0);
            encode_operand(buf, *index);
        }
        NirInst::VStore {
            slice,
            index,
            value,
        } => {
            buf.push(0x2E);
            write_uleb128_u32(buf, slice.0);
            encode_operand(buf, *index);
            encode_operand(buf, *value);
        }
        NirInst::VBinOp { dst, op, lhs, rhs } => {
            write_op_with_dst(buf, 0x2F, *dst, next_val);
            buf.push(encode_simd_bin_op(*op));
            encode_operand(buf, *lhs);
            encode_operand(buf, *rhs);
        }
        NirInst::VFma { dst, a, b, c } => {
            write_op_with_dst(buf, 0x30, *dst, next_val);
            encode_operand(buf, *a);
            encode_operand(buf, *b);
            encode_operand(buf, *c);
        }
        NirInst::VCmp { dst, op, lhs, rhs } => {
            write_op_with_dst(buf, 0x31, *dst, next_val);
            buf.push(encode_simd_cmp_op(*op));
            encode_operand(buf, *lhs);
            encode_operand(buf, *rhs);
        }
        NirInst::VSelect {
            dst,
            mask,
            on_true,
            on_false,
        } => {
            write_op_with_dst(buf, 0x32, *dst, next_val);
            encode_operand(buf, *mask);
            encode_operand(buf, *on_true);
            encode_operand(buf, *on_false);
        }
        NirInst::VReduce { dst, op, vec } => {
            write_op_with_dst(buf, 0x33, *dst, next_val);
            buf.push(encode_simd_reduce_op(*op));
            encode_operand(buf, *vec);
        }
        NirInst::VExtract { dst, vec, lane } => {
            write_op_with_dst(buf, 0x34, *dst, next_val);
            encode_operand(buf, *vec);
            write_uleb128_u32(buf, u32::from(*lane));
        }
        NirInst::VShuffle {
            dst,
            lhs,
            rhs,
            indices,
        } => {
            write_op_with_dst(buf, 0x35, *dst, next_val);
            encode_operand(buf, *lhs);
            encode_operand(buf, *rhs);
            write_uleb128_u32(buf, indices.len() as u32);
            for &idx in indices {
                write_uleb128_u32(buf, u32::from(idx));
            }
        }
    }
}

fn encode_contract_expr(buf: &mut Vec<u8>, expr: &ContractExpr) {
    match expr {
        ContractExpr::Param(r) => {
            buf.push(0);
            write_uleb128_u32(buf, *r);
        }
        ContractExpr::IntLit(v) => {
            buf.push(1);
            write_uleb128_u64(buf, *v);
        }
        ContractExpr::Len(r) => {
            buf.push(2);
            write_uleb128_u32(buf, *r);
        }
        ContractExpr::RetVal => buf.push(3),
        ContractExpr::RetLen => buf.push(4),
    }
}

fn decode_contract_expr(r: &mut Reader<'_>) -> Result<ContractExpr, NoebV2Error> {
    match r.read_u8()? {
        0 => Ok(ContractExpr::Param(r.read_uleb128_u32()?)),
        1 => Ok(ContractExpr::IntLit(r.read_uleb128_u64()?)),
        2 => Ok(ContractExpr::Len(r.read_uleb128_u32()?)),
        3 => Ok(ContractExpr::RetVal),
        4 => Ok(ContractExpr::RetLen),
        other => Err(NoebV2Error(format!("unknown contract expr tag {other}"))),
    }
}

fn encode_contract_clause(buf: &mut Vec<u8>, clause: &ContractClause) {
    match clause {
        ContractClause::Cmp { op, lhs, rhs } => {
            let op_byte = match op {
                ContractCmp::Le => 0,
                ContractCmp::Lt => 1,
                ContractCmp::Ge => 2,
                ContractCmp::Gt => 3,
                ContractCmp::Eq => 4,
            };
            buf.push(op_byte);
            encode_contract_expr(buf, lhs);
            encode_contract_expr(buf, rhs);
        }
        ContractClause::Pow2(expr) => {
            buf.push(5);
            encode_contract_expr(buf, expr);
        }
    }
}

fn decode_contract_clause(r: &mut Reader<'_>) -> Result<ContractClause, NoebV2Error> {
    match r.read_u8()? {
        op_byte @ 0..=4 => {
            let op = match op_byte {
                0 => ContractCmp::Le,
                1 => ContractCmp::Lt,
                2 => ContractCmp::Ge,
                3 => ContractCmp::Gt,
                _ => ContractCmp::Eq,
            };
            let lhs = decode_contract_expr(r)?;
            let rhs = decode_contract_expr(r)?;
            Ok(ContractClause::Cmp { op, lhs, rhs })
        }
        5 => Ok(ContractClause::Pow2(decode_contract_expr(r)?)),
        other => Err(NoebV2Error(format!("unknown contract clause tag {other}"))),
    }
}

fn decode_inst(
    r: &mut Reader<'_>,
    strings: &[String],
    next_val: &mut u32,
) -> Result<NirInst, NoebV2Error> {
    let raw = r.read_u8()?;
    let implicit = (raw & OP_IMPLICIT_DST) != 0;
    let base = raw & !OP_IMPLICIT_DST;

    match base {
        0x40..=0x57 => {
            let dst = read_dst(r, implicit, next_val)?;
            let lhs = decode_operand(r)?;
            let rhs = decode_operand(r)?;
            Ok(NirInst::BinOp {
                dst,
                op: decode_bin_op_from_opcode(base),
                lhs,
                rhs,
            })
        }
        0x60..=0x6F => {
            let dst = read_dst(r, implicit, next_val)?;
            let src = decode_operand(r)?;
            Ok(NirInst::UnaryOp {
                dst,
                op: decode_unary_op_from_opcode(base),
                src,
            })
        }
        0x70..=0x75 => {
            let dst = read_dst(r, implicit, next_val)?;
            let lhs = decode_operand(r)?;
            let rhs = decode_operand(r)?;
            Ok(NirInst::Cmp {
                dst,
                op: decode_cmp_op_from_opcode(base),
                lhs,
                rhs,
            })
        }
        0x01 => Ok(NirInst::Copy {
            dst: read_dst(r, implicit, next_val)?,
            src: decode_operand(r)?,
        }),
        0x02 => Ok(NirInst::SlotLoad {
            dst: read_dst(r, implicit, next_val)?,
            slot: SlotId(r.read_uleb128_u32()?),
        }),
        0x03 if !implicit => Ok(NirInst::SlotStore {
            slot: SlotId(r.read_uleb128_u32()?),
            value: decode_operand(r)?,
        }),
        0x04 => Ok(NirInst::Len {
            dst: read_dst(r, implicit, next_val)?,
            src: ValueId(r.read_uleb128_u32()?),
        }),
        0x05 => Ok(NirInst::MulChecked {
            dst: read_dst(r, implicit, next_val)?,
            lhs: decode_operand(r)?,
            rhs: decode_operand(r)?,
        }),
        0x07 => Ok(NirInst::Fma {
            dst: read_dst(r, implicit, next_val)?,
            a: decode_operand(r)?,
            b: decode_operand(r)?,
            c: decode_operand(r)?,
        }),
        0x08 => Ok(NirInst::Clamp {
            dst: read_dst(r, implicit, next_val)?,
            x: decode_operand(r)?,
            lo: decode_operand(r)?,
            hi: decode_operand(r)?,
        }),
        0x0B => Ok(NirInst::Select {
            dst: read_dst(r, implicit, next_val)?,
            cond: decode_operand(r)?,
            on_true: decode_operand(r)?,
            on_false: decode_operand(r)?,
        }),
        0x0C => Ok(NirInst::Cast {
            dst: read_dst(r, implicit, next_val)?,
            src: decode_operand(r)?,
        }),
        0x0D => Ok(NirInst::SliceLoad {
            dst: read_dst(r, implicit, next_val)?,
            slice: ValueId(r.read_uleb128_u32()?),
            index: decode_operand(r)?,
        }),
        0x0E if !implicit => Ok(NirInst::SliceStore {
            slice: ValueId(r.read_uleb128_u32()?),
            index: decode_operand(r)?,
            value: decode_operand(r)?,
        }),
        0x0F if !implicit => Ok(NirInst::Prefetch {
            slice: ValueId(r.read_uleb128_u32()?),
            index: decode_operand(r)?,
        }),
        0x10 if !implicit => Ok(NirInst::GuardLe {
            lhs: decode_operand(r)?,
            rhs: decode_operand(r)?,
        }),
        0x11 if !implicit => Ok(NirInst::GuardPow2 {
            op: decode_operand(r)?,
        }),
        0x12 => Ok(NirInst::ArenaAlloc {
            dst: read_dst(r, implicit, next_val)?,
            arena: ValueId(r.read_uleb128_u32()?),
            count: decode_operand(r)?,
            align: None,
        }),
        0x2A => {
            let dst = read_dst(r, implicit, next_val)?;
            let a = u16::from(r.read_u8()?);
            if !is_valid_align(a) {
                return Err(NoebV2Error(format!("invalid arena_alloc alignment {a}")));
            }
            let arena = ValueId(r.read_uleb128_u32()?);
            let count = decode_operand(r)?;
            Ok(NirInst::ArenaAlloc {
                dst,
                arena,
                count,
                align: Some(a),
            })
        }
        0x13 => {
            let src = ValueId(r.read_uleb128_u32()?);
            let mid = decode_operand(r)?;
            let (left, right) = if implicit {
                let l = ValueId(*next_val);
                let ri = ValueId(next_val.wrapping_add(1));
                *next_val = next_val.wrapping_add(2);
                (l, ri)
            } else {
                (
                    ValueId(r.read_uleb128_u32()?),
                    ValueId(r.read_uleb128_u32()?),
                )
            };
            Ok(NirInst::SplitMut {
                src,
                mid,
                left,
                right,
            })
        }
        0x14 => Ok(NirInst::ColRo {
            dst: read_dst(r, implicit, next_val)?,
            table: ValueId(r.read_uleb128_u32()?),
            field: resolve_str(strings, r.read_uleb128_u32()?)?,
        }),
        0x15 => Ok(NirInst::ColMut {
            dst: read_dst(r, implicit, next_val)?,
            table: ValueId(r.read_uleb128_u32()?),
            field: resolve_str(strings, r.read_uleb128_u32()?)?,
        }),
        0x16 => Ok(NirInst::ResOk {
            dst: read_dst(r, implicit, next_val)?,
            value: decode_operand(r)?,
        }),
        0x17 => Ok(NirInst::ResErr {
            dst: read_dst(r, implicit, next_val)?,
            error: decode_operand(r)?,
        }),
        0x18 => Ok(NirInst::ResIsOk {
            dst: read_dst(r, implicit, next_val)?,
            res: ValueId(r.read_uleb128_u32()?),
        }),
        0x19 => Ok(NirInst::ResUnwrapOk {
            dst: read_dst(r, implicit, next_val)?,
            res: ValueId(r.read_uleb128_u32()?),
        }),
        0x1A => Ok(NirInst::ResUnwrapErr {
            dst: read_dst(r, implicit, next_val)?,
            res: ValueId(r.read_uleb128_u32()?),
        }),
        0x1B => {
            let dst = if implicit {
                let d = ValueId(*next_val);
                *next_val = next_val.wrapping_add(1);
                Some(d)
            } else {
                match r.read_u8()? {
                    0 => None,
                    1 => Some(ValueId(r.read_uleb128_u32()?)),
                    other => return Err(NoebV2Error(format!("invalid call dst flag {other}"))),
                }
            };
            let callee = resolve_str(strings, r.read_uleb128_u32()?)?;
            let arg_count = r.read_uleb128_u32()? as usize;
            let mut args = Vec::with_capacity(arg_count.min(r.remaining()));
            for _ in 0..arg_count {
                args.push(decode_operand(r)?);
            }
            Ok(NirInst::Call { dst, callee, args })
        }
        0x1C => {
            let dst = read_dst(r, implicit, next_val)?;
            let cell_id = u16::try_from(r.read_uleb128_u32()?)
                .map_err(|_| NoebV2Error("cell_id exceeds u16".to_string()))?;
            let row = decode_operand(r)?;
            let col = decode_operand(r)?;
            Ok(NirInst::Q8Load {
                dst,
                cell_id,
                row,
                col,
            })
        }
        0x1D => {
            let dst = read_dst(r, implicit, next_val)?;
            let cell_id = u16::try_from(r.read_uleb128_u32()?)
                .map_err(|_| NoebV2Error("cell_id exceeds u16".to_string()))?;
            let row_index = decode_operand(r)?;
            Ok(NirInst::CellLookup {
                dst,
                cell_id,
                row_index,
            })
        }
        0x1E => {
            let dst = read_dst(r, implicit, next_val)?;
            let cell_id = u16::try_from(r.read_uleb128_u32()?)
                .map_err(|_| NoebV2Error("cell_id exceeds u16".to_string()))?;
            let vector = decode_operand(r)?;
            Ok(NirInst::CellMatVec {
                dst,
                cell_id,
                vector,
            })
        }
        0x1F => {
            let dst = read_dst(r, implicit, next_val)?;
            let len = r.read_uleb128_u32()? as usize;
            let mut items = Vec::with_capacity(len.min(r.remaining()));
            for _ in 0..len {
                items.push(decode_operand(r)?);
            }
            Ok(NirInst::VecPack { dst, items })
        }
        0x20 if !implicit => {
            let slot = SlotId(r.read_uleb128_u32()?);
            let capacity = u16::try_from(r.read_uleb128_u32()?)
                .map_err(|_| NoebV2Error("seq_buf capacity exceeds u16".to_string()))?;
            Ok(NirInst::SeqBufNew { slot, capacity })
        }
        0x21 if !implicit => Ok(NirInst::SeqBufPush {
            slot: SlotId(r.read_uleb128_u32()?),
            elem: decode_operand(r)?,
        }),
        0x22 => Ok(NirInst::SeqBufFinish {
            dst: read_dst(r, implicit, next_val)?,
            slot: SlotId(r.read_uleb128_u32()?),
        }),
        0x23 if !implicit => Ok(NirInst::Requires(decode_contract_clause(r)?)),
        0x24 if !implicit => Ok(NirInst::Ensures(decode_contract_clause(r)?)),
        0x25 => Ok(NirInst::OwnAlloc {
            dst: read_dst(r, implicit, next_val)?,
            count: decode_operand(r)?,
            align: None,
        }),
        0x2B => {
            let dst = read_dst(r, implicit, next_val)?;
            let a = u16::from(r.read_u8()?);
            if !is_valid_align(a) {
                return Err(NoebV2Error(format!("invalid own_alloc alignment {a}")));
            }
            let count = decode_operand(r)?;
            Ok(NirInst::OwnAlloc {
                dst,
                count,
                align: Some(a),
            })
        }
        0x26 => Ok(NirInst::OwnRo {
            dst: read_dst(r, implicit, next_val)?,
            owner: ValueId(r.read_uleb128_u32()?),
        }),
        0x27 => Ok(NirInst::OwnMut {
            dst: read_dst(r, implicit, next_val)?,
            owner: ValueId(r.read_uleb128_u32()?),
        }),
        0x28 => Ok(NirInst::OwnMove {
            dst: read_dst(r, implicit, next_val)?,
            src: ValueId(r.read_uleb128_u32()?),
        }),
        0x29 if !implicit => Ok(NirInst::OwnFree {
            owner: ValueId(r.read_uleb128_u32()?),
        }),
        0x2C => Ok(NirInst::VSplat {
            dst: read_dst(r, implicit, next_val)?,
            value: decode_operand(r)?,
        }),
        0x2D => Ok(NirInst::VLoad {
            dst: read_dst(r, implicit, next_val)?,
            slice: ValueId(r.read_uleb128_u32()?),
            index: decode_operand(r)?,
        }),
        0x2E if !implicit => Ok(NirInst::VStore {
            slice: ValueId(r.read_uleb128_u32()?),
            index: decode_operand(r)?,
            value: decode_operand(r)?,
        }),
        0x2F => {
            let dst = read_dst(r, implicit, next_val)?;
            let op = decode_simd_bin_op(r.read_u8()?)?;
            let lhs = decode_operand(r)?;
            let rhs = decode_operand(r)?;
            Ok(NirInst::VBinOp { dst, op, lhs, rhs })
        }
        0x30 => Ok(NirInst::VFma {
            dst: read_dst(r, implicit, next_val)?,
            a: decode_operand(r)?,
            b: decode_operand(r)?,
            c: decode_operand(r)?,
        }),
        0x31 => {
            let dst = read_dst(r, implicit, next_val)?;
            let op = decode_simd_cmp_op(r.read_u8()?)?;
            let lhs = decode_operand(r)?;
            let rhs = decode_operand(r)?;
            Ok(NirInst::VCmp { dst, op, lhs, rhs })
        }
        0x32 => Ok(NirInst::VSelect {
            dst: read_dst(r, implicit, next_val)?,
            mask: decode_operand(r)?,
            on_true: decode_operand(r)?,
            on_false: decode_operand(r)?,
        }),
        0x33 => {
            let dst = read_dst(r, implicit, next_val)?;
            let op = decode_simd_reduce_op(r.read_u8()?)?;
            let vec = decode_operand(r)?;
            Ok(NirInst::VReduce { dst, op, vec })
        }
        0x34 => {
            let dst = read_dst(r, implicit, next_val)?;
            let vec = decode_operand(r)?;
            let lane = u16::try_from(r.read_uleb128_u32()?)
                .map_err(|_| NoebV2Error("v_extract lane exceeds u16".to_string()))?;
            Ok(NirInst::VExtract { dst, vec, lane })
        }
        0x35 => {
            let dst = read_dst(r, implicit, next_val)?;
            let lhs = decode_operand(r)?;
            let rhs = decode_operand(r)?;
            let len = r.read_uleb128_u32()? as usize;
            let mut indices = Vec::with_capacity(len.min(r.remaining()));
            for _ in 0..len {
                let idx = u16::try_from(r.read_uleb128_u32()?)
                    .map_err(|_| NoebV2Error("v_shuffle lane exceeds u16".to_string()))?;
                indices.push(idx);
            }
            Ok(NirInst::VShuffle {
                dst,
                lhs,
                rhs,
                indices,
            })
        }
        _ => Err(NoebV2Error(format!("unknown NIR opcode 0x{raw:02x}"))),
    }
}

fn encode_terminator(buf: &mut Vec<u8>, term: &NirTerminator) {
    match term {
        NirTerminator::Jump(bb) => {
            buf.push(0x00);
            write_uleb128_u32(buf, bb.0);
        }
        NirTerminator::CondBranch {
            cond,
            then_bb,
            else_bb,
        } => {
            buf.push(0x01);
            encode_operand(buf, *cond);
            write_uleb128_u32(buf, then_bb.0);
            write_uleb128_u32(buf, else_bb.0);
        }
        NirTerminator::Return(None) => buf.push(0x02),
        NirTerminator::Return(Some(val)) => {
            buf.push(0x03);
            encode_operand(buf, *val);
        }
        NirTerminator::Unreachable => buf.push(0x04),
    }
}

fn decode_terminator(r: &mut Reader<'_>) -> Result<NirTerminator, NoebV2Error> {
    match r.read_u8()? {
        0x00 => Ok(NirTerminator::Jump(BlockId(r.read_uleb128_u32()?))),
        0x01 => Ok(NirTerminator::CondBranch {
            cond: decode_operand(r)?,
            then_bb: BlockId(r.read_uleb128_u32()?),
            else_bb: BlockId(r.read_uleb128_u32()?),
        }),
        0x02 => Ok(NirTerminator::Return(None)),
        0x03 => Ok(NirTerminator::Return(Some(decode_operand(r)?))),
        0x04 => Ok(NirTerminator::Unreachable),
        other => Err(NoebV2Error(format!("unknown terminator tag 0x{other:02x}"))),
    }
}

// ---------------------------------------------------------------------------
// LEB128 Varints & Bit-Exact Compact Float Encoding
// ---------------------------------------------------------------------------

fn write_uleb128_u32(buf: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn write_uleb128_u64(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn write_sleb128_i64(buf: &mut Vec<u8>, v: i64) {
    let zigzag = ((v << 1) ^ (v >> 63)) as u64;
    write_uleb128_u64(buf, zigzag);
}

fn write_compact_f32(buf: &mut Vec<u8>, v: f32) {
    let bits = v.to_bits();
    if bits == 0.0_f32.to_bits() {
        buf.push(0x00);
        return;
    }
    if (f32::from(i8::MIN)..=f32::from(i8::MAX)).contains(&v) {
        let iv = v as i8;
        if f32::from(iv).to_bits() == bits {
            buf.push(0x01);
            buf.push(iv as u8);
            return;
        }
    }
    buf.push(0x02);
    buf.extend_from_slice(&bits.to_le_bytes());
}

fn read_compact_f32(r: &mut Reader<'_>) -> Result<f32, NoebV2Error> {
    match r.read_u8()? {
        0x00 => Ok(0.0_f32),
        0x01 => Ok(f32::from(r.read_u8()? as i8)),
        0x02 => {
            let b = r.read_bytes(4)?;
            let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if !v.is_finite() {
                return Err(NoebV2Error("non-finite f32 in .noeb v2".to_string()));
            }
            Ok(v)
        }
        other => Err(NoebV2Error(format!("invalid f32 tag 0x{other:02x}"))),
    }
}

fn write_compact_f64(buf: &mut Vec<u8>, v: f64) {
    let bits = v.to_bits();
    if (0.0..=63.0).contains(&v) {
        let iv = v as u8;
        if f64::from(iv).to_bits() == bits {
            buf.push(0xC0 | iv);
            return;
        }
    }
    if (f64::from(i8::MIN)..=f64::from(i8::MAX)).contains(&v) {
        let iv = v as i8;
        if f64::from(iv).to_bits() == bits {
            buf.push(0x01);
            buf.push(iv as u8);
            return;
        }
    }
    for exp in 0u8..=9 {
        let factor = 10_f64.powi(i32::from(exp));
        let scaled = (v * factor).round();
        if (f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&scaled) {
            let m = scaled as i16;
            let reconstructed = if exp == 0 {
                f64::from(m)
            } else {
                f64::from(m) / factor
            };
            if reconstructed.to_bits() == bits {
                buf.push(0x02);
                buf.extend_from_slice(&m.to_le_bytes());
                buf.push(exp);
                return;
            }
        }
        if (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&scaled) {
            let m = scaled as i32;
            let reconstructed = if exp == 0 {
                f64::from(m)
            } else {
                f64::from(m) / factor
            };
            if reconstructed.to_bits() == bits {
                buf.push(0x03);
                buf.extend_from_slice(&m.to_le_bytes());
                buf.push(exp);
                return;
            }
        }
    }
    buf.push(0x04);
    buf.extend_from_slice(&bits.to_le_bytes());
}

fn read_compact_f64(r: &mut Reader<'_>) -> Result<f64, NoebV2Error> {
    let tag = r.read_u8()?;
    if tag >= 0xC0 {
        return Ok(f64::from(tag & 0x3F));
    }
    match tag {
        0x01 => Ok(f64::from(r.read_u8()? as i8)),
        0x02 => {
            let b = r.read_bytes(3)?;
            let m = i16::from_le_bytes([b[0], b[1]]);
            let exp = b[2];
            if exp == 0 {
                Ok(f64::from(m))
            } else {
                Ok(f64::from(m) / 10_f64.powi(i32::from(exp)))
            }
        }
        0x03 => {
            let b = r.read_bytes(5)?;
            let m = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let exp = b[4];
            if exp == 0 {
                Ok(f64::from(m))
            } else {
                Ok(f64::from(m) / 10_f64.powi(i32::from(exp)))
            }
        }
        0x04 => {
            let b = r.read_bytes(8)?;
            let v = f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            if !v.is_finite() {
                return Err(NoebV2Error("non-finite f64 in .noeb v2".to_string()));
            }
            Ok(v)
        }
        other => Err(NoebV2Error(format!("invalid f64 tag 0x{other:02x}"))),
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn peek_u8(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn read_u8(&mut self) -> Result<u8, NoebV2Error> {
        if self.pos >= self.bytes.len() {
            return Err(NoebV2Error("unexpected EOF in .noeb v2".to_string()));
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], NoebV2Error> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| NoebV2Error("length overflow in .noeb v2".to_string()))?;
        if end > self.bytes.len() {
            return Err(NoebV2Error("unexpected EOF reading byte slice".to_string()));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_uleb128_u32(&mut self) -> Result<u32, NoebV2Error> {
        let mut out: u32 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.read_u8()?;
            if shift == 28 && (b & 0xF0) != 0 {
                return Err(NoebV2Error("u32 LEB128 overflow".to_string()));
            }
            out |= u32::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift >= 35 {
                return Err(NoebV2Error("u32 LEB128 too long".to_string()));
            }
        }
    }

    fn read_uleb128_u64(&mut self) -> Result<u64, NoebV2Error> {
        let mut out: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.read_u8()?;
            if shift == 63 && (b & 0xFE) != 0 {
                return Err(NoebV2Error("u64 LEB128 overflow".to_string()));
            }
            out |= u64::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift >= 70 {
                return Err(NoebV2Error("u64 LEB128 too long".to_string()));
            }
        }
    }

    fn read_sleb128_i64(&mut self) -> Result<i64, NoebV2Error> {
        let zigzag = self.read_uleb128_u64()?;
        Ok(((zigzag >> 1) as i64) ^ (-((zigzag & 1) as i64)))
    }
}
