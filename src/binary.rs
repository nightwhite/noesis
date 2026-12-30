//! Ultra-dense `.noeb` Binary Capsule Codec (`NOE\x01`).
//!
//! Eliminates all ASCII tokenization overhead for edge/robotics deployment while
//! preserving 100% bit-exact (`f64::to_bits()`) lossless round-trip isomorphism
//! with `.noe` modules.

use crate::ir::{BinaryOp, Expr, Module, ReflexCell, UnaryOp};

const MAGIC: &[u8; 4] = b"NOE\x01";

// Compact expression tags:
// 0x01: ConstI8(i8)
// 0x02: ConstDec16(i16, i8_exp10)  -> exact val = m * 10^(-exp)
// 0x03: ConstDec32(i32, i8_exp10)  -> exact val = m * 10^(-exp)
// 0x04: ConstF64(f64 LE)
// 0x05: RegU16(u16 varint)
// 0x06: LoopVar(u8)
// 0x10..=0x19: UnaryOp
// 0x20..=0x2A: BinaryOp
// 0x30: Clamp
// 0x31: Select
// 0x32: Lookup(cell_id varint, expr)
// 0x33: MatVec(cell_id varint, expr)
// 0x34: VecPack(len varint, exprs...)
// 0x35: Generate(count varint, expr)
// 0x80..=0xBF: Inline fast Reg(0..63) (1 single byte!)
// 0xC0..=0xFF: Inline small integer Const(0..63) (1 single byte!)

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryError(pub String);

impl std::fmt::Display for BinaryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "noesis binary capsule error: {}", self.0)
    }
}

impl std::error::Error for BinaryError {}

/// Compiles a `Module` into a compact `.noeb` binary capsule.
pub fn encode_binary(module: &Module) -> Vec<u8> {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(MAGIC);
    write_var_u16(&mut buf, module.in_arity);
    write_var_u16(&mut buf, module.cells.len() as u16);

    for cell in &module.cells {
        write_var_u16(&mut buf, cell.id);
        write_var_u16(&mut buf, cell.rows);
        write_var_u16(&mut buf, cell.cols);
        write_compact_f64(&mut buf, cell.scale);
        write_compact_f64(&mut buf, cell.bias);
        buf.extend_from_slice(&cell.weights);
    }

    write_var_u16(&mut buf, module.bindings.len() as u16);
    for b in &module.bindings {
        encode_expr(&mut buf, b);
    }
    encode_expr(&mut buf, &module.output);
    buf
}

/// Decodes a `.noeb` binary capsule back into a verified `Module`.
pub fn decode_binary(bytes: &[u8]) -> Result<Module, BinaryError> {
    if bytes.len() < 7 || &bytes[..4] != MAGIC {
        return Err(BinaryError(
            "invalid or missing NOE\\x01 magic header".to_string(),
        ));
    }
    let mut pos = 4usize;
    let in_arity = read_var_u16(bytes, &mut pos)?;
    let cell_count = usize::from(read_var_u16(bytes, &mut pos)?);
    let mut cells = Vec::with_capacity(cell_count);

    for _ in 0..cell_count {
        let id = read_var_u16(bytes, &mut pos)?;
        let rows = read_var_u16(bytes, &mut pos)?;
        let cols = read_var_u16(bytes, &mut pos)?;
        if rows == 0 || cols == 0 {
            return Err(BinaryError(
                "zero dimension in binary reflex cell".to_string(),
            ));
        }
        let scale = read_compact_f64(bytes, &mut pos)?;
        let bias = read_compact_f64(bytes, &mut pos)?;
        let w_len = usize::from(rows) * usize::from(cols);
        if pos + w_len > bytes.len() {
            return Err(BinaryError("truncated reflex cell weights".to_string()));
        }
        let weights = bytes[pos..pos + w_len].to_vec();
        pos += w_len;
        cells.push(ReflexCell {
            id,
            rows,
            cols,
            scale,
            bias,
            weights,
        });
    }

    let binding_count = usize::from(read_var_u16(bytes, &mut pos)?);
    let mut bindings = Vec::with_capacity(binding_count);
    for i in 0..binding_count {
        let max_reg = in_arity + i as u16;
        bindings.push(decode_expr(bytes, &mut pos, max_reg, 0, &cells)?);
    }
    let max_reg = in_arity + bindings.len() as u16;
    let output = decode_expr(bytes, &mut pos, max_reg, 0, &cells)?;
    if pos != bytes.len() {
        return Err(BinaryError(format!(
            "unexpected {} trailing bytes in binary capsule",
            bytes.len() - pos
        )));
    }

    Ok(Module {
        in_arity,
        cells,
        bindings,
        output,
    })
}

fn write_var_u16(buf: &mut Vec<u8>, v: u16) {
    if v < 0x80 {
        buf.push(v as u8);
    } else {
        buf.push(0x80 | ((v & 0x7F) as u8));
        buf.push((v >> 7) as u8);
    }
}

fn read_var_u16(bytes: &[u8], pos: &mut usize) -> Result<u16, BinaryError> {
    let b0 = read_u8(bytes, pos)?;
    if b0 & 0x80 == 0 {
        Ok(u16::from(b0))
    } else {
        let b1 = read_u8(bytes, pos)?;
        Ok(u16::from(b0 & 0x7F) | (u16::from(b1) << 7))
    }
}

fn read_u8(bytes: &[u8], pos: &mut usize) -> Result<u8, BinaryError> {
    if *pos >= bytes.len() {
        return Err(BinaryError("unexpected EOF in binary capsule".to_string()));
    }
    let b = bytes[*pos];
    *pos += 1;
    Ok(b)
}

/// Losslessly packs an `f64` using exact `to_bits()` verification:
/// - 1 byte if integer in `0..=63`
/// - 2 bytes if integer in `-128..=127`
/// - 4 bytes if decimal fixed-point `i16 / 10^k` (`k in 0..=9`)
/// - 6 bytes if decimal fixed-point `i32 / 10^k` (`k in 0..=9`)
/// - 9 bytes fallback raw IEEE-754 `f64`
fn write_compact_f64(buf: &mut Vec<u8>, v: f64) {
    let bits = v.to_bits();
    if (0.0..=63.0).contains(&v) {
        let iv = v as u8;
        if (f64::from(iv)).to_bits() == bits {
            buf.push(0xC0 | iv);
            return;
        }
    }
    if (f64::from(i8::MIN)..=f64::from(i8::MAX)).contains(&v) {
        let iv = v as i8;
        if (f64::from(iv)).to_bits() == bits {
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
    buf.extend_from_slice(&v.to_le_bytes());
}

fn read_compact_f64(bytes: &[u8], pos: &mut usize) -> Result<f64, BinaryError> {
    let tag = read_u8(bytes, pos)?;
    read_compact_f64_with_tag(tag, bytes, pos)
}

fn read_compact_f64_with_tag(tag: u8, bytes: &[u8], pos: &mut usize) -> Result<f64, BinaryError> {
    if tag >= 0xC0 {
        return Ok(f64::from(tag & 0x3F));
    }
    match tag {
        0x01 => {
            let iv = read_u8(bytes, pos)? as i8;
            Ok(f64::from(iv))
        }
        0x02 => {
            if *pos + 3 > bytes.len() {
                return Err(BinaryError("truncated ConstDec16".to_string()));
            }
            let m = i16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]);
            let exp = bytes[*pos + 2];
            *pos += 3;
            if exp == 0 {
                Ok(f64::from(m))
            } else {
                Ok(f64::from(m) / 10_f64.powi(i32::from(exp)))
            }
        }
        0x03 => {
            if *pos + 5 > bytes.len() {
                return Err(BinaryError("truncated ConstDec32".to_string()));
            }
            let m = i32::from_le_bytes([
                bytes[*pos],
                bytes[*pos + 1],
                bytes[*pos + 2],
                bytes[*pos + 3],
            ]);
            let exp = bytes[*pos + 4];
            *pos += 5;
            if exp == 0 {
                Ok(f64::from(m))
            } else {
                Ok(f64::from(m) / 10_f64.powi(i32::from(exp)))
            }
        }
        0x04 => {
            if *pos + 8 > bytes.len() {
                return Err(BinaryError("truncated ConstF64".to_string()));
            }
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&bytes[*pos..*pos + 8]);
            *pos += 8;
            let v = f64::from_le_bytes(arr);
            if !v.is_finite() {
                return Err(BinaryError(
                    "non-finite float in binary capsule".to_string(),
                ));
            }
            Ok(v)
        }
        _ => Err(BinaryError(format!("invalid numeric tag 0x{tag:02x}"))),
    }
}

fn encode_expr(buf: &mut Vec<u8>, expr: &Expr) {
    match expr {
        Expr::Const(v) => write_compact_f64(buf, *v),
        Expr::Reg(r) => {
            if *r < 64 {
                buf.push(0x80 | (*r as u8));
            } else {
                buf.push(0x05);
                write_var_u16(buf, *r);
            }
        }
        Expr::LoopVar(d) => {
            buf.push(0x06);
            buf.push(*d);
        }
        Expr::Unary(op, a) => {
            let code = match op {
                UnaryOp::Neg => 0x10,
                UnaryOp::Abs => 0x11,
                UnaryOp::Sqrt => 0x12,
                UnaryOp::Tanh => 0x13,
                UnaryOp::Sin => 0x14,
                UnaryOp::Cos => 0x15,
                UnaryOp::Exp => 0x16,
                UnaryOp::Floor => 0x17,
                UnaryOp::ArgMax => 0x18,
                UnaryOp::Sum => 0x19,
            };
            buf.push(code);
            encode_expr(buf, a);
        }
        Expr::Binary(op, a, b) => {
            let code = match op {
                BinaryOp::Add => 0x20,
                BinaryOp::Sub => 0x21,
                BinaryOp::Mul => 0x22,
                BinaryOp::Div => 0x23,
                BinaryOp::Mod => 0x24,
                BinaryOp::Pow => 0x25,
                BinaryOp::Atan2 => 0x26,
                BinaryOp::Gt => 0x27,
                BinaryOp::Lt => 0x28,
                BinaryOp::Dot => 0x29,
                BinaryOp::Index => 0x2A,
            };
            buf.push(code);
            encode_expr(buf, a);
            encode_expr(buf, b);
        }
        Expr::Clamp(x, lo, hi) => {
            buf.push(0x30);
            encode_expr(buf, x);
            encode_expr(buf, lo);
            encode_expr(buf, hi);
        }
        Expr::Select(c, t, f) => {
            buf.push(0x31);
            encode_expr(buf, c);
            encode_expr(buf, t);
            encode_expr(buf, f);
        }
        Expr::Lookup { cell_id, index } => {
            buf.push(0x32);
            write_var_u16(buf, *cell_id);
            encode_expr(buf, index);
        }
        Expr::MatVec { cell_id, vector } => {
            buf.push(0x33);
            write_var_u16(buf, *cell_id);
            encode_expr(buf, vector);
        }
        Expr::VecPack(items) => {
            buf.push(0x34);
            write_var_u16(buf, items.len() as u16);
            for item in items {
                encode_expr(buf, item);
            }
        }
        Expr::Generate { count, body } => {
            buf.push(0x35);
            write_var_u16(buf, *count);
            encode_expr(buf, body);
        }
    }
}

fn decode_expr(
    bytes: &[u8],
    pos: &mut usize,
    max_reg: u16,
    loop_depth: u8,
    cells: &[ReflexCell],
) -> Result<Expr, BinaryError> {
    let tag = read_u8(bytes, pos)?;
    if (0x80..0xC0).contains(&tag) {
        let r = u16::from(tag & 0x3F);
        if r >= max_reg {
            return Err(BinaryError(format!("register r{r} out of bounds")));
        }
        return Ok(Expr::Reg(r));
    }
    if tag >= 0xC0 || (0x01..=0x04).contains(&tag) {
        let v = read_compact_f64_with_tag(tag, bytes, pos)?;
        return Ok(Expr::Const(v));
    }
    match tag {
        0x05 => {
            let r = read_var_u16(bytes, pos)?;
            if r >= max_reg {
                return Err(BinaryError(format!("register r{r} out of bounds")));
            }
            Ok(Expr::Reg(r))
        }
        0x06 => {
            let d = read_u8(bytes, pos)?;
            if d >= loop_depth {
                return Err(BinaryError(format!("loop var i{d} out of bounds")));
            }
            Ok(Expr::LoopVar(d))
        }
        0x10..=0x19 => {
            let op = match tag {
                0x10 => UnaryOp::Neg,
                0x11 => UnaryOp::Abs,
                0x12 => UnaryOp::Sqrt,
                0x13 => UnaryOp::Tanh,
                0x14 => UnaryOp::Sin,
                0x15 => UnaryOp::Cos,
                0x16 => UnaryOp::Exp,
                0x17 => UnaryOp::Floor,
                0x18 => UnaryOp::ArgMax,
                _ => UnaryOp::Sum,
            };
            let a = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            Ok(Expr::Unary(op, Box::new(a)))
        }
        0x20..=0x2A => {
            let op = match tag {
                0x20 => BinaryOp::Add,
                0x21 => BinaryOp::Sub,
                0x22 => BinaryOp::Mul,
                0x23 => BinaryOp::Div,
                0x24 => BinaryOp::Mod,
                0x25 => BinaryOp::Pow,
                0x26 => BinaryOp::Atan2,
                0x27 => BinaryOp::Gt,
                0x28 => BinaryOp::Lt,
                0x29 => BinaryOp::Dot,
                _ => BinaryOp::Index,
            };
            let a = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            let b = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            Ok(Expr::Binary(op, Box::new(a), Box::new(b)))
        }
        0x30 => {
            let x = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            let lo = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            let hi = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            Ok(Expr::Clamp(Box::new(x), Box::new(lo), Box::new(hi)))
        }
        0x31 => {
            let c = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            let t = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            let f = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            Ok(Expr::Select(Box::new(c), Box::new(t), Box::new(f)))
        }
        0x32 => {
            let cell_id = read_var_u16(bytes, pos)?;
            if !cells.iter().any(|c| c.id == cell_id) {
                return Err(BinaryError(format!("unknown reflex cell ~{cell_id}")));
            }
            let index = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            Ok(Expr::Lookup {
                cell_id,
                index: Box::new(index),
            })
        }
        0x33 => {
            let cell_id = read_var_u16(bytes, pos)?;
            if !cells.iter().any(|c| c.id == cell_id) {
                return Err(BinaryError(format!("unknown reflex cell ~{cell_id}")));
            }
            let vector = decode_expr(bytes, pos, max_reg, loop_depth, cells)?;
            Ok(Expr::MatVec {
                cell_id,
                vector: Box::new(vector),
            })
        }
        0x34 => {
            let len = usize::from(read_var_u16(bytes, pos)?);
            if len == 0 || len > 4096 {
                return Err(BinaryError(format!("invalid VecPack length {len}")));
            }
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(decode_expr(bytes, pos, max_reg, loop_depth, cells)?);
            }
            Ok(Expr::VecPack(items))
        }
        0x35 => {
            let count = read_var_u16(bytes, pos)?;
            if count == 0 || loop_depth >= 8 {
                return Err(BinaryError("invalid Generate count or depth".to_string()));
            }
            let body = decode_expr(bytes, pos, max_reg, loop_depth + 1, cells)?;
            Ok(Expr::Generate {
                count,
                body: Box::new(body),
            })
        }
        _ => Err(BinaryError(format!(
            "unknown expression opcode 0x{tag:02x}"
        ))),
    }
}
