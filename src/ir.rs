//! Core Intermediate Representation (IR) for Noesis (`Νόησις`).
//!
//! Noesis unifies discrete control topology (prefix SSA expressions) and
//! continuous quantized parameter tables (`ReflexCell`) in a single homoiconic,
//! statically terminating, bracket-free graph.

/// Runtime value in the Noesis deterministic VM.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Single IEEE-754 scalar (guaranteed finite; NaN/Inf sanitized to total arithmetic).
    Scalar(f64),
    /// 1D dense vector (e.g., 22-joint actuator target vector or feature embedding).
    Vec(Vec<f64>),
    /// 2D bounded trajectory / sequence of vectors (e.g., 48 ticks × 22 joints).
    Seq(Vec<Vec<f64>>),
}

impl Value {
    pub fn as_scalar(&self) -> Option<f64> {
        match self {
            Self::Scalar(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_vec(&self) -> Option<&[f64]> {
        match self {
            Self::Vec(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_seq(&self) -> Option<&[Vec<f64>]> {
        match self {
            Self::Seq(s) => Some(s),
            _ => None,
        }
    }

    /// Computes a deterministic canonical FNV-1a 64-bit behavioral digest of the output,
    /// quantizing floats to `1e-9` resolution so AI Heuristic Learning loops can detect
    /// behavioral equivalence across program mutations in O(1) comparisons.
    pub fn behavioral_digest(&self) -> u64 {
        const OFFSET: u64 = 0xcbf29ce484222325;
        const PRIME: u64 = 0x00000100000001b3;

        fn feed_u64(mut h: u64, word: u64) -> u64 {
            for b in word.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(PRIME);
            }
            h
        }

        fn feed_f64(h: u64, v: f64) -> u64 {
            let q = (v * 1e9).round() as i64;
            feed_u64(h, q as u64)
        }

        let mut h = OFFSET;
        match self {
            Self::Scalar(v) => {
                h = feed_u64(h, 1);
                feed_f64(h, *v)
            }
            Self::Vec(xs) => {
                h = feed_u64(h, 2);
                h = feed_u64(h, xs.len() as u64);
                for &x in xs {
                    h = feed_f64(h, x);
                }
                h
            }
            Self::Seq(rows) => {
                h = feed_u64(h, 3);
                h = feed_u64(h, rows.len() as u64);
                for row in rows {
                    h = feed_u64(h, row.len() as u64);
                    for &x in row {
                        h = feed_f64(h, x);
                    }
                }
                h
            }
        }
    }
}

/// First-class inline quantized parameter matrix (`~<id>:<rows>x<cols>:<scale>:<bias>|<base85>`).
///
/// Implements Jiayi Weng's "reflex as a cache for intelligence": continuous weights
/// live inline inside the program artifact, decoded on demand via `(q + bias) * scale`,
/// and can be surgically hot-patched in microseconds without re-synthesizing logic.
#[derive(Debug, Clone, PartialEq)]
pub struct ReflexCell {
    pub id: u16,
    pub rows: u16,
    pub cols: u16,
    pub scale: f64,
    pub bias: f64,
    pub weights: Vec<u8>,
}

impl ReflexCell {
    pub fn expected_len(&self) -> usize {
        usize::from(self.rows) * usize::from(self.cols)
    }

    /// Dequantizes row `row_idx` (wrapped modulo `rows`) into a `Vec<f64>` of length `cols`.
    pub fn decode_row(&self, row_idx: usize) -> Vec<f64> {
        if self.rows == 0 || self.cols == 0 {
            return Vec::new();
        }
        let r = row_idx % usize::from(self.rows);
        let cols = usize::from(self.cols);
        let start = r * cols;
        self.weights[start..start + cols]
            .iter()
            .map(|&q| (f64::from(q) + self.bias) * self.scale)
            .collect()
    }

    /// Multiplies this `(rows × cols)` quantized matrix by an input vector `x` (`cols`),
    /// producing a dense output vector of length `rows`.
    pub fn mat_vec(&self, x: &[f64]) -> Vec<f64> {
        let rows = usize::from(self.rows);
        let cols = usize::from(self.cols);
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let start = r * cols;
            let mut acc = 0.0;
            for (c, &xv) in x.iter().take(cols).enumerate() {
                let w = (f64::from(self.weights[start + c]) + self.bias) * self.scale;
                acc += w * xv;
            }
            out.push(sanitize_f64(acc));
        }
        out
    }
}

/// Fixed-arity unary opcodes (1 token = 1 AST node).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// `N`: Unary negation `-x`
    Neg,
    /// `B`: Absolute value `|x|`
    Abs,
    /// `Q`: Total square root `sqrt(max(0, x))`
    Sqrt,
    /// `T`: Hyperbolic tangent `tanh(x)`
    Tanh,
    /// `S`: Sine `sin(x)`
    Sin,
    /// `C`: Cosine `cos(x)`
    Cos,
    /// `E`: Clamped exponential `exp(clamp(x, -80, 80))`
    Exp,
    /// `F`: Floor `floor(x)`
    Floor,
    /// `R`: ArgMax index over `Vec` -> `Scalar`
    ArgMax,
    /// `Z`: Sum reduction over `Vec` -> `Scalar`
    Sum,
}

impl UnaryOp {
    pub fn glyph(self) -> &'static str {
        match self {
            Self::Neg => "N",
            Self::Abs => "B",
            Self::Sqrt => "Q",
            Self::Tanh => "T",
            Self::Sin => "S",
            Self::Cos => "C",
            Self::Exp => "E",
            Self::Floor => "F",
            Self::ArgMax => "R",
            Self::Sum => "Z",
        }
    }

    pub fn from_glyph(g: &str) -> Option<Self> {
        match g {
            "N" => Some(Self::Neg),
            "B" => Some(Self::Abs),
            "Q" => Some(Self::Sqrt),
            "T" => Some(Self::Tanh),
            "S" => Some(Self::Sin),
            "C" => Some(Self::Cos),
            "E" => Some(Self::Exp),
            "F" => Some(Self::Floor),
            "R" => Some(Self::ArgMax),
            "Z" => Some(Self::Sum),
            _ => None,
        }
    }
}

/// Fixed-arity binary opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// `+`: Addition (Scalar/Vec broadcasting)
    Add,
    /// `-`: Subtraction (Scalar/Vec broadcasting)
    Sub,
    /// `*`: Multiplication (Scalar/Vec broadcasting)
    Mul,
    /// `/`: Total division (`a / b`, returns `0.0` when `b == 0.0`)
    Div,
    /// `M`: Euclidean floor-modulo in `[0, |b|)` (`0.0` when `b == 0.0`)
    Mod,
    /// `P`: Safe power `pow(a, b)`
    Pow,
    /// `A`: Four-quadrant arctangent `atan2(y, x)`
    Atan2,
    /// `>`: Strict greater-than (`1.0` if `a > b` else `0.0`)
    Gt,
    /// `<`: Strict less-than (`1.0` if `a < b` else `0.0`)
    Lt,
    /// `D`: Inner product `dot(vec_a, vec_b)` -> `Scalar`
    Dot,
    /// `X`: Total vector element lookup `vec[floor(idx) rem len]` -> `Scalar`
    Index,
}

impl BinaryOp {
    pub fn glyph(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "M",
            Self::Pow => "P",
            Self::Atan2 => "A",
            Self::Gt => ">",
            Self::Lt => "<",
            Self::Dot => "D",
            Self::Index => "X",
        }
    }

    pub fn from_glyph(g: &str) -> Option<Self> {
        match g {
            "+" => Some(Self::Add),
            "-" => Some(Self::Sub),
            "*" => Some(Self::Mul),
            "/" => Some(Self::Div),
            "M" => Some(Self::Mod),
            "P" => Some(Self::Pow),
            "A" => Some(Self::Atan2),
            ">" => Some(Self::Gt),
            "<" => Some(Self::Lt),
            "D" => Some(Self::Dot),
            "X" => Some(Self::Index),
            _ => None,
        }
    }
}

/// Bracket-free prefix expression tree node.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Numeric scalar constant.
    Const(f64),
    /// SSA register reference `r<idx>` (`0..in_arity` are inputs; `in_arity..` are `=` bindings).
    Reg(u16),
    /// Bounded loop induction variable `i<depth>` (`i0`, `i1`, `i2`, `i3`).
    LoopVar(u8),
    /// Unary operator `op arg`.
    Unary(UnaryOp, Box<Expr>),
    /// Binary operator `op lhs rhs`.
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    /// Clamp `K val lo hi`.
    Clamp(Box<Expr>, Box<Expr>, Box<Expr>),
    /// Conditional branchless/lazy select `? cond then_expr else_expr` (`cond > 0.0`).
    Select(Box<Expr>, Box<Expr>, Box<Expr>),
    /// Dequantize row from Reflex Cell: `L ~<cell_id> <row_idx_expr>` -> `Vec`.
    Lookup { cell_id: u16, index: Box<Expr> },
    /// Quantized Matrix-Vector product: `W ~<cell_id> <vec_expr>` -> `Vec`.
    MatVec { cell_id: u16, vector: Box<Expr> },
    /// Fixed-length vector constructor: `V <len> e_0 ... e_{len-1}` -> `Vec`.
    VecPack(Vec<Expr>),
    /// Statically bounded generator loop: `G <count> <body_expr>` -> `Vec` or `Seq`.
    Generate { count: u16, body: Box<Expr> },
}

impl Expr {
    /// Exact worst-case instruction fuel cost of evaluating this expression once.
    /// Because Noesis forbids unbounded `while` loops and recursion, EVERY valid
    /// Noesis expression has a statically provable, finite worst-case fuel bound!
    pub fn static_fuel_cost(&self) -> u64 {
        match self {
            Self::Const(_) | Self::Reg(_) | Self::LoopVar(_) => 1,
            Self::Unary(_, a) => 1 + a.static_fuel_cost(),
            Self::Binary(_, a, b) => 1 + a.static_fuel_cost() + b.static_fuel_cost(),
            Self::Clamp(x, lo, hi) => {
                1 + x.static_fuel_cost() + lo.static_fuel_cost() + hi.static_fuel_cost()
            }
            Self::Select(c, t, f) => {
                1 + c.static_fuel_cost() + t.static_fuel_cost().max(f.static_fuel_cost())
            }
            Self::Lookup { index, .. } => 2 + index.static_fuel_cost(),
            Self::MatVec { vector, .. } => 4 + vector.static_fuel_cost(),
            Self::VecPack(items) => 1 + items.iter().map(Self::static_fuel_cost).sum::<u64>(),
            Self::Generate { count, body } => 1 + u64::from(*count) * body.static_fuel_cost(),
        }
    }

    /// Count of prefix AST operator/operand tokens in this expression.
    pub fn token_count(&self) -> usize {
        match self {
            Self::Const(_) | Self::Reg(_) | Self::LoopVar(_) => 1,
            Self::Unary(_, a) => 1 + a.token_count(),
            Self::Binary(_, a, b) => 1 + a.token_count() + b.token_count(),
            Self::Clamp(x, lo, hi) | Self::Select(x, lo, hi) => {
                1 + x.token_count() + lo.token_count() + hi.token_count()
            }
            Self::Lookup { index, .. } => 2 + index.token_count(),
            Self::MatVec { vector, .. } => 2 + vector.token_count(),
            Self::VecPack(items) => 2 + items.iter().map(Self::token_count).sum::<usize>(),
            Self::Generate { body, .. } => 2 + body.token_count(),
        }
    }
}

/// A complete, self-contained Noesis v1 program capsule (code + inline quantized weights).
#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    /// Number of scalar inputs (`r0 .. r{in_arity-1}`).
    pub in_arity: u16,
    /// Addressable inline `@Q8` Reflex Cells (`~0`, `~1`, ...).
    pub cells: Vec<ReflexCell>,
    /// Sequential SSA register bindings (`=` statements), producing `r{in_arity + idx}`.
    pub bindings: Vec<Expr>,
    /// Terminal output expression (`@` statement).
    pub output: Expr,
}

impl Module {
    /// Finds a Reflex Cell by ID.
    pub fn cell(&self, id: u16) -> Option<&ReflexCell> {
        self.cells.iter().find(|c| c.id == id)
    }

    /// Surgically hot-patches a Reflex Cell's quantized weights (and optionally scale/bias)
    /// in place without re-parsing or altering control topology.
    pub fn patch_cell(
        &mut self,
        id: u16,
        new_weights: Vec<u8>,
        new_scale: Option<f64>,
        new_bias: Option<f64>,
    ) -> Result<(), String> {
        let cell = self
            .cells
            .iter_mut()
            .find(|c| c.id == id)
            .ok_or_else(|| format!("reflex cell ~{id} not found"))?;
        let expected = cell.expected_len();
        if new_weights.len() != expected {
            return Err(format!(
                "reflex cell ~{id} expects {expected} quantized bytes ({}x{}), got {}",
                cell.rows,
                cell.cols,
                new_weights.len()
            ));
        }
        cell.weights = new_weights;
        if let Some(s) = new_scale {
            cell.scale = s;
        }
        if let Some(b) = new_bias {
            cell.bias = b;
        }
        Ok(())
    }

    /// Exact worst-case VM instruction fuel upper bound for any input vector.
    pub fn static_fuel_bound(&self) -> u64 {
        self.bindings
            .iter()
            .map(Expr::static_fuel_cost)
            .sum::<u64>()
            + self.output.static_fuel_cost()
    }

    /// Total number of logic tokens (excluding Base85 weight payload bytes).
    pub fn logic_token_count(&self) -> usize {
        // Header (`!N1 <arity>`) + `=` markers + `@` marker + expression tokens
        2 + self
            .bindings
            .iter()
            .map(|e| 1 + e.token_count())
            .sum::<usize>()
            + (1 + self.output.token_count())
    }

    /// Total raw parameter count across all inline Reflex Cells.
    pub fn total_weight_params(&self) -> usize {
        self.cells.iter().map(ReflexCell::expected_len).sum()
    }

    /// Computes a FNV-1a structural digest of ONLY the discrete control topology
    /// (ignoring Reflex Cell weights), verifying topology invariance across weight patches.
    pub fn topology_digest(&self) -> u64 {
        let text = crate::parser::emit_topology_only(self);
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in text.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x00000100000001b3);
        }
        h
    }
}

/// Sanitizes any IEEE-754 float into deterministic finite total-arithmetic domain.
/// NaN -> `0.0`, `+Inf` -> `f64::MAX / 2`, `-Inf` -> `f64::MIN / 2`, `-0.0` -> `+0.0`.
#[inline]
pub fn sanitize_f64(v: f64) -> f64 {
    if v.is_nan() {
        0.0
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            1e150
        } else {
            -1e150
        }
    } else if v == 0.0 {
        0.0 // Canonicalize -0.0 to +0.0 for cross-platform bit determinism
    } else {
        v
    }
}
