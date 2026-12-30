//! Human Audit & Formal Projection Lens (`noesis lens`).
//!
//! Because `.noe` source code deliberately discards all human syntactic ergonomics,
//! humans NEVER author or directly read `.noe`. Instead, `lens` projects any `.noe`
//! or `.noeb` capsule into an inspectable safety, resource, and mathematical audit
//! certificate.

use crate::binary;
use crate::ir::{BinaryOp, Expr, Module, UnaryOp};
use crate::parser;

pub fn render_lens_report(module: &Module) -> String {
    let noe_text = parser::emit_noe(module);
    let noeb_bytes = binary::encode_binary(module);
    let total_params = module.total_weight_params();
    let fp32_equiv_bytes = total_params * 4;

    let mut out = String::new();
    out.push_str("========================================================================\n");
    out.push_str("  NOESIS (Νόησις) — HUMAN AUDIT & FORMAL PROJECTION CERTIFICATE\n");
    out.push_str("========================================================================\n");
    out.push_str(&format!(
        "  Input Arity          : {} scalars (r0..r{})\n",
        module.in_arity,
        module.in_arity.saturating_sub(1)
    ));
    out.push_str(&format!(
        "  Topology Digest      : 0x{:016x}\n",
        module.topology_digest()
    ));
    out.push_str("  Static Termination   : PROVEN (unbounded loops & recursion unrepresentable)\n");
    out.push_str(&format!(
        "  Worst-Case Fuel Bound: {} VM instructions\n",
        module.static_fuel_bound()
    ));
    out.push_str(&format!(
        "  Logic Token Count    : {} prefix SSA tokens\n",
        module.logic_token_count()
    ));
    out.push_str(&format!(
        "  Artifact Footprint   : {} bytes (.noe ASCII) | {} bytes (.noeb binary capsule)\n",
        noe_text.len(),
        noeb_bytes.len()
    ));
    if total_params > 0 {
        out.push_str(&format!(
            "  Inline Reflex Weights: {} quantized params ({} B raw vs {} B FP32, {:.1}x compression)\n",
            total_params,
            total_params,
            fp32_equiv_bytes,
            (fp32_equiv_bytes as f64) / (total_params as f64)
        ));
    }

    if !module.cells.is_empty() {
        out.push_str("\n[Reflex Cache Cells (@Q8 Inline Parameter Matrices)]\n");
        for c in &module.cells {
            let min_q = c.weights.iter().copied().min().unwrap_or(0);
            let max_q = c.weights.iter().copied().max().unwrap_or(0);
            let min_v = (f64::from(min_q) + c.bias) * c.scale;
            let max_v = (f64::from(max_q) + c.bias) * c.scale;
            out.push_str(&format!(
                "  ~{} : shape={}x{} ({} params), dequant=(q {:+.4}) * {:.6}, active_range=[{:+.4}, {:+.4}]\n",
                c.id,
                c.rows,
                c.cols,
                c.expected_len(),
                c.bias,
                c.scale,
                min_v.min(max_v),
                min_v.max(max_v)
            ));
        }
    }

    out.push_str("\n[Projected Mathematical Dataflow (Decompiled SSA)]\n");
    for (idx, b) in module.bindings.iter().enumerate() {
        let reg = module.in_arity + idx as u16;
        out.push_str(&format!("  r{reg} := {}\n", project_expr(b)));
    }
    out.push_str(&format!("  OUT := {}\n", project_expr(&module.output)));
    out.push_str("========================================================================\n");
    out
}

fn project_expr(expr: &Expr) -> String {
    match expr {
        Expr::Const(v) => parser::format_num(*v),
        Expr::Reg(r) => format!("r{r}"),
        Expr::LoopVar(d) => format!("i{d}"),
        Expr::Unary(op, a) => {
            let inner = project_expr(a);
            match op {
                UnaryOp::Neg => format!("(-{inner})"),
                UnaryOp::Abs => format!("abs({inner})"),
                UnaryOp::Sqrt => format!("sqrt_total({inner})"),
                UnaryOp::Tanh => format!("tanh({inner})"),
                UnaryOp::Sin => format!("sin({inner})"),
                UnaryOp::Cos => format!("cos({inner})"),
                UnaryOp::Exp => format!("exp_clamped({inner})"),
                UnaryOp::Floor => format!("floor({inner})"),
                UnaryOp::ArgMax => format!("argmax({inner})"),
                UnaryOp::Sum => format!("sum({inner})"),
            }
        }
        Expr::Binary(op, a, b) => {
            let lhs = project_expr(a);
            let rhs = project_expr(b);
            match op {
                BinaryOp::Add => format!("({lhs} + {rhs})"),
                BinaryOp::Sub => format!("({lhs} - {rhs})"),
                BinaryOp::Mul => format!("({lhs} * {rhs})"),
                BinaryOp::Div => format!("({lhs} / {rhs})"),
                BinaryOp::Mod => format!("euclid_mod({lhs}, {rhs})"),
                BinaryOp::Pow => format!("pow({lhs}, {rhs})"),
                BinaryOp::Atan2 => format!("atan2({lhs}, {rhs})"),
                BinaryOp::Gt => format!("({lhs} > {rhs})"),
                BinaryOp::Lt => format!("({lhs} < {rhs})"),
                BinaryOp::Dot => format!("dot({lhs}, {rhs})"),
                BinaryOp::Index => format!("{lhs}[{rhs}]"),
            }
        }
        Expr::Clamp(x, lo, hi) => format!(
            "clamp({}, {}, {})",
            project_expr(x),
            project_expr(lo),
            project_expr(hi)
        ),
        Expr::Select(c, t, f) => format!(
            "select({} > 0 ? {} : {})",
            project_expr(c),
            project_expr(t),
            project_expr(f)
        ),
        Expr::Lookup { cell_id, index } => {
            format!("Cell[~{cell_id}].row({})", project_expr(index))
        }
        Expr::MatVec { cell_id, vector } => {
            format!("(Cell[~{cell_id}] @ {})", project_expr(vector))
        }
        Expr::VecPack(items) => {
            let parts: Vec<String> = items.iter().map(project_expr).collect();
            format!("[{}]", parts.join(", "))
        }
        Expr::Generate { count, body } => {
            format!("seq(0..{count}, {})", project_expr(body))
        }
    }
}
