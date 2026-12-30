//! Native AOT Machine-Code Backend + Safe Rust & C-ABI Binding Emitter for Noesis `!N2`.
//!
//! Compiles verified `SysModule` ASTs (after all bounds & alias obligations are
//! statically discharged by `prover.rs`) into zero-bounds-check, `restrict`-qualified,
//! SIMD-vectorized native machine code via LLVM/Clang (or GCC fallback).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::sys::ast::{
    BinAluOp, CmpOp, Function, Operand, ReduceKind, Rhs, ScalarType, SchemaDef, Stmt, SysModule,
    SysType, UnaryAluOp,
};
use crate::sys::prover::verify_sys_module;

#[derive(Debug, Clone)]
pub struct NativeBuildArtifacts {
    pub c_source: String,
    pub c_header: String,
    pub rust_ffi: String,
    pub eliminated_bounds_checks: usize,
}

/// Verifies `module` and generates freestanding C99/SIMD translation unit, C header,
/// and zero-copy Safe Rust FFI wrapper.
pub fn emit_native_sources(
    module: &SysModule,
    symbol_prefix: &str,
) -> Result<NativeBuildArtifacts, String> {
    let cert = verify_sys_module(module).map_err(|e| e.to_string())?;
    let eliminated = cert.total_eliminated_bounds_checks();

    let c_source = emit_c_translation_unit(module, symbol_prefix);
    let c_header = emit_c_header(module, symbol_prefix);
    let rust_ffi = emit_rust_ffi_wrapper(module, symbol_prefix);

    Ok(NativeBuildArtifacts {
        c_source,
        c_header,
        rust_ffi,
        eliminated_bounds_checks: eliminated,
    })
}

/// Compiles a verified `SysModule` directly into a native shared library (`.so` / `.dylib`)
/// using the host LLVM/Clang (or GCC) optimizing backend (`-O3 -march=native`).
pub fn compile_shared_lib(
    module: &SysModule,
    symbol_prefix: &str,
    out_so_path: &Path,
) -> Result<NativeBuildArtifacts, String> {
    let artifacts = emit_native_sources(module, symbol_prefix)?;

    let tmp_c = out_so_path.with_extension("noesis_gen.c");
    fs::write(&tmp_c, &artifacts.c_source)
        .map_err(|e| format!("failed to write temporary C codegen file: {e}"))?;

    let compiler = detect_c_compiler()?;
    let mut cmd = Command::new(&compiler);
    cmd.args([
        "-std=gnu11",
        "-O3",
        "-march=native",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-funroll-loops",
        "-fPIC",
        "-shared",
    ]);
    if cfg!(target_arch = "x86_64") && compiler.contains("clang") {
        cmd.arg("-mprefer-vector-width=512");
    }
    let status = cmd
        .arg(&tmp_c)
        .arg("-lm")
        .arg("-o")
        .arg(out_so_path)
        .output()
        .map_err(|e| format!("failed to invoke native backend `{compiler}`: {e}"))?;

    let _ = fs::remove_file(&tmp_c);

    if !status.status.success() {
        let stderr = String::from_utf8_lossy(&status.stderr);
        return Err(format!("native backend `{compiler}` failed:\n{stderr}"));
    }

    Ok(artifacts)
}

fn detect_c_compiler() -> Result<String, String> {
    for candidate in ["clang", "gcc", "cc"] {
        if let Ok(out) = Command::new(candidate).arg("--version").output() {
            if out.status.success() {
                return Ok(candidate.to_string());
            }
        }
    }
    Err("no native C/LLVM backend found on PATH (install `clang` or `gcc`)".to_string())
}

fn res_c_type_name(ok: ScalarType, err: ScalarType) -> String {
    format!("noesis_res_{}_{}", ok.name(), err.name())
}

fn own_c_type_name(elem: ScalarType) -> String {
    format!("noesis_own_{}", elem.name())
}

fn c_value_type(ty: &SysType) -> String {
    match ty {
        SysType::Scalar(s) => s.c_type().to_string(),
        SysType::Res(ok, err) => res_c_type_name(*ok, *err),
        SysType::Own(elem) => own_c_type_name(*elem),
        _ => "void".to_string(),
    }
}

fn push_unique_res(out: &mut Vec<(ScalarType, ScalarType)>, ok: ScalarType, err: ScalarType) {
    if !out.contains(&(ok, err)) {
        out.push((ok, err));
    }
}

fn push_unique_own(out: &mut Vec<ScalarType>, elem: ScalarType) {
    if !out.contains(&elem) {
        out.push(elem);
    }
}

fn collect_own_from_sig(f: &Function, out: &mut Vec<ScalarType>) {
    for p in &f.params {
        if let SysType::Own(elem) = p.ty {
            push_unique_own(out, elem);
        }
    }
    if let SysType::Own(elem) = f.ret_type {
        push_unique_own(out, elem);
    }
}

fn emit_c_own_typedefs(out: &mut String, own_types: &[ScalarType]) {
    for &elem in own_types {
        out.push_str(&format!(
            "typedef struct {{ {} *ptr; size_t len; }} {};\n",
            elem.c_type(),
            own_c_type_name(elem)
        ));
    }
    if !own_types.is_empty() {
        out.push('\n');
    }
}

fn collect_res_from_sig(f: &Function, out: &mut Vec<(ScalarType, ScalarType)>) {
    for p in &f.params {
        if let SysType::Res(ok, err) = p.ty {
            push_unique_res(out, ok, err);
        }
    }
    if let SysType::Res(ok, err) = f.ret_type {
        push_unique_res(out, ok, err);
    }
}

fn collect_res_from_stmts(stmts: &[Stmt], out: &mut Vec<(ScalarType, ScalarType)>) {
    for stmt in stmts {
        match stmt {
            Stmt::Let { ty, rhs, .. } => {
                if let SysType::Res(ok, err) = *ty {
                    push_unique_res(out, ok, err);
                }
                if let Rhs::Reduce { body, .. } = rhs {
                    collect_res_from_stmts(body, out);
                }
            }
            Stmt::Var {
                ty: SysType::Res(ok, err),
                ..
            } => {
                push_unique_res(out, *ok, *err);
            }
            Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
                collect_res_from_stmts(body, out);
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_res_from_stmts(then_body, out);
                collect_res_from_stmts(else_body, out);
            }
            _ => {}
        }
    }
}

fn emit_c_res_typedefs(out: &mut String, res_types: &[(ScalarType, ScalarType)]) {
    for &(ok, err) in res_types {
        out.push_str(&format!(
            "typedef struct {{ bool is_ok; {} ok; {} err; }} {};\n",
            ok.c_type(),
            err.c_type(),
            res_c_type_name(ok, err)
        ));
    }
    if !res_types.is_empty() {
        out.push('\n');
    }
}

fn build_schema_map(module: &SysModule) -> HashMap<&str, &SchemaDef> {
    let mut map = HashMap::with_capacity(module.schemas.len());
    for s in &module.schemas {
        map.insert(s.name.as_str(), s);
    }
    map
}

fn emit_c_translation_unit(module: &SysModule, prefix: &str) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str(
        "/* AUTO-GENERATED BY NOESISC (!N2 NATIVE SYSTEMS BACKEND) — DO NOT EDIT BY HAND */\n",
    );
    out.push_str(
        "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <stdlib.h>\n#include <math.h>\n\n",
    );

    let schemas = build_schema_map(module);
    let mut res_types = Vec::new();
    let mut own_types = Vec::new();
    for f in &module.functions {
        collect_res_from_sig(f, &mut res_types);
        collect_res_from_stmts(&f.body, &mut res_types);
        collect_own_from_sig(f, &mut own_types);
    }
    emit_c_res_typedefs(&mut out, &res_types);
    emit_c_own_typedefs(&mut out, &own_types);

    // Emit 64-byte cache-line aligned static Reflex Cells in `.rodata`
    for cell in &module.cells {
        out.push_str(&format!(
            "static const uint8_t __attribute__((aligned(64))) noesis_cell_{}[{}] = {{",
            cell.id,
            cell.weights.len()
        ));
        for (i, b) in cell.weights.iter().enumerate() {
            if i % 22 == 0 {
                out.push_str("\n  ");
            }
            out.push_str(&format!("{b},"));
        }
        out.push_str("\n};\n");
        out.push_str(&format!(
            "static const float noesis_cell_{}_scale = {:.9}f;\n",
            cell.id, cell.scale as f32
        ));
        out.push_str(&format!(
            "static const float noesis_cell_{}_bias = {:.9}f;\n\n",
            cell.id, cell.bias as f32
        ));
    }

    // Forward declarations so functions can call each other in any order
    for f in &module.functions {
        out.push_str(&format!("{};\n", c_fn_prototype(f, &schemas, prefix, true)));
    }
    out.push('\n');

    for f in &module.functions {
        emit_c_function(
            &mut out,
            f,
            &module.cells,
            &schemas,
            &module.functions,
            prefix,
        );
        out.push('\n');
    }

    out
}

fn c_fn_prototype(
    f: &Function,
    schemas: &HashMap<&str, &SchemaDef>,
    prefix: &str,
    with_restrict: bool,
) -> String {
    let ret = match &f.ret_type {
        SysType::Scalar(s) => s.c_type().to_string(),
        SysType::Res(ok, err) => res_c_type_name(*ok, *err),
        SysType::Own(elem) => own_c_type_name(*elem),
        SysType::Void => "void".to_string(),
        _ => "void".to_string(),
    };
    let restrict_kw = if with_restrict { " __restrict" } else { "" };
    let mut args = Vec::new();
    for p in &f.params {
        match &p.ty {
            SysType::Scalar(s) => {
                args.push(format!("{} r{}", s.c_type(), p.reg));
            }
            SysType::Res(ok, err) => {
                args.push(format!("{} r{}", res_c_type_name(*ok, *err), p.reg));
            }
            SysType::RoSlice(s) => {
                args.push(format!(
                    "const {} *{} r{}_ptr, size_t r{}_len",
                    s.c_type(),
                    restrict_kw,
                    p.reg,
                    p.reg
                ));
            }
            SysType::MutSlice(s) => {
                args.push(format!(
                    "{} *{} r{}_ptr, size_t r{}_len",
                    s.c_type(),
                    restrict_kw,
                    p.reg,
                    p.reg
                ));
            }
            SysType::Own(s) => {
                args.push(format!("{} r{}_own", own_c_type_name(*s), p.reg));
            }
            SysType::SoaRo(sname) => {
                let schema = schemas[sname.as_str()];
                for fld in &schema.fields {
                    args.push(format!(
                        "const {} *{} r{}_{}_ptr",
                        fld.ty.c_type(),
                        restrict_kw,
                        p.reg,
                        fld.name
                    ));
                }
                args.push(format!("size_t r{}_len", p.reg));
            }
            SysType::SoaMut(sname) => {
                let schema = schemas[sname.as_str()];
                for fld in &schema.fields {
                    args.push(format!(
                        "{} *{} r{}_{}_ptr",
                        fld.ty.c_type(),
                        restrict_kw,
                        p.reg,
                        fld.name
                    ));
                }
                args.push(format!("size_t r{}_len", p.reg));
            }
            SysType::Arena => {
                args.push(format!(
                    "uint8_t *{} r{}_ptr, size_t r{}_len",
                    restrict_kw, p.reg, p.reg
                ));
            }
            SysType::Void => {}
        }
    }
    let arg_list = if args.is_empty() {
        "void".to_string()
    } else {
        args.join(", ")
    };
    format!("{ret} {prefix}_{}({arg_list})", f.name)
}

fn emit_c_function<'a>(
    out: &mut String,
    f: &'a Function,
    cells: &'a [crate::ir::ReflexCell],
    schemas: &HashMap<&'a str, &'a SchemaDef>,
    all_fns: &'a [Function],
    prefix: &'a str,
) {
    out.push_str(&format!(
        "{} {{\n",
        c_fn_prototype(f, schemas, prefix, true)
    ));
    let mut reg_types: HashMap<u32, SysType> = HashMap::new();
    let mut live_own_regs: Vec<u32> = Vec::new();
    for p in &f.params {
        reg_types.insert(p.reg, p.ty.clone());
        match p.ty {
            SysType::Arena => {
                out.push_str(&format!("  size_t r{}_off = 0;\n", p.reg));
                out.push_str(&format!("  (void)r{}_off;\n", p.reg));
            }
            SysType::Own(elem) => {
                out.push_str(&format!(
                    "  {} * r{}_ptr = r{}_own.ptr;\n  const size_t r{}_len = r{}_own.len;\n",
                    elem.c_type(),
                    p.reg,
                    p.reg,
                    p.reg,
                    p.reg
                ));
                out.push_str(&format!("  (void)r{}_len;\n", p.reg));
                live_own_regs.push(p.reg);
            }
            _ => {}
        }
    }

    let mut fn_map: HashMap<&str, &Function> = HashMap::new();
    for af in all_fns {
        fn_map.insert(af.name.as_str(), af);
    }

    let mut cg = FnCodegen {
        ret_type: &f.ret_type,
        cells,
        schemas: schemas.clone(),
        fn_map,
        prefix,
        reg_types,
        add_const_noovf: std::collections::HashSet::new(),
        live_own_regs,
        tmp_counter: 0,
    };
    cg.emit_stmts(out, &f.body, 1);
    out.push_str("}\n");
}

struct FnCodegen<'a> {
    ret_type: &'a SysType,
    cells: &'a [crate::ir::ReflexCell],
    schemas: HashMap<&'a str, &'a SchemaDef>,
    fn_map: HashMap<&'a str, &'a Function>,
    prefix: &'a str,
    reg_types: HashMap<u32, SysType>,
    /// Tracks `usize` registers formed via `add base K` (`K >= 1`) that carry `r{reg}_noovf`.
    add_const_noovf: std::collections::HashSet<u32>,
    /// Tracks currently live `own<T>` registers so OOM failure paths free cleanly without leaks.
    live_own_regs: Vec<u32>,
    tmp_counter: usize,
}

impl<'a> FnCodegen<'a> {
    fn default_return_stmt(&self) -> String {
        match self.ret_type {
            SysType::Void => "return;".to_string(),
            SysType::Scalar(s) => format!("return {};", s.zero_c_literal()),
            SysType::Res(ok, err) => format!(
                "return (({}){{ .is_ok = false, .ok = {}, .err = {} }});",
                res_c_type_name(*ok, *err),
                ok.zero_c_literal(),
                err.zero_c_literal()
            ),
            SysType::Own(elem) => format!(
                "return (({}){{ .ptr = ({} *)0, .len = 0ULL }});",
                own_c_type_name(*elem),
                elem.c_type()
            ),
            _ => "return;".to_string(),
        }
    }

    fn fmt_op(&self, op: &Operand, ty: ScalarType) -> String {
        match op {
            Operand::Reg(r) => format!("r{r}"),
            Operand::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
            Operand::IntLit(v) => match ty {
                ScalarType::U64 => format!("{v}ULL"),
                ScalarType::Usize => format!("((size_t){v}ULL)"),
                ScalarType::I64 => format!("{v}LL"),
                ScalarType::U32 => format!("{v}U"),
                _ => format!("(({} ){v})", ty.c_type()),
            },
            Operand::FloatLit(fv) => {
                let s = if fv.fract() == 0.0 {
                    format!("{fv:.1}")
                } else {
                    format!("{fv:.9}")
                };
                if ty == ScalarType::F32 {
                    format!("{s}f")
                } else {
                    s
                }
            }
        }
    }

    fn fmt_value_op(&self, op: &Operand, ty: &SysType) -> String {
        match ty {
            SysType::Scalar(s) => self.fmt_op(op, *s),
            SysType::Res(_, _) => format!("r{}", op.as_reg().unwrap()),
            SysType::Own(elem) => {
                let r = op.as_reg().unwrap();
                format!(
                    "(({}){{ .ptr = r{r}_ptr, .len = r{r}_len }})",
                    own_c_type_name(*elem)
                )
            }
            _ => unreachable!(),
        }
    }

    fn infer_op_scalar(&self, op: &Operand) -> ScalarType {
        match op {
            Operand::Reg(r) => match self.reg_types.get(r) {
                Some(SysType::Scalar(s)) => *s,
                _ => ScalarType::Usize,
            },
            Operand::BoolLit(_) => ScalarType::Bool,
            Operand::IntLit(_) => ScalarType::I64,
            Operand::FloatLit(_) => ScalarType::F64,
        }
    }

    fn format_call_args(&mut self, callee: &str, args: &[Operand]) -> (Vec<String>, Vec<u32>) {
        let target_fn = self.fn_map[callee];
        let mut c_args = Vec::new();
        let mut moved_owns = Vec::new();
        for (arg, param) in args.iter().zip(target_fn.params.iter()) {
            match &param.ty {
                SysType::Scalar(s) => c_args.push(self.fmt_op(arg, *s)),
                SysType::Res(_, _) => {
                    let r = arg.as_reg().unwrap();
                    c_args.push(format!("r{r}"));
                }
                SysType::RoSlice(_) | SysType::MutSlice(_) => {
                    let r = arg.as_reg().unwrap();
                    c_args.push(format!("r{r}_ptr, r{r}_len"));
                }
                SysType::Own(elem) => {
                    let r = arg.as_reg().unwrap();
                    c_args.push(format!(
                        "(({}){{ .ptr = r{r}_ptr, .len = r{r}_len }})",
                        own_c_type_name(*elem)
                    ));
                    moved_owns.push(r);
                }
                SysType::SoaRo(sname) | SysType::SoaMut(sname) => {
                    let r = arg.as_reg().unwrap();
                    let schema = self.schemas[sname.as_str()];
                    for fld in &schema.fields {
                        c_args.push(format!("r{r}_{}_ptr", fld.name));
                    }
                    c_args.push(format!("r{r}_len"));
                }
                SysType::Arena => {
                    let r = arg.as_reg().unwrap();
                    c_args.push(format!(
                        "(r{r}_off == 0ULL ? r{r}_ptr : (r{r}_ptr + r{r}_off)), (r{r}_len - r{r}_off)"
                    ));
                }
                SysType::Void => {}
            }
        }
        (c_args, moved_owns)
    }

    fn emit_stmts(&mut self, out: &mut String, stmts: &[Stmt], indent: usize) {
        let pad = "  ".repeat(indent);
        // Detect sequential or nested reborrows of the same owner within this C block so
        // `__restrict` is emitted strictly when C11 6.7.3.1p4 is guaranteed satisfied.
        fn count_borrows_rec(stmts: &[Stmt], map: &mut HashMap<u32, (usize, bool)>) {
            for s in stmts {
                match s {
                    Stmt::OwnRo { owner_reg, .. } => {
                        let e = map.entry(*owner_reg).or_insert((0, false));
                        e.0 += 1;
                    }
                    Stmt::OwnMut { owner_reg, .. } => {
                        let e = map.entry(*owner_reg).or_insert((0, false));
                        e.0 += 1;
                        e.1 = true;
                    }
                    Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
                        count_borrows_rec(body, map);
                    }
                    Stmt::If {
                        then_body,
                        else_body,
                        ..
                    } => {
                        count_borrows_rec(then_body, map);
                        count_borrows_rec(else_body, map);
                    }
                    Stmt::Let {
                        rhs: Rhs::Reduce { body, .. },
                        ..
                    } => {
                        count_borrows_rec(body, map);
                    }
                    _ => {}
                }
            }
        }
        let mut borrow_counts: HashMap<u32, (usize, bool)> = HashMap::new();
        count_borrows_rec(stmts, &mut borrow_counts);
        let use_restrict_for = |owner: u32| -> &'static str {
            match borrow_counts.get(&owner) {
                Some(&(cnt, true)) if cnt > 1 => "",
                _ => " __restrict",
            }
        };

        for stmt in stmts {
            match stmt {
                Stmt::Requires(_) | Stmt::Ensures(_) => {
                    // Contracts are statically verified at compile time with zero runtime overhead.
                }
                Stmt::OwnAlloc {
                    dst_reg,
                    elem_ty,
                    count,
                } => {
                    let c_ty = elem_ty.c_type();
                    let cnt_s = self.fmt_op(count, ScalarType::Usize);
                    let mut oom_cleanup = String::new();
                    for &prev_own in &self.live_own_regs {
                        oom_cleanup.push_str(&format!("free((void *)r{prev_own}_ptr); "));
                    }
                    let def_ret = self.default_return_stmt();
                    self.reg_types.insert(*dst_reg, SysType::Own(*elem_ty));
                    self.live_own_regs.push(*dst_reg);
                    out.push_str(&format!(
                        "{pad}const size_t r{dst_reg}_len = {cnt_s};\n\
                         {pad}{c_ty} * r{dst_reg}_ptr = (r{dst_reg}_len == 0ULL) ? ({c_ty} *)0 : ({c_ty} *)calloc(r{dst_reg}_len, sizeof({c_ty}));\n\
                         {pad}if (__builtin_expect(r{dst_reg}_len != 0ULL && r{dst_reg}_ptr == ({c_ty} *)0, 0)) {{ {oom_cleanup}{def_ret} }}\n"
                    ));
                }
                Stmt::OwnRo {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                } => {
                    let c_ty = elem_ty.c_type();
                    let rk = use_restrict_for(*owner_reg);
                    self.reg_types.insert(*dst_reg, SysType::RoSlice(*elem_ty));
                    out.push_str(&format!(
                        "{pad}const {c_ty} *{rk} r{dst_reg}_ptr = r{owner_reg}_ptr;\n\
                         {pad}const size_t r{dst_reg}_len = r{owner_reg}_len;\n"
                    ));
                }
                Stmt::OwnMut {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                } => {
                    let c_ty = elem_ty.c_type();
                    let rk = use_restrict_for(*owner_reg);
                    self.reg_types.insert(*dst_reg, SysType::MutSlice(*elem_ty));
                    out.push_str(&format!(
                        "{pad}{c_ty} *{rk} r{dst_reg}_ptr = r{owner_reg}_ptr;\n\
                         {pad}const size_t r{dst_reg}_len = r{owner_reg}_len;\n"
                    ));
                }
                Stmt::OwnMove {
                    dst_reg,
                    elem_ty,
                    src_reg,
                } => {
                    let c_ty = elem_ty.c_type();
                    self.reg_types.insert(*dst_reg, SysType::Own(*elem_ty));
                    self.live_own_regs.retain(|&r| r != *src_reg);
                    self.live_own_regs.push(*dst_reg);
                    out.push_str(&format!(
                        "{pad}{c_ty} * r{dst_reg}_ptr = r{src_reg}_ptr;\n\
                         {pad}const size_t r{dst_reg}_len = r{src_reg}_len;\n\
                         {pad}r{src_reg}_ptr = ({c_ty} *)0;\n\
                         {pad}(void)r{dst_reg}_len;\n"
                    ));
                }
                Stmt::OwnFree { owner_reg } => {
                    let elem_ty = self.reg_types[owner_reg].own_elem().unwrap();
                    let c_ty = elem_ty.c_type();
                    self.live_own_regs.retain(|&r| r != *owner_reg);
                    out.push_str(&format!(
                        "{pad}free((void *)r{owner_reg}_ptr);\n\
                         {pad}r{owner_reg}_ptr = ({c_ty} *)0;\n"
                    ));
                }
                Stmt::CallVoid { callee, args } => {
                    let (c_args, moved_owns) = self.format_call_args(callee, args);
                    out.push_str(&format!(
                        "{pad}{}_{callee}({});\n",
                        self.prefix,
                        c_args.join(", ")
                    ));
                    for r in moved_owns {
                        self.live_own_regs.retain(|&x| x != r);
                        if let Some(elem) = self.reg_types.get(&r).and_then(SysType::own_elem) {
                            out.push_str(&format!("{pad}r{r}_ptr = ({} *)0;\n", elem.c_type()));
                        }
                    }
                }
                Stmt::GuardLe { lhs, rhs } => {
                    let a = self.fmt_op(lhs, ScalarType::Usize);
                    let b = self.fmt_op(rhs, ScalarType::Usize);
                    let lhs_ovf = match lhs {
                        Operand::Reg(r) if self.add_const_noovf.contains(r) => Some(*r),
                        _ => None,
                    };
                    let rhs_ovf =
                        matches!(rhs, Operand::Reg(r) if self.add_const_noovf.contains(r));
                    let cond = match (lhs_ovf, rhs_ovf) {
                        (Some(r), false) => format!("(r{r}_noovf && ({a} <= {b}))"),
                        _ => format!("({a} <= {b})"),
                    };
                    out.push_str(&format!(
                        "{pad}if (__builtin_expect(!{cond}, 0)) {{ {} }}\n",
                        self.default_return_stmt()
                    ));
                }
                Stmt::GuardPow2 { op } => {
                    self.tmp_counter += 1;
                    let id = self.tmp_counter;
                    let v = self.fmt_op(op, ScalarType::Usize);
                    out.push_str(&format!(
                        "{pad}const size_t pow2_v_{id} = {v};\n\
                         {pad}if (__builtin_expect(!(pow2_v_{id} >= 1ULL && (pow2_v_{id} & (pow2_v_{id} - 1ULL)) == 0ULL), 0)) {{ {} }}\n",
                        self.default_return_stmt()
                    ));
                }
                Stmt::ArenaAlloc {
                    dst_reg,
                    elem_ty,
                    arena_reg,
                    count,
                } => {
                    self.tmp_counter += 1;
                    let id = self.tmp_counter;
                    let c_ty = elem_ty.c_type();
                    let cnt_s = self.fmt_op(count, ScalarType::Usize);
                    let def_ret = self.default_return_stmt();
                    self.reg_types.insert(*dst_reg, SysType::MutSlice(*elem_ty));
                    out.push_str(&format!(
                        "{pad}const size_t alloc_cnt_{id} = {cnt_s};\n\
                         {pad}const size_t alloc_pad_{id} = (alloc_cnt_{id} == 0ULL) ? 0ULL : ((64ULL - (((uintptr_t)r{arena_reg}_ptr + r{arena_reg}_off) & 63ULL)) & 63ULL);\n\
                         {pad}size_t alloc_off_{id} = 0;\n\
                         {pad}size_t alloc_bytes_{id} = 0;\n\
                         {pad}size_t alloc_end_{id} = 0;\n\
                         {pad}if (__builtin_expect(__builtin_add_overflow(r{arena_reg}_off, alloc_pad_{id}, &alloc_off_{id}) || __builtin_mul_overflow(alloc_cnt_{id}, sizeof({c_ty}), &alloc_bytes_{id}) || __builtin_add_overflow(alloc_off_{id}, alloc_bytes_{id}, &alloc_end_{id}) || alloc_end_{id} > r{arena_reg}_len, 0)) {{ {def_ret} }}\n\
                         {pad}{c_ty} * __restrict r{dst_reg}_ptr = (alloc_cnt_{id} == 0ULL) ? ({c_ty} *)0 : ({c_ty} *)__builtin_assume_aligned((void *)(r{arena_reg}_ptr + alloc_off_{id}), 64);\n\
                         {pad}const size_t r{dst_reg}_len = alloc_cnt_{id};\n\
                         {pad}r{arena_reg}_off = alloc_end_{id};\n"
                    ));
                }
                Stmt::SplitMut {
                    src_reg,
                    mid,
                    left_reg,
                    right_reg,
                } => {
                    self.tmp_counter += 1;
                    let id = self.tmp_counter;
                    let elem_ty = self.reg_types[src_reg].slice_elem().unwrap();
                    let c_ty = elem_ty.c_type();
                    let mid_s = self.fmt_op(mid, ScalarType::Usize);
                    self.reg_types.insert(*left_reg, SysType::MutSlice(elem_ty));
                    self.reg_types
                        .insert(*right_reg, SysType::MutSlice(elem_ty));
                    out.push_str(&format!(
                        "{pad}const size_t split_m_{id} = (({mid_s}) <= r{src_reg}_len ? ({mid_s}) : r{src_reg}_len);\n\
                         {pad}{c_ty} * __restrict r{left_reg}_ptr = r{src_reg}_ptr;\n\
                         {pad}const size_t r{left_reg}_len = split_m_{id};\n\
                         {pad}{c_ty} * __restrict r{right_reg}_ptr = (split_m_{id} == 0ULL ? r{src_reg}_ptr : (r{src_reg}_ptr + split_m_{id}));\n\
                         {pad}const size_t r{right_reg}_len = (r{src_reg}_len - split_m_{id});\n"
                    ));
                }
                Stmt::ColRo {
                    dst_reg,
                    elem_ty,
                    table_reg,
                    field,
                } => {
                    let c_ty = elem_ty.c_type();
                    self.reg_types.insert(*dst_reg, SysType::RoSlice(*elem_ty));
                    out.push_str(&format!(
                        "{pad}const {c_ty} * __restrict r{dst_reg}_ptr = r{table_reg}_{field}_ptr;\n\
                         {pad}const size_t r{dst_reg}_len = r{table_reg}_len;\n"
                    ));
                }
                Stmt::ColMut {
                    dst_reg,
                    elem_ty,
                    table_reg,
                    field,
                } => {
                    let c_ty = elem_ty.c_type();
                    self.reg_types.insert(*dst_reg, SysType::MutSlice(*elem_ty));
                    out.push_str(&format!(
                        "{pad}{c_ty} * __restrict r{dst_reg}_ptr = r{table_reg}_{field}_ptr;\n\
                         {pad}const size_t r{dst_reg}_len = r{table_reg}_len;\n"
                    ));
                }
                Stmt::TryRet {
                    dst_reg,
                    dst_ty,
                    res_reg,
                } => {
                    let SysType::Res(fn_ok, fn_err) = *self.ret_type else {
                        unreachable!()
                    };
                    let fn_res_c = res_c_type_name(fn_ok, fn_err);
                    let dst_c = dst_ty.c_type();
                    self.reg_types.insert(*dst_reg, SysType::Scalar(*dst_ty));
                    out.push_str(&format!(
                        "{pad}if (__builtin_expect(!r{res_reg}.is_ok, 0)) {{ return (({fn_res_c}){{ .is_ok = false, .ok = {}, .err = r{res_reg}.err }}); }}\n\
                         {pad}const {dst_c} r{dst_reg} = r{res_reg}.ok;\n",
                        fn_ok.zero_c_literal()
                    ));
                }
                Stmt::Var { reg, ty, init } => {
                    self.reg_types.insert(*reg, ty.clone());
                    let init_s = self.fmt_value_op(init, ty);
                    let c_ty = c_value_type(ty);
                    out.push_str(&format!("{pad}{c_ty} r{reg} = {init_s};\n"));
                }
                Stmt::Set { reg, value } => {
                    let ty = self.reg_types[reg].clone();
                    let val_s = self.fmt_value_op(value, &ty);
                    out.push_str(&format!("{pad}r{reg} = {val_s};\n"));
                }
                Stmt::Store {
                    slice_reg,
                    index,
                    value,
                } => {
                    let elem_ty = self.reg_types[slice_reg].slice_elem().unwrap();
                    let idx_s = self.fmt_op(index, ScalarType::Usize);
                    let val_s = self.fmt_op(value, elem_ty);
                    // ZERO bounds check: statically proven in-bounds by `prover.rs`!
                    out.push_str(&format!("{pad}r{slice_reg}_ptr[{idx_s}] = {val_s};\n"));
                }
                Stmt::Prefetch { slice_reg, index } => {
                    let idx_s = self.fmt_op(index, ScalarType::Usize);
                    out.push_str(&format!(
                        "{pad}__builtin_prefetch((const void *)(r{slice_reg}_ptr + ({idx_s})), 0, 3);\n"
                    ));
                }
                Stmt::ForRange {
                    idx_reg,
                    start,
                    end,
                    parallel,
                    body,
                } => {
                    self.tmp_counter += 1;
                    let id = self.tmp_counter;
                    self.reg_types
                        .insert(*idx_reg, SysType::Scalar(ScalarType::Usize));
                    let s_str = self.fmt_op(start, ScalarType::Usize);
                    let e_str = self.fmt_op(end, ScalarType::Usize);
                    out.push_str(&format!("{pad}const size_t for_end_{id} = {e_str};\n"));
                    if *parallel {
                        out.push_str(&format!(
                            "{pad}#if defined(__clang__)\n\
                             {pad}#pragma clang loop vectorize(enable) interleave_count(4)\n\
                             {pad}#elif defined(__GNUC__)\n\
                             {pad}#pragma GCC ivdep\n\
                             {pad}#endif\n"
                        ));
                    }
                    out.push_str(&format!(
                        "{pad}for (size_t r{idx_reg} = {s_str}; r{idx_reg} < for_end_{id}; ++r{idx_reg}) {{\n"
                    ));
                    self.emit_stmts(out, body, indent + 1);
                    out.push_str(&format!("{pad}}}\n"));
                }
                Stmt::WhileLt { lhs, rhs, body } => {
                    let common = match (lhs, rhs) {
                        (Operand::Reg(ra), _) => self.infer_op_scalar(&Operand::Reg(*ra)),
                        (_, Operand::Reg(rb)) => self.infer_op_scalar(&Operand::Reg(*rb)),
                        _ => ScalarType::Usize,
                    };
                    let ls = self.fmt_op(lhs, common);
                    let rs = self.fmt_op(rhs, common);
                    let lhs_ovf = match lhs {
                        Operand::Reg(r)
                            if common == ScalarType::Usize && self.add_const_noovf.contains(r) =>
                        {
                            Some(*r)
                        }
                        _ => None,
                    };
                    let rhs_ovf = common == ScalarType::Usize
                        && matches!(rhs, Operand::Reg(r) if self.add_const_noovf.contains(r));
                    let cond = match (lhs_ovf, rhs_ovf) {
                        (Some(r), false) => format!("(r{r}_noovf && ({ls} < {rs}))"),
                        _ => format!("({ls} < {rs})"),
                    };
                    out.push_str(&format!("{pad}while {cond} {{\n"));
                    self.emit_stmts(out, body, indent + 1);
                    out.push_str(&format!("{pad}}}\n"));
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c_str = self.fmt_op(cond, ScalarType::Bool);
                    let pre_owns = self.live_own_regs.clone();
                    out.push_str(&format!("{pad}if ({c_str}) {{\n"));
                    self.emit_stmts(out, then_body, indent + 1);
                    let then_owns = self.live_own_regs.clone();
                    self.live_own_regs = pre_owns;
                    if !else_body.is_empty() {
                        out.push_str(&format!("{pad}}} else {{\n"));
                        self.emit_stmts(out, else_body, indent + 1);
                    }
                    // Retain owners that remained live across both paths (prover guarantees matching fallthrough)
                    if else_body.is_empty() {
                        // If then exited early, outer live_owns stays pre_owns; if both fell through, they match
                    } else {
                        self.live_own_regs.retain(|r| then_owns.contains(r));
                    }
                    out.push_str(&format!("{pad}}}\n"));
                }
                Stmt::Break => {
                    out.push_str(&format!("{pad}break;\n"));
                }
                Stmt::Continue => {
                    out.push_str(&format!("{pad}continue;\n"));
                }
                Stmt::Return(None) => {
                    out.push_str(&format!("{pad}return;\n"));
                }
                Stmt::Return(Some(op)) => {
                    let v = self.fmt_value_op(op, self.ret_type);
                    out.push_str(&format!("{pad}return {v};\n"));
                }
                Stmt::Let { reg, ty, rhs } => {
                    self.reg_types.insert(*reg, ty.clone());
                    self.emit_let(out, indent, *reg, ty, rhs);
                }
            }
        }
    }

    fn emit_let(&mut self, out: &mut String, indent: usize, reg: u32, sys_ty: &SysType, rhs: &Rhs) {
        let pad = "  ".repeat(indent);
        let c_val_ty = c_value_type(sys_ty);

        match rhs {
            Rhs::Const(op) => {
                out.push_str(&format!(
                    "{pad}const {c_val_ty} r{reg} = {};\n",
                    self.fmt_value_op(op, sys_ty)
                ));
                if *sys_ty == SysType::Scalar(ScalarType::Usize) {
                    if let Operand::Reg(sr) = op {
                        if self.add_const_noovf.contains(sr) {
                            self.add_const_noovf.insert(reg);
                            out.push_str(&format!(
                                "{pad}const bool r{reg}_noovf = r{sr}_noovf;\n{pad}(void)r{reg}_noovf;\n"
                            ));
                        }
                    }
                }
                return;
            }
            Rhs::Ok(val_op) => {
                let SysType::Res(ok_ty, err_ty) = *sys_ty else {
                    unreachable!()
                };
                let vs = self.fmt_op(val_op, ok_ty);
                out.push_str(&format!(
                    "{pad}const {c_val_ty} r{reg} = {{ .is_ok = true, .ok = {vs}, .err = {} }};\n",
                    err_ty.zero_c_literal()
                ));
                return;
            }
            Rhs::Err(err_op) => {
                let SysType::Res(ok_ty, err_ty) = *sys_ty else {
                    unreachable!()
                };
                let es = self.fmt_op(err_op, err_ty);
                out.push_str(&format!(
                    "{pad}const {c_val_ty} r{reg} = {{ .is_ok = false, .ok = {}, .err = {es} }};\n",
                    ok_ty.zero_c_literal()
                ));
                return;
            }
            Rhs::IsOk(res_reg) => {
                out.push_str(&format!("{pad}const bool r{reg} = r{res_reg}.is_ok;\n"));
                return;
            }
            Rhs::UnwrapOk(res_reg) => {
                out.push_str(&format!("{pad}const {c_val_ty} r{reg} = r{res_reg}.ok;\n"));
                return;
            }
            Rhs::UnwrapErr(res_reg) => {
                out.push_str(&format!("{pad}const {c_val_ty} r{reg} = r{res_reg}.err;\n"));
                return;
            }
            Rhs::Select(c, t_op, f_op) => {
                let cs = self.fmt_op(c, ScalarType::Bool);
                let ts = self.fmt_value_op(t_op, sys_ty);
                let fs = self.fmt_value_op(f_op, sys_ty);
                out.push_str(&format!(
                    "{pad}#if defined(__clang__)\n\
                     {pad}const {c_val_ty} r{reg} = (__builtin_unpredictable({cs}) ? {ts} : {fs});\n\
                     {pad}#else\n\
                     {pad}const {c_val_ty} r{reg} = ({cs} ? {ts} : {fs});\n\
                     {pad}#endif\n"
                ));
                return;
            }
            Rhs::Call { callee, args } => {
                let (c_args, moved_owns) = self.format_call_args(callee, args);
                if let SysType::Own(elem) = *sys_ty {
                    out.push_str(&format!(
                        "{pad}const {c_val_ty} r{reg}_own = {}_{callee}({});\n\
                         {pad}{} * r{reg}_ptr = r{reg}_own.ptr;\n\
                         {pad}const size_t r{reg}_len = r{reg}_own.len;\n\
                         {pad}(void)r{reg}_len;\n",
                        self.prefix,
                        c_args.join(", "),
                        elem.c_type()
                    ));
                    self.live_own_regs.push(reg);
                } else {
                    out.push_str(&format!(
                        "{pad}const {c_val_ty} r{reg} = {}_{callee}({});\n",
                        self.prefix,
                        c_args.join(", ")
                    ));
                }
                for r in moved_owns {
                    self.live_own_regs.retain(|&x| x != r);
                    if let Some(elem) = self.reg_types.get(&r).and_then(SysType::own_elem) {
                        out.push_str(&format!("{pad}r{r}_ptr = ({} *)0;\n", elem.c_type()));
                    }
                }
                return;
            }
            _ => {}
        }

        let SysType::Scalar(ty) = *sys_ty else {
            unreachable!()
        };
        let c_ty = ty.c_type();

        match rhs {
            Rhs::Const(_)
            | Rhs::Ok(_)
            | Rhs::Err(_)
            | Rhs::IsOk(_)
            | Rhs::UnwrapOk(_)
            | Rhs::UnwrapErr(_)
            | Rhs::Select(_, _, _)
            | Rhs::Call { .. } => unreachable!(),
            Rhs::Len(sreg) => {
                out.push_str(&format!("{pad}const size_t r{reg} = r{sreg}_len;\n"));
            }
            Rhs::MulChecked(a, b) => {
                let as_s = self.fmt_op(a, ScalarType::Usize);
                let bs_s = self.fmt_op(b, ScalarType::Usize);
                out.push_str(&format!(
                    "{pad}size_t r{reg} = 0;\n\
                     {pad}if (__builtin_expect(__builtin_mul_overflow({as_s}, {bs_s}, &r{reg}), 0)) {{ {} }}\n",
                    self.default_return_stmt()
                ));
            }
            Rhs::BinOp(op, a, b) => {
                let la = self.fmt_op(a, ty);
                let rb = self.fmt_op(b, ty);
                let expr = match op {
                    BinAluOp::Add => format!("({la} + {rb})"),
                    BinAluOp::Sub => format!("({la} - {rb})"),
                    BinAluOp::Mul => format!("({la} * {rb})"),
                    BinAluOp::Div => {
                        if ty.is_float() {
                            format!("({la} / {rb})")
                        } else {
                            format!("(({rb}) != 0 ? ({la} / {rb}) : 0)")
                        }
                    }
                    BinAluOp::Rem => {
                        if ty.is_float() {
                            if ty == ScalarType::F32 {
                                format!("fmodf({la}, {rb})")
                            } else {
                                format!("fmod({la}, {rb})")
                            }
                        } else {
                            format!("(({rb}) != 0 ? ({la} % {rb}) : 0)")
                        }
                    }
                    BinAluOp::Min => format!("(({la}) < ({rb}) ? ({la}) : ({rb}))"),
                    BinAluOp::Max => format!("(({la}) > ({rb}) ? ({la}) : ({rb}))"),
                    BinAluOp::And => format!("({la} & {rb})"),
                    BinAluOp::Or => format!("({la} | {rb})"),
                    BinAluOp::Xor => format!("({la} ^ {rb})"),
                    BinAluOp::Shl => format!("({la} << ({rb} & (sizeof({c_ty}) * 8 - 1)))"),
                    BinAluOp::Shr => format!("({la} >> ({rb} & (sizeof({c_ty}) * 8 - 1)))"),
                    BinAluOp::Atan2 => {
                        if ty == ScalarType::F32 {
                            format!("atan2f({la}, {rb})")
                        } else {
                            format!("atan2({la}, {rb})")
                        }
                    }
                };
                out.push_str(&format!("{pad}const {c_ty} r{reg} = {expr};\n"));
                if ty == ScalarType::Usize && *op == BinAluOp::Add {
                    let base_op = match (a, b) {
                        (base, Operand::IntLit(k)) | (Operand::IntLit(k), base) if *k >= 1 => {
                            Some(base)
                        }
                        _ => None,
                    };
                    if let Some(base) = base_op {
                        let base_s = self.fmt_op(base, ScalarType::Usize);
                        let check_expr = match base {
                            Operand::Reg(br) if self.add_const_noovf.contains(br) => {
                                format!("(r{br}_noovf && (r{reg} >= {base_s}))")
                            }
                            _ => format!("(r{reg} >= {base_s})"),
                        };
                        self.add_const_noovf.insert(reg);
                        out.push_str(&format!(
                            "{pad}const bool r{reg}_noovf = {check_expr};\n{pad}(void)r{reg}_noovf;\n"
                        ));
                    }
                }
            }
            Rhs::Fma(a, b, c) => {
                let la = self.fmt_op(a, ty);
                let mb = self.fmt_op(b, ty);
                let rc = self.fmt_op(c, ty);
                // Allow hardware FMA contraction cleanly inside scalar/SIMD loops
                let expr = format!("(({la} * {mb}) + {rc})");
                out.push_str(&format!("{pad}const {c_ty} r{reg} = {expr};\n"));
            }
            Rhs::Clamp(x, lo, hi) => {
                let xs = self.fmt_op(x, ty);
                let los = self.fmt_op(lo, ty);
                let his = self.fmt_op(hi, ty);
                out.push_str(&format!(
                    "{pad}const {c_ty} r{reg} = (({xs}) < ({los}) ? ({los}) : (({xs}) > ({his}) ? ({his}) : ({xs})));\n"
                ));
            }
            Rhs::UnaryOp(uop, a) => {
                let src_ty = if matches!(uop, UnaryAluOp::Popcnt) {
                    self.infer_op_scalar(a)
                } else {
                    ty
                };
                let as_s = self.fmt_op(a, src_ty);
                let expr = match uop {
                    UnaryAluOp::Neg => format!("(-({as_s}))"),
                    UnaryAluOp::Abs => {
                        if ty == ScalarType::F32 {
                            format!("fabsf({as_s})")
                        } else if ty == ScalarType::F64 {
                            format!("fabs({as_s})")
                        } else {
                            format!("(({as_s}) < 0 ? -({as_s}) : ({as_s}))")
                        }
                    }
                    UnaryAluOp::Not => {
                        if ty == ScalarType::Bool {
                            format!("(!({as_s}))")
                        } else {
                            format!("(~({as_s}))")
                        }
                    }
                    UnaryAluOp::Sqrt => {
                        if ty == ScalarType::F32 {
                            format!("sqrtf(({as_s}) > 0.0f ? ({as_s}) : 0.0f)")
                        } else {
                            format!("sqrt(({as_s}) > 0.0 ? ({as_s}) : 0.0)")
                        }
                    }
                    UnaryAluOp::Sin => {
                        if ty == ScalarType::F32 {
                            format!("sinf({as_s})")
                        } else {
                            format!("sin({as_s})")
                        }
                    }
                    UnaryAluOp::Cos => {
                        if ty == ScalarType::F32 {
                            format!("cosf({as_s})")
                        } else {
                            format!("cos({as_s})")
                        }
                    }
                    UnaryAluOp::Tanh => {
                        if ty == ScalarType::F32 {
                            format!("tanhf({as_s})")
                        } else {
                            format!("tanh({as_s})")
                        }
                    }
                    UnaryAluOp::Exp => {
                        if ty == ScalarType::F32 {
                            format!("expf({as_s})")
                        } else {
                            format!("exp({as_s})")
                        }
                    }
                    UnaryAluOp::Floor => {
                        if ty == ScalarType::F32 {
                            format!("floorf({as_s})")
                        } else {
                            format!("floor({as_s})")
                        }
                    }
                    UnaryAluOp::Popcnt => {
                        format!("(({c_ty})__builtin_popcountll((unsigned long long)({as_s})))")
                    }
                };
                out.push_str(&format!("{pad}const {c_ty} r{reg} = {expr};\n"));
            }
            Rhs::Cmp(cmp, a, b) => {
                let common = match (a, b) {
                    (Operand::Reg(ra), _) => self.infer_op_scalar(&Operand::Reg(*ra)),
                    (_, Operand::Reg(rb)) => self.infer_op_scalar(&Operand::Reg(*rb)),
                    (Operand::FloatLit(_), _) | (_, Operand::FloatLit(_)) => ScalarType::F64,
                    (Operand::BoolLit(_), _) | (_, Operand::BoolLit(_)) => ScalarType::Bool,
                    _ => ScalarType::I64,
                };
                let la = self.fmt_op(a, common);
                let rb = self.fmt_op(b, common);
                let op_s = match cmp {
                    CmpOp::Eq => "==",
                    CmpOp::Ne => "!=",
                    CmpOp::Lt => "<",
                    CmpOp::Le => "<=",
                    CmpOp::Gt => ">",
                    CmpOp::Ge => ">=",
                };
                let a_ovf = match a {
                    Operand::Reg(r)
                        if common == ScalarType::Usize && self.add_const_noovf.contains(r) =>
                    {
                        Some(*r)
                    }
                    _ => None,
                };
                let b_ovf = match b {
                    Operand::Reg(r)
                        if common == ScalarType::Usize && self.add_const_noovf.contains(r) =>
                    {
                        Some(*r)
                    }
                    _ => None,
                };
                let expr = match (a_ovf, b_ovf, cmp) {
                    (Some(r), None, CmpOp::Lt | CmpOp::Le) => {
                        format!("(r{r}_noovf && ({la} {op_s} {rb}))")
                    }
                    (Some(r), None, CmpOp::Gt | CmpOp::Ge) => {
                        format!("((!r{r}_noovf) || ({la} {op_s} {rb}))")
                    }
                    (None, Some(r), CmpOp::Gt | CmpOp::Ge) => {
                        format!("(r{r}_noovf && ({la} {op_s} {rb}))")
                    }
                    (None, Some(r), CmpOp::Lt | CmpOp::Le) => {
                        format!("((!r{r}_noovf) || ({la} {op_s} {rb}))")
                    }
                    _ => format!("({la} {op_s} {rb})"),
                };
                out.push_str(&format!("{pad}const bool r{reg} = {expr};\n"));
            }
            Rhs::Cast(target, src) => {
                let src_ty = self.infer_op_scalar(src);
                let ss = self.fmt_op(src, src_ty);
                out.push_str(&format!(
                    "{pad}const {} r{reg} = (({}){ss});\n",
                    target.c_type(),
                    target.c_type()
                ));
            }
            Rhs::Load { slice_reg, index } => {
                let idx_s = self.fmt_op(index, ScalarType::Usize);
                // ZERO bounds check: statically proven in-bounds by `prover.rs`!
                out.push_str(&format!(
                    "{pad}const {c_ty} r{reg} = r{slice_reg}_ptr[{idx_s}];\n"
                ));
            }
            Rhs::Q8Load { cell_id, row, col } => {
                let cell = self.cells.iter().find(|c| c.id == *cell_id).unwrap();
                let rs = self.fmt_op(row, ScalarType::Usize);
                let cs = self.fmt_op(col, ScalarType::Usize);
                out.push_str(&format!(
                    "{pad}const float r{reg} = (((float)noesis_cell_{cell_id}[({rs}) * {}ULL + ({cs})]) + noesis_cell_{cell_id}_bias) * noesis_cell_{cell_id}_scale;\n",
                    cell.cols
                ));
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
                self.tmp_counter += 1;
                let id_tag = format!("{reg}_{}", self.tmp_counter);
                let acc_var = format!("acc_{id_tag}");
                let init_s = self.fmt_op(init, *acc_type);
                let cnt_s = self.fmt_op(count, ScalarType::Usize);
                self.reg_types
                    .insert(*idx_reg, SysType::Scalar(ScalarType::Usize));

                out.push_str(&format!("{pad}{c_ty} {acc_var} = {init_s};\n"));

                let narrow_plan = if *kind == ReduceKind::Add
                    && matches!(
                        acc_type,
                        ScalarType::U32 | ScalarType::U64 | ScalarType::Usize | ScalarType::I64
                    ) {
                    infer_reduce_yield_upper_bound(body, yield_op, &self.reg_types).and_then(
                        |max_y| {
                            if max_y == 0 {
                                None
                            } else if max_y <= 1 {
                                Some(("uint8_t", 64usize, 252usize))
                            } else if max_y <= 255 {
                                Some(("uint16_t", 32usize, (65535 / max_y) as usize))
                            } else {
                                None
                            }
                        },
                    )
                } else {
                    None
                };

                if let Some((lane_ty, lanes, max_blocks)) = narrow_plan {
                    out.push_str(&format!("{pad}{{\n"));
                    out.push_str(&format!("{pad}  size_t base_{id_tag} = 0;\n"));
                    out.push_str(&format!("{pad}  const size_t total_{id_tag} = {cnt_s};\n"));
                    out.push_str(&format!(
                        "{pad}  while (base_{id_tag} + {lanes}ULL <= total_{id_tag}) {{\n"
                    ));
                    out.push_str(&format!(
                        "{pad}    {lane_ty} __attribute__((aligned(64))) lanes_{id_tag}[{lanes}] = {{0}};\n"
                    ));
                    out.push_str(&format!(
                        "{pad}    size_t steps_{id_tag} = (total_{id_tag} - base_{id_tag}) / {lanes}ULL;\n"
                    ));
                    out.push_str(&format!(
                        "{pad}    if (steps_{id_tag} > {max_blocks}ULL) {{ steps_{id_tag} = {max_blocks}ULL; }}\n"
                    ));
                    out.push_str(&format!(
                        "{pad}    for (size_t blk_{id_tag} = 0; blk_{id_tag} < steps_{id_tag}; ++blk_{id_tag}) {{\n"
                    ));
                    out.push_str(&format!(
                        "{pad}      #if defined(__clang__)\n\
                         {pad}      #pragma clang loop vectorize(enable)\n\
                         {pad}      #endif\n\
                         {pad}      for (size_t lane_{id_tag} = 0; lane_{id_tag} < {lanes}ULL; ++lane_{id_tag}) {{\n\
                         {pad}        const size_t r{idx_reg} = base_{id_tag} + lane_{id_tag};\n"
                    ));
                    self.emit_stmts(out, body, indent + 4);
                    let y_str = self.fmt_op(yield_op, *acc_type);
                    out.push_str(&format!(
                        "{pad}        lanes_{id_tag}[lane_{id_tag}] += ({lane_ty})({y_str});\n\
                         {pad}      }}\n\
                         {pad}      base_{id_tag} += {lanes}ULL;\n\
                         {pad}    }}\n"
                    ));
                    out.push_str(&format!(
                        "{pad}    for (size_t lane_{id_tag} = 0; lane_{id_tag} < {lanes}ULL; ++lane_{id_tag}) {{\n\
                         {pad}      {acc_var} += ({c_ty})lanes_{id_tag}[lane_{id_tag}];\n\
                         {pad}    }}\n\
                         {pad}  }}\n"
                    ));
                    out.push_str(&format!(
                        "{pad}  for (size_t r{idx_reg} = base_{id_tag}; r{idx_reg} < total_{id_tag}; ++r{idx_reg}) {{\n"
                    ));
                    self.emit_stmts(out, body, indent + 2);
                    let y_tail = self.fmt_op(yield_op, *acc_type);
                    out.push_str(&format!(
                        "{pad}    {acc_var} += {y_tail};\n\
                         {pad}  }}\n\
                         {pad}}}\n"
                    ));
                } else {
                    out.push_str(&format!("{pad}{{\n"));
                    if acc_type.is_float() {
                        // Explicitly scoped associative SIMD floating-point semantics:
                        // Unlocks 16-wide AVX-512 / 4-wide NEON horizontal FMA vectorization!
                        out.push_str(&format!(
                            "{pad}  #if defined(__clang__)\n\
                             {pad}  #pragma clang fp reassociate(on) contract(fast)\n\
                             {pad}  #pragma clang loop vectorize(enable) interleave_count(4)\n\
                             {pad}  #endif\n"
                        ));
                    } else {
                        out.push_str(&format!(
                            "{pad}  #if defined(__clang__)\n\
                             {pad}  #pragma clang loop vectorize(enable) interleave_count(4)\n\
                             {pad}  #endif\n"
                        ));
                    }
                    out.push_str(&format!(
                        "{pad}  for (size_t r{idx_reg} = 0; r{idx_reg} < {cnt_s}; ++r{idx_reg}) {{\n"
                    ));
                    self.emit_stmts(out, body, indent + 2);
                    let y_str = self.fmt_op(yield_op, *acc_type);
                    let update = match kind {
                        ReduceKind::Add => format!("{acc_var} += {y_str};"),
                        ReduceKind::Xor => format!("{acc_var} ^= {y_str};"),
                        ReduceKind::Max => {
                            format!("{acc_var} = ({y_str} > {acc_var} ? {y_str} : {acc_var});")
                        }
                        ReduceKind::Min => {
                            format!("{acc_var} = ({y_str} < {acc_var} ? {y_str} : {acc_var});")
                        }
                    };
                    out.push_str(&format!("{pad}    {update}\n"));
                    out.push_str(&format!("{pad}  }}\n"));
                    out.push_str(&format!("{pad}}}\n"));
                }
                out.push_str(&format!("{pad}const {c_ty} r{reg} = {acc_var};\n"));
            }
        }
    }
}

/// Static value-range analyzer inferring a sound non-negative integer upper bound `[0, M]`
/// for the yielded operand of an associative `reduce_add` block.
fn infer_reduce_yield_upper_bound(
    body: &[Stmt],
    yield_op: &Operand,
    outer_types: &HashMap<u32, SysType>,
) -> Option<u64> {
    let mut bounds: HashMap<u32, u64> = HashMap::new();
    let mut types = outer_types.clone();

    for (&r, ty) in outer_types {
        match ty {
            SysType::Scalar(ScalarType::Bool) => {
                bounds.insert(r, 1);
            }
            SysType::Scalar(ScalarType::U8) => {
                bounds.insert(r, 255);
            }
            SysType::Scalar(ScalarType::U16) => {
                bounds.insert(r, 65535);
            }
            _ => {}
        }
    }

    let op_bound = |op: &Operand, map: &HashMap<u32, u64>| -> Option<u64> {
        match op {
            Operand::BoolLit(b) => Some(u64::from(*b)),
            Operand::IntLit(v) if *v >= 0 && *v <= i128::from(u64::MAX) => Some(*v as u64),
            Operand::Reg(r) => map.get(r).copied(),
            _ => None,
        }
    };

    for stmt in body {
        let Stmt::Let { reg, ty, rhs } = stmt else {
            return None;
        };
        let SysType::Scalar(scalar_ty) = *ty else {
            return None;
        };
        types.insert(*reg, SysType::Scalar(scalar_ty));

        let inferred = match scalar_ty {
            ScalarType::Bool => Some(1),
            ScalarType::U8 => Some(255),
            ScalarType::U16 => Some(65535),
            _ => match rhs {
                Rhs::Const(o) => op_bound(o, &bounds),
                Rhs::Cast(target, src) if target.is_integer() => match src {
                    Operand::Reg(sr) => match types.get(sr) {
                        Some(SysType::Scalar(ScalarType::Bool)) => Some(1),
                        Some(SysType::Scalar(ScalarType::U8)) => Some(255),
                        Some(SysType::Scalar(ScalarType::U16)) => Some(65535),
                        _ => op_bound(src, &bounds),
                    },
                    _ => op_bound(src, &bounds),
                },
                Rhs::Select(_, a, b) => Some(op_bound(a, &bounds)?.max(op_bound(b, &bounds)?)),
                Rhs::UnaryOp(UnaryAluOp::Popcnt, _) => Some(64),
                Rhs::BinOp(BinAluOp::And, a, b) => {
                    match (op_bound(a, &bounds), op_bound(b, &bounds)) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (None, None) => None,
                    }
                }
                Rhs::BinOp(BinAluOp::Min, a, b) => {
                    Some(op_bound(a, &bounds)?.min(op_bound(b, &bounds)?))
                }
                Rhs::BinOp(BinAluOp::Max, a, b) => {
                    Some(op_bound(a, &bounds)?.max(op_bound(b, &bounds)?))
                }
                Rhs::BinOp(BinAluOp::Add, a, b) => {
                    op_bound(a, &bounds)?.checked_add(op_bound(b, &bounds)?)
                }
                Rhs::BinOp(BinAluOp::Mul, a, b) => {
                    op_bound(a, &bounds)?.checked_mul(op_bound(b, &bounds)?)
                }
                Rhs::BinOp(BinAluOp::Rem, _, b) => {
                    let m = op_bound(b, &bounds)?;
                    if m > 0 {
                        Some(m - 1)
                    } else {
                        Some(0)
                    }
                }
                Rhs::Load { .. } => match scalar_ty {
                    ScalarType::U8 => Some(255),
                    ScalarType::U16 => Some(65535),
                    ScalarType::Bool => Some(1),
                    _ => None,
                },
                _ => None,
            },
        };
        if let Some(b) = inferred {
            bounds.insert(*reg, b);
        }
    }

    op_bound(yield_op, &bounds)
}

fn emit_c_header(module: &SysModule, prefix: &str) -> String {
    let schemas = build_schema_map(module);
    let mut res_types = Vec::new();
    let mut own_types = Vec::new();
    for f in &module.functions {
        collect_res_from_sig(f, &mut res_types);
        collect_own_from_sig(f, &mut own_types);
    }

    let mut out = String::new();
    out.push_str("/* AUTO-GENERATED C/C++ HEADER FOR NOESIS !N2 CAPSULE */\n");
    out.push_str(
        "#pragma once\n#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n\n",
    );
    out.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");
    emit_c_res_typedefs(&mut out, &res_types);
    emit_c_own_typedefs(&mut out, &own_types);
    for f in &module.functions {
        out.push_str(&format!(
            "{};\n",
            c_fn_prototype(f, &schemas, prefix, false)
        ));
    }
    out.push_str("\n#ifdef __cplusplus\n}\n#endif\n");
    out
}

fn emit_rust_ffi_wrapper(module: &SysModule, prefix: &str) -> String {
    let schemas = build_schema_map(module);
    let mut res_types = Vec::new();
    let mut own_types = Vec::new();
    for f in &module.functions {
        collect_res_from_sig(f, &mut res_types);
        collect_own_from_sig(f, &mut own_types);
    }

    let mut out = String::new();
    out.push_str("// AUTO-GENERATED SAFE RUST FFI BINDINGS FOR NOESIS !N2 CAPSULE\n");
    out.push_str("// Memory & bounds safety statically proven by `noesis::sys::prover`.\n\n");

    for &(ok, err) in &res_types {
        let cname = res_c_type_name(ok, err);
        out.push_str(&format!(
            "#[repr(C)]\n#[allow(non_camel_case_types)]\n#[derive(Debug, Clone, Copy)]\nstruct {cname} {{\n    is_ok: bool,\n    ok: {},\n    err: {},\n}}\n\n",
            ok.rust_type(),
            err.rust_type()
        ));
    }

    for &elem in &own_types {
        let cname = own_c_type_name(elem);
        out.push_str(&format!(
            "#[repr(C)]\n#[allow(non_camel_case_types)]\n#[derive(Debug)]\npub struct {cname} {{\n    pub ptr: *mut {},\n    pub len: usize,\n}}\n\n",
            elem.rust_type()
        ));
    }

    out.push_str("unsafe extern \"C\" {\n");
    for f in &module.functions {
        let mut raw_params = Vec::new();
        for p in &f.params {
            match &p.ty {
                SysType::Scalar(s) => raw_params.push(format!("r{}: {}", p.reg, s.rust_type())),
                SysType::Res(ok, err) => {
                    raw_params.push(format!("r{}: {}", p.reg, res_c_type_name(*ok, *err)));
                }
                SysType::Own(elem) => {
                    raw_params.push(format!("r{}: {}", p.reg, own_c_type_name(*elem)));
                }
                SysType::RoSlice(s) => {
                    raw_params.push(format!(
                        "r{}_ptr: *const {}, r{}_len: usize",
                        p.reg,
                        s.rust_type(),
                        p.reg
                    ));
                }
                SysType::MutSlice(s) => {
                    raw_params.push(format!(
                        "r{}_ptr: *mut {}, r{}_len: usize",
                        p.reg,
                        s.rust_type(),
                        p.reg
                    ));
                }
                SysType::SoaRo(sname) => {
                    let schema = schemas[sname.as_str()];
                    for fld in &schema.fields {
                        raw_params.push(format!(
                            "r{}_{}_ptr: *const {}",
                            p.reg,
                            fld.name,
                            fld.ty.rust_type()
                        ));
                    }
                    raw_params.push(format!("r{}_len: usize", p.reg));
                }
                SysType::SoaMut(sname) => {
                    let schema = schemas[sname.as_str()];
                    for fld in &schema.fields {
                        raw_params.push(format!(
                            "r{}_{}_ptr: *mut {}",
                            p.reg,
                            fld.name,
                            fld.ty.rust_type()
                        ));
                    }
                    raw_params.push(format!("r{}_len: usize", p.reg));
                }
                SysType::Arena => {
                    raw_params.push(format!("r{}_ptr: *mut u8, r{}_len: usize", p.reg, p.reg));
                }
                SysType::Void => {}
            }
        }
        let ret_sig = match &f.ret_type {
            SysType::Void => String::new(),
            SysType::Scalar(s) => format!(" -> {}", s.rust_type()),
            SysType::Res(ok, err) => format!(" -> {}", res_c_type_name(*ok, *err)),
            SysType::Own(elem) => format!(" -> {}", own_c_type_name(*elem)),
            _ => String::new(),
        };
        out.push_str(&format!(
            "    fn {prefix}_{}({}){ret_sig};\n",
            f.name,
            raw_params.join(", ")
        ));
    }
    out.push_str("}\n\n");

    for f in &module.functions {
        let mut safe_params = Vec::new();
        let mut prelude = Vec::new();
        let mut call_args = Vec::new();
        for p in &f.params {
            match &p.ty {
                SysType::Scalar(s) => {
                    safe_params.push(format!("r{}: {}", p.reg, s.rust_type()));
                    call_args.push(format!("r{}", p.reg));
                }
                SysType::Res(ok, err) => {
                    let cname = res_c_type_name(*ok, *err);
                    safe_params.push(format!(
                        "r{}: Result<{}, {}>",
                        p.reg,
                        ok.rust_type(),
                        err.rust_type()
                    ));
                    prelude.push(format!(
                        "    let r{}_raw = match r{} {{\n        Ok(v) => {cname} {{ is_ok: true, ok: v, err: {} }},\n        Err(e) => {cname} {{ is_ok: false, ok: {}, err: e }},\n    }};",
                        p.reg,
                        p.reg,
                        err.zero_rust_literal(),
                        ok.zero_rust_literal()
                    ));
                    call_args.push(format!("r{}_raw", p.reg));
                }
                SysType::Own(elem) => {
                    safe_params.push(format!("r{}: {}", p.reg, own_c_type_name(*elem)));
                    call_args.push(format!("r{}", p.reg));
                }
                SysType::RoSlice(s) => {
                    safe_params.push(format!("r{}: &[{}]", p.reg, s.rust_type()));
                    call_args.push(format!("r{}.as_ptr(), r{}.len()", p.reg, p.reg));
                }
                SysType::MutSlice(s) => {
                    safe_params.push(format!("r{}: &mut [{}]", p.reg, s.rust_type()));
                    call_args.push(format!("r{}.as_mut_ptr(), r{}.len()", p.reg, p.reg));
                }
                SysType::SoaRo(sname) => {
                    let schema = schemas[sname.as_str()];
                    let first_fld = &schema.fields[0];
                    prelude.push(format!(
                        "    let r{}_len = r{}_{}.len();",
                        p.reg, p.reg, first_fld.name
                    ));
                    for (idx, fld) in schema.fields.iter().enumerate() {
                        safe_params.push(format!(
                            "r{}_{}: &[{}]",
                            p.reg,
                            fld.name,
                            fld.ty.rust_type()
                        ));
                        if idx > 0 {
                            prelude.push(format!(
                                "    assert_eq!(r{}_{}.len(), r{}_len, \"soa column length mismatch for `{sname}.{}`\");",
                                p.reg, fld.name, p.reg, fld.name
                            ));
                        }
                        call_args.push(format!("r{}_{}.as_ptr()", p.reg, fld.name));
                    }
                    call_args.push(format!("r{}_len", p.reg));
                }
                SysType::SoaMut(sname) => {
                    let schema = schemas[sname.as_str()];
                    let first_fld = &schema.fields[0];
                    prelude.push(format!(
                        "    let r{}_len = r{}_{}.len();",
                        p.reg, p.reg, first_fld.name
                    ));
                    for (idx, fld) in schema.fields.iter().enumerate() {
                        safe_params.push(format!(
                            "r{}_{}: &mut [{}]",
                            p.reg,
                            fld.name,
                            fld.ty.rust_type()
                        ));
                        if idx > 0 {
                            prelude.push(format!(
                                "    assert_eq!(r{}_{}.len(), r{}_len, \"soa column length mismatch for `{sname}.{}`\");",
                                p.reg, fld.name, p.reg, fld.name
                            ));
                        }
                        call_args.push(format!("r{}_{}.as_mut_ptr()", p.reg, fld.name));
                    }
                    call_args.push(format!("r{}_len", p.reg));
                }
                SysType::Arena => {
                    safe_params.push(format!("r{}: &mut [u8]", p.reg));
                    call_args.push(format!("r{}.as_mut_ptr(), r{}.len()", p.reg, p.reg));
                }
                SysType::Void => {}
            }
        }
        let ret_sig = match &f.ret_type {
            SysType::Void => String::new(),
            SysType::Scalar(s) => format!(" -> {}", s.rust_type()),
            SysType::Res(ok, err) => format!(" -> Result<{}, {}>", ok.rust_type(), err.rust_type()),
            SysType::Own(elem) => format!(" -> {}", own_c_type_name(*elem)),
            _ => String::new(),
        };
        let prelude_block = if prelude.is_empty() {
            String::new()
        } else {
            format!("{}\n", prelude.join("\n"))
        };
        let call_expr = format!("{prefix}_{}({})", f.name, call_args.join(", "));
        if matches!(f.ret_type, SysType::Res(_, _)) {
            out.push_str(&format!(
                "#[inline]\npub fn {}({}){ret_sig} {{\n{prelude_block}    // SAFETY: All slice bounds & linear alias invariants are proven by Noesis compiler.\n    let raw = unsafe {{ {call_expr} }};\n    if raw.is_ok {{ Ok(raw.ok) }} else {{ Err(raw.err) }}\n}}\n\n",
                f.name,
                safe_params.join(", ")
            ));
        } else {
            out.push_str(&format!(
                "#[inline]\npub fn {}({}){ret_sig} {{\n{prelude_block}    // SAFETY: All slice bounds & linear alias invariants are proven by Noesis compiler.\n    unsafe {{ {call_expr} }}\n}}\n\n",
                f.name,
                safe_params.join(", ")
            ));
        }
    }

    out
}
