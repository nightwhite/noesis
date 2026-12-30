use std::env;
use std::fs;
use std::path::Path;
use std::process;

use noesis::jit::{JitArg, JitModule};
use noesis::nir::NirType;
use noesis::sys::ast::ScalarType;
use noesis::sys::{
    check_source_report, compile_shared_lib, emit_llm_prompt_card, emit_n2_gbnf,
    emit_native_sources, escape_json_str, parse_sys_noe, render_sys_lens_report, verify_sys_module,
    CheckReport, Diagnostic,
};
use noesis::{
    decode_binary, decode_noeb_v2, emit_noe, encode_binary, encode_noeb_v2, is_sys_dialect,
    load_module_bytes, load_nir_bytes, lower_n1_module, lower_n2_module, lower_source_to_nir,
    parse_noe, render_lens_report, render_nir_lens_report, NirInterp, NoesisVm, Value,
    NOEB_V2_MAGIC,
};

enum CliError {
    Message(String),
    SilentExit(i32),
}

impl From<String> for CliError {
    fn from(msg: String) -> Self {
        Self::Message(msg)
    }
}

fn print_usage() {
    eprintln!(
        "Noesis (Νόησις) v0.3.0 — Post-Human General Systems Compiler & Runtime\n\
         \n\
         USAGE:\n\
         \x20 noesis check  <module.noe|module.noeb> [--diag human|json]  Verify types, bounds proofs, or .noeb v2 integrity\n\
         \x20 noesis nir    <module.noe|module.noeb> [--hash]             Inspect canonical unified NIR CFG/SSA or BLAKE3 hash\n\
         \x20 noesis mask   [--format gbnf|prompt]                        Emit !N2 GBNF decoding grammar or LLM spec card\n\
         \x20 noesis build  <module.noe> -o <libout.so>                   Compile !N2 systems module to native AVX-512/NEON code\n\
         \x20               [--prefix noesis] [--emit-c f.c] [--emit-h f.h] [--emit-rs f_ffi.rs]\n\
         \x20 noesis lens   <module.noe|module.noeb>                      Project formal safety, bounds & math audit certificate\n\
         \x20 noesis run    <capsule.noe|capsule.noeb> [--input f0,f1,...] [--trace] [--fuel N]\n\
         \x20 noesis run    --jit <module.noe|module.noeb> [--fn <name>] [--args a,b,...]\n\
         \x20 noesis pack   <input.noe> -o <output.noeb> [--v2|--v1]\n\
         \x20 noesis unpack <input.noeb> [-o <output.noe>]\n"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    if let Err(err) = dispatch(&args) {
        match err {
            CliError::Message(msg) => {
                eprintln!("error: {msg}");
                process::exit(1);
            }
            CliError::SilentExit(code) => process::exit(code),
        }
    }
}

fn dispatch(args: &[String]) -> Result<(), CliError> {
    match args[0].as_str() {
        "check" => cmd_check(&args[1..]),
        "nir" => cmd_nir(&args[1..]).map_err(CliError::from),
        "mask" => cmd_mask(&args[1..]).map_err(CliError::from),
        "build" => cmd_build(&args[1..]).map_err(CliError::from),
        "lens" => cmd_lens(&args[1..]).map_err(CliError::from),
        "run" => cmd_run(&args[1..]).map_err(CliError::from),
        "pack" => cmd_pack(&args[1..]).map_err(CliError::from),
        "unpack" => cmd_unpack(&args[1..]).map_err(CliError::from),
        other => Err(CliError::Message(format!(
            "unknown subcommand `{other}` (try `noesis --help`)"
        ))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiagFormat {
    Human,
    Json,
}

fn parse_diag_format(val: &str) -> Result<DiagFormat, String> {
    match val {
        "human" => Ok(DiagFormat::Human),
        "json" => Ok(DiagFormat::Json),
        other => Err(format!(
            "invalid --diag format `{other}` (expected `human` or `json`)"
        )),
    }
}

fn cmd_check(args: &[String]) -> Result<(), CliError> {
    if args.is_empty() {
        return Err(CliError::Message(
            "usage: noesis check <module.noe|module.noeb> [--diag human|json]".to_string(),
        ));
    }

    let mut path: Option<&str> = None;
    let mut diag = DiagFormat::Human;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--diag" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    "missing value after --diag (expected `human` or `json`)".to_string()
                })?;
                diag = parse_diag_format(val)?;
            }
            arg if arg.starts_with("--diag=") => {
                let val = &arg["--diag=".len()..];
                diag = parse_diag_format(val)?;
            }
            flag if flag.starts_with('-') => {
                return Err(CliError::Message(format!("unrecognized flag `{flag}`")));
            }
            pos => {
                if path.is_some() {
                    return Err(CliError::Message(format!("unexpected argument `{pos}`")));
                }
                path = Some(pos);
            }
        }
        i += 1;
    }

    let path = path.ok_or_else(|| {
        CliError::Message(
            "usage: noesis check <module.noe|module.noeb> [--diag human|json]".to_string(),
        )
    })?;

    if diag == DiagFormat::Json {
        match fs::read(path) {
            Ok(raw) if raw.starts_with(NOEB_V2_MAGIC) => match decode_noeb_v2(&raw) {
                Ok(nir) => {
                    println!(
                        "{{\"ok\":true,\"dialect\":\"{}\",\"path\":\"{}\",\"functions_verified\":{},\"blocks\":{},\"insts\":{},\"blake3\":\"{}\",\"diagnostics\":[]}}",
                        nir.dialect.name(),
                        escape_json_str(path),
                        nir.functions.len(),
                        nir.total_blocks(),
                        nir.total_insts(),
                        nir.structural_hash_hex()
                    );
                    return Ok(());
                }
                Err(e) => {
                    println!(
                        "{{\"ok\":false,\"dialect\":\"nir-v2\",\"path\":\"{}\",\"diagnostics\":[{{\"code\":\"E4001\",\"phase\":\"decode\",\"message\":\"{}\"}}]}}",
                        escape_json_str(path),
                        escape_json_str(&e.to_string())
                    );
                    return Err(CliError::SilentExit(1));
                }
            },
            Ok(raw) => {
                let report = match String::from_utf8(raw) {
                    Ok(src) => check_source_report(path, &src),
                    Err(utf8_err) => CheckReport::err(
                        "unknown",
                        path,
                        Diagnostic::from_io_error(
                            path,
                            &std::io::Error::new(std::io::ErrorKind::InvalidData, utf8_err),
                        ),
                    ),
                };
                println!("{}", report.to_json());
                if report.ok {
                    return Ok(());
                }
                return Err(CliError::SilentExit(1));
            }
            Err(io_err) => {
                let report =
                    CheckReport::err("unknown", path, Diagnostic::from_io_error(path, &io_err));
                println!("{}", report.to_json());
                return Err(CliError::SilentExit(1));
            }
        }
    }

    let raw = fs::read(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    if raw.starts_with(NOEB_V2_MAGIC) {
        let nir = decode_noeb_v2(&raw).map_err(|e| e.to_string())?;
        println!(
            "OK (`.noeb` v2 NIR capsule `{path}`): dialect={}, functions={}, blocks={}, insts={}, blake3={}",
            nir.dialect.name(),
            nir.functions.len(),
            nir.total_blocks(),
            nir.total_insts(),
            nir.structural_hash_hex()
        );
        return Ok(());
    }
    if raw.starts_with(b"NOE\x01") {
        let m = decode_binary(&raw).map_err(|e| e.to_string())?;
        println!(
            "OK (`!N1` reflex capsule `{path}`): arity={}, static_fuel_bound={}, topology=0x{:016x}",
            m.in_arity,
            m.static_fuel_bound(),
            m.topology_digest()
        );
        return Ok(());
    }

    let src = String::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in `{path}`: {e}"))?;
    if is_sys_dialect(&src) {
        let sys_mod = parse_sys_noe(&src).map_err(|e| e.to_string())?;
        let cert = verify_sys_module(&sys_mod).map_err(|e| e.to_string())?;
        println!(
            "OK (`!N2` systems module `{path}`): {} function(s) verified, {} bounds check(s) statically eliminated, 0 `unsafe`.",
            cert.functions.len(),
            cert.total_eliminated_bounds_checks()
        );
    } else {
        let m = parse_noe(&src).map_err(|e| e.to_string())?;
        println!(
            "OK (`!N1` reflex capsule `{path}`): arity={}, static_fuel_bound={}, topology=0x{:016x}",
            m.in_arity,
            m.static_fuel_bound(),
            m.topology_digest()
        );
    }
    Ok(())
}

fn cmd_nir(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: noesis nir <module.noe|module.noeb> [--hash]".to_string());
    }
    let mut path: Option<&str> = None;
    let mut hash_only = false;
    for arg in args {
        match arg.as_str() {
            "--hash" => hash_only = true,
            flag if flag.starts_with('-') => {
                return Err(format!("unrecognized flag `{flag}`"));
            }
            pos => {
                if path.is_some() {
                    return Err(format!("unexpected argument `{pos}`"));
                }
                path = Some(pos);
            }
        }
    }
    let path =
        path.ok_or_else(|| "usage: noesis nir <module.noe|module.noeb> [--hash]".to_string())?;
    let raw = fs::read(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let nir = load_nir_bytes(&raw)?;
    if hash_only {
        println!("{}", nir.structural_hash_hex());
    } else {
        print!("{}", nir.format_text());
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskFormat {
    Gbnf,
    Prompt,
}

fn parse_mask_format(val: &str) -> Result<MaskFormat, String> {
    match val {
        "gbnf" => Ok(MaskFormat::Gbnf),
        "prompt" => Ok(MaskFormat::Prompt),
        other => Err(format!(
            "invalid --format `{other}` (expected `gbnf` or `prompt`)"
        )),
    }
}

fn cmd_mask(args: &[String]) -> Result<(), String> {
    let mut format = MaskFormat::Gbnf;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--format" | "-f" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    "missing value after --format (expected `gbnf` or `prompt`)".to_string()
                })?;
                format = parse_mask_format(val)?;
            }
            arg if arg.starts_with("--format=") => {
                let val = &arg["--format=".len()..];
                format = parse_mask_format(val)?;
            }
            other => {
                return Err(format!(
                    "unrecognized argument `{other}` (usage: noesis mask [--format gbnf|prompt])"
                ));
            }
        }
        i += 1;
    }

    match format {
        MaskFormat::Gbnf => print!("{}", emit_n2_gbnf()),
        MaskFormat::Prompt => print!("{}", emit_llm_prompt_card()),
    }
    Ok(())
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: noesis build <module.noe> -o <libout.so> [--prefix p] [--emit-c f.c] [--emit-h f.h] [--emit-rs f.rs]"
                .to_string(),
        );
    }
    let in_path = &args[0];
    let mut out_so: Option<&str> = None;
    let mut prefix = "noesis";
    let mut emit_c: Option<&str> = None;
    let mut emit_h: Option<&str> = None;
    let mut emit_rs: Option<&str> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                out_so = Some(args.get(i).ok_or("missing path after -o")?);
            }
            "--prefix" => {
                i += 1;
                prefix = args.get(i).ok_or("missing identifier after --prefix")?;
            }
            "--emit-c" => {
                i += 1;
                emit_c = Some(args.get(i).ok_or("missing path after --emit-c")?);
            }
            "--emit-h" => {
                i += 1;
                emit_h = Some(args.get(i).ok_or("missing path after --emit-h")?);
            }
            "--emit-rs" => {
                i += 1;
                emit_rs = Some(args.get(i).ok_or("missing path after --emit-rs")?);
            }
            other => return Err(format!("unrecognized flag `{other}`")),
        }
        i += 1;
    }

    let src =
        fs::read_to_string(in_path).map_err(|e| format!("failed to read `{in_path}`: {e}"))?;
    if !is_sys_dialect(&src) {
        return Err(format!(
            "`{in_path}` is an `!N1` capsule (use `noesis pack` for `!N1`, or `!N2` header for native AOT compilation)"
        ));
    }
    let sys_mod = parse_sys_noe(&src).map_err(|e| e.to_string())?;

    let artifacts = if let Some(so_path) = out_so {
        compile_shared_lib(&sys_mod, prefix, Path::new(so_path))?
    } else {
        emit_native_sources(&sys_mod, prefix)?
    };

    if let Some(c_path) = emit_c {
        fs::write(c_path, &artifacts.c_source)
            .map_err(|e| format!("failed to write `{c_path}`: {e}"))?;
    }
    if let Some(h_path) = emit_h {
        fs::write(h_path, &artifacts.c_header)
            .map_err(|e| format!("failed to write `{h_path}`: {e}"))?;
    }
    if let Some(rs_path) = emit_rs {
        fs::write(rs_path, &artifacts.rust_ffi)
            .map_err(|e| format!("failed to write `{rs_path}`: {e}"))?;
    }

    if let Some(so_path) = out_so {
        let size = fs::metadata(so_path).map(|m| m.len()).unwrap_or(0);
        println!(
            "compiled `{in_path}` -> `{so_path}` ({size} B native machine code, {} bounds checks statically eliminated)",
            artifacts.eliminated_bounds_checks
        );
    } else {
        println!(
            "verified & emitted native bindings for `{in_path}` ({} bounds checks statically eliminated)",
            artifacts.eliminated_bounds_checks
        );
    }
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <module.noe|module.noeb> path".to_string());
    }
    let mut path: Option<&str> = None;
    let mut use_jit = false;
    let mut fn_name: Option<String> = None;
    let mut raw_jit_args: Vec<String> = Vec::new();
    let mut raw_inputs: Vec<String> = Vec::new();
    let mut emit_trace = false;
    let mut fuel_limit: u64 = 1_000_000;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--jit" => {
                use_jit = true;
            }
            "--fn" => {
                i += 1;
                let name = args
                    .get(i)
                    .ok_or_else(|| "missing function name after --fn".to_string())?;
                fn_name = Some(name.clone());
            }
            arg if arg.starts_with("--fn=") => {
                fn_name = Some(arg["--fn=".len()..].to_string());
            }
            "--args" => {
                i += 1;
                let csv = args
                    .get(i)
                    .ok_or_else(|| "missing value after --args".to_string())?;
                raw_jit_args.extend(split_cli_csv_args(csv));
            }
            arg if arg.starts_with("--args=") => {
                raw_jit_args.extend(split_cli_csv_args(&arg["--args=".len()..]));
            }
            "--input" | "-i" => {
                i += 1;
                let csv = args
                    .get(i)
                    .ok_or_else(|| "missing value after --input".to_string())?;
                raw_inputs.push(csv.clone());
            }
            "--trace" => {
                emit_trace = true;
            }
            "--fuel" => {
                i += 1;
                let f = args
                    .get(i)
                    .ok_or_else(|| "missing value after --fuel".to_string())?;
                fuel_limit = f.parse().map_err(|_| format!("invalid fuel limit `{f}`"))?;
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unrecognized flag `{flag}`"));
            }
            pos => {
                if path.is_some() {
                    return Err(format!("unexpected argument `{pos}`"));
                }
                path = Some(pos);
            }
        }
        i += 1;
    }

    let path = path.ok_or_else(|| "missing <module.noe|module.noeb> path".to_string())?;

    if use_jit {
        if raw_jit_args.is_empty() && !raw_inputs.is_empty() {
            for csv in &raw_inputs {
                raw_jit_args.extend(split_cli_csv_args(csv));
            }
        }
        return run_jit(path, fn_name.as_deref(), &raw_jit_args);
    }

    let mut inputs: Vec<f64> = Vec::new();
    for csv in &raw_inputs {
        if !csv.trim().is_empty() {
            for part in csv.split(',') {
                let v: f64 = part
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid float input `{part}`"))?;
                inputs.push(v);
            }
        }
    }

    let raw = fs::read(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    if raw.starts_with(NOEB_V2_MAGIC) {
        let nir = decode_noeb_v2(&raw).map_err(|e| e.to_string())?;
        let interp = NirInterp::with_fuel(fuel_limit);
        let (val, stats) = interp
            .eval_reflex_traced(&nir, &inputs)
            .map_err(|e| e.to_string())?;
        println!("{}", format_value_json(&val));
        if emit_trace {
            eprintln!(
                "{{\"steps_executed\":{},\"fuel_limit\":{},\"blocks_visited\":{},\"branch_hits\":[{},{}],\"blake3\":\"{}\"}}",
                stats.steps_executed,
                stats.fuel_limit,
                stats.blocks_visited,
                stats.branch_true_hits,
                stats.branch_false_hits,
                nir.structural_hash_hex()
            );
        }
        return Ok(());
    }

    let module = load_module_bytes(&raw)?;
    let vm = NoesisVm::with_fuel(fuel_limit);
    let (val, trace) = vm
        .eval_traced(&module, &inputs)
        .map_err(|e| e.to_string())?;

    println!("{}", format_value_json(&val));
    if emit_trace {
        eprintln!("{}", trace.to_json());
    }
    Ok(())
}

/// Splits a comma-separated CLI `--args` list while preserving bracketed arrays `[a,b,c]`.
fn split_cli_csv_args(csv: &str) -> Vec<String> {
    let trimmed = csv.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in trimmed.chars() {
        match ch {
            '[' => {
                depth += 1;
                cur.push(ch);
            }
            ']' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' if depth == 0 => {
                parts.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur.trim().to_string());
    }
    parts
}

fn parse_int_radixed_u128(s: &str) -> Result<u128, String> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u128::from_str_radix(hex, 16).map_err(|_| format!("invalid hex integer `{t}`"))
    } else {
        t.parse::<u128>()
            .map_err(|_| format!("invalid unsigned integer `{t}`"))
    }
}

fn parse_int_radixed_i128(s: &str) -> Result<i128, String> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        i128::from_str_radix(hex, 16).map_err(|_| format!("invalid hex integer `{t}`"))
    } else {
        t.parse::<i128>()
            .map_err(|_| format!("invalid signed integer `{t}`"))
    }
}

fn parse_scalar_cli_arg(ty: ScalarType, tok: &str) -> Result<JitArg, String> {
    let t = tok.trim();
    Ok(match ty {
        ScalarType::I8 => JitArg::I8(
            i8::try_from(parse_int_radixed_i128(t)?)
                .map_err(|_| format!("`{t}` out of i8 range"))?,
        ),
        ScalarType::I16 => JitArg::I16(
            i16::try_from(parse_int_radixed_i128(t)?)
                .map_err(|_| format!("`{t}` out of i16 range"))?,
        ),
        ScalarType::I32 => JitArg::I32(
            i32::try_from(parse_int_radixed_i128(t)?)
                .map_err(|_| format!("`{t}` out of i32 range"))?,
        ),
        ScalarType::I64 => JitArg::I64(
            i64::try_from(parse_int_radixed_i128(t)?)
                .map_err(|_| format!("`{t}` out of i64 range"))?,
        ),
        ScalarType::I128 => JitArg::I128(parse_int_radixed_i128(t)?),
        ScalarType::U8 => JitArg::U8(
            u8::try_from(parse_int_radixed_u128(t)?)
                .map_err(|_| format!("`{t}` out of u8 range"))?,
        ),
        ScalarType::U16 => JitArg::U16(
            u16::try_from(parse_int_radixed_u128(t)?)
                .map_err(|_| format!("`{t}` out of u16 range"))?,
        ),
        ScalarType::U32 => JitArg::U32(
            u32::try_from(parse_int_radixed_u128(t)?)
                .map_err(|_| format!("`{t}` out of u32 range"))?,
        ),
        ScalarType::U64 => JitArg::U64(
            u64::try_from(parse_int_radixed_u128(t)?)
                .map_err(|_| format!("`{t}` out of u64 range"))?,
        ),
        ScalarType::U128 => JitArg::U128(parse_int_radixed_u128(t)?),
        ScalarType::Usize => JitArg::Usize(
            usize::try_from(parse_int_radixed_u128(t)?)
                .map_err(|_| format!("`{t}` out of usize range"))?,
        ),
        ScalarType::F16 => JitArg::F16(noesis::sys::ast::f32_to_f16_bits(
            t.parse::<f32>()
                .map_err(|_| format!("invalid f16 float `{t}`"))?,
        )),
        ScalarType::BF16 => JitArg::BF16(noesis::sys::ast::f32_to_bf16_bits(
            t.parse::<f32>()
                .map_err(|_| format!("invalid bf16 float `{t}`"))?,
        )),
        ScalarType::F32 => JitArg::F32(
            t.parse::<f32>()
                .map_err(|_| format!("invalid f32 float `{t}`"))?,
        ),
        ScalarType::F64 => JitArg::F64(
            t.parse::<f64>()
                .map_err(|_| format!("invalid f64 float `{t}`"))?,
        ),
        ScalarType::Bool => match t {
            "true" | "1" => JitArg::Bool(true),
            "false" | "0" => JitArg::Bool(false),
            _ => return Err(format!("invalid bool `{t}` (expected `true` or `false`)")),
        },
    })
}

fn parse_slice_bytes(elem: ScalarType, tok: &str) -> Result<(Vec<u8>, usize), String> {
    let inner = tok
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("expected bracketed slice `[a,b,...]`, got `{tok}`"))?
        .trim();
    if inner.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let items: Vec<&str> = inner.split(',').map(str::trim).collect();
    let mut bytes = Vec::new();
    for item in &items {
        match parse_scalar_cli_arg(elem, item)? {
            JitArg::I8(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::I16(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::I32(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::I64(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::I128(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::U8(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::U16(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::U32(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::U64(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::U128(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::Usize(v) => bytes.extend_from_slice(&(v as u64).to_le_bytes()),
            JitArg::F16(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::BF16(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::F32(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::F64(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            JitArg::Bool(v) => bytes.push(u8::from(v)),
            _ => unreachable!(),
        }
    }
    Ok((bytes, items.len()))
}

fn run_jit(path: &str, fn_name: Option<&str>, raw_args: &[String]) -> Result<(), String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let nir = if raw.starts_with(NOEB_V2_MAGIC) {
        decode_noeb_v2(&raw).map_err(|e| e.to_string())?
    } else if raw.starts_with(b"NOE\x01") {
        let m = decode_binary(&raw).map_err(|e| e.to_string())?;
        lower_n1_module(&m)?
    } else {
        let src = String::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in `{path}`: {e}"))?;
        if is_sys_dialect(&src) {
            let sys_mod = parse_sys_noe(&src).map_err(|e| e.to_string())?;
            verify_sys_module(&sys_mod).map_err(|e| e.to_string())?;
            lower_n2_module(&sys_mod)?
        } else {
            let m = parse_noe(&src).map_err(|e| e.to_string())?;
            lower_n1_module(&m)?
        }
    };

    let jit = JitModule::compile(&nir).map_err(|e| e.to_string())?;
    let target_fn = fn_name
        .or_else(|| jit.entry_name())
        .ok_or_else(|| format!("module `{path}` contains no functions"))?;
    let meta = jit
        .function_meta(target_fn)
        .ok_or_else(|| format!("function `{target_fn}` not found in `{path}`"))?
        .clone();

    if raw_args.len() != meta.params.len() {
        return Err(format!(
            "function `{target_fn}` expects {} argument(s), got {}",
            meta.params.len(),
            raw_args.len()
        ));
    }

    // Keep backing slice/arena buffers alive across `call_dynamic`.
    enum OwnedArg {
        Direct(JitArg),
        RoBuf(Vec<u8>, usize),
        MutBuf(Vec<u8>, usize),
        ArenaBuf(Vec<u8>),
    }

    let mut owned_args: Vec<OwnedArg> = Vec::with_capacity(meta.params.len());
    for (param_ty, tok) in meta.params.iter().zip(raw_args.iter()) {
        match param_ty {
            NirType::Scalar(s) => {
                owned_args.push(OwnedArg::Direct(parse_scalar_cli_arg(*s, tok)?));
            }
            NirType::RoSlice(s) => {
                let (buf, len) = parse_slice_bytes(*s, tok)?;
                owned_args.push(OwnedArg::RoBuf(buf, len));
            }
            NirType::MutSlice(s) => {
                let (buf, len) = parse_slice_bytes(*s, tok)?;
                owned_args.push(OwnedArg::MutBuf(buf, len));
            }
            NirType::Arena => {
                let cap: usize = tok
                    .trim()
                    .parse()
                    .map_err(|_| format!("expected arena byte capacity, got `{tok}`"))?;
                owned_args.push(OwnedArg::ArenaBuf(vec![0u8; cap]));
            }
            other => {
                return Err(format!(
                    "CLI `--args` cannot construct parameter type `{}` (invoke via Rust `JitModule` API)",
                    other.display_name()
                ));
            }
        }
    }

    let jit_args: Vec<JitArg> = owned_args
        .iter_mut()
        .map(|oa| match oa {
            OwnedArg::Direct(a) => a.clone(),
            OwnedArg::RoBuf(buf, len) => JitArg::RoSlice {
                ptr: buf.as_ptr(),
                len: *len,
            },
            OwnedArg::MutBuf(buf, len) => JitArg::MutSlice {
                ptr: buf.as_mut_ptr(),
                len: *len,
            },
            OwnedArg::ArenaBuf(buf) => JitArg::Arena {
                ptr: buf.as_mut_ptr(),
                len: buf.len(),
            },
        })
        .collect();

    let result = jit
        .call_dynamic(target_fn, &jit_args)
        .map_err(|e| e.to_string())?;
    println!("{result}");
    println!(
        "jit: fn={target_fn} compile_time_us={} code_bytes={}",
        jit.compile_time_us, jit.code_bytes
    );
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: noesis pack <input.noe> -o <output.noeb> [--v2|--v1]".to_string());
    }
    let mut in_path: Option<&str> = None;
    let mut out_path: Option<&str> = None;
    let mut use_v1 = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                out_path = Some(
                    args.get(i)
                        .ok_or_else(|| "missing path after -o".to_string())?,
                );
            }
            "--v1" => {
                use_v1 = true;
            }
            "--v2" => {
                use_v1 = false;
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unrecognized flag `{flag}`"));
            }
            pos => {
                if in_path.is_some() {
                    return Err(format!("unexpected argument `{pos}`"));
                }
                in_path = Some(pos);
            }
        }
        i += 1;
    }
    let in_path = in_path
        .ok_or_else(|| "usage: noesis pack <input.noe> -o <output.noeb> [--v2|--v1]".to_string())?;
    let out_path = out_path.ok_or_else(|| "missing `-o <output.noeb>`".to_string())?;

    let src =
        fs::read_to_string(in_path).map_err(|e| format!("failed to read `{in_path}`: {e}"))?;

    if use_v1 {
        if is_sys_dialect(&src) {
            return Err(
                "`--v1` (NOE\\x01) only supports `!N1` capsules; omit `--v1` or pass `--v2` for `!N2` modules"
                    .to_string(),
            );
        }
        let module = parse_noe(&src).map_err(|e| e.to_string())?;
        let canonical = emit_noe(&module);
        let packed = encode_binary(&module);

        fs::write(out_path, &packed).map_err(|e| format!("failed to write `{out_path}`: {e}"))?;

        println!(
            "packed `{in_path}` -> `{out_path}`: {} B (.noe canonical) -> {} B (.noeb v1 capsule, {:.1}% reduction, {} logic tokens)",
            canonical.len(),
            packed.len(),
            (1.0 - (packed.len() as f64 / canonical.len().max(1) as f64)) * 100.0,
            module.logic_token_count()
        );
        return Ok(());
    }

    let nir = lower_source_to_nir(&src)?;
    let packed = encode_noeb_v2(&nir);
    fs::write(out_path, &packed).map_err(|e| format!("failed to write `{out_path}`: {e}"))?;

    println!(
        "packed `{in_path}` -> `{out_path}`: {} B (.noe) -> {} B (.noeb v2 NIR, dialect={}, blake3={})",
        src.len(),
        packed.len(),
        nir.dialect.name(),
        nir.structural_hash_hex()
    );
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: noesis unpack <input.noeb> [-o <output.noe>]".to_string());
    }
    let in_path = &args[0];
    let mut out_path: Option<&str> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "-o" || args[i] == "--output" {
            i += 1;
            out_path = Some(
                args.get(i)
                    .ok_or_else(|| "missing path after -o".to_string())?,
            );
        } else {
            return Err(format!("unexpected argument `{}`", args[i]));
        }
        i += 1;
    }

    let raw = fs::read(in_path).map_err(|e| format!("failed to read `{in_path}`: {e}"))?;
    if raw.starts_with(NOEB_V2_MAGIC) {
        let nir = decode_noeb_v2(&raw).map_err(|e| e.to_string())?;
        let text = nir.format_text();
        if let Some(dest) = out_path {
            fs::write(dest, &text).map_err(|e| format!("failed to write `{dest}`: {e}"))?;
        } else {
            print!("{text}");
        }
        return Ok(());
    }

    let module = decode_binary(&raw).map_err(|e| e.to_string())?;
    let text = emit_noe(&module);

    if let Some(dest) = out_path {
        fs::write(dest, format!("{text}\n"))
            .map_err(|e| format!("failed to write `{dest}`: {e}"))?;
    } else {
        println!("{text}");
    }
    Ok(())
}

fn cmd_lens(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: noesis lens <module.noe|module.noeb>".to_string());
    }
    let path = &args[0];
    let raw = fs::read(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    if raw.starts_with(NOEB_V2_MAGIC) {
        let nir = decode_noeb_v2(&raw).map_err(|e| e.to_string())?;
        print!("{}", render_nir_lens_report(&nir));
        return Ok(());
    }
    if !raw.starts_with(b"NOE\x01") {
        if let Ok(text) = std::str::from_utf8(&raw) {
            if is_sys_dialect(text) {
                let sys_mod = parse_sys_noe(text).map_err(|e| e.to_string())?;
                print!("{}", render_sys_lens_report(&sys_mod)?);
                return Ok(());
            }
        }
    }
    let module = load_module_bytes(&raw)?;
    print!("{}", render_lens_report(&module));
    Ok(())
}

fn format_value_json(val: &Value) -> String {
    match val {
        Value::Scalar(x) => format!("{x:.6}"),
        Value::Vec(xs) => {
            let parts: Vec<String> = xs.iter().map(|v| format!("{v:.6}")).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Seq(rows) => {
            let row_strs: Vec<String> = rows
                .iter()
                .map(|r| {
                    let parts: Vec<String> = r.iter().map(|v| format!("{v:.6}")).collect();
                    format!("[{}]", parts.join(","))
                })
                .collect();
            format!("[{}]", row_strs.join(","))
        }
    }
}
