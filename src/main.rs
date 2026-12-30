use std::env;
use std::fs;
use std::path::Path;
use std::process;

use noesis::sys::{
    check_source_report, compile_shared_lib, emit_llm_prompt_card, emit_n2_gbnf,
    emit_native_sources, escape_json_str, parse_sys_noe, render_sys_lens_report, verify_sys_module,
    CheckReport, Diagnostic,
};
use noesis::{
    decode_binary, decode_noeb_v2, emit_noe, encode_binary, encode_noeb_v2, is_sys_dialect,
    load_module_bytes, load_nir_bytes, lower_source_to_nir, parse_noe, render_lens_report,
    render_nir_lens_report, NirInterp, NoesisVm, Value, NOEB_V2_MAGIC,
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
    let path = &args[0];
    let mut inputs: Vec<f64> = Vec::new();
    let mut emit_trace = false;
    let mut fuel_limit: u64 = 1_000_000;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                let csv = args
                    .get(i)
                    .ok_or_else(|| "missing value after --input".to_string())?;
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
            flag => return Err(format!("unrecognized flag `{flag}`")),
        }
        i += 1;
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
