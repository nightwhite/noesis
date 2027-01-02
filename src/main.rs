use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process;

use noesis::bind::{generate_binding_package_from_file, BindOptions, BindTarget};
use noesis::incremental::{ParsedAst, QueryDb};
use noesis::jit::{JitArg, JitModule};
use noesis::lockpkg::{cache_disabled_by_env, default_cache_dir, ContentCache};
use noesis::mcp::{
    apply_tune_overrides, install_skills, parse_dataset_json, parse_json, parse_tune_strategy,
    render_skills, run_stdio_server, JsonValue, SkillAgent, SkillFormat,
};
use noesis::native_multi::{NativeOutputKind, NativeTarget};
use noesis::nir::llvm::emit_llvm_ir_detailed;
use noesis::nir::NirType;
use noesis::release_matrix::target::lower_matrix_file_to_nir;
use noesis::release_matrix::{run_tier1_matrix_nir, MatrixConfig};
use noesis::sec_std::csprng;
use noesis::sys::ast::ScalarType;
use noesis::sys::diag::check_n3_file_report;
use noesis::sys::frontend::modules::ModuleLoader;
use noesis::sys::lens::v2::{
    decompile_source_to_pseudocode, generate_audit_certificate_from_bytes, render_certificate_html,
    render_certificate_json_pretty, render_signed_certificate_html, render_signed_certificate_json,
    sign_certificate,
};
use noesis::sys::mask::MaskEngine;
use noesis::sys::{
    check_source_report, compile_shared_lib, emit_llm_prompt_card, emit_n2_gbnf,
    emit_native_sources, escape_json_str, parse_sys_noe, render_sys_lens_report, verify_sys_module,
    CheckReport, Diagnostic,
};
use noesis::tune::{emit_tuned_n1_noe, emit_tuned_noeb_v2, tune_module, TuneConfig, TuneStrategy};
use noesis::workspace_tools::{
    bench_source_suite, compare_against_baseline, discover_noe_files, format_file, load_baseline,
    run_tests_in_paths, save_baseline, BenchBackend, BenchConfig, TestRunnerConfig,
};
use noesis::{
    compile_nir_llvm, decode_binary, decode_noeb_v2, emit_noe, encode_binary, encode_noeb_v2,
    is_sys_dialect, load_module_bytes, load_nir_bytes, lower_n1_module, lower_n2_module,
    lower_source_to_nir, parse_noe, render_lens_report, render_nir_lens_report, CrateType,
    LlvmBuildOptions, NirInterp, NoesisVm, TargetSpec, TargetTriple, Value, NOEB_V2_MAGIC,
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

const BUILD_TARGETS: &str = "LLVM targets: x86_64, aarch64, wasm32, no_std.
  Native targets: x86_64, aarch64 (bin or cdylib); aarch64-macos, x86_64-macos, x86_64-windows, aarch64-windows (cdylib only). No native --emit-* outputs.";

fn print_usage() {
    eprintln!(
        concat!(
            "Noesis (Νόησις) v",
            env!("CARGO_PKG_VERSION"),
            " — Post-Human General Systems Compiler & Runtime\n\
         \n\
         USAGE:\n\
         \x20 noesis skills [--format md|compact|json] [--agent claude|codex|cursor|antigravity]\n\
         \x20 noesis skills install [dir] [--agent all|claude|codex|cursor|antigravity]\n\
         \x20 noesis mcp                                                   Run built-in MCP 2024-11-05 JSON-RPC 2.0 stdio server\n\
         \x20 noesis check  <module.noe|module.noeb> [--diag human|json]   Verify types, bounds proofs, or .noeb v2 integrity\n\
         \x20 noesis nir    <module.noe|module.noeb> [--hash]              Inspect canonical unified NIR CFG/SSA or BLAKE3 hash\n\
         \x20 noesis mask   [--format gbnf|prompt] [--check-prefix <f|->]  Emit !N2 GBNF/spec card or validate a prefix via MaskEngine\n\
         \x20 noesis tune   <module.noe|module.noeb> --dataset <file.json> Optimize @Q8 weights & constants via AutoDiff / CMA-ES\n\
         \x20               [-o <tuned.noeb|.noe>] [--strategy autodiff|cmaes|hybrid] [--iters N] [--seed S]\n\
         \x20 noesis build  <module.noe|module.noeb> -o <output>           Compile natively via LLVM IR, zero-LLVM native, or C11\n\
         \x20               [--backend llvm|native|c] [--target <target>]\n\
         \x20               [--crate-type bin|cdylib|staticlib|obj|asm|llvm-ir] [--prefix noesis]\n\
         \x20               [--emit-ll f.ll] [--emit-c f.c] [--emit-h f.h] [--emit-rs f_ffi.rs]\n\
         \x20               [--no-opt] [--no-cache] [--cache-dir <dir>]\n\
         \x20               {build_targets}\n\
         \x20 noesis matrix <module.noe> [--json]                          Cross-compile & verify all 8 Tier-1 targets + LTO/PGO\n\
         \x20 noesis bind   <module.noe|module.noeb> --lang rust|python|node|c|wasm|ts -o <out_dir>\n\
         \x20               [--name <pkg>] [--version <v>] [--prefix <sym_prefix>]\n\
         \x20 noesis lens   <module.noe|module.noeb> [--v2] [--format text|json|html|pseudo] [--sign] [-o <out>]\n\
         \x20 noesis test   [paths...] [--filter <substr>] [--jobs N] [--json]\n\
         \x20 noesis bench  <module.noe> [--backend jit|llvm] [--warmup N] [--iters N]\n\
         \x20               [--save-baseline f.json] [--compare f.json] [--json]\n\
         \x20 noesis fmt    [paths...] [--check]                           Canonical BLAKE3-preserving formatter\n\
         \x20 noesis run    <capsule.noe|capsule.noeb> [--input f0,f1,...] [--trace] [--fuel N]\n\
         \x20 noesis run    --jit <module.noe|module.noeb> [--fn <name>] [--args a,b,...]\n\
         \x20 noesis pack   <input.noe> -o <output.noeb> [--v2|--v1]\n\
         \x20 noesis unpack <input.noeb> [-o <output.noe>]\n\
         \x20 noesis web    <init|build|dev|serve|bench> [dir] [OPTIONS]   Full-stack !N3 backend & Vite-replacing frontend compiler\n"
        ),
        build_targets = BUILD_TARGETS,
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
        "skills" | "skill" => cmd_skills(&args[1..]).map_err(CliError::from),
        "sills" => Err(CliError::Message(
            "unknown subcommand `sills` — did you mean `noesis skills`? (run `noesis skills` to print the built-in universal Coding Agent SKILL.md)".to_string(),
        )),
        "mcp" => cmd_mcp(&args[1..]).map_err(CliError::from),
        "tune" => cmd_tune(&args[1..]).map_err(CliError::from),
        "check" => cmd_check(&args[1..]),
        "lower" => cmd_lower(&args[1..]).map_err(CliError::from),
        "nir" => cmd_nir(&args[1..]).map_err(CliError::from),
        "mask" => cmd_mask(&args[1..]),
        "build" => cmd_build(&args[1..]).map_err(CliError::from),
        "matrix" => cmd_matrix(&args[1..]),
        "bind" => cmd_bind(&args[1..]).map_err(CliError::from),
        "lens" => cmd_lens(&args[1..]).map_err(CliError::from),
        "test" => cmd_test(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "fmt" => cmd_fmt(&args[1..]),
        "run" => cmd_run(&args[1..]).map_err(CliError::from),
        "pack" => cmd_pack(&args[1..]).map_err(CliError::from),
        "unpack" => cmd_unpack(&args[1..]).map_err(CliError::from),
        "web" => cmd_web(&args[1..]).map_err(CliError::from),
        other => Err(CliError::Message(format!(
            "unknown subcommand `{other}` (try `noesis --help`)"
        ))),
    }
}

/// Lowers `!N3` source (including multi-file `use` imports when `in_path` is provided) into
/// canonical `!N2`, returning `(n2_source, optional_line_map, was_n3)`.
/// Non-`!N3` inputs pass through unchanged.
fn prepare_sys_source(
    src: &str,
    in_path: Option<&str>,
) -> Result<(String, Option<Vec<usize>>, bool), String> {
    if !noesis::sys::frontend::n3::is_n3_source(src) {
        return Ok((src.to_string(), None, false));
    }
    let has_use = src.lines().any(|raw_line| {
        let code = raw_line.split("//").next().unwrap_or("").trim();
        code.starts_with("use ") || code.starts_with("pub use ")
    });
    if has_use {
        if let Some(p) = in_path {
            let in_p = Path::new(p);
            let root_dir = in_p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let root_mod = in_p.file_stem().and_then(|s| s.to_str()).unwrap_or("main");
            let loader = noesis::sys::frontend::modules::FsModuleLoader::new(root_dir);
            let resolved = noesis::sys::frontend::modules::resolve_modules(root_mod, src, &loader)
                .map_err(|e| e.to_string())?;
            return Ok((resolved, None, true));
        }
    }
    let out = noesis::sys::frontend::n3::lower_n3_to_n2_with_map(src).map_err(|e| e.to_string())?;
    Ok((out.n2_source, Some(out.line_map), true))
}

fn remap_err_if_n3(err_msg: String, line_map: Option<&[usize]>) -> String {
    match line_map {
        Some(map) => noesis::sys::frontend::n3::remap_n2_error_line(&err_msg, map),
        None => err_msg,
    }
}

fn cmd_lower(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: noesis lower <input.noe> [-o <output.noe>]".to_string());
    }
    let mut in_path: Option<&str> = None;
    let mut out_path: Option<&str> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                out_path = Some(
                    args.get(i)
                        .ok_or_else(|| "missing path after -o/--output".to_string())?,
                );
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
    let in_path =
        in_path.ok_or_else(|| "usage: noesis lower <input.noe> [-o <output.noe>]".to_string())?;
    let src =
        fs::read_to_string(in_path).map_err(|e| format!("failed to read `{in_path}`: {e}"))?;
    let (n2, _, _) = prepare_sys_source(&src, Some(in_path))?;
    if let Some(op) = out_path {
        fs::write(op, &n2).map_err(|e| format!("failed to write `{op}`: {e}"))?;
        println!(
            "lowered `{in_path}` -> `{op}` ({} bytes canonical !N2)",
            n2.len()
        );
    } else {
        print!("{n2}");
    }
    Ok(())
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
                    Ok(src) if noesis::sys::frontend::n3::is_n3_source(&src) => {
                        check_n3_file_report(Path::new(path), &src)
                    }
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
    if noesis::sys::frontend::n3::is_n3_source(&src) {
        let report = check_n3_file_report(Path::new(path), &src);
        if let Some(d) = report.diagnostics.first() {
            let location = d.line.map_or_else(
                || report.path.clone(),
                |line| format!("{}:{line}", report.path),
            );
            return Err(CliError::Message(format!(
                "{location}: {}: {}",
                d.code, d.message
            )));
        }
        println!(
            "OK (`!N3 -> !N2` systems module `{path}`): {} function(s) verified, {} bounds check(s) statically eliminated, 0 `unsafe`.",
            report.functions_verified, report.eliminated_bounds_checks
        );
    } else if is_sys_dialect(&src) {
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

fn cmd_mask(args: &[String]) -> Result<(), CliError> {
    let mut format = MaskFormat::Gbnf;
    let mut check_prefix: Option<String> = None;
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
            "--check-prefix" => {
                i += 1;
                let target = args
                    .get(i)
                    .ok_or_else(|| "missing <file|-> after --check-prefix".to_string())?;
                check_prefix = Some(target.clone());
            }
            arg if arg.starts_with("--check-prefix=") => {
                let target = &arg["--check-prefix=".len()..];
                if target.is_empty() {
                    return Err(CliError::Message(
                        "missing <file|-> after --check-prefix=".to_string(),
                    ));
                }
                check_prefix = Some(target.to_string());
            }
            other => {
                return Err(CliError::Message(format!(
                    "unrecognized argument `{other}` (usage: noesis mask [--format gbnf|prompt] [--check-prefix <file|->])"
                )));
            }
        }
        i += 1;
    }

    if let Some(prefix_src) = check_prefix {
        let prefix = if prefix_src == "-" {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| format!("failed to read prefix from stdin: {e}"))?;
            buf
        } else {
            fs::read_to_string(&prefix_src)
                .map_err(|e| format!("failed to read `{prefix_src}`: {e}"))?
        };
        let mut engine = MaskEngine::new();
        match engine.advance(&prefix) {
            Ok(_) => {
                println!("{}", engine.to_json_state());
                return Ok(());
            }
            Err(err) => {
                let err_json = JsonValue::object([
                    ("ok", JsonValue::Bool(false)),
                    (
                        "error",
                        JsonValue::object([
                            ("kind", JsonValue::from(format!("{:?}", err.kind))),
                            ("line", JsonValue::from(err.line)),
                            ("col", JsonValue::from(err.col)),
                            ("message", JsonValue::from(err.message)),
                        ]),
                    ),
                ]);
                println!("{}", err_json.to_json_string());
                return Err(CliError::SilentExit(1));
            }
        }
    }

    match format {
        MaskFormat::Gbnf => print!("{}", emit_n2_gbnf()),
        MaskFormat::Prompt => print!("{}", emit_llm_prompt_card()),
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildBackend {
    Llvm,
    Native,
    C11,
}

fn parse_build_backend(val: &str) -> Result<BuildBackend, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "llvm" | "llvm-ir" | "ir" => Ok(BuildBackend::Llvm),
        "native" | "zero-llvm" | "noesisc" => Ok(BuildBackend::Native),
        "c" | "c11" => Ok(BuildBackend::C11),
        other => Err(format!(
            "invalid --backend `{other}` (expected `llvm`, `native`, or `c`)"
        )),
    }
}

fn infer_crate_type(out_path: Option<&str>, has_main: bool) -> CrateType {
    if let Some(p) = out_path {
        match Path::new(p).extension().and_then(|e| e.to_str()) {
            Some("so") | Some("dylib") | Some("dll") => return CrateType::Cdylib,
            Some("a") => return CrateType::Staticlib,
            Some("o") | Some("obj") => return CrateType::Obj,
            Some("s") | Some("asm") => return CrateType::Asm,
            Some("ll") => return CrateType::LlvmIr,
            _ if has_main => return CrateType::Bin,
            _ => {}
        }
    }
    if has_main {
        CrateType::Bin
    } else {
        CrateType::Cdylib
    }
}

fn extract_n2_use_targets(src: &str) -> Vec<String> {
    let mut deps = Vec::new();
    let mut seen = BTreeSet::new();
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        let rest = if let Some(r) = trimmed.strip_prefix("pub use ") {
            r
        } else if let Some(r) = trimmed.strip_prefix("use ") {
            r
        } else {
            continue;
        };
        if let Some(mod_path) = rest.split_whitespace().next() {
            if !mod_path.is_empty() && seen.insert(mod_path.to_string()) {
                deps.push(mod_path.to_string());
            }
        }
    }
    deps
}

fn register_n2_modules_in_query_db(
    db: &mut QueryDb,
    root_mod: &str,
    root_src: &str,
    in_path: &str,
) -> Result<(), String> {
    db.set_module_source(root_mod, root_src.to_string());
    if !is_sys_dialect(root_src) {
        return Ok(());
    }
    let mut queue = extract_n2_use_targets(root_src);
    if queue.is_empty() {
        return Ok(());
    }
    let in_p = Path::new(in_path);
    let root_dir = in_p
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let loader = noesis::sys::frontend::modules::FsModuleLoader::new(root_dir);
    let mut visited = BTreeSet::new();
    visited.insert(root_mod.to_string());

    while let Some(dep_mod) = queue.pop() {
        if !visited.insert(dep_mod.clone()) {
            continue;
        }
        let raw_dep_src = loader.load_module(&dep_mod).map_err(|e| e.to_string())?;
        let dep_src = if noesis::sys::frontend::n3::is_n3_source(&raw_dep_src) {
            noesis::sys::frontend::n3::lower_n3_to_n2(&raw_dep_src).map_err(|e| e.to_string())?
        } else {
            raw_dep_src
        };
        for transitive in extract_n2_use_targets(&dep_src) {
            if !visited.contains(&transitive) {
                queue.push(transitive);
            }
        }
        db.set_module_source(dep_mod, dep_src);
    }
    Ok(())
}

fn write_compiled_output(dest: &Path, bytes: &[u8], crate_type: CrateType) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir `{}`: {e}", parent.display()))?;
        }
    }
    fs::write(dest, bytes)
        .map_err(|e| format!("failed to write output `{}`: {e}", dest.display()))?;
    #[cfg(unix)]
    if crate_type == CrateType::Bin {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(dest, perms).map_err(|e| {
            format!(
                "failed to set executable permissions on `{}`: {e}",
                dest.display()
            )
        })?;
    }
    #[cfg(not(unix))]
    let _ = crate_type;
    Ok(())
}

fn native_build_kind(
    target: NativeTarget,
    requested: Option<CrateType>,
    out: Option<&Path>,
) -> Result<NativeOutputKind, String> {
    let kind = match requested {
        Some(CrateType::Bin) => NativeOutputKind::Executable,
        Some(CrateType::Cdylib) => NativeOutputKind::SharedLib,
        Some(other) => {
            return Err(format!(
                "native target `{}` does not support crate type `{other}`",
                target.name()
            ))
        }
        None if out.and_then(Path::extension).and_then(|e| e.to_str()) == Some("exe") => {
            NativeOutputKind::Executable
        }
        None => NativeOutputKind::SharedLib,
    };
    target.validate_output(kind)?;
    Ok(kind)
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(format!(
            "usage: noesis build <module.noe|module.noeb> [-o <output>] [--backend llvm|native|c] [--target <target>] [--crate-type bin|cdylib|staticlib|obj|asm|llvm-ir] [--prefix p] [--emit-ll f.ll] [--emit-c f.c] [--emit-h f.h] [--emit-rs f.rs] [--no-opt] [--no-cache] [--cache-dir <dir>]\n{BUILD_TARGETS}"
        ));
    }
    let in_path = &args[0];
    let mut out_path: Option<&str> = None;
    let mut prefix = "noesis";
    let mut backend_override: Option<BuildBackend> = None;
    let mut target_raw: Option<&str> = None;
    let mut crate_type_override: Option<CrateType> = None;
    let mut emit_ll: Option<&str> = None;
    let mut emit_c: Option<&str> = None;
    let mut emit_h: Option<&str> = None;
    let mut emit_rs: Option<&str> = None;
    let mut run_nir_opt = true;
    let mut use_cache = !cache_disabled_by_env();
    let mut cache_dir: Option<&str> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                out_path = Some(args.get(i).ok_or("missing path after -o")?);
            }
            "--prefix" => {
                i += 1;
                prefix = args.get(i).ok_or("missing identifier after --prefix")?;
            }
            "--backend" => {
                i += 1;
                let val = args.get(i).ok_or("missing value after --backend")?;
                backend_override = Some(parse_build_backend(val)?);
            }
            arg if arg.starts_with("--backend=") => {
                backend_override = Some(parse_build_backend(&arg["--backend=".len()..])?);
            }
            "--target" => {
                i += 1;
                let val = args.get(i).ok_or("missing value after --target")?;
                target_raw = Some(val.as_str());
            }
            arg if arg.starts_with("--target=") => {
                target_raw = Some(&arg["--target=".len()..]);
            }
            "--crate-type" => {
                i += 1;
                let val = args.get(i).ok_or("missing value after --crate-type")?;
                crate_type_override = Some(CrateType::parse(val).ok_or_else(|| {
                    format!(
                        "invalid --crate-type `{val}` (expected `bin`, `cdylib`, `staticlib`, `obj`, `asm`, or `llvm-ir`)"
                    )
                })?);
            }
            arg if arg.starts_with("--crate-type=") => {
                let val = &arg["--crate-type=".len()..];
                crate_type_override = Some(CrateType::parse(val).ok_or_else(|| {
                    format!(
                        "invalid --crate-type `{val}` (expected `bin`, `cdylib`, `staticlib`, `obj`, `asm`, or `llvm-ir`)"
                    )
                })?);
            }
            "--emit-ll" => {
                i += 1;
                emit_ll = Some(args.get(i).ok_or("missing path after --emit-ll")?);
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
            "--no-opt" => {
                run_nir_opt = false;
            }
            "--no-cache" => {
                use_cache = false;
            }
            "--cache-dir" => {
                i += 1;
                cache_dir = Some(args.get(i).ok_or("missing path after --cache-dir")?);
            }
            arg if arg.starts_with("--cache-dir=") => {
                let val = &arg["--cache-dir=".len()..];
                if val.is_empty() {
                    return Err("missing path after --cache-dir=".to_string());
                }
                cache_dir = Some(val);
            }
            other => return Err(format!("unrecognized flag `{other}`")),
        }
        i += 1;
    }

    let raw = fs::read(in_path).map_err(|e| format!("failed to read `{in_path}`: {e}"))?;
    let is_noeb_v2 = raw.starts_with(NOEB_V2_MAGIC);
    let backend = backend_override.unwrap_or_else(|| {
        if !is_noeb_v2
            && emit_c.is_some()
            && emit_ll.is_none()
            && target_raw.is_none()
            && crate_type_override.is_none()
        {
            BuildBackend::C11
        } else {
            BuildBackend::Llvm
        }
    });

    if backend == BuildBackend::Native {
        use noesis::native_multi::{
            compile_linux_aarch64_cdylib_with_prefix, compile_linux_x64_cdylib_with_prefix,
            compile_zero_llvm_target_with_cache,
        };

        let native_target = match target_raw {
            Some(t) => NativeTarget::parse(t).ok_or_else(|| {
                format!(
                    "invalid --target `{t}` for `--backend native` (expected `x86_64`, `aarch64`, `aarch64-macos`, `x86_64-macos`, `x86_64-windows`, or `aarch64-windows`)"
                )
            })?,
            None => match out_path.and_then(|p| Path::new(p).extension().and_then(|e| e.to_str())) {
                Some("dylib") => NativeTarget::MacOsArm64,
                Some("dll") | Some("exe") => NativeTarget::WindowsX64,
                _ => NativeTarget::LinuxX64,
            },
        };
        let kind = native_build_kind(native_target, crate_type_override, out_path.map(Path::new))?;
        for (flag, output) in [
            ("--emit-ll", emit_ll),
            ("--emit-c", emit_c),
            ("--emit-h", emit_h),
            ("--emit-rs", emit_rs),
        ] {
            if output.is_some() {
                return Err(format!(
                    "native target `{}` does not support `{flag}`",
                    native_target.name()
                ));
            }
        }

        if is_noeb_v2 || raw.starts_with(b"NOE\x01") {
            return Err(
                "`--backend native` requires a `!N3` or `!N2` `.noe` source file (use `--backend llvm` for `.noeb` inputs)"
                    .to_string(),
            );
        }
        let src =
            String::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in `{in_path}`: {e}"))?;
        let (prepared, line_map, _) = prepare_sys_source(&src, Some(in_path))?;
        if !is_sys_dialect(&prepared) {
            return Err(format!(
                "`{in_path}` is an `!N1` capsule (use `noesis pack` for `!N1`, or `!N3`/`!N2` header for native compilation)"
            ));
        }
        let has_use = prepared.lines().any(|raw_line| {
            let code = raw_line.split("//").next().unwrap_or("").trim();
            code.starts_with("use ") || code.starts_with("pub use ")
        });
        let resolved_src = if has_use {
            let in_p = Path::new(in_path);
            let root_dir = in_p
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let root_mod = in_p.file_stem().and_then(|s| s.to_str()).unwrap_or("main");
            let loader = noesis::sys::frontend::modules::FsModuleLoader::new(root_dir);
            noesis::sys::frontend::modules::resolve_modules(root_mod, &prepared, &loader)
                .map_err(|e| e.to_string())?
        } else {
            prepared
        };

        let out_file = match out_path {
            Some(p) => PathBuf::from(p),
            None => Path::new(in_path).with_extension(native_target.default_extension(kind)),
        };

        let cache_dir = cache_dir.map(Path::new);
        let report = match (native_target, kind) {
            (NativeTarget::LinuxX64, NativeOutputKind::SharedLib) => {
                compile_linux_x64_cdylib_with_prefix(
                    &resolved_src,
                    &out_file,
                    cache_dir,
                    use_cache,
                    prefix,
                )
            }
            (NativeTarget::LinuxAarch64, NativeOutputKind::SharedLib) => {
                compile_linux_aarch64_cdylib_with_prefix(
                    &resolved_src,
                    &out_file,
                    cache_dir,
                    use_cache,
                    prefix,
                )
            }
            _ => compile_zero_llvm_target_with_cache(
                &resolved_src,
                native_target,
                kind,
                &out_file,
                cache_dir,
                use_cache,
            ),
        }
        .map_err(|e| remap_err_if_n3(e, line_map.as_deref()))?;
        let cache_label = if !use_cache {
            "off"
        } else if report.artifact_cache_hit {
            "artifact-hit"
        } else if report.stage2_cache_hit {
            "stage2-hit"
        } else {
            "cold-populated"
        };
        let neon_note = if report.neon_insts > 0 {
            format!(", {} NEON SIMD insts", report.neon_insts)
        } else {
            String::new()
        };
        println!(
            "compiled `{in_path}` -> `{}` ({} B {} in {} us, target={}, backend: zero-llvm native{neon_note}, cache={cache_label}, 0 clang/llvm/ld invocations)",
            out_file.display(),
            report.total_bytes,
            native_target.format_label(kind),
            report.compile_us,
            native_target.name(),
        );
        return Ok(());
    }

    let target_override: Option<TargetTriple> = match target_raw {
        Some(val) => Some(TargetTriple::parse(val).ok_or_else(|| {
            format!(
                "invalid --target `{val}` (expected `x86_64`, `aarch64`, `wasm32`, or `no_std`)"
            )
        })?),
        None => None,
    };

    if backend == BuildBackend::C11 {
        if is_noeb_v2 {
            return Err(
                "`--backend c` requires a `!N3` or `!N2` `.noe` source file (use `--backend llvm` for `.noeb` v2 inputs)"
                    .to_string(),
            );
        }
        let src =
            String::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in `{in_path}`: {e}"))?;
        let (prepared, line_map, _) = prepare_sys_source(&src, Some(in_path))?;
        if !is_sys_dialect(&prepared) {
            return Err(format!(
                "`{in_path}` is an `!N1` capsule (use `noesis pack` for `!N1`, or `!N3`/`!N2` header for native AOT compilation)"
            ));
        }
        let sys_mod = parse_sys_noe(&prepared)
            .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
        let artifacts = if let Some(so_path) = out_path {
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

        if let Some(so_path) = out_path {
            let size = fs::metadata(so_path).map(|m| m.len()).unwrap_or(0);
            println!(
                "compiled `{in_path}` -> `{so_path}` ({size} B native machine code via C11, {} bounds checks statically eliminated)",
                artifacts.eliminated_bounds_checks
            );
        } else {
            println!(
                "verified & emitted native bindings for `{in_path}` ({} bounds checks statically eliminated)",
                artifacts.eliminated_bounds_checks
            );
        }
        return Ok(());
    }

    // Tier-2 Direct `NIR -> LLVM 18 IR` multi-target backend (zero C intermediary),
    // backed by Salsa-style `QueryDb` + persistent BLAKE3 `ContentCache`.
    let resolved_cache_root = cache_dir
        .map(PathBuf::from)
        .unwrap_or_else(default_cache_dir);
    let artifacts_cache_dir = resolved_cache_root.join("artifacts");

    if !is_noeb_v2 && !raw.starts_with(b"NOE\x01") {
        let src =
            String::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in `{in_path}`: {e}"))?;
        let (prepared, line_map, _) = prepare_sys_source(&src, Some(in_path))?;
        let root_mod = Path::new(in_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("main");

        let (mut db, disk_cache_active) = if use_cache {
            match QueryDb::with_disk_cache(&artifacts_cache_dir) {
                Ok(db) => (db, true),
                Err(_) => (QueryDb::new(), false),
            }
        } else {
            (QueryDb::new(), false)
        };
        register_n2_modules_in_query_db(&mut db, root_mod, &prepared, in_path)?;

        let nir = db
            .lower_nir(root_mod)
            .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
        let verified = db
            .verify_module(root_mod)
            .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
        let eliminated_bcs = verified.eliminated_bounds_checks;

        if emit_c.is_some() || emit_h.is_some() || emit_rs.is_some() {
            let parsed = db
                .parse_module(root_mod)
                .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
            let sys_mod = match &parsed {
                ParsedAst::SysN2(m) => m,
                ParsedAst::ReflexN1(_) => {
                    return Err(
                        "`--emit-c`/`--emit-h`/`--emit-rs` require a `!N2` `.noe` source input"
                            .to_string(),
                    );
                }
            };
            let artifacts = emit_native_sources(sys_mod, prefix)?;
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
        }

        let has_main = nir.functions.iter().any(|f| f.name == "main");
        let crate_type =
            crate_type_override.unwrap_or_else(|| infer_crate_type(out_path, has_main));
        let target = match target_override {
            Some(triple) => TargetSpec::for_triple(triple),
            None => TargetSpec::host(),
        };
        let options = LlvmBuildOptions {
            target: target.clone(),
            crate_type,
            symbol_prefix: prefix.to_string(),
            run_nir_opt,
            emit_main_entrypoint: crate_type == CrateType::Bin,
            ..LlvmBuildOptions::default()
        };

        if let Some(dest) = out_path {
            db.set_build_options(options);
            let artifact = db
                .compile_obj(root_mod)
                .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
            write_compiled_output(Path::new(dest), &artifact.object_bytes, artifact.crate_type)?;
            if let Some(ll_path) = emit_ll {
                fs::write(ll_path, &artifact.llvm_ir)
                    .map_err(|e| format!("failed to write `{ll_path}`: {e}"))?;
            }
            let cache_label = if !disk_cache_active {
                "off"
            } else if artifact.from_disk_cache {
                "hit"
            } else {
                "miss"
            };
            println!(
                "compiled `{in_path}` -> `{dest}` ({} B {}, target={}, backend=llvm, cache={cache_label}, {} bounds checks statically eliminated)",
                artifact.object_bytes.len(),
                artifact.crate_type,
                artifact.target,
                eliminated_bcs
            );
        } else {
            let emitted = emit_llvm_ir_detailed(&nir, &options).map_err(|e| e.to_string())?;
            if let Some(ll_path) = emit_ll {
                fs::write(ll_path, &emitted.llvm_ir)
                    .map_err(|e| format!("failed to write `{ll_path}`: {e}"))?;
            }
            println!(
                "verified & emitted LLVM 18 IR for `{in_path}` ({} B .ll, target={}, {} bounds checks statically eliminated)",
                emitted.llvm_ir.len(),
                target.triple,
                eliminated_bcs
            );
        }
        return Ok(());
    }

    // Binary `.noeb` v2 / `NOE\x01` capsule input path
    let nir = if is_noeb_v2 {
        decode_noeb_v2(&raw).map_err(|e| e.to_string())?
    } else {
        let m = decode_binary(&raw).map_err(|e| e.to_string())?;
        lower_n1_module(&m)?
    };

    if emit_c.is_some() || emit_h.is_some() || emit_rs.is_some() {
        return Err(
            "`--emit-c`/`--emit-h`/`--emit-rs` require a `!N2` `.noe` source input".to_string(),
        );
    }

    let has_main = nir.functions.iter().any(|f| f.name == "main");
    let crate_type = crate_type_override.unwrap_or_else(|| infer_crate_type(out_path, has_main));
    let target = match target_override {
        Some(triple) => TargetSpec::for_triple(triple),
        None => TargetSpec::host(),
    };
    let options = LlvmBuildOptions {
        target: target.clone(),
        crate_type,
        symbol_prefix: prefix.to_string(),
        run_nir_opt,
        emit_main_entrypoint: crate_type == CrateType::Bin,
        ..LlvmBuildOptions::default()
    };

    if let Some(dest) = out_path {
        if use_cache {
            if let Ok(mut cache) = ContentCache::new(&artifacts_cache_dir) {
                let res = cache
                    .compile_nir_cached(&nir, &options, Some(Path::new(dest)))
                    .map_err(|e| e.to_string())?;
                if let Some(ll_path) = emit_ll {
                    fs::write(ll_path, &res.artifact.llvm_ir)
                        .map_err(|e| format!("failed to write `{ll_path}`: {e}"))?;
                }
                let cache_label = if res.hit { "hit" } else { "miss" };
                println!(
                    "compiled `{in_path}` -> `{dest}` ({} B {}, target={}, backend=llvm, cache={cache_label}, 0 bounds checks statically eliminated)",
                    res.artifact.artifact_bytes.len(),
                    res.artifact.crate_type,
                    res.artifact.target
                );
                return Ok(());
            }
        }

        let built = compile_nir_llvm(&nir, &options, Path::new(dest)).map_err(|e| e.to_string())?;
        if let Some(ll_path) = emit_ll {
            fs::write(ll_path, &built.llvm_ir)
                .map_err(|e| format!("failed to write `{ll_path}`: {e}"))?;
        }
        println!(
            "compiled `{in_path}` -> `{dest}` ({} B {}, target={}, backend=llvm, cache=off, 0 bounds checks statically eliminated)",
            built.output_bytes,
            built.crate_type,
            built.target.triple
        );
    } else {
        let emitted = emit_llvm_ir_detailed(&nir, &options).map_err(|e| e.to_string())?;
        if let Some(ll_path) = emit_ll {
            fs::write(ll_path, &emitted.llvm_ir)
                .map_err(|e| format!("failed to write `{ll_path}`: {e}"))?;
        }
        println!(
            "verified & emitted LLVM 18 IR for `{in_path}` ({} B .ll, target={}, 0 bounds checks statically eliminated)",
            emitted.llvm_ir.len(),
            target.triple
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
        let (prepared, line_map, _) = prepare_sys_source(&src, Some(path))?;
        if is_sys_dialect(&prepared) {
            let sys_mod = parse_sys_noe(&prepared)
                .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
            verify_sys_module(&sys_mod)
                .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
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
        if noesis::sys::frontend::n3::is_n3_source(&src) || is_sys_dialect(&src) {
            return Err(
                "`--v1` (NOE\\x01) only supports `!N1` capsules; omit `--v1` or pass `--v2` for `!N3`/`!N2` modules"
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
        return Err(
            "usage: noesis lens <module.noe|module.noeb> [--v2] [--format text|json|html|pseudo] [--sign] [-o <out>]"
                .to_string(),
        );
    }
    let mut path: Option<&str> = None;
    let mut v2 = false;
    let mut format = "text";
    let mut sign = false;
    let mut out_path: Option<&str> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--v2" => v2 = true,
            "--sign" => {
                v2 = true;
                sign = true;
            }
            "--format" | "-f" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    "missing value after --format (expected `text`, `json`, `html`, or `pseudo`)"
                        .to_string()
                })?;
                format = val.as_str();
                if format != "text" {
                    v2 = true;
                }
            }
            arg if arg.starts_with("--format=") => {
                format = &arg["--format=".len()..];
                if format != "text" {
                    v2 = true;
                }
            }
            "-o" | "--output" => {
                i += 1;
                out_path = Some(
                    args.get(i)
                        .ok_or_else(|| "missing path after -o".to_string())?,
                );
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unrecognized flag `{flag}` for `noesis lens`"));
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

    let path =
        path.ok_or_else(|| "missing <module.noe|module.noeb> for `noesis lens`".to_string())?;
    let raw = fs::read(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;

    if v2 {
        let rendered = match format {
            "pseudo" | "pseudocode" => {
                let text = std::str::from_utf8(&raw)
                    .map_err(|e| format!("pseudocode decompiler requires UTF-8 `.noe`: {e}"))?;
                decompile_source_to_pseudocode(text).map_err(|e| e.to_string())?
            }
            "json" | "text" => {
                let cert =
                    generate_audit_certificate_from_bytes(&raw).map_err(|e| e.to_string())?;
                if sign {
                    let seed: [u8; 32] = csprng::random_bytes()
                        .map_err(|e| format!("failed to generate Ed25519 signing seed: {e}"))?;
                    let signed = sign_certificate(&cert, &seed);
                    render_signed_certificate_json(&signed)
                } else {
                    render_certificate_json_pretty(&cert)
                }
            }
            "html" => {
                let cert =
                    generate_audit_certificate_from_bytes(&raw).map_err(|e| e.to_string())?;
                if sign {
                    let seed: [u8; 32] = csprng::random_bytes()
                        .map_err(|e| format!("failed to generate Ed25519 signing seed: {e}"))?;
                    let signed = sign_certificate(&cert, &seed);
                    render_signed_certificate_html(&signed)
                } else {
                    render_certificate_html(&cert)
                }
            }
            other => {
                return Err(format!(
                    "unsupported --format `{other}` (expected `text`, `json`, `html`, or `pseudo`)"
                ));
            }
        };
        if let Some(dest) = out_path {
            fs::write(dest, &rendered).map_err(|e| format!("failed to write `{dest}`: {e}"))?;
            println!(
                "wrote lens v2 ({format}) -> `{dest}` ({} B)",
                rendered.len()
            );
        } else {
            print!("{rendered}");
            if !rendered.ends_with('\n') {
                println!();
            }
        }
        return Ok(());
    }

    if raw.starts_with(NOEB_V2_MAGIC) {
        let nir = decode_noeb_v2(&raw).map_err(|e| e.to_string())?;
        print!("{}", render_nir_lens_report(&nir));
        return Ok(());
    }
    if !raw.starts_with(b"NOE\x01") {
        if let Ok(text) = std::str::from_utf8(&raw) {
            let (prepared, line_map, _) = prepare_sys_source(text, Some(path))?;
            if is_sys_dialect(&prepared) {
                let sys_mod = parse_sys_noe(&prepared)
                    .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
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

fn cmd_skills(args: &[String]) -> Result<(), String> {
    if args.first().map(String::as_str) == Some("install") {
        let mut target_dir: Option<&str> = None;
        let mut agent = SkillAgent::All;
        let mut i = 1usize;
        while i < args.len() {
            match args[i].as_str() {
                "-h" | "--help" => {
                    eprintln!(
                        "usage: noesis skills install [target_dir] [--agent all|claude|codex|cursor|antigravity]"
                    );
                    return Ok(());
                }
                "--agent" | "-a" => {
                    i += 1;
                    let val = args.get(i).ok_or_else(|| {
                        "missing value after --agent (expected `all`, `claude`, `codex`, `cursor`, or `antigravity`)"
                            .to_string()
                    })?;
                    agent = SkillAgent::parse(val)?;
                }
                arg if arg.starts_with("--agent=") => {
                    agent = SkillAgent::parse(&arg["--agent=".len()..])?;
                }
                flag if flag.starts_with('-') => {
                    return Err(format!(
                        "unrecognized flag `{flag}` for `noesis skills install`"
                    ));
                }
                pos => {
                    if target_dir.is_some() {
                        return Err(format!("unexpected argument `{pos}`"));
                    }
                    target_dir = Some(pos);
                }
            }
            i += 1;
        }
        let dir = Path::new(target_dir.unwrap_or("."));
        let installed = install_skills(dir, agent)?;
        for item in &installed {
            println!(
                "installed [{}] -> {} ({} B)",
                item.agent,
                item.path.display(),
                item.bytes
            );
        }
        return Ok(());
    }

    let mut format = SkillFormat::Md;
    let mut agent: Option<SkillAgent> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "usage:\n\
                     \x20 noesis skills [--format md|compact|json] [--agent all|claude|codex|cursor|antigravity]\n\
                     \x20 noesis skills install [target_dir] [--agent all|claude|codex|cursor|antigravity]"
                );
                return Ok(());
            }
            "--format" | "-f" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    "missing value after --format (expected `md`, `compact`, or `json`)".to_string()
                })?;
                format = SkillFormat::parse(val)?;
            }
            arg if arg.starts_with("--format=") => {
                format = SkillFormat::parse(&arg["--format=".len()..])?;
            }
            "--agent" | "-a" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    "missing value after --agent (expected `all`, `claude`, `codex`, `cursor`, or `antigravity`)"
                        .to_string()
                })?;
                agent = Some(SkillAgent::parse(val)?);
            }
            arg if arg.starts_with("--agent=") => {
                agent = Some(SkillAgent::parse(&arg["--agent=".len()..])?);
            }
            other => {
                return Err(format!(
                    "unrecognized argument `{other}` (usage: noesis skills [--format md|compact|json] | noesis skills install [dir] [--agent ...])"
                ));
            }
        }
        i += 1;
    }

    let rendered = render_skills(format, agent);
    if rendered.ends_with('\n') {
        print!("{rendered}");
    } else {
        println!("{rendered}");
    }
    Ok(())
}

fn cmd_mcp(args: &[String]) -> Result<(), String> {
    if let Some(arg) = args.first() {
        match arg.as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "usage: noesis mcp\n\
                     Runs the built-in MCP 2024-11-05 JSON-RPC 2.0 server over stdin/stdout\n\
                     (supports both newline-delimited JSON-RPC and Content-Length framed stdio)."
                );
                return Ok(());
            }
            other => {
                return Err(format!(
                    "unrecognized argument `{other}` for `noesis mcp` (expected no arguments; communicates over stdio)"
                ));
            }
        }
    }
    run_stdio_server().map_err(|e| format!("MCP stdio server error: {e}"))
}

fn cmd_tune(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: noesis tune <module.noe|module.noeb> --dataset <file.json> [-o <tuned.noeb|.noe>] [--strategy autodiff|cmaes|hybrid] [--iters N] [--seed S]"
                .to_string(),
        );
    }

    let mut module_path: Option<&str> = None;
    let mut dataset_path: Option<&str> = None;
    let mut out_path: Option<&str> = None;
    let mut strategy = TuneStrategy::Hybrid;
    let mut iters: Option<usize> = None;
    let mut seed: Option<u64> = None;
    let mut emit_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "usage: noesis tune <module.noe|module.noeb> --dataset <file.json> [-o <tuned.noeb|.noe>] [--strategy autodiff|cmaes|hybrid] [--iters N] [--seed S] [--json]"
                );
                return Ok(());
            }
            "--dataset" | "-d" => {
                i += 1;
                dataset_path = Some(
                    args.get(i)
                        .ok_or_else(|| "missing path after --dataset".to_string())?,
                );
            }
            arg if arg.starts_with("--dataset=") => {
                dataset_path = Some(&arg["--dataset=".len()..]);
            }
            "-o" | "--output" => {
                i += 1;
                out_path = Some(
                    args.get(i)
                        .ok_or_else(|| "missing path after -o".to_string())?,
                );
            }
            arg if arg.starts_with("--output=") => {
                out_path = Some(&arg["--output=".len()..]);
            }
            "--strategy" | "-s" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    "missing value after --strategy (expected `autodiff`, `cmaes`, or `hybrid`)"
                        .to_string()
                })?;
                strategy = parse_tune_strategy(val)?;
            }
            arg if arg.starts_with("--strategy=") => {
                strategy = parse_tune_strategy(&arg["--strategy=".len()..])?;
            }
            "--iters" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing integer after --iters".to_string())?;
                iters = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --iters value `{val}`"))?,
                );
            }
            arg if arg.starts_with("--iters=") => {
                let val = &arg["--iters=".len()..];
                iters = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --iters value `{val}`"))?,
                );
            }
            "--seed" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing integer after --seed".to_string())?;
                seed = Some(
                    val.parse::<u64>()
                        .map_err(|_| format!("invalid --seed value `{val}`"))?,
                );
            }
            arg if arg.starts_with("--seed=") => {
                let val = &arg["--seed=".len()..];
                seed = Some(
                    val.parse::<u64>()
                        .map_err(|_| format!("invalid --seed value `{val}`"))?,
                );
            }
            "--json" => {
                emit_json = true;
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unrecognized flag `{flag}` for `noesis tune`"));
            }
            pos => {
                if module_path.is_some() {
                    return Err(format!("unexpected argument `{pos}`"));
                }
                module_path = Some(pos);
            }
        }
        i += 1;
    }

    let module_path = module_path
        .ok_or_else(|| "missing <module.noe|module.noeb> path for `noesis tune`".to_string())?;
    let dataset_path = dataset_path
        .ok_or_else(|| "missing required `--dataset <file.json>` for `noesis tune`".to_string())?;

    let raw = fs::read(module_path).map_err(|e| format!("failed to read `{module_path}`: {e}"))?;
    let nir = if raw.starts_with(NOEB_V2_MAGIC) || raw.starts_with(b"NOE\x01") {
        load_nir_bytes(&raw)?
    } else {
        let src =
            String::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in `{module_path}`: {e}"))?;
        let (prepared, line_map, _) = prepare_sys_source(&src, Some(module_path))?;
        if is_sys_dialect(&prepared) {
            let sys_mod = parse_sys_noe(&prepared)
                .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
            verify_sys_module(&sys_mod)
                .map_err(|e| remap_err_if_n3(e.to_string(), line_map.as_deref()))?;
            lower_n2_module(&sys_mod)?
        } else {
            let n1_mod = parse_noe(&src).map_err(|e| e.to_string())?;
            lower_n1_module(&n1_mod)?
        }
    };

    let ds_text = fs::read_to_string(dataset_path)
        .map_err(|e| format!("failed to read dataset `{dataset_path}`: {e}"))?;
    let ds_json = parse_json(&ds_text)
        .map_err(|e| format!("failed to parse dataset `{dataset_path}`: {e}"))?;
    let dataset = parse_dataset_json(&ds_json)?;

    let mut config = TuneConfig::default();
    apply_tune_overrides(&mut config, strategy, iters, seed);

    let res = tune_module(&nir, &dataset, &config).map_err(|e| e.to_string())?;
    let noeb_bytes = emit_tuned_noeb_v2(&res.tuned_module);
    let blake3 = res.tuned_module.structural_hash_hex();

    if let Some(dest) = out_path {
        if dest.ends_with(".noe") {
            let text = emit_tuned_n1_noe(&res.tuned_module)?;
            fs::write(dest, format!("{text}\n"))
                .map_err(|e| format!("failed to write `{dest}`: {e}"))?;
        } else {
            fs::write(dest, &noeb_bytes).map_err(|e| format!("failed to write `{dest}`: {e}"))?;
        }
    }

    if emit_json {
        let summary = JsonValue::object([
            ("ok", JsonValue::Bool(true)),
            ("method", JsonValue::from(res.method.name())),
            ("initial_loss", JsonValue::from(res.initial_loss)),
            ("final_loss", JsonValue::from(res.final_loss)),
            ("evals", JsonValue::from(res.evals)),
            ("elapsed_ms", JsonValue::from(res.elapsed_ms)),
            ("param_count", JsonValue::from(res.tuned_params.len())),
            ("noeb_bytes", JsonValue::from(noeb_bytes.len())),
            ("blake3", JsonValue::from(blake3)),
            (
                "output_path",
                out_path.map(JsonValue::from).unwrap_or(JsonValue::Null),
            ),
        ]);
        println!("{}", summary.to_json_string());
    } else if let Some(dest) = out_path {
        println!(
            "tuned `{module_path}` -> `{dest}` (method={}, loss={:.6e} -> {:.6e}, evals={}, elapsed_ms={}, blake3={})",
            res.method.name(),
            res.initial_loss,
            res.final_loss,
            res.evals,
            res.elapsed_ms,
            blake3
        );
    } else {
        println!(
            "tuned `{module_path}` (method={}, loss={:.6e} -> {:.6e}, evals={}, elapsed_ms={}, noeb_bytes={}, blake3={})",
            res.method.name(),
            res.initial_loss,
            res.final_loss,
            res.evals,
            res.elapsed_ms,
            noeb_bytes.len(),
            blake3
        );
    }
    Ok(())
}

fn cmd_bind(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: noesis bind <module.noe|module.noeb> --lang rust|python|node|c|wasm|ts -o <out_dir> [--name <pkg>] [--version <v>] [--prefix <sym_prefix>]"
                .to_string(),
        );
    }
    let mut input_path: Option<&str> = None;
    let mut lang: Option<BindTarget> = None;
    let mut out_dir: Option<&str> = None;
    let mut pkg_name: Option<String> = None;
    let mut version: Option<String> = None;
    let mut prefix: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "usage: noesis bind <module.noe|module.noeb> --lang rust|python|node|c|wasm|ts -o <out_dir> [--name <pkg>] [--version <v>] [--prefix <sym_prefix>]"
                );
                return Ok(());
            }
            "--lang" | "--target" | "-l" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    "missing value after --lang (expected `rust`, `python`, `node`, `c`, or `wasm`)"
                        .to_string()
                })?;
                lang = Some(BindTarget::parse(val).ok_or_else(|| {
                    format!(
                        "unsupported --lang `{val}` (expected `rust`, `python`, `node`, `c`, or `wasm`)"
                    )
                })?);
            }
            arg if arg.starts_with("--lang=") => {
                let val = &arg["--lang=".len()..];
                lang = Some(
                    BindTarget::parse(val).ok_or_else(|| format!("unsupported --lang `{val}`"))?,
                );
            }
            "-o" | "--out-dir" | "--output" => {
                i += 1;
                out_dir = Some(
                    args.get(i)
                        .ok_or_else(|| "missing directory path after -o".to_string())?,
                );
            }
            "--name" => {
                i += 1;
                pkg_name = Some(
                    args.get(i)
                        .ok_or_else(|| "missing package name after --name".to_string())?
                        .clone(),
                );
            }
            "--version" => {
                i += 1;
                version = Some(
                    args.get(i)
                        .ok_or_else(|| "missing version after --version".to_string())?
                        .clone(),
                );
            }
            "--prefix" => {
                i += 1;
                prefix = Some(
                    args.get(i)
                        .ok_or_else(|| "missing prefix after --prefix".to_string())?
                        .clone(),
                );
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unrecognized flag `{flag}` for `noesis bind`"));
            }
            pos => {
                if input_path.is_some() {
                    return Err(format!("unexpected argument `{pos}`"));
                }
                input_path = Some(pos);
            }
        }
        i += 1;
    }

    let input = input_path
        .ok_or_else(|| "missing <module.noe|module.noeb> for `noesis bind`".to_string())?;
    let target =
        lang.ok_or_else(|| "missing required `--lang rust|python|node|c|wasm|ts`".to_string())?;
    let out_dir = out_dir.ok_or_else(|| "missing required `-o <out_dir>`".to_string())?;
    let derived_name = pkg_name.unwrap_or_else(|| {
        Path::new(input)
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("noesis_pkg")
            .to_string()
    });
    let mut opts = BindOptions::new(target, derived_name, out_dir);
    if let Some(v) = version {
        opts = opts.with_version(v);
    }
    if let Some(p) = prefix {
        opts = opts.with_symbol_prefix(p);
    }
    let set =
        generate_binding_package_from_file(Path::new(input), &opts).map_err(|e| e.to_string())?;
    println!(
        "bound `{input}` -> `{}` (target={}, files={}, blake3={})",
        set.out_dir.display(),
        set.target,
        set.files.len(),
        set.module_blake3_hex
    );
    Ok(())
}

fn cmd_test(args: &[String]) -> Result<(), CliError> {
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut cfg = TestRunnerConfig::default();
    let mut emit_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!("usage: noesis test [paths...] [--filter <substr>] [--jobs N] [--json]");
                return Ok(());
            }
            "--filter" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value after --filter".to_string())?;
                cfg.filter = Some(val.clone());
            }
            "--jobs" | "-j" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing integer after --jobs".to_string())?;
                cfg.jobs = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --jobs value `{val}`"))?;
            }
            "--json" => emit_json = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::Message(format!(
                    "unrecognized flag `{flag}` for `noesis test`"
                )));
            }
            pos => paths.push(PathBuf::from(pos)),
        }
        i += 1;
    }

    if paths.is_empty() {
        paths.push(PathBuf::from("."));
    }
    let report = run_tests_in_paths(&paths, &cfg).map_err(|e| e.to_string())?;
    if emit_json {
        println!("{}", report.to_json_string());
    } else {
        print!("{}", report.render_human());
    }
    if report.ok {
        Ok(())
    } else {
        Err(CliError::SilentExit(1))
    }
}

fn cmd_bench(args: &[String]) -> Result<(), CliError> {
    if args.is_empty() {
        return Err(CliError::Message(
            "usage: noesis bench <module.noe> [--backend jit|llvm] [--warmup N] [--iters N] [--save-baseline f.json] [--compare f.json] [--json]"
                .to_string(),
        ));
    }
    let mut path: Option<&str> = None;
    let mut cfg = BenchConfig::default();
    let mut save_path: Option<&str> = None;
    let mut compare_path: Option<&str> = None;
    let mut emit_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "usage: noesis bench <module.noe> [--backend jit|llvm] [--warmup N] [--iters N] [--save-baseline f.json] [--compare f.json] [--json]"
                );
                return Ok(());
            }
            "--backend" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value after --backend (jit|llvm)".to_string())?;
                cfg.backend = BenchBackend::parse(val).ok_or_else(|| {
                    format!("invalid --backend `{val}` (expected `jit` or `llvm`)")
                })?;
            }
            "--warmup" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing integer after --warmup".to_string())?;
                cfg.warmup_iters = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warmup `{val}`"))?;
            }
            "--iters" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing integer after --iters".to_string())?;
                cfg.sample_iters = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters `{val}`"))?;
            }
            "--save-baseline" => {
                i += 1;
                save_path = Some(
                    args.get(i)
                        .ok_or_else(|| "missing path after --save-baseline".to_string())?,
                );
            }
            "--compare" => {
                i += 1;
                compare_path = Some(
                    args.get(i)
                        .ok_or_else(|| "missing path after --compare".to_string())?,
                );
            }
            "--json" => emit_json = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::Message(format!(
                    "unrecognized flag `{flag}` for `noesis bench`"
                )));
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

    let path = path.ok_or_else(|| "missing <module.noe> for `noesis bench`".to_string())?;
    let src = fs::read_to_string(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let report = bench_source_suite(path, &src, &cfg).map_err(|e| e.to_string())?;

    if let Some(save_dest) = save_path {
        save_baseline(Path::new(save_dest), &report, path).map_err(|e| e.to_string())?;
    }

    if let Some(cmp_src) = compare_path {
        let base = load_baseline(Path::new(cmp_src)).map_err(|e| e.to_string())?;
        let diff = compare_against_baseline(&report, &base, 5.0);
        if emit_json {
            println!("{}", diff.to_json_string());
        } else {
            print!("{}", report.render_human());
            print!("{}", diff.render_human(false));
        }
        if diff.has_regressions() {
            return Err(CliError::SilentExit(1));
        }
        return Ok(());
    }

    if emit_json {
        println!("{}", report.to_json_string());
    } else {
        print!("{}", report.render_human());
    }
    Ok(())
}

fn cmd_fmt(args: &[String]) -> Result<(), CliError> {
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut check_only = false;

    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                eprintln!("usage: noesis fmt [paths...] [--check]");
                return Ok(());
            }
            "--check" => check_only = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::Message(format!(
                    "unrecognized flag `{flag}` for `noesis fmt`"
                )));
            }
            pos => paths.push(PathBuf::from(pos)),
        }
    }

    if paths.is_empty() {
        paths.push(PathBuf::from("."));
    }
    let files = discover_noe_files(&paths).map_err(|e| e.to_string())?;
    let mut unformatted = 0usize;
    for file in &files {
        let res = format_file(file, check_only).map_err(|e| e.to_string())?;
        if res.changed {
            unformatted += 1;
            if check_only {
                eprintln!("needs formatting: {}", file.display());
            } else {
                println!(
                    "formatted {} (BLAKE3 preserved: {})",
                    file.display(),
                    res.blake3_hash_hex
                );
            }
        }
    }
    if check_only && unformatted > 0 {
        return Err(CliError::SilentExit(1));
    }
    Ok(())
}

fn cmd_matrix(args: &[String]) -> Result<(), CliError> {
    if args.is_empty() {
        return Err(CliError::Message(
            "usage: noesis matrix <module.noe> [--json]".to_string(),
        ));
    }
    let mut path: Option<&str> = None;
    let mut emit_json = false;
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                eprintln!("usage: noesis matrix <module.noe> [--json]");
                return Ok(());
            }
            "--json" => emit_json = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::Message(format!(
                    "unrecognized flag `{flag}` for `noesis matrix`"
                )));
            }
            pos => {
                if path.is_some() {
                    return Err(CliError::Message(format!("unexpected argument `{pos}`")));
                }
                path = Some(pos);
            }
        }
    }
    let path = path.ok_or_else(|| "missing <module.noe> for `noesis matrix`".to_string())?;
    let path = Path::new(path);
    let nir = lower_matrix_file_to_nir(path).map_err(|e| e.to_string())?;
    let mut cfg = MatrixConfig::all_tier1();
    cfg.module_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("noesis_module")
        .to_string();
    let report = run_tier1_matrix_nir(&nir, &cfg).map_err(|e| e.to_string())?;
    if emit_json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_markdown());
    }
    if report.all_passed() {
        Ok(())
    } else {
        Err(CliError::SilentExit(1))
    }
}

fn cmd_web(args: &[String]) -> Result<(), String> {
    use noesis::web::{
        bench_web_project, build_web_project, init_web_project, WebBuildOptions, WebDevServer,
        WebServer, WebServerOptions,
    };
    use std::net::{Ipv4Addr, SocketAddrV4};

    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        eprintln!(
            "usage:\n  \
             noesis web init  [dir]\n  \
             noesis web build [dir] [--out dist] [--no-minify] [--no-gzip] [--native-so] [--json]\n  \
             noesis web dev   [dir] [--host 127.0.0.1] [--port 3000]\n  \
             noesis web serve [dir] [--dist dist] [--data-dir data] [--cors *] [--rate-limit rps] [--host 127.0.0.1] [--port 8080]\n  \
             noesis web bench [dir] [--requests 2000] [--json]"
        );
        return Ok(());
    }

    match args[0].as_str() {
        "init" => {
            let dir = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            init_web_project(&dir)?;
            println!(
                "Initialized Noesis Web full-stack project in `{}`",
                dir.display()
            );
            println!(
                "  Next: noesis web dev {}  |  noesis web build {}",
                dir.display(),
                dir.display()
            );
            Ok(())
        }
        "build" => {
            let mut project_dir = PathBuf::from(".");
            let mut out_dir: Option<PathBuf> = None;
            let mut minify = true;
            let mut gzip = true;
            let mut emit_native_so = false;
            let mut emit_json = false;
            let mut pos_seen = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" | "-o" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--out requires a directory path".to_string());
                        }
                        out_dir = Some(PathBuf::from(&args[i]));
                    }
                    "--no-minify" => minify = false,
                    "--no-gzip" => gzip = false,
                    "--native-so" => emit_native_so = true,
                    "--json" => emit_json = true,
                    flag if flag.starts_with('-') => {
                        return Err(format!("unrecognized flag `{flag}` for `noesis web build`"));
                    }
                    pos => {
                        if pos_seen {
                            return Err(format!("unexpected argument `{pos}`"));
                        }
                        project_dir = PathBuf::from(pos);
                        pos_seen = true;
                    }
                }
                i += 1;
            }
            let out_dir = out_dir.unwrap_or_else(|| project_dir.join("dist"));
            let rep = build_web_project(&WebBuildOptions {
                project_dir,
                out_dir: out_dir.clone(),
                minify,
                gzip,
                emit_native_so,
            })?;
            if emit_json {
                let css_json = match &rep.frontend.css_bundle_path {
                    Some(c) => format!("\"{}\"", escape_json_str(c)),
                    None => "null".to_string(),
                };
                println!(
                    "{{\"ok\":true,\"total_us\":{},\"frontend_us\":{},\"routes_compile_us\":{},\"js_modules\":{},\"css_files\":{},\"js_bundle_path\":\"{}\",\"css_bundle_path\":{},\"js_raw_bytes\":{},\"js_gzip_bytes\":{},\"routes_compiled\":{},\"native_so_count\":{}}}",
                    rep.total_us,
                    rep.frontend.total_us,
                    rep.routes_compile_us,
                    rep.frontend.js_modules_bundled,
                    rep.frontend.css_files_bundled,
                    escape_json_str(&rep.frontend.js_bundle_path),
                    css_json,
                    rep.frontend.js_raw_bytes,
                    rep.frontend.js_gzip_bytes,
                    rep.routes_compiled,
                    rep.native_so_files.len(),
                );
            } else {
                println!(
                    "noesis web build complete in {:.3} ms ({} us)",
                    rep.total_us as f64 / 1000.0,
                    rep.total_us
                );
                println!(
                    "  frontend : {} JS/TS modules -> /{} ({} B raw, {} B gzip)",
                    rep.frontend.js_modules_bundled,
                    rep.frontend.js_bundle_path,
                    rep.frontend.js_raw_bytes,
                    rep.frontend.js_gzip_bytes
                );
                if let Some(css) = &rep.frontend.css_bundle_path {
                    println!(
                        "  styles   : {} CSS files -> /{} ({} B raw, {} B gzip)",
                        rep.frontend.css_files_bundled,
                        css,
                        rep.frontend.css_raw_bytes,
                        rep.frontend.css_gzip_bytes
                    );
                }
                println!(
                    "  routes   : {} !N3 native routes compiled in {:.3} ms ({} Zero-LLVM .so emitted)",
                    rep.routes_compiled,
                    rep.routes_compile_us as f64 / 1000.0,
                    rep.native_so_files.len()
                );
                println!("  output   : {}", out_dir.display());
            }
            Ok(())
        }
        "dev" => {
            let mut project_dir = PathBuf::from(".");
            let mut host = Ipv4Addr::LOCALHOST;
            let mut port: u16 = 3000;
            let mut pos_seen = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--host" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--host requires an IPv4 address".to_string());
                        }
                        host = args[i]
                            .parse::<Ipv4Addr>()
                            .map_err(|e| format!("invalid --host `{}`: {e}", args[i]))?;
                    }
                    "--port" | "-p" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--port requires a u16 port".to_string());
                        }
                        port = args[i]
                            .parse::<u16>()
                            .map_err(|e| format!("invalid --port `{}`: {e}", args[i]))?;
                    }
                    flag if flag.starts_with('-') => {
                        return Err(format!("unrecognized flag `{flag}` for `noesis web dev`"));
                    }
                    pos => {
                        if pos_seen {
                            return Err(format!("unexpected argument `{pos}`"));
                        }
                        project_dir = PathBuf::from(pos);
                        pos_seen = true;
                    }
                }
                i += 1;
            }
            let dev = WebDevServer::start(&project_dir, SocketAddrV4::new(host, port))?;
            println!(
                "noesis web dev listening on http://{} (live HMR + !N3 hot-reload active; Ctrl+C to stop)",
                dev.local_addr()
            );
            loop {
                std::thread::sleep(std::time::Duration::from_secs(3600));
            }
        }
        "serve" => {
            let mut project_dir = PathBuf::from(".");
            let mut dist_dir: Option<PathBuf> = None;
            let mut data_dir: Option<PathBuf> = None;
            let mut cors_allow_origin: Option<String> = None;
            let mut rate_limit_rps: Option<u32> = None;
            let mut host = Ipv4Addr::LOCALHOST;
            let mut port: u16 = 8080;
            let mut pos_seen = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--dist" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--dist requires a directory path".to_string());
                        }
                        dist_dir = Some(PathBuf::from(&args[i]));
                    }
                    "--data-dir" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--data-dir requires a directory path".to_string());
                        }
                        data_dir = Some(PathBuf::from(&args[i]));
                    }
                    "--cors" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--cors requires an origin (e.g. `*`)".to_string());
                        }
                        cors_allow_origin = Some(args[i].clone());
                    }
                    "--rate-limit" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--rate-limit requires a requests/sec integer".to_string());
                        }
                        let rps = args[i]
                            .parse::<u32>()
                            .map_err(|e| format!("invalid --rate-limit `{}`: {e}", args[i]))?;
                        rate_limit_rps = Some(rps);
                    }
                    "--host" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--host requires an IPv4 address".to_string());
                        }
                        host = args[i]
                            .parse::<Ipv4Addr>()
                            .map_err(|e| format!("invalid --host `{}`: {e}", args[i]))?;
                    }
                    "--port" | "-p" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--port requires a u16 port".to_string());
                        }
                        port = args[i]
                            .parse::<u16>()
                            .map_err(|e| format!("invalid --port `{}`: {e}", args[i]))?;
                    }
                    flag if flag.starts_with('-') => {
                        return Err(format!("unrecognized flag `{flag}` for `noesis web serve`"));
                    }
                    pos => {
                        if pos_seen {
                            return Err(format!("unexpected argument `{pos}`"));
                        }
                        project_dir = PathBuf::from(pos);
                        pos_seen = true;
                    }
                }
                i += 1;
            }
            let dist_dir = dist_dir.unwrap_or_else(|| project_dir.join("dist"));
            let opts = WebServerOptions {
                data_dir,
                cors_allow_origin,
                rate_limit_rps,
                ..WebServerOptions::default()
            };
            let server = WebServer::from_project_with_options(
                &project_dir,
                &dist_dir,
                SocketAddrV4::new(host, port),
                opts,
            )?;
            let addr = server.local_addr();
            let routes_loaded = server.routes_loaded;
            let assets_loaded = server.assets_loaded;
            let _handle = server.start().map_err(|e| e.to_string())?;
            println!(
                "noesis web serve listening on http://{addr} ({routes_loaded} !N3 routes, {assets_loaded} static assets, persistent NoesisKV /api/kv enabled)"
            );
            loop {
                std::thread::sleep(std::time::Duration::from_secs(3600));
            }
        }
        "bench" => {
            let mut project_dir = PathBuf::from(".");
            let mut requests: usize = 2000;
            let mut emit_json = false;
            let mut pos_seen = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--requests" | "-n" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--requests requires an integer".to_string());
                        }
                        requests = args[i]
                            .parse::<usize>()
                            .map_err(|e| format!("invalid --requests `{}`: {e}", args[i]))?;
                    }
                    "--json" => emit_json = true,
                    flag if flag.starts_with('-') => {
                        return Err(format!("unrecognized flag `{flag}` for `noesis web bench`"));
                    }
                    pos => {
                        if pos_seen {
                            return Err(format!("unexpected argument `{pos}`"));
                        }
                        project_dir = PathBuf::from(pos);
                        pos_seen = true;
                    }
                }
                i += 1;
            }
            let r = bench_web_project(&project_dir, requests)?;
            if emit_json {
                println!(
                    "{{\"cold_build_us\":{},\"frontend_build_us\":{},\"routes_compile_us\":{},\"js_raw_bytes\":{},\"js_gzip_bytes\":{},\"requests\":{},\"n3_api_qps\":{:.1},\"n3_api_p50_us\":{},\"n3_api_p99_us\":{},\"static_gzip_qps\":{:.1},\"static_gzip_p50_us\":{},\"static_gzip_p99_us\":{},\"kv_get_qps\":{:.1},\"kv_get_p50_us\":{},\"kv_get_p99_us\":{}}}",
                    r.cold_build_us,
                    r.frontend_build_us,
                    r.routes_compile_us,
                    r.js_raw_bytes,
                    r.js_gzip_bytes,
                    r.requests_per_bench,
                    r.n3_api_qps,
                    r.n3_api_p50_us,
                    r.n3_api_p99_us,
                    r.static_gzip_qps,
                    r.static_gzip_p50_us,
                    r.static_gzip_p99_us,
                    r.kv_get_qps,
                    r.kv_get_p50_us,
                    r.kv_get_p99_us,
                );
            } else {
                println!(
                    "Noesis Web Empirical Benchmark ({} requests/workload)",
                    r.requests_per_bench
                );
                println!(
                    "  Cold Full-Stack Build : {:.3} ms ({} us | frontend {} us, !N3 routes {} us)",
                    r.cold_build_us as f64 / 1000.0,
                    r.cold_build_us,
                    r.frontend_build_us,
                    r.routes_compile_us
                );
                println!(
                    "  JS Bundle Size        : {} B raw -> {} B gzip",
                    r.js_raw_bytes, r.js_gzip_bytes
                );
                println!(
                    "  !N3 Native API Route  : {:.0} req/s (p50 {} us, p99 {} us)",
                    r.n3_api_qps, r.n3_api_p50_us, r.n3_api_p99_us
                );
                println!(
                    "  Gzip Static Asset     : {:.0} req/s (p50 {} us, p99 {} us)",
                    r.static_gzip_qps, r.static_gzip_p50_us, r.static_gzip_p99_us
                );
                println!(
                    "  Persistent NoesisKV   : {:.0} req/s (p50 {} us, p99 {} us)",
                    r.kv_get_qps, r.kv_get_p50_us, r.kv_get_p99_us
                );
            }
            Ok(())
        }
        other => Err(format!(
            "unknown `noesis web` subcommand `{other}` (expected init|build|dev|serve|bench)"
        )),
    }
}
