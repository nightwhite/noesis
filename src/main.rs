use std::env;
use std::fs;
use std::process;

use noesis::{
    decode_binary, emit_noe, encode_binary, load_module_bytes, parse_noe, render_lens_report,
    NoesisVm, Value,
};

fn print_usage() {
    eprintln!(
        "Noesis (Νόησις) v0.1.0 — AI-Native Zero-Human-Readability Language Runtime\n\
         \n\
         USAGE:\n\
         \x20 noesis run <module.noe|module.noeb> [--input f0,f1,...] [--trace] [--fuel N]\n\
         \x20 noesis pack <input.noe> -o <output.noeb>\n\
         \x20 noesis unpack <input.noeb> [-o <output.noe>]\n\
         \x20 noesis lens <module.noe|module.noeb>\n"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    if let Err(err) = dispatch(&args) {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn dispatch(args: &[String]) -> Result<(), String> {
    match args[0].as_str() {
        "run" => cmd_run(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "unpack" => cmd_unpack(&args[1..]),
        "lens" => cmd_lens(&args[1..]),
        other => Err(format!(
            "unknown subcommand `{other}` (try `noesis --help`)"
        )),
    }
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
        return Err("usage: noesis pack <input.noe> -o <output.noeb>".to_string());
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
    let out_path = out_path.ok_or_else(|| "missing `-o <output.noeb>`".to_string())?;

    let src =
        fs::read_to_string(in_path).map_err(|e| format!("failed to read `{in_path}`: {e}"))?;
    let module = parse_noe(&src).map_err(|e| e.to_string())?;
    let canonical = emit_noe(&module);
    let packed = encode_binary(&module);

    fs::write(out_path, &packed).map_err(|e| format!("failed to write `{out_path}`: {e}"))?;

    println!(
        "packed `{in_path}` -> `{out_path}`: {} B (.noe canonical) -> {} B (.noeb capsule, {:.1}% reduction, {} logic tokens)",
        canonical.len(),
        packed.len(),
        (1.0 - (packed.len() as f64 / canonical.len().max(1) as f64)) * 100.0,
        module.logic_token_count()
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
