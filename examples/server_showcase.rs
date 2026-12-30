//! Flagship Multi-Core Noesis HTTP/Vector-KV Server Showcase CLI (`M6/PR-5`, Issue #35).
//!
//! Usage:
//! ```bash
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example server_showcase -- --write-report
//! cargo run --release --example server_showcase -- --quick
//! ```

#[path = "../bench/server_showcase/mod.rs"]
mod server_showcase;

use std::env;
use std::path::PathBuf;
use std::process;

use server_showcase::{
    render_showcase_markdown, run_showcase_benchmark, write_showcase_report, ShowcaseConfig,
};

fn print_usage() {
    eprintln!(
        "Noesis Flagship Server Showcase — Multi-Core HTTP/JSON/SwissTable-KV/@Q8-Vector vs. Safe Rust\n\n\
         USAGE:\n  \
           server_showcase [OPTIONS]\n\n\
         OPTIONS:\n  \
           --write-report        Write bench/leaderboard/SERVER_SHOWCASE.md\n  \
           --out <PATH>          Override output Markdown file path\n  \
           --quick               Run compact workloads for fast local checks\n  \
           --connections <N>     Override concurrent keep-alive client connections\n  \
           --workers <N>         Override Noesis CompletionRing worker reactor count\n  \
           --parallel-rerank     Enable WorkStealingPool parallel fan-out on /vector/rerank\n  \
           -h, --help            Print this help message"
    );
}

fn main() {
    let mut cfg = ShowcaseConfig::default();
    let mut write_report = false;
    let mut out_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bench")
        .join("leaderboard")
        .join("SERVER_SHOWCASE.md");

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--write-report" => write_report = true,
            "--quick" => cfg = ShowcaseConfig::quick(),
            "--parallel-rerank" => cfg.parallel_rerank = true,
            "--out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --out requires a file path");
                    process::exit(2);
                }
                out_path = PathBuf::from(&args[i]);
            }
            "--connections" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --connections requires a positive integer");
                    process::exit(2);
                }
                match args[i].parse::<usize>() {
                    Ok(n) if n > 0 => {
                        cfg.connections = n;
                        cfg.sustained_connections = n;
                        cfg.sustained_requests_per_conn = 24_000usize.div_ceil(n);
                    }
                    _ => {
                        eprintln!("error: invalid --connections value `{}`", args[i]);
                        process::exit(2);
                    }
                }
            }
            "--workers" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --workers requires a positive integer");
                    process::exit(2);
                }
                match args[i].parse::<usize>() {
                    Ok(n) if n > 0 => cfg.server_workers = n,
                    _ => {
                        eprintln!("error: invalid --workers value `{}`", args[i]);
                        process::exit(2);
                    }
                }
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("error: unrecognized option `{other}`");
                print_usage();
                process::exit(2);
            }
        }
        i += 1;
    }

    let report = match run_showcase_benchmark(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("server_showcase failed: {e}");
            process::exit(1);
        }
    };

    let markdown = render_showcase_markdown(&report);
    println!("{markdown}");

    if write_report {
        if let Err(e) = write_showcase_report(&report, &out_path) {
            eprintln!("error writing {}: {e}", out_path.display());
            process::exit(1);
        }
        eprintln!(
            "Wrote flagship server showcase report: {}",
            out_path.display()
        );
    }
}
