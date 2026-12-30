//! `Noesis-Bench` CLI Runner — 10-Task × 5-LLM Systems Evaluation Suite vs. Safe Rust.
//!
//! Usage:
//! ```bash
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example noesis_bench -- --write-leaderboard
//! cargo run --release --example noesis_bench -- --quick
//! cargo run --release --example noesis_bench -- --task ray_sphere --quick
//! cargo run --release --example noesis_bench -- --live --write-leaderboard
//! ```

#[path = "../bench/noesis_bench/mod.rs"]
mod noesis_bench;

use std::env;
use std::path::PathBuf;
use std::process;

use noesis_bench::harness::{run_full_harness, HarnessConfig};
use noesis_bench::leaderboard::{render_leaderboard_markdown, write_leaderboard_files};
use noesis_bench::tasks::TaskId;

fn print_usage() {
    eprintln!(
        "Noesis-Bench — 10-Task × 5-LLM Systems Evaluation Suite\n\n\
         USAGE:\n  \
           noesis_bench [OPTIONS]\n\n\
         OPTIONS:\n  \
           --write-leaderboard   Write bench/leaderboard/LEADERBOARD.md and results.json\n  \
           --out-dir <DIR>       Override output directory for --write-leaderboard\n  \
           --quick               Run smaller workloads for fast local / CI checks\n  \
           --live                Enable live 5-LLM API trials for configured env vars\n  \
           --task <SLUG>         Run only one task (json_parser, swisstable, quicksort,\n                        \
                                 lz4_compress, hnsw_rerank, btree_lookup, ringbuffer,\n                        \
                                 ray_sphere, csv_scanner, dex_reflex)\n  \
           -h, --help            Print this help message"
    );
}

fn main() {
    let mut cfg = HarnessConfig::default();
    let mut write_leaderboard = false;
    let mut out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bench")
        .join("leaderboard");

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--write-leaderboard" => write_leaderboard = true,
            "--quick" => cfg.quick = true,
            "--live" => cfg.live_api = true,
            "--out-dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --out-dir requires a directory path");
                    process::exit(2);
                }
                out_dir = PathBuf::from(&args[i]);
            }
            "--task" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --task requires a task slug");
                    process::exit(2);
                }
                let Some(id) = TaskId::from_slug(&args[i]) else {
                    eprintln!("error: unknown task slug `{}`", args[i]);
                    print_usage();
                    process::exit(2);
                };
                cfg.task_filter = Some(id);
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

    let report = match run_full_harness(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Noesis-Bench failed: {e}");
            process::exit(1);
        }
    };

    println!("{}", render_leaderboard_markdown(&report));

    if write_leaderboard {
        match write_leaderboard_files(&report, &out_dir) {
            Ok((md_path, json_path)) => {
                eprintln!("Wrote leaderboard Markdown : {}", md_path.display());
                eprintln!("Wrote leaderboard JSON     : {}", json_path.display());
            }
            Err(e) => {
                eprintln!("error writing leaderboard files: {e}");
                process::exit(1);
            }
        }
    }
}
