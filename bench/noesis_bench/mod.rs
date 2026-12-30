//! `Noesis-Bench`: Public 10-Task × 5-LLM Systems Evaluation Suite vs. Safe Rust.
//!
//! Zero external Cargo dependencies. Shared by `examples/noesis_bench.rs` (CLI runner)
//! and `tests/noesis_bench.rs` (comprehensive integration & parity verification suite).

#[allow(dead_code)]
pub mod harness;
#[allow(dead_code)]
pub mod leaderboard;
#[allow(dead_code)]
pub mod tasks;
#[allow(dead_code)]
pub mod tokenizer;
