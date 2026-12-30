//! Noesis `!N2` — General-Purpose Post-Human Systems Compiler Pipeline.
//!
//! Combines model-agnostic zero-shot SSA primitives, compile-time symbolic bounds
//! & linear alias proving, and native AVX-512/NEON machine-code compilation via LLVM/Clang.

pub mod ast;
pub mod codegen;
pub mod diag;
pub mod lens;
pub mod mask;
pub mod parser;
pub mod prover;

pub use ast::{
    BinAluOp, CmpOp, Function, Operand, Param, ReduceKind, Rhs, ScalarType, SchemaDef, SchemaField,
    Stmt, SysModule, SysType, UnaryAluOp,
};
pub use codegen::{compile_shared_lib, emit_native_sources, NativeBuildArtifacts};
pub use diag::{check_source_report, escape_json_str, CheckReport, Diagnostic};
pub use lens::render_sys_lens_report;
pub use mask::{emit_llm_prompt_card, emit_n2_gbnf};
pub use parser::{parse_sys_noe, SysParseError};
pub use prover::{verify_sys_module, FnProofSummary, ProofCertificate, ProofError};
