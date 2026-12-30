//! Noesis `!N2` — General-Purpose Post-Human Systems Compiler Pipeline.
//!
//! Combines model-agnostic zero-shot SSA primitives, compile-time symbolic bounds
//! & linear alias proving, and native AVX-512/NEON machine-code compilation via LLVM/Clang.

pub mod ast;
pub mod codegen;
pub mod diag;
pub mod frontend;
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
pub use frontend::{
    compile_frontend_file, compile_frontend_to_sys, compile_frontend_to_sys_with_cfg,
    compile_frontend_with_cfg, compile_frontend_with_loader, compile_frontend_with_loader_and_cfg,
    lower_frontend_file, lower_frontend_source, lower_frontend_source_with_cfg,
    lower_frontend_source_with_loader, lower_frontend_source_with_loader_and_cfg,
    mangle_generic_name, CfgEnv, FrontendError, FrontendErrorKind, FsModuleLoader,
    MemoryModuleLoader, ModuleLoader, TypeConstraint, UTF8_ERR_BAD_CONT, UTF8_ERR_INVALID_LEAD,
    UTF8_ERR_OUT_OF_RANGE, UTF8_ERR_OVERLONG, UTF8_ERR_SURROGATE, UTF8_ERR_TRUNCATED,
};
pub use lens::render_sys_lens_report;
pub use mask::{emit_llm_prompt_card, emit_n2_gbnf};
pub use parser::{parse_sys_noe, SysParseError};
pub use prover::{verify_sys_module, FnProofSummary, ProofCertificate, ProofError};
