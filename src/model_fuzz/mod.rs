//! Differential Soundness Fuzzer & SMT Equivalence Checker for Noesis Prover & Backends.
//!
//! Zero external Cargo dependencies — built purely in standard Rust:
//! - [`generator`]: Deterministic `SplitMix64` structure-aware `.noe` (`!N2` & `!N1`)
//!   program synthesizer and 12-family adversarial bounds/aliasing/ownership/contract mutator.
//! - [`differential`]: Multi-backend differential execution oracle comparing:
//!   1. Static Prover (`verify_sys_module`)
//!   2. Pure-Rust `!N2` Reference Interpreter (`SysRefInterp`) & `!N1` `NoesisVm` / `NirInterp`
//!   3. Unoptimized `NIR` -> Tier-1 `JitModule`
//!   4. E-Graph Superoptimized `NIR` (`optimize_nir_module`) -> Tier-1 `JitModule`
//!   5. Tier-2 Direct LLVM 18 IR (`compile_nir_llvm`, `-O3`)
//!   6. Real AddressSanitizer & UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`)
//!      on both Direct LLVM 18 IR (`sanitize_address`) and C11 (`emit_native_sources`)
//!   7. Stage-2 Self-Hosted `noesisc` compiler (`crate::selfhost::LoadedNoesisc`)
//! - [`smt_oracle`]: SMT-LIB2 (`QF_LIA` / `QF_NIA`) formula emitter for `OctagonDomain`,
//!   independent pure-Rust Fourier-Motzkin + exact integer branch-and-bound cross-verifier,
//!   and optional external `z3 -in` cross-check hook.

pub mod differential;
pub mod generator;
pub mod smt_oracle;

pub use differential::{
    AsanMode, AsanRunReport, BackendMismatch, DifferentialConfig, DifferentialOracle,
    DifferentialReport, ExecOutcome, FuzzArg, FuzzValue, N1DifferentialReport,
    Stage2DifferentialReport, SysRefInterp,
};
pub use generator::{
    AdversarialMutant, AdversarialMutation, GeneratedN1Program, GeneratedN2Program, N2ProgramKind,
    ProgramGenerator, SplitMix64,
};
pub use smt_oracle::{
    detect_z3, emit_smtlib2, fourier_motzkin_check, validate_smtlib2_syntax, FmResult,
    LatticeSoundnessReport, SmtConstraint, SmtCrossCheckReport, SmtOracle, SmtProblem, SmtQuery,
    SmtSoundnessViolation, Z3Outcome,
};
