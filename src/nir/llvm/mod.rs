//! Tier-2 Direct `NIR -> LLVM 18 IR` Backend & Multi-Target Native Linker.
//!
//! Compiles unified, mid-end-optimized [`crate::nir::NirModule`] directly into
//! LLVM 18 opaque-pointer IR (`.ll`) and native/cross machine code (`x86_64`,
//! `aarch64`, `wasm32-simd128`, `no_std`) with **ZERO C intermediary** and
//! **ZERO external Cargo dependencies**.

pub mod abi;
pub mod driver;
pub mod emit;
pub(crate) mod executable;
pub mod helpers;
pub(crate) mod provenance;
#[cfg(all(
    test,
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod sealed;
pub mod target;

pub use driver::{compile_nir_llvm, detect_archiver, detect_llvm_clang, LlvmBuildOutput};
pub use emit::{emit_llvm_ir, emit_llvm_ir_detailed, LlvmBuildOptions, LlvmEmitOutput, LlvmError};
pub use target::{CrateType, TargetSpec, TargetTriple};
