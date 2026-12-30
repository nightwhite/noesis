//! Data-Race-Free Work-Stealing Parallel Runtime & Explicit-Ordering Atomics (`M6/PR-1`).
//!
//! Zero external Cargo dependencies:
//! - [`deque`]: Pure-Rust Chase-Lev (2005) / Lê et al. (2013) lock-free work-stealing deque.
//! - [`pool`]: Multi-core [`WorkStealingPool`] with `par_for`, `par_reduce`, recursive `par_join`,
//!   and `extern "C"` C-ABI runtime shims + [`NoesisParallelVTable`].
//! - [`atomic`]: `atomic<u32>` / `atomic<u64>` with explicit [`MemOrder`] (`Relaxed`, `AcqRel`,
//!   `SeqCst`) and C-ABI helpers.
//! - [`verify`]: `!N2` parallel/atomic extension parser & compile-time data-race freedom verifier
//!   emitting structured `E3007` diagnostics.
//! - [`native`]: Native `clang-18 -O3 -march=native -shared` driver & RAII `dlopen` loader linking
//!   verified `!N2` kernels directly to the in-process Chase-Lev runtime.

pub mod atomic;
pub mod deque;
pub mod native;
pub mod pool;
pub mod verify;

pub use atomic::{
    atomic_cas, atomic_fetch_add, atomic_fetch_and, atomic_fetch_or, atomic_fetch_sub,
    atomic_fetch_xor, atomic_load, atomic_store, noesis_atomic_cas_u32, noesis_atomic_cas_u64,
    noesis_atomic_fetch_add_u32, noesis_atomic_fetch_add_u64, noesis_atomic_fetch_and_u32,
    noesis_atomic_fetch_and_u64, noesis_atomic_fetch_or_u32, noesis_atomic_fetch_or_u64,
    noesis_atomic_fetch_sub_u32, noesis_atomic_fetch_sub_u64, noesis_atomic_fetch_xor_u32,
    noesis_atomic_fetch_xor_u64, noesis_atomic_load_u32, noesis_atomic_load_u64,
    noesis_atomic_store_u32, noesis_atomic_store_u64, AtomicCell, MemOrder, NoesisAtomicU32,
    NoesisAtomicU64,
};
pub use deque::{new_deque, StealResult, Stealer, Worker};
pub use native::{
    compile_parallel_module_shared_lib, compile_parallel_shared_lib, emit_parallel_c_source,
    LoadedParallelLib, ParallelBuildArtifacts,
};
pub use pool::{
    noesis_parallel_vtable, noesis_rt_par_for, noesis_rt_par_join, noesis_rt_par_reduce_f32,
    noesis_rt_par_reduce_f64, noesis_rt_par_reduce_i64, noesis_rt_par_reduce_u64, with_active_pool,
    NoesisParallelVTable, ParForChunkFn, ParJoinBranchFn, ParReduceF32ChunkFn, ParReduceF64ChunkFn,
    ParReduceI64ChunkFn, ParReduceU64ChunkFn, ReduceOpTag, WorkStealingPool,
    NOESIS_PARALLEL_ABI_VERSION, NOESIS_PARALLEL_VTABLE,
};
pub use verify::{
    parse_and_verify_parallel, parse_parallel_module, verify_parallel_module, AtomicRmwOp,
    DataRaceKind, ParBinOp, ParCmpOp, ParFunction, ParOperand, ParParam, ParReduceOp, ParRhs,
    ParScalar, ParStmt, ParType, ParUnaryOp, ParallelDiagnostic, ParallelModule,
    ParallelProofCertificate,
};
