//! Miri-Grade Dynamic Undefined Behavior Sanitizer Oracle for Noesis `NIR`.
//!
//! Executable reference semantics corresponding to `docs/MEMORY_MODEL.md`:
//! - [`memory`]: Byte-level initialization shadow memory ([`InitState`]), strict capability
//!   provenance ([`ProvenanceTag`], [`Perm`]), Stacked-Borrows borrow/split disjointness
//!   stack, alignment validation (`align(16|32|64)`), and FastTrack happens-before
//!   [`VectorClock`] data-race detection across `relaxed`, `acq_rel`, and `seq_cst` atomics.
//! - [`interp`]: Full `!N2` & `!N1` [`NirModule`](crate::nir::NirModule) dynamic
//!   UB-checking interpreter ([`UbOracle`]) and multi-threaded schedule checker
//!   ([`ConcurrentOracleSession`]).

pub mod interp;
pub mod memory;

pub use interp::{
    ConcurrentOracleSession, OracleArg, OracleEvalOutput, OracleScalar, OracleValue, ScalarPod,
    UbOracle, UbOracleConfig, UbOracleError,
};
pub use memory::{
    scalar_byte_size, scalar_natural_align, AbstractMemory, AllocId, Allocation, AllocationKind,
    AtomicId, AtomicLocation, AtomicRmwOp, InitState, MemUbFault, Perm, ProvenanceTag, TagId,
    TagRecord, ThreadId, UbAuditReport, UbEvent, UbKind, VectorClock,
};
