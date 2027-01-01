//! R2-1: NIR v2 Zero-`Pin` Coroutine Lowering (`async fn` / `await` / `defer`)
//! + Cross-Platform Async Reactor & Work-Stealing Runtime (`libnoesis_rt`).

pub mod coro;
pub mod n3_bridge;
pub mod reactor;

pub use coro::{
    lower_async_n3, AwaitResolution, CompiledCoro, CoroAwaitPoint, CoroExecutor, CoroFrameLayout,
    CoroLowerError, CoroPollStatus, CoroRunResult, LoweredCoroutine, FRAME_HEADER_SLOTS,
    FRAME_SLOT_CANCELLED, FRAME_SLOT_DEFER_MASK, FRAME_SLOT_DEFER_RAN, FRAME_SLOT_RET_VAL,
    FRAME_SLOT_STATE, POLL_STATUS_CANCELLED, POLL_STATUS_PENDING, POLL_STATUS_READY,
};
pub use n3_bridge::{has_async_or_defer_syntax, lower_n3_with_async_and_defer};
pub use reactor::{
    noesis_rt_backend_kind, noesis_rt_free, noesis_rt_new, noesis_rt_spawn_blocking_sum,
    AsyncRuntime, BlockingJoinError, BlockingTask, IoUringProbe, NoesisRtHandle, PoolStats,
    ReactorBackend, ReactorEvent, WorkStealingPool,
};
