//! Production Data & Peripheral Ecosystem Packages (`noesis::eco_pkgs`).
//!
//! Zero-dependency production packages built on top of `noesis::data_std` and
//! `noesis::sec_std`:
//! - [`pg_pool`] (`noesis-pg`): Connection pooling, RAII `PgTransaction` with
//!   automatic `ROLLBACK` on `Drop`, `select_for_update` row locking, dynamic
//!   `libpq` FFI probe, and offline static SQL linter (`sql_lint_check`).
//! - [`redis_pool`] (`noesis-redis`): Connection pooling, SHA-1 `EVALSHA` with
//!   transparent `NOSCRIPT` -> `EVAL` fallback, `TIME`, and RAII distributed
//!   lock (`RedisDistLock`).
//! - [`quickjs_sandbox`] (`noesis-quickjs`): Dynamic `libquickjs` probe plus
//!   built-in deterministic JS sandbox interpreter enforcing memory, stack
//!   depth, and timeout limits.
//! - [`crypto_compat`] (`noesis-crypto-compat`): Pure-Rust NIST SP 800-38D
//!   `AES-128-GCM` / `AES-192-GCM` / `AES-256-GCM` and OpenBSD `$2b$` `bcrypt`.

pub mod crypto_compat;
pub mod pg_pool;
pub mod quickjs_sandbox;
pub mod redis_pool;
