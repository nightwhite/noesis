//! Zero-Dependency Production Data Drivers (`noesis::data_std`).
//!
//! - [`kv`]: Embedded ACID CRC32-verified WAL key-value store (`NoesisKv`)
//! - [`redis`]: Redis RESP2/RESP3 wire protocol client with pipelining (`RedisClient`)
//! - [`postgres`]: PostgreSQL v3.0 wire client with RFC 7677 `SCRAM-SHA-256` (`PgClient`)

pub mod kv;
pub mod postgres;
pub mod redis;
