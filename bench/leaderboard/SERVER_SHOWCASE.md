# Flagship Server Showcase: Multi-Core Noesis HTTP/Vector-KV Service vs. Idiomatic Safe Rust

> **100% Real Host-Measured End-to-End Loopback HTTP/1.1 Keep-Alive Benchmark (`M6/PR-5`, Issue #35)**
> - **Noesis Stack**: Multi-core `CompletionRing` reactor (`noesis::io_pal`), zero-copy `HttpRequestView` + `HttpResponseWriter` over reusable `OwnedBuf` (`noesis::net_std`), per-worker fixed `RequestArena` reset to offset `0` after every request, `WorkStealingPool` parallel rerank support (`noesis::parallel`), and natively compiled (`-O3 -march=native` LLVM 18 `.so`) zero-`unsafe` `stdlib/core/swisstable.noe`, `stdlib/core/json_tape.noe`, and `stdlib/core/q8_tensor.noe` (`noesis::core_lib`).
> - **Rust Baseline**: Clean idiomatic multi-threaded Safe Rust HTTP/1.1 keep-alive server (`std::net::TcpListener`, `TCP_NODELAY`, per-request `String`/`Vec` HTTP parsing, `std::collections::HashMap<u64, u64>` KV, idiomatic Safe Rust byte state-machine JSON tape scan, AoS `Vec<Vec<f32>>` `1024 × 128` dot-product rerank) returning 100% equivalent responses.
> - **Zero External Cargo Dependencies**: Entire server, baseline, native compiler pipeline, and concurrent keep-alive load generator run with `0` third-party crates.

## Host Environment

| Property | Measured Value |
| :--- | :--- |
| **Host CPU** | `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz` (4 logical cores) |
| **OS / Arch** | `linux / x86_64` |
| **Rust Compiler** | `rustc 1.100.0 (0ef1bc386 2026-11-09)` |
| **LLVM Backend Driver** | `Ubuntu clang version 18.1.3 (1ubuntu1)` |
| **Noesis I/O Backend** | Linux `io_uring` (`SYS_io_uring_enter`) |
| **Noesis Worker Reactors** | `4` threads (each with dedicated `CompletionRing` + `512` KiB `RequestArena`) |
| **Build Profile** | `release` (`RUSTFLAGS="-C target-cpu=native"`, quick=false) |

## Headline Summary

| Metric | Measured Result |
| :--- | :--- |
| **Geometric-Mean QPS Speedup vs. Safe Rust** | **2.06x** |
| **Total Errors Across All Workloads** | **0** (100% HTTP 200 & response parity) |
| **Compiled Native Noesis Core Modules** | `core::swisstable`, `core::json_tape`, `core::q8_tensor` (**0 `unsafe`**, **161** eliminated bounds checks) |
| **Per-Request Arena Resets (Sustained Burst)** | **26000 / 26000 (100.0%)**, peak arena use **65440 B / 512 KiB** |
| **Sustained Post-Warmup VmRSS Delta (24000 reqs)** | **0 KiB** (`<= 2048 KiB` bound — **0 memory leaks**) |
| **Vector Index Footprint (`1024 × 128`)** | Noesis `@Q8` flat: **128 KiB** (1 alloc) vs. Rust AoS `Vec<Vec<f32>>`: **536 KiB** (1,025 allocs — **4.19x** smaller) |

## 1. End-to-End HTTP/1.1 Keep-Alive Throughput & Latency (Noesis vs. Safe Rust)

| Workload | Reqs | Noesis QPS | Rust QPS | QPS Speedup | Noesis P50 (µs) | Rust P50 (µs) | Noesis P95 (µs) | Noesis P99 (µs) | Rust P99 (µs) | P99 Speedup | Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| `kv_lookup` | 20000 | 309361 | 277852 | **1.11x** | 11.8 | 5.2 | 20.5 | 43.3 | 53.8 | **1.24x** | 0/0 |
| `json_scan` | 12000 | 141777 | 78905 | **1.80x** | 26.5 | 27.0 | 41.8 | 55.4 | 103.6 | **1.87x** | 0/0 |
| `vector_rerank` | 8000 | 73833 | 23322 | **3.17x** | 28.8 | 99.4 | 83.2 | 107.7 | 321.2 | **2.98x** | 0/0 |
| `mixed_fullstack` | 16000 | 107162 | 37537 | **2.85x** | 16.4 | 54.9 | 79.6 | 126.2 | 935.4 | **7.41x** | 0/0 |

## 2. Sustained Load & Zero-Memory-Leak Proof (`/proc/self/status` VmRSS)

| Server | Sustained Requests | Connections | Sustained QPS | P50 (µs) | P99 (µs) | RSS Pre-Warmup (KiB) | RSS Post-Warmup (KiB) | RSS Post-Sustained (KiB) | Post-Warmup Delta (KiB) | Errors |
| :--- | ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| **Noesis Multi-Core (`RequestArena`)** | 24000 | 4 | 129937 | 22.9 | 92.7 | 11568 | 13368 | 13368 | **+0** | 0 |
| **Idiomatic Safe Rust Baseline** | 24000 | 4 | 57221 | 35.9 | 228.6 | 14528 | 14728 | 14728 | +0 | 0 |

## 3. Formally Verified Native Noesis Core Modules Compiled (`-O3 -march=native`)

| Module | Source File | `unsafe` | Functions | Eliminated Bounds Checks | Compile Time (ms) | Structural BLAKE3 |
| :--- | :--- | :-: | ---: | ---: | ---: | :--- |
| `core::swisstable` | `stdlib/core/swisstable.noe` | 0 | 5 | **135** | 188.3 | `cc411fe81c50c25d...` |
| `core::json_tape` | `stdlib/core/json_tape.noe` | 0 | 3 | **8** | 142.3 | `eb4353c41938d2e5...` |
| `core::q8_tensor` | `stdlib/core/q8_tensor.noe` | 0 | 8 | **18** | 147.7 | `8a76463b9aac31c9...` |

## 4. Workload Descriptions & Fairness Methodology

- **`kv_lookup`**: GET /kv?key=<u64> (65,536-slot table, 32,768 keys, 80/20 hit/miss, 4 conns)
- **`json_scan`**: POST /json/scan (16 KiB nested RFC 8259 JSON w/ escapes, 4 conns)
- **`vector_rerank`**: POST /vector/rerank (1024 × 128 Top-5 vector search, 4 conns)
- **`mixed_fullstack`**: Mixed full-stack (10% /health, 35% /kv, 25% /json/scan, 30% /vector/rerank, 4 conns)
- **Fairness**: Both servers bind `127.0.0.1:0` with `TCP_NODELAY`, keep-alive HTTP/1.1 connections, identical deterministic datasets, single-write HTTP response framing, and 100% verified response parity across `/health`, `/kv`, `/json/scan`, `/vector/rerank` (exact Top-K doc IDs and float scores within `1e-3`), and `404`.

## Reproducing This Report

```bash
# Run full release benchmark and regenerate bench/leaderboard/SERVER_SHOWCASE.md
RUSTFLAGS="-C target-cpu=native" cargo run --release --example server_showcase -- --write-report

# Run verification & leak-proof integration suite (16 tests)
cargo test --test server_showcase
```
