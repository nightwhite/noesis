# Production Dogfooding: Embedding Noesis Hot-Path Kernels in Live Rust & Python Projects

This directory contains **complete, runnable, production-ready templates** demonstrating how to embed formally verified (`0 unsafe`, `0 trusted`, 0 inner-loop bounds checks) Noesis `!N2` hot-path kernels into existing **Rust** and **Python** repositories using **`noesis::bind`** and **`noesis::sys::lens::v2`**.

Every template in this directory is built, verified for 100% numerical/structural parity, and benchmarked live on the host by [`examples/dogfood_bench.rs`](../dogfood_bench.rs) and [`tests/dogfood_integration.rs`](../../tests/dogfood_integration.rs), producing real host-measured P50/P99 latency and CPU-time savings in [`bench/leaderboard/DOGFOOD_REPORT.md`](../../bench/leaderboard/DOGFOOD_REPORT.md).

---

## Directory Layout

```text
examples/dogfood/
├── README.md                                  # This integration guide
├── rust_hybrid/                               # Standalone #![forbid(unsafe_code)] Rust service template
│   ├── Cargo.toml                             # Links generated `data_plane_kernels` crate (0 external deps)
│   ├── src/main.rs                            # Live data-plane service, parity verifier & P50/P99 bench
│   ├── kernels/data_plane.noe                 # Verified !N2 JSON + @Q8 rerank + OrderTick SoA kernel
│   └── .github_ci_rust_hybrid.yml             # Drop-in GitHub Actions CI workflow template
└── python_hybrid/                             # Standalone zero-copy Python ML/data-plane template
    ├── app.py                                 # Zero-copy memoryview/array service & PEP 3118 safety verifier
    ├── bench_python_vs_noesis.py              # Pure Python vs. Hybrid Python+Noesis P50/P99 + CPU bench
    ├── kernels/rerank_scan.noe                # Verified !N2 JSON + @Q8 rerank/ReLU + FeatureTick SoA kernel
    └── .github_ci_python_hybrid.yml           # Drop-in GitHub Actions CI workflow template
```

---

## 1-Command Quickstart (`noesis::bind` + Live End-to-End Verification)

### Package Both Hybrid Projects + Ed25519 Audit Certificates in One Command

```bash
# Generates:
#   1. /tmp/noesis-dogfood-out/rust_hybrid/generated/data_plane_kernels/  (Safe Rust crate + .a/.so)
#   2. /tmp/noesis-dogfood-out/rust_hybrid/generated/audit/               (Ed25519 signed JSON + HTML)
#   3. /tmp/noesis-dogfood-out/python_hybrid/generated/rerank_scan_kernels/ (PEP 3118 .so + PEP 427 .whl)
#   4. /tmp/noesis-dogfood-out/python_hybrid/generated/audit/             (Ed25519 signed JSON + HTML)
cargo run --release --example dogfood_bench -- --bind-only /tmp/noesis-dogfood-out
```

### Run the Full Live Host Benchmark & Regenerate `DOGFOOD_REPORT.md`

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example dogfood_bench -- --write-report
```

### Run the 16-Test End-to-End Dogfooding Integration Suite

```bash
cargo test --test dogfood_integration
```

---

## 1. Integrating Noesis into an Existing Rust Repository (`rust_hybrid/`)

### Why Hybrid Rust + Noesis?
- **Zero `unsafe` in your application crate**: Your host service (`examples/dogfood/rust_hybrid/src/main.rs`) keeps `#![forbid(unsafe_code)]` at line 1 and depends only on the generated safe wrapper crate (`examples/dogfood/rust_hybrid/Cargo.toml` -> `generated/data_plane_kernels/src/lib.rs`, zero `pub unsafe`) over a statically linked `-O3 -march=native` LLVM 18 archive (`native/libdata_plane_kernels.a`).
- **Zero runtime bounds checks in hot loops**: Noesis's static prover discharges all inner-loop slice, 2D affine (`r * cols + c < rows * cols <= len`), and lagging-cursor bounds proofs at compile time.
- **Idiomatic Rust types across the boundary**:
  - `schema OrderTick` -> `OrderTickSoaView::try_new(&ts, &price, &qty, &flags)?` (validates equal column lengths with zero copies)
  - `res<usize, u32>` -> standard Rust `Result<usize, u32>`
  - `ro<T>` / `mut<T>` -> standard Rust `&[T]` / `&mut [T]`

### Step-by-Step Integration

1. **Formally verify your `!N2` kernel**:
   ```bash
   cargo run --release -- check examples/dogfood/rust_hybrid/kernels/data_plane.noe --diag json
   cargo run --release -- lens  examples/dogfood/rust_hybrid/kernels/data_plane.noe
   ```

2. **Emit the Safe Rust crate via `noesis::bind`** (from a helper CLI, `xtask`, or `build.rs`):
   ```rust
   use std::path::Path;
   use noesis::bind::{generate_binding_package_from_file, BindOptions, BindTarget};

   let opts = BindOptions::new(
       BindTarget::Rust,
       "data-plane-kernels",
       "generated/data_plane_kernels",
   )
   .with_version("0.9.0");

   let artifacts = generate_binding_package_from_file(
       Path::new("kernels/data_plane.noe"),
       &opts,
   )?;
   println!("{}", artifacts.manifest_summary());
   ```

3. **Add the generated path dependency in `Cargo.toml`**:
   ```toml
   [dependencies]
   data-plane-kernels = { path = "generated/data_plane_kernels" }
   ```

4. **Call the kernels directly from `#![forbid(unsafe_code)]` Rust**:
   ```rust
   #![forbid(unsafe_code)]
   use data_plane_kernels::{
       json_structural_index, q8_batch_rerank_argmax, tick_notional_filter, OrderTickSoaView,
   };

   let n_tokens = json_structural_index(&json_bytes, &mut tape_u32);
   let top1_row = q8_batch_rerank_argmax(&query, &q8_bank, &mut scores, rows, cols, scale, bias)?;
   let view = OrderTickSoaView::try_new(&ts, &prices, &qtys, &flags)?;
   let total_notional = tick_notional_filter(view, min_ts, neg_fee_bias);
   ```

5. **Build, verify parity, and run locally**:
   ```bash
   cargo run --release --example dogfood_bench -- --bind-only /tmp/noesis-dogfood-out
   mkdir -p examples/dogfood/rust_hybrid/generated
   cp -r /tmp/noesis-dogfood-out/rust_hybrid/generated/data_plane_kernels examples/dogfood/rust_hybrid/generated/
   RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path examples/dogfood/rust_hybrid/Cargo.toml -- --verify --bench
   ```

---

## 2. Integrating Noesis into an Existing Python Repository (`python_hybrid/`)

### Why Hybrid Python + Noesis?
- **Zero-copy PEP 3118 buffer protocol**: `noesis::bind` (`BindTarget::Python`) invokes `PyObject_GetBuffer` directly on `memoryview`, `bytearray`, `bytes`, `array.array`, and contiguous NumPy arrays — passing raw pointers straight into `-O3 -march=native` LLVM machine code with **zero copies and zero serialization**.
- **Drop-in PEP 427 `.whl` wheel distribution**: Generates a self-contained platform wheel (`dist/rerank_scan_kernels-0.9.0-py3-none-linux_x86_64.whl`) complete with `METADATA`, `WHEEL`, SHA-256 `RECORD` digests, PEP 484 type stubs (`__init__.pyi`), PEP 561 `py.typed`, and an optional CPython C extension (`src/_rerank_scan_kernels_py.c`).
- **Runtime buffer safety preserved**: Automatically rejects read-only `bytes` passed to `mut<T>` parameters, rejects strided/non-contiguous `memoryview[::2]` slices, validates columnar SoA lengths (`FeatureTickSoaView`), and surfaces `res<T, E>` as typed `NoesisResult`.
- **100x–500x+ latency & >99% CPU reduction** over Pure Python on JSON scanning, `@Q8` reranking, tensor activation, and columnar telemetry scoring.

### Step-by-Step Integration

1. **Formally verify your Python `!N2` kernel**:
   ```bash
   cargo run --release -- check examples/dogfood/python_hybrid/kernels/rerank_scan.noe --diag json
   cargo run --release -- lens  examples/dogfood/python_hybrid/kernels/rerank_scan.noe
   ```

2. **Generate the zero-copy Python package & PEP 427 `.whl` via `noesis::bind`**:
   ```rust
   use std::path::Path;
   use noesis::bind::{generate_binding_package_from_file, BindOptions, BindTarget};

   let opts = BindOptions::new(
       BindTarget::Python,
       "rerank-scan-kernels",
       "generated/rerank_scan_kernels",
   )
   .with_version("0.9.0");

   let artifacts = generate_binding_package_from_file(
       Path::new("kernels/rerank_scan.noe"),
       &opts,
   )?;
   // `artifacts.primary_artifact` is the PEP 427 `.whl` archive
   ```

3. **Install the wheel or point `PYTHONPATH` at the generated package**:
   ```bash
   # Option A: Install directly from the generated PEP 427 wheel
   pip install /tmp/noesis-dogfood-out/python_hybrid/generated/rerank_scan_kernels/dist/*.whl

   # Option B: Run directly against the generated directory (zero pip install needed)
   PKG_DIR=/tmp/noesis-dogfood-out/python_hybrid/generated/rerank_scan_kernels
   python3 examples/dogfood/python_hybrid/app.py --pkg-dir "$PKG_DIR" --verify
   python3 examples/dogfood/python_hybrid/bench_python_vs_noesis.py --pkg-dir "$PKG_DIR"
   ```

4. **Call kernels zero-copy from Python**:
   ```python
   import array
   import rerank_scan_kernels as rsk

   # Zero-copy JSON structural scan on a sliced memoryview
   tape = array.array("I", [0]) * len(payload_mv)
   n_tokens = rsk.json_structural_index(payload_mv, tape)

   # Zero-copy @Q8 embedding rerank + top-1 argmax
   scores = array.array("f", [0.0]) * rows
   top1 = rsk.q8_batch_rerank_argmax(
       query_f32, memoryview(q8_bank), scores, rows, cols, 0.015625, -128.0
   ).unwrap()

   # Zero-copy columnar SoA telemetry scoring
   view = rsk.FeatureTickSoaView(ts=ts, price=prices, qty=qtys, flags=flags)
   total = rsk.feature_tick_score(view, min_ts, -15.0)
   ```

---

## 3. Enterprise Audit & CI/CD Compliance Gate (`noesis::sys::lens::v2`)

Both repositories ship with drop-in GitHub Actions workflows enforcing cryptographic formal verification on every pull request:

- **Rust+Noesis CI Template**: [`examples/dogfood/rust_hybrid/.github_ci_rust_hybrid.yml`](rust_hybrid/.github_ci_rust_hybrid.yml)
- **Python+Noesis CI Template**: [`examples/dogfood/python_hybrid/.github_ci_python_hybrid.yml`](python_hybrid/.github_ci_python_hybrid.yml)

Every build verifies and attaches two auditable compliance artifacts per kernel:
1. **`*_audit.signed.json`** — Canonical RFC 8259 JSON formal proof certificate signed with **RFC 8032 Ed25519** (`ed25519-rfc8032-sha256`), binding the NIR BLAKE3-256 hash, source SHA-256 digest, `0 unsafe` / `0 trusted` guarantee, eliminated bounds checks, static stack/arena bounds, WCET complexity class, and human-readable Rust-like decompiled pseudocode. Any 1-byte modification is rejected by `verify_signed_certificate_json`.
2. **`*_audit.html`** — Standalone zero-CDN executive & security auditor HTML report displaying the Ed25519 key fingerprint, safety badges (`0 UNSAFE`, `0 BOUNDS CHECKS`), and decompiled pseudocode.

---

## 4. Measured Real-World Results

See [`bench/leaderboard/DOGFOOD_REPORT.md`](../../bench/leaderboard/DOGFOOD_REPORT.md) for the latest host-measured Rust+Noesis vs. Pure Rust and Python+Noesis vs. Pure Python P50/P99 latency, OS CPU savings, packaging telemetry, and Ed25519 audit certificate verification results.
