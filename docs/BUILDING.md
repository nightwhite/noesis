# Building Noesis from Rust source

The Rust host CLI builds on **Rust 1.82.0** on x86-64 GNU/Linux. The build requirement is
`[package].rust-version` in [Cargo.toml](../Cargo.toml). You do not need Rust to run a
compatible prebuilt CLI. Some CLI operations (such as LLVM AOT) have their own tool
requirements. The Rust host build is separate from Noesis language editions and self-hosting.

From the repository root, with rustup and the system linker installed:

```sh
floor=$(sh scripts/check-msrv.sh --print)
rustup toolchain install "$floor" --profile minimal
cargo +"$floor" build --locked --bin noesis
./target/debug/noesis --help
```

To reproduce the CI floor check, run `sh scripts/check-msrv.sh --check` after installing
that toolchain. The verification script uses Python 3.11+ (`tomllib`) to read the manifest.
It prints the exact compiler and Cargo versions, checks all Cargo targets for the host
with the committed lockfile, builds and starts the CLI in a fresh target directory,
and checks that the lockfile did not change. This compiles tests and examples; it does
not execute their test suites or verify builds for other platforms. The separate
stable CI job runs the test suite, lint, formatting and native-backend checks.

## Why the previous declaration changed

Before the minimum changed, both Rust 1.75.0 (the previous declaration) and 1.81.0
failed to compile the explicit `unsafe extern` blocks. Changing only those declarations
in a temporary 1.75 copy still left test compilation failures, including the JIT ABI
layout assertions that use `std::mem::offset_of!`. Rather than replace those checks
or maintain a backport, the project keeps them. On the same source and lockfile,
1.82.0 passed the complete host-target check, CLI build and startup smoke.
