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

## Internal qualification: sealed LLVM fixture (Linux x86-64)

This is a test harness, not a compiler mode or an SDK installer. Ordinary builds
and cache lookups do not use it. For the inexpensive producer checks, run:

```sh
bash scripts/test_m13_sealed_profile.sh --unit
```

To **provision** a local test SDK, use an already compatible x86-64 Ubuntu
24.04 machine with the exact [compiler and sysroot package pins](../tests/fixtures/m13_sealed_profile/ubuntu-packages-v1.json).
Provide two existing, empty, owner-only directories, neither inside the other.
The first must be on a writable, compatible ext4 fs-verity volume. The second
needs at least 12 GiB of temporary build space and will retain the trusted receipt.
This opt-in contacts the official Ubuntu snapshot and LLVM upstream to verify
the pinned inputs and build the tools from source; it does not install packages
or reconfigure the host. With the prerequisites already present, run unprivileged:

```sh
bash scripts/test_m13_sealed_profile.sh --provision-local \
  "${SDK_PARENT}" "${RECEIPT_DIR}"
```

Only after the real positive checks pass does the producer issue
`${RECEIPT_DIR}/qualified.pin` for `${SDK_PARENT}/sdk`. Keep that pin and its
`operator.lock` independently of the SDK. An SDK directory without its
separately retained final receipt is not evidence of successful qualification.

To test an **already provisioned** matching SDK, a trusted operator must supply
the expected BLAKE3 digest of the exact `profile.lock` through an independent
channel. Do not generate the expected pin from the SDK you are about to verify.
Use an absolute SDK directory and an existing, owner-only scratch directory on
a supported fs-verity filesystem. Run as an ordinary user:

```sh
bash scripts/test_m13_sealed_profile.sh --existing-sdk \
  "${EXPECTED_PIN}:${SDK_ROOT}" "${SEALED_SCRATCH}"
```

This path does not provision or mount a host volume, fetch LLVM, or modify the
supplied SDK. The provider still needs temporary mounts inside its private
child namespace. The check needs the Rust build tools, a local C toolchain for
the fixed control fixture, sufficient temporary space, and kernel support for
the restricted execution provider. Missing capabilities are a failed qualification, **not** a passing
test. Do not change host security policy to make it pass.

A separate, explicitly authorized disposable CI run can rebuild pinned LLVM
18.1.8 from source, enroll the ten tool/link roles and create a per-run pin.
The test uses a newly allocated, at-most-2-GiB verity volume; source and build
outputs use the runner's separate temporary storage. The candidate SDK is
neither cached nor uploaded. Successful qualification is evidence only for
the two fixed plain x86-64 Noesis fixtures (exit 17 and edit 29), not for
arbitrary inputs, SDK distribution, cache-hit correctness, or speed.
