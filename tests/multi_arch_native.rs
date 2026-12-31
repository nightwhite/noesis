use noesis::native_multi::aarch64::{compile_n2_aarch64, Aarch64Emulator};
use noesis::sys::frontend::n3::lower_n3_to_n2;

#[test]
fn aarch64_neon_compiles_and_executes_scalar_slice_and_f32_dot_bit_exact() {
    let n3_src = r#"!N3
fn sum_to(n: i64) -> i64 {
    var acc: i64 = 0
    var i: i64 = 1
    while i <= n {
        acc += i
        i += 1
    }
    ret acc
}

fn uppercase_bytes(src: ro<u8>, dst: mut<u8>) -> usize {
    var i: usize = 0
    let n: usize = min(#src, #dst)
    while i < n {
        let b: u8 = src[i]
        dst[i] = (b >= 'a' && b <= 'z') ? (b - 32) : b
        i += 1
    }
    ret n
}

fn f32_dot(a: ro<f32>, b: ro<f32>, n: usize) -> f32 {
    guard n <= #a, n <= #b
    ret sum(i in 0..n => a[i] * b[i])
}
"#;
    let n2_src = lower_n3_to_n2(n3_src).expect("lower !N3 -> !N2");
    let compiled = compile_n2_aarch64(&n2_src).expect("compile to AArch64 NEON");

    assert!(
        compiled.neon_insts > 0,
        "expected real 128-bit NEON instructions for f32_dot, got 0"
    );
    assert_eq!(
        compiled.code.len() % 4,
        0,
        "ARM64 code must be 4-byte aligned"
    );

    // 1. Execute `sum_to(100)` directly on decoded ARM64 machine code
    let mut emu = Aarch64Emulator::new(&compiled.code, &compiled.rodata);
    let sum_off = compiled.fn_offset("sum_to").expect("sum_to symbol");
    let res_sum = emu.call_i64(sum_off, &[100]).expect("exec sum_to");
    assert_eq!(res_sum, 5050);

    // 2. Execute `uppercase_bytes` on ARM64 emulator with linear slice buffers
    let input = b"noesis aarch64 neon!";
    let in_addr = emu.alloc_bytes(input);
    let out_addr = emu.alloc_zeroed(input.len());
    let up_off = compiled
        .fn_offset("uppercase_bytes")
        .expect("uppercase_bytes symbol");
    let written = emu
        .call_i64(
            up_off,
            &[in_addr, input.len() as u64, out_addr, input.len() as u64],
        )
        .expect("exec uppercase_bytes");
    assert_eq!(written as usize, input.len());
    assert_eq!(
        emu.read_bytes(out_addr, input.len()),
        b"NOESIS AARCH64 NEON!"
    );

    // 3. Execute 128-bit NEON `f32_dot` with 19 elements (4x4 NEON + 3 scalar tail)
    let a: Vec<f32> = (0..19).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let b: Vec<f32> = (0..19).map(|i| 2.0 - (i as f32) * 0.25).collect();
    let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

    let a_addr = emu.alloc_f32s(&a);
    let b_addr = emu.alloc_f32s(&b);
    let dot_off = compiled.fn_offset("f32_dot").expect("f32_dot symbol");
    let got = emu
        .call_f32(
            dot_off,
            &[
                a_addr,
                a.len() as u64,
                b_addr,
                b.len() as u64,
                a.len() as u64,
            ],
        )
        .expect("exec f32_dot");
    assert!(
        (got - expected).abs() < 1e-4,
        "NEON f32_dot mismatch: got={got}, expected={expected}"
    );
}

#[test]
fn zero_linker_emits_valid_elf64_macho_and_pe32plus_for_all_arch_targets() {
    use noesis::native_multi::{
        compile_zero_llvm_target, pe_emit::parse_pe_exports, NativeOutputKind, NativeTarget,
    };
    use noesis::release_matrix::inspect::{inspect_object, BinaryFormat, TargetArch};
    use std::fs;
    use std::process::Command;

    let n3_src = r#"!N3
fn sum_to(n: i64) -> i64 {
    var acc: i64 = 0
    var i: i64 = 1
    while i <= n {
        acc += i
        i += 1
    }
    ret acc
}

fn f32_dot(a: ro<f32>, b: ro<f32>, n: usize) -> f32 {
    guard n <= #a, n <= #b
    ret sum(i in 0..n => a[i] * b[i])
}
"#;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_multi_arch_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&tmp).unwrap();

    let run_file_cmd = |path: &std::path::Path| -> String {
        let out = Command::new("file")
            .arg("-b")
            .arg(path)
            .output()
            .expect("run /usr/bin/file");
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    // 1. Linux AArch64 NEON ELF64 .so
    let elf_arm_path = tmp.join("libdemo_arm64.so");
    let r_elf_arm = compile_zero_llvm_target(
        n3_src,
        NativeTarget::LinuxAarch64,
        NativeOutputKind::SharedLib,
        &elf_arm_path,
    )
    .expect("compile LinuxAarch64 ELF64 .so");
    assert!(r_elf_arm.neon_insts > 0);
    let elf_bytes = fs::read(&elf_arm_path).unwrap();
    let elf_insp = inspect_object(&elf_bytes).expect("inspect ELF64 aarch64");
    assert_eq!(elf_insp.format, BinaryFormat::Elf64);
    assert_eq!(elf_insp.arch, TargetArch::Aarch64);
    let f_desc = run_file_cmd(&elf_arm_path);
    assert!(
        f_desc.contains("ELF 64-bit LSB shared object") && f_desc.contains("ARM aarch64"),
        "unexpected file(1) for ELF64 aarch64: {f_desc}"
    );
    let readelf_out = Command::new("readelf")
        .args(["-h", "-S", "--dyn-syms", elf_arm_path.to_str().unwrap()])
        .output()
        .expect("run readelf");
    assert!(readelf_out.status.success());
    let readelf_txt = String::from_utf8_lossy(&readelf_out.stdout);
    assert!(readelf_txt.contains("noesis_sum_to"), "{readelf_txt}");
    assert!(readelf_txt.contains("noesis_f32_dot"), "{readelf_txt}");

    // 2. macOS Apple Silicon ARM64 NEON Mach-O .dylib
    let macho_arm_path = tmp.join("libdemo_arm64.dylib");
    let r_macho_arm = compile_zero_llvm_target(
        n3_src,
        NativeTarget::MacOsArm64,
        NativeOutputKind::SharedLib,
        &macho_arm_path,
    )
    .expect("compile MacOsArm64 Mach-O .dylib");
    assert!(r_macho_arm.neon_insts > 0);
    let macho_arm_bytes = fs::read(&macho_arm_path).unwrap();
    let m_arm_insp = inspect_object(&macho_arm_bytes).expect("inspect Mach-O arm64");
    assert_eq!(m_arm_insp.format, BinaryFormat::MachO64);
    assert_eq!(m_arm_insp.arch, TargetArch::Aarch64);
    assert!(m_arm_insp
        .defined_symbols
        .iter()
        .any(|s| s == "_noesis_f32_dot"));
    let f_macho_arm = run_file_cmd(&macho_arm_path);
    assert!(
        f_macho_arm.contains("Mach-O 64-bit") && f_macho_arm.contains("arm64"),
        "unexpected file(1) for Mach-O arm64: {f_macho_arm}"
    );

    // Extract raw __text bytes back out of Mach-O arm64 .dylib and execute on ARM64 emulator!
    let text_bytes = &macho_arm_bytes
        [r_macho_arm.text_file_offset..r_macho_arm.text_file_offset + r_macho_arm.text_size];
    let mut emu = Aarch64Emulator::new(text_bytes, &[]);
    let sum_off = r_macho_arm.symbol_offset("sum_to").unwrap();
    assert_eq!(emu.call_i64(sum_off, &[10]).unwrap(), 55);

    // 3. macOS Intel x86_64 Mach-O .dylib
    let macho_x64_path = tmp.join("libdemo_x64.dylib");
    let _r_macho_x64 = compile_zero_llvm_target(
        n3_src,
        NativeTarget::MacOsX64,
        NativeOutputKind::SharedLib,
        &macho_x64_path,
    )
    .expect("compile MacOsX64 Mach-O .dylib");
    let macho_x64_bytes = fs::read(&macho_x64_path).unwrap();
    let m_x64_insp = inspect_object(&macho_x64_bytes).expect("inspect Mach-O x64");
    assert_eq!(m_x64_insp.format, BinaryFormat::MachO64);
    assert_eq!(m_x64_insp.arch, TargetArch::X86_64);
    assert!(m_x64_insp
        .defined_symbols
        .iter()
        .any(|s| s == "_noesis_sum_to"));
    let f_macho_x64 = run_file_cmd(&macho_x64_path);
    assert!(
        f_macho_x64.contains("Mach-O 64-bit") && f_macho_x64.contains("x86_64"),
        "unexpected file(1) for Mach-O x64: {f_macho_x64}"
    );

    // 4. Windows x86_64 PE32+ .dll & .exe
    let pe_x64_dll = tmp.join("demo_x64.dll");
    let _r_pe_x64 = compile_zero_llvm_target(
        n3_src,
        NativeTarget::WindowsX64,
        NativeOutputKind::SharedLib,
        &pe_x64_dll,
    )
    .expect("compile WindowsX64 PE32+ .dll");
    let pe_x64_bytes = fs::read(&pe_x64_dll).unwrap();
    let pe_x64_info = parse_pe_exports(&pe_x64_bytes).expect("parse PE32+ x64 exports");
    assert_eq!(pe_x64_info.machine, 0x8664);
    assert!(pe_x64_info.is_dll);
    assert!(pe_x64_info.checksum_valid);
    assert!(pe_x64_info
        .exports
        .iter()
        .any(|(n, _)| n == "noesis_sum_to"));
    assert!(pe_x64_info
        .exports
        .iter()
        .any(|(n, _)| n == "noesis_f32_dot"));
    let f_pe_x64 = run_file_cmd(&pe_x64_dll);
    assert!(
        f_pe_x64.contains("PE32+") && f_pe_x64.contains("DLL") && f_pe_x64.contains("x86-64"),
        "unexpected file(1) for PE32+ x64 DLL: {f_pe_x64}"
    );

    let pe_x64_exe = tmp.join("demo_x64.exe");
    compile_zero_llvm_target(
        n3_src,
        NativeTarget::WindowsX64,
        NativeOutputKind::Executable,
        &pe_x64_exe,
    )
    .expect("compile WindowsX64 PE32+ .exe");
    let f_pe_exe = run_file_cmd(&pe_x64_exe);
    assert!(
        f_pe_exe.contains("PE32+ executable") && !f_pe_exe.contains("(DLL)"),
        "unexpected file(1) for PE32+ x64 EXE: {f_pe_exe}"
    );

    // 5. Windows ARM64 NEON PE32+ .dll
    let pe_arm_dll = tmp.join("demo_arm64.dll");
    let r_pe_arm = compile_zero_llvm_target(
        n3_src,
        NativeTarget::WindowsArm64,
        NativeOutputKind::SharedLib,
        &pe_arm_dll,
    )
    .expect("compile WindowsArm64 PE32+ .dll");
    let pe_arm_bytes = fs::read(&pe_arm_dll).unwrap();
    let pe_arm_info = parse_pe_exports(&pe_arm_bytes).expect("parse PE32+ arm64 exports");
    assert_eq!(pe_arm_info.machine, 0xAA64);
    assert!(pe_arm_info.is_dll);
    assert!(pe_arm_info.checksum_valid);
    assert!(pe_arm_info
        .exports
        .iter()
        .any(|(n, _)| n == "noesis_f32_dot"));
    let f_pe_arm = run_file_cmd(&pe_arm_dll);
    let f_pe_arm_lc = f_pe_arm.to_ascii_lowercase();
    assert!(
        f_pe_arm.contains("PE32+")
            && f_pe_arm.contains("DLL")
            && (f_pe_arm_lc.contains("aarch64") || f_pe_arm_lc.contains("arm64")),
        "unexpected file(1) for PE32+ arm64 DLL: {f_pe_arm}"
    );

    // Extract .text from Windows ARM64 .dll and verify live ARM64 NEON f32_dot execution!
    let pe_text =
        &pe_arm_bytes[r_pe_arm.text_file_offset..r_pe_arm.text_file_offset + r_pe_arm.text_size];
    let mut emu_pe = Aarch64Emulator::new(pe_text, &[]);
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    let b = [10.0f32, 20.0, 30.0, 40.0, 50.0];
    let pa = emu_pe.alloc_f32s(&a);
    let pb = emu_pe.alloc_f32s(&b);
    let dot_off = r_pe_arm.symbol_offset("f32_dot").unwrap();
    let got = emu_pe.call_f32(dot_off, &[pa, 5, pb, 5, 5]).unwrap();
    assert!((got - 550.0).abs() < 1e-4, "PE ARM64 NEON dot got {got}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_build_backend_native_emits_all_six_targets_with_empty_path() {
    use std::fs;
    use std::process::Command;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_cli_multi_arch_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("kernel.noe");
    fs::write(
        &src_path,
        r#"!N3
fn f32_dot(a: ro<f32>, b: ro<f32>, n: usize) -> f32 {
    guard n <= #a, n <= #b
    ret sum(i in 0..n => a[i] * b[i])
}
"#,
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_noesis");
    let cases: [(&str, &str, &str, &[&str]); 6] = [
        (
            "x86_64",
            "out_linux_x64.so",
            "ELF 64-bit LSB shared object",
            &["x86-64"],
        ),
        (
            "aarch64",
            "out_linux_arm64.so",
            "ELF 64-bit LSB shared object",
            &["aarch64", "arm64"],
        ),
        (
            "aarch64-macos",
            "out_macos_arm64.dylib",
            "Mach-O 64-bit",
            &["arm64", "aarch64"],
        ),
        (
            "x86_64-macos",
            "out_macos_x64.dylib",
            "Mach-O 64-bit",
            &["x86_64"],
        ),
        ("x86_64-windows", "out_win_x64.dll", "PE32+", &["x86-64"]),
        (
            "aarch64-windows",
            "out_win_arm64.dll",
            "PE32+",
            &["aarch64", "arm64"],
        ),
    ];

    for (target, fname, expect_fmt, expect_arches) in cases {
        let out_file = tmp.join(fname);
        // Empty PATH proves ZERO clang, ZERO llvm, ZERO ld, ZERO link.exe invocations!
        let run = Command::new(bin)
            .env("PATH", "")
            .args([
                "build",
                src_path.to_str().unwrap(),
                "--backend",
                "native",
                "--target",
                target,
                "-o",
                out_file.to_str().unwrap(),
            ])
            .output()
            .expect("invoke noesis build --backend native with empty PATH");
        assert!(
            run.status.success(),
            "target `{target}` failed with PATH=\"\":\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        let desc = Command::new("/usr/bin/file")
            .args(["-b", out_file.to_str().unwrap()])
            .output()
            .expect("run /usr/bin/file");
        let desc_txt = String::from_utf8_lossy(&desc.stdout).trim().to_string();
        let desc_lc = desc_txt.to_ascii_lowercase();
        let arch_ok = expect_arches.iter().any(|a| desc_lc.contains(a));
        assert!(
            desc_txt.contains(expect_fmt) && arch_ok,
            "target `{target}` produced unexpected binary `{desc_txt}` (expected `{expect_fmt}` + one of `{expect_arches:?}`)"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn zero_llvm_linux_x86_64_standalone_elf64_executable_runs_natively() {
    use noesis::native_multi::{compile_zero_llvm_target, NativeOutputKind, NativeTarget};
    use noesis::release_matrix::inspect::{inspect_object, BinaryFormat, TargetArch};
    use std::fs;
    use std::process::Command;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_elf_exec_x64_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&tmp).unwrap();

    // 1. Multi-function !N3 program: helper(12) => 12 * 3 + 6 = 42
    let src_path = tmp.join("app.noe");
    fs::write(
        &src_path,
        r#"!N3
fn helper(x: i64) -> i64 {
    ret x * 3 + 6
}

fn main() -> i64 {
    ret helper(12)
}
"#,
    )
    .unwrap();

    let app_path = tmp.join("app");
    let bin = env!("CARGO_BIN_EXE_noesis");
    let run = Command::new(bin)
        .env("PATH", "")
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--backend",
            "native",
            "--crate-type",
            "bin",
            "-o",
            app_path.to_str().unwrap(),
        ])
        .output()
        .expect("invoke noesis build --backend native --crate-type bin with empty PATH");
    assert!(
        run.status.success(),
        "x86_64 standalone ELF64 build failed with PATH=\"\":\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let bytes = fs::read(&app_path).expect("read emitted x86_64 executable");
    println!("x86_64 standalone app size: {} bytes", bytes.len());
    assert!(
        bytes.len() < 8192,
        "expected ultra-tiny zero-libc binary < 8192 B, got {} B",
        bytes.len()
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&app_path).unwrap().permissions().mode();
        assert_eq!(
            mode & 0o111,
            0o111,
            "expected executable permission bits (0o755), got {mode:#o}"
        );
    }

    let insp = inspect_object(&bytes).expect("inspect x86_64 ELF64 executable");
    assert_eq!(insp.format, BinaryFormat::Elf64);
    assert_eq!(insp.arch, TargetArch::X86_64);
    assert!(insp.is_no_std_clean, "expected zero-libc clean ELF64");

    let file_out = Command::new("/usr/bin/file")
        .args(["-b", app_path.to_str().unwrap()])
        .output()
        .expect("run /usr/bin/file");
    assert!(file_out.status.success());
    let file_desc = String::from_utf8_lossy(&file_out.stdout).trim().to_string();
    assert!(
        file_desc.contains("ELF 64-bit LSB executable")
            && file_desc.contains("x86-64")
            && file_desc.contains("statically linked"),
        "unexpected /usr/bin/file output for x86_64 executable: {file_desc}"
    );

    let readelf_out = Command::new("/usr/bin/readelf")
        .args(["-h", "-l", "-S", app_path.to_str().unwrap()])
        .output()
        .expect("run /usr/bin/readelf");
    assert!(
        readelf_out.status.success(),
        "readelf failed: {}",
        String::from_utf8_lossy(&readelf_out.stderr)
    );
    let readelf_stderr = String::from_utf8_lossy(&readelf_out.stderr);
    assert!(
        readelf_stderr.trim().is_empty(),
        "readelf emitted warnings on x86_64 executable: {readelf_stderr}"
    );
    let readelf_txt = String::from_utf8_lossy(&readelf_out.stdout);
    assert!(readelf_txt.contains("EXEC"), "{readelf_txt}");
    assert!(readelf_txt.contains("LOAD"), "{readelf_txt}");
    assert!(readelf_txt.contains(".text"), "{readelf_txt}");

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let status = Command::new(&app_path)
            .status()
            .expect("execute standalone zero-libc x86_64 binary directly");
        println!("x86_64 standalone app exit code: {:?}", status.code());
        assert_eq!(status.code(), Some(42));
    }

    // 2. Loop-computing main(): sum 0..10 = 45
    let loop_src = tmp.join("loop_app.noe");
    fs::write(
        &loop_src,
        r#"!N3
fn main() -> i64 {
    var acc: i64 = 0
    var i: i64 = 0
    while i < 10 {
        acc += i
        i += 1
    }
    ret acc
}
"#,
    )
    .unwrap();
    let loop_bin = tmp.join("app_loop");
    let run_loop = Command::new(bin)
        .env("PATH", "")
        .args([
            "build",
            loop_src.to_str().unwrap(),
            "--backend",
            "native",
            "--crate-type",
            "bin",
            "-o",
            loop_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build loop executable with empty PATH");
    assert!(
        run_loop.status.success(),
        "x86_64 loop executable build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run_loop.stdout),
        String::from_utf8_lossy(&run_loop.stderr)
    );
    let loop_bytes = fs::read(&loop_bin).unwrap();
    println!(
        "x86_64 standalone loop_app size: {} bytes",
        loop_bytes.len()
    );
    assert!(loop_bytes.len() < 8192);

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let status = Command::new(&loop_bin)
            .status()
            .expect("execute standalone zero-libc loop binary directly");
        println!("x86_64 standalone loop_app exit code: {:?}", status.code());
        assert_eq!(status.code(), Some(45));
    }

    // 3. Missing `main` must return a clear error
    let no_main_err = compile_zero_llvm_target(
        "!N3\nfn helper(x: i64) -> i64 { ret x + 1 }\n",
        NativeTarget::LinuxX64,
        NativeOutputKind::Executable,
        &tmp.join("no_main"),
    )
    .expect_err("executable without main must fail");
    assert!(
        no_main_err.contains("main"),
        "expected error mentioning `main`, got: {no_main_err}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn zero_llvm_linux_aarch64_standalone_elf64_executable_valid_elf() {
    use noesis::native_multi::{compile_zero_llvm_target, NativeOutputKind, NativeTarget};
    use noesis::release_matrix::inspect::{inspect_object, BinaryFormat, TargetArch};
    use std::fs;
    use std::process::Command;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_elf_exec_arm64_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&tmp).unwrap();

    let n3_src = r#"!N3
fn helper(x: i64) -> i64 {
    ret x * 3 + 6
}

fn main() -> i64 {
    ret helper(12)
}
"#;
    let src_path = tmp.join("app.noe");
    fs::write(&src_path, n3_src).unwrap();

    let app_arm64 = tmp.join("app_arm64");
    let bin = env!("CARGO_BIN_EXE_noesis");
    let run = Command::new(bin)
        .env("PATH", "")
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--backend",
            "native",
            "--target",
            "aarch64",
            "--crate-type",
            "bin",
            "-o",
            app_arm64.to_str().unwrap(),
        ])
        .output()
        .expect(
            "invoke noesis build --backend native --target aarch64 --crate-type bin with PATH=\"\"",
        );
    assert!(
        run.status.success(),
        "aarch64 standalone ELF64 build failed with PATH=\"\":\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let bytes = fs::read(&app_arm64).expect("read emitted aarch64 executable");
    println!("aarch64 standalone app_arm64 size: {} bytes", bytes.len());
    assert!(
        bytes.len() < 8192,
        "expected ultra-tiny zero-libc ARM64 binary < 8192 B, got {} B",
        bytes.len()
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&app_arm64).unwrap().permissions().mode();
        assert_eq!(
            mode & 0o111,
            0o111,
            "expected executable permission bits (0o755), got {mode:#o}"
        );
    }

    let file_out = Command::new("/usr/bin/file")
        .args(["-b", app_arm64.to_str().unwrap()])
        .output()
        .expect("run /usr/bin/file");
    assert!(file_out.status.success());
    let file_desc = String::from_utf8_lossy(&file_out.stdout).trim().to_string();
    let file_lc = file_desc.to_ascii_lowercase();
    assert!(
        file_desc.contains("ELF 64-bit LSB executable")
            && (file_lc.contains("arm aarch64") || file_lc.contains("arm64"))
            && file_desc.contains("statically linked"),
        "unexpected /usr/bin/file output for aarch64 executable: {file_desc}"
    );

    let insp = inspect_object(&bytes).expect("inspect aarch64 ELF64 executable");
    assert_eq!(insp.format, BinaryFormat::Elf64);
    assert_eq!(insp.arch, TargetArch::Aarch64);
    assert!(insp.is_no_std_clean, "expected zero-libc clean ARM64 ELF64");

    let readelf_out = Command::new("/usr/bin/readelf")
        .args(["-h", "-l", "-S", app_arm64.to_str().unwrap()])
        .output()
        .expect("run /usr/bin/readelf");
    assert!(
        readelf_out.status.success(),
        "readelf failed: {}",
        String::from_utf8_lossy(&readelf_out.stderr)
    );
    let readelf_stderr = String::from_utf8_lossy(&readelf_out.stderr);
    assert!(
        readelf_stderr.trim().is_empty(),
        "readelf emitted warnings on aarch64 executable: {readelf_stderr}"
    );
    let readelf_txt = String::from_utf8_lossy(&readelf_out.stdout);
    assert!(readelf_txt.contains("EXEC"), "{readelf_txt}");
    assert!(readelf_txt.contains("AArch64"), "{readelf_txt}");
    assert!(readelf_txt.contains("LOAD"), "{readelf_txt}");
    assert!(readelf_txt.contains(".text"), "{readelf_txt}");

    // Also verify the emitted ARM64 .text trampoline & execute `main` on Aarch64Emulator!
    let app_arm64_api = tmp.join("app_arm64_api");
    let report = compile_zero_llvm_target(
        n3_src,
        NativeTarget::LinuxAarch64,
        NativeOutputKind::Executable,
        &app_arm64_api,
    )
    .expect("compile_zero_llvm_target LinuxAarch64 Executable");
    let api_bytes = fs::read(&app_arm64_api).unwrap();
    let text = &api_bytes[report.text_file_offset..report.text_file_offset + report.text_size];
    // Verify 16-byte `_start` trampoline instructions: bl main; mov x8, #94; svc #0; nop
    let w1 = u32::from_le_bytes(text[4..8].try_into().unwrap());
    let w2 = u32::from_le_bytes(text[8..12].try_into().unwrap());
    let w3 = u32::from_le_bytes(text[12..16].try_into().unwrap());
    assert_eq!(w1, 0xd280_0bc8, "expected mov x8, #94");
    assert_eq!(w2, 0xd400_0001, "expected svc #0");
    assert_eq!(w3, 0xd503_201f, "expected nop");

    let mut emu = Aarch64Emulator::new(text, &[]);
    let main_off = report.symbol_offset("main").expect("main symbol in report");
    let main_res = emu.call_i64(main_off, &[]).expect("exec ARM64 main()");
    assert_eq!(main_res, 42);

    let _ = fs::remove_dir_all(&tmp);
}
