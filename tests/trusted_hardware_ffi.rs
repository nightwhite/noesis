use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use noesis::sys::frontend::{
    compile_frontend_to_sys, compile_trusted_shared_lib, compile_trusted_shared_lib_named,
    compute_repr_c_layouts, compute_source_blake3_hex, emit_trusted_llvm_ir, enforce_app_iron_law,
    lower_frontend_source, render_trusted_lens_json, render_trusted_lens_report,
    verify_trusted_module, verify_trusted_source, AbiTarget, FrontendErrorKind, TrustedCapability,
    TrustedErrorKind, TrustedManifestPolicy, TrustedModuleGrant, TrustedPolicy,
    ERR_TRUSTED_BOUNDARY,
};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

fn unique_tmp_so(tag: &str) -> PathBuf {
    let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    PathBuf::from(format!(
        "/tmp/libnoesis_m6_pr6_trusted_{tag}_{}_{id}.so",
        std::process::id()
    ))
}

struct LoadedSo {
    handle: *mut c_void,
    path: PathBuf,
}

impl LoadedSo {
    fn open(path: PathBuf) -> Self {
        let c_path = CString::new(path.to_str().expect("utf8 path")).unwrap();
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        assert!(!handle.is_null(), "dlopen failed for `{}`", path.display());
        Self { handle, path }
    }

    unsafe fn sym<T: Copy>(&self, name: &str) -> T {
        let c_name = CString::new(name).unwrap();
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        assert!(!ptr.is_null(), "dlsym failed for `{name}`");
        unsafe { std::mem::transmute_copy(&ptr) }
    }
}

impl Drop for LoadedSo {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.handle);
        }
        let _ = fs::remove_file(&self.path);
    }
}

// ============================================================================
// 1. Iron Law Enforcement (`0 trusted` in application code by default, E3008)
// ============================================================================

#[test]
fn iron_law_rejects_extern_c_in_normal_n2_module_with_e3008() {
    let src = r#"
!N2
extern "C" fn abs %0:i32 -> i32
fn f %0:i32 -> i32
  %1:i32 = extern_call abs %0
  ret %1
end
"#;
    let err = lower_frontend_source(src).expect_err("normal !N2 must reject extern \"C\"");
    assert_eq!(err.kind, FrontendErrorKind::TrustedBoundaryViolation);
    assert!(
        err.message.contains(ERR_TRUSTED_BOUNDARY),
        "expected E3008 in error: {err}"
    );

    let terr = enforce_app_iron_law("app_main", src).expect_err("iron law must reject");
    assert_eq!(terr.code, ERR_TRUSTED_BOUNDARY);
    assert_eq!(terr.kind, TrustedErrorKind::BoundaryViolation);
    assert_eq!(terr.line, Some(3));

    let verr = verify_trusted_source(src, &TrustedPolicy::AllowAll)
        .expect_err("non-trusted header with extern \"C\" must fail with E3008");
    assert_eq!(verr.code, ERR_TRUSTED_BOUNDARY);
    assert_eq!(verr.kind, TrustedErrorKind::BoundaryViolation);
}

#[test]
fn iron_law_rejects_volatile_mmio_in_normal_n2_module_with_e3008() {
    let ld_src = r#"
!N2
fn read_mmio %0:usize -> u32
  %1:u32 = volatile_ld u32 %0 0
  ret %1
end
"#;
    let err1 = compile_frontend_to_sys(ld_src).expect_err("volatile_ld must fail in !N2");
    assert_eq!(err1.kind, FrontendErrorKind::TrustedBoundaryViolation);
    assert!(err1.message.contains("E3008"));

    let st_src = r#"
!N2
fn write_mmio %0:usize %1:u32 -> void
  volatile_st u32 %0 4 %1
  ret
end
"#;
    let err2 = compile_frontend_to_sys(st_src).expect_err("volatile_st must fail in !N2");
    assert_eq!(err2.kind, FrontendErrorKind::TrustedBoundaryViolation);
    assert!(err2.message.contains("E3008"));
}

#[test]
fn iron_law_rejects_inline_asm_and_raw_ptr_in_normal_n2_module_with_e3008() {
    let forbidden_cases = [
        ("asm", "!N2\nfn f -> void\n  asm \"nop\"\n  ret\nend\n"),
        ("ptr<u8>", "!N2\nfn f %0:ptr<u8> -> u8\n  ret 0\nend\n"),
        (
            "const_ptr<void>",
            "!N2\nfn f %0:const_ptr<void> -> usize\n  ret 0\nend\n",
        ),
        (
            "cb<...>",
            "!N2\nfn f %0:cb<(i32) -> i32> -> i32\n  ret 0\nend\n",
        ),
        (
            "repr(C)",
            "!N2\nrepr(C) struct S\n  x: u32\nend\nfn f -> i32\n  ret 0\nend\n",
        ),
    ];

    for (label, src) in forbidden_cases {
        let err = lower_frontend_source(src)
            .unwrap_or_else(|e| e.to_string())
            .to_string();
        assert!(
            err.contains("E3008"),
            "case `{label}` expected E3008, got: {err}"
        );
        let terr = enforce_app_iron_law("app", src).expect_err("must trigger E3008");
        assert_eq!(terr.code, "E3008", "case `{label}`");
        assert_eq!(terr.kind, TrustedErrorKind::BoundaryViolation);
    }

    // Ensure comments and unrelated identifiers containing substrings are NEVER false-positived.
    let safe_app = r#"
!N2
// Comments mentioning extern "C", volatile_ld, asm, ptr<u8> are ignored.
fn pointer_asm_external_sum %0:i32 %1:i32 -> i32
  %2:i32 = add %0 %1
  ret %2
end
"#;
    enforce_app_iron_law("safe_app", safe_app).expect("safe app must pass iron law");
    compile_frontend_to_sys(safe_app).expect("safe app must compile cleanly");
}

#[test]
fn iron_law_rejects_trusted_module_under_forbid_all_policy_with_e3008() {
    let trusted_src = r#"
!N2 trusted [ffi] "minimal libc abs wrapper"
extern "C" fn abs %x:i32 -> i32
fn safe_abs %x:i32 -> i32
  %r:i32 = extern_call abs %x
  ret %r
end
"#;
    // Default policy is ForbidAll!
    assert_eq!(TrustedPolicy::default(), TrustedPolicy::ForbidAll);

    let verr = verify_trusted_source(trusted_src, &TrustedPolicy::ForbidAll)
        .expect_err("ForbidAll must reject !N2 trusted");
    assert_eq!(verr.code, "E3008");
    assert_eq!(verr.kind, TrustedErrorKind::BoundaryViolation);

    // Normal application frontend pipeline also rejects `!N2 trusted` with E3008.
    let ferr = compile_frontend_to_sys(trusted_src)
        .expect_err("application compiler must reject !N2 trusted");
    assert_eq!(ferr.kind, FrontendErrorKind::TrustedBoundaryViolation);
    assert!(ferr.message.contains("E3008"));
}

#[test]
fn capability_gate_rejects_undeclared_mmio_asm_ffi_with_e3008() {
    // 1. `[ffi]` module attempting `volatile_ld` (missing `mmio`)
    let mmio_in_ffi = r#"
!N2 trusted [ffi]
fn bad_mmio %base:ptr<u32> -> u32
  %v:u32 = volatile_ld u32 %base 0
  ret %v
end
"#;
    let e1 = verify_trusted_source(mmio_in_ffi, &TrustedPolicy::AllowAll)
        .expect_err("mmio without [mmio] cap must fail");
    assert_eq!(e1.code, "E3008");
    assert_eq!(e1.kind, TrustedErrorKind::CapabilityDenied);

    // 2. `[ffi]` module attempting `asm` (missing `asm`)
    let asm_in_ffi = r#"
!N2 trusted [ffi]
fn bad_asm -> void
  asm "nop"
  ret
end
"#;
    let e2 = verify_trusted_source(asm_in_ffi, &TrustedPolicy::AllowAll)
        .expect_err("asm without [asm] cap must fail");
    assert_eq!(e2.code, "E3008");
    assert_eq!(e2.kind, TrustedErrorKind::CapabilityDenied);

    // 3. `[mmio]` module attempting `extern "C"` (missing `ffi`)
    let ffi_in_mmio = r#"
!N2 trusted [mmio]
extern "C" fn abs %x:i32 -> i32
fn bad_ffi %x:i32 -> i32
  %r:i32 = extern_call abs %x
  ret %r
end
"#;
    let e3 = verify_trusted_source(ffi_in_mmio, &TrustedPolicy::AllowAll)
        .expect_err("extern \"C\" without [ffi] cap must fail");
    assert_eq!(e3.code, "E3008");
    assert_eq!(e3.kind, TrustedErrorKind::CapabilityDenied);

    // 4. `[asm]` module attempting `volatile_st` (missing `mmio`)
    let st_in_asm = r#"
!N2 trusted [asm]
fn bad_st %base:ptr<u32> %val:u32 -> void
  volatile_st u32 %base 0 %val
  ret
end
"#;
    let e4 = verify_trusted_source(st_in_asm, &TrustedPolicy::AllowAll)
        .expect_err("volatile_st without [mmio] cap must fail");
    assert_eq!(e4.code, "E3008");
    assert_eq!(e4.kind, TrustedErrorKind::CapabilityDenied);
}

#[test]
fn manifest_policy_enforces_module_name_blake3_hash_and_capability_subset() {
    let src = r#"
!N2 trusted [mmio] "UART0 status register poll"
fn uart_status %base:const_ptr<u32> -> u32
  %v:u32 = volatile_ld u32 %base 0
  ret %v
end
"#;
    let digest = compute_source_blake3_hex(src);
    assert_eq!(digest.len(), 64);

    // Exact manifest match succeeds and records auditor metadata.
    let grant = TrustedModuleGrant::new("uart_pal", &digest, [TrustedCapability::Mmio])
        .with_auditor("sec-review@noesis");
    let manifest = TrustedManifestPolicy::new().with_grant(grant);
    let verified = verify_trusted_module(
        "uart_pal",
        src,
        &TrustedPolicy::AllowManifest(manifest.clone()),
        AbiTarget::host(),
    )
    .expect("exact manifest grant must succeed");
    assert_eq!(verified.certificate.policy_mode, "manifest_verified");
    assert_eq!(
        verified.certificate.auditor.as_deref(),
        Some("sec-review@noesis")
    );
    assert_eq!(verified.certificate.blake3_hex, digest);

    // Wrong module name -> E3008 ManifestViolation.
    let wrong_name = verify_trusted_module(
        "unregistered_pal",
        src,
        &TrustedPolicy::AllowManifest(manifest.clone()),
        AbiTarget::host(),
    )
    .expect_err("unlisted module name must fail");
    assert_eq!(wrong_name.code, "E3008");
    assert_eq!(wrong_name.kind, TrustedErrorKind::ManifestViolation);

    // 1-byte source modification -> BLAKE3 mismatch -> E3008 ManifestViolation.
    let tampered_src = src.replace("volatile_ld u32 %base 0", "volatile_ld u32 %base 4");
    let tampered = verify_trusted_module(
        "uart_pal",
        &tampered_src,
        &TrustedPolicy::AllowManifest(manifest),
        AbiTarget::host(),
    )
    .expect_err("tampered source must fail BLAKE3 verification");
    assert_eq!(tampered.code, "E3008");
    assert_eq!(tampered.kind, TrustedErrorKind::ManifestViolation);
    assert!(tampered.message.contains("BLAKE3-256"));

    // Manifest grants ONLY [ffi], module requests [ffi, mmio] -> E3008 CapabilityDenied.
    let over_priv_src = r#"
!N2 trusted [ffi, mmio]
fn f %base:const_ptr<u32> -> u32
  %v:u32 = volatile_ld u32 %base 0
  ret %v
end
"#;
    let narrow_manifest = TrustedManifestPolicy::new().allow_source(
        "narrow_pal",
        over_priv_src,
        [TrustedCapability::Ffi],
    );
    let cap_err = verify_trusted_module(
        "narrow_pal",
        over_priv_src,
        &TrustedPolicy::AllowManifest(narrow_manifest),
        AbiTarget::host(),
    )
    .expect_err("manifest capability subset violation must fail");
    assert_eq!(cap_err.code, "E3008");
    assert_eq!(cap_err.kind, TrustedErrorKind::CapabilityDenied);

    // Unrestricted `!N2 trusted` header requests all 3 caps -> fails when manifest only grants [ffi].
    let unrestricted_src = r#"
!N2 trusted
fn f %x:i32 -> i32
  ret %x
end
"#;
    let ffi_only_manifest = TrustedManifestPolicy::new().allow_source(
        "unrestricted_pal",
        unrestricted_src,
        [TrustedCapability::Ffi],
    );
    let unres_err = verify_trusted_module(
        "unrestricted_pal",
        unrestricted_src,
        &TrustedPolicy::AllowManifest(ffi_only_manifest),
        AbiTarget::host(),
    )
    .expect_err("unrestricted header must not bypass narrow manifest grant");
    assert_eq!(unres_err.code, "E3008");
    assert_eq!(unres_err.kind, TrustedErrorKind::CapabilityDenied);
}

// ============================================================================
// 2. `repr(C)` ABI Layout Engine Parity (x86_64 & aarch64 vs Rust `#[repr(C)]`)
// ============================================================================

#[repr(C)]
struct RustPaddedMixed {
    tag: u8,
    count: u32,
    flag: bool,
    wide: u64,
    half: i16,
    ratio: f32,
    precise: f64,
    ptr: *mut u8,
    len: usize,
    big: i128,
    tail: u8,
}

#[test]
fn repr_c_layout_exact_parity_with_rust_padded_and_mixed_scalars() {
    let src = r#"
!N2 trusted [ffi]
repr(C) struct PaddedMixed
  tag: u8
  count: u32
  flag: bool
  wide: u64
  half: i16
  ratio: f32
  precise: f64
  ptr: ptr<u8>
  len: usize
  big: i128
  tail: u8
end
fn dummy -> i32
  ret 0
end
"#;

    for target in [AbiTarget::X86_64, AbiTarget::Aarch64] {
        let layouts = compute_repr_c_layouts(src, target).expect("repr(C) layout must compute");
        let lay = &layouts["PaddedMixed"];
        assert_eq!(lay.target, target);
        assert_eq!(
            lay.size,
            size_of::<RustPaddedMixed>(),
            "size mismatch ({target})"
        );
        assert_eq!(
            lay.align,
            align_of::<RustPaddedMixed>(),
            "align mismatch ({target})"
        );

        let expected_offsets = [
            ("tag", offset_of!(RustPaddedMixed, tag)),
            ("count", offset_of!(RustPaddedMixed, count)),
            ("flag", offset_of!(RustPaddedMixed, flag)),
            ("wide", offset_of!(RustPaddedMixed, wide)),
            ("half", offset_of!(RustPaddedMixed, half)),
            ("ratio", offset_of!(RustPaddedMixed, ratio)),
            ("precise", offset_of!(RustPaddedMixed, precise)),
            ("ptr", offset_of!(RustPaddedMixed, ptr)),
            ("len", offset_of!(RustPaddedMixed, len)),
            ("big", offset_of!(RustPaddedMixed, big)),
            ("tail", offset_of!(RustPaddedMixed, tail)),
        ];
        assert_eq!(lay.fields.len(), expected_offsets.len());
        for (fl, (name, off)) in lay.fields.iter().zip(expected_offsets.iter()) {
            assert_eq!(fl.name, *name);
            assert_eq!(fl.offset, *off, "offset mismatch for `{name}` on {target}");
        }
    }

    // Compile with clang-18 to also prove C11 `_Static_assert` agreement!
    let so = unique_tmp_so("repr_c_padded");
    compile_trusted_shared_lib(src, &TrustedPolicy::AllowAll, "noesis_t", &so)
        .expect("clang-18 _Static_assert must verify exact layout");
    let _ = fs::remove_file(&so);
}

#[repr(C)]
struct RustInner {
    a: u16,
    b: u64,
    c: [u8; 3],
}

#[repr(C)]
struct RustOuter {
    magic: u8,
    inner: RustInner,
    items: [RustInner; 2],
    bytes: [u8; 5],
    cb: Option<extern "C" fn(*mut RustOuter, i32) -> i32>,
    next: *mut RustOuter,
}

#[test]
fn repr_c_layout_exact_parity_nested_structs_fixed_arrays_and_self_ptr() {
    // Deliberately declare `Outer` BEFORE `Inner` to test forward-reference resolution & topo sort!
    let src = r#"
!N2 trusted [ffi]
repr(C) struct Outer
  magic: u8
  inner: Inner
  items: [Inner; 2]
  bytes: [u8; 5]
  cb: cb<(ptr<Outer>, i32) -> i32>
  next: ptr<Outer>
end

repr(C) struct Inner
  a: u16
  b: u64
  c: [u8; 3]
end

fn sizes_match -> usize
  %s:usize = sizeof Outer
  ret %s
end
"#;

    for target in [AbiTarget::X86_64, AbiTarget::Aarch64] {
        let layouts = compute_repr_c_layouts(src, target).expect("nested repr(C) must compute");
        let inner = &layouts["Inner"];
        assert_eq!(inner.size, size_of::<RustInner>());
        assert_eq!(inner.align, align_of::<RustInner>());
        assert_eq!(inner.fields[0].offset, offset_of!(RustInner, a));
        assert_eq!(inner.fields[1].offset, offset_of!(RustInner, b));
        assert_eq!(inner.fields[2].offset, offset_of!(RustInner, c));

        let outer = &layouts["Outer"];
        assert_eq!(outer.size, size_of::<RustOuter>());
        assert_eq!(outer.align, align_of::<RustOuter>());
        assert_eq!(outer.fields[0].offset, offset_of!(RustOuter, magic));
        assert_eq!(outer.fields[1].offset, offset_of!(RustOuter, inner));
        assert_eq!(outer.fields[2].offset, offset_of!(RustOuter, items));
        assert_eq!(outer.fields[3].offset, offset_of!(RustOuter, bytes));
        assert_eq!(outer.fields[4].offset, offset_of!(RustOuter, cb));
        assert_eq!(outer.fields[5].offset, offset_of!(RustOuter, next));
    }

    // Native compile verifies every C11 `_Static_assert` and executes `sizeof Outer`.
    let so = unique_tmp_so("repr_c_nested");
    compile_trusted_shared_lib(src, &TrustedPolicy::AllowAll, "t_abi", &so)
        .expect("nested repr(C) with self-ptr & callback must compile with _Static_assert");
    let lib = LoadedSo::open(so);
    let f: unsafe extern "C" fn() -> usize = unsafe { lib.sym("t_abi_sizes_match") };
    assert_eq!(unsafe { f() }, size_of::<RustOuter>());
}

#[test]
fn repr_c_rejects_recursive_by_value_cycle_empty_struct_and_non_c_abi_fields() {
    let cyclic = r#"
!N2 trusted [ffi]
repr(C) struct A
  b: B
end
repr(C) struct B
  a: A
end
fn f -> i32
  ret 0
end
"#;
    let e_cyc = verify_trusted_source(cyclic, &TrustedPolicy::AllowAll)
        .expect_err("by-value cycle must fail");
    assert_eq!(e_cyc.kind, TrustedErrorKind::ReprCAbiError);
    assert!(e_cyc.message.contains("cycle"));

    let empty = "!N2 trusted [ffi]\nrepr(C) struct Empty\nend\nfn f -> i32\n  ret 0\nend\n";
    let e_empty = verify_trusted_source(empty, &TrustedPolicy::AllowAll)
        .expect_err("empty repr(C) struct must fail");
    assert_eq!(e_empty.kind, TrustedErrorKind::ReprCAbiError);

    let non_repr_c = "!N2 trusted [ffi]\nstruct Plain\n  x: u32\nend\nfn f -> i32\n  ret 0\nend\n";
    let e_plain = verify_trusted_source(non_repr_c, &TrustedPolicy::AllowAll)
        .expect_err("plain struct must fail in trusted module");
    assert_eq!(e_plain.kind, TrustedErrorKind::ReprCAbiError);

    let bad_field =
        "!N2 trusted [ffi]\nrepr(C) struct Bad\n  s: ro<u8>\nend\nfn f -> i32\n  ret 0\nend\n";
    let e_field = verify_trusted_source(bad_field, &TrustedPolicy::AllowAll)
        .expect_err("ro<u8> field must fail in repr(C)");
    assert_eq!(e_field.kind, TrustedErrorKind::ReprCAbiError);

    let zero_arr = "!N2 trusted [ffi]\nrepr(C) struct ZeroArr\n  buf: [u8; 0]\nend\nfn f -> i32\n  ret 0\nend\n";
    let e_zarr =
        verify_trusted_source(zero_arr, &TrustedPolicy::AllowAll).expect_err("[u8; 0] must fail");
    assert_eq!(e_zarr.kind, TrustedErrorKind::ReprCAbiError);
}

// ============================================================================
// 3. `extern "C"` Foreign Functions, Type Checking & C Callbacks
// ============================================================================

#[test]
fn extern_c_rejects_non_c_abi_types_and_signature_mismatches() {
    let bad_extern_types = [
        "extern \"C\" fn bad %0:ro<u8> -> usize",
        "extern \"C\" fn bad %0:mut<f32> -> void",
        "extern \"C\" fn bad %0:own<u8> -> void",
        "extern \"C\" fn bad %0:str -> usize",
        "extern \"C\" fn bad %0:arena -> void",
        "extern \"C\" fn bad %0:i32 -> res<u64, u32>",
        "extern \"C\" fn bad %0:f16 -> f16",
    ];
    for decl in bad_extern_types {
        let src = format!("!N2 trusted [ffi]\n{decl}\nfn f -> i32\n  ret 0\nend\n");
        let err = verify_trusted_source(&src, &TrustedPolicy::AllowAll)
            .expect_err("non-C-ABI type across extern \"C\" must be rejected");
        assert_eq!(err.kind, TrustedErrorKind::FfiAbiError, "decl: {decl}");
    }

    // Passing `const_ptr<u8>` where mutable `ptr<u8>` is required must fail.
    let const_mut_err = r#"
!N2 trusted [ffi]
extern "C" fn mutate_buf %p:ptr<u8> -> void
fn bad_caller %p:const_ptr<u8> -> void
  extern_call mutate_buf %p
  ret
end
"#;
    let err = verify_trusted_source(const_mut_err, &TrustedPolicy::AllowAll)
        .expect_err("const_ptr -> ptr must fail");
    assert_eq!(err.kind, TrustedErrorKind::FfiAbiError);

    // `fn_ptr` on a function taking safe `!N2` slices (`ro<u8>`) must fail C-ABI check.
    let bad_fn_ptr = r#"
!N2 trusted [ffi]
fn slice_fn %s:ro<u8> -> usize
  %n:usize = len %s
  ret %n
end
fn get_fp -> cb<(ptr<u8>) -> usize>
  %fp:cb<(ptr<u8>) -> usize> = fn_ptr slice_fn
  ret %fp
end
"#;
    let err_fp = verify_trusted_source(bad_fn_ptr, &TrustedPolicy::AllowAll)
        .expect_err("fn_ptr on slice function must fail");
    assert_eq!(err_fp.kind, TrustedErrorKind::FfiAbiError);
}

#[test]
fn native_extern_c_libc_abs_strlen_and_memcmp() {
    let src = r#"
!N2 trusted [ffi] "POSIX libc string and math FFI bridge"
extern "C" fn abs %x:i32 -> i32
extern "C" fn strlen %s:const_ptr<u8> -> usize
extern "C" fn memcmp %a:const_ptr<void> %b:const_ptr<void> %n:usize -> i32

fn abs_sum %a:i32 %b:i32 -> i32
  %aa:i32 = extern_call abs %a
  %bb:i32 = extern_call abs %b
  %sum:i32 = add %aa %bb
  ret %sum
end

fn cstr_len %s:const_ptr<u8> -> usize
  %n:usize = extern_call strlen %s
  ret %n
end

fn slices_cmp %a:ro<u8> %b:ro<u8> -> i32
  %na:usize = len %a
  %nb:usize = len %b
  %n:usize = min %na %nb
  %pa:const_ptr<u8> = slice_as_ptr %a
  %pb:const_ptr<u8> = slice_as_ptr %b
  %va:const_ptr<void> = ptr_cast const_ptr<void> %pa
  %vb:const_ptr<void> = ptr_cast const_ptr<void> %pb
  %cmp:i32 = extern_call memcmp %va %vb %n
  ret %cmp
end
"#;

    let so = unique_tmp_so("libc_ffi");
    let artifacts = compile_trusted_shared_lib(src, &TrustedPolicy::AllowAll, "t_libc", &so)
        .expect("libc FFI trusted module must compile");
    assert_eq!(artifacts.certificate.extern_imports.len(), 3);

    let lib = LoadedSo::open(so);
    unsafe {
        let f_abs_sum: extern "C" fn(i32, i32) -> i32 = lib.sym("t_libc_abs_sum");
        assert_eq!(f_abs_sum(-42, -58), 100);
        assert_eq!(f_abs_sum(17, -3), 20);
        assert_eq!(f_abs_sum(0, 0), 0);

        let f_strlen: extern "C" fn(*const u8) -> usize = lib.sym("t_libc_cstr_len");
        let s1 = CString::new("noesis-trusted-ffi").unwrap();
        let s2 = CString::new("").unwrap();
        assert_eq!(f_strlen(s1.as_ptr().cast()), 18);
        assert_eq!(f_strlen(s2.as_ptr().cast()), 0);

        let f_cmp: extern "C" fn(*const u8, usize, *const u8, usize) -> i32 =
            lib.sym("t_libc_slices_cmp");
        let a = b"alpha_123";
        let b = b"alpha_123";
        let c = b"alpha_129";
        assert_eq!(f_cmp(a.as_ptr(), a.len(), b.as_ptr(), b.len()), 0);
        assert!(f_cmp(a.as_ptr(), a.len(), c.as_ptr(), c.len()) < 0);
        assert!(f_cmp(c.as_ptr(), c.len(), a.as_ptr(), a.len()) > 0);
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct SensorFrame {
    id: u32,
    flags: u8,
    samples: [i32; 4],
    scale: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct SensorSummary {
    id: u32,
    callback_score: i64,
    scaled_total: f64,
    frame_size: usize,
}

static CALLBACK_INVOCATIONS: AtomicI32 = AtomicI32::new(0);

extern "C" fn rust_host_frame_callback(frame: *const SensorFrame, bonus: i32) -> i64 {
    CALLBACK_INVOCATIONS.fetch_add(1, Ordering::SeqCst);
    let f = unsafe { &*frame };
    let sample_sum: i64 = f.samples.iter().map(|&v| i64::from(v)).sum();
    sample_sum * i64::from(f.id) + i64::from(bonus) + i64::from(f.flags)
}

#[test]
fn native_extern_c_repr_c_struct_and_rust_callback_roundtrip() {
    let src = r#"
!N2 trusted [ffi] "SensorFrame repr(C) + Rust extern C callback bridge"

repr(C) struct SensorFrame
  id: u32
  flags: u8
  samples: [i32; 4]
  scale: f64
end

repr(C) struct SensorSummary
  id: u32
  callback_score: i64
  scaled_total: f64
  frame_size: usize
end

fn process_frame %frame:ptr<SensorFrame> %bonus:i32 %cb:cb<(const_ptr<SensorFrame>, i32) -> i64> -> SensorSummary
  %old_flags:u8 = ptr_field_get %frame flags
  %new_flags:u8 = or %old_flags 0x80
  ptr_field_set %frame flags %new_flags

  // Boost samples[2] in-place before invoking host Rust callback
  %s2:i32 = ptr_field_get %frame samples.2
  %s2_new:i32 = add %s2 10
  ptr_field_set %frame samples.2 %s2_new

  %score:i64 = cb_call %cb %frame %bonus

  %s0:i32 = ptr_field_get %frame samples.0
  %s1:i32 = ptr_field_get %frame samples.1
  %s3:i32 = ptr_field_get %frame samples.3
  %t01:i32 = add %s0 %s1
  %t23:i32 = add %s2_new %s3
  %tot_i:i32 = add %t01 %t23
  %tot_f:f64 = cast f64 %tot_i
  %sc:f64 = ptr_field_get %frame scale
  %scaled:f64 = mul %tot_f %sc

  %fid:u32 = ptr_field_get %frame id
  %fsz:usize = sizeof SensorFrame
  %summary:SensorSummary = struct_make SensorSummary %fid %score %scaled %fsz
  ret %summary
end
"#;

    let so = unique_tmp_so("repr_c_callback");
    let artifacts = compile_trusted_shared_lib(src, &TrustedPolicy::AllowAll, "t_cb", &so)
        .expect("repr(C) struct + callback module must compile");
    assert_eq!(artifacts.certificate.callback_sites.len(), 1);

    let lib = LoadedSo::open(so);
    let f_proc: extern "C" fn(
        *mut SensorFrame,
        i32,
        extern "C" fn(*const SensorFrame, i32) -> i64,
    ) -> SensorSummary = unsafe { lib.sym("t_cb_process_frame") };

    let before = CALLBACK_INVOCATIONS.load(Ordering::SeqCst);
    let mut frame = SensorFrame {
        id: 7,
        flags: 0x05,
        samples: [10, 20, 30, 40],
        scale: 2.5,
    };
    let summary = f_proc(&mut frame, 1000, rust_host_frame_callback);

    assert_eq!(CALLBACK_INVOCATIONS.load(Ordering::SeqCst), before + 1);
    // Verify in-place mutation of repr(C) struct fields
    assert_eq!(frame.flags, 0x85);
    assert_eq!(frame.samples, [10, 20, 40, 40]);
    // sample_sum = 10+20+40+40 = 110; callback_score = 110 * 7 + 1000 + 0x85 (133) = 1903
    assert_eq!(summary.id, 7);
    assert_eq!(summary.callback_score, 110 * 7 + 1000 + 0x85);
    assert!((summary.scaled_total - 275.0).abs() < 1e-12);
    assert_eq!(summary.frame_size, size_of::<SensorFrame>());
}

#[test]
fn native_noesis_fn_ptr_callback_passed_to_libc_qsort() {
    let src = r#"
!N2 trusted [ffi] "Pass Noesis-compiled comparator fn_ptr into libc qsort"

extern "C" fn qsort %base:ptr<void> %nmemb:usize %size:usize %cmp:cb<(const_ptr<void>, const_ptr<void>) -> i32> -> void

fn cmp_i32 %a:const_ptr<void> %b:const_ptr<void> -> i32
  %pa:const_ptr<i32> = ptr_cast const_ptr<i32> %a
  %pb:const_ptr<i32> = ptr_cast const_ptr<i32> %b
  %va:i32 = ptr_ld %pa 0
  %vb:i32 = ptr_ld %pb 0
  %is_lt:bool = lt %va %vb
  %is_gt:bool = gt %va %vb
  %gt_res:i32 = sel %is_gt 1 0
  %res:i32 = sel %is_lt -1 %gt_res
  ret %res
end

fn sort_i32_via_qsort %buf:mut<i32> -> void
  %n:usize = len %buf
  %p:ptr<i32> = slice_as_ptr %buf
  %vp:ptr<void> = ptr_cast ptr<void> %p
  %elem_sz:usize = sizeof i32
  %cmp_fp:cb<(const_ptr<void>, const_ptr<void>) -> i32> = fn_ptr cmp_i32
  extern_call qsort %vp %n %elem_sz %cmp_fp
  ret
end
"#;

    let so = unique_tmp_so("libc_qsort_cb");
    compile_trusted_shared_lib(src, &TrustedPolicy::AllowAll, "t_qsort", &so)
        .expect("qsort fn_ptr callback module must compile");

    let lib = LoadedSo::open(so);
    let f_sort: extern "C" fn(*mut i32, usize) = unsafe { lib.sym("t_qsort_sort_i32_via_qsort") };

    let mut data = vec![42, -7, 100, 0, -999, 7, 42, i32::MIN, i32::MAX, 1];
    let mut expected = data.clone();
    expected.sort();

    f_sort(data.as_mut_ptr(), data.len());
    assert_eq!(data, expected);
}

// ============================================================================
// 4. Hardware MMIO `volatile_ld` / `volatile_st`
// ============================================================================

#[test]
fn native_mmio_volatile_ld_st_register_bank_sequence_and_bit_ops() {
    let src = r#"
!N2 trusted [mmio] "Simulated PCIe BAR0 MMIO register bank driver"

fn mmio_configure_and_read %bar0:ptr<u8> %enable_mask:u32 -> u64
  // Offset 0: u32 CTRL register (RMW bit set)
  %ctrl0:u32 = volatile_ld u32 %bar0 0
  %ctrl1:u32 = or %ctrl0 %enable_mask
  volatile_st u32 %bar0 0 %ctrl1

  // Offset 4: u16 MODE + Offset 6: u8 IRQ + Offset 7: u8 STATUS
  volatile_st u16 %bar0 4 0x1234
  volatile_st u8 %bar0 6 0xAB
  %st_byte:u8 = volatile_ld u8 %bar0 7

  // Offset 8: u64 DMA_ADDR
  %dma:u64 = volatile_ld u64 %bar0 8
  %dma_next:u64 = add %dma 4096
  volatile_st u64 %bar0 8 %dma_next

  // Offset 16: i32 TEMP_OFFSET + Offset 24: i64 COUNTER
  %temp:i32 = volatile_ld i32 %bar0 16
  %temp2:i32 = sub %temp 5
  volatile_st i32 %bar0 16 %temp2

  %cnt:i64 = volatile_ld i64 %bar0 24
  %cnt2:i64 = add %cnt 100
  volatile_st i64 %bar0 24 %cnt2

  // Dynamic aligned register sweep across offsets 32, 36, 40, 44 (4x u32)
  var %acc:u64 = 0
  for_range %i 0 4
    %step:usize = mul %i 4
    %off:usize = add 32 %step
    %rval:u32 = volatile_ld u32 %bar0 %off
    %r64:u64 = cast u64 %rval
    %acc_next:u64 = add %acc %r64
    set %acc = %acc_next
  end

  %st64:u64 = cast u64 %st_byte
  %res:u64 = add %acc %st64
  ret %res
end
"#;

    let so = unique_tmp_so("mmio_bank");
    let artifacts = compile_trusted_shared_lib(src, &TrustedPolicy::AllowAll, "t_mmio", &so)
        .expect("MMIO driver must compile");
    assert_eq!(artifacts.certificate.mmio_accesses.len(), 12);

    let lib = LoadedSo::open(so);
    let f_mmio: extern "C" fn(*mut u8, u32) -> u64 =
        unsafe { lib.sym("t_mmio_mmio_configure_and_read") };

    // 8-byte aligned simulated 64-byte hardware MMIO register bank
    #[repr(C, align(8))]
    struct RegisterBank {
        bytes: [u8; 64],
    }
    let mut bank = RegisterBank { bytes: [0u8; 64] };
    // Initialize registers in native little-endian layout
    bank.bytes[0..4].copy_from_slice(&0x0000_0005u32.to_ne_bytes());
    bank.bytes[7] = 0x42; // STATUS
    bank.bytes[8..16].copy_from_slice(&0x0010_0000u64.to_ne_bytes()); // DMA_ADDR
    bank.bytes[16..20].copy_from_slice(&(-12i32).to_ne_bytes()); // TEMP_OFFSET
    bank.bytes[24..32].copy_from_slice(&(-50i64).to_ne_bytes()); // COUNTER
    for (idx, val) in [10u32, 20, 30, 40].iter().enumerate() {
        let off = 32 + idx * 4;
        bank.bytes[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    }

    let ret = f_mmio(bank.bytes.as_mut_ptr(), 0x0000_00F0);
    // acc = 10 + 20 + 30 + 40 = 100; + 0x42 (66) = 166
    assert_eq!(ret, 166);
    assert_eq!(
        u32::from_ne_bytes(bank.bytes[0..4].try_into().unwrap()),
        0x0000_00F5
    );
    assert_eq!(
        u16::from_ne_bytes(bank.bytes[4..6].try_into().unwrap()),
        0x1234
    );
    assert_eq!(bank.bytes[6], 0xAB);
    assert_eq!(
        u64::from_ne_bytes(bank.bytes[8..16].try_into().unwrap()),
        0x0010_1000
    );
    assert_eq!(
        i32::from_ne_bytes(bank.bytes[16..20].try_into().unwrap()),
        -17
    );
    assert_eq!(
        i64::from_ne_bytes(bank.bytes[24..32].try_into().unwrap()),
        50
    );
}

#[test]
fn mmio_o3_llvm_ir_preserves_every_volatile_load_and_store() {
    // 3 consecutive stores to the EXACT SAME MMIO register + 2 consecutive loads from it.
    // A non-volatile -O3 optimizer would dead-store-eliminate the first 2 stores and CSE the loads!
    let src = r#"
!N2 trusted [mmio] "Verify -O3 never eliminates or coalesces volatile MMIO ops"
fn mmio_handshake %reg:ptr<u32> -> u32
  volatile_st u32 %reg 0 1
  volatile_st u32 %reg 0 2
  volatile_st u32 %reg 0 3
  %a:u32 = volatile_ld u32 %reg 0
  %b:u32 = volatile_ld u32 %reg 0
  %sum:u32 = add %a %b
  ret %sum
end
"#;

    let ir = emit_trusted_llvm_ir(src, &TrustedPolicy::AllowAll, "t_vol")
        .expect("LLVM IR emission at -O3 must succeed");
    let volatile_stores = ir.matches("store volatile i32").count();
    let volatile_loads = ir.matches("load volatile i32").count();
    assert_eq!(
        volatile_stores, 3,
        "expected all 3 volatile stores preserved at -O3, got {volatile_stores}:\n{ir}"
    );
    assert_eq!(
        volatile_loads, 2,
        "expected both volatile loads preserved at -O3, got {volatile_loads}:\n{ir}"
    );
}

#[test]
fn mmio_rejects_misaligned_const_offsets_bad_widths_and_const_ptr_store() {
    let cases = [
        (
            "misaligned u32 offset 2",
            "!N2 trusted [mmio]\nfn f %b:ptr<u8> -> u32\n  %v:u32 = volatile_ld u32 %b 2\n  ret %v\nend\n",
        ),
        (
            "misaligned u64 offset 4",
            "!N2 trusted [mmio]\nfn f %b:ptr<u8> %v:u64 -> void\n  volatile_st u64 %b 4 %v\n  ret\nend\n",
        ),
        (
            "misaligned u16 offset 1",
            "!N2 trusted [mmio]\nfn f %b:ptr<u8> -> u16\n  %v:u16 = volatile_ld u16 %b 1\n  ret %v\nend\n",
        ),
        (
            "constant-folded misaligned offset 2+4=6 for u32",
            "!N2 trusted [mmio]\nfn f %b:ptr<u8> -> u32\n  %off:usize = add 2 4\n  %v:u32 = volatile_ld u32 %b %off\n  ret %v\nend\n",
        ),
        (
            "unsupported float MMIO width f32",
            "!N2 trusted [mmio]\nfn f %b:ptr<u8> -> f32\n  %v:f32 = volatile_ld f32 %b 0\n  ret %v\nend\n",
        ),
        (
            "volatile_st through const_ptr",
            "!N2 trusted [mmio]\nfn f %b:const_ptr<u32> -> void\n  volatile_st u32 %b 0 1\n  ret\nend\n",
        ),
    ];

    for (label, src) in cases {
        let err = verify_trusted_source(src, &TrustedPolicy::AllowAll)
            .expect_err(&format!("expected MmioError for `{label}`"));
        assert_eq!(
            err.kind,
            TrustedErrorKind::MmioError,
            "case `{label}`: {err}"
        );
    }
}

// ============================================================================
// 5. Structured Inline Assembly (`asm`)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[test]
fn native_x86_64_inline_asm_lea_and_bswap() {
    let src = r#"
!N2 trusted [asm] "x86_64 register arithmetic & byte-swap instructions"

fn lea_scale4 %base:u64 %idx:u64 -> u64
  asm "lea (%1, %2, 4), %0" out(%r:u64 = "=r") in(%base = "r", %idx = "r")
  ret %r
end

fn bswap64_hw %x:u64 -> u64
  asm "bswap %0" out(%r:u64 = "=r") in(%x = "0")
  ret %r
end

fn add_with_cc %a:i64 %b:i64 -> i64
  asm "add %2, %0" out(%r:i64 = "=r") in(%a = "0", %b = "r") clobber("cc")
  ret %r
end
"#;

    let so = unique_tmp_so("x86_asm_arith");
    let artifacts = compile_trusted_shared_lib(src, &TrustedPolicy::AllowAll, "t_asm", &so)
        .expect("x86_64 inline asm module must compile");
    assert_eq!(artifacts.certificate.asm_blocks.len(), 3);

    let lib = LoadedSo::open(so);
    unsafe {
        let f_lea: extern "C" fn(u64, u64) -> u64 = lib.sym("t_asm_lea_scale4");
        assert_eq!(f_lea(100, 25), 200);
        assert_eq!(f_lea(0x1000, 0x100), 0x1400);

        let f_bswap: extern "C" fn(u64) -> u64 = lib.sym("t_asm_bswap64_hw");
        let val = 0x0123_4567_89AB_CDEFu64;
        assert_eq!(f_bswap(val), val.swap_bytes());
        assert_eq!(f_bswap(0), 0);

        let f_add: extern "C" fn(i64, i64) -> i64 = lib.sym("t_asm_add_with_cc");
        assert_eq!(f_add(123_456, -23_456), 100_000);
        assert_eq!(f_add(-50, -75), -125);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn native_x86_64_inline_asm_rdtsc_monotonic_and_memory_barriers() {
    let src = r#"
!N2 trusted [asm] "x86_64 monotonic rdtsc cycle counter & memory barriers"

fn read_tsc -> u64
  asm "mfence" clobber("memory")
  asm "rdtsc" out(%lo:u32 = "=a", %hi:u32 = "=d")
  asm "" clobber("memory")
  %hi64:u64 = cast u64 %hi
  %lo64:u64 = cast u64 %lo
  %shifted:u64 = shl %hi64 32
  %tsc:u64 = or %shifted %lo64
  ret %tsc
end

fn nop_barrier_spin %iters:usize -> u64
  %t0:u64 = call read_tsc
  for_range %i 0 %iters
    asm "nop"
  end
  %t1:u64 = call read_tsc
  %delta:u64 = sub %t1 %t0
  ret %delta
end
"#;

    let so = unique_tmp_so("x86_asm_rdtsc");
    let artifacts = compile_trusted_shared_lib(src, &TrustedPolicy::AllowAll, "t_tsc", &so)
        .expect("rdtsc + barrier asm module must compile");
    assert_eq!(artifacts.certificate.asm_blocks.len(), 4);

    let lib = LoadedSo::open(so);
    unsafe {
        let f_tsc: extern "C" fn() -> u64 = lib.sym("t_tsc_read_tsc");
        let f_spin: extern "C" fn(usize) -> u64 = lib.sym("t_tsc_nop_barrier_spin");

        let t1 = f_tsc();
        let delta = f_spin(2048);
        let t2 = f_tsc();
        assert!(t1 > 0, "rdtsc returned 0");
        assert!(t2 > t1, "rdtsc not monotonic: t1={t1}, t2={t2}");
        assert!(delta > 0, "expected positive cycle delta across 2048 nops");
    }
}

#[test]
fn inline_asm_validation_rejects_bad_constraints_ssa_reuse_oob_operand_and_bad_clobber() {
    let cases = [
        (
            "non-fresh output SSA register",
            "!N2 trusted [asm]\nfn f %a:u64 -> u64\n  asm \"mov %1, %0\" out(%a:u64 = \"=r\") in(%a = \"r\")\n  ret %a\nend\n",
        ),
        (
            "undefined input register",
            "!N2 trusted [asm]\nfn f -> u64\n  asm \"mov %1, %0\" out(%r:u64 = \"=r\") in(%missing = \"r\")\n  ret %r\nend\n",
        ),
        (
            "output constraint missing =",
            "!N2 trusted [asm]\nfn f %a:u64 -> u64\n  asm \"mov %1, %0\" out(%r:u64 = \"r\") in(%a = \"r\")\n  ret %r\nend\n",
        ),
        (
            "input constraint starts with =",
            "!N2 trusted [asm]\nfn f %a:u64 -> u64\n  asm \"mov %1, %0\" out(%r:u64 = \"=r\") in(%a = \"=r\")\n  ret %r\nend\n",
        ),
        (
            "template operand %5 out of bounds",
            "!N2 trusted [asm]\nfn f %a:u64 -> u64\n  asm \"add %5, %0\" out(%r:u64 = \"=r\") in(%a = \"r\")\n  ret %r\nend\n",
        ),
        (
            "matching input constraint 2 out of bounds",
            "!N2 trusted [asm]\nfn f %a:u64 -> u64\n  asm \"bswap %0\" out(%r:u64 = \"=r\") in(%a = \"2\")\n  ret %r\nend\n",
        ),
        (
            "reserved stack pointer clobber rsp",
            "!N2 trusted [asm]\nfn f -> void\n  asm \"nop\" clobber(\"rsp\")\n  ret\nend\n",
        ),
        (
            "unknown bogus clobber",
            "!N2 trusted [asm]\nfn f -> void\n  asm \"nop\" clobber(\"totally_fake_reg\")\n  ret\nend\n",
        ),
        (
            "duplicate clobber",
            "!N2 trusted [asm]\nfn f -> void\n  asm \"nop\" clobber(\"cc\", \"cc\")\n  ret\nend\n",
        ),
        (
            "unbalanced parenthesis in template",
            "!N2 trusted [asm]\nfn f %a:u64 -> u64\n  asm \"lea (%1, %0\" out(%r:u64 = \"=r\") in(%a = \"r\")\n  ret %r\nend\n",
        ),
        (
            "empty template without clobber",
            "!N2 trusted [asm]\nfn f -> void\n  asm \"\"\n  ret\nend\n",
        ),
    ];

    for (label, src) in cases {
        let err = verify_trusted_source(src, &TrustedPolicy::AllowAll)
            .expect_err(&format!("expected AsmError for `{label}`"));
        assert_eq!(
            err.kind,
            TrustedErrorKind::AsmError,
            "case `{label}`: {err}"
        );
    }
}

// ============================================================================
// 6. `noesis lens` Audit Certificate & Manifest-Pinned Full Native Pipeline
// ============================================================================

#[test]
fn trusted_audit_certificate_and_lens_report_human_and_json_complete() {
    let src = r#"
!N2 trusted [ffi, mmio, asm] "PCIe telemetry device PAL & libc bridge"

repr(C) struct TelemetryHdr
  magic: u32
  version: u16
  flags: u8
  timestamp: u64
end

extern "C" fn abs %x:i32 -> i32

fn audit_driver %hdr:ptr<TelemetryHdr> %mmio:ptr<u32> %delta:i32 %hook:cb<(u32) -> u32> -> u32
  %mag:u32 = ptr_field_get %hdr magic
  %abs_d:i32 = extern_call abs %delta
  %abs_u:u32 = cast u32 %abs_d
  volatile_st u32 %mmio 0 %mag
  %status:u32 = volatile_ld u32 %mmio 4
  asm "mfence" clobber("memory")
  %hook_out:u32 = cb_call %hook %status
  %out:u32 = add %hook_out %abs_u
  ret %out
end
"#;

    let digest = compute_source_blake3_hex(src);
    let grant = TrustedModuleGrant::new(
        "pcie_telemetry_pal",
        &digest,
        [
            TrustedCapability::Ffi,
            TrustedCapability::Mmio,
            TrustedCapability::Asm,
        ],
    )
    .with_auditor("platform-security@noesis");
    let manifest = TrustedManifestPolicy::new().with_grant(grant);

    let verified = verify_trusted_module(
        "pcie_telemetry_pal",
        src,
        &TrustedPolicy::AllowManifest(manifest),
        AbiTarget::X86_64,
    )
    .expect("audit module must verify");

    let cert = &verified.certificate;
    assert_eq!(cert.module_name, "pcie_telemetry_pal");
    assert_eq!(cert.target, AbiTarget::X86_64);
    assert_eq!(cert.blake3_hex, digest);
    assert_eq!(cert.policy_mode, "manifest_verified");
    assert_eq!(cert.auditor.as_deref(), Some("platform-security@noesis"));
    assert_eq!(
        cert.rationale.as_deref(),
        Some("PCIe telemetry device PAL & libc bridge")
    );
    assert_eq!(cert.repr_c_layouts.len(), 1);
    assert_eq!(cert.repr_c_layouts[0].name, "TelemetryHdr");
    assert_eq!(cert.repr_c_layouts[0].size, 16);
    assert_eq!(cert.repr_c_layouts[0].align, 8);
    assert_eq!(cert.extern_imports.len(), 1);
    assert_eq!(cert.extern_imports[0].name, "abs");
    assert_eq!(cert.extern_imports[0].call_sites.len(), 1);
    assert_eq!(cert.callback_sites.len(), 1);
    assert_eq!(cert.mmio_accesses.len(), 2);
    assert!(cert.mmio_accesses[0].is_store);
    assert!(!cert.mmio_accesses[1].is_store);
    assert_eq!(cert.asm_blocks.len(), 1);
    assert_eq!(cert.asm_blocks[0].template, "mfence");
    assert!(
        cert.proof_obligations.len() >= 6,
        "expected >= 6 explicit proof obligations (ABI + FFI + 2 MMIO + ASM + callback), got {}",
        cert.proof_obligations.len()
    );

    // Human-readable `noesis lens` report checks
    let report = render_trusted_lens_report(cert);
    for needle in [
        "NOESIS (!N2 TRUSTED PAL)",
        "pcie_telemetry_pal",
        &digest,
        "manifest_verified",
        "platform-security@noesis",
        "PCIe telemetry device PAL & libc bridge",
        "TelemetryHdr",
        "extern \"C\" fn abs",
        "volatile_st u32",
        "volatile_ld u32",
        "asm \"mfence\"",
        "PO-001",
    ] {
        assert!(
            report.contains(needle),
            "lens report missing `{needle}`:\n{report}"
        );
    }

    // Machine-auditable JSON report checks
    let json = render_trusted_lens_json(cert);
    assert!(json.starts_with('{') && json.ends_with('}'));
    for needle in [
        "\"module\":\"pcie_telemetry_pal\"",
        &format!("\"blake3\":\"{digest}\""),
        "\"policy_mode\":\"manifest_verified\"",
        "\"auditor\":\"platform-security@noesis\"",
        "\"repr_c_layouts\":[{\"name\":\"TelemetryHdr\"",
        "\"extern_imports\":[{\"name\":\"abs\"",
        "\"mmio_accesses\":[",
        "\"asm_blocks\":[",
        "\"proof_obligations\":[",
    ] {
        assert!(
            json.contains(needle),
            "lens JSON missing `{needle}`:\n{json}"
        );
    }
    // Verify balanced braces/brackets outside strings in emitted JSON.
    let (mut braces, mut brackets, mut in_str, mut esc) = (0i32, 0i32, false, false);
    for ch in json.chars() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => braces += 1,
            '}' => braces -= 1,
            '[' => brackets += 1,
            ']' => brackets -= 1,
            _ => {}
        }
        assert!(braces >= 0 && brackets >= 0, "malformed JSON: {json}");
    }
    assert_eq!((braces, brackets, in_str), (0, 0, false));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn manifest_pinned_end_to_end_native_compile_and_execute() {
    let src = r#"
!N2 trusted [ffi, mmio, asm] "Unified kernel PAL combining libc FFI, MMIO, and x86_64 asm"
extern "C" fn abs %x:i32 -> i32

fn unified_pal_step %mmio:ptr<u32> %signed_val:i32 -> u64
  %pos:i32 = extern_call abs %signed_val
  %pos_u:u32 = cast u32 %pos
  volatile_st u32 %mmio 0 %pos_u
  asm "mfence" clobber("memory")
  %readback:u32 = volatile_ld u32 %mmio 0
  %r64:u64 = cast u64 %readback
  asm "lea (%1, %2, 4), %0" out(%scaled:u64 = "=r") in(%r64 = "r", %r64 = "r")
  ret %scaled
end
"#;

    let manifest = TrustedManifestPolicy::new().allow_source(
        "kernel_pal",
        src,
        [
            TrustedCapability::Ffi,
            TrustedCapability::Mmio,
            TrustedCapability::Asm,
        ],
    );
    let policy = TrustedPolicy::AllowManifest(manifest);

    let so = unique_tmp_so("manifest_e2e");
    let artifacts = compile_trusted_shared_lib_named("kernel_pal", src, &policy, "kpal", &so)
        .expect("manifest-pinned compile must succeed");
    assert_eq!(artifacts.certificate.policy_mode, "manifest_verified");

    let lib = LoadedSo::open(so);
    let f_step: extern "C" fn(*mut u32, i32) -> u64 = unsafe { lib.sym("kpal_unified_pal_step") };
    let mut reg: u32 = 0;
    // abs(-11) = 11 -> volatile_st 11 -> mfence -> volatile_ld 11 -> lea (11 + 11*4) = 55
    assert_eq!(f_step(&mut reg as *mut u32, -11), 55);
    assert_eq!(reg, 11);

    // Tamper 1 byte -> compile MUST fail with E3008 and MUST NOT create output `.so`!
    let tampered = format!("{src} ");
    let bad_so = unique_tmp_so("manifest_tampered");
    let err = compile_trusted_shared_lib_named("kernel_pal", &tampered, &policy, "kpal", &bad_so)
        .expect_err("tampered manifest-pinned build must fail");
    assert_eq!(err.code, "E3008");
    assert_eq!(err.kind, TrustedErrorKind::ManifestViolation);
    assert!(
        !bad_so.exists(),
        "failed build must not emit shared library"
    );
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RustPair {
    x: u32,
    y: u32,
    bytes: [u8; 4],
}

#[test]
fn repr_c_by_value_struct_construction_field_set_and_addr_of_native() {
    let src = r#"
!N2 trusted [ffi] "By-value repr(C) struct ops, addr_of, ptr_add, ptr_null, ptr_is_null"

repr(C) struct Pair
  x: u32
  y: u32
  bytes: [u8; 4]
end

fn mutate_via_ptr %p:ptr<Pair> -> void
  %cur:u32 = ptr_field_get %p y
  %next:u32 = add %cur 77
  ptr_field_set %p y %next
  ptr_field_set %p bytes.3 99
  ret
end

fn build_and_mutate %x:u32 %y:u32 -> Pair
  %arr:[u8; 4] = arr_make [u8; 4] 1 2 3 4
  %p0:Pair = struct_make Pair %x %y %arr
  %p1:Pair = field_set %p0 x 555
  %ptr:ptr<Pair> = addr_of %p1
  call mutate_via_ptr %ptr
  ret %p1
end

fn check_null_and_ptr_math %arr:ptr<u32> -> u32
  %np:ptr<u32> = ptr_null ptr<u32>
  %is_n:bool = ptr_is_null %np
  %not_n:bool = ptr_is_null %arr
  %p2:ptr<u32> = ptr_add %arr 2
  %v2:u32 = ptr_ld %p2 0
  %p3:ptr<u32> = ptr_byte_add %arr 12
  %v3:u32 = ptr_ld %p3 0
  %sum:u32 = add %v2 %v3
  %b1:u32 = sel %is_n 1000 0
  %b2:u32 = sel %not_n 0 100
  %r1:u32 = add %sum %b1
  %r2:u32 = add %r1 %b2
  ret %r2
end
"#;

    let so = unique_tmp_so("repr_c_ops");
    compile_trusted_shared_lib(src, &TrustedPolicy::AllowAll, "t_ops", &so)
        .expect("by-value repr(C) & ptr ops module must compile");

    let lib = LoadedSo::open(so);
    unsafe {
        let f_build: extern "C" fn(u32, u32) -> RustPair = lib.sym("t_ops_build_and_mutate");
        let res = f_build(10, 23);
        assert_eq!(
            res,
            RustPair {
                x: 555,
                y: 100,
                bytes: [1, 2, 3, 99],
            }
        );

        let f_ptr: extern "C" fn(*mut u32) -> u32 = lib.sym("t_ops_check_null_and_ptr_math");
        let mut vals = [10u32, 20, 30, 40];
        // v2 = 30, v3 = 40, b1 = 1000 (np is null), b2 = 100 (arr is non-null) -> 1170
        assert_eq!(f_ptr(vals.as_mut_ptr()), 1170);
    }
}

#[test]
fn trusted_header_parser_rejects_malformed_capabilities_and_allows_optional_rationale() {
    let bad_cap = "!N2 trusted [ffi, magic_ring]\nfn f -> i32\n  ret 0\nend\n";
    let e1 = verify_trusted_source(bad_cap, &TrustedPolicy::AllowAll)
        .expect_err("unknown capability tag must fail");
    assert_eq!(e1.kind, TrustedErrorKind::ParseError);

    let empty_cap = "!N2 trusted []\nfn f -> i32\n  ret 0\nend\n";
    let e2 = verify_trusted_source(empty_cap, &TrustedPolicy::AllowAll)
        .expect_err("empty capability list must fail");
    assert_eq!(e2.kind, TrustedErrorKind::ParseError);

    let with_rationale = r#"
!N2 trusted "Bare-metal spinlock helper"
fn id %x:u64 -> u64
  ret %x
end
"#;
    let ok = verify_trusted_source(with_rationale, &TrustedPolicy::AllowAll)
        .expect("trusted header with rationale must parse");
    assert_eq!(
        ok.certificate.rationale.as_deref(),
        Some("Bare-metal spinlock helper")
    );
    assert_eq!(ok.certificate.declared_capabilities.len(), 3);
    assert!(ok.certificate.used_capabilities.is_empty());
}

#[test]
fn iron_law_rejects_trusted_primitives_hidden_in_imported_modules() {
    use noesis::sys::frontend::{compile_frontend_with_loader, MemoryModuleLoader};

    let helper_with_mmio = r#"
!N2
pub fn sneaky_read %addr:usize -> u32
  %v:u32 = volatile_ld u32 %addr 0
  ret %v
end
"#;
    let app_main = r#"
!N2
use sneaky sneaky_read
fn main_fn %addr:usize -> u32
  %r:u32 = call sneaky_read %addr
  ret %r
end
"#;
    let loader = MemoryModuleLoader::new().with_module("sneaky", helper_with_mmio);
    let err = compile_frontend_with_loader("main", app_main, &loader)
        .expect_err("imported module with volatile_ld must be rejected with E3008");
    assert_eq!(err.kind, FrontendErrorKind::TrustedBoundaryViolation);
    assert!(err.message.contains("E3008"), "got: {err}");
}
