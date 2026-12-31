//! Noesis v1.0 Normative Conformance Test Suite (`Issue #42` / `conformance/v1.0/`).
//!
//! Validates:
//! 1. Normative `docs/SPEC-v1.0.md` completeness across grammar, types, opcodes,
//!    prover contracts, `.noeb` v2 container wire format, polyglot FFI ABI, and
//!    `edition = "2026"` stability policy.
//! 2. `conformance/v1.0/manifest.json` completeness against all fixtures on disk.
//! 3. Every positive fixture in `conformance/v1.0/positive/`:
//!    - `!N1` reflex capsules across `NoesisVm`, `NirInterp`, `.noeb` v1/v2, and
//!      (for scalar capsules) Tier-1 `JitModule` & Tier-2 LLVM (`compile_nir_llvm`).
//!    - `!N2` systems modules across Tier-1 `JitModule`, Tier-2 LLVM (`run_nir_opt=false`
//!      and `run_nir_opt=true`, loaded via `dlopen`), and C11 reference (`compile_shared_lib`),
//!      plus `NirInterp` parity on pure `f64` entry kernels.
//!    - Extended `!N2` frontend (`struct`, `[T; N]`, `enum`/`match`, generics, `interface`/`dyn`,
//!      explicit-capture `closure`, `fn_ref`/`call_fn`, RFC 3629 `str_validate`).
//!    - Isolated `!N2 trusted [ffi, mmio]` PAL manifest BLAKE3 audit & native execution.
//!    - `@Q8` inline tables & `@Q4` 4-bit nibble-packed quantization conformance.
//! 4. Every negative fixture in `conformance/v1.0/negative/` (`E1001`, `E2001`, `E2002`,
//!    `E3001` with witness & 1-turn self-healing patch, `E3002`, `E3003`, `E3004`,
//!    `E3005` with witness & 1-turn patch, `E3006` use-after-move & leak, `E3007` data race,
//!    `E3008` Iron Law & `TrustedPolicy::ForbidAll`).
//! 5. Frozen `.noeb` v2 (`NOE\x02`) golden binary vectors: byte-for-byte decode/re-encode
//!    identity, deterministic BLAKE3-256 golden hashes, comment/whitespace invariance,
//!    and tamper/truncation/trailing-byte/non-canonical rejection.
//! 6. Frozen C11 / Rust / Python / Node / WASM-SIMD128 FFI ABI parity using
//!    `noesis::nir::detect_llvm_clang()` and `conformance/v1.0/abi/`.

use std::collections::BTreeSet;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::binary::{decode_binary, encode_binary};
use noesis::bind::{generate_binding_package, BindOptions, BindTarget};
use noesis::ir::Value;
use noesis::jit::{JitArg, JitModule, JitValue};
use noesis::mcp::json::{parse_json, JsonValue};
use noesis::nir::llvm::abi::{
    classify_own_abi, classify_res_abi, own_mem_ty, OwnAbiKind, ResAbiKind,
};
use noesis::nir::{
    blake3_256, compile_nir_llvm, decode_noeb_v2, detect_llvm_clang, digest_to_hex,
    emit_llvm_ir_detailed, encode_noeb_v2, load_nir_bytes, lower_n1_module, lower_n2_module,
    lower_source_to_nir, CrateType, LlvmBuildOptions, NirInterp, NirModule, TargetTriple,
    NOEB_V2_MAGIC,
};
use noesis::parallel::{parse_and_verify_parallel, DataRaceKind};
use noesis::parser::parse_noe;
use noesis::sys::ast::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, ScalarType,
};
use noesis::sys::diag::{apply_diagnostic_patch, check_source_report};
use noesis::sys::frontend::{
    compile_frontend_to_sys, compile_trusted_shared_lib_named, compute_repr_c_layouts,
    compute_source_blake3_hex, enforce_app_iron_law, verify_trusted_module, verify_trusted_source,
    AbiTarget, FrontendErrorKind, TrustedCapability, TrustedErrorKind, TrustedManifestPolicy,
    TrustedModuleGrant, TrustedPolicy, ERR_TRUSTED_BOUNDARY, UTF8_ERR_BAD_CONT,
    UTF8_ERR_INVALID_LEAD, UTF8_ERR_OUT_OF_RANGE, UTF8_ERR_OVERLONG, UTF8_ERR_SURROGATE,
    UTF8_ERR_TRUNCATED,
};
use noesis::sys::mask::{emit_n2_gbnf, AdvanceStatus, MaskEngine};
use noesis::sys::{compile_shared_lib, parse_sys_noe, verify_sys_module, SysModule};
use noesis::tune::Q4ReflexCell;
use noesis::vm::NoesisVm;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    if ext.is_empty() {
        PathBuf::from(format!("/tmp/noesis_conf_v1_{tag}_{pid}_{seq}"))
    } else {
        PathBuf::from(format!("/tmp/noesis_conf_v1_{tag}_{pid}_{seq}.{ext}"))
    }
}

fn tmp_dir(tag: &str) -> PathBuf {
    let p = tmp_path(tag, "");
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("create temp dir");
    p
}

struct LoadedLib {
    handle: *mut c_void,
    path: PathBuf,
}

impl LoadedLib {
    fn open(path: PathBuf) -> Self {
        let c_path = CString::new(path.to_str().expect("utf8 path")).unwrap();
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        assert!(!handle.is_null(), "dlopen failed for `{}`", path.display());
        Self { handle, path }
    }

    fn from_llvm(nir: &NirModule, tag: &str, prefix: &str, run_nir_opt: bool) -> Self {
        let path = tmp_path(tag, "so");
        let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib)
            .with_prefix(prefix)
            .with_nir_opt(run_nir_opt);
        compile_nir_llvm(nir, &opts, &path).expect("Tier-2 LLVM .so compile failed");
        Self::open(path)
    }

    fn from_c11(sys_mod: &SysModule, tag: &str, prefix: &str) -> Self {
        let path = tmp_path(tag, "so");
        compile_shared_lib(sys_mod, prefix, &path).expect("C11 reference .so compile failed");
        Self::open(path)
    }

    unsafe fn sym<T: Copy>(&self, name: &str) -> T {
        let c_name = CString::new(name).unwrap();
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        assert!(
            !ptr.is_null(),
            "missing symbol `{name}` in `{}`",
            self.path.display()
        );
        unsafe { std::mem::transmute_copy(&ptr) }
    }
}

impl Drop for LoadedLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.path);
    }
}

struct N2TripleBackends {
    jit: JitModule,
    llvm_unopt: LoadedLib,
    llvm_opt: LoadedLib,
    c11: LoadedLib,
}

impl N2TripleBackends {
    fn build(sys_mod: &SysModule, tag: &str) -> Self {
        let nir = lower_n2_module(sys_mod).expect("lower !N2 -> NIR");
        let jit = JitModule::compile(&nir).expect("Tier-1 JIT compile failed");
        let llvm_unopt = LoadedLib::from_llvm(&nir, &format!("{tag}_ll0"), "noesis", false);
        let llvm_opt = LoadedLib::from_llvm(&nir, &format!("{tag}_ll1"), "noesis", true);
        let c11 = LoadedLib::from_c11(sys_mod, &format!("{tag}_c11"), "noesis");
        Self {
            jit,
            llvm_unopt,
            llvm_opt,
            c11,
        }
    }
}

fn read_fixture(rel: &str) -> String {
    let full = Path::new("conformance/v1.0").join(rel);
    fs::read_to_string(&full)
        .unwrap_or_else(|e| panic!("failed to read fixture `{}`: {e}", full.display()))
}

fn load_and_verify_core_n2(rel: &str) -> (String, SysModule, usize) {
    let src = read_fixture(rel);
    let sys_mod = parse_sys_noe(&src).unwrap_or_else(|e| panic!("parse failed for `{rel}`: {e}"));
    let cert =
        verify_sys_module(&sys_mod).unwrap_or_else(|e| panic!("verify failed for `{rel}`: {e}"));
    let report = check_source_report(rel, &src);
    assert!(report.ok, "check_source_report failed for `{rel}`");
    assert!(report.diagnostics.is_empty());
    (src, sys_mod, cert.total_eliminated_bounds_checks())
}

fn json_obj_get<'a>(val: &'a JsonValue, key: &str) -> &'a JsonValue {
    match val {
        JsonValue::Object(map) => map
            .get(key)
            .unwrap_or_else(|| panic!("missing JSON key `{key}`")),
        other => panic!("expected JSON object for key `{key}`, got {other:?}"),
    }
}

fn json_as_str<'a>(val: &'a JsonValue, ctx: &str) -> &'a str {
    match val {
        JsonValue::Str(s) => s.as_str(),
        other => panic!("expected JSON string for `{ctx}`, got {other:?}"),
    }
}

fn json_as_array<'a>(val: &'a JsonValue, ctx: &str) -> &'a [JsonValue] {
    match val {
        JsonValue::Array(arr) => arr.as_slice(),
        other => panic!("expected JSON array for `{ctx}`, got {other:?}"),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CResU8U8 {
    is_ok: bool,
    ok: u8,
    err: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CResI32U32 {
    is_ok: bool,
    ok: i32,
    err: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResI32F32 {
    is_ok: bool,
    ok: i32,
    err: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CResI64U32 {
    is_ok: bool,
    ok: i64,
    err: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CResI128U64 {
    is_ok: bool,
    ok: i128,
    err: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CResUsizeU32 {
    is_ok: bool,
    ok: usize,
    err: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct COwnI32 {
    ptr: *mut i32,
    len: usize,
}

#[repr(C)]
struct RustPalPacket {
    tag: u8,
    flags: u16,
    seq: u32,
    timestamp: u64,
    samples: [u16; 3],
    tail: u8,
}

fn assert_values_bit_exact(lhs: &Value, rhs: &Value, ctx: &str) {
    match (lhs, rhs) {
        (Value::Scalar(a), Value::Scalar(b)) => {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{ctx}: scalar bit mismatch ({a} vs {b})"
            );
        }
        (Value::Vec(a), Value::Vec(b)) => {
            assert_eq!(a.len(), b.len(), "{ctx}: vec len mismatch");
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{ctx}: vec[{i}] bit mismatch ({x} vs {y})"
                );
            }
        }
        (Value::Seq(a), Value::Seq(b)) => {
            assert_eq!(a.len(), b.len(), "{ctx}: seq len mismatch");
            for (r, (ra, rb)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(ra.len(), rb.len(), "{ctx}: seq[{r}] len mismatch");
                for (c, (x, y)) in ra.iter().zip(rb.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{ctx}: seq[{r}][{c}] bit mismatch ({x} vs {y})"
                    );
                }
            }
        }
        _ => panic!("{ctx}: value variant mismatch ({lhs:?} vs {rhs:?})"),
    }
}

// ============================================================================
// 1. Normative Specification & Conformance Manifest Integrity
// ============================================================================

#[test]
fn t01_spec_v1_contains_all_normative_sections_and_frozen_contracts() {
    let spec = fs::read_to_string("docs/SPEC-v1.0.md").expect("docs/SPEC-v1.0.md must exist");

    let required_sections_and_terms = [
        "## 1. Scope, Constitutional Premises & Conformance",
        "## 2. Lexical Structure & Normative Grammar (EBNF)",
        "### 2.2 `!N1` Reflex Capsule Grammar (Normative EBNF)",
        "### 2.3 `!N2` Core Systems Dialect Grammar (Normative EBNF)",
        "### 2.5 Constrained-Decoding Guarantees",
        "## 3. Complete Type System & Memory Layout Specification",
        "### 3.1 Machine Scalar Types",
        "### 3.2 Portable SIMD Vectors (`vec<T, L>`)",
        "### 3.3 Linear Capability Types & Regions",
        "### 3.5 Inline Quantized Reflex Tables (`@Q8` & `@Q4`)",
        "### 3.6 Isolated `trusted` Capability Boundary (`E3008` Iron Law)",
        "## 4. Complete Opcode Semantics Table (Zero Undefined Behavior)",
        "## 5. Formal Verification Contract & Structured Diagnostics (`--diag json v2`)",
        "## 6. Frozen `.noeb` v2 Binary Container Specification (`NOE\\x02`)",
        "## 7. Frozen Polyglot FFI ABI Specification",
        "## 8. Edition Stability Policy, SemVer & Governance",
        // Normative RFC 2119 + key frozen tokens
        "RFC 2119",
        "i128",
        "u128",
        "f16",
        "bf16",
        "soa_ro<S>",
        "soa_mut<S>",
        "res<T, E>",
        "repr(C)",
        "align(N)",
        "arena_alloc",
        "dyn<I>",
        "closure(",
        "@Q8",
        "@Q4",
        "E3001",
        "E3002",
        "E3003",
        "E3004",
        "E3005",
        "E3006",
        "E3007",
        "E3008",
        "BLAKE3-256",
        "PEP 3118",
        "N-API",
        "wasm32-simd128",
        "edition = \"2026\"",
    ];

    for needle in required_sections_and_terms {
        assert!(
            spec.contains(needle),
            "docs/SPEC-v1.0.md missing normative section/term: `{needle}`"
        );
    }
    assert!(
        spec.len() > 20_000,
        "docs/SPEC-v1.0.md seems unexpectedly short ({} bytes)",
        spec.len()
    );
}

#[test]
fn t02_manifest_json_catalogs_every_fixture_and_matches_disk() {
    let raw = read_fixture("manifest.json");
    let root = parse_json(&raw).expect("conformance/v1.0/manifest.json must be valid JSON");
    assert_eq!(
        json_as_str(json_obj_get(&root, "spec_version"), "spec_version"),
        "1.0"
    );
    assert_eq!(
        json_as_str(json_obj_get(&root, "edition"), "edition"),
        "2026"
    );

    let mut cataloged = BTreeSet::new();

    let positives = json_as_array(json_obj_get(&root, "positive"), "positive");
    assert!(
        positives.len() >= 10,
        "expected >= 10 positive fixtures, got {}",
        positives.len()
    );
    for entry in positives {
        let p = json_as_str(json_obj_get(entry, "path"), "positive.path");
        let full = Path::new("conformance/v1.0").join(p);
        assert!(
            full.is_file(),
            "missing positive fixture `{}`",
            full.display()
        );
        cataloged.insert(p.to_string());
    }

    let negatives = json_as_array(json_obj_get(&root, "negative"), "negative");
    assert!(
        negatives.len() >= 14,
        "expected >= 14 negative fixtures, got {}",
        negatives.len()
    );
    for entry in negatives {
        let p = json_as_str(json_obj_get(entry, "path"), "negative.path");
        let full = Path::new("conformance/v1.0").join(p);
        assert!(
            full.is_file(),
            "missing negative fixture `{}`",
            full.display()
        );
        cataloged.insert(p.to_string());
    }

    let goldens = json_as_array(json_obj_get(&root, "golden_noeb_v2"), "golden_noeb_v2");
    assert!(
        goldens.len() >= 10,
        "expected >= 10 golden .noeb v2 vectors, got {}",
        goldens.len()
    );
    for entry in goldens {
        let p = json_as_str(json_obj_get(entry, "path"), "golden.path");
        let hash = json_as_str(json_obj_get(entry, "blake3_256"), "golden.blake3_256");
        assert_eq!(hash.len(), 64, "BLAKE3-256 hex must be 64 chars for `{p}`");
        let full = Path::new("conformance/v1.0").join(p);
        assert!(
            full.is_file(),
            "missing golden .noeb v2 file `{}`",
            full.display()
        );
        cataloged.insert(p.to_string());
    }

    // Verify every .noe and .noeb file on disk under conformance/v1.0 is cataloged.
    for sub in ["positive", "negative", "golden_noeb_v2"] {
        let dir = Path::new("conformance/v1.0").join(sub);
        for ent in fs::read_dir(&dir).expect("read fixture dir") {
            let ent = ent.expect("dir entry");
            let fname = ent.file_name().into_string().unwrap();
            let rel = format!("{sub}/{fname}");
            assert!(
                cataloged.contains(&rel),
                "uncataloged fixture on disk: `{rel}`"
            );
        }
    }
}

// ============================================================================
// 2. Positive Conformance Fixtures — Multi-Backend Bit-Exact Execution Parity
// ============================================================================

#[test]
fn t03_positive_n1_01_reflex_capsule_vm_nirinterp_and_noeb_v1_v2_parity() {
    let src = read_fixture("positive/n1_01_reflex_capsule.noe");
    let m = parse_noe(&src).expect("parse !N1 capsule");
    assert_eq!(m.in_arity, 4);
    assert!(m.static_fuel_bound() > 0 && m.static_fuel_bound() < 10_000);

    // .noeb v1 roundtrip + load_nir_bytes backward compatibility
    let v1_bytes = encode_binary(&m);
    assert!(v1_bytes.starts_with(b"NOE\x01"));
    let m_dec = decode_binary(&v1_bytes).expect("decode NOE\\x01");
    assert_eq!(m, m_dec);

    // NIR lowering + .noeb v2 roundtrip
    let nir = lower_n1_module(&m).expect("lower !N1 -> NIR");
    let v2_bytes = encode_noeb_v2(&nir);
    assert!(v2_bytes.starts_with(NOEB_V2_MAGIC));
    let nir_from_v2 = decode_noeb_v2(&v2_bytes).expect("decode NOE\\x02");
    let nir_from_v1 = load_nir_bytes(&v1_bytes).expect("load_nir_bytes NOE\\x01");
    assert_eq!(nir.structural_hash(), nir_from_v2.structural_hash());
    assert_eq!(nir.structural_hash(), nir_from_v1.structural_hash());

    let vm = NoesisVm::default();
    let interp = NirInterp::default();
    for inputs in [
        [0.5, -0.25, 1.0, 0.75],
        [-2.0, 3.0, 0.0, -1.5],
        [0.0, 0.0, 0.0, 0.0],
        [10.0, -10.0, 4.5, -0.125],
    ] {
        let (vm_val, vm_trace) = vm.eval_traced(&m, &inputs).expect("NoesisVm eval");
        assert!(vm_trace.fuel_used <= vm_trace.static_fuel_bound);
        let nir_val = interp.eval_reflex(&nir, &inputs).expect("NirInterp direct");
        let v2_val = interp
            .eval_reflex(&nir_from_v2, &inputs)
            .expect("NirInterp v2");
        let v1_val = interp
            .eval_reflex(&nir_from_v1, &inputs)
            .expect("NirInterp v1");
        assert_values_bit_exact(&vm_val, &nir_val, "n1_01 vm vs nir");
        assert_values_bit_exact(&vm_val, &v2_val, "n1_01 vm vs v2");
        assert_values_bit_exact(&vm_val, &v1_val, "n1_01 vm vs v1");
    }

    // Topology digest invariance under @Q8 weight hot-patch
    let orig_topo = m.topology_digest();
    let mut patched = m.clone();
    patched
        .patch_cell(0, vec![128u8; 16], Some(0.05), Some(-128.0))
        .expect("patch cell");
    assert_eq!(patched.topology_digest(), orig_topo);
}

#[test]
fn t04_positive_n1_02_scalar_total_arith_vm_interp_jit_llvm_quad_parity() {
    // Part A: Total-arithmetic edge cases (`/ 0`, `M 0`, `Q(-|x|)`, `P(-2, 0.5)`) across
    // NoesisVm, NirInterp (direct & .noeb v2), and Tier-1 JitModule.
    let src = read_fixture("positive/n1_02_total_arith_edge.noe");
    let m = parse_noe(&src).expect("parse n1_02");
    let nir = lower_n1_module(&m).expect("lower n1_02 -> NIR");
    let nir_v2 = decode_noeb_v2(&encode_noeb_v2(&nir)).expect("roundtrip n1_02 v2");

    let vm = NoesisVm::default();
    let interp = NirInterp::default();
    let jit = JitModule::compile(&nir).expect("JIT compile scalar !N1");
    let entry_name = jit.entry_name().expect("entry fn").to_string();

    for [x, y] in [
        [0.0, 0.0],
        [3.5, -2.25],
        [-7.0, 1.5],
        [25.0, 12.0],
        [-100.0, -50.0],
    ] {
        let vm_out = vm.eval(&m, &[x, y]).unwrap().as_scalar().unwrap();
        let nir_out = interp
            .eval_reflex(&nir, &[x, y])
            .unwrap()
            .as_scalar()
            .unwrap();
        let v2_out = interp
            .eval_reflex(&nir_v2, &[x, y])
            .unwrap()
            .as_scalar()
            .unwrap();
        let jit_out = jit
            .call_f64(&entry_name, &[JitArg::F64(x), JitArg::F64(y)])
            .expect("JIT call n1_02");

        assert_eq!(vm_out.to_bits(), nir_out.to_bits(), "vm vs nir ({x},{y})");
        assert_eq!(vm_out.to_bits(), v2_out.to_bits(), "vm vs v2 ({x},{y})");
        assert!(
            (vm_out - jit_out).abs() < 1e-12,
            "vm ({vm_out}) vs jit ({jit_out}) for ({x},{y})"
        );
        assert!(vm_out.is_finite() && jit_out.is_finite());
    }

    // Part B: Quad-backend parity (NoesisVm == NirInterp == Tier-1 JIT == Tier-2 LLVM)
    // on a finite-domain scalar !N1 capsule exercising +, -, *, /, M, Q, K, ?, >, F, S, C, T.
    let finite_n1 = "\
!N1 2
= / + r0 r1 4
= M + B r0 1 3
= Q B - r0 r1
= K + r2 * 0.5 r3 -5 5
@ ? > r0 r1 + r5 * 0.25 S r4 + T r5 * 0.1 C F r1
";
    let fm = parse_noe(finite_n1).unwrap();
    let fnir = lower_n1_module(&fm).unwrap();
    let fjit = JitModule::compile(&fnir).unwrap();
    let fentry = fjit.entry_name().unwrap().to_string();
    let fllvm = LoadedLib::from_llvm(&fnir, "n1_finite_ll", "noesis", true);
    let llvm_fn: unsafe extern "C" fn(f64, f64) -> f64 =
        unsafe { fllvm.sym(&format!("noesis_{fentry}")) };

    for [x, y] in [[3.5, -2.25], [-7.0, 1.5], [0.0, 0.0], [12.0, 4.0]] {
        let vm_v = vm.eval(&fm, &[x, y]).unwrap().as_scalar().unwrap();
        let ni_v = interp
            .eval_reflex(&fnir, &[x, y])
            .unwrap()
            .as_scalar()
            .unwrap();
        let jt_v = fjit
            .call_f64(&fentry, &[JitArg::F64(x), JitArg::F64(y)])
            .unwrap();
        let ll_v = unsafe { llvm_fn(x, y) };

        assert_eq!(vm_v.to_bits(), ni_v.to_bits());
        assert!((vm_v - jt_v).abs() < 1e-12, "vm ({vm_v}) vs jit ({jt_v})");
        assert!((vm_v - ll_v).abs() < 1e-12, "vm ({vm_v}) vs llvm ({ll_v})");
    }
}

#[test]
fn t05_positive_n2_01_scalars_i128_bitops_jit_llvm_c11_parity() {
    let (_, sys_mod, _) = load_and_verify_core_n2("positive/n2_01_scalars_i128_bitops.noe");
    let b = N2TripleBackends::build(&sys_mod, "n2_01");

    // 1. safe_i32_div_rem: div by 0, i32::MIN / -1, normal
    let f_div_ll0: unsafe extern "C" fn(i32, i32) -> i64 =
        unsafe { b.llvm_unopt.sym("noesis_safe_i32_div_rem") };
    let f_div_ll1: unsafe extern "C" fn(i32, i32) -> i64 =
        unsafe { b.llvm_opt.sym("noesis_safe_i32_div_rem") };
    let f_div_c11: unsafe extern "C" fn(i32, i32) -> i64 =
        unsafe { b.c11.sym("noesis_safe_i32_div_rem") };

    for (x, y, exp_q, exp_r) in [
        (100, 0, 0i32, 0i32),
        (i32::MIN, -1, i32::MIN, 0i32),
        (-47, 5, -9, -2),
        (i32::MAX, 3, i32::MAX / 3, i32::MAX % 3),
    ] {
        let expected = ((exp_q as i64) << 32) | ((exp_r as i64) & 0xFFFF_FFFF);
        let r_jit = b
            .jit
            .call_i64("safe_i32_div_rem", &[JitArg::I32(x), JitArg::I32(y)])
            .unwrap();
        let r_ll0 = unsafe { f_div_ll0(x, y) };
        let r_ll1 = unsafe { f_div_ll1(x, y) };
        assert_eq!(r_jit, expected, "jit div_rem({x},{y})");
        assert_eq!(r_ll0, expected, "llvm_unopt div_rem({x},{y})");
        assert_eq!(r_ll1, expected, "llvm_opt div_rem({x},{y})");
        if !(x == i32::MIN && y == -1) {
            let r_c11 = unsafe { f_div_c11(x, y) };
            assert_eq!(r_c11, expected, "c11 div_rem({x},{y})");
        }
    }

    // 2. i32_wrapping_abs_and_sat (including abs(i32::MIN) == i32::MIN zero-UB)
    let f_sat_ll0: unsafe extern "C" fn(i32, i32) -> i32 =
        unsafe { b.llvm_unopt.sym("noesis_i32_wrapping_abs_and_sat") };
    let f_sat_ll1: unsafe extern "C" fn(i32, i32) -> i32 =
        unsafe { b.llvm_opt.sym("noesis_i32_wrapping_abs_and_sat") };
    let f_sat_c11: unsafe extern "C" fn(i32, i32) -> i32 =
        unsafe { b.c11.sym("noesis_i32_wrapping_abs_and_sat") };

    for (x, y) in [(i32::MIN, -5), (i32::MAX, 100), (-50, 20)] {
        let exp = x.wrapping_abs().saturating_add(y).saturating_sub(10);
        let r_jit = b
            .jit
            .call_i64(
                "i32_wrapping_abs_and_sat",
                &[JitArg::I32(x), JitArg::I32(y)],
            )
            .unwrap() as i32;
        assert_eq!(r_jit, exp);
        assert_eq!(unsafe { f_sat_ll0(x, y) }, exp);
        assert_eq!(unsafe { f_sat_ll1(x, y) }, exp);
        assert_eq!(unsafe { f_sat_c11(x, y) }, exp);
    }

    // 3. u64_bitops_suite (including clz(0) == 64, ctz(0) == 64)
    let f_bit_ll0: unsafe extern "C" fn(u64, u64) -> u64 =
        unsafe { b.llvm_unopt.sym("noesis_u64_bitops_suite") };
    let f_bit_ll1: unsafe extern "C" fn(u64, u64) -> u64 =
        unsafe { b.llvm_opt.sym("noesis_u64_bitops_suite") };
    let f_bit_c11: unsafe extern "C" fn(u64, u64) -> u64 =
        unsafe { b.c11.sym("noesis_u64_bitops_suite") };

    for (x, y) in [
        (0u64, 0u64),
        (0x0123_4567_89AB_CDEF, 13),
        (u64::MAX, 0xFFFF_FFFF_0000_0001),
    ] {
        let r3 = x.rotate_left(y as u32).rotate_right(y as u32);
        let mh = ((u128::from(x) * u128::from(y)) >> 64) as u64;
        let exp = (r3.swap_bytes().reverse_bits() ^ mh)
            .wrapping_add(u64::from(x.leading_zeros()))
            .wrapping_add(u64::from(x.trailing_zeros()))
            .wrapping_add(u64::from(x.count_ones()));
        let r_jit = b
            .jit
            .call_u64("u64_bitops_suite", &[JitArg::U64(x), JitArg::U64(y)])
            .unwrap();
        assert_eq!(r_jit, exp);
        assert_eq!(unsafe { f_bit_ll0(x, y) }, exp);
        assert_eq!(unsafe { f_bit_ll1(x, y) }, exp);
        assert_eq!(unsafe { f_bit_c11(x, y) }, exp);
    }

    // 4. i128_u128_suite
    let f_128_ll0: unsafe extern "C" fn(i128, i128, u128) -> u128 =
        unsafe { b.llvm_unopt.sym("noesis_i128_u128_suite") };
    let f_128_ll1: unsafe extern "C" fn(i128, i128, u128) -> u128 =
        unsafe { b.llvm_opt.sym("noesis_i128_u128_suite") };
    let f_128_c11: unsafe extern "C" fn(i128, i128, u128) -> u128 =
        unsafe { b.c11.sym("noesis_i128_u128_suite") };

    let (a128, b128, c128) = (
        -5_000_000_000_000_000_000_000_000_i128,
        2_000_000_000_000_000_000_000_000_i128,
        0x1234_5678_9ABC_DEF0_FEDC_BA98_7654_3210_u128,
    );
    let r_jit_128 = match b
        .jit
        .call_dynamic(
            "i128_u128_suite",
            &[JitArg::I128(a128), JitArg::I128(b128), JitArg::U128(c128)],
        )
        .unwrap()
    {
        JitValue::U128(v) => v,
        other => panic!("expected U128, got {other:?}"),
    };
    let r_ll0_128 = unsafe { f_128_ll0(a128, b128, c128) };
    let r_ll1_128 = unsafe { f_128_ll1(a128, b128, c128) };
    let r_c11_128 = unsafe { f_128_c11(a128, b128, c128) };
    assert_eq!(r_jit_128, r_ll0_128);
    assert_eq!(r_ll0_128, r_ll1_128);
    assert_eq!(r_ll1_128, r_c11_128);

    // 5. narrow_width_suite (i8/u8/i16/u16 sat + masked shift + rotl)
    let f_nar_ll0: unsafe extern "C" fn(i8, u8, i16, u16) -> i64 =
        unsafe { b.llvm_unopt.sym("noesis_narrow_width_suite") };
    let f_nar_ll1: unsafe extern "C" fn(i8, u8, i16, u16) -> i64 =
        unsafe { b.llvm_opt.sym("noesis_narrow_width_suite") };
    let f_nar_c11: unsafe extern "C" fn(i8, u8, i16, u16) -> i64 =
        unsafe { b.c11.sym("noesis_narrow_width_suite") };

    let (n0, n1, n2, n3) = (90i8, 50u8, -1024i16, 0xA501u16);
    let exp_nar = i64::from(n0.saturating_add(100))
        + i64::from(n1.saturating_sub(200))
        + i64::from(n2 >> (20 & 15))
        + i64::from(n3.rotate_left(5));
    let r_nar_jit = b
        .jit
        .call_i64(
            "narrow_width_suite",
            &[
                JitArg::I8(n0),
                JitArg::U8(n1),
                JitArg::I16(n2),
                JitArg::U16(n3),
            ],
        )
        .unwrap();
    assert_eq!(r_nar_jit, exp_nar);
    assert_eq!(unsafe { f_nar_ll0(n0, n1, n2, n3) }, exp_nar);
    assert_eq!(unsafe { f_nar_ll1(n0, n1, n2, n3) }, exp_nar);
    assert_eq!(unsafe { f_nar_c11(n0, n1, n2, n3) }, exp_nar);
}

#[test]
fn t06_positive_n2_02_floats_f16_bf16_interp_jit_llvm_c11_parity() {
    let (_, sys_mod, bc) = load_and_verify_core_n2("positive/n2_02_floats_f16_bf16.noe");
    assert_eq!(bc, 1);
    let nir = lower_n2_module(&sys_mod).unwrap();
    let b = N2TripleBackends::build(&sys_mod, "n2_02");
    let interp = NirInterp::default();

    // 1. Pure f64 entry kernel: NirInterp == JIT == LLVM unopt == LLVM opt == C11 (bit-exact!)
    let f64_ll0: unsafe extern "C" fn(f64, f64) -> f64 =
        unsafe { b.llvm_unopt.sym("noesis_f64_pure_kernel") };
    let f64_ll1: unsafe extern "C" fn(f64, f64) -> f64 =
        unsafe { b.llvm_opt.sym("noesis_f64_pure_kernel") };
    let f64_c11: unsafe extern "C" fn(f64, f64) -> f64 =
        unsafe { b.c11.sym("noesis_f64_pure_kernel") };

    for (x, y) in [(10.0, 2.0), (-20.0, 4.0), (500.0, 500.0), (0.0, 0.0)] {
        let r_interp = interp
            .eval_reflex(&nir, &[x, y])
            .unwrap()
            .as_scalar()
            .unwrap();
        let r_jit = b
            .jit
            .call_f64("f64_pure_kernel", &[JitArg::F64(x), JitArg::F64(y)])
            .unwrap();
        let r_ll0 = unsafe { f64_ll0(x, y) };
        let r_ll1 = unsafe { f64_ll1(x, y) };
        let r_c11 = unsafe { f64_c11(x, y) };
        assert_eq!(r_interp.to_bits(), r_jit.to_bits(), "interp vs jit");
        assert_eq!(r_jit.to_bits(), r_ll0.to_bits(), "jit vs ll0");
        assert_eq!(r_ll0.to_bits(), r_ll1.to_bits(), "ll0 vs ll1");
        assert_eq!(r_ll1.to_bits(), r_c11.to_bits(), "ll1 vs c11");
    }

    // 2. Domain-clamped total sqrt(-9.0) == +0.0 across JIT / LLVM / C11
    let f_sq_ll1: unsafe extern "C" fn(f32) -> f32 =
        unsafe { b.llvm_opt.sym("noesis_f32_sqrt_clamped_neg") };
    let f_sq_c11: unsafe extern "C" fn(f32) -> f32 =
        unsafe { b.c11.sym("noesis_f32_sqrt_clamped_neg") };
    assert_eq!(
        b.jit
            .call_f32("f32_sqrt_clamped_neg", &[JitArg::F32(-9.0)])
            .unwrap()
            .to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(unsafe { f_sq_ll1(-9.0) }.to_bits(), 0.0f32.to_bits());
    assert_eq!(unsafe { f_sq_c11(-9.0) }.to_bits(), 0.0f32.to_bits());

    // 3. Soft-float f16 FMA & slice reduction + bf16 roundtrip
    let xs_f16: Vec<u16> = [1.0f32, -2.5, 0.5, 4.0]
        .into_iter()
        .map(f32_to_f16_bits)
        .collect();
    let scale_h = f32_to_f16_bits(2.0);
    let bias_h = f32_to_f16_bits(0.5);
    let f16_ll0: unsafe extern "C" fn(*const u16, usize, u16, u16) -> f32 =
        unsafe { b.llvm_unopt.sym("noesis_f16_fma_and_sum") };
    let f16_ll1: unsafe extern "C" fn(*const u16, usize, u16, u16) -> f32 =
        unsafe { b.llvm_opt.sym("noesis_f16_fma_and_sum") };
    let f16_c11: unsafe extern "C" fn(*const u16, usize, u16, u16) -> f32 =
        unsafe { b.c11.sym("noesis_f16_fma_and_sum") };

    let r_f16_jit = b
        .jit
        .call_f32(
            "f16_fma_and_sum",
            &[
                JitArg::ro_slice(&xs_f16),
                JitArg::F16(scale_h),
                JitArg::F16(bias_h),
            ],
        )
        .unwrap();
    let r_f16_ll0 = unsafe { f16_ll0(xs_f16.as_ptr(), xs_f16.len(), scale_h, bias_h) };
    let r_f16_ll1 = unsafe { f16_ll1(xs_f16.as_ptr(), xs_f16.len(), scale_h, bias_h) };
    let r_f16_c11 = unsafe { f16_c11(xs_f16.as_ptr(), xs_f16.len(), scale_h, bias_h) };
    // (1*2+0.5) + (-2.5*2+0.5) + (0.5*2+0.5) + (4*2+0.5) = 2.5 - 4.5 + 1.5 + 8.5 = 8.0
    assert!((r_f16_jit - 8.0).abs() < 1e-5);
    assert_eq!(r_f16_jit.to_bits(), r_f16_ll0.to_bits());
    assert_eq!(r_f16_ll0.to_bits(), r_f16_ll1.to_bits());
    assert_eq!(r_f16_ll1.to_bits(), r_f16_c11.to_bits());

    let bf_a = f32_to_bf16_bits(5.5);
    let bf_b = f32_to_bf16_bits(4.5);
    let bf_ll1: unsafe extern "C" fn(u16, u16) -> u16 =
        unsafe { b.llvm_opt.sym("noesis_bf16_roundtrip_ops") };
    let bf_c11: unsafe extern "C" fn(u16, u16) -> u16 =
        unsafe { b.c11.sym("noesis_bf16_roundtrip_ops") };
    let r_bf_jit = match b
        .jit
        .call_dynamic(
            "bf16_roundtrip_ops",
            &[JitArg::BF16(bf_a), JitArg::BF16(bf_b)],
        )
        .unwrap()
    {
        JitValue::BF16(bits) => bits,
        other => panic!("expected BF16, got {other:?}"),
    };
    let r_bf_ll1 = unsafe { bf_ll1(bf_a, bf_b) };
    let r_bf_c11 = unsafe { bf_c11(bf_a, bf_b) };
    assert_eq!(r_bf_jit, r_bf_ll1);
    assert_eq!(r_bf_ll1, r_bf_c11);
    assert_eq!(bf16_bits_to_f32(r_bf_jit), 8.0);
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1.5)), 1.5);
}

#[test]
fn t07_positive_n2_03_portable_simd_jit_llvm_c11_parity() {
    let (_, sys_mod, bc) = load_and_verify_core_n2("positive/n2_03_portable_simd.noe");
    assert_eq!(bc, 5);
    let b = N2TripleBackends::build(&sys_mod, "n2_03");

    let a = [1.0f32, -3.0, 2.0, 4.0, 0.5, -1.0, 3.0, 2.0];
    let c = [0.5f32, 1.0, -5.0, 2.0, 1.0, 0.5, -2.0, 0.0];
    let mut out_jit = vec![0.0f32; 8];
    let mut out_ll0 = vec![0.0f32; 8];
    let mut out_ll1 = vec![0.0f32; 8];
    let mut out_c11 = vec![0.0f32; 8];

    let f_ll0: unsafe extern "C" fn(
        *const f32,
        usize,
        *const f32,
        usize,
        *mut f32,
        usize,
        f32,
    ) -> f32 = unsafe { b.llvm_unopt.sym("noesis_simd_f32x4_pipeline") };
    let f_ll1: unsafe extern "C" fn(
        *const f32,
        usize,
        *const f32,
        usize,
        *mut f32,
        usize,
        f32,
    ) -> f32 = unsafe { b.llvm_opt.sym("noesis_simd_f32x4_pipeline") };
    let f_c11: unsafe extern "C" fn(
        *const f32,
        usize,
        *const f32,
        usize,
        *mut f32,
        usize,
        f32,
    ) -> f32 = unsafe { b.c11.sym("noesis_simd_f32x4_pipeline") };

    let r_jit = b
        .jit
        .call_f32(
            "simd_f32x4_pipeline",
            &[
                JitArg::ro_slice(&a),
                JitArg::ro_slice(&c),
                JitArg::mut_slice(&mut out_jit),
                JitArg::F32(2.0),
            ],
        )
        .unwrap();
    let r_ll0 = unsafe {
        f_ll0(
            a.as_ptr(),
            a.len(),
            c.as_ptr(),
            c.len(),
            out_ll0.as_mut_ptr(),
            out_ll0.len(),
            2.0,
        )
    };
    let r_ll1 = unsafe {
        f_ll1(
            a.as_ptr(),
            a.len(),
            c.as_ptr(),
            c.len(),
            out_ll1.as_mut_ptr(),
            out_ll1.len(),
            2.0,
        )
    };
    let r_c11 = unsafe {
        f_c11(
            a.as_ptr(),
            a.len(),
            c.as_ptr(),
            c.len(),
            out_c11.as_mut_ptr(),
            out_c11.len(),
            2.0,
        )
    };

    assert_eq!(r_jit.to_bits(), r_ll0.to_bits());
    assert_eq!(r_ll0.to_bits(), r_ll1.to_bits());
    assert_eq!(r_ll1.to_bits(), r_c11.to_bits());
    assert_eq!(out_jit, out_ll0);
    assert_eq!(out_ll0, out_ll1);
    assert_eq!(out_ll1, out_c11);

    // Zero-safe SIMD integer division (includes lane / 0 and i32::MIN / -1!)
    let lhs = [100i32, i32::MIN, -45, 77];
    let rhs = [0i32, -1, 7, 11];
    let fi_ll0: unsafe extern "C" fn(*const i32, usize, *const i32, usize) -> i32 =
        unsafe { b.llvm_unopt.sym("noesis_simd_i32x4_safe_div_and_bits") };
    let fi_ll1: unsafe extern "C" fn(*const i32, usize, *const i32, usize) -> i32 =
        unsafe { b.llvm_opt.sym("noesis_simd_i32x4_safe_div_and_bits") };
    let fi_c11: unsafe extern "C" fn(*const i32, usize, *const i32, usize) -> i32 =
        unsafe { b.c11.sym("noesis_simd_i32x4_safe_div_and_bits") };

    let ri_jit = b
        .jit
        .call_i64(
            "simd_i32x4_safe_div_and_bits",
            &[JitArg::ro_slice(&lhs), JitArg::ro_slice(&rhs)],
        )
        .unwrap() as i32;
    let ri_ll0 = unsafe { fi_ll0(lhs.as_ptr(), lhs.len(), rhs.as_ptr(), rhs.len()) };
    let ri_ll1 = unsafe { fi_ll1(lhs.as_ptr(), lhs.len(), rhs.as_ptr(), rhs.len()) };
    let ri_c11 = unsafe { fi_c11(lhs.as_ptr(), lhs.len(), rhs.as_ptr(), rhs.len()) };
    assert_eq!(ri_jit, ri_ll0);
    assert_eq!(ri_ll0, ri_ll1);
    assert_eq!(ri_ll1, ri_c11);
}

#[test]
fn t08_positive_n2_04_schema_soa_res_try_jit_llvm_c11_parity() {
    let (_, sys_mod, bc) = load_and_verify_core_n2("positive/n2_04_schema_soa_res_try.noe");
    assert_eq!(bc, 7);
    let b = N2TripleBackends::build(&sys_mod, "n2_04");

    // 1. SoA read-only kinetic sum
    let xs = [3.0f32, 1.0, 5.0];
    let ys = [4.0f32, 2.0, 12.0];
    let ms = [2.0f32, 10.0, 0.5];
    let tags = [1u32, 2, 1];
    let f_ke_ll1: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const u32,
        usize,
        u32,
    ) -> f32 = unsafe { b.llvm_opt.sym("noesis_soa_kinetic_sum") };
    let f_ke_c11: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const u32,
        usize,
        u32,
    ) -> f32 = unsafe { b.c11.sym("noesis_soa_kinetic_sum") };

    let ke_jit = b
        .jit
        .call_f32(
            "soa_kinetic_sum",
            &[
                JitArg::soa(
                    vec![
                        xs.as_ptr() as *const u8,
                        ys.as_ptr() as *const u8,
                        ms.as_ptr() as *const u8,
                        tags.as_ptr() as *const u8,
                    ],
                    3,
                ),
                JitArg::U32(1),
            ],
        )
        .unwrap();
    let ke_ll1 = unsafe { f_ke_ll1(xs.as_ptr(), ys.as_ptr(), ms.as_ptr(), tags.as_ptr(), 3, 1) };
    let ke_c11 = unsafe { f_ke_c11(xs.as_ptr(), ys.as_ptr(), ms.as_ptr(), tags.as_ptr(), 3, 1) };
    assert!((ke_jit - 134.5).abs() < 1e-4);
    assert_eq!(ke_jit.to_bits(), ke_ll1.to_bits());
    assert_eq!(ke_ll1.to_bits(), ke_c11.to_bits());

    // 2. Chained try_ret (ok & err) across JIT / LLVM / C11
    let f_try_ll0: unsafe extern "C" fn(i64, i64, i64) -> CResI64U32 =
        unsafe { b.llvm_unopt.sym("noesis_chained_try_div") };
    let f_try_ll1: unsafe extern "C" fn(i64, i64, i64) -> CResI64U32 =
        unsafe { b.llvm_opt.sym("noesis_chained_try_div") };
    let f_try_c11: unsafe extern "C" fn(i64, i64, i64) -> CResI64U32 =
        unsafe { b.c11.sym("noesis_chained_try_div") };

    let ok_jit = b
        .jit
        .call_dynamic(
            "chained_try_div",
            &[JitArg::I64(120), JitArg::I64(4), JitArg::I64(3)],
        )
        .unwrap();
    assert_eq!(ok_jit, JitValue::ResOk(Box::new(JitValue::I64(20))));
    let ok_ll0 = unsafe { f_try_ll0(120, 4, 3) };
    let ok_ll1 = unsafe { f_try_ll1(120, 4, 3) };
    let ok_c11 = unsafe { f_try_c11(120, 4, 3) };
    assert!(ok_ll0.is_ok && ok_ll0.ok == 20);
    assert!(ok_ll1.is_ok && ok_ll1.ok == 20);
    assert!(ok_c11.is_ok && ok_c11.ok == 20);

    let err_jit = b
        .jit
        .call_dynamic(
            "chained_try_div",
            &[JitArg::I64(120), JitArg::I64(4), JitArg::I64(0)],
        )
        .unwrap();
    assert_eq!(err_jit, JitValue::ResErr(Box::new(JitValue::U32(1))));
    let err_ll1 = unsafe { f_try_ll1(120, 4, 0) };
    let err_c11 = unsafe { f_try_c11(120, 4, 0) };
    assert!(!err_ll1.is_ok && err_ll1.err == 1);
    assert!(!err_c11.is_ok && err_c11.err == 1);

    // 3. DirectInt res<u8,u8> & SretByval res<i128,u64> & Res parameter passing
    let f_sm_ll1: unsafe extern "C" fn(u8, bool) -> CResU8U8 =
        unsafe { b.llvm_opt.sym("noesis_res_small_direct") };
    let f_sm_c11: unsafe extern "C" fn(u8, bool) -> CResU8U8 =
        unsafe { b.c11.sym("noesis_res_small_direct") };
    assert_eq!(
        b.jit
            .call_dynamic("res_small_direct", &[JitArg::U8(9), JitArg::Bool(true)])
            .unwrap(),
        JitValue::ResOk(Box::new(JitValue::U8(9)))
    );
    assert_eq!(unsafe { f_sm_ll1(9, true) }.ok, 9);
    assert_eq!(unsafe { f_sm_c11(9, false) }.err, 42);

    let big: i128 = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00_u128 as i128;
    let f_wd_ll1: unsafe extern "C" fn(i128, bool) -> CResI128U64 =
        unsafe { b.llvm_opt.sym("noesis_res_wide_sret") };
    let f_wd_c11: unsafe extern "C" fn(i128, bool) -> CResI128U64 =
        unsafe { b.c11.sym("noesis_res_wide_sret") };
    assert_eq!(
        b.jit
            .call_dynamic("res_wide_sret", &[JitArg::I128(big), JitArg::Bool(true)])
            .unwrap(),
        JitValue::ResOk(Box::new(JitValue::I128(big)))
    );
    assert_eq!(unsafe { f_wd_ll1(big, true) }.ok, big);
    assert_eq!(unsafe { f_wd_c11(big, true) }.ok, big);

    let f_insp_ll1: unsafe extern "C" fn(CResI64U32) -> i64 =
        unsafe { b.llvm_opt.sym("noesis_inspect_res_pair") };
    assert_eq!(unsafe { f_insp_ll1(ok_ll1) }, 20);
    assert_eq!(unsafe { f_insp_ll1(err_ll1) }, -1);
    assert_eq!(
        b.jit
            .call_i64("inspect_res_pair", &[JitArg::res_ok(JitValue::I64(20))])
            .unwrap(),
        20
    );
}

#[test]
fn t09_positive_n2_05_own_arena_split_jit_llvm_c11_parity() {
    let (_, sys_mod, bc) = load_and_verify_core_n2("positive/n2_05_own_arena_split.noe");
    assert_eq!(bc, 10);
    let b = N2TripleBackends::build(&sys_mod, "n2_05");

    // 1. own_lifecycle_sum(10) = sum_{i=0..10} (3i + 1) = 3*45 + 10 = 145
    let f_own_ll0: unsafe extern "C" fn(usize) -> i64 =
        unsafe { b.llvm_unopt.sym("noesis_own_lifecycle_sum") };
    let f_own_ll1: unsafe extern "C" fn(usize) -> i64 =
        unsafe { b.llvm_opt.sym("noesis_own_lifecycle_sum") };
    let f_own_c11: unsafe extern "C" fn(usize) -> i64 =
        unsafe { b.c11.sym("noesis_own_lifecycle_sum") };

    assert_eq!(
        b.jit
            .call_i64("own_lifecycle_sum", &[JitArg::Usize(10)])
            .unwrap(),
        145
    );
    assert_eq!(unsafe { f_own_ll0(10) }, 145);
    assert_eq!(unsafe { f_own_ll1(10) }, 145);
    assert_eq!(unsafe { f_own_c11(10) }, 145);

    // 2. own_make_seq(5) -> own_consume_sum -> 10+11+12+13+14 = 60
    let f_mk_ll1: unsafe extern "C" fn(usize) -> COwnI32 =
        unsafe { b.llvm_opt.sym("noesis_own_make_seq") };
    let f_cs_ll1: unsafe extern "C" fn(COwnI32) -> i32 =
        unsafe { b.llvm_opt.sym("noesis_own_consume_sum") };
    let own_ll = unsafe { f_mk_ll1(5) };
    assert_eq!(own_ll.len, 5);
    assert_eq!(unsafe { f_cs_ll1(own_ll) }, 60);

    let own_jit = b
        .jit
        .call_dynamic("own_make_seq", &[JitArg::Usize(5)])
        .unwrap();
    let JitValue::Own { ptr, len } = own_jit else {
        panic!("expected Own return, got {own_jit:?}");
    };
    assert_eq!(len, 5);
    assert_eq!(
        b.jit
            .call_i64("own_consume_sum", &[JitArg::Own { ptr, len }])
            .unwrap(),
        60
    );

    // 3. arena_scratch_dot (aligned bump alloc)
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let y = [5.0f32, 6.0, 7.0, 8.0];
    let mut scratch = vec![0u8; 256];
    let f_ar_ll1: unsafe extern "C" fn(
        *mut u8,
        usize,
        *const f32,
        usize,
        *const f32,
        usize,
    ) -> f32 = unsafe { b.llvm_opt.sym("noesis_arena_scratch_dot") };
    let f_ar_c11: unsafe extern "C" fn(
        *mut u8,
        usize,
        *const f32,
        usize,
        *const f32,
        usize,
    ) -> f32 = unsafe { b.c11.sym("noesis_arena_scratch_dot") };

    let ar_jit = b
        .jit
        .call_f32(
            "arena_scratch_dot",
            &[
                JitArg::arena(&mut scratch),
                JitArg::ro_slice(&x),
                JitArg::ro_slice(&y),
            ],
        )
        .unwrap();
    let ar_ll1 = unsafe {
        f_ar_ll1(
            scratch.as_mut_ptr(),
            scratch.len(),
            x.as_ptr(),
            x.len(),
            y.as_ptr(),
            y.len(),
        )
    };
    let ar_c11 = unsafe {
        f_ar_c11(
            scratch.as_mut_ptr(),
            scratch.len(),
            x.as_ptr(),
            x.len(),
            y.as_ptr(),
            y.len(),
        )
    };
    // 1*5 + 2*6 + 3*7 + 4*8 = 70.0
    assert_eq!(ar_jit, 70.0);
    assert_eq!(ar_ll1, 70.0);
    assert_eq!(ar_c11, 70.0);

    // 4. split_fill_halves
    let mut buf_jit = vec![0i32; 7];
    let mut buf_ll1 = vec![0i32; 7];
    let mut buf_c11 = vec![0i32; 7];
    let f_sp_ll1: unsafe extern "C" fn(*mut i32, usize, usize, i32, i32) -> usize =
        unsafe { b.llvm_opt.sym("noesis_split_fill_halves") };
    let f_sp_c11: unsafe extern "C" fn(*mut i32, usize, usize, i32, i32) -> usize =
        unsafe { b.c11.sym("noesis_split_fill_halves") };

    assert_eq!(
        b.jit
            .call_u64(
                "split_fill_halves",
                &[
                    JitArg::mut_slice(&mut buf_jit),
                    JitArg::Usize(3),
                    JitArg::I32(11),
                    JitArg::I32(22),
                ],
            )
            .unwrap(),
        7
    );
    assert_eq!(
        unsafe { f_sp_ll1(buf_ll1.as_mut_ptr(), buf_ll1.len(), 3, 11, 22) },
        7
    );
    assert_eq!(
        unsafe { f_sp_c11(buf_c11.as_mut_ptr(), buf_c11.len(), 3, 11, 22) },
        7
    );
    assert_eq!(buf_jit, [11, 11, 11, 22, 22, 22, 22]);
    assert_eq!(buf_jit, buf_ll1);
    assert_eq!(buf_ll1, buf_c11);
}

#[test]
fn t10_positive_n2_06_contracts_octagon_0bc_jit_llvm_c11_parity() {
    let (_, sys_mod, bc) = load_and_verify_core_n2("positive/n2_06_contracts_octagon_0bc.noe");
    assert!(
        bc >= 4,
        "expected >= 4 statically eliminated bounds checks, got {bc}"
    );
    let nir = lower_n2_module(&sys_mod).unwrap();

    // Verify 0 bounds checks / 0 panic / 0 unwind in emitted LLVM IR
    let emitted = emit_llvm_ir_detailed(
        &nir,
        &LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib),
    )
    .unwrap();
    assert!(!emitted.llvm_ir.contains("panic"));
    assert!(!emitted.llvm_ir.contains("bounds_check"));
    assert!(emitted.llvm_ir.contains("nounwind"));

    let b = N2TripleBackends::build(&sys_mod, "n2_06");

    // 1. call_with_contracts on pow2 slice (len = 8)
    let ring = [10u64, 20, 30, 40, 50, 60, 70, 80];
    let f_c_ll1: unsafe extern "C" fn(*const u64, usize, usize) -> u64 =
        unsafe { b.llvm_opt.sym("noesis_call_with_contracts") };
    let f_c_c11: unsafe extern "C" fn(*const u64, usize, usize) -> u64 =
        unsafe { b.c11.sym("noesis_call_with_contracts") };
    // idx=11 -> clamped=7 (80), ring[11 & 7 = 3] = 40 -> 120
    assert_eq!(
        b.jit
            .call_u64(
                "call_with_contracts",
                &[JitArg::ro_slice(&ring), JitArg::Usize(11)],
            )
            .unwrap(),
        120
    );
    assert_eq!(unsafe { f_c_ll1(ring.as_ptr(), ring.len(), 11) }, 120);
    assert_eq!(unsafe { f_c_c11(ring.as_ptr(), ring.len(), 11) }, 120);

    // 2. affine_2d_matrix_trace (3x3 matrix)
    let mat = [1.5f32, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 3.5];
    let f_m_ll1: unsafe extern "C" fn(*const f32, usize, usize, usize) -> f32 =
        unsafe { b.llvm_opt.sym("noesis_affine_2d_matrix_trace") };
    let f_m_c11: unsafe extern "C" fn(*const f32, usize, usize, usize) -> f32 =
        unsafe { b.c11.sym("noesis_affine_2d_matrix_trace") };
    assert_eq!(
        b.jit
            .call_f32(
                "affine_2d_matrix_trace",
                &[JitArg::ro_slice(&mat), JitArg::Usize(3), JitArg::Usize(3)],
            )
            .unwrap(),
        7.5
    );
    assert_eq!(unsafe { f_m_ll1(mat.as_ptr(), mat.len(), 3, 3) }, 7.5);
    assert_eq!(unsafe { f_m_c11(mat.as_ptr(), mat.len(), 3, 3) }, 7.5);

    // 3. shar_lower_bound (Conservation-of-Span theorem)
    let sorted = [2u64, 5, 9, 14, 21, 30, 42];
    let f_lb_ll1: unsafe extern "C" fn(*const u64, usize, u64) -> usize =
        unsafe { b.llvm_opt.sym("noesis_shar_lower_bound") };
    let f_lb_c11: unsafe extern "C" fn(*const u64, usize, u64) -> usize =
        unsafe { b.c11.sym("noesis_shar_lower_bound") };
    for (needle, expected) in [(1, 0), (14, 3), (15, 4), (42, 6), (99, 7)] {
        assert_eq!(
            b.jit
                .call_u64(
                    "shar_lower_bound",
                    &[JitArg::ro_slice(&sorted), JitArg::U64(needle)],
                )
                .unwrap() as usize,
            expected
        );
        assert_eq!(
            unsafe { f_lb_ll1(sorted.as_ptr(), sorted.len(), needle) },
            expected
        );
        assert_eq!(
            unsafe { f_lb_c11(sorted.as_ptr(), sorted.len(), needle) },
            expected
        );
    }
}

#[test]
fn t11_positive_n2_07_q8_inline_table_and_q4_quantization_conformance() {
    let (_, sys_mod, bc) = load_and_verify_core_n2("positive/n2_07_q8_inline_table.noe");
    assert_eq!(bc, 2);
    let cell = &sys_mod.cells[0];
    let b = N2TripleBackends::build(&sys_mod, "n2_07");

    let x = [1.0f32, -2.0, 0.5, 3.0];
    let f_ll0: unsafe extern "C" fn(*const f32, usize, usize) -> f32 =
        unsafe { b.llvm_unopt.sym("noesis_q8_row_dot") };
    let f_ll1: unsafe extern "C" fn(*const f32, usize, usize) -> f32 =
        unsafe { b.llvm_opt.sym("noesis_q8_row_dot") };
    let f_c11: unsafe extern "C" fn(*const f32, usize, usize) -> f32 =
        unsafe { b.c11.sym("noesis_q8_row_dot") };

    for row in 0..4usize {
        let ref_row = cell.decode_row(row);
        let expected: f32 = ref_row
            .iter()
            .zip(x.iter())
            .map(|(&w, &xv)| (w as f32) * xv)
            .sum();
        let r_jit = b
            .jit
            .call_f32("q8_row_dot", &[JitArg::ro_slice(&x), JitArg::Usize(row)])
            .unwrap();
        let r_ll0 = unsafe { f_ll0(x.as_ptr(), x.len(), row) };
        let r_ll1 = unsafe { f_ll1(x.as_ptr(), x.len(), row) };
        let r_c11 = unsafe { f_c11(x.as_ptr(), x.len(), row) };
        assert!((r_jit - expected).abs() < 1e-5, "row {row}: jit vs ref");
        assert!((r_ll0 - expected).abs() < 1e-5, "row {row}: ll0 vs ref");
        assert!((r_ll1 - expected).abs() < 1e-5, "row {row}: ll1 vs ref");
        assert!((r_c11 - expected).abs() < 1e-5, "row {row}: c11 vs ref");
    }

    // Normative @Q4 4-bit nibble-packing & lossless unpack conformance
    let q4 = Q4ReflexCell::from_q8(cell);
    assert_eq!(q4.expected_len(), 16);
    assert_eq!(q4.packed_byte_len(), 8); // ceil(16 / 2) = 8 bytes (2x smaller than @Q8)
    let b85 = q4.encode_base85();
    let q4_dec = Q4ReflexCell::decode_base85(q4.id, q4.rows, q4.cols, q4.scale, q4.bias, &b85)
        .expect("@Q4 Base85 decode must succeed");
    assert_eq!(q4, q4_dec);

    let unpacked = q4.to_q8_cell();
    assert!(unpacked.weights.iter().all(|&q| q <= 15));
    let x_f64 = [1.0, -2.0, 0.5, 3.0];
    let q4_mv = q4.mat_vec(&x_f64);
    let q8_mv = unpacked.mat_vec(&x_f64);
    assert_eq!(q4_mv.len(), q8_mv.len());
    for (a, b_val) in q4_mv.iter().zip(q8_mv.iter()) {
        assert_eq!(a.to_bits(), b_val.to_bits(), "@Q4 -> @Q8 unpack bit parity");
    }
}

#[test]
fn t12_positive_n2_08_extended_frontend_struct_enum_dyn_closure_utf8_parity() {
    let src = read_fixture("positive/n2_08_frontend_struct_enum_dyn.noe");
    let (sys_mod, cert) = compile_frontend_to_sys(&src).expect("extended frontend compile");
    assert!(cert.total_eliminated_bounds_checks() >= 1);

    let b = N2TripleBackends::build(&sys_mod, "n2_08");

    // 1. dyn<Evaluator> + explicit-capture closure snapshot + generic max_ord + fn_ref
    let f_dyn_ll1: unsafe extern "C" fn(u32, f32) -> f32 =
        unsafe { b.llvm_opt.sym("noesis_run_dyn_and_closure") };
    let f_dyn_c11: unsafe extern "C" fn(u32, f32) -> f32 =
        unsafe { b.c11.sym("noesis_run_dyn_and_closure") };

    // kind=0 (Affine: 3*x + 2.5): x=2 -> base=8.5 -> closure(*2)=17.0 -> +1=18.0
    // kind=1 (LutEval: 2*x + 8): x=2 -> base=12.0 -> closure(*2)=24.0 -> +1=25.0
    for (kind, x, expected) in [(0u32, 2.0f32, 18.0f32), (1, 2.0, 25.0), (0, -10.0, 1.0)] {
        let r_jit = b
            .jit
            .call_f32("run_dyn_and_closure", &[JitArg::U32(kind), JitArg::F32(x)])
            .unwrap();
        let r_ll1 = unsafe { f_dyn_ll1(kind, x) };
        let r_c11 = unsafe { f_dyn_c11(kind, x) };
        assert!((r_jit - expected).abs() < 1e-5);
        assert_eq!(r_jit.to_bits(), r_ll1.to_bits());
        assert_eq!(r_ll1.to_bits(), r_c11.to_bits());
    }

    // 2. Tagged enum + exhaustive match
    let f_act_ll1: unsafe extern "C" fn(u32, f32) -> f32 =
        unsafe { b.llvm_opt.sym("noesis_eval_action") };
    for (mode, x, expected) in [(0u32, 3.0f32, 0.0f32), (1, 3.0, 12.0), (2, 3.0, 8.0)] {
        let r_jit = b
            .jit
            .call_f32("eval_action", &[JitArg::U32(mode), JitArg::F32(x)])
            .unwrap();
        let r_ll1 = unsafe { f_act_ll1(mode, x) };
        assert_eq!(r_jit, expected);
        assert_eq!(r_ll1, expected);
    }

    // 3. RFC 3629 UTF-8 validator (valid + all 6 error codes)
    let f_utf8_ll1: unsafe extern "C" fn(*const u8, usize) -> CResUsizeU32 =
        unsafe { b.llvm_opt.sym("noesis_check_utf8_bytes") };
    let valid_utf8 = "Noesis Νόησις 🚀".as_bytes();
    let r_ok = unsafe { f_utf8_ll1(valid_utf8.as_ptr(), valid_utf8.len()) };
    assert!(r_ok.is_ok && r_ok.ok == valid_utf8.len());

    let invalid_cases: [(&[u8], u32); 6] = [
        (&[0x80], UTF8_ERR_INVALID_LEAD),
        (&[0xC0, 0xAF], UTF8_ERR_OVERLONG),
        (&[0xE2, 0x82], UTF8_ERR_TRUNCATED),
        (&[0xC2, 0x00], UTF8_ERR_BAD_CONT),
        (&[0xED, 0xA0, 0x80], UTF8_ERR_SURROGATE),
        (&[0xF4, 0x90, 0x80, 0x80], UTF8_ERR_OUT_OF_RANGE),
    ];
    for (bytes, exp_err) in invalid_cases {
        let r = unsafe { f_utf8_ll1(bytes.as_ptr(), bytes.len()) };
        assert!(
            !r.is_ok && r.err == exp_err,
            "UTF-8 err mismatch for {bytes:x?}"
        );
    }
}

#[test]
fn t13_positive_n2_09_trusted_pal_manifest_audit_and_native_execution() {
    let src = read_fixture("positive/n2_09_trusted_pal_boundary.noe");
    let digest = compute_source_blake3_hex(&src);

    // 1. Default policy (ForbidAll) MUST reject with E3008
    let err_forbid = verify_trusted_source(&src, &TrustedPolicy::ForbidAll).unwrap_err();
    assert_eq!(err_forbid.code, ERR_TRUSTED_BOUNDARY);
    assert_eq!(err_forbid.kind, TrustedErrorKind::BoundaryViolation);

    // 2. Exact manifest grant (module name + BLAKE3 + [ffi, mmio]) succeeds
    let grant = TrustedModuleGrant::new(
        "conformance_pal",
        &digest,
        [TrustedCapability::Ffi, TrustedCapability::Mmio],
    )
    .with_auditor("conformance-v1@noesis");
    let manifest = TrustedManifestPolicy::new().with_grant(grant);
    let policy = TrustedPolicy::AllowManifest(manifest);

    let verified =
        verify_trusted_module("conformance_pal", &src, &policy, AbiTarget::host()).unwrap();
    assert_eq!(verified.certificate.blake3_hex, digest);
    assert_eq!(verified.certificate.policy_mode, "manifest_verified");

    // 3. 1-byte tamper MUST fail manifest BLAKE3 check with E3008
    let tampered = src.replace("volatile_ld u32 %reg 0", "volatile_ld u32 %reg 4");
    let err_tamper =
        verify_trusted_module("conformance_pal", &tampered, &policy, AbiTarget::host())
            .unwrap_err();
    assert_eq!(err_tamper.code, ERR_TRUSTED_BOUNDARY);
    assert_eq!(err_tamper.kind, TrustedErrorKind::ManifestViolation);

    // 4. Native compilation & execution of extern "C" + volatile MMIO
    let so_path = tmp_path("trusted_pal", "so");
    compile_trusted_shared_lib_named("conformance_pal", &src, &policy, "noesis", &so_path)
        .expect("trusted PAL native compile");
    let lib = LoadedLib::open(so_path);

    let f_abs: unsafe extern "C" fn(i32) -> i32 = unsafe { lib.sym("noesis_pal_abs") };
    let f_mmio: unsafe extern "C" fn(*mut u32, u32) -> u32 =
        unsafe { lib.sym("noesis_pal_mmio_write_read") };
    assert_eq!(unsafe { f_abs(-12345) }, 12345);
    let mut fake_hw_reg: u32 = 0;
    assert_eq!(
        unsafe { f_mmio(&mut fake_hw_reg as *mut u32, 0xCAFE_BABE) },
        0xCAFE_BABE
    );
    assert_eq!(fake_hw_reg, 0xCAFE_BABE);
}

// ============================================================================
// 3. Negative Rejection Fixtures — Exact Diagnostic Codes, Witnesses & Patches
// ============================================================================

#[test]
fn t14_negative_e1001_e2001_e2002_syntax_type_undef_diagnostics() {
    let cases = [
        ("negative/e1001_syntax_error.noe", "E1001", "parse"),
        ("negative/e2001_type_mismatch.noe", "E2001", "typecheck"),
        ("negative/e2002_undefined_reg.noe", "E2002", "typecheck"),
    ];
    for (rel, exp_code, exp_phase) in cases {
        let src = read_fixture(rel);
        let report = check_source_report(rel, &src);
        assert!(!report.ok, "`{rel}` must fail verification");
        assert_eq!(report.diagnostics.len(), 1);
        let diag = &report.diagnostics[0];
        assert_eq!(diag.code, exp_code, "fixture `{rel}`");
        assert_eq!(diag.phase, exp_phase, "fixture `{rel}`");

        let parsed = parse_json(&report.to_json()).expect("JSON v2 must parse cleanly");
        assert_eq!(json_obj_get(&parsed, "ok"), &JsonValue::Bool(false));
        let d0 = &json_as_array(json_obj_get(&parsed, "diagnostics"), "diagnostics")[0];
        assert_eq!(json_as_str(json_obj_get(d0, "code"), "code"), exp_code);
    }
}

#[test]
fn t15_negative_e3001_unproven_oob_witness_and_one_turn_self_healing_patch() {
    let src = read_fixture("negative/e3001_unproven_oob_witness.noe");
    let report = check_source_report("negative/e3001_unproven_oob_witness.noe", &src);
    assert!(!report.ok);
    let diag = &report.diagnostics[0];
    assert_eq!(diag.code, "E3001");
    assert_eq!(diag.phase, "prover");

    let witness = diag
        .witness
        .as_ref()
        .expect("E3001 must emit concrete witness");
    let idx_val = *witness.get("%1").expect("witness must assign %1");
    let len_val = *witness.get("len(%0)").expect("witness must assign len(%0)");
    assert!(
        idx_val >= len_val,
        "witness must genuinely violate `%1 < len(%0)`: {witness:?}"
    );

    let patch = diag
        .patch
        .as_ref()
        .expect("E3001 must emit minimal 1-turn self-healing patch");
    let healed = apply_diagnostic_patch(&src, patch);
    let healed_report = check_source_report("healed_e3001.noe", &healed);
    assert!(
        healed_report.ok,
        "1-turn self-healing patch must verify cleanly; healed:\n{healed}\njson={}",
        healed_report.to_json()
    );
    assert!(healed_report.eliminated_bounds_checks >= 1);
}

#[test]
fn t16_negative_e3002_e3003_e3004_alias_immutability_ro_mutation() {
    let cases = [
        ("negative/e3002_mut_alias_violation.noe", "E3002", true),
        ("negative/e3003_ssa_immutability.noe", "E3003", false),
        ("negative/e3004_ro_slice_mutation.noe", "E3004", true),
    ];
    for (rel, exp_code, expect_healable_patch) in cases {
        let src = read_fixture(rel);
        let report = check_source_report(rel, &src);
        assert!(!report.ok, "`{rel}` must fail");
        let diag = &report.diagnostics[0];
        assert_eq!(diag.code, exp_code, "fixture `{rel}`");
        assert_eq!(diag.phase, "prover");
        let _ = parse_json(&report.to_json()).expect("valid JSON v2");

        if expect_healable_patch {
            let patch = diag.patch.as_ref().expect("expected 1-turn patch");
            let healed = apply_diagnostic_patch(&src, patch);
            let healed_report = check_source_report(rel, &healed);
            assert!(
                healed_report.ok,
                "1-turn patch for `{rel}` must verify cleanly; healed:\n{healed}"
            );
        }
    }
}

#[test]
fn t17_negative_e3005_contract_violation_witness_and_one_turn_patch() {
    let src = read_fixture("negative/e3005_contract_violation_witness.noe");
    let report = check_source_report("negative/e3005_contract_violation_witness.noe", &src);
    assert!(!report.ok);
    let diag = &report.diagnostics[0];
    assert_eq!(diag.code, "E3005");
    assert_eq!(diag.phase, "prover");

    let witness = diag
        .witness
        .as_ref()
        .expect("E3005 must emit concrete witness");
    let idx_val = *witness.get("%1").expect("witness %1");
    let len_val = *witness.get("len(%0)").expect("witness len(%0)");
    assert!(idx_val >= len_val);

    let patch = diag.patch.as_ref().expect("E3005 must emit 1-turn patch");
    let healed = apply_diagnostic_patch(&src, patch);
    let healed_report = check_source_report("healed_e3005.noe", &healed);
    assert!(
        healed_report.ok,
        "1-turn patch for E3005 must verify cleanly; healed:\n{healed}"
    );
}

#[test]
fn t18_negative_e3006_own_use_after_move_and_leak_diagnostics() {
    for rel in [
        "negative/e3006_own_use_after_move.noe",
        "negative/e3006_own_leak.noe",
    ] {
        let src = read_fixture(rel);
        let report = check_source_report(rel, &src);
        assert!(!report.ok, "`{rel}` must fail");
        let diag = &report.diagnostics[0];
        assert_eq!(diag.code, "E3006", "fixture `{rel}`");
        assert_eq!(diag.phase, "prover");
        let patch = diag.patch.as_ref().expect("E3006 patch");
        let healed = apply_diagnostic_patch(&src, patch);
        let healed_report = check_source_report(rel, &healed);
        assert!(
            healed_report.ok,
            "1-turn patch for `{rel}` must verify cleanly; healed:\n{healed}"
        );
    }
}

#[test]
fn t19_negative_e3007_parallel_data_race_freedom_rejection() {
    let src = read_fixture("negative/e3007_parallel_data_race.noe");
    let err = parse_and_verify_parallel(&src).expect_err("racy par_for store must fail E3007");
    assert_eq!(err.code, "E3007");
    assert_eq!(err.race_kind, Some(DataRaceKind::NonInjectiveParallelStore));
    let parsed = parse_json(&err.to_json()).expect("E3007 JSON must parse");
    assert_eq!(json_as_str(json_obj_get(&parsed, "code"), "code"), "E3007");
}

#[test]
fn t20_negative_e3008_iron_law_app_unsafe_and_forbid_all_rejection() {
    for rel in [
        "negative/e3008_app_unsafe_extern.noe",
        "negative/e3008_app_trusted_mmio.noe",
    ] {
        let src = read_fixture(rel);
        let ferr = compile_frontend_to_sys(&src).expect_err("app iron law must reject");
        assert_eq!(ferr.kind, FrontendErrorKind::TrustedBoundaryViolation);
        assert!(ferr.message.contains(ERR_TRUSTED_BOUNDARY));

        let terr = enforce_app_iron_law("app", &src).expect_err("enforce_app_iron_law E3008");
        assert_eq!(terr.code, ERR_TRUSTED_BOUNDARY);
        assert_eq!(terr.kind, TrustedErrorKind::BoundaryViolation);
    }

    let trusted_src = read_fixture("negative/e3008_trusted_under_forbid_all.noe");
    assert_eq!(TrustedPolicy::default(), TrustedPolicy::ForbidAll);
    let terr = verify_trusted_source(&trusted_src, &TrustedPolicy::ForbidAll).unwrap_err();
    assert_eq!(terr.code, ERR_TRUSTED_BOUNDARY);
    assert_eq!(terr.kind, TrustedErrorKind::BoundaryViolation);
    let ferr = compile_frontend_to_sys(&trusted_src).unwrap_err();
    assert_eq!(ferr.kind, FrontendErrorKind::TrustedBoundaryViolation);
    assert!(ferr.message.contains(ERR_TRUSTED_BOUNDARY));
}

// ============================================================================
// 4. Frozen `.noeb` v2 Binary Container Golden Vectors & Tamper Resistance
// ============================================================================

#[test]
fn t21_frozen_noeb_v2_golden_vectors_byte_exact_and_blake3_determinism() {
    let manifest = parse_json(&read_fixture("manifest.json")).unwrap();
    let goldens = json_as_array(json_obj_get(&manifest, "golden_noeb_v2"), "golden_noeb_v2");

    for entry in goldens {
        let golden_rel = json_as_str(json_obj_get(entry, "path"), "golden.path");
        let source_rel = json_as_str(json_obj_get(entry, "source"), "golden.source");
        let expected_hash = json_as_str(json_obj_get(entry, "blake3_256"), "golden.blake3_256");
        let expected_bytes = json_obj_get(entry, "bytes").as_usize().unwrap();
        let frontend = json_obj_get(entry, "extended_frontend")
            .as_bool()
            .unwrap_or(false);

        let golden_bytes = fs::read(Path::new("conformance/v1.0").join(golden_rel))
            .unwrap_or_else(|e| panic!("failed reading `{golden_rel}`: {e}"));
        assert_eq!(
            golden_bytes.len(),
            expected_bytes,
            "byte length mismatch for `{golden_rel}`"
        );
        assert_eq!(&golden_bytes[..4], NOEB_V2_MAGIC);

        // Decode frozen golden vector & re-encode byte-for-byte
        let decoded = decode_noeb_v2(&golden_bytes)
            .unwrap_or_else(|e| panic!("failed decoding golden `{golden_rel}`: {e}"));
        assert_eq!(decoded.structural_hash_hex(), expected_hash);
        let reencoded = encode_noeb_v2(&decoded);
        assert_eq!(
            reencoded, golden_bytes,
            "decode -> re-encode must be byte-for-byte identical for `{golden_rel}`"
        );

        // Re-lower from `.noe` source and prove exact byte-for-byte match with frozen golden
        let src = read_fixture(source_rel);
        let fresh_nir = if frontend {
            let (sys_mod, _) = compile_frontend_to_sys(&src).unwrap();
            lower_n2_module(&sys_mod).unwrap()
        } else {
            lower_source_to_nir(&src).unwrap()
        };
        let fresh_bytes = encode_noeb_v2(&fresh_nir);
        assert_eq!(
            fresh_bytes, golden_bytes,
            "freshly lowered `{source_rel}` diverged from frozen `{golden_rel}`"
        );
        assert_eq!(fresh_nir.structural_hash_hex(), expected_hash);

        // Comment & trailing whitespace invariance of BLAKE3-256 hash
        let annotated = format!("// conformance comment invariance check\n\n{src}\n// trailing\n");
        let annotated_nir = if frontend {
            let (sys_mod, _) = compile_frontend_to_sys(&annotated).unwrap();
            lower_n2_module(&sys_mod).unwrap()
        } else {
            lower_source_to_nir(&annotated).unwrap()
        };
        assert_eq!(
            annotated_nir.structural_hash_hex(),
            expected_hash,
            "comments/whitespace must not alter BLAKE3-256 structural hash for `{source_rel}`"
        );
    }
}

#[test]
fn t22_frozen_noeb_v2_tamper_truncation_trailing_noncanonical_rejection() {
    let golden = fs::read("conformance/v1.0/golden_noeb_v2/n2_04_schema_soa_res_try.noeb")
        .expect("read golden .noeb v2");
    assert!(decode_noeb_v2(&golden).is_ok());

    // 1. Bad magic header (NOE\x03 / NOE\x00)
    for bad_magic in [b"NOE\x03", b"NOE\x00", b"BAD!"] {
        let mut bad = golden.clone();
        bad[..4].copy_from_slice(bad_magic);
        assert!(decode_noeb_v2(&bad).is_err(), "bad magic must fail");
    }

    // 2. 1-bit flip in embedded BLAKE3-256 header
    let mut bad_hash = golden.clone();
    bad_hash[10] ^= 0x01;
    let err = decode_noeb_v2(&bad_hash).unwrap_err();
    assert!(err.to_string().contains("BLAKE3-256"));

    // 3. 1-bit flip in payload without updating header hash
    let mut bad_payload = golden.clone();
    let last = bad_payload.len() - 1;
    bad_payload[last] ^= 0x80;
    let err = decode_noeb_v2(&bad_payload).unwrap_err();
    assert!(err.to_string().contains("BLAKE3-256"));

    // 4. Truncated header (< 36 bytes) & truncated payload
    assert!(decode_noeb_v2(&golden[..35]).is_err());
    let mut trunc = golden[..golden.len() - 3].to_vec();
    let h_trunc = blake3_256(&trunc[36..]);
    trunc[4..36].copy_from_slice(&h_trunc);
    assert!(decode_noeb_v2(&trunc).is_err());

    // 5. Trailing garbage byte even with recomputed valid BLAKE3-256 hash
    let mut trailing = golden.clone();
    trailing.push(0x00);
    let h_trail = blake3_256(&trailing[36..]);
    trailing[4..36].copy_from_slice(&h_trail);
    let err = decode_noeb_v2(&trailing).unwrap_err();
    assert!(err.to_string().contains("trailing"));

    // 6. Non-canonical payload: overlong ULEB128 for string count (0x80 + ... with recomputed hash)
    let mut noncanon = Vec::with_capacity(golden.len() + 1);
    noncanon.extend_from_slice(&golden[..38]); // magic(4) + hash(32) + dialect(1) + entry_flag(1)
    let orig_str_cnt = golden[38];
    assert!(orig_str_cnt < 0x80);
    noncanon.push(orig_str_cnt | 0x80);
    noncanon.push(0x00); // overlong 2-byte ULEB128 encoding for < 128 value
    noncanon.extend_from_slice(&golden[39..]);
    let h_nc = blake3_256(&noncanon[36..]);
    noncanon[4..36].copy_from_slice(&h_nc);
    let err = decode_noeb_v2(&noncanon).unwrap_err();
    assert!(
        err.to_string().contains("non-canonical"),
        "expected non-canonical rejection, got: {err}"
    );
}

// ============================================================================
// 5. Frozen Polyglot FFI ABI Parity & Constrained-Decoding Conformance
// ============================================================================

#[test]
fn t23_c11_abi_header_size_offset_and_cross_call_parity_with_detected_clang() {
    let clang = detect_llvm_clang().expect("detect_llvm_clang() must find LLVM Clang on PATH");
    let (_, sys_mod, _) = load_and_verify_core_n2("positive/n2_04_schema_soa_res_try.noe");
    let nir = lower_n2_module(&sys_mod).unwrap();

    let pkg_dir = tmp_dir("c11_abi_pkg");
    let opts = BindOptions::new(BindTarget::C, "conf_soa_res", &pkg_dir).with_version("1.0.0");
    let art = generate_binding_package(&nir, &opts).expect("noesis bind --lang c");

    let header_path = pkg_dir.join("include/conf_soa_res.h");
    let static_lib = pkg_dir.join("lib/libconf_soa_res.a");
    assert!(header_path.is_file());
    assert!(static_lib.is_file());
    assert_eq!(art.module_blake3_hex, nir.structural_hash_hex());

    // Compile conformance/v1.0/abi/c11_abi_probe.c with detected clang (NEVER hardcoded)
    let bin_path = tmp_path("c11_abi_probe_bin", "");
    let compile_out = Command::new(&clang)
        .arg("-std=c11")
        .arg("-O2")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-I")
        .arg(pkg_dir.join("include"))
        .arg("conformance/v1.0/abi/c11_abi_probe.c")
        .arg(&static_lib)
        .arg("-lm")
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("invoke detected clang");
    assert!(
        compile_out.status.success(),
        "C11 ABI probe compile failed via `{clang}`:\nstderr:\n{}",
        String::from_utf8_lossy(&compile_out.stderr)
    );

    let run_out = Command::new(&bin_path)
        .output()
        .expect("execute C11 ABI probe");
    let _ = fs::remove_file(&bin_path);
    let _ = fs::remove_dir_all(&pkg_dir);
    assert!(
        run_out.status.success(),
        "C11 ABI probe failed with status {:?}:\nstderr:\n{}",
        run_out.status,
        String::from_utf8_lossy(&run_out.stderr)
    );
}

#[test]
fn t24_abi_vectors_json_matches_rust_llvm_and_repr_c_layout_engines() {
    let raw = read_fixture("abi/abi_vectors.json");
    let root = parse_json(&raw).expect("abi_vectors.json must parse");

    let fmt_res_kind = |k: &ResAbiKind| -> String {
        match k {
            ResAbiKind::DirectInt {
                ret_bits,
                param_bits,
            } => format!("DirectInt({ret_bits},{param_bits})"),
            ResAbiKind::X86Pair { hi_ty } => format!("X86Pair({hi_ty})"),
            ResAbiKind::Aarch64Array2I64 => "Aarch64Array2I64".to_string(),
            ResAbiKind::SretByval { use_byval } => format!("SretByval({use_byval})"),
        }
    };

    // 1. Validate res<T, E> ABI classification across x86_64, aarch64, wasm32
    for v in json_as_array(json_obj_get(&root, "res_abi_vectors"), "res_abi_vectors") {
        let ok_ty = ScalarType::parse(json_as_str(json_obj_get(v, "ok"), "ok")).unwrap();
        let err_ty = ScalarType::parse(json_as_str(json_obj_get(v, "err"), "err")).unwrap();
        for (key, triple) in [
            ("x86_64", TargetTriple::X86_64Linux),
            ("aarch64", TargetTriple::Aarch64Linux),
            ("wasm32", TargetTriple::Wasm32Simd128),
        ] {
            let exp = json_obj_get(v, key);
            let got = classify_res_abi(ok_ty, err_ty, triple);
            assert_eq!(
                got.size as usize,
                json_obj_get(exp, "size").as_usize().unwrap()
            );
            assert_eq!(
                got.align as usize,
                json_obj_get(exp, "align").as_usize().unwrap()
            );
            assert_eq!(
                fmt_res_kind(&got.kind),
                json_as_str(json_obj_get(exp, "kind"), "kind")
            );
        }
    }

    // 2. Validate exact Rust #[repr(C)] layout parity with frozen C11 res<T, E> & own<T>
    assert_eq!((size_of::<CResU8U8>(), align_of::<CResU8U8>()), (3, 1));
    assert_eq!(offset_of!(CResU8U8, ok), 1);
    assert_eq!(offset_of!(CResU8U8, err), 2);
    assert_eq!((size_of::<CResI32U32>(), align_of::<CResI32U32>()), (12, 4));
    assert_eq!(offset_of!(CResI32U32, ok), 4);
    assert_eq!(offset_of!(CResI32U32, err), 8);
    assert_eq!((size_of::<CResI32F32>(), align_of::<CResI32F32>()), (12, 4));
    assert_eq!((size_of::<CResI64U32>(), align_of::<CResI64U32>()), (24, 8));
    assert_eq!(offset_of!(CResI64U32, ok), 8);
    assert_eq!(offset_of!(CResI64U32, err), 16);
    assert_eq!(
        (size_of::<CResI128U64>(), align_of::<CResI128U64>()),
        (48, 16)
    );
    assert_eq!(offset_of!(CResI128U64, ok), 16);
    assert_eq!(offset_of!(CResI128U64, err), 32);
    assert_eq!((size_of::<COwnI32>(), align_of::<COwnI32>()), (16, 8));

    // 3. Validate own<T> ABI across x86_64, aarch64, wasm32
    assert_eq!(
        classify_own_abi(TargetTriple::X86_64Linux),
        OwnAbiKind::X86Pair
    );
    assert_eq!(own_mem_ty(TargetTriple::X86_64Linux), "{ ptr, i64 }");
    assert_eq!(
        classify_own_abi(TargetTriple::Aarch64Linux),
        OwnAbiKind::Aarch64Array2I64
    );
    assert_eq!(
        classify_own_abi(TargetTriple::Wasm32Simd128),
        OwnAbiKind::WasmSretByval
    );
    assert_eq!(own_mem_ty(TargetTriple::Wasm32Simd128), "{ ptr, i32 }");

    // 4. Validate repr(C) PalPacket across AbiTarget::X86_64, AbiTarget::Aarch64 & Rust #[repr(C)]
    let pal_src = read_fixture("positive/n2_09_trusted_pal_boundary.noe");
    let pkt_json = json_obj_get(&root, "repr_c_pal_packet");
    for target in [AbiTarget::X86_64, AbiTarget::Aarch64] {
        let layouts = compute_repr_c_layouts(&pal_src, target).expect("repr(C) layout");
        let pal = layouts.get("PalPacket").expect("PalPacket layout");
        assert_eq!(pal.size, json_obj_get(pkt_json, "size").as_usize().unwrap());
        assert_eq!(
            pal.align,
            json_obj_get(pkt_json, "align").as_usize().unwrap()
        );
        for f in json_as_array(json_obj_get(pkt_json, "fields"), "fields") {
            let fname = json_as_str(json_obj_get(f, "name"), "field.name");
            let fld = pal
                .fields
                .iter()
                .find(|x| x.name == fname)
                .unwrap_or_else(|| panic!("missing field `{fname}`"));
            assert_eq!(fld.offset, json_obj_get(f, "offset").as_usize().unwrap());
            assert_eq!(fld.size, json_obj_get(f, "size").as_usize().unwrap());
            assert_eq!(fld.align, json_obj_get(f, "align").as_usize().unwrap());
        }
    }
    assert_eq!(size_of::<RustPalPacket>(), 24);
    assert_eq!(align_of::<RustPalPacket>(), 8);
    assert_eq!(offset_of!(RustPalPacket, tag), 0);
    assert_eq!(offset_of!(RustPalPacket, flags), 2);
    assert_eq!(offset_of!(RustPalPacket, seq), 4);
    assert_eq!(offset_of!(RustPalPacket, timestamp), 8);
    assert_eq!(offset_of!(RustPalPacket, samples), 16);
    assert_eq!(offset_of!(RustPalPacket, tail), 22);
}

#[test]
fn t25_polyglot_bind_all_five_targets_and_constrained_decoding_mask_conformance() {
    // Part A: Polyglot FFI binding generation across C, Rust, Python, Node, WASM-SIMD128
    let (_, sys_mod, _) = load_and_verify_core_n2("positive/n2_04_schema_soa_res_try.noe");
    let nir = lower_n2_module(&sys_mod).unwrap();
    let expected_b3 = nir.structural_hash_hex();

    for target in BindTarget::ALL {
        let dir = tmp_dir(&format!("bind_{target}"));
        let opts = BindOptions::new(target, "conf_pkg", &dir).with_version("1.0.0");
        let art = generate_binding_package(&nir, &opts)
            .unwrap_or_else(|e| panic!("bind failed for target `{target}`: {e}"));
        assert_eq!(art.module_blake3_hex, expected_b3);
        assert!(art.primary_artifact.is_file());
        assert!(!art.compiled_artifacts.is_empty());

        match target {
            BindTarget::Rust => {
                let lib_rs = fs::read_to_string(dir.join("src/lib.rs")).unwrap();
                assert!(lib_rs.contains(&expected_b3));
                assert!(lib_rs.contains("ParticleSoaView"));
                assert!(!lib_rs.contains("pub unsafe fn"));
            }
            BindTarget::Python => {
                let init_py = fs::read_to_string(dir.join("conf_pkg/__init__.py")).unwrap();
                assert!(init_py.contains("PyObject_GetBuffer"));
                let whl = art
                    .files
                    .iter()
                    .find(|f| f.relative_path.ends_with(".whl"))
                    .expect("PEP 427 wheel");
                let whl_bytes = fs::read(&whl.path).unwrap();
                assert_eq!(&whl_bytes[..4], b"PK\x03\x04", "valid ZIP wheel magic");
            }
            BindTarget::Node => {
                let addon = fs::read_to_string(dir.join("src/addon.c")).unwrap();
                assert!(addon.contains("napi_get_typedarray_info"));
                let dts = fs::read_to_string(dir.join("index.d.ts")).unwrap();
                assert!(dts.contains("NoesisResult"));
            }
            BindTarget::C => {
                let hdr = fs::read_to_string(dir.join("include/conf_pkg.h")).unwrap();
                assert!(hdr.contains("extern \"C\""));
                assert!(hdr.contains("noesis_res_i64_u32"));
            }
            BindTarget::Wasm => {
                let bin_bytes = fs::read(&art.compiled_artifacts[0]).unwrap();
                assert_eq!(&bin_bytes[..4], b"\0asm", "valid WebAssembly binary magic");
                let mjs = fs::read_to_string(dir.join("index.mjs")).unwrap();
                assert!(mjs.contains("WebAssembly"));
            }
            BindTarget::TypeScript => {
                let dts = fs::read_to_string(dir.join("index.d.ts")).unwrap();
                assert!(dts.contains("NoesisResult"));
                assert!(dts.contains("ParticleSoA"));
                let schema = fs::read_to_string(dir.join("schema.json")).unwrap();
                assert!(schema.contains("https://json-schema.org/draft/2020-12/schema"));
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    // Part B: Constrained-decoding GBNF & stateful MaskEngine v2 on all Core !N2 fixtures
    let gbnf = emit_n2_gbnf();
    assert!(gbnf.contains("root ::= \"!N2\\n\""));
    assert!(gbnf.contains("simd-rhs ::="));
    assert!(gbnf.contains("own-alloc-stmt ::="));

    let core_n2_fixtures = [
        "positive/n2_01_scalars_i128_bitops.noe",
        "positive/n2_02_floats_f16_bf16.noe",
        "positive/n2_03_portable_simd.noe",
        "positive/n2_04_schema_soa_res_try.noe",
        "positive/n2_05_own_arena_split.noe",
        "positive/n2_06_contracts_octagon_0bc.noe",
        "positive/n2_07_q8_inline_table.noe",
    ];
    for rel in core_n2_fixtures {
        let src = read_fixture(rel);
        // Strip comment lines for strict GBNF/MaskEngine canonical token stream
        let clean: String = src
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .map(|l| format!("{l}\n"))
            .collect();
        let mut eng = MaskEngine::new();
        let mut last_status = AdvanceStatus::InProgress;
        for line in clean.split_inclusive('\n') {
            last_status = eng
                .advance(line)
                .unwrap_or_else(|e| panic!("MaskEngine rejected valid `{rel}` on `{line}`: {e}"));
        }
        assert_eq!(
            last_status,
            AdvanceStatus::Complete,
            "MaskEngine did not reach Complete for `{rel}`"
        );
    }

    // Sanity check digest_to_hex helper matches blake3_256
    let empty_hex = digest_to_hex(&blake3_256(b""));
    assert_eq!(
        empty_hex,
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
}
