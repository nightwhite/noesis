//! Comprehensive test suite for Enterprise `noesis lens v2`:
//! - Formal Audit Certificate (`AuditCertificateV2`) generation across all flagship & stdlib modules
//! - `.noeb` v2 `NirModule` direct auditing & BLAKE3-256 / SHA-256 identity binding
//! - RFC 8032 Ed25519 signing, verification, key pinning, and 1-byte tamper detection
//! - Static WCET complexity classes (`O(1)`, `O(log N)`, `O(N)`, `O(N log N)`, `O(R*C)`) & op-weights
//! - Peak stack, arena, and linear `own<T>` static + symbolic memory bounds
//! - Strict RFC 8259 JSON validity & standalone XSS-safe zero-CDN HTML rendering
//! - Human-readable Rust-like pseudocode decompiler across every `!N2` language feature

use std::fs;
use std::path::Path;

use noesis::mcp::json::parse_json;
use noesis::nir::{encode_noeb_v2, lower_n2_module};
use noesis::sec_std::crypto::{ed25519_public_key, sha256};
use noesis::sys::lens::{
    decompile_nir_to_pseudocode, decompile_source_to_pseudocode, decompile_to_pseudocode,
    escape_html, generate_audit_certificate_from_bytes, generate_audit_certificate_from_nir,
    generate_audit_certificate_from_source, generate_audit_certificate_from_sys,
    render_certificate_html, render_certificate_json, render_certificate_json_pretty,
    render_signed_certificate_html, render_signed_certificate_json, render_sys_lens_report,
    sign_certificate, verify_signed_certificate, verify_signed_certificate_json,
    verify_signed_certificate_with_key, ComplexityClass, LensError, LensVerifyError,
    CERTIFICATE_SCHEMA_VERSION, SIGNATURE_ALGORITHM,
};
use noesis::sys::parse_sys_noe;

const FLAGSHIP_EXAMPLES: [&str; 4] = [
    "examples/sys/systems_kernels.noe",
    "examples/sys/json_parser.noe",
    "examples/sys/swisstable.noe",
    "examples/sys/quicksort.noe",
];

const STDLIB_MODULES: [&str; 9] = [
    "stdlib/core/arena_vec.noe",
    "stdlib/core/blake3.noe",
    "stdlib/core/btree.noe",
    "stdlib/core/json_tape.noe",
    "stdlib/core/lz4.noe",
    "stdlib/core/q8_tensor.noe",
    "stdlib/core/sort.noe",
    "stdlib/core/swisstable.noe",
    "stdlib/core/utf8.noe",
];

fn read_repo_file(rel: &str) -> String {
    let full = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    fs::read_to_string(&full).unwrap_or_else(|e| panic!("failed to read {}: {e}", full.display()))
}

fn hex_sha256(bytes: &[u8]) -> String {
    let d = sha256(bytes);
    let mut s = String::with_capacity(64);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Checks that no raw `!N2` SSA register tokens like `%0`, `%12` leaked into decompiled Rust pseudocode.
fn assert_no_raw_ssa_registers(pseudo: &str, label: &str) {
    let bytes = pseudo.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'%' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            let start = i.saturating_sub(24);
            let end = (i + 24).min(bytes.len());
            panic!(
                "raw SSA register leaked in decompiled pseudocode for `{label}` near: {:?}",
                &pseudo[start..end]
            );
        }
    }
}

// =============================================================================
// 1. Flagship & Stdlib Full Audit Certificate Coverage
// =============================================================================

#[test]
fn audit_certificate_all_four_flagship_examples() {
    let seed = [0x42u8; 32];
    for rel in FLAGSHIP_EXAMPLES {
        let src = read_repo_file(rel);
        let cert = generate_audit_certificate_from_source(&src)
            .unwrap_or_else(|e| panic!("audit cert failed for {rel}: {e}"));

        assert_eq!(cert.schema_version, CERTIFICATE_SCHEMA_VERSION);
        assert_eq!(cert.identity.dialect, "systems-n2");
        assert_eq!(cert.identity.blake3_semantic_hash.len(), 64);
        assert_eq!(cert.identity.source_sha256, hex_sha256(src.as_bytes()));
        assert!(cert.identity.noeb_v2_bytes > 36);
        assert!(cert.safety.zero_unsafe);
        assert_eq!(cert.safety.trusted_sites, 0);
        assert!(
            cert.safety.eliminated_bounds_checks > 0,
            "{rel} should discharge inner-loop bounds checks"
        );
        assert_eq!(
            cert.safety.eliminated_bounds_checks,
            cert.safety.proven_loads + cert.safety.proven_stores + cert.safety.proven_q8_loads
        );
        assert!(!cert.functions.is_empty());
        assert_no_raw_ssa_registers(&cert.pseudocode, rel);

        // Sign, verify, parse JSON, and render HTML for every flagship example.
        let signed = sign_certificate(&cert, &seed);
        verify_signed_certificate(&signed)
            .unwrap_or_else(|e| panic!("verify failed for {rel}: {e}"));

        let json_str = render_signed_certificate_json(&signed);
        verify_signed_certificate_json(&json_str)
            .unwrap_or_else(|e| panic!("json verify failed for {rel}: {e}"));

        let html = render_signed_certificate_html(&signed);
        assert!(html.contains("0 UNSAFE"));
        assert!(html.contains("0 BOUNDS CHECKS"));
        assert!(html.contains(&signed.key_fingerprint));
    }
}

#[test]
fn audit_certificate_all_nine_stdlib_core_modules() {
    for rel in STDLIB_MODULES {
        let src = read_repo_file(rel);
        let cert = generate_audit_certificate_from_source(&src)
            .unwrap_or_else(|e| panic!("audit cert failed for {rel}: {e}"));

        assert_eq!(cert.schema_version, CERTIFICATE_SCHEMA_VERSION);
        assert_eq!(cert.identity.source_sha256, hex_sha256(src.as_bytes()));
        assert!(cert.safety.zero_unsafe);
        assert_eq!(cert.safety.trusted_sites, 0);
        assert!(
            cert.safety.eliminated_bounds_checks > 0,
            "{rel} must statically discharge bounds checks"
        );
        assert!(!cert.functions.is_empty());
        assert_no_raw_ssa_registers(&cert.pseudocode, rel);

        // Verify strict RFC 8259 JSON parsing on every stdlib certificate.
        let json = render_certificate_json(&cert);
        let parsed = parse_json(&json).unwrap_or_else(|e| panic!("invalid JSON for {rel}: {e}"));
        assert_eq!(
            parsed.get("schema_version").and_then(|v| v.as_str()),
            Some(CERTIFICATE_SCHEMA_VERSION)
        );
    }
}

// =============================================================================
// 2. `.noeb` v2 (`NirModule`) Direct Auditing & Digest Consistency
// =============================================================================

#[test]
fn audit_certificate_from_noeb_v2_nir_module_matches_semantic_hash() {
    let src = read_repo_file("examples/sys/systems_kernels.noe");
    let sys_mod = parse_sys_noe(&src).expect("parse systems_kernels.noe");
    let nir = lower_n2_module(&sys_mod).expect("lower to NIR");
    let noeb_bytes = encode_noeb_v2(&nir);

    let cert_src = generate_audit_certificate_from_source(&src).expect("cert from source");
    let cert_nir = generate_audit_certificate_from_nir(&nir).expect("cert from NIR");
    let cert_bytes =
        generate_audit_certificate_from_bytes(&noeb_bytes).expect("cert from .noeb v2");

    assert_eq!(
        cert_src.identity.blake3_semantic_hash,
        cert_nir.identity.blake3_semantic_hash
    );
    assert_eq!(
        cert_nir.identity.blake3_semantic_hash,
        cert_bytes.identity.blake3_semantic_hash
    );
    assert_eq!(cert_bytes.identity.source_sha256, hex_sha256(&noeb_bytes));
    assert_eq!(
        cert_nir.identity.function_names,
        cert_src.identity.function_names
    );
    assert_eq!(
        cert_nir.safety.eliminated_bounds_checks,
        cert_src.safety.eliminated_bounds_checks
    );

    let nir_pseudo = decompile_nir_to_pseudocode(&nir);
    assert!(nir_pseudo.contains("pub fn soa_tick_filter"));
    assert!(nir_pseudo.contains("pub fn q8_batch_rerank"));
    assert!(nir_pseudo.contains("// [PROVEN SAFE: 0 bounds check]"));
}

#[test]
fn semantic_hash_is_comment_invariant_while_source_sha256_detects_edit() {
    let src_a = r#"!N2
// Comment version A
fn add_one %0:ro<u64> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u64 = ld %0 %3
    %5:u64 = add %4 1
    yield %5
  ret %2
end
"#;
    let src_b = r#"!N2
// Completely different comment version B with extra whitespace

fn add_one %0:ro<u64> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u64 = ld %0 %3
    %5:u64 = add %4 1
    yield %5
  ret %2
end
"#;
    let cert_a = generate_audit_certificate_from_source(src_a).expect("cert A");
    let cert_b = generate_audit_certificate_from_source(src_b).expect("cert B");

    assert_eq!(
        cert_a.identity.blake3_semantic_hash, cert_b.identity.blake3_semantic_hash,
        "BLAKE3 semantic hash must be invariant to comments/whitespace"
    );
    assert_ne!(
        cert_a.identity.source_sha256, cert_b.identity.source_sha256,
        "source SHA-256 must capture exact source text"
    );
}

// =============================================================================
// 3. RFC 8032 Ed25519 Signing, Verification, Key Pinning & Tamper Detection
// =============================================================================

#[test]
fn ed25519_sign_verify_and_key_pinning() {
    let src = read_repo_file("examples/sys/systems_kernels.noe");
    let cert = generate_audit_certificate_from_source(&src).expect("cert");
    let seed = [0xA5u8; 32];
    let other_seed = [0x5Au8; 32];
    let pk = ed25519_public_key(&seed);
    let other_pk = ed25519_public_key(&other_seed);

    let signed_1 = sign_certificate(&cert, &seed);
    let signed_2 = sign_certificate(&cert, &seed);

    assert_eq!(signed_1.algorithm, SIGNATURE_ALGORITHM);
    assert_eq!(signed_1.public_key_hex.len(), 64);
    assert_eq!(signed_1.signature_hex.len(), 128);
    assert_eq!(signed_1.payload_sha256.len(), 64);
    assert!(signed_1.key_fingerprint.starts_with("SHA256:"));
    assert_eq!(
        signed_1.signature_hex, signed_2.signature_hex,
        "RFC 8032 Ed25519 signatures must be deterministic"
    );

    assert!(verify_signed_certificate(&signed_1).is_ok());
    assert!(verify_signed_certificate_with_key(&signed_1, &pk).is_ok());
    assert_eq!(
        verify_signed_certificate_with_key(&signed_1, &other_pk),
        Err(LensVerifyError::PublicKeyMismatch)
    );
}

#[test]
fn tamper_detection_on_bounds_count_hash_contract_payload_and_signature() {
    let src = r#"!N2
fn checked_head %0:ro<u64> %1:usize -> usize
  requires <= 1 len(%0)
  requires <= %1 len(%0)
  ensures <= ret len(%0)
  %2:u64 = ld %0 0
  %3:bool = lt 0 %2
  %4:usize = sel %3 %1 0
  ret %4
end
"#;
    let cert = generate_audit_certificate_from_source(src).expect("cert");
    let seed = [0x11u8; 32];
    let signed = sign_certificate(&cert, &seed);
    assert!(verify_signed_certificate(&signed).is_ok());

    // 1. Tamper bounds count inside struct
    let mut t_bounds = signed.clone();
    t_bounds.certificate.safety.eliminated_bounds_checks += 1;
    assert_eq!(
        verify_signed_certificate(&t_bounds),
        Err(LensVerifyError::CanonicalPayloadMismatch)
    );

    // 2. Tamper BLAKE3 hash inside struct
    let mut t_hash = signed.clone();
    t_hash
        .certificate
        .identity
        .blake3_semantic_hash
        .replace_range(0..2, "ff");
    assert_eq!(
        verify_signed_certificate(&t_hash),
        Err(LensVerifyError::CanonicalPayloadMismatch)
    );

    // 3. Tamper contract clause inside struct
    let mut t_contract = signed.clone();
    t_contract.certificate.safety.contract_summary[0].requires[0] = "0 <= len(%0)".to_string();
    assert_eq!(
        verify_signed_certificate(&t_contract),
        Err(LensVerifyError::CanonicalPayloadMismatch)
    );

    // 4. Tamper BOTH struct and canonical_payload_json (attacker tries to bypass struct check)
    let mut t_both = signed.clone();
    t_both.certificate.safety.eliminated_bounds_checks += 1;
    t_both.canonical_payload_json = render_certificate_json(&t_both.certificate);
    assert!(matches!(
        verify_signed_certificate(&t_both),
        Err(LensVerifyError::PayloadHashMismatch { .. })
    ));

    // 5. Attacker ALSO updates payload_sha256 without having private key -> Ed25519 catches it!
    let mut t_forged = t_both;
    t_forged.payload_sha256 = hex_sha256(t_forged.canonical_payload_json.as_bytes());
    assert_eq!(
        verify_signed_certificate(&t_forged),
        Err(LensVerifyError::SignatureInvalid)
    );

    // 6. Flip 1 hex nibble in signature_hex
    let mut t_sig = signed.clone();
    let flipped = if t_sig.signature_hex.starts_with('0') {
        "1"
    } else {
        "0"
    };
    t_sig.signature_hex.replace_range(0..1, flipped);
    assert_eq!(
        verify_signed_certificate(&t_sig),
        Err(LensVerifyError::SignatureInvalid)
    );

    // 7. Tamper 1 byte in serialized JSON envelope
    let env_json = render_signed_certificate_json(&signed);
    assert!(verify_signed_certificate_json(&env_json).is_ok());
    let tampered_json = env_json.replacen("\"zero_unsafe\":true", "\"zero_unsafe\":false", 1);
    assert_ne!(env_json, tampered_json);
    assert!(matches!(
        verify_signed_certificate_json(&tampered_json),
        Err(LensVerifyError::PayloadHashMismatch { .. })
    ));
}

// =============================================================================
// 4. Static WCET Complexity Classes & Instruction Op-Weight Breakdown
// =============================================================================

#[test]
fn wcet_classifies_o1_ologn_on_onlogn_and_orxc_accurately() {
    let sys_src = read_repo_file("examples/sys/systems_kernels.noe");
    let sys_cert = generate_audit_certificate_from_source(&sys_src).expect("systems_kernels cert");

    let by_name = |name: &str| {
        sys_cert
            .functions
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("missing function `{name}`"))
    };

    assert_eq!(
        by_name("soa_tick_filter").wcet.complexity_class,
        ComplexityClass::ON
    );
    assert_eq!(
        by_name("json_delim_scan").wcet.complexity_class,
        ComplexityClass::ON
    );
    assert_eq!(
        by_name("q8_batch_rerank").wcet.complexity_class,
        ComplexityClass::ORxC
    );
    assert_eq!(
        by_name("lower_bound_one").wcet.complexity_class,
        ComplexityClass::OLogN
    );
    assert_eq!(
        by_name("lower_bound_quad").wcet.complexity_class,
        ComplexityClass::OLogN
    );
    assert_eq!(
        by_name("branchless_lower_bound_batch")
            .wcet
            .complexity_class,
        ComplexityClass::ONLogN
    );

    // Op-weights must capture loads, stores, ALU, branches, and calls accurately.
    let rerank = by_name("q8_batch_rerank");
    assert!(rerank.wcet.op_weights.mem_loads >= 2);
    assert_eq!(rerank.wcet.op_weights.mem_stores, 1);
    assert!(rerank.wcet.op_weights.alu_ops > 0);
    assert!(rerank.wcet.op_weights.simd_ops >= 1);
    assert!(rerank.wcet.wcet_formula.contains("R * C"));

    let batch = by_name("branchless_lower_bound_batch");
    assert_eq!(batch.wcet.op_weights.calls, 2);
    assert!(batch.wcet.wcet_formula.contains("N * log2(N)"));

    // O(1) verification on quicksort sorting networks & median3_idx
    let qs_src = read_repo_file("examples/sys/quicksort.noe");
    let qs_cert = generate_audit_certificate_from_source(&qs_src).expect("quicksort cert");
    let med = qs_cert
        .functions
        .iter()
        .find(|f| f.name == "median3_idx")
        .expect("median3_idx");
    assert_eq!(med.wcet.complexity_class, ComplexityClass::O1);
    assert!(med.wcet.static_wcet_cycles.is_some());
    assert!(med.wcet.static_wcet_cycles.unwrap() > 0);

    let sort16 = qs_cert
        .functions
        .iter()
        .find(|f| f.name == "sort_le16")
        .expect("sort_le16");
    assert_eq!(sort16.wcet.complexity_class, ComplexityClass::O1);
    assert!(sort16.wcet.static_wcet_cycles.is_some());

    let sift = qs_cert
        .functions
        .iter()
        .find(|f| f.name == "sift_down")
        .expect("sift_down");
    assert_eq!(sift.wcet.complexity_class, ComplexityClass::OLogN);

    let heap = qs_cert
        .functions
        .iter()
        .find(|f| f.name == "heapsort_range")
        .expect("heapsort_range");
    assert_eq!(heap.wcet.complexity_class, ComplexityClass::ONLogN);
}

#[test]
fn wcet_recognizes_constant_inner_loops_in_json_parser_as_linear_on() {
    let src = read_repo_file("examples/sys/json_parser.noe");
    let cert = generate_audit_certificate_from_source(&src).expect("json_parser cert");

    for f in &cert.functions {
        assert_eq!(
            f.wcet.complexity_class,
            ComplexityClass::ON,
            "function `{}` has constant-64 inner loops and must classify as O(N)",
            f.name
        );
        assert!(
            f.wcet.constant_loop_count >= 1,
            "function `{}` must count its 64-byte constant inner loop",
            f.name
        );
    }
}

#[test]
fn wcet_constant_trip_loop_computes_exact_o1_cycles() {
    let src = r#"!N2
fn fixed16_sum %0:ro<u64> -> u64
  %1:usize = len %0
  guard <= 16 %1
  var %2:u64 = 0
  for_range %3 0 16
    %4:u64 = ld %0 %3
    %5:u64 = add %2 %4
    set %2 = %5
  end
  ret %2
end
"#;
    let cert = generate_audit_certificate_from_source(src).expect("cert");
    let f = &cert.functions[0];
    assert_eq!(f.wcet.complexity_class, ComplexityClass::O1);
    assert_eq!(f.wcet.constant_loop_count, 1);
    assert_eq!(f.wcet.dynamic_loop_count, 0);
    let exact = f.wcet.static_wcet_cycles.expect("exact O(1) cycle bound");
    assert!(
        exact >= 16 * 5,
        "16 iterations of load+add+set must scale cycle count, got {exact}"
    );
    assert!(f.wcet.wcet_formula.contains("exact O(1)"));
}

// =============================================================================
// 5. Peak Stack, Arena & Linear `own<T>` Memory Bounds
// =============================================================================

#[test]
fn memory_bounds_exact_static_arena_in_quicksort_and_lz4() {
    let qs_src = read_repo_file("examples/sys/quicksort.noe");
    let qs_cert = generate_audit_certificate_from_source(&qs_src).expect("quicksort cert");
    let sort_fn = qs_cert
        .functions
        .iter()
        .find(|f| f.name == "sort_u64")
        .expect("sort_u64");
    // 128*8 (usize) + 128*8 (usize) + 128*1 (u8) = 2176 B
    assert_eq!(sort_fn.memory.static_arena_bytes, 2176);
    assert!(!sort_fn.memory.has_dynamic_arena);
    assert_eq!(sort_fn.memory.arena_symbolic_bound, "2176 B");
    assert!(sort_fn.memory.peak_stack_bytes >= 64);

    let lz4_src = read_repo_file("stdlib/core/lz4.noe");
    let lz4_cert = generate_audit_certificate_from_source(&lz4_src).expect("lz4 cert");
    let comp = lz4_cert
        .functions
        .iter()
        .find(|f| f.name == "lz4_compress_block")
        .expect("lz4_compress_block");
    // 1024 * u32(4B) = 4096 B + align(64) worst-case 63 B padding
    assert_eq!(comp.memory.static_arena_bytes, 4096);
    assert_eq!(comp.memory.arena_align_padding_bytes, 63);
    assert!(!comp.memory.has_dynamic_arena);
    assert!(comp.memory.arena_symbolic_bound.contains("4096 B"));
}

#[test]
fn memory_bounds_symbolic_dynamic_arena_and_own_heap() {
    let av_src = read_repo_file("stdlib/core/arena_vec.noe");
    let av_cert = generate_audit_certificate_from_source(&av_src).expect("arena_vec cert");
    let rev = av_cert
        .functions
        .iter()
        .find(|f| f.name == "arena_vec_build_reversed")
        .expect("arena_vec_build_reversed");
    assert_eq!(rev.memory.static_arena_bytes, 8); // 1 * usize(8B)
    assert!(rev.memory.has_dynamic_arena);
    assert!(
        rev.memory.arena_symbolic_bound.contains("len(%1) * 8 B"),
        "expected symbolic arena bound with len(%1) * 8 B, got: {}",
        rev.memory.arena_symbolic_bound
    );

    let own_src = r#"!N2
fn own_alloc_mix %0:usize -> own<f32>
  own_alloc align(64) %1:own<f32> %0
  own_alloc %2:own<u64> 16
  own_free %2
  ret %1
end
"#;
    let own_cert = generate_audit_certificate_from_source(own_src).expect("own cert");
    assert_eq!(own_cert.safety.linear_own_allocs, 2);
    assert_eq!(own_cert.safety.linear_own_frees, 1);
    assert_eq!(own_cert.memory.static_own_heap_bytes, 16 * 8);
    assert!(own_cert.memory.has_dynamic_own);
    assert!(own_cert.memory.own_symbolic_bound.contains("%0 * 4 B"));
}

// =============================================================================
// 6. Strict RFC 8259 JSON & Standalone XSS-Safe HTML Renderers
// =============================================================================

#[test]
fn rfc8259_json_roundtrip_compact_pretty_and_signed_envelope() {
    let src = read_repo_file("stdlib/core/q8_tensor.noe");
    let cert = generate_audit_certificate_from_source(&src).expect("q8_tensor cert");
    let seed = [0x99u8; 32];
    let signed = sign_certificate(&cert, &seed);

    let compact = render_certificate_json(&cert);
    let pretty = render_certificate_json_pretty(&cert);
    let envelope = render_signed_certificate_json(&signed);

    let v_compact = parse_json(&compact).expect("compact JSON must satisfy strict RFC 8259");
    let v_pretty = parse_json(&pretty).expect("pretty JSON must satisfy strict RFC 8259");
    let v_env = parse_json(&envelope).expect("signed JSON must satisfy strict RFC 8259");

    assert_eq!(
        v_compact, v_pretty,
        "compact and pretty JSON must be semantically equal"
    );
    assert_eq!(
        v_compact
            .get("identity")
            .and_then(|o| o.get("blake3_semantic_hash"))
            .and_then(|v| v.as_str()),
        Some(cert.identity.blake3_semantic_hash.as_str())
    );
    assert_eq!(
        v_compact
            .get("safety")
            .and_then(|o| o.get("eliminated_bounds_checks"))
            .and_then(|v| v.as_usize()),
        Some(cert.safety.eliminated_bounds_checks)
    );
    assert_eq!(
        v_env.get("algorithm").and_then(|v| v.as_str()),
        Some(SIGNATURE_ALGORITHM)
    );
    assert!(verify_signed_certificate_json(&envelope).is_ok());
}

#[test]
fn standalone_html_zero_external_links_and_xss_safe_escaping() {
    let src = read_repo_file("examples/sys/systems_kernels.noe");
    let mut cert = generate_audit_certificate_from_source(&src).expect("cert");
    let seed = [0x33u8; 32];
    let signed = sign_certificate(&cert, &seed);

    let html_signed = render_signed_certificate_html(&signed);
    assert!(html_signed.starts_with("<!DOCTYPE html>"));
    assert!(html_signed.contains("0 UNSAFE"));
    assert!(html_signed.contains("0 BOUNDS CHECKS"));
    assert!(html_signed.contains(&signed.key_fingerprint));
    assert!(html_signed.contains(&cert.identity.blake3_semantic_hash));
    assert!(html_signed.contains("pub fn q8_batch_rerank"));

    // Strictly zero external CDN/network references or script tags.
    let lower = html_signed.to_ascii_lowercase();
    assert!(
        !lower.contains("http://"),
        "HTML must have zero external http:// links"
    );
    assert!(
        !lower.contains("https://"),
        "HTML must have zero external https:// links"
    );
    assert!(
        !lower.contains("<script"),
        "HTML must have zero <script> tags"
    );
    assert!(
        !lower.contains("@import"),
        "HTML must have zero external CSS @import"
    );

    // XSS injection test: craft malicious HTML payloads inside certificate fields.
    let xss_payload = r#"<script>alert("xss")</script><img src=x onerror='pwn()'>"#;
    cert.functions[0].name = xss_payload.to_string();
    cert.functions[0].pseudocode = format!("// {xss_payload}\npub fn x() {{}}");
    cert.safety
        .contract_summary
        .push(noesis::sys::lens::FunctionContracts {
            function: xss_payload.to_string(),
            requires: vec![xss_payload.to_string()],
            ensures: vec!["ret < 10 & ret > 0".to_string()],
        });

    let xss_html = render_certificate_html(&cert);
    assert!(
        !xss_html.contains("<script>alert"),
        "raw <script> payload must be HTML-escaped"
    );
    assert!(
        !xss_html.contains("<img src=x"),
        "raw <img> tag must be HTML-escaped"
    );
    assert!(xss_html.contains("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;"));
    assert_eq!(
        escape_html("a<b>c&d\"e'f"),
        "a&lt;b&gt;c&amp;d&quot;e&#39;f"
    );
}

// =============================================================================
// 7. Human-Readable Rust-Like Pseudocode Decompiler Feature Tests
// =============================================================================

#[test]
fn decompiler_flagship_systems_kernels_semantics_and_infix() {
    let src = read_repo_file("examples/sys/systems_kernels.noe");
    let pseudo = decompile_source_to_pseudocode(&src).expect("decompile systems_kernels");
    assert_no_raw_ssa_registers(&pseudo, "systems_kernels");

    assert!(pseudo.contains(
        "pub fn soa_tick_filter(in_0: &[f32], in_1: &[f32], in_2: &[u32], arg_3: f32) -> f32"
    ));
    assert!(pseudo.contains("let len_0: usize = in_0.len();"));
    assert!(pseudo.contains("let mut acc_sum: f32 = 0.0;"));
    assert!(pseudo.contains("for idx_i in 0.."));
    assert!(pseudo.contains("// [PROVEN SAFE: 0 bounds check]"));
    assert!(pseudo.contains("pub fn q8_batch_rerank("));
    assert!(pseudo.contains("rows: usize, cols: usize"));
    assert!(pseudo.contains("while 1 < "));
}

#[test]
fn decompiler_flagship_json_parser_swisstable_and_quicksort() {
    let json_pseudo =
        decompile_source_to_pseudocode(&read_repo_file("examples/sys/json_parser.noe"))
            .expect("decompile json_parser");
    assert_no_raw_ssa_registers(&json_pseudo, "json_parser");
    assert!(
        json_pseudo.contains("pub fn json_structural_index(in_0: &[u8], out_1: &mut [u32]) -> u64")
    );
    assert!(json_pseudo.contains("prefetch_read("));
    assert!(json_pseudo.contains("0x5555555555555555"));
    assert!(json_pseudo.contains("} else {"));

    let swiss_pseudo =
        decompile_source_to_pseudocode(&read_repo_file("examples/sys/swisstable.noe"))
            .expect("decompile swisstable");
    assert_no_raw_ssa_registers(&swiss_pseudo, "swisstable");
    assert!(swiss_pseudo.contains(".is_power_of_two()"));
    assert!(swiss_pseudo.contains("let mask: usize ="));
    assert!(swiss_pseudo.contains("& mask"));

    let qs_pseudo = decompile_source_to_pseudocode(&read_repo_file("examples/sys/quicksort.noe"))
        .expect("decompile quicksort");
    assert_no_raw_ssa_registers(&qs_pseudo, "quicksort");
    assert!(qs_pseudo.contains(".split_at_mut("));
    assert!(qs_pseudo.contains(".alloc_slice::<usize>(128)?"));
    assert!(qs_pseudo.contains("pub fn sort_u64(out_0: &mut [u64], arena: &mut Arena)"));
}

#[test]
fn decompiler_res_and_try_ret_error_propagation() {
    let src = r#"!N2
fn read_first %0:ro<u64> -> res<u64, u32>
  %1:usize = len %0
  %2:bool = lt 0 %1
  if_cond %2
    %3:u64 = ld %0 0
    %4:res<u64, u32> = ok %3
    ret %4
  end
  %5:res<u64, u32> = err 1
  ret %5
end

fn read_first_plus_ten %0:ro<u64> -> res<u64, u32>
  %1:res<u64, u32> = call read_first %0
  try_ret %2:u64 %1
  %3:u64 = add %2 10
  %4:res<u64, u32> = ok %3
  ret %4
end
"#;
    let cert = generate_audit_certificate_from_source(src).expect("res cert");
    assert_no_raw_ssa_registers(&cert.pseudocode, "res_try_ret");
    assert!(cert.pseudocode.contains("-> Result<u64, u32>"));
    assert!(cert.pseudocode.contains("return Ok("));
    assert!(cert.pseudocode.contains("return Err(1);"));
    assert!(cert.pseudocode.contains("read_first(in_0)?;"));
}

#[test]
fn decompiler_schema_soa_ro_and_col_projection() {
    let src = r#"!N2
schema align(64) OrderBook
  price:f32
  qty:f32
end

fn total_notional %0:soa_ro<OrderBook> -> f32
  col_ro %1:ro<f32> %0 price
  col_ro %2:ro<f32> %0 qty
  %3:usize = len %0
  %4:f32 = reduce_add 0.0 %3 %5
    %6:f32 = ld %1 %5
    %7:f32 = ld %2 %5
    %8:f32 = mul %6 %7
    yield %8
  ret %4
end
"#;
    let cert = generate_audit_certificate_from_source(src).expect("soa cert");
    assert_eq!(cert.identity.schemas.len(), 1);
    assert_eq!(cert.identity.schemas[0].name, "OrderBook");
    assert_eq!(cert.identity.schemas[0].align, Some(64));
    assert_eq!(cert.identity.schemas[0].row_stride_bytes, 8);
    assert_eq!(cert.safety.soa_projections, 2);

    assert_no_raw_ssa_registers(&cert.pseudocode, "schema_soa");
    assert!(cert.pseudocode.contains("#[repr(SoA, align(64))]"));
    assert!(cert.pseudocode.contains("pub struct OrderBook"));
    assert!(cert.pseudocode.contains("&SoA<OrderBook>"));
    assert!(cert.pseudocode.contains("let col_price: &[f32] ="));
    assert!(cert.pseudocode.contains("let col_qty: &[f32] ="));
    assert!(cert.pseudocode.contains("col_price[idx_i]"));
}

#[test]
fn decompiler_linear_own_t_and_contracts_requires_ensures() {
    let src = r#"!N2
fn make_and_fill %0:usize %1:f32 -> own<f32>
  requires <= 1 %0
  ensures == len(ret) %0
  own_alloc align(64) %2:own<f32> %0
  own_mut %3:mut<f32> %2
  par_for %4 0 %0
    st %3 %4 %1
  end
  own_move %5:own<f32> %2
  ret %5
end

fn sum_and_drop %0:own<f32> -> f32
  requires <= 1 len(%0)
  own_ro %1:ro<f32> %0
  %2:usize = len %1
  %3:f32 = reduce_add 0.0 %2 %4
    %5:f32 = ld %1 %4
    yield %5
  own_free %0
  ret %3
end
"#;
    let cert = generate_audit_certificate_from_source(src).expect("own + contracts cert");
    assert_eq!(cert.safety.linear_own_allocs, 1);
    assert_eq!(cert.safety.linear_own_moves, 1);
    assert_eq!(cert.safety.linear_own_frees, 1);
    assert_eq!(cert.safety.contract_summary.len(), 2);
    assert_eq!(cert.safety.contract_summary[0].requires, vec!["1 <= %0"]);
    assert_eq!(
        cert.safety.contract_summary[0].ensures,
        vec!["len(ret) == %0"]
    );
    assert_eq!(
        cert.safety.contract_summary[1].requires,
        vec!["1 <= len(%0)"]
    );

    assert_no_raw_ssa_registers(&cert.pseudocode, "own_contracts");
    assert!(cert.pseudocode.contains("#[requires(1 <= arg_0)]"));
    assert!(cert.pseudocode.contains("#[ensures(ret.len() == arg_0)]"));
    assert!(cert.pseudocode.contains("#[requires(1 <= own_0.len())]"));
    assert!(cert.pseudocode.contains("Own::alloc_zeroed::<f32>(arg_0)"));
    assert!(cert.pseudocode.contains(".as_mut_slice()"));
    assert!(cert.pseudocode.contains("// [SIMD PARALLEL LOOP]"));
    assert!(cert
        .pseudocode
        .contains("drop(own_0); // [LINEAR FREE: exact-once]"));
}

#[test]
fn decompiler_portable_simd_vec_operations_and_q8_cell() {
    let src = r#"!N2
~0:4x4:0.05:-128|(ma-cGUi5rjBfCNfPjGd

fn simd_saxpy_and_q8 %0:f32 %1:ro<f32> %2:mut<f32> -> f32
  %3:usize = len %1
  %4:usize = len %2
  guard <= %3 %4
  %5:usize = div %3 8
  %6:vec<f32, 8> = v_splat f32 8 %0
  var %7:vec<f32, 8> = %6
  for_range %8 0 %5
    %9:usize = mul %8 8
    %10:vec<f32, 8> = v_load %1 %9
    %11:vec<f32, 8> = v_load %2 %9
    %12:vec<f32, 8> = v_fma %6 %10 %11
    v_store %2 %9 %12
    %13:vec<f32, 8> = v_add %7 %12
    set %7 = %13
  end
  %14:f32 = v_hadd %7
  %15:f32 = q8_ld ~0 1 1
  %16:f32 = add %14 %15
  ret %16
end
"#;
    let cert = generate_audit_certificate_from_source(src).expect("simd + q8 cert");
    assert_eq!(cert.identity.cells.len(), 1);
    assert_eq!(cert.identity.cells[0].id, 0);
    assert_eq!(cert.identity.cells[0].param_count, 16);
    assert_eq!(cert.safety.proven_q8_loads, 1);
    assert_eq!(cert.safety.proven_loads, 2);
    assert_eq!(cert.safety.proven_stores, 1);
    assert_eq!(cert.safety.eliminated_bounds_checks, 4);
    assert!(cert.functions[0].wcet.op_weights.simd_ops >= 6);

    assert_no_raw_ssa_registers(&cert.pseudocode, "simd_q8");
    assert!(cert.pseudocode.contains("Simd::<f32, 8>::splat(arg_0)"));
    assert!(cert.pseudocode.contains("Simd<f32, 8>::load(&in_1["));
    assert!(cert.pseudocode.contains(".store(&mut out_2["));
    assert!(cert.pseudocode.contains(".reduce_sum()"));
    assert!(cert.pseudocode.contains("q8_cell_0[1][1]"));
    assert!(cert
        .pseudocode
        .contains("// [PROVEN SAFE: 0 bounds check, SIMD]"));
    assert!(cert
        .pseudocode
        .contains("// [PROVEN SAFE: 0 bounds check, @Q8 dequant]"));
}

// =============================================================================
// 8. Backwards Compatibility & Negative Error Paths
// =============================================================================

#[test]
fn legacy_render_sys_lens_report_and_from_sys_remain_compatible() {
    let src = read_repo_file("examples/sys/systems_kernels.noe");
    let sys_mod = parse_sys_noe(&src).expect("parse");

    let legacy_report = render_sys_lens_report(&sys_mod).expect("legacy lens v1 report");
    assert!(legacy_report.contains("FORMAL MEMORY, ALIAS & BOUNDS PROOF CERTIFICATE"));
    assert!(legacy_report.contains("Eliminated Bounds Checks"));

    let cert_sys = generate_audit_certificate_from_sys(&sys_mod, None).expect("cert from sys");
    let cert_src = generate_audit_certificate_from_source(&src).expect("cert from src");
    assert_eq!(
        cert_sys.identity.blake3_semantic_hash,
        cert_src.identity.blake3_semantic_hash
    );
    assert_eq!(
        cert_sys.safety.eliminated_bounds_checks,
        cert_src.safety.eliminated_bounds_checks
    );
    assert_eq!(decompile_to_pseudocode(&sys_mod), cert_src.pseudocode);
}

#[test]
fn unproven_oob_access_and_malformed_source_are_rejected() {
    let unsafe_src = r#"!N2
fn bad_oob %0:ro<u64> %1:usize -> u64
  %2:u64 = ld %0 %1
  ret %2
end
"#;
    let proof_err = generate_audit_certificate_from_source(unsafe_src)
        .expect_err("unproven load must be rejected by formal prover");
    assert!(matches!(proof_err, LensError::Proof(_)));

    let parse_err = generate_audit_certificate_from_source("!N2\nfn broken ???\n")
        .expect_err("syntax error must fail cleanly");
    assert!(matches!(parse_err, LensError::Parse(_)));
}

#[test]
fn decompiler_full_simd_mask_select_extract_shuffle_and_infix_fma() {
    let src = r#"!N2
fn simd_blend_shuffle %0:ro<i32> %1:ro<i32> -> i32
  %2:usize = len %0
  %3:usize = len %1
  guard <= 4 %2
  guard <= 4 %3
  %4:vec<i32, 4> = v_load %0 0
  %5:vec<i32, 4> = v_load %1 0
  %6:vec<i32, 4> = v_cmp_lt %4 %5
  %7:vec<i32, 4> = v_select %6 %4 %5
  %8:vec<i32, 4> = v_shuffle %7 %4 0,1,6,7
  %9:i32 = v_extract %8 2
  %10:i32 = v_hmax %8
  %11:i32 = add %9 %10
  ret %11
end
"#;
    let cert = generate_audit_certificate_from_source(src).expect("simd blend cert");
    assert_no_raw_ssa_registers(&cert.pseudocode, "simd_blend_shuffle");
    assert!(cert.pseudocode.contains(".simd_lt("));
    assert!(cert.pseudocode.contains(".select("));
    assert!(cert.pseudocode.contains("simd_shuffle("));
    assert!(cert.pseudocode.contains("[0, 1, 6, 7]"));
    assert!(cert.pseudocode.contains(".reduce_max()"));
    assert_eq!(cert.functions[0].wcet.complexity_class, ComplexityClass::O1);
    assert!(cert.functions[0].wcet.op_weights.simd_ops >= 7);

    // Verify infix FMA and parenthesized bitwise-in-comparison on systems_kernels.noe
    let sk_pseudo =
        decompile_source_to_pseudocode(&read_repo_file("examples/sys/systems_kernels.noe"))
            .expect("decompile systems_kernels");
    assert!(sk_pseudo.contains("(elem_2 & 1) != 0"));
    assert!(sk_pseudo.contains("elem_0 * elem_1 + arg_3"));
}

#[test]
fn memory_bounds_if_else_takes_branch_max_and_envelope_error_variants() {
    let src = r#"!N2
fn branch_arena_peak %0:arena %1:bool -> u64
  if_cond %1
    arena_alloc %2:mut<u64> %0 100
    st %2 0 7
    %3:u64 = ld %2 0
    ret %3
  else_br
    arena_alloc %4:mut<u64> %0 32
    st %4 0 9
    %5:u64 = ld %4 0
    ret %5
  end
end
"#;
    let cert = generate_audit_certificate_from_source(src).expect("branch arena cert");
    // Peak across mutually exclusive if/else branches is max(100*8, 32*8) = 800 B, not 1056 B!
    assert_eq!(cert.memory.static_arena_bytes, 800);
    assert_eq!(cert.memory.arena_symbolic_bound, "800 B");

    let seed = [0x77u8; 32];
    let signed = sign_certificate(&cert, &seed);
    assert!(verify_signed_certificate(&signed).is_ok());

    // Tampered key fingerprint rejected
    let mut bad_fp = signed.clone();
    bad_fp.key_fingerprint = "SHA256:0000:0000:0000:0000".to_string();
    assert!(matches!(
        verify_signed_certificate(&bad_fp),
        Err(LensVerifyError::KeyFingerprintMismatch { .. })
    ));

    // Tampered algorithm rejected
    let mut bad_alg = signed.clone();
    bad_alg.algorithm = "none".to_string();
    assert!(matches!(
        verify_signed_certificate(&bad_alg),
        Err(LensVerifyError::UnsupportedAlgorithm(_))
    ));

    // Malformed signature hex rejected
    let mut bad_sig_hex = signed.clone();
    bad_sig_hex.signature_hex = "not_hex".to_string();
    assert!(matches!(
        verify_signed_certificate(&bad_sig_hex),
        Err(LensVerifyError::InvalidSignatureHex(_))
    ));
}

#[test]
fn audit_certificate_supports_n1_reflex_bytes_via_unified_nir() {
    let n1_src = "!N1 2\n@ + * r0 2.0 r1\n";
    let cert = generate_audit_certificate_from_bytes(n1_src.as_bytes()).expect("n1 cert");
    assert_eq!(cert.schema_version, CERTIFICATE_SCHEMA_VERSION);
    assert_eq!(cert.identity.dialect, "reflex-n1");
    assert_eq!(cert.identity.blake3_semantic_hash.len(), 64);
    assert_eq!(cert.identity.source_sha256, hex_sha256(n1_src.as_bytes()));
    assert!(cert.safety.zero_unsafe);
    assert_eq!(cert.worst_case_complexity, ComplexityClass::O1);

    let seed = [0x55u8; 32];
    let signed = sign_certificate(&cert, &seed);
    assert!(verify_signed_certificate(&signed).is_ok());
    let html = render_signed_certificate_html(&signed);
    assert!(html.contains("reflex-n1"));
    assert!(html.contains("0 UNSAFE"));
}
