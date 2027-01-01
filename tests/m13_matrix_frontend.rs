//! The matrix validates entry source and reports cross-object checks, not eight native executions.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use noesis::mcp::json::{parse_json, JsonValue};
use noesis::release_matrix::target::lower_matrix_file_to_nir;
use noesis::release_matrix::{lower_verified_source_to_nir, Tier1Target};

const TINY: &str = "!N3\nfn main() -> i64 {\n    ret 7\n}\n";

struct Tree(PathBuf);

impl Tree {
    fn new_in(parent: &Path) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = parent.join(format!(
            "m13_matrix_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn temp() -> Self {
        Self::new_in(&std::env::temp_dir())
    }

    fn write(&self, name: &str, source: &str) {
        fs::write(self.0.join(name), source).unwrap();
    }

    fn cli(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_noesis"));
        cmd.args(args).current_dir(&self.0);
        cmd
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stdout_on_success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn human_matrix_accepts_n3() {
    let dir = Tree::temp();
    dir.write("tiny.noe", TINY);
    let text = stdout_on_success(dir.cli(&["matrix", "tiny.noe"]).output().unwrap());
    assert!(text.contains("8/8 targets passed"), "{text}");
}

const IMPORT: &str =
    "!N3\nuse math_util double_val\nfn main() -> u64 {\n    ret double_val(3)\n}\n";
const MATH: &str = "!N3\npub fn double_val(x: u64) -> u64 {\n    ret x * 2\n}\n";
const BAD_BOUNDS: &str =
    "!N3\nfn bad_bounds(a: ro<u64>, idx: usize) -> u64 {\n    let x = idx + 1\n    ret a[x]\n}\n";

fn field<'a>(value: &'a JsonValue, key: &str) -> &'a JsonValue {
    value
        .get(key)
        .unwrap_or_else(|| panic!("missing {key} in {value:?}"))
}

fn matrix_json(dir: &Tree, path: &str) -> JsonValue {
    parse_json(&stdout_on_success(
        dir.cli(&["matrix", path, "--json"]).output().unwrap(),
    ))
    .unwrap()
}

// Read inspected object identities, ignoring elapsed time, compiler path, and module label.
fn object_rows(report: &JsonValue) -> Vec<(&str, &str, &str, &str)> {
    assert_eq!(field(report, "all_passed").as_bool(), Some(true));
    assert_eq!(field(report, "passed_targets").as_u64(), Some(8));
    assert_eq!(field(report, "total_targets").as_u64(), Some(8));
    let mut rows = Vec::new();
    for row in field(report, "targets").as_array().unwrap() {
        let triple = field(row, "triple").as_str().unwrap();
        let hash = field(row, "blake3").as_str().unwrap();
        assert!(hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(field(row, "object_bytes").as_u64().unwrap() > 0);
        assert_eq!(field(row, "passed").as_bool(), Some(true));
        rows.push((
            triple,
            field(row, "format").as_str().unwrap(),
            field(row, "arch").as_str().unwrap(),
            hash,
        ));
    }
    rows.sort_unstable();
    let mut expected = Tier1Target::ALL.map(|t| {
        (
            t.triple(),
            t.expected_binary_format().name(),
            t.expected_arch().name(),
        )
    });
    expected.sort_unstable();
    assert_eq!(
        rows.iter()
            .map(|&(t, f, a, _)| (t, f, a))
            .collect::<Vec<_>>(),
        expected
    );
    let mut modes = Vec::new();
    for row in field(report, "lto_results").as_array().unwrap() {
        assert_eq!(field(row, "passed").as_bool(), Some(true));
        assert!(field(row, "linked_bytes").as_u64().unwrap() > 0);
        modes.push(field(row, "mode").as_str().unwrap());
    }
    modes.sort_unstable();
    assert_eq!(modes, ["full", "thin"]);
    rows
}

#[test]
fn n3_cli_matches_explicit_lower() {
    let dir = Tree::temp();
    dir.write("tiny.noe", TINY);
    stdout_on_success(
        dir.cli(&["lower", "tiny.noe", "-o", "lowered.noe"])
            .output()
            .unwrap(),
    );
    let n2 = matrix_json(&dir, "lowered.noe");
    let n3 = matrix_json(&dir, "tiny.noe");
    assert_eq!(
        field(&n2, "nir_hash_blake3").as_str().unwrap(),
        field(&n3, "nir_hash_blake3").as_str().unwrap()
    );
    assert_eq!(object_rows(&n2), object_rows(&n3));
}

#[test]
fn nested_imports_are_entry_relative() {
    let dir = Tree::temp();
    fs::create_dir(dir.0.join("nested")).unwrap();
    dir.write("nested/math_util.noe", MATH);
    dir.write("nested/main.noe", IMPORT);
    dir.write(
        "math_util.noe",
        "invalid shadow module in the working directory",
    );
    object_rows(&matrix_json(&dir, "nested/main.noe"));
}

fn matrix_error_without_toolchain(dir: &Tree, path: &str) -> String {
    let output = dir
        .cli(&["matrix", path, "--json"])
        .env("PATH", "")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        output.stdout.is_empty(),
        "unexpected matrix report on early failure"
    );
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn invalid_n3_never_reaches_codegen() {
    let dir = Tree::temp();
    dir.write("main.noe", IMPORT);
    let msg = matrix_error_without_toolchain(&dir, "main.noe");
    assert!(
        msg.contains("math_util") && !msg.contains("Clang driver"),
        "{msg}"
    );
    dir.write("main.noe", BAD_BOUNDS);
    let msg = matrix_error_without_toolchain(&dir, "main.noe");
    assert!(
        msg.contains("UNPROVEN BOUNDS") && !msg.contains("Clang driver"),
        "{msg}"
    );
    dir.write("main.noe", TINY);
    let msg = matrix_error_without_toolchain(&dir, "main.noe");
    assert!(msg.contains("Clang driver"), "{msg}");
}

#[test]
fn source_only_and_legacy_dialects() {
    let dir = Tree::temp();
    let n2 = noesis::sys::frontend::lower_n3_to_n2(TINY).unwrap();
    let hash = |src| {
        lower_verified_source_to_nir(src)
            .unwrap()
            .structural_hash_hex()
    };
    assert_eq!(hash(TINY), hash(&n2));
    for src in ["!N1 1\n@ ? > r0 0 * r0 3 + r0 1\n", &n2] {
        dir.write("legacy.noe", src);
        assert_eq!(
            lower_matrix_file_to_nir(&dir.0.join("legacy.noe"))
                .unwrap()
                .structural_hash_hex(),
            hash(src)
        );
    }

    // Make the import actually resolvable relative to the library process's CWD
    // without changing global CWD (other tests can run concurrently).
    let on_disk = Tree::new_in(&std::env::current_dir().unwrap());
    on_disk.write("math_util.noe", MATH);
    let module = format!(
        "{}::math_util",
        on_disk.0.file_name().unwrap().to_str().unwrap()
    );
    let src = IMPORT.replace("math_util", &module);
    let err = lower_verified_source_to_nir(&src).unwrap_err().to_string();
    assert!(err.contains(&module) && err.contains("not found"), "{err}");
}

// An unused typed C-ABI declaration is a legal part of the verified program.
// The matrix must preserve its signature, not strip it to enable codegen.
const TYPED_EXTERN: &str =
    "!N3\nextern fn external_value(x: i64) -> i64\nfn main() -> i64 {\n    ret 7\n}\n";

#[test]
fn typed_extern_n3_matches_explicit_lower() {
    let dir = Tree::temp();
    dir.write("extern.noe", TYPED_EXTERN);
    stdout_on_success(
        dir.cli(&["lower", "extern.noe", "-o", "lowered.noe"])
            .output()
            .unwrap(),
    );
    let n2 = matrix_json(&dir, "lowered.noe");
    let n3 = matrix_json(&dir, "extern.noe");
    assert_eq!(
        field(&n2, "nir_hash_blake3").as_str().unwrap(),
        field(&n3, "nir_hash_blake3").as_str().unwrap()
    );
    assert_eq!(object_rows(&n2), object_rows(&n3));

    let nir = lower_verified_source_to_nir(TYPED_EXTERN).unwrap();
    let ext = nir
        .extern_fn("external_value")
        .expect("must retain typed extern");
    let ty = noesis::nir::NirType::Scalar(noesis::sys::ScalarType::I64);
    assert_eq!(ext.params.as_slice(), std::slice::from_ref(&ty));
    assert_eq!(ext.ret_type, ty);
}

#[test]
fn typed_extern_module_keeps_abi_symbol() {
    let dir = Tree::temp();
    dir.write("main.noe", IMPORT);
    dir.write(
        "math_util.noe",
        &MATH.replace("!N3\n", "!N3\nextern fn external_value(x: i64) -> i64\n"),
    );
    let nir = lower_matrix_file_to_nir(&dir.0.join("main.noe")).unwrap();
    assert!(nir.extern_fn("external_value").is_some());
    assert!(nir.extern_fn("math_util__external_value").is_none());
}

#[test]
fn typed_extern_does_not_bypass_validation() {
    let dir = Tree::temp();
    dir.write(
        "invalid_type.noe",
        &TYPED_EXTERN.replace("x: i64) -> i64", "x: i64) -> ro<u8>"),
    );
    let msg = matrix_error_without_toolchain(&dir, "invalid_type.noe");
    assert!(
        msg.contains("extern") && msg.contains("return type") && !msg.contains("Clang driver"),
        "{msg}"
    );

    dir.write(
        "invalid_bounds.noe",
        &BAD_BOUNDS.replace("!N3\n", "!N3\nextern fn external_value(x: i64) -> i64\n"),
    );
    let msg = matrix_error_without_toolchain(&dir, "invalid_bounds.noe");
    assert!(
        msg.contains("UNPROVEN BOUNDS") && !msg.contains("Clang driver"),
        "{msg}"
    );
}
