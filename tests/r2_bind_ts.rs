//! TDD Integration Suite for R2-5:
//! - `noesis bind --lang ts` (zero-dependency TypeScript contract, typed Fetch/JSON-RPC client & JSON Schema Draft 2020-12 generator)
//! - Full `!N3` source support across all 6 `noesis bind` targets (`rust`, `python`, `node`, `c`, `wasm`, `ts`)

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::bind::{generate_binding_package_from_source, BindOptions, BindTarget};
use noesis::mcp::json::{parse_json, JsonValue};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "noesis_r2_bind_ts_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_checked(cmd: &mut Command, label: &str) -> String {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{label}`: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "`{label}` failed (status={}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        out.status
    );
    stdout
}

fn n2_contract_module_src() -> &'static str {
    r#"!N2
schema align(64) OrderTick
  ts:i64
  price:f32
  qty:f32
  side:u8
end

fn tick_notional %0:soa_ro<OrderTick> %1:f32 -> f32
  %2:usize = len %0
  col_ro %3:ro<f32> %0 price
  col_ro %4:ro<f32> %0 qty
  %5:f32 = reduce_add 0.0 %2 %6
    %7:f32 = ld %3 %6
    %8:f32 = ld %4 %6
    %9:f32 = fma %7 %8 %1
    yield %9
  ret %5
end

fn scale_inplace %0:ro<f32> %1:mut<f32> %2:f32 %3:arena -> usize
  %4:usize = len %0
  %5:usize = len %1
  %6:usize = min %4 %5
  for_range %7 0 %6
    %8:f32 = ld %0 %7
    %9:f32 = mul %8 %2
    st %1 %7 %9
  end
  ret %6
end

fn checked_div %0:i64 %1:i64 -> res<i64, u32>
  %2:bool = eq %1 0
  if_cond %2
    %3:res<i64, u32> = err 1
    ret %3
  end
  %4:i64 = div %0 %1
  %5:res<i64, u32> = ok %4
  ret %5
end
"#
}

fn n3_contract_module_src() -> &'static str {
    r#"!N3
schema TelemetryPoint {
    ts: i64,
    value: f32,
    tag: u8,
}

fn f32_dot(a: ro<f32>, b: ro<f32>) -> f32 {
    let n = min(#a, #b)
    ret sum(i in 0..n => a[i] * b[i])
}

fn checked_ratio(num: i64, den: i64) -> res<i64, u32> {
    if den == 0 {
        ret err(400)
    }
    ret ok(num / den)
}
"#
}

#[test]
fn bind_ts_generates_strict_dts_client_and_json_schema_from_n2_and_n3() {
    let tmp = TempDirGuard::new("ts_contract");

    // --- Part A: !N2 module with schema, SoA, slices, arena, and res<T, E> ---
    let n2_dir = tmp.path().join("n2_pkg");
    let n2_opts =
        BindOptions::new(BindTarget::TypeScript, "order-engine", &n2_dir).with_version("1.4.0");
    let n2_set = generate_binding_package_from_source(n2_contract_module_src(), &n2_opts)
        .expect("TypeScript bind failed on !N2 module");

    assert_eq!(n2_set.target, BindTarget::TypeScript);
    assert_eq!(n2_set.exported_functions, 3);
    assert_eq!(n2_set.bound_schemas, 1);

    for expected in [
        "index.d.ts",
        "client.ts",
        "client.mjs",
        "schema.json",
        "package.json",
    ] {
        assert!(
            n2_set.file(expected).is_some(),
            "missing generated file `{expected}` in manifest"
        );
        assert!(
            n2_dir.join(expected).is_file(),
            "missing generated file `{expected}` on disk"
        );
    }

    let dts = fs::read_to_string(n2_dir.join("index.d.ts")).unwrap();
    let client_ts = fs::read_to_string(n2_dir.join("client.ts")).unwrap();
    let client_mjs = fs::read_to_string(n2_dir.join("client.mjs")).unwrap();
    let schema_json_raw = fs::read_to_string(n2_dir.join("schema.json")).unwrap();
    let pkg_json_raw = fs::read_to_string(n2_dir.join("package.json")).unwrap();

    // 1. Validate `index.d.ts` interfaces, TypedArray SoA columns, NoesisResult, Client, JSDoc proofs
    assert!(
        dts.contains("export interface OrderTick {"),
        "missing record interface OrderTick:\n{dts}"
    );
    assert!(
        dts.contains("export interface OrderTickSoA {"),
        "missing SoA interface OrderTickSoA:\n{dts}"
    );
    assert!(
        dts.contains("BigInt64Array"),
        "expected BigInt64Array for i64 SoA column:\n{dts}"
    );
    assert!(
        dts.contains("Float32Array"),
        "expected Float32Array for f32 SoA column:\n{dts}"
    );
    assert!(
        dts.contains("Uint8Array"),
        "expected Uint8Array for u8 SoA column:\n{dts}"
    );
    assert!(
        dts.contains("export type NoesisResult<T, E> ="),
        "missing NoesisResult<T, E>:\n{dts}"
    );
    assert!(
        dts.contains("ok: true; value: T") && dts.contains("ok: false; error: E"),
        "NoesisResult union must match `{{ ok: true; value: T }} | {{ ok: false; error: E }}`:\n{dts}"
    );
    assert!(
        dts.contains("export interface OrderEngineClient {"),
        "missing typed client interface OrderEngineClient:\n{dts}"
    );
    assert!(
        dts.contains("tick_notional(")
            && dts.contains("scale_inplace(")
            && dts.contains("checked_div("),
        "missing exported function methods in OrderEngineClient:\n{dts}"
    );
    assert!(
        dts.contains("NoesisResult<bigint, number>"),
        "expected NoesisResult<bigint, number> for checked_div:\n{dts}"
    );
    assert!(
        dts.contains("@noesis-verified") && dts.contains("@noesis-bounds-checks-eliminated"),
        "expected JSDoc formal bounds-proof metadata in index.d.ts:\n{dts}"
    );
    assert!(
        dts.contains("export function createOrderEngineClient("),
        "missing createOrderEngineClient factory declaration:\n{dts}"
    );

    // 2. Validate `client.ts` & `client.mjs` endpoints
    assert!(
        client_ts.contains("export function createOrderEngineClient("),
        "missing createOrderEngineClient in client.ts"
    );
    assert!(
        client_ts.contains("/api/tick_notional")
            && client_ts.contains("/api/scale_inplace")
            && client_ts.contains("/api/checked_div"),
        "missing /api/<fn> endpoints in client.ts"
    );
    assert!(
        client_mjs.contains("export function createOrderEngineClient("),
        "missing createOrderEngineClient in client.mjs"
    );

    // 3. Parse & validate `package.json`
    let pkg_json = parse_json(&pkg_json_raw).expect("package.json must be valid JSON");
    assert_eq!(
        pkg_json.get("name").and_then(JsonValue::as_str),
        Some("order-engine")
    );
    assert_eq!(
        pkg_json.get("version").and_then(JsonValue::as_str),
        Some("1.4.0")
    );
    assert_eq!(
        pkg_json.get("type").and_then(JsonValue::as_str),
        Some("module")
    );
    assert_eq!(
        pkg_json.get("types").and_then(JsonValue::as_str),
        Some("./index.d.ts")
    );

    // 4. Parse & validate `schema.json` (JSON Schema Draft 2020-12)
    let schema_json = parse_json(&schema_json_raw).expect("schema.json must be valid JSON");
    assert_eq!(
        schema_json.get("$schema").and_then(JsonValue::as_str),
        Some("https://json-schema.org/draft/2020-12/schema")
    );
    let defs = schema_json
        .get("$defs")
        .expect("schema.json must contain $defs");
    assert!(defs.get("OrderTick").is_some(), "missing $defs.OrderTick");
    assert!(
        defs.get("OrderTickSoA").is_some(),
        "missing $defs.OrderTickSoA"
    );
    assert!(
        defs.get("TickNotionalRequest").is_some() && defs.get("TickNotionalResponse").is_some(),
        "missing TickNotional request/response JSON Schema defs"
    );
    assert!(
        defs.get("CheckedDivRequest").is_some() && defs.get("CheckedDivResponse").is_some(),
        "missing CheckedDiv request/response JSON Schema defs"
    );

    // 5. `node --check` syntax verification on `client.mjs`
    run_checked(
        Command::new("node")
            .arg("--check")
            .arg(n2_dir.join("client.mjs")),
        "node --check client.mjs",
    );

    // 6. Execute `client.mjs` in Node.js v22 against a mock `fetch` verifying:
    //    - `/api/<fn>` POST requests + JSON payloads
    //    - `NoesisResult<T, E>` ok & err decoding
    //    - scalar & SoA argument serialization
    //    - strict response shape validation rejecting malformed payloads
    let client_url = format!("file://{}", n2_dir.join("client.mjs").display());
    let node_test_script = format!(
        r#"
import {{ createOrderEngineClient, MODULE_BLAKE3_HEX, EXPORTED_FUNCTIONS, validateOrderTick }} from {client_url:?};

if (MODULE_BLAKE3_HEX.length !== 64) throw new Error("bad blake3");
if (!EXPORTED_FUNCTIONS.includes("checked_div")) throw new Error("missing checked_div");

const calls = [];
const mockFetch = async (url, init) => {{
  calls.push({{ url, method: init.method, body: JSON.parse(init.body) }});
  if (url === "https://api.noesis.test/api/checked_div") {{
    const [a, b] = JSON.parse(init.body).args;
    if (BigInt(b) === 0n) {{
      return {{
        ok: true,
        status: 200,
        json: async () => ({{ ok: false, error: 1 }}),
      }};
    }}
    return {{
      ok: true,
      status: 200,
      json: async () => ({{ ok: true, value: (BigInt(a) / BigInt(b)).toString() }}),
    }};
  }}
  if (url === "https://api.noesis.test/api/tick_notional") {{
    return {{
      ok: true,
      status: 200,
      json: async () => ({{ value: 42.5 }}),
    }};
  }}
  if (url === "https://api.noesis.test/api/scale_inplace") {{
    return {{
      ok: true,
      status: 200,
      json: async () => 3,
    }};
  }}
  return {{ ok: false, status: 404, text: async () => "not found" }};
}};

const client = createOrderEngineClient("https://api.noesis.test/", {{ fetch: mockFetch }});

const okRes = await client.checked_div(84n, 2n);
if (!okRes.ok || okRes.value !== 42n) throw new Error("unexpected okRes: " + JSON.stringify(okRes, (_, v) => typeof v === "bigint" ? v.toString() : v));

const errRes = await client.checked_div(10n, 0n);
if (errRes.ok || errRes.error !== 1) throw new Error("unexpected errRes: " + JSON.stringify(errRes));

const notional = await client.tick_notional(
  {{
    ts: new BigInt64Array([1000n, 2000n]),
    price: new Float32Array([10.0, 20.0]),
    qty: new Float32Array([1.0, 1.5]),
    side: new Uint8Array([1, 0]),
  }},
  2.5,
);
if (notional !== 42.5) throw new Error("unexpected notional: " + notional);

const scaled = await client.scale_inplace(
  new Float32Array([1, 2, 3]),
  new Float32Array([0, 0, 0]),
  2.0,
  new Uint8Array(16),
);
if (scaled !== 3n) throw new Error("unexpected scaled: " + scaled);

if (!validateOrderTick({{ ts: 100n, price: 1.5, qty: 2.0, side: 1 }})) {{
  throw new Error("validateOrderTick rejected valid record");
}}
if (validateOrderTick({{ ts: 100n, price: "bad", qty: 2.0, side: 1 }})) {{
  throw new Error("validateOrderTick accepted invalid record");
}}

// Response shape validation must reject malformed NoesisResult
const badClient = createOrderEngineClient("https://api.noesis.test", {{
  fetch: async () => ({{ ok: true, status: 200, json: async () => ({{ broken: true }}) }}),
}});
let caughtBadShape = false;
try {{
  await badClient.checked_div(1n, 1n);
}} catch (e) {{
  caughtBadShape = e instanceof TypeError;
}}
if (!caughtBadShape) throw new Error("expected TypeError on invalid response shape");

if (calls.length !== 4) throw new Error("expected 4 mock fetch calls, got " + calls.length);
console.log("NODE_TS_CLIENT_EXEC_OK");
"#
    );

    let node_out = run_checked(
        Command::new("node").args(["--input-type=module", "-e", &node_test_script]),
        "node execute generated client.mjs against mock fetch",
    );
    assert!(
        node_out.contains("NODE_TS_CLIENT_EXEC_OK"),
        "unexpected node output:\n{node_out}"
    );

    // --- Part B: !N3 module with `schema` + `fn` (`ro<f32>` & `res<i64, u32>`) ---
    let n3_dir = tmp.path().join("n3_pkg");
    let n3_opts =
        BindOptions::new(BindTarget::TypeScript, "telemetry-api", &n3_dir).with_version("0.2.0");
    let n3_set = generate_binding_package_from_source(n3_contract_module_src(), &n3_opts)
        .expect("TypeScript bind failed on !N3 module");

    assert_eq!(n3_set.exported_functions, 2);
    assert_eq!(n3_set.bound_schemas, 1);
    let n3_dts = fs::read_to_string(n3_dir.join("index.d.ts")).unwrap();
    assert!(n3_dts.contains("export interface TelemetryPoint {"));
    assert!(n3_dts.contains("export interface TelemetryPointSoA {"));
    assert!(n3_dts.contains("export interface TelemetryApiClient {"));
    assert!(n3_dts.contains("f32_dot("));
    assert!(n3_dts.contains("checked_ratio("));
    assert!(n3_dts.contains("NoesisResult<bigint, number>"));
    run_checked(
        Command::new("node")
            .arg("--check")
            .arg(n3_dir.join("client.mjs")),
        "node --check !N3 client.mjs",
    );
}

#[test]
fn bind_all_six_targets_accept_n3_source_and_cli_lang_ts_works() {
    let tmp = TempDirGuard::new("all6_n3_cli");

    // 1. Verify BindTarget parsing and 6-target registry
    assert_eq!(BindTarget::parse("ts"), Some(BindTarget::TypeScript));
    assert_eq!(
        BindTarget::parse("typescript"),
        Some(BindTarget::TypeScript)
    );
    assert_eq!(BindTarget::TypeScript.name(), "ts");
    assert_eq!(BindTarget::ALL.len(), 6);

    // 2. Run `generate_binding_package_from_source` across ALL 6 targets on a `!N3` module!
    let src = n3_contract_module_src();
    let mut expected_blake3: Option<String> = None;

    for target in BindTarget::ALL {
        let out_dir = tmp.path().join(format!("target_{}", target.name()));
        let opts = BindOptions::new(target, "telemetry_suite", &out_dir).with_version("0.3.0");
        let set = generate_binding_package_from_source(src, &opts)
            .unwrap_or_else(|e| panic!("!N3 bind failed for target `{target}`: {e}"));

        assert_eq!(set.target, target);
        assert_eq!(set.exported_functions, 2, "target={target}");
        assert_eq!(set.bound_schemas, 1, "target={target}");
        assert!(set.primary_artifact.is_file(), "target={target}");
        assert!(!set.compiled_artifacts.is_empty(), "target={target}");

        if let Some(ref b3) = expected_blake3 {
            assert_eq!(
                &set.module_blake3_hex, b3,
                "NIR BLAKE3 mismatch for target `{target}`"
            );
        } else {
            expected_blake3 = Some(set.module_blake3_hex.clone());
        }
    }

    // 3. Run the actual `noesis bind <file.noe> --lang ts -o <out_dir>` CLI command!
    let noe_path = tmp.path().join("telemetry.noe");
    fs::write(&noe_path, src).expect("write !N3 source file");
    let cli_out_dir = tmp.path().join("cli_ts_out");

    let noesis_bin = env!("CARGO_BIN_EXE_noesis");
    let cli_stdout = run_checked(
        Command::new(noesis_bin)
            .arg("bind")
            .arg(&noe_path)
            .args(["--lang", "ts", "-o"])
            .arg(&cli_out_dir)
            .args(["--name", "telemetry-cli", "--version", "2.0.0"]),
        "noesis bind --lang ts",
    );
    assert!(
        cli_stdout.contains("target=ts") && cli_stdout.contains("files=5"),
        "expected `target=ts` and `files=5` summary in CLI output:\n{cli_stdout}"
    );

    for expected in [
        "index.d.ts",
        "client.ts",
        "client.mjs",
        "schema.json",
        "package.json",
    ] {
        let p = cli_out_dir.join(expected);
        assert!(p.is_file(), "CLI did not emit `{expected}`");
        let content = fs::read_to_string(&p).unwrap();
        assert!(!content.is_empty(), "CLI emitted empty `{expected}`");
    }

    let cli_schema = parse_json(&fs::read_to_string(cli_out_dir.join("schema.json")).unwrap())
        .expect("CLI schema.json must be valid JSON");
    assert_eq!(
        cli_schema.get("$schema").and_then(JsonValue::as_str),
        Some("https://json-schema.org/draft/2020-12/schema")
    );
    run_checked(
        Command::new("node")
            .arg("--check")
            .arg(cli_out_dir.join("client.mjs")),
        "node --check CLI client.mjs",
    );
}
