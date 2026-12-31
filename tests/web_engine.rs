use std::net::{Ipv4Addr, SocketAddrV4};

use noesis::net_std::http::{
    HttpClient, HttpMethod, HttpResponse, HttpRouter, HttpServer, HttpServerConfig, HttpStatus,
};

#[test]
fn http_router_fallback_and_bind_addr_serve_dynamic_paths() {
    let router = HttpRouter::new()
        .get("/exact", |_| {
            HttpResponse::text(HttpStatus::OK, "exact-hit")
        })
        .fallback(|req| {
            HttpResponse::text(
                HttpStatus::OK,
                format!("fallback:{}:{}", req.method(), req.path()),
            )
        });

    let server = HttpServer::bind_addr(
        SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0),
        router,
        HttpServerConfig::default(),
    )
    .expect("bind_addr on 127.0.0.1:0");
    let port = server.port();
    let mut handle = server.start().expect("start server");

    let mut client = HttpClient::connect_loopback(port).expect("connect loopback");
    let r1 = client
        .request(HttpMethod::Get, "/exact", &[], &[])
        .expect("GET /exact");
    assert_eq!(r1.status, 200);
    assert_eq!(r1.body, b"exact-hit");

    let r2 = client
        .request(HttpMethod::Get, "/assets/app.deadbeef.js", &[], &[])
        .expect("GET /assets/app.deadbeef.js");
    assert_eq!(r2.status, 200);
    assert_eq!(r2.body, b"fallback:GET:/assets/app.deadbeef.js");

    handle.shutdown();
}

#[test]
fn frontend_compiler_bundles_ts_tsx_css_fingerprints_gzip_and_executes_in_node() {
    use noesis::sec_std::compress::gzip_decompress;
    use noesis::web::frontend::{build_frontend, FrontendBuildOptions};
    use std::fs;
    use std::process::Command;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_web_fe_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let web_dir = tmp.join("web");
    let out_dir = tmp.join("dist");
    fs::create_dir_all(web_dir.join("components")).unwrap();

    fs::write(
        web_dir.join("index.html"),
        r#"<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>Noesis Web Test</title>
    <link rel="stylesheet" href="./styles/main.css" />
  </head>
  <body>
    <div id="app"></div>
    <script type="module" src="./main.tsx"></script>
  </body>
</html>
"#,
    )
    .unwrap();

    fs::create_dir_all(web_dir.join("styles")).unwrap();
    fs::write(
        web_dir.join("styles/tokens.css"),
        "/* design tokens */\n:root { --accent: #00e5ff; }\n",
    )
    .unwrap();
    fs::write(
        web_dir.join("styles/main.css"),
        "@import './tokens.css';\nbody { color: var(--accent); margin: 0; }\n",
    )
    .unwrap();

    fs::write(
        web_dir.join("components/math.ts"),
        r#"
export interface Metric {
  label: string;
  value: number;
}

export type ScoreList = number[];

export enum Status {
  Ready = 200,
  Busy = 503,
}

export function sumScores<T extends number>(items: T[]): number {
  let acc: number = 0;
  for (let i: number = 0; i < items.length; i++) {
    acc += items[i];
  }
  return acc;
}
"#,
    )
    .unwrap();

    fs::write(
        web_dir.join("main.tsx"),
        r#"
import { sumScores, Status } from './components/math';
import type { Metric } from './components/math';

function Badge(props: { label: string; total: number }) {
  return <span className="badge">{props.label}:{props.total}</span>;
}

const metrics: Metric[] = [
  { label: "a", value: 10 },
  { label: "b", value: 32 },
];
const total: number = sumScores(metrics.map((m: Metric): number => m.value));
const statusCode = Status.Ready as number;

const root = (globalThis as any).__NOESIS_TEST_ROOT__;
if (root) {
  __noesis_mount(
    <>
      <section data-status={statusCode}>
        <h1>Noesis</h1>
        <Badge label="sum" total={total} />
        <ul>{metrics.map((m) => <li>{m.label}={m.value}</li>)}</ul>
      </section>
    </>,
    root
  );
}
"#,
    )
    .unwrap();

    let report = build_frontend(&FrontendBuildOptions {
        root_dir: web_dir.clone(),
        out_dir: out_dir.clone(),
        minify: true,
        gzip: true,
    })
    .expect("frontend build should succeed");

    assert!(report.js_modules_bundled >= 2);
    assert!(report.css_files_bundled >= 2);
    assert!(report.js_bundle_path.starts_with("assets/app."));
    assert!(report.js_bundle_path.ends_with(".js"));
    assert!(report
        .css_bundle_path
        .as_deref()
        .unwrap()
        .starts_with("assets/style."));

    // Verify rewritten index.html references fingerprinted assets
    let built_html = fs::read_to_string(out_dir.join("index.html")).unwrap();
    assert!(built_html.contains(&format!("/{}", report.js_bundle_path)));
    assert!(built_html.contains(&format!("/{}", report.css_bundle_path.as_ref().unwrap())));

    // Verify gzip pre-compressed artifact round-trips byte-exact
    let js_raw = fs::read(out_dir.join(&report.js_bundle_path)).unwrap();
    let js_gz = fs::read(out_dir.join(format!("{}.gz", report.js_bundle_path))).unwrap();
    let decompressed = gzip_decompress(&js_gz).expect("valid gzip");
    assert_eq!(decompressed, js_raw);

    // Verify manifest.json exists and records hashed assets
    let manifest = fs::read_to_string(out_dir.join("manifest.json")).unwrap();
    assert!(manifest.contains(&report.js_bundle_path));

    // Execute the compiled bundle in Node.js with a minimal DOM shim to prove runtime correctness
    let runner_js = format!(
        r#"
function mkNode(tag) {{
  return {{
    tag,
    attrs: {{}},
    children: [],
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    appendChild(c) {{ this.children.push(c); return c; }},
  }};
}}
globalThis.document = {{
  createElement: (tag) => mkNode(tag),
  createTextNode: (t) => ({{ text: String(t) }}),
  createDocumentFragment: () => ({{ frag: true, children: [], appendChild(c) {{ this.children.push(c); return c; }} }}),
}};
globalThis.__NOESIS_TEST_ROOT__ = mkNode("div");
{}
function renderText(n) {{
  if (n.text !== undefined) return n.text;
  const inner = (n.children || []).map(renderText).join("");
  if (n.frag) return inner;
  const attrs = Object.entries(n.attrs || {{}}).map(([k,v]) => ` ${{k}}="${{v}}"`).join("");
  return `<${{n.tag}}${{attrs}}>${{inner}}</${{n.tag}}>`;
}}
console.log(renderText(globalThis.__NOESIS_TEST_ROOT__));
"#,
        String::from_utf8_lossy(&js_raw)
    );
    let out = Command::new("node")
        .arg("-e")
        .arg(&runner_js)
        .output()
        .expect("node should be available");
    assert!(
        out.status.success(),
        "compiled JS failed in node:\nstderr: {}\nbundle:\n{}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&js_raw)
    );
    let rendered = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(
        rendered,
        r#"<div><section data-status="200"><h1>Noesis</h1><span class="badge">sum:42</span><ul><li>a=10</li><li>b=32</li></ul></section></div>"#
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn fullstack_n3_routes_build_serve_gzip_etag_and_spa_fallback() {
    use noesis::sec_std::compress::gzip_decompress;
    use noesis::web::{build_web_project, init_web_project, WebBuildOptions, WebServer};
    use std::fs;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_web_full_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    init_web_project(&tmp).expect("init_web_project should scaffold starter app");

    let build = build_web_project(&WebBuildOptions {
        project_dir: tmp.clone(),
        out_dir: tmp.join("dist"),
        minify: true,
        gzip: true,
        emit_native_so: false,
    })
    .expect("build_web_project should succeed");
    assert!(build.routes_compiled >= 2);
    assert!(build.frontend.js_modules_bundled >= 1);

    let server = WebServer::from_project(
        &tmp,
        &tmp.join("dist"),
        SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0),
    )
    .expect("start WebServer");
    let port = server.port();
    let mut handle = server.start().expect("listen");

    let mut client = HttpClient::connect_loopback(port).expect("connect");

    // 1. !N3 scalar parameterized route: GET /api/add/19/23 -> 42
    let r_add = client
        .request(HttpMethod::Get, "/api/add/19/23", &[], &[])
        .expect("GET /api/add/19/23");
    assert_eq!(r_add.status, 200);
    let add_body = String::from_utf8_lossy(&r_add.body);
    assert!(
        add_body.contains("\"result\":42"),
        "expected result 42, got: {add_body}"
    );

    // 2. !N3 zero-copy buffer route: POST /api/uppercase
    let r_up = client
        .request(HttpMethod::Post, "/api/uppercase", &[], b"hello noesis!")
        .expect("POST /api/uppercase");
    assert_eq!(r_up.status, 200);
    assert_eq!(r_up.body, b"HELLO NOESIS!");

    // 3. Fingerprinted JS asset with gzip negotiation + ETag 304
    let js_url = format!("/{}", build.frontend.js_bundle_path);
    let r_js = client
        .request(
            HttpMethod::Get,
            &js_url,
            &[("Accept-Encoding", "gzip")],
            &[],
        )
        .expect("GET fingerprinted js");
    assert_eq!(r_js.status, 200);
    let ce = r_js
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-encoding"))
        .map(|(_, v)| v.as_str());
    assert_eq!(ce, Some("gzip"));
    let decoded = gzip_decompress(&r_js.body).expect("valid gzip payload");
    assert!(String::from_utf8_lossy(&decoded).contains("__noesis_h"));

    let etag = r_js
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("etag"))
        .map(|(_, v)| v.clone())
        .expect("ETag header present");
    let r_304 = client
        .request(
            HttpMethod::Get,
            &js_url,
            &[("If-None-Match", etag.as_str())],
            &[],
        )
        .expect("GET with If-None-Match");
    assert_eq!(r_304.status, 304);

    // 4. SPA fallback serves index.html
    let r_spa = client
        .request(HttpMethod::Get, "/dashboard/live", &[], &[])
        .expect("GET SPA path");
    assert_eq!(r_spa.status, 200);
    assert!(String::from_utf8_lossy(&r_spa.body).contains("<!doctype html>"));

    handle.shutdown();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn dev_server_hot_reloads_n3_routes_and_frontend_on_file_edit() {
    use noesis::web::{init_web_project, WebDevServer};
    use std::fs;
    use std::time::{Duration, Instant};

    let tmp = std::env::temp_dir().join(format!(
        "noesis_web_dev_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    init_web_project(&tmp).expect("init_web_project");

    let dev = WebDevServer::start(&tmp, SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
        .expect("start WebDevServer");
    let port = dev.port();

    let mut client = HttpClient::connect_loopback(port).expect("connect dev server");

    // Verify HMR script is injected into /
    let r_idx = client.request(HttpMethod::Get, "/", &[], &[]).unwrap();
    assert_eq!(r_idx.status, 200);
    assert!(String::from_utf8_lossy(&r_idx.body).contains("/__noesis_hmr"));

    // Verify initial !N3 route returns a + b = 5
    let r1 = client
        .request(HttpMethod::Get, "/api/add/2/3", &[], &[])
        .unwrap();
    assert!(String::from_utf8_lossy(&r1.body).contains("\"result\":5"));

    // Edit !N3 route live on disk to return a * b + 100 = 106
    let route_path = tmp.join("routes/api.noe");
    let orig = fs::read_to_string(&route_path).unwrap();
    let edited = orig.replace("ret a + b", "ret a * b + 100");
    assert_ne!(orig, edited);
    fs::write(&route_path, edited).unwrap();

    // Poll /__noesis_hmr until generation >= 2
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut reloaded = false;
    while Instant::now() < deadline {
        let h = client
            .request(HttpMethod::Get, "/__noesis_hmr", &[], &[])
            .unwrap();
        let body = String::from_utf8_lossy(&h.body);
        if body.contains("\"generation\":2") || body.contains("\"generation\":3") {
            reloaded = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(reloaded, "dev server should hot-reload on file edit");

    // Verify hot-reloaded native !N3 route immediately returns 106!
    let r2 = client
        .request(HttpMethod::Get, "/api/add/2/3", &[], &[])
        .unwrap();
    let b2 = String::from_utf8_lossy(&r2.body);
    assert!(
        b2.contains("\"result\":106"),
        "expected hot-reloaded result 106, got: {b2}"
    );

    dev.shutdown();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_web_init_build_native_so_and_bench_end_to_end() {
    use noesis::web::WebServer;
    use std::fs;
    use std::process::Command;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_web_cli_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let bin = env!("CARGO_BIN_EXE_noesis");

    // 1. `noesis web init <dir>`
    let init_out = Command::new(bin)
        .args(["web", "init", tmp.to_str().unwrap()])
        .output()
        .expect("run noesis web init");
    assert!(
        init_out.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );

    // 2. `noesis web build <dir> --native-so --json`
    let build_out = Command::new(bin)
        .args([
            "web",
            "build",
            tmp.to_str().unwrap(),
            "--native-so",
            "--json",
        ])
        .output()
        .expect("run noesis web build");
    assert!(
        build_out.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let build_json = String::from_utf8_lossy(&build_out.stdout);
    assert!(build_json.contains("\"routes_compiled\":3"), "{build_json}");
    assert!(
        build_json.contains("\"js_bundle_path\":\"assets/app."),
        "{build_json}"
    );
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let so_path = tmp.join("dist/routes/api.so");
        assert!(
            so_path.is_file(),
            "expected Zero-LLVM native .so at {}",
            so_path.display()
        );
        let so_bytes = fs::read(&so_path).unwrap();
        assert_eq!(
            &so_bytes[..4],
            b"\x7fELF",
            "api.so must be a valid ELF64 binary"
        );
    }

    // 3. Verify GET /api/health (`BufferOutOnly` ABI with `!N3` out.put string literal)
    let server = WebServer::from_project(
        &tmp,
        &tmp.join("dist"),
        SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0),
    )
    .expect("WebServer from built project");
    let port = server.port();
    let mut handle = server.start().expect("start");
    let mut client = HttpClient::connect_loopback(port).expect("connect");
    let r_health = client
        .request(HttpMethod::Get, "/api/health", &[], &[])
        .unwrap();
    assert_eq!(r_health.status, 200);
    assert_eq!(r_health.body, br#"{"ok":true,"engine":"noesis"}"#);
    handle.shutdown();

    // 4. `noesis web bench <dir> --requests 400 --json`
    let bench_out = Command::new(bin)
        .args([
            "web",
            "bench",
            tmp.to_str().unwrap(),
            "--requests",
            "400",
            "--json",
        ])
        .output()
        .expect("run noesis web bench");
    assert!(
        bench_out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let bench_json = String::from_utf8_lossy(&bench_out.stdout);
    assert!(bench_json.contains("\"n3_api_qps\":"), "{bench_json}");
    assert!(bench_json.contains("\"static_gzip_qps\":"), "{bench_json}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn frontend_compiler_detects_cyclic_imports_and_mcp_web_build_works() {
    use noesis::mcp::json::JsonValue;
    use noesis::mcp::tools::dispatch_tool;
    use noesis::web::frontend::{build_frontend, FrontendBuildOptions, FrontendError};
    use noesis::web::init_web_project;
    use std::collections::BTreeMap;
    use std::fs;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_web_edge_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));

    // 1. Cyclic ESM import must return FrontendError::CyclicImport
    let cyc = tmp.join("cyclic");
    fs::create_dir_all(&cyc).unwrap();
    fs::write(
        cyc.join("index.html"),
        r#"<html><body><script type="module" src="./a.ts"></script></body></html>"#,
    )
    .unwrap();
    fs::write(cyc.join("a.ts"), "import './b';\nexport const a = 1;\n").unwrap();
    fs::write(cyc.join("b.ts"), "import './a';\nexport const b = 2;\n").unwrap();

    let err = build_frontend(&FrontendBuildOptions {
        root_dir: cyc.clone(),
        out_dir: tmp.join("cyclic_dist"),
        minify: true,
        gzip: true,
    })
    .expect_err("cyclic import must fail");
    assert!(
        matches!(err, FrontendError::CyclicImport(_)),
        "expected CyclicImport, got: {err:?}"
    );

    // 2. MCP `noesis_web_build` tool builds full-stack project cleanly
    let app = tmp.join("mcp_app");
    init_web_project(&app).unwrap();
    let mut args = BTreeMap::new();
    args.insert(
        "project_dir".to_string(),
        JsonValue::from(app.to_str().unwrap()),
    );
    let out = dispatch_tool("noesis_web_build", &args).expect("MCP noesis_web_build");
    assert!(!out.is_error);
    assert!(out.text.contains("\"ok\":true"), "{}", out.text);
    assert!(out.text.contains("\"routes_compiled\":3"), "{}", out.text);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn web_server_persistent_kv_crud_survives_restart() {
    use noesis::mcp::json::parse_json;
    use noesis::web::{
        build_web_project, init_web_project, WebBuildOptions, WebServer, WebServerOptions,
    };
    use std::fs;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_web_kv_persist_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    init_web_project(&tmp).expect("init_web_project");
    build_web_project(&WebBuildOptions {
        project_dir: tmp.clone(),
        out_dir: tmp.join("dist"),
        minify: true,
        gzip: true,
        emit_native_so: false,
    })
    .expect("build_web_project");

    let user1_payload = br#"{"name":"Ada","role":"admin"}"#;
    let user2_payload = b"ephemeral-user";
    let theme_payload = b"dark";

    // Phase 1: Start server, perform PUT / GET / prefix scan / DELETE, then shut down completely.
    {
        let server = WebServer::from_project(
            &tmp,
            &tmp.join("dist"),
            SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0),
        )
        .expect("start WebServer phase 1");
        let metrics = server.metrics();
        let port = server.port();
        let mut handle = server.start().expect("listen phase 1");
        let mut client = HttpClient::connect_loopback(port).expect("connect phase 1");

        // PUT /api/kv/user:1
        let r_put1 = client
            .request(
                HttpMethod::Put,
                "/api/kv/user:1",
                &[("Content-Type", "application/json")],
                user1_payload,
            )
            .expect("PUT /api/kv/user:1");
        assert_eq!(r_put1.status, 200);
        let put1_json = parse_json(&String::from_utf8_lossy(&r_put1.body)).expect("valid JSON");
        assert_eq!(put1_json.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            put1_json.get("key").and_then(|v| v.as_str()),
            Some("user:1")
        );
        assert_eq!(
            put1_json.get("bytes").and_then(|v| v.as_i64()),
            Some(user1_payload.len() as i64)
        );

        // PUT /api/kv/user:2 & /api/kv/config:theme
        let r_put2 = client
            .request(HttpMethod::Put, "/api/kv/user:2", &[], user2_payload)
            .expect("PUT /api/kv/user:2");
        assert_eq!(r_put2.status, 200);
        let r_put3 = client
            .request(HttpMethod::Put, "/api/kv/config:theme", &[], theme_payload)
            .expect("PUT /api/kv/config:theme");
        assert_eq!(r_put3.status, 200);

        // GET /api/kv/user:1
        let r_get1 = client
            .request(HttpMethod::Get, "/api/kv/user:1", &[], &[])
            .expect("GET /api/kv/user:1");
        assert_eq!(r_get1.status, 200);
        assert_eq!(r_get1.body, user1_payload);

        // GET /api/kv?prefix=user:
        let r_scan = client
            .request(HttpMethod::Get, "/api/kv?prefix=user:", &[], &[])
            .expect("GET /api/kv?prefix=user:");
        assert_eq!(r_scan.status, 200);
        let scan_json = parse_json(&String::from_utf8_lossy(&r_scan.body)).expect("scan JSON");
        assert_eq!(scan_json.get("count").and_then(|v| v.as_i64()), Some(2));
        let keys: Vec<&str> = scan_json
            .get("keys")
            .and_then(|v| v.as_array())
            .expect("keys array")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(keys, vec!["user:1", "user:2"]);

        // DELETE /api/kv/user:2 (first true, second false)
        let r_del = client
            .request(HttpMethod::Delete, "/api/kv/user:2", &[], &[])
            .expect("DELETE /api/kv/user:2");
        assert_eq!(r_del.status, 200);
        let del_json = parse_json(&String::from_utf8_lossy(&r_del.body)).expect("del JSON");
        assert_eq!(del_json.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            del_json.get("deleted").and_then(|v| v.as_bool()),
            Some(true)
        );

        let r_del2 = client
            .request(HttpMethod::Delete, "/api/kv/user:2", &[], &[])
            .expect("DELETE missing key");
        assert_eq!(r_del2.status, 200);
        let del2_json = parse_json(&String::from_utf8_lossy(&r_del2.body)).expect("del2 JSON");
        assert_eq!(
            del2_json.get("deleted").and_then(|v| v.as_bool()),
            Some(false)
        );

        assert!(metrics.snapshot().kv_ops >= 7);
        handle.shutdown();
    }

    assert!(
        tmp.join("data/store.nkv").is_file(),
        "persistent WAL file data/store.nkv must exist on disk"
    );

    // Phase 2: Boot a brand-new WebServer pointing at the same project_dir and verify persistence.
    {
        let server2 = WebServer::from_project(
            &tmp,
            &tmp.join("dist"),
            SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0),
        )
        .expect("start WebServer phase 2");
        let port2 = server2.port();
        let mut handle2 = server2.start().expect("listen phase 2");
        let mut client2 = HttpClient::connect_loopback(port2).expect("connect phase 2");

        let r_persisted = client2
            .request(HttpMethod::Get, "/api/kv/user:1", &[], &[])
            .expect("GET persisted /api/kv/user:1");
        assert_eq!(r_persisted.status, 200);
        assert_eq!(r_persisted.body, user1_payload);

        let r_theme = client2
            .request(HttpMethod::Get, "/api/kv/config:theme", &[], &[])
            .expect("GET persisted /api/kv/config:theme");
        assert_eq!(r_theme.status, 200);
        assert_eq!(r_theme.body, theme_payload);

        let r_deleted = client2
            .request(HttpMethod::Get, "/api/kv/user:2", &[], &[])
            .expect("GET deleted /api/kv/user:2");
        assert_eq!(r_deleted.status, 404);

        let r_all = client2
            .request(HttpMethod::Get, "/api/kv", &[], &[])
            .expect("GET /api/kv all");
        assert_eq!(r_all.status, 200);
        let all_json = parse_json(&String::from_utf8_lossy(&r_all.body)).expect("all JSON");
        assert_eq!(all_json.get("count").and_then(|v| v.as_i64()), Some(2));

        let r_enc = client2
            .request(HttpMethod::Get, "/api/kv?prefix=user%3A", &[], &[])
            .expect("GET /api/kv?prefix=user%3A");
        assert_eq!(r_enc.status, 200);
        let enc_json = parse_json(&String::from_utf8_lossy(&r_enc.body)).expect("enc JSON");
        assert_eq!(enc_json.get("count").and_then(|v| v.as_i64()), Some(1));

        handle2.shutdown();
    }

    // Phase 3: Verify custom data_dir option writes store.nkv into custom directory.
    {
        let custom_dir = tmp.join("custom_kv_dir");
        let server3 = WebServer::from_project_with_options(
            &tmp,
            &tmp.join("dist"),
            SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0),
            WebServerOptions {
                data_dir: Some(custom_dir.clone()),
                ..Default::default()
            },
        )
        .expect("start WebServer with custom data_dir");
        let port3 = server3.port();
        let mut handle3 = server3.start().expect("listen phase 3");
        let mut client3 = HttpClient::connect_loopback(port3).expect("connect phase 3");

        let r = client3
            .request(HttpMethod::Put, "/api/kv/custom", &[], b"ok")
            .expect("PUT custom");
        assert_eq!(r.status, 200);
        handle3.shutdown();
        assert!(custom_dir.join("store.nkv").is_file());
    }

    // Phase 4: Verify live load benchmark includes persistent NoesisKV GET throughput.
    {
        let bench = noesis::web::bench_web_project(&tmp, 100).expect("bench_web_project");
        assert!(bench.n3_api_qps > 0.0);
        assert!(bench.static_gzip_qps > 0.0);
        assert!(bench.kv_get_qps > 0.0);
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn web_server_cors_preflight_rate_limit_and_metrics() {
    use noesis::mcp::json::parse_json;
    use noesis::web::{
        build_web_project, init_web_project, WebBuildOptions, WebServer, WebServerOptions,
    };
    use std::fs;

    let tmp = std::env::temp_dir().join(format!(
        "noesis_web_mw_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    init_web_project(&tmp).expect("init_web_project");
    build_web_project(&WebBuildOptions {
        project_dir: tmp.clone(),
        out_dir: tmp.join("dist"),
        minify: true,
        gzip: true,
        emit_native_so: false,
    })
    .expect("build_web_project");

    let server = WebServer::from_project_with_options(
        &tmp,
        &tmp.join("dist"),
        SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0),
        WebServerOptions {
            data_dir: Some(tmp.join("data")),
            cors_allow_origin: Some("*".to_string()),
            rate_limit_rps: Some(3),
            rate_limit_burst: Some(3),
            enable_request_metrics: true,
        },
    )
    .expect("start WebServer with middleware");
    let metrics = server.metrics();
    let port = server.port();
    let mut handle = server.start().expect("listen");
    let mut client = HttpClient::connect_loopback(port).expect("connect");

    let find_header = |headers: &[(String, String)], name: &str| -> Option<String> {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.clone())
    };

    // 1. OPTIONS preflight returns 204 No Content + full CORS headers
    let r_opt = client
        .request(
            HttpMethod::Options,
            "/api/kv/item:1",
            &[
                ("Origin", "https://example.com"),
                ("Access-Control-Request-Method", "PUT"),
            ],
            &[],
        )
        .expect("OPTIONS preflight");
    assert_eq!(r_opt.status, 204);
    assert_eq!(
        find_header(&r_opt.headers, "access-control-allow-origin").as_deref(),
        Some("*")
    );
    let allow_methods =
        find_header(&r_opt.headers, "access-control-allow-methods").expect("allow-methods header");
    for m in ["GET", "POST", "PUT", "DELETE", "OPTIONS"] {
        assert!(
            allow_methods.contains(m),
            "expected {m} in Access-Control-Allow-Methods: {allow_methods}"
        );
    }
    let allow_headers =
        find_header(&r_opt.headers, "access-control-allow-headers").expect("allow-headers header");
    assert!(allow_headers.contains("Content-Type"));
    assert!(allow_headers.contains("Authorization"));

    // 2. First 3 requests within burst succeed with Access-Control-Allow-Origin: *
    let r1 = client
        .request(HttpMethod::Get, "/api/health", &[], &[])
        .expect("req 1");
    assert_eq!(r1.status, 200);
    assert_eq!(
        find_header(&r1.headers, "access-control-allow-origin").as_deref(),
        Some("*")
    );

    let r2 = client
        .request(HttpMethod::Put, "/api/kv/item:1", &[], b"hello")
        .expect("req 2");
    assert_eq!(r2.status, 200);
    assert_eq!(
        find_header(&r2.headers, "access-control-allow-origin").as_deref(),
        Some("*")
    );

    let r3 = client
        .request(HttpMethod::Get, "/api/kv/item:1", &[], &[])
        .expect("req 3");
    assert_eq!(r3.status, 200);
    assert_eq!(r3.body, b"hello");
    assert_eq!(
        find_header(&r3.headers, "access-control-allow-origin").as_deref(),
        Some("*")
    );

    // 3. Bursting past limit triggers 429 Too Many Requests with Retry-After: 1
    let mut saw_429 = false;
    for _ in 0..4 {
        let r = client
            .request(HttpMethod::Get, "/api/health", &[], &[])
            .expect("burst request");
        if r.status == 429 {
            saw_429 = true;
            assert_eq!(find_header(&r.headers, "retry-after").as_deref(), Some("1"));
            assert_eq!(
                find_header(&r.headers, "access-control-allow-origin").as_deref(),
                Some("*")
            );
            let err_json = parse_json(&String::from_utf8_lossy(&r.body)).expect("429 JSON");
            assert_eq!(
                err_json.get("error").and_then(|v| v.as_str()),
                Some("rate_limit_exceeded")
            );
        }
    }
    assert!(
        saw_429,
        "expected 429 Too Many Requests when bursting past RPS=3"
    );

    // 4. GET /__noesis_metrics reports rate_limited >= 1 and matches Rust WebMetrics
    let r_metrics = client
        .request(HttpMethod::Get, "/__noesis_metrics", &[], &[])
        .expect("GET /__noesis_metrics");
    assert_eq!(r_metrics.status, 200);
    assert_eq!(
        find_header(&r_metrics.headers, "access-control-allow-origin").as_deref(),
        Some("*")
    );
    let m_json = parse_json(&String::from_utf8_lossy(&r_metrics.body)).expect("metrics JSON");
    let total_reqs = m_json
        .get("total_requests")
        .and_then(|v| v.as_i64())
        .expect("total_requests");
    let kv_ops = m_json
        .get("kv_ops")
        .and_then(|v| v.as_i64())
        .expect("kv_ops");
    let rate_limited = m_json
        .get("rate_limited")
        .and_then(|v| v.as_i64())
        .expect("rate_limited");
    assert!(
        total_reqs >= 8,
        "expected total_requests >= 8, got {total_reqs}"
    );
    assert!(kv_ops >= 2, "expected kv_ops >= 2, got {kv_ops}");
    assert!(
        rate_limited >= 1,
        "expected rate_limited >= 1, got {rate_limited}"
    );

    let snap = metrics.snapshot();
    assert_eq!(snap.rate_limited, rate_limited as u64);
    assert_eq!(snap.kv_ops, kv_ops as u64);
    assert_eq!(snap.total_requests, total_reqs as u64);
    assert_eq!(HttpStatus::TOO_MANY_REQUESTS.code, 429);
    assert_eq!(HttpStatus::from_code(429), HttpStatus::TOO_MANY_REQUESTS);

    handle.shutdown();
    let _ = fs::remove_dir_all(&tmp);
}
