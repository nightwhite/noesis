//! `noesis::web` — Unified Full-Stack Native Backend & Sub-Millisecond Vite-Replacing Frontend Compiler.
//!
//! Zero external Cargo dependencies, zero Node.js required:
//! - [`frontend`]: Sub-millisecond TS/TSX/JSX/ESM/CSS compiler, bundler, BLAKE3 fingerprinter,
//!   and gzip pre-compressor.
//! - [`routes`]: Declarative `!N3` / `!N2` native route compiler & W^X JIT / Zero-LLVM `.so` engine.
//! - [`server`]: Production [`WebServer`] & live hot-reloading [`WebDevServer`].

pub mod frontend;
pub mod routes;
pub mod server;

use std::fs;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::net_std::http::{HttpClient, HttpMethod};
pub use crate::web::frontend::{build_frontend, FrontendBuildOptions, FrontendBuildReport};
pub use crate::web::routes::{CompiledRoute, RouteTable};
pub use crate::web::server::{
    WebDevServer, WebMetrics, WebMetricsSnapshot, WebMiddlewareConfig, WebServer, WebServerOptions,
};

/// Options for a full-stack [`build_web_project`] run.
#[derive(Debug, Clone)]
pub struct WebBuildOptions {
    pub project_dir: PathBuf,
    pub out_dir: PathBuf,
    pub minify: bool,
    pub gzip: bool,
    pub emit_native_so: bool,
}

/// Complete full-stack build telemetry returned by [`build_web_project`].
#[derive(Debug, Clone)]
pub struct WebBuildReport {
    pub frontend: FrontendBuildReport,
    pub routes_compiled: usize,
    pub routes_compile_us: u64,
    pub native_so_files: Vec<PathBuf>,
    pub total_us: u64,
}

/// Empirical end-to-end benchmark report returned by [`bench_web_project`].
#[derive(Debug, Clone)]
pub struct WebBenchReport {
    pub cold_build_us: u64,
    pub frontend_build_us: u64,
    pub routes_compile_us: u64,
    pub js_raw_bytes: usize,
    pub js_gzip_bytes: usize,
    pub requests_per_bench: usize,
    pub n3_api_qps: f64,
    pub n3_api_p50_us: u64,
    pub n3_api_p99_us: u64,
    pub static_gzip_qps: f64,
    pub static_gzip_p50_us: u64,
    pub static_gzip_p99_us: u64,
    pub kv_get_qps: f64,
    pub kv_get_p50_us: u64,
    pub kv_get_p99_us: u64,
}

/// Scaffolds a runnable zero-dependency full-stack Noesis Web app (`routes/` in `!N3` + `web/` in TSX/CSS).
pub fn init_web_project(project_dir: &Path) -> Result<(), String> {
    let web_dir = project_dir.join("web");
    let styles_dir = web_dir.join("styles");
    let comp_dir = web_dir.join("components");
    let routes_dir = project_dir.join("routes");

    fs::create_dir_all(&styles_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&comp_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&routes_dir).map_err(|e| e.to_string())?;

    fs::write(
        project_dir.join("noesis.web.json"),
        r#"{
  "name": "noesis-web-app",
  "webDir": "web",
  "routesDir": "routes",
  "outDir": "dist",
  "minify": true,
  "gzip": true
}
"#,
    )
    .map_err(|e| e.to_string())?;

    fs::write(
        routes_dir.join("api.noe"),
        r#"!N3
//@route GET /api/add/:a/:b
fn api_add(a: i64, b: i64) -> i64 {
  ret a + b
}

//@route POST /api/uppercase
//@content-type text/plain; charset=utf-8
fn api_uppercase(req: ro<u8>, out: mut<u8>) -> usize {
  var i: usize = 0
  let n: usize = min(#req, #out)
  while i < n {
    let b: u8 = req[i]
    let u: u8 = (b >= 'a' && b <= 'z') ? (b - 32) : b
    out[i] = u
    i += 1
  }
  ret n
}

//@route GET /api/health
//@content-type application/json
fn api_health(out: mut<u8>) -> usize {
  if #out < 29 { ret 0 }
  out.put(0, "{\"ok\":true,\"engine\":\"noesis\"}")
  ret 29
}
"#,
    )
    .map_err(|e| e.to_string())?;

    fs::write(
        web_dir.join("index.html"),
        r#"<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Noesis Full-Stack Web</title>
    <link rel="stylesheet" href="./styles/app.css" />
  </head>
  <body>
    <div id="app"></div>
    <script type="module" src="./main.tsx"></script>
  </body>
</html>
"#,
    )
    .map_err(|e| e.to_string())?;

    fs::write(
        styles_dir.join("tokens.css"),
        ":root { --bg: #0b1020; --fg: #e2e8f0; --accent: #38bdf8; }\n",
    )
    .map_err(|e| e.to_string())?;

    fs::write(
        styles_dir.join("app.css"),
        "@import './tokens.css';\nbody { margin: 0; font-family: system-ui, sans-serif; background: var(--bg); color: var(--fg); }\n.card { max-width: 640px; margin: 48px auto; padding: 24px; border: 1px solid #1e293b; border-radius: 12px; }\n.badge { color: var(--accent); font-weight: 700; }\n",
    )
    .map_err(|e| e.to_string())?;

    fs::write(
        comp_dir.join("format.ts"),
        r#"export interface ApiScore {
  label: string;
  value: number;
}

export function formatScore(s: ApiScore): string {
  return `${s.label}: ${s.value}`;
}
"#,
    )
    .map_err(|e| e.to_string())?;

    fs::write(
        web_dir.join("main.tsx"),
        r#"import { formatScore } from './components/format';
import type { ApiScore } from './components/format';

function Header(props: { title: string; badge: string }) {
  return (
    <header>
      <h1>{props.title}</h1>
      <span className="badge">{props.badge}</span>
    </header>
  );
}

const score: ApiScore = { label: "Zero-Node Full-Stack", value: 100 };
const root = typeof document !== "undefined" ? document.getElementById("app") : null;
if (root) {
  __noesis_mount(
    <main className="card">
      <Header title="Noesis Web" badge={formatScore(score)} />
      <p>Compiled in sub-millisecond time without Vite or Node.js.</p>
    </main>,
    root
  );
}
"#,
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

/// Builds both frontend assets (`web/`) and native `!N3` backend routes (`routes/`).
pub fn build_web_project(opts: &WebBuildOptions) -> Result<WebBuildReport, String> {
    let t0 = Instant::now();
    let frontend = build_frontend(&FrontendBuildOptions {
        root_dir: opts.project_dir.join("web"),
        out_dir: opts.out_dir.clone(),
        minify: opts.minify,
        gzip: opts.gzip,
    })
    .map_err(|e| e.to_string())?;

    let so_dir = if opts.emit_native_so {
        let d = opts.out_dir.join("routes");
        fs::create_dir_all(&d).map_err(|e| e.to_string())?;
        Some(d)
    } else {
        None
    };

    let routes = RouteTable::compile_dir(&opts.project_dir.join("routes"), so_dir.as_deref())
        .map_err(|e| e.to_string())?;

    Ok(WebBuildReport {
        frontend,
        routes_compiled: routes.len(),
        routes_compile_us: routes.compile_us,
        native_so_files: routes.native_so_files,
        total_us: t0.elapsed().as_micros() as u64,
    })
}

/// Runs a live empirical build + loopback HTTP benchmark (native `!N3` API & gzipped static).
pub fn bench_web_project(project_dir: &Path, requests: usize) -> Result<WebBenchReport, String> {
    let requests = requests.max(10);
    let dist_dir = project_dir.join("dist");
    let build = build_web_project(&WebBuildOptions {
        project_dir: project_dir.to_path_buf(),
        out_dir: dist_dir.clone(),
        minify: true,
        gzip: true,
        emit_native_so: false,
    })?;

    let server = WebServer::from_project(
        project_dir,
        &dist_dir,
        SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0),
    )?;
    let port = server.port();
    let mut handle = server.start().map_err(|e| e.to_string())?;
    let mut client = HttpClient::connect_loopback(port).map_err(|e| e.to_string())?;

    // Warmup
    for _ in 0..20 {
        let _ = client.request(HttpMethod::Get, "/api/add/19/23", &[], &[]);
    }

    // 1. Native !N3 API route benchmark
    let mut api_lats = Vec::with_capacity(requests);
    let t_api = Instant::now();
    for _ in 0..requests {
        let t = Instant::now();
        let resp = client
            .request(HttpMethod::Get, "/api/add/19/23", &[], &[])
            .map_err(|e| e.to_string())?;
        if resp.status != 200 {
            handle.shutdown();
            return Err(format!("benchmark route returned HTTP {}", resp.status));
        }
        api_lats.push(t.elapsed().as_micros() as u64);
    }
    let api_sec = t_api.elapsed().as_secs_f64().max(1e-9);
    api_lats.sort_unstable();
    let n3_api_p50_us = api_lats[api_lats.len() / 2];
    let n3_api_p99_us = api_lats[(api_lats.len() * 99) / 100];

    // 2. Fingerprinted gzipped static asset benchmark
    let js_url = format!("/{}", build.frontend.js_bundle_path);
    let mut static_lats = Vec::with_capacity(requests);
    let t_st = Instant::now();
    for _ in 0..requests {
        let t = Instant::now();
        let resp = client
            .request(
                HttpMethod::Get,
                &js_url,
                &[("Accept-Encoding", "gzip")],
                &[],
            )
            .map_err(|e| e.to_string())?;
        if resp.status != 200 {
            handle.shutdown();
            return Err(format!("static asset returned HTTP {}", resp.status));
        }
        static_lats.push(t.elapsed().as_micros() as u64);
    }
    let st_sec = t_st.elapsed().as_secs_f64().max(1e-9);
    static_lats.sort_unstable();
    let static_gzip_p50_us = static_lats[static_lats.len() / 2];
    let static_gzip_p99_us = static_lats[(static_lats.len() * 99) / 100];

    // 3. Embedded persistent NoesisKV GET benchmark (seed 1 durable key, then read N times)
    let seed = client
        .request(
            HttpMethod::Put,
            "/api/kv/bench:item",
            &[("Content-Type", "application/json")],
            br#"{"ok":true,"bench":"noesis-kv"}"#,
        )
        .map_err(|e| e.to_string())?;
    if seed.status != 200 {
        handle.shutdown();
        return Err(format!("kv benchmark seed returned HTTP {}", seed.status));
    }
    let mut kv_lats = Vec::with_capacity(requests);
    let t_kv = Instant::now();
    for _ in 0..requests {
        let t = Instant::now();
        let resp = client
            .request(HttpMethod::Get, "/api/kv/bench:item", &[], &[])
            .map_err(|e| e.to_string())?;
        if resp.status != 200 {
            handle.shutdown();
            return Err(format!("kv benchmark GET returned HTTP {}", resp.status));
        }
        kv_lats.push(t.elapsed().as_micros() as u64);
    }
    let kv_sec = t_kv.elapsed().as_secs_f64().max(1e-9);
    kv_lats.sort_unstable();
    let kv_get_p50_us = kv_lats[kv_lats.len() / 2];
    let kv_get_p99_us = kv_lats[(kv_lats.len() * 99) / 100];

    handle.shutdown();

    Ok(WebBenchReport {
        cold_build_us: build.total_us,
        frontend_build_us: build.frontend.total_us,
        routes_compile_us: build.routes_compile_us,
        js_raw_bytes: build.frontend.js_raw_bytes,
        js_gzip_bytes: build.frontend.js_gzip_bytes,
        requests_per_bench: requests,
        n3_api_qps: (requests as f64) / api_sec,
        n3_api_p50_us,
        n3_api_p99_us,
        static_gzip_qps: (requests as f64) / st_sec,
        static_gzip_p50_us,
        static_gzip_p99_us,
        kv_get_qps: (requests as f64) / kv_sec,
        kv_get_p50_us,
        kv_get_p99_us,
    })
}
