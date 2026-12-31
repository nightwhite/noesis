//! Full-Stack Production `WebServer` & Live Hot-Reloading `WebDevServer` (`noesis::web::server`).
//!
//! Serves compiled `!N3` native routes alongside in-memory fingerprinted & gzip-precompressed
//! static assets over Noesis's zero-copy `CompletionRing` [`HttpServer`].

use std::collections::HashMap;
use std::fs;
use std::io;
use std::net::SocketAddrV4;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, UNIX_EPOCH};

use crate::data_std::kv::{KvOptions, NoesisKv};
use crate::mcp::json::JsonValue;
use crate::net_std::http::{
    percent_decode, HttpMethod, HttpRequestView, HttpResponse, HttpRouter, HttpServer,
    HttpServerConfig, HttpServerHandle, HttpStatus,
};
use crate::sec_std::crypto::blake3_hash;
use crate::web::frontend::{build_frontend, FrontendBuildOptions};
use crate::web::routes::RouteTable;

const HMR_CLIENT_SCRIPT: &str = r#"<script>(function(){let g=0;async function poll(){try{const r=await fetch('/__noesis_hmr');const d=await r.json();if(g&&d.generation>g){location.reload();return;}g=d.generation;}catch(_){}setTimeout(poll,250);}poll();})();</script>"#;

#[derive(Debug, Clone)]
struct StaticAsset {
    raw: Vec<u8>,
    gzip: Option<Vec<u8>>,
    content_type: &'static str,
    etag: String,
    immutable: bool,
}

#[derive(Default)]
struct AssetStore {
    files: HashMap<String, StaticAsset>,
}

impl AssetStore {
    fn load_dir(dist_dir: &Path, inject_hmr: bool) -> io::Result<Self> {
        let mut files = HashMap::new();
        if dist_dir.is_dir() {
            collect_static_assets(dist_dir, dist_dir, inject_hmr, &mut files)?;
        }
        Ok(Self { files })
    }

    fn serve(&self, req: &HttpRequestView<'_>) -> Option<HttpResponse> {
        if !matches!(req.method(), HttpMethod::Get | HttpMethod::Head) {
            return None;
        }
        let req_path = req.path();
        let lookup = if req_path == "/" {
            "/index.html"
        } else {
            req_path
        };

        let asset = self.files.get(lookup).or_else(|| {
            // SPA fallback for extension-less routes (excluding /api/* and /__noesis_*)
            if !req_path.starts_with("/api/")
                && !req_path.starts_with("/__noesis_")
                && !req_path.rsplit('/').next().unwrap_or("").contains('.')
            {
                self.files.get("/index.html")
            } else {
                None
            }
        })?;

        if let Some(inm) = req.header("if-none-match") {
            if inm.trim() == asset.etag {
                return Some(
                    HttpResponse::new(HttpStatus::NOT_MODIFIED)
                        .with_header("ETag", asset.etag.clone()),
                );
            }
        }

        let cache_ctl = if asset.immutable {
            "public, max-age=31536000, immutable"
        } else {
            "no-cache"
        };

        let wants_gzip = req
            .header("accept-encoding")
            .map(|v| v.to_ascii_lowercase().contains("gzip"))
            .unwrap_or(false);

        if wants_gzip {
            if let Some(gz) = &asset.gzip {
                return Some(
                    HttpResponse::new(HttpStatus::OK)
                        .with_header("Content-Type", asset.content_type)
                        .with_header("Content-Encoding", "gzip")
                        .with_header("Vary", "Accept-Encoding")
                        .with_header("Cache-Control", cache_ctl)
                        .with_header("ETag", asset.etag.clone())
                        .with_body(gz.clone()),
                );
            }
        }

        Some(
            HttpResponse::new(HttpStatus::OK)
                .with_header("Content-Type", asset.content_type)
                .with_header("Cache-Control", cache_ctl)
                .with_header("ETag", asset.etag.clone())
                .with_body(asset.raw.clone()),
        )
    }
}

fn collect_static_assets(
    root: &Path,
    dir: &Path,
    inject_hmr: bool,
    out: &mut HashMap<String, StaticAsset>,
) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_static_assets(root, &path, inject_hmr, out)?;
            continue;
        }
        if path.extension().and_then(|s| s.to_str()) == Some("gz") {
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let url_path = format!("/{rel}");
        let mut raw = fs::read(&path)?;
        if inject_hmr && url_path == "/index.html" {
            let html = String::from_utf8_lossy(&raw);
            let injected = if let Some(idx) = html.to_ascii_lowercase().rfind("</body>") {
                format!("{}{HMR_CLIENT_SCRIPT}{}", &html[..idx], &html[idx..])
            } else {
                format!("{html}{HMR_CLIENT_SCRIPT}")
            };
            raw = injected.into_bytes();
        }
        let gz_path = PathBuf::from(format!("{}.gz", path.display()));
        let gzip = if !inject_hmr && gz_path.is_file() {
            fs::read(&gz_path).ok()
        } else {
            None
        };
        let h = blake3_hash(&raw);
        let etag = format!("\"{:02x}{:02x}{:02x}{:02x}\"", h[0], h[1], h[2], h[3]);
        let immutable = url_path.starts_with("/assets/");
        out.insert(
            url_path,
            StaticAsset {
                raw,
                gzip,
                content_type: mime_for_path(&path),
                etag,
                immutable,
            },
        );
    }
    Ok(())
}

fn mime_for_path(path: &Path) -> &'static str {
    match path.extension().and_then(|s| s.to_str()).unwrap_or("") {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "wasm" => "application/wasm",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Point-in-time snapshot of [`WebMetrics`] atomic counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WebMetricsSnapshot {
    pub total_requests: u64,
    pub kv_ops: u64,
    pub rate_limited: u64,
}

/// Lock-free atomic request metrics tracked by [`WebServer`] and exposed at `GET /__noesis_metrics`.
#[derive(Debug, Default)]
pub struct WebMetrics {
    pub total_requests: AtomicU64,
    pub kv_ops: AtomicU64,
    pub rate_limited: AtomicU64,
}

impl WebMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self) -> WebMetricsSnapshot {
        WebMetricsSnapshot {
            total_requests: self.total_requests.load(Ordering::Relaxed),
            kv_ops: self.kv_ops.load(Ordering::Relaxed),
            rate_limited: self.rate_limited.load(Ordering::Relaxed),
        }
    }

    pub fn to_json(&self) -> String {
        let s = self.snapshot();
        format!(
            "{{\"total_requests\":{},\"kv_ops\":{},\"rate_limited\":{}}}",
            s.total_requests, s.kv_ops, s.rate_limited
        )
    }
}

/// Production HTTP middleware configuration (CORS, token-bucket rate limiter, request metrics).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebMiddlewareConfig {
    /// When `Some(origin)` (e.g. `"*"`), responds to `OPTIONS` preflight with `204 No Content`
    /// + CORS headers and attaches `Access-Control-Allow-Origin` to all HTTP responses.
    pub cors_allow_origin: Option<String>,
    /// Optional token-bucket refill rate in requests per second.
    pub rate_limit_rps: Option<u32>,
    /// Optional token-bucket burst capacity (defaults to `max(1, rate_limit_rps)`).
    pub rate_limit_burst: Option<u32>,
    /// Enables atomic request metrics and `GET /__noesis_metrics`.
    pub enable_request_metrics: bool,
}

impl Default for WebMiddlewareConfig {
    fn default() -> Self {
        Self {
            cors_allow_origin: None,
            rate_limit_rps: None,
            rate_limit_burst: None,
            enable_request_metrics: true,
        }
    }
}

/// Configuration options for [`WebServer::from_project_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebServerOptions {
    /// Directory storing persistent `NoesisKv` WAL (`<data_dir>/store.nkv`).
    /// When `None`, defaults to `<project_dir>/data`.
    pub data_dir: Option<PathBuf>,
    /// When `Some(origin)` (e.g. `"*"`), enables CORS preflight & response headers.
    pub cors_allow_origin: Option<String>,
    /// Optional token-bucket refill rate in requests per second.
    pub rate_limit_rps: Option<u32>,
    /// Optional token-bucket burst capacity (defaults to `max(1, rate_limit_rps)`).
    pub rate_limit_burst: Option<u32>,
    /// Enables atomic request metrics and `GET /__noesis_metrics` (default: `true`).
    pub enable_request_metrics: bool,
}

impl Default for WebServerOptions {
    fn default() -> Self {
        Self {
            data_dir: None,
            cors_allow_origin: None,
            rate_limit_rps: None,
            rate_limit_burst: None,
            enable_request_metrics: true,
        }
    }
}

impl WebServerOptions {
    pub fn with_data_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.data_dir = Some(dir.into());
        self
    }

    pub fn with_cors(mut self, origin: impl Into<String>) -> Self {
        self.cors_allow_origin = Some(origin.into());
        self
    }

    pub fn with_rate_limit(mut self, rps: u32) -> Self {
        self.rate_limit_rps = Some(rps);
        self
    }

    pub fn with_rate_limit_burst(mut self, rps: u32, burst: u32) -> Self {
        self.rate_limit_rps = Some(rps);
        self.rate_limit_burst = Some(burst);
        self
    }

    pub fn with_metrics(mut self, enabled: bool) -> Self {
        self.enable_request_metrics = enabled;
        self
    }

    pub fn middleware(&self) -> WebMiddlewareConfig {
        WebMiddlewareConfig {
            cors_allow_origin: self.cors_allow_origin.clone(),
            rate_limit_rps: self.rate_limit_rps,
            rate_limit_burst: self.rate_limit_burst,
            enable_request_metrics: self.enable_request_metrics,
        }
    }
}

impl From<WebMiddlewareConfig> for WebServerOptions {
    fn from(mw: WebMiddlewareConfig) -> Self {
        Self {
            data_dir: None,
            cors_allow_origin: mw.cors_allow_origin,
            rate_limit_rps: mw.rate_limit_rps,
            rate_limit_burst: mw.rate_limit_burst,
            enable_request_metrics: mw.enable_request_metrics,
        }
    }
}

struct TokenBucketState {
    tokens: f64,
    last_refill: Instant,
}

struct TokenBucket {
    rate_per_sec: f64,
    capacity: f64,
    state: Mutex<TokenBucketState>,
}

impl TokenBucket {
    fn new(rps: u32, burst: Option<u32>) -> Self {
        let rate_per_sec = f64::from(rps.max(1));
        let capacity = f64::from(burst.unwrap_or(rps).max(1));
        Self {
            rate_per_sec,
            capacity,
            state: Mutex::new(TokenBucketState {
                tokens: capacity,
                last_refill: Instant::now(),
            }),
        }
    }

    fn try_acquire(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let elapsed = now.saturating_duration_since(st.last_refill).as_secs_f64();
        if elapsed > 0.0 {
            st.tokens = (st.tokens + elapsed * self.rate_per_sec).min(self.capacity);
            st.last_refill = now;
        }
        if st.tokens >= 1.0 {
            st.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

fn dispatch_kv_route(
    req: &HttpRequestView<'_>,
    kv: &Arc<Mutex<NoesisKv>>,
    metrics: &Arc<WebMetrics>,
    enable_metrics: bool,
) -> Option<HttpResponse> {
    let path = req.path();
    if path == "/api/kv" || path == "/api/kv/" {
        if !matches!(req.method(), HttpMethod::Get | HttpMethod::Head) {
            return Some(HttpResponse::error(
                HttpStatus::METHOD_NOT_ALLOWED,
                "method not allowed",
            ));
        }
        let prefix = match req.query_param("prefix") {
            Some(raw) => match percent_decode(raw, true) {
                Ok(decoded) => Some(decoded),
                Err(e) => return Some(HttpResponse::bad_request(&e.to_string())),
            },
            None => None,
        };
        let entries = {
            let guard = kv.lock().unwrap_or_else(|e| e.into_inner());
            match prefix.as_deref() {
                Some(p) if !p.is_empty() => guard.scan_prefix(p.as_bytes()),
                _ => guard.list_all(),
            }
        };
        if enable_metrics {
            metrics.kv_ops.fetch_add(1, Ordering::Relaxed);
        }
        let mut keys_json = String::with_capacity(entries.len() * 16 + 2);
        keys_json.push('[');
        for (idx, (k, _)) in entries.iter().enumerate() {
            if idx > 0 {
                keys_json.push(',');
            }
            let key_str = String::from_utf8_lossy(k);
            keys_json.push_str(&JsonValue::from(key_str.as_ref()).to_json_string());
        }
        keys_json.push(']');
        let body = format!("{{\"count\":{},\"keys\":{keys_json}}}", entries.len());
        return Some(HttpResponse::json_raw(HttpStatus::OK, body));
    }

    let raw_key = path.strip_prefix("/api/kv/")?;
    if raw_key.is_empty() {
        return Some(HttpResponse::bad_request("KV key must not be empty"));
    }
    let key = match percent_decode(raw_key, false) {
        Ok(k) => k,
        Err(e) => return Some(HttpResponse::bad_request(&e.to_string())),
    };

    match req.method() {
        HttpMethod::Put => {
            let val = req.body();
            let res = {
                let mut guard = kv.lock().unwrap_or_else(|e| e.into_inner());
                guard.put(key.as_bytes(), val)
            };
            if enable_metrics {
                metrics.kv_ops.fetch_add(1, Ordering::Relaxed);
            }
            match res {
                Ok(()) => {
                    let key_json = JsonValue::from(key.as_str()).to_json_string();
                    let body =
                        format!("{{\"ok\":true,\"key\":{key_json},\"bytes\":{}}}", val.len());
                    Some(HttpResponse::json_raw(HttpStatus::OK, body))
                }
                Err(e) => Some(HttpResponse::error(
                    HttpStatus::INTERNAL_SERVER_ERROR,
                    &format!("kv put failed: {e}"),
                )),
            }
        }
        HttpMethod::Get | HttpMethod::Head => {
            let val = {
                let guard = kv.lock().unwrap_or_else(|e| e.into_inner());
                guard.get(key.as_bytes()).map(|v| v.to_vec())
            };
            if enable_metrics {
                metrics.kv_ops.fetch_add(1, Ordering::Relaxed);
            }
            match val {
                Some(bytes) => Some(
                    HttpResponse::new(HttpStatus::OK)
                        .with_header("Content-Type", "application/octet-stream")
                        .with_body(bytes),
                ),
                None => Some(HttpResponse::not_found(path)),
            }
        }
        HttpMethod::Delete => {
            let res = {
                let mut guard = kv.lock().unwrap_or_else(|e| e.into_inner());
                guard.delete(key.as_bytes())
            };
            if enable_metrics {
                metrics.kv_ops.fetch_add(1, Ordering::Relaxed);
            }
            match res {
                Ok(deleted) => Some(HttpResponse::json_raw(
                    HttpStatus::OK,
                    format!("{{\"ok\":true,\"deleted\":{deleted}}}"),
                )),
                Err(e) => Some(HttpResponse::error(
                    HttpStatus::INTERNAL_SERVER_ERROR,
                    &format!("kv delete failed: {e}"),
                )),
            }
        }
        _ => Some(HttpResponse::error(
            HttpStatus::METHOD_NOT_ALLOWED,
            "method not allowed",
        )),
    }
}

/// Production full-stack Noesis Web server (in-memory static assets + compiled `!N3` routes
/// + persistent `NoesisKv` CRUD API + CORS/rate-limit/metrics middleware).
pub struct WebServer {
    inner: HttpServer,
    kv: Arc<Mutex<NoesisKv>>,
    kv_path: PathBuf,
    metrics: Arc<WebMetrics>,
    pub routes_loaded: usize,
    pub assets_loaded: usize,
}

impl WebServer {
    /// Loads prebuilt static assets from `dist_dir`, compiles `!N3` routes from
    /// `<project_dir>/routes`, opens persistent `NoesisKv` at `<project_dir>/data/store.nkv`,
    /// and binds an HTTP/1.1 server on `addr`.
    pub fn from_project(
        project_dir: &Path,
        dist_dir: &Path,
        addr: SocketAddrV4,
    ) -> Result<Self, String> {
        Self::from_project_with_options(project_dir, dist_dir, addr, WebServerOptions::default())
    }

    /// Like [`Self::from_project`], with configurable persistent KV directory, CORS,
    /// token-bucket rate limiting, and request metrics via [`WebServerOptions`].
    pub fn from_project_with_options(
        project_dir: &Path,
        dist_dir: &Path,
        addr: SocketAddrV4,
        opts: WebServerOptions,
    ) -> Result<Self, String> {
        let routes = Arc::new(
            RouteTable::compile_dir(&project_dir.join("routes"), None)
                .map_err(|e| e.to_string())?,
        );
        let assets =
            Arc::new(AssetStore::load_dir(dist_dir, false).map_err(|e| {
                format!("failed to load assets from `{}`: {e}", dist_dir.display())
            })?);
        let kv_dir = opts.data_dir.unwrap_or_else(|| project_dir.join("data"));
        let kv_path = kv_dir.join("store.nkv");
        let kv = Arc::new(Mutex::new(
            NoesisKv::open(&kv_path, KvOptions::durable())
                .map_err(|e| format!("failed to open NoesisKv at `{}`: {e}", kv_path.display()))?,
        ));
        let metrics = Arc::new(WebMetrics::new());
        let rate_limiter = opts
            .rate_limit_rps
            .map(|rps| Arc::new(TokenBucket::new(rps, opts.rate_limit_burst)));
        let cors_origin = opts.cors_allow_origin;
        let enable_metrics = opts.enable_request_metrics;

        let routes_loaded = routes.len();
        let assets_loaded = assets.files.len();

        let routes_clone = Arc::clone(&routes);
        let assets_clone = Arc::clone(&assets);
        let kv_clone = Arc::clone(&kv);
        let metrics_clone = Arc::clone(&metrics);
        let router = HttpRouter::new().fallback(move |req| {
            let apply_cors = |mut resp: HttpResponse| -> HttpResponse {
                if let Some(ref origin) = cors_origin {
                    let has_acao = resp
                        .headers
                        .iter()
                        .any(|(k, _)| k.eq_ignore_ascii_case("access-control-allow-origin"));
                    if !has_acao {
                        resp = resp.with_header("Access-Control-Allow-Origin", origin.clone());
                    }
                }
                resp
            };

            if enable_metrics {
                metrics_clone.total_requests.fetch_add(1, Ordering::Relaxed);
            }

            if req.method() == HttpMethod::Options {
                if let Some(ref origin) = cors_origin {
                    return HttpResponse::new(HttpStatus::NO_CONTENT)
                        .with_header("Access-Control-Allow-Origin", origin.clone())
                        .with_header(
                            "Access-Control-Allow-Methods",
                            "GET, POST, PUT, DELETE, OPTIONS",
                        )
                        .with_header(
                            "Access-Control-Allow-Headers",
                            "Content-Type, Authorization",
                        );
                }
            }

            if enable_metrics && req.path() == "/__noesis_metrics" {
                return match req.method() {
                    HttpMethod::Get | HttpMethod::Head => apply_cors(
                        HttpResponse::json_raw(HttpStatus::OK, metrics_clone.to_json())
                            .with_header("Cache-Control", "no-store"),
                    ),
                    _ => apply_cors(HttpResponse::error(
                        HttpStatus::METHOD_NOT_ALLOWED,
                        "method not allowed",
                    )),
                };
            }

            if let Some(ref limiter) = rate_limiter {
                if !limiter.try_acquire() {
                    if enable_metrics {
                        metrics_clone.rate_limited.fetch_add(1, Ordering::Relaxed);
                    }
                    return apply_cors(
                        HttpResponse::json_raw(
                            HttpStatus::TOO_MANY_REQUESTS,
                            r#"{"error":"rate_limit_exceeded"}"#,
                        )
                        .with_header("Retry-After", "1"),
                    );
                }
            }

            if let Some(resp) = routes_clone.dispatch(req) {
                return apply_cors(resp);
            }
            if let Some(resp) = dispatch_kv_route(req, &kv_clone, &metrics_clone, enable_metrics) {
                return apply_cors(resp);
            }
            if let Some(resp) = assets_clone.serve(req) {
                return apply_cors(resp);
            }
            apply_cors(HttpResponse::not_found(req.path()))
        });

        let inner = HttpServer::bind_addr(addr, router, HttpServerConfig::default())
            .map_err(|e| format!("failed to bind `{addr}`: {e}"))?;
        Ok(Self {
            inner,
            kv,
            kv_path,
            metrics,
            routes_loaded,
            assets_loaded,
        })
    }

    pub fn port(&self) -> u16 {
        self.inner.port()
    }

    pub fn local_addr(&self) -> SocketAddrV4 {
        self.inner.local_addr()
    }

    /// Returns a shared handle to the server's atomic request metrics.
    pub fn metrics(&self) -> Arc<WebMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Returns a shared handle to the server's embedded persistent [`NoesisKv`] store.
    pub fn kv(&self) -> Arc<Mutex<NoesisKv>> {
        Arc::clone(&self.kv)
    }

    /// Path to the persistent `NoesisKv` WAL file (`store.nkv`).
    pub fn kv_path(&self) -> &Path {
        &self.kv_path
    }

    pub fn start(self) -> io::Result<HttpServerHandle> {
        self.inner.start()
    }
}

struct LiveDevState {
    routes: RouteTable,
    assets: AssetStore,
    generation: u64,
    content_hash: String,
    last_rebuild_us: u64,
    last_error: Option<String>,
}

/// Live development server (`noesis web dev`) with automatic incremental rebuild of
/// frontend TS/TSX/CSS + hot reloading of `!N3` native backend routes.
pub struct WebDevServer {
    port: u16,
    local_addr: SocketAddrV4,
    http_handle: Option<HttpServerHandle>,
    stop_flag: Arc<AtomicBool>,
    watcher_thread: Option<JoinHandle<()>>,
    temp_dist: PathBuf,
}

impl WebDevServer {
    /// Starts a live hot-reloading dev server for `project_dir` bound to `addr`.
    pub fn start(project_dir: &Path, addr: SocketAddrV4) -> Result<Self, String> {
        let project_dir = project_dir.to_path_buf();
        let temp_dist = std::env::temp_dir().join(format!(
            "noesis_web_dev_dist_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));

        let initial = rebuild_live_state(&project_dir, &temp_dist, 1)?;
        let state = Arc::new(RwLock::new(initial));

        let state_for_hmr = Arc::clone(&state);
        let state_for_req = Arc::clone(&state);
        let router = HttpRouter::new()
            .get("/__noesis_hmr", move |_| {
                let guard = state_for_hmr.read().expect("dev state lock");
                let err_json = match &guard.last_error {
                    Some(e) => format!("\"{}\"", e.replace('"', "\\\"")),
                    None => "null".to_string(),
                };
                let body = format!(
                    "{{\"generation\":{},\"hash\":\"{}\",\"rebuild_us\":{},\"error\":{err_json}}}",
                    guard.generation, guard.content_hash, guard.last_rebuild_us
                );
                HttpResponse::json_raw(HttpStatus::OK, body)
                    .with_header("Cache-Control", "no-store")
            })
            .fallback(move |req| {
                let guard = state_for_req.read().expect("dev state lock");
                if let Some(resp) = guard.routes.dispatch(req) {
                    return resp;
                }
                if let Some(resp) = guard.assets.serve(req) {
                    return resp;
                }
                HttpResponse::not_found(req.path())
            });

        let server = HttpServer::bind_addr(addr, router, HttpServerConfig::default())
            .map_err(|e| format!("failed to bind dev server `{addr}`: {e}"))?;
        let port = server.port();
        let local_addr = server.local_addr();
        let http_handle = server
            .start()
            .map_err(|e| format!("failed to start dev server: {e}"))?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_watch = Arc::clone(&stop_flag);
        let watch_state = Arc::clone(&state);
        let watch_dir = project_dir.clone();
        let watch_dist = temp_dist.clone();

        let watcher_thread = thread::spawn(move || {
            let mut last_sig = compute_dir_fingerprint(&watch_dir);
            while !stop_watch.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(35));
                if stop_watch.load(Ordering::Relaxed) {
                    break;
                }
                let sig = compute_dir_fingerprint(&watch_dir);
                if sig != last_sig {
                    last_sig = sig;
                    let next_gen = watch_state.read().map(|g| g.generation + 1).unwrap_or(2);
                    match rebuild_live_state(&watch_dir, &watch_dist, next_gen) {
                        Ok(new_state) => {
                            if let Ok(mut w) = watch_state.write() {
                                *w = new_state;
                            }
                        }
                        Err(err_msg) => {
                            if let Ok(mut w) = watch_state.write() {
                                w.generation = next_gen;
                                w.last_error = Some(err_msg);
                            }
                        }
                    }
                }
            }
        });

        Ok(Self {
            port,
            local_addr,
            http_handle: Some(http_handle),
            stop_flag,
            watcher_thread: Some(watcher_thread),
            temp_dist,
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn local_addr(&self) -> SocketAddrV4 {
        self.local_addr
    }

    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(t) = self.watcher_thread.take() {
            let _ = t.join();
        }
        if let Some(mut h) = self.http_handle.take() {
            h.shutdown();
        }
        let _ = fs::remove_dir_all(&self.temp_dist);
    }
}

impl Drop for WebDevServer {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

fn rebuild_live_state(
    project_dir: &Path,
    dist_dir: &Path,
    generation: u64,
) -> Result<LiveDevState, String> {
    let t0 = Instant::now();
    let web_dir = project_dir.join("web");
    let mut content_hash = String::from("00000000");
    if web_dir.is_dir() && web_dir.join("index.html").is_file() {
        let rep = build_frontend(&FrontendBuildOptions {
            root_dir: web_dir,
            out_dir: dist_dir.to_path_buf(),
            minify: false,
            gzip: false,
        })
        .map_err(|e| e.to_string())?;
        content_hash = rep.content_hash_hex;
    }
    let routes =
        RouteTable::compile_dir(&project_dir.join("routes"), None).map_err(|e| e.to_string())?;
    let assets = AssetStore::load_dir(dist_dir, true)
        .map_err(|e| format!("failed to load dev assets: {e}"))?;
    Ok(LiveDevState {
        routes,
        assets,
        generation,
        content_hash,
        last_rebuild_us: t0.elapsed().as_micros() as u64,
        last_error: None,
    })
}

fn compute_dir_fingerprint(project_dir: &Path) -> [u8; 32] {
    let mut acc = Vec::new();
    for sub in ["web", "routes"] {
        let dir = project_dir.join(sub);
        if dir.is_dir() {
            hash_tree_meta(&dir, &mut acc);
        }
    }
    blake3_hash(&acc)
}

fn hash_tree_meta(dir: &Path, acc: &mut Vec<u8>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            hash_tree_meta(&p, acc);
        } else {
            acc.extend_from_slice(p.to_string_lossy().as_bytes());
            if let Ok(bytes) = fs::read(&p) {
                let h = blake3_hash(&bytes);
                acc.extend_from_slice(&h);
            }
        }
    }
}
