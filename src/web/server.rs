//! Full-Stack Production `WebServer` & Live Hot-Reloading `WebDevServer` (`noesis::web::server`).
//!
//! Serves compiled `!N3` native routes alongside in-memory fingerprinted & gzip-precompressed
//! static assets over Noesis's zero-copy `CompletionRing` [`HttpServer`].

use std::collections::HashMap;
use std::fs;
use std::io;
use std::net::SocketAddrV4;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, UNIX_EPOCH};

use crate::net_std::http::{
    HttpMethod, HttpRequestView, HttpResponse, HttpRouter, HttpServer, HttpServerConfig,
    HttpServerHandle, HttpStatus,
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

/// Production full-stack Noesis Web server (in-memory static assets + compiled `!N3` routes).
pub struct WebServer {
    inner: HttpServer,
    pub routes_loaded: usize,
    pub assets_loaded: usize,
}

impl WebServer {
    /// Loads prebuilt static assets from `dist_dir` and compiles `!N3` routes from
    /// `<project_dir>/routes`, binding an HTTP/1.1 server on `addr`.
    pub fn from_project(
        project_dir: &Path,
        dist_dir: &Path,
        addr: SocketAddrV4,
    ) -> Result<Self, String> {
        let routes = Arc::new(
            RouteTable::compile_dir(&project_dir.join("routes"), None)
                .map_err(|e| e.to_string())?,
        );
        let assets =
            Arc::new(AssetStore::load_dir(dist_dir, false).map_err(|e| {
                format!("failed to load assets from `{}`: {e}", dist_dir.display())
            })?);
        let routes_loaded = routes.len();
        let assets_loaded = assets.files.len();

        let routes_clone = Arc::clone(&routes);
        let assets_clone = Arc::clone(&assets);
        let router = HttpRouter::new().fallback(move |req| {
            if let Some(resp) = routes_clone.dispatch(req) {
                return resp;
            }
            if let Some(resp) = assets_clone.serve(req) {
                return resp;
            }
            HttpResponse::not_found(req.path())
        });

        let inner = HttpServer::bind_addr(addr, router, HttpServerConfig::default())
            .map_err(|e| format!("failed to bind `{addr}`: {e}"))?;
        Ok(Self {
            inner,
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
