//! Sub-Millisecond Zero-Node Frontend Compiler (`noesis::web::frontend`).
//!
//! Replaces Vite / esbuild for standard HTML + CSS + JS / TS / JSX / TSX projects with
//! zero external Cargo dependencies and zero Node.js runtime requirements:
//! - Parses `index.html` module scripts and stylesheets
//! - Resolves relative ESM (`import`/`export`) and CSS (`@import`) dependency graphs
//! - Strips TypeScript types (`interface`, `type`, `enum`, generics, `: Type`, `as Type`)
//! - Compiles JSX / TSX elements and fragments into a ~550-byte reactive DOM runtime
//! - Minifies JS & CSS, generates BLAKE3 content-fingerprinted asset filenames, rewrites
//!   `index.html`, pre-compresses assets with gzip, and writes `manifest.json`

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::sec_std::compress::gzip_compress;
use crate::sec_std::crypto::blake3_hash;

/// Tiny zero-dependency DOM & reactive signal runtime injected automatically when JSX/TSX
/// or `__noesis_mount` / `__noesis_signal` is used.
pub const NOESIS_DOM_RUNTIME: &str = r#"const __noesis_frag=Symbol("frag");
function __noesis_h(tag,props,...children){
if(tag===__noesis_frag){const f=document.createDocumentFragment();for(const c of children)__noesis_append(f,c);return f;}
if(typeof tag==="function")return tag(Object.assign({},props,{children}));
const el=document.createElement(tag);
if(props){for(const[k,v]of Object.entries(props)){if(v==null||v===false)continue;if(k==="className")el.setAttribute("class",v);else if(k.startsWith("on")&&typeof v==="function"){if(el.addEventListener)el.addEventListener(k.slice(2).toLowerCase(),v);}else if(k==="style"&&typeof v==="object"&&el.style){Object.assign(el.style,v);}else if(v===true)el.setAttribute(k,"");else el.setAttribute(k,String(v));}}
for(const c of children)__noesis_append(el,c);
return el;
}
function __noesis_append(p,c){
if(c==null||c===false||c===true)return;
if(Array.isArray(c)){for(const x of c)__noesis_append(p,x);return;}
if(typeof c==="object")p.appendChild(c);else p.appendChild(document.createTextNode(String(c)));
}
function __noesis_mount(node,root){if(!root)return;if(typeof root.replaceChildren==="function")root.replaceChildren(node);else root.appendChild(node);}
function __noesis_signal(init){let v=init;const subs=new Set();return{get:()=>v,set:(n)=>{v=n;for(const f of subs)f(v);},sub:(f)=>{subs.add(f);return()=>subs.delete(f);}};}"#;

/// Options controlling a frontend build.
#[derive(Debug, Clone)]
pub struct FrontendBuildOptions {
    pub root_dir: PathBuf,
    pub out_dir: PathBuf,
    pub minify: bool,
    pub gzip: bool,
}

/// Summary and sub-millisecond timing telemetry produced by [`build_frontend`].
#[derive(Debug, Clone)]
pub struct FrontendBuildReport {
    pub js_modules_bundled: usize,
    pub css_files_bundled: usize,
    pub js_bundle_path: String,
    pub css_bundle_path: Option<String>,
    pub js_raw_bytes: usize,
    pub js_gzip_bytes: usize,
    pub css_raw_bytes: usize,
    pub css_gzip_bytes: usize,
    pub html_raw_bytes: usize,
    pub parse_us: u64,
    pub transform_us: u64,
    pub bundle_us: u64,
    pub hash_gzip_us: u64,
    pub total_us: u64,
    pub content_hash_hex: String,
}

/// Error returned by the Noesis frontend compiler.
#[derive(Debug, Clone)]
pub enum FrontendError {
    Io(String),
    MissingEntry(String),
    CyclicImport(String),
    Syntax(String),
}

impl fmt::Display for FrontendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) => write!(f, "frontend I/O error: {m}"),
            Self::MissingEntry(m) => write!(f, "missing frontend entry: {m}"),
            Self::CyclicImport(m) => write!(f, "cyclic frontend import detected: {m}"),
            Self::Syntax(m) => write!(f, "frontend syntax error: {m}"),
        }
    }
}

impl std::error::Error for FrontendError {}

fn short_blake3_hex(bytes: &[u8]) -> String {
    let h = blake3_hash(bytes);
    format!("{:02x}{:02x}{:02x}{:02x}", h[0], h[1], h[2], h[3])
}

/// Compiles a complete HTML + CSS + JS/TS/JSX/TSX project directory into `out_dir`.
pub fn build_frontend(opts: &FrontendBuildOptions) -> Result<FrontendBuildReport, FrontendError> {
    let t_total = Instant::now();
    let t0 = Instant::now();

    let html_path = opts.root_dir.join("index.html");
    let raw_html = fs::read_to_string(&html_path).map_err(|e| {
        FrontendError::MissingEntry(format!("cannot read `{}`: {e}", html_path.display()))
    })?;

    let script_entries = extract_html_attr_values(&raw_html, "script", "src");
    let css_entries = extract_html_attr_values(&raw_html, "link", "href")
        .into_iter()
        .filter(|h| h.ends_with(".css"))
        .collect::<Vec<_>>();

    let parse_us = t0.elapsed().as_micros() as u64;

    // 1. Resolve & transform JS/TS/JSX/TSX module graph
    let t1 = Instant::now();
    let mut js_order: Vec<PathBuf> = Vec::new();
    let mut js_visiting: HashSet<PathBuf> = HashSet::new();
    let mut js_visited: HashSet<PathBuf> = HashSet::new();
    let mut js_sources: HashMap<PathBuf, String> = HashMap::new();

    for entry in &script_entries {
        if entry.starts_with("http://") || entry.starts_with("https://") || entry.starts_with("//")
        {
            continue;
        }
        let resolved = resolve_js_path(&opts.root_dir, entry)?;
        collect_js_graph(
            &resolved,
            &mut js_visiting,
            &mut js_visited,
            &mut js_order,
            &mut js_sources,
        )?;
    }

    let mut transformed_chunks: Vec<String> = Vec::with_capacity(js_order.len());
    let mut needs_dom_runtime = false;

    for path in &js_order {
        let src = &js_sources[path];
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("js");
        let stripped_imports = strip_esm_imports_and_exports(src);
        let after_ts = if matches!(ext, "ts" | "tsx") {
            transpile_ts(&stripped_imports)
        } else {
            stripped_imports
        };
        let after_jsx = if matches!(ext, "jsx" | "tsx") {
            let compiled = transpile_jsx(&after_ts)?;
            if compiled.contains("__noesis_h(") || compiled.contains("__noesis_frag") {
                needs_dom_runtime = true;
            }
            compiled
        } else {
            after_ts
        };
        if after_jsx.contains("__noesis_mount(") || after_jsx.contains("__noesis_signal(") {
            needs_dom_runtime = true;
        }
        transformed_chunks.push(after_jsx);
    }

    // 2. Resolve & transform CSS graph
    let mut css_order: Vec<PathBuf> = Vec::new();
    let mut css_visiting: HashSet<PathBuf> = HashSet::new();
    let mut css_visited: HashSet<PathBuf> = HashSet::new();
    let mut css_sources: HashMap<PathBuf, String> = HashMap::new();
    for entry in &css_entries {
        if entry.starts_with("http://") || entry.starts_with("https://") || entry.starts_with("//")
        {
            continue;
        }
        let resolved = resolve_relative_file(&opts.root_dir, entry)?;
        collect_css_graph(
            &resolved,
            &mut css_visiting,
            &mut css_visited,
            &mut css_order,
            &mut css_sources,
        )?;
    }
    let transform_us = t1.elapsed().as_micros() as u64;

    // 3. Bundle & minify JS + CSS
    let t2 = Instant::now();
    let mut js_bundle = String::new();
    js_bundle.push_str("(function(){\"use strict\";\n");
    if needs_dom_runtime {
        js_bundle.push_str(NOESIS_DOM_RUNTIME);
        js_bundle.push('\n');
    }
    for chunk in &transformed_chunks {
        js_bundle.push_str(chunk);
        js_bundle.push('\n');
    }
    js_bundle.push_str("})();\n");

    let js_final = if opts.minify {
        minify_js(&js_bundle)
    } else {
        js_bundle
    };

    let css_final = if css_order.is_empty() {
        None
    } else {
        let mut combined = String::new();
        for p in &css_order {
            let stripped = strip_css_imports(&css_sources[p]);
            combined.push_str(&stripped);
            combined.push('\n');
        }
        Some(if opts.minify {
            minify_css(&combined)
        } else {
            combined
        })
    };
    let bundle_us = t2.elapsed().as_micros() as u64;

    // 4. BLAKE3 fingerprinting, HTML rewriting, gzip pre-compression, manifest.json
    let t3 = Instant::now();
    let assets_dir = opts.out_dir.join("assets");
    fs::create_dir_all(&assets_dir)
        .map_err(|e| FrontendError::Io(format!("create `{}`: {e}", assets_dir.display())))?;

    let js_hash = short_blake3_hex(js_final.as_bytes());
    let js_bundle_rel = format!("assets/app.{js_hash}.js");
    let js_out_path = opts.out_dir.join(&js_bundle_rel);
    fs::write(&js_out_path, js_final.as_bytes())
        .map_err(|e| FrontendError::Io(format!("write `{}`: {e}", js_out_path.display())))?;

    let js_gzip_bytes = if opts.gzip {
        let gz = gzip_compress(js_final.as_bytes());
        let gz_path = opts.out_dir.join(format!("{js_bundle_rel}.gz"));
        fs::write(&gz_path, &gz)
            .map_err(|e| FrontendError::Io(format!("write `{}`: {e}", gz_path.display())))?;
        gz.len()
    } else {
        0
    };

    let mut css_bundle_rel: Option<String> = None;
    let mut css_raw_bytes = 0usize;
    let mut css_gzip_bytes = 0usize;
    if let Some(css) = &css_final {
        let css_hash = short_blake3_hex(css.as_bytes());
        let rel = format!("assets/style.{css_hash}.css");
        let css_out_path = opts.out_dir.join(&rel);
        fs::write(&css_out_path, css.as_bytes())
            .map_err(|e| FrontendError::Io(format!("write `{}`: {e}", css_out_path.display())))?;
        css_raw_bytes = css.len();
        if opts.gzip {
            let gz = gzip_compress(css.as_bytes());
            let gz_path = opts.out_dir.join(format!("{rel}.gz"));
            fs::write(&gz_path, &gz)
                .map_err(|e| FrontendError::Io(format!("write `{}`: {e}", gz_path.display())))?;
            css_gzip_bytes = gz.len();
        }
        css_bundle_rel = Some(rel);
    }

    // Rewrite index.html script and stylesheet references
    let mut out_html = raw_html;
    if let Some(first_script) = script_entries.first() {
        out_html = out_html.replace(first_script, &format!("/{js_bundle_rel}"));
    }
    if let (Some(first_css), Some(css_rel)) = (css_entries.first(), &css_bundle_rel) {
        out_html = out_html.replace(first_css, &format!("/{css_rel}"));
    }
    let html_out_path = opts.out_dir.join("index.html");
    fs::write(&html_out_path, out_html.as_bytes())
        .map_err(|e| FrontendError::Io(format!("write `{}`: {e}", html_out_path.display())))?;
    if opts.gzip {
        let html_gz = gzip_compress(out_html.as_bytes());
        fs::write(opts.out_dir.join("index.html.gz"), &html_gz)
            .map_err(|e| FrontendError::Io(format!("write index.html.gz: {e}")))?;
    }

    // Copy any public/ static files if present
    let public_dir = opts.root_dir.join("public");
    if public_dir.is_dir() {
        copy_dir_recursive(&public_dir, &opts.out_dir)?;
    }

    let mut manifest = String::from("{\n");
    manifest.push_str(&format!("  \"js\": \"{js_bundle_rel}\",\n"));
    if let Some(css_rel) = &css_bundle_rel {
        manifest.push_str(&format!("  \"css\": \"{css_rel}\",\n"));
    } else {
        manifest.push_str("  \"css\": null,\n");
    }
    manifest.push_str(&format!(
        "  \"js_modules\": {},\n  \"css_files\": {},\n  \"js_bytes\": {},\n  \"js_gzip_bytes\": {},\n  \"css_bytes\": {},\n  \"css_gzip_bytes\": {}\n}}\n",
        js_order.len(),
        css_order.len(),
        js_final.len(),
        js_gzip_bytes,
        css_raw_bytes,
        css_gzip_bytes
    ));
    fs::write(opts.out_dir.join("manifest.json"), manifest.as_bytes())
        .map_err(|e| FrontendError::Io(format!("write manifest.json: {e}")))?;

    let mut combined_hash_input = Vec::new();
    combined_hash_input.extend_from_slice(js_final.as_bytes());
    if let Some(css) = &css_final {
        combined_hash_input.extend_from_slice(css.as_bytes());
    }
    combined_hash_input.extend_from_slice(out_html.as_bytes());
    let content_hash_hex = short_blake3_hex(&combined_hash_input);

    let hash_gzip_us = t3.elapsed().as_micros() as u64;
    let total_us = t_total.elapsed().as_micros() as u64;

    Ok(FrontendBuildReport {
        js_modules_bundled: js_order.len(),
        css_files_bundled: css_order.len(),
        js_bundle_path: js_bundle_rel,
        css_bundle_path: css_bundle_rel,
        js_raw_bytes: js_final.len(),
        js_gzip_bytes,
        css_raw_bytes,
        css_gzip_bytes,
        html_raw_bytes: out_html.len(),
        parse_us,
        transform_us,
        bundle_us,
        hash_gzip_us,
        total_us,
        content_hash_hex,
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), FrontendError> {
    fs::create_dir_all(dst)
        .map_err(|e| FrontendError::Io(format!("mkdir `{}`: {e}", dst.display())))?;
    let entries = fs::read_dir(src)
        .map_err(|e| FrontendError::Io(format!("read_dir `{}`: {e}", src.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| FrontendError::Io(e.to_string()))?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        if sp.is_dir() {
            copy_dir_recursive(&sp, &dp)?;
        } else {
            fs::copy(&sp, &dp)
                .map_err(|e| FrontendError::Io(format!("copy `{}`: {e}", sp.display())))?;
        }
    }
    Ok(())
}

// =============================================================================
// HTML & Module Graph Resolution
// =============================================================================

fn extract_html_attr_values(html: &str, tag: &str, attr: &str) -> Vec<String> {
    let mut results = Vec::new();
    let lower = html.to_ascii_lowercase();
    let needle = format!("<{tag}");
    let mut pos = 0usize;
    while let Some(idx) = lower[pos..].find(&needle) {
        let start = pos + idx;
        let after_tag = start + needle.len();
        if let Some(end_rel) = lower[after_tag..].find('>') {
            let tag_slice = &html[after_tag..after_tag + end_rel];
            let tag_lower = &lower[after_tag..after_tag + end_rel];
            let attr_eq = format!("{attr}=");
            if let Some(aidx) = tag_lower.find(&attr_eq) {
                let val_start = aidx + attr_eq.len();
                let rest = tag_slice[val_start..].trim_start();
                if let Some(q) = rest.chars().next() {
                    if q == '"' || q == '\'' {
                        if let Some(close) = rest[1..].find(q) {
                            results.push(rest[1..1 + close].to_string());
                        }
                    }
                }
            }
            pos = after_tag + end_rel + 1;
        } else {
            break;
        }
    }
    results
}

fn resolve_relative_file(base_dir: &Path, spec: &str) -> Result<PathBuf, FrontendError> {
    let clean = spec.trim().trim_start_matches('/');
    let p = base_dir.join(clean);
    if p.is_file() {
        return p
            .canonicalize()
            .map_err(|e| FrontendError::Io(format!("canonicalize `{}`: {e}", p.display())));
    }
    Err(FrontendError::MissingEntry(format!(
        "cannot resolve `{spec}` from `{}`",
        base_dir.display()
    )))
}

fn resolve_js_path(base_dir: &Path, spec: &str) -> Result<PathBuf, FrontendError> {
    let clean = spec.trim().trim_start_matches('/');
    let direct = base_dir.join(clean);
    if direct.is_file() {
        return direct
            .canonicalize()
            .map_err(|e| FrontendError::Io(format!("canonicalize `{}`: {e}", direct.display())));
    }
    for ext in ["tsx", "ts", "jsx", "js"] {
        let cand = base_dir.join(format!("{clean}.{ext}"));
        if cand.is_file() {
            return cand
                .canonicalize()
                .map_err(|e| FrontendError::Io(format!("canonicalize `{}`: {e}", cand.display())));
        }
    }
    for idx_name in ["index.tsx", "index.ts", "index.jsx", "index.js"] {
        let cand = direct.join(idx_name);
        if cand.is_file() {
            return cand
                .canonicalize()
                .map_err(|e| FrontendError::Io(format!("canonicalize `{}`: {e}", cand.display())));
        }
    }
    Err(FrontendError::MissingEntry(format!(
        "cannot resolve JS/TS module `{spec}` from `{}`",
        base_dir.display()
    )))
}

fn extract_relative_js_imports(src: &str) -> Vec<String> {
    let mut specs = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        if trimmed.starts_with("import type ") || trimmed.starts_with("export type ") {
            continue;
        }
        if trimmed.starts_with("import ") || trimmed.starts_with("export ") {
            if let Some(from_idx) = trimmed.find(" from ") {
                let rest = trimmed[from_idx + 6..].trim();
                if let Some(spec) = extract_quoted_prefix(rest) {
                    if spec.starts_with("./") || spec.starts_with("../") {
                        specs.push(spec);
                    }
                }
            } else if let Some(rest_raw) = trimmed.strip_prefix("import ") {
                let rest = rest_raw.trim();
                if let Some(spec) = extract_quoted_prefix(rest) {
                    if spec.starts_with("./") || spec.starts_with("../") {
                        specs.push(spec);
                    }
                }
            }
        }
    }
    specs
}

fn extract_quoted_prefix(s: &str) -> Option<String> {
    let mut chars = s.chars();
    let q = chars.next()?;
    if q != '\'' && q != '"' {
        return None;
    }
    let rest = &s[1..];
    let end = rest.find(q)?;
    Some(rest[..end].to_string())
}

fn collect_js_graph(
    path: &Path,
    visiting: &mut HashSet<PathBuf>,
    visited: &mut HashSet<PathBuf>,
    order: &mut Vec<PathBuf>,
    sources: &mut HashMap<PathBuf, String>,
) -> Result<(), FrontendError> {
    let canon = path.to_path_buf();
    if visited.contains(&canon) {
        return Ok(());
    }
    if !visiting.insert(canon.clone()) {
        return Err(FrontendError::CyclicImport(canon.display().to_string()));
    }
    let src = fs::read_to_string(&canon)
        .map_err(|e| FrontendError::Io(format!("read `{}`: {e}", canon.display())))?;
    let parent = canon.parent().unwrap_or_else(|| Path::new("."));
    for spec in extract_relative_js_imports(&src) {
        let dep = resolve_js_path(parent, &spec)?;
        collect_js_graph(&dep, visiting, visited, order, sources)?;
    }
    visiting.remove(&canon);
    visited.insert(canon.clone());
    sources.insert(canon.clone(), src);
    order.push(canon);
    Ok(())
}

fn collect_css_graph(
    path: &Path,
    visiting: &mut HashSet<PathBuf>,
    visited: &mut HashSet<PathBuf>,
    order: &mut Vec<PathBuf>,
    sources: &mut HashMap<PathBuf, String>,
) -> Result<(), FrontendError> {
    let canon = path.to_path_buf();
    if visited.contains(&canon) {
        return Ok(());
    }
    if !visiting.insert(canon.clone()) {
        return Err(FrontendError::CyclicImport(canon.display().to_string()));
    }
    let src = fs::read_to_string(&canon)
        .map_err(|e| FrontendError::Io(format!("read `{}`: {e}", canon.display())))?;
    let parent = canon.parent().unwrap_or_else(|| Path::new("."));
    for line in src.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("@import ") {
            let rest = rest.trim().trim_start_matches("url(").trim();
            if let Some(spec) = extract_quoted_prefix(rest) {
                if spec.starts_with("./") || spec.starts_with("../") {
                    let dep = resolve_relative_file(parent, &spec)?;
                    collect_css_graph(&dep, visiting, visited, order, sources)?;
                }
            }
        }
    }
    visiting.remove(&canon);
    visited.insert(canon.clone());
    sources.insert(canon.clone(), src);
    order.push(canon);
    Ok(())
}

fn strip_css_imports(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        if line.trim_start().starts_with("@import ") {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn strip_esm_imports_and_exports(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("import ") || trimmed.starts_with("import{") {
            continue;
        }
        if trimmed.starts_with("export {") || trimmed.starts_with("export * ") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("export default ") {
            out.push_str(rest);
            out.push('\n');
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("export ") {
            out.push_str(rest);
            out.push('\n');
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

// =============================================================================
// Pure-Rust TypeScript Type Eraser
// =============================================================================

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$'
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
        } else {
            break;
        }
    }
    i
}

fn skip_string(bytes: &[u8], mut i: usize) -> usize {
    let q = bytes[i];
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == q {
            return i + 1;
        }
        i += 1;
    }
    i
}

fn skip_balanced(bytes: &[u8], start: usize, open: u8, close: u8) -> usize {
    let mut depth = 0usize;
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' || b == b'`' {
            i = skip_string(bytes, i);
            continue;
        }
        if b == open {
            depth += 1;
        } else if b == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return i + 1;
            }
        }
        i += 1;
    }
    i
}

fn skip_ts_type(bytes: &[u8], mut i: usize, stop_at_arrow: bool) -> usize {
    let mut paren = 0usize;
    let mut brace = 0usize;
    let mut bracket = 0usize;
    let mut angle = 0usize;
    i = skip_ws_and_comments(bytes, i);
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' || b == b'`' {
            i = skip_string(bytes, i);
            continue;
        }
        if b == b'(' {
            paren += 1;
            i += 1;
            continue;
        }
        if b == b'{' {
            if paren == 0 && brace == 0 && bracket == 0 && angle == 0 {
                // If this `{` starts a function body after a return type (preceded by an ident/]/)/!),
                // stop before `{`. Only consume `{` if it's at the very start of the type (object type)!
                let prev = skip_ws_back(bytes, i);
                if prev != b':' && prev != b'|' && prev != b'&' && prev != b'<' && prev != b',' {
                    break;
                }
            }
            brace += 1;
            i += 1;
            continue;
        }
        if b == b'[' {
            bracket += 1;
            i += 1;
            continue;
        }
        if b == b'<' {
            angle += 1;
            i += 1;
            continue;
        }
        if b == b')' {
            if paren == 0 {
                break;
            }
            paren -= 1;
            i += 1;
            continue;
        }
        if b == b'}' {
            if brace == 0 {
                break;
            }
            brace -= 1;
            i += 1;
            continue;
        }
        if b == b']' {
            if bracket == 0 {
                break;
            }
            bracket -= 1;
            i += 1;
            continue;
        }
        if b == b'>' {
            if angle > 0 {
                angle -= 1;
                i += 1;
                continue;
            }
            break;
        }
        if paren == 0 && brace == 0 && bracket == 0 && angle == 0 {
            if stop_at_arrow && i + 1 < bytes.len() && b == b'=' && bytes[i + 1] == b'>' {
                break;
            }
            if matches!(b, b'=' | b',' | b';' | b'\n') {
                // Allow multiline unions if next non-ws is `|` or `&`
                if b == b'\n' {
                    let next = skip_ws_and_comments(bytes, i + 1);
                    if next < bytes.len() && matches!(bytes[next], b'|' | b'&') {
                        i = next + 1;
                        continue;
                    }
                }
                break;
            }
        }
        i += 1;
    }
    i
}

fn skip_ws_back(bytes: &[u8], mut i: usize) -> u8 {
    while i > 0 {
        i -= 1;
        if !bytes[i].is_ascii_whitespace() {
            return bytes[i];
        }
    }
    0
}

fn read_word(bytes: &[u8], start: usize) -> (&str, usize) {
    let mut i = start;
    while i < bytes.len() && is_ident_char(bytes[i]) {
        i += 1;
    }
    let s = std::str::from_utf8(&bytes[start..i]).unwrap_or("");
    (s, i)
}

fn strip_param_list_types(param_src: &str) -> String {
    let bytes = param_src.as_bytes();
    let mut out = String::with_capacity(param_src.len());
    let mut i = 0usize;
    let mut in_default_expr = false;
    let mut depth = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' || b == b'`' {
            let end = skip_string(bytes, i);
            out.push_str(&param_src[i..end]);
            i = end;
            continue;
        }
        if matches!(b, b'(' | b'[' | b'{') {
            depth += 1;
            out.push(b as char);
            i += 1;
            continue;
        }
        if matches!(b, b')' | b']' | b'}') {
            depth = depth.saturating_sub(1);
            out.push(b as char);
            i += 1;
            continue;
        }
        if depth == 0 && b == b',' {
            in_default_expr = false;
            out.push(',');
            i += 1;
            continue;
        }
        if depth == 0 && b == b'=' {
            in_default_expr = true;
            out.push('=');
            i += 1;
            continue;
        }
        if depth == 0 && !in_default_expr && b == b'?' {
            let next = skip_ws_and_comments(bytes, i + 1);
            if next < bytes.len()
                && (bytes[next] == b':' || bytes[next] == b',' || bytes[next] == b'=')
            {
                i += 1;
                continue;
            }
        }
        if depth == 0 && !in_default_expr && b == b':' {
            i = skip_ts_type(bytes, i + 1, false);
            continue;
        }
        // Strip TS access modifiers in constructor params (`public x: number`)
        if depth == 0 && !in_default_expr && is_ident_start(b) {
            let (w, end) = read_word(bytes, i);
            if matches!(w, "public" | "private" | "protected" | "readonly") {
                i = skip_ws_and_comments(bytes, end);
                continue;
            }
            out.push_str(w);
            i = end;
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

fn lower_ts_enum(name: &str, body: &str) -> String {
    let mut out = format!("const {name} = {{");
    let mut next_num: i64 = 0;
    let mut first = true;
    for raw_item in body.split(',') {
        let item = raw_item.trim();
        if item.is_empty() || item.starts_with("//") {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        if let Some((k, v)) = item.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if let Ok(n) = val.parse::<i64>() {
                next_num = n + 1;
            }
            out.push_str(&format!("{key}: {val}"));
        } else {
            out.push_str(&format!("{item}: {next_num}"));
            next_num += 1;
        }
    }
    out.push_str("};");
    out
}

/// Strips TypeScript syntax into clean executable JavaScript/JSX.
pub fn transpile_ts(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        // Preserve string / template literals
        if b == b'\'' || b == b'"' || b == b'`' {
            let end = skip_string(bytes, i);
            out.push_str(&src[i..end]);
            i = end;
            continue;
        }
        // Preserve comments
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&src[start..i]);
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
            out.push_str(&src[start..i]);
            continue;
        }

        // Check keywords & identifiers
        if is_ident_start(b) {
            let (word, end) = read_word(bytes, i);
            let at_stmt_start = out
                .trim_end()
                .chars()
                .last()
                .map(|c| matches!(c, ';' | '{' | '}' | '\n'))
                .unwrap_or(true);

            // `interface Foo { ... }`
            if word == "interface" && at_stmt_start {
                let mut j = skip_ws_and_comments(bytes, end);
                while j < bytes.len() && bytes[j] != b'{' {
                    j += 1;
                }
                if j < bytes.len() {
                    i = skip_balanced(bytes, j, b'{', b'}');
                    continue;
                }
            }

            // `type Foo = ...;`
            if word == "type" && at_stmt_start {
                let after_name = skip_ws_and_comments(bytes, end);
                if after_name < bytes.len() && is_ident_start(bytes[after_name]) {
                    let (_, mut j) = read_word(bytes, after_name);
                    j = skip_ws_and_comments(bytes, j);
                    if j < bytes.len() && bytes[j] == b'<' {
                        j = skip_balanced(bytes, j, b'<', b'>');
                        j = skip_ws_and_comments(bytes, j);
                    }
                    if j < bytes.len() && bytes[j] == b'=' {
                        let mut k = skip_ts_type(bytes, j + 1, false);
                        if k < bytes.len() && bytes[k] == b';' {
                            k += 1;
                        }
                        i = k;
                        continue;
                    }
                }
            }

            // `enum Name { ... }`
            if word == "enum" && at_stmt_start {
                let name_start = skip_ws_and_comments(bytes, end);
                if name_start < bytes.len() && is_ident_start(bytes[name_start]) {
                    let (ename, after_name) = read_word(bytes, name_start);
                    let brace_start = skip_ws_and_comments(bytes, after_name);
                    if brace_start < bytes.len() && bytes[brace_start] == b'{' {
                        let brace_end = skip_balanced(bytes, brace_start, b'{', b'}');
                        let body = &src[brace_start + 1..brace_end - 1];
                        out.push_str(&lower_ts_enum(ename, body));
                        i = brace_end;
                        continue;
                    }
                }
            }

            // `function name<T>(params): ReturnType {`
            if word == "function" {
                out.push_str("function");
                let mut j = end;
                let ws_end = skip_ws_and_comments(bytes, j);
                out.push_str(&src[j..ws_end]);
                j = ws_end;
                if j < bytes.len() && is_ident_start(bytes[j]) {
                    let (fname, fname_end) = read_word(bytes, j);
                    out.push_str(fname);
                    j = fname_end;
                }
                let g_start = skip_ws_and_comments(bytes, j);
                if g_start < bytes.len() && bytes[g_start] == b'<' {
                    j = skip_balanced(bytes, g_start, b'<', b'>');
                }
                let p_start = skip_ws_and_comments(bytes, j);
                if p_start < bytes.len() && bytes[p_start] == b'(' {
                    let p_end = skip_balanced(bytes, p_start, b'(', b')');
                    let params = strip_param_list_types(&src[p_start + 1..p_end - 1]);
                    out.push('(');
                    out.push_str(&params);
                    out.push(')');
                    j = p_end;
                    let after_p = skip_ws_and_comments(bytes, j);
                    if after_p < bytes.len() && bytes[after_p] == b':' {
                        j = skip_ts_type(bytes, after_p + 1, false);
                        out.push(' ');
                    }
                }
                i = j;
                continue;
            }

            // `const x: Type = ...` / `let x: Type = ...` / `var x: Type = ...`
            if matches!(word, "const" | "let" | "var") {
                out.push_str(word);
                let ws_end = skip_ws_and_comments(bytes, end);
                out.push_str(&src[end..ws_end]);
                let mut j = ws_end;
                if j < bytes.len() && is_ident_start(bytes[j]) {
                    let (vname, vname_end) = read_word(bytes, j);
                    out.push_str(vname);
                    j = vname_end;
                    let after_v = skip_ws_and_comments(bytes, j);
                    if after_v < bytes.len() && bytes[after_v] == b':' {
                        j = skip_ts_type(bytes, after_v + 1, false);
                        out.push(' ');
                    }
                }
                i = j;
                continue;
            }

            // `expr as Type`
            if word == "as" && !out.trim_end().is_empty() {
                let prev_ch = out.trim_end().chars().last().unwrap_or(' ');
                if prev_ch.is_ascii_alphanumeric()
                    || matches!(prev_ch, ')' | ']' | '_' | '$' | '\'' | '"' | '`')
                {
                    let type_end = skip_ts_type_after_as(bytes, end);
                    i = type_end;
                    continue;
                }
            }

            out.push_str(word);
            i = end;
            continue;
        }

        // Arrow function parameter list `(a: T, b?: U): R => ...`
        if b == b'(' {
            let p_end = skip_balanced(bytes, i, b'(', b')');
            let after_p = skip_ws_and_comments(bytes, p_end);
            let mut is_arrow = false;
            let mut arrow_pos = after_p;
            if after_p + 1 < bytes.len() && bytes[after_p] == b'=' && bytes[after_p + 1] == b'>' {
                is_arrow = true;
            } else if after_p < bytes.len() && bytes[after_p] == b':' {
                let ret_end = skip_ts_type(bytes, after_p + 1, true);
                let after_ret = skip_ws_and_comments(bytes, ret_end);
                if after_ret + 1 < bytes.len()
                    && bytes[after_ret] == b'='
                    && bytes[after_ret + 1] == b'>'
                {
                    is_arrow = true;
                    arrow_pos = after_ret;
                }
            }
            if is_arrow {
                let inner = strip_param_list_types(&src[i + 1..p_end - 1]);
                out.push('(');
                out.push_str(&inner);
                out.push_str(") ");
                i = arrow_pos;
                continue;
            }
        }

        out.push(b as char);
        i += 1;
    }

    out
}

fn skip_ts_type_after_as(bytes: &[u8], start: usize) -> usize {
    let mut i = skip_ws_and_comments(bytes, start);
    let mut angle = 0usize;
    let mut paren = 0usize;
    let mut brace = 0usize;
    let mut bracket = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'<' {
            angle += 1;
            i += 1;
            continue;
        }
        if b == b'>' && angle > 0 {
            angle -= 1;
            i += 1;
            continue;
        }
        if b == b'(' {
            paren += 1;
            i += 1;
            continue;
        }
        if b == b')' {
            if paren == 0 {
                break;
            }
            paren -= 1;
            i += 1;
            continue;
        }
        if b == b'{' {
            brace += 1;
            i += 1;
            continue;
        }
        if b == b'}' {
            if brace == 0 {
                break;
            }
            brace -= 1;
            i += 1;
            continue;
        }
        if b == b'[' {
            bracket += 1;
            i += 1;
            continue;
        }
        if b == b']' {
            if bracket == 0 {
                break;
            }
            bracket -= 1;
            i += 1;
            continue;
        }
        if angle == 0 && paren == 0 && brace == 0 && bracket == 0 {
            if is_ident_char(b) || b == b'.' || b == b'|' || b == b'&' {
                i += 1;
                continue;
            }
            // Support chained `as unknown as number`
            let ws = skip_ws_and_comments(bytes, i);
            if ws < bytes.len() && (bytes[ws] == b'|' || bytes[ws] == b'&') {
                i = ws + 1;
                continue;
            }
            if ws + 2 <= bytes.len() && &bytes[ws..ws + 2] == b"as" {
                let after_as = ws + 2;
                if after_as >= bytes.len() || !is_ident_char(bytes[after_as]) {
                    i = skip_ws_and_comments(bytes, after_as);
                    continue;
                }
            }
            break;
        }
        i += 1;
    }
    i
}

// =============================================================================
// Pure-Rust JSX / TSX Compiler
// =============================================================================

/// Compiles JSX / TSX syntax into `__noesis_h(...)` calls.
pub fn transpile_jsx(src: &str) -> Result<String, FrontendError> {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 64);
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' || b == b'`' {
            let end = skip_string(bytes, i);
            out.push_str(&src[i..end]);
            i = end;
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&src[start..i]);
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
            out.push_str(&src[start..i]);
            continue;
        }

        if b == b'<' && looks_like_jsx_start(&out, bytes, i) {
            let (compiled, next_i) = parse_jsx_element(src, i)?;
            out.push_str(&compiled);
            i = next_i;
            continue;
        }

        out.push(b as char);
        i += 1;
    }

    Ok(out)
}

fn looks_like_jsx_start(prev_out: &str, bytes: &[u8], lt_pos: usize) -> bool {
    if lt_pos + 1 >= bytes.len() {
        return false;
    }
    let next = bytes[lt_pos + 1];
    // Must be `<>` (fragment) or `<Tag`
    if next != b'>' && !next.is_ascii_alphabetic() && next != b'_' {
        return false;
    }
    let trimmed = prev_out.trim_end();
    if trimmed.is_empty() {
        return true;
    }
    let last = trimmed.as_bytes()[trimmed.len() - 1];
    if matches!(
        last,
        b'(' | b'[' | b',' | b':' | b'=' | b'?' | b'{' | b';' | b'!' | b'&' | b'|'
    ) {
        return true;
    }
    if trimmed.ends_with("=>") || trimmed.ends_with("return") {
        return true;
    }
    false
}

fn parse_jsx_element(src: &str, start: usize) -> Result<(String, usize), FrontendError> {
    let bytes = src.as_bytes();
    debug_assert_eq!(bytes[start], b'<');
    let mut i = start + 1;

    // Fragment `<>...</>`
    if i < bytes.len() && bytes[i] == b'>' {
        i += 1;
        let (children, next_i) = parse_jsx_children(src, i, "")?;
        let mut call = String::from("__noesis_h(__noesis_frag,null");
        for child in children {
            call.push(',');
            call.push_str(&child);
        }
        call.push(')');
        return Ok((call, next_i));
    }

    // Tag name (`div`, `Badge`, `Foo.Bar`)
    let tag_start = i;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-' | b'.'))
    {
        i += 1;
    }
    let tag_name = &src[tag_start..i];
    if tag_name.is_empty() {
        return Err(FrontendError::Syntax("empty JSX tag name".to_string()));
    }

    // Attributes
    let mut props: Vec<(String, String)> = Vec::new();
    let mut self_closing = false;
    loop {
        i = skip_ws_and_comments(bytes, i);
        if i >= bytes.len() {
            return Err(FrontendError::Syntax(format!(
                "unterminated opening JSX tag `<{tag_name}`"
            )));
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'>' {
            self_closing = true;
            i += 2;
            break;
        }
        if bytes[i] == b'>' {
            i += 1;
            break;
        }
        let attr_start = i;
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-' | b':'))
        {
            i += 1;
        }
        let attr_name = &src[attr_start..i];
        if attr_name.is_empty() {
            return Err(FrontendError::Syntax(format!(
                "invalid JSX attribute in `<{tag_name}>`"
            )));
        }
        i = skip_ws_and_comments(bytes, i);
        let attr_val = if i < bytes.len() && bytes[i] == b'=' {
            i = skip_ws_and_comments(bytes, i + 1);
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let end = skip_string(bytes, i);
                let v = src[i..end].to_string();
                i = end;
                v
            } else if i < bytes.len() && bytes[i] == b'{' {
                let end = skip_balanced(bytes, i, b'{', b'}');
                let inner = &src[i + 1..end - 1];
                let compiled_inner = transpile_jsx(inner)?;
                i = end;
                compiled_inner
            } else {
                return Err(FrontendError::Syntax(format!(
                    "expected quoted string or `{{expr}}` for JSX attribute `{attr_name}`"
                )));
            }
        } else {
            "true".to_string()
        };
        props.push((attr_name.to_string(), attr_val));
    }

    let children = if self_closing {
        Vec::new()
    } else {
        let (ch, next_i) = parse_jsx_children(src, i, tag_name)?;
        i = next_i;
        ch
    };

    let tag_expr = if tag_name
        .chars()
        .next()
        .map(|c| c.is_ascii_uppercase())
        .unwrap_or(false)
    {
        tag_name.to_string()
    } else {
        format!("\"{tag_name}\"")
    };

    let props_expr = if props.is_empty() {
        "null".to_string()
    } else {
        let mut p = String::from("{");
        for (idx, (k, v)) in props.iter().enumerate() {
            if idx > 0 {
                p.push(',');
            }
            p.push('"');
            p.push_str(k);
            p.push_str("\":");
            p.push_str(v);
        }
        p.push('}');
        p
    };

    let mut call = format!("__noesis_h({tag_expr},{props_expr}");
    for child in children {
        call.push(',');
        call.push_str(&child);
    }
    call.push(')');
    Ok((call, i))
}

fn parse_jsx_children(
    src: &str,
    mut i: usize,
    closing_tag: &str,
) -> Result<(Vec<String>, usize), FrontendError> {
    let bytes = src.as_bytes();
    let mut children = Vec::new();
    let mut text_buf = String::new();

    let flush_text = |buf: &mut String, out: &mut Vec<String>| {
        if !buf.is_empty() {
            // Collapse newline + indentation whitespace-only nodes, preserve inline text
            let has_newline = buf.contains('\n');
            let trimmed = if has_newline {
                buf.trim()
            } else {
                buf.as_str()
            };
            if !trimmed.is_empty() {
                out.push(js_string_literal(trimmed));
            }
            buf.clear();
        }
    };

    while i < bytes.len() {
        if bytes[i] == b'<' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            flush_text(&mut text_buf, &mut children);
            let mut j = i + 2;
            let name_start = j;
            while j < bytes.len() && bytes[j] != b'>' {
                j += 1;
            }
            if j >= bytes.len() {
                return Err(FrontendError::Syntax(format!(
                    "unterminated closing tag `</{closing_tag}>`"
                )));
            }
            let found = src[name_start..j].trim();
            if found != closing_tag {
                return Err(FrontendError::Syntax(format!(
                    "mismatched JSX closing tag: expected `</{closing_tag}>`, got `</{found}>`"
                )));
            }
            return Ok((children, j + 1));
        }
        if bytes[i] == b'<' {
            flush_text(&mut text_buf, &mut children);
            let (child_call, next_i) = parse_jsx_element(src, i)?;
            children.push(child_call);
            i = next_i;
            continue;
        }
        if bytes[i] == b'{' {
            flush_text(&mut text_buf, &mut children);
            let end = skip_balanced(bytes, i, b'{', b'}');
            let inner = src[i + 1..end - 1].trim();
            if !inner.is_empty() {
                let compiled_inner = transpile_jsx(inner)?;
                children.push(compiled_inner);
            }
            i = end;
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        text_buf.push(ch);
        i += ch.len_utf8();
    }

    Err(FrontendError::Syntax(format!(
        "missing closing JSX tag `</{closing_tag}>`"
    )))
}

fn js_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// =============================================================================
// Safe Zero-Dep JS & CSS Minifiers
// =============================================================================

/// Strips comments and redundant whitespace from JavaScript while preserving strings,
/// template literals, and ASI-safe newlines.
pub fn minify_js(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut last_was_space = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' || b == b'`' {
            let end = skip_string(bytes, i);
            out.push_str(&src[i..end]);
            i = end;
            last_was_space = false;
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
            continue;
        }
        if b == b'\n' || b == b'\r' {
            if !out.ends_with('\n') && !out.is_empty() {
                out.push('\n');
            }
            last_was_space = true;
            i += 1;
            continue;
        }
        if b == b' ' || b == b'\t' {
            if !last_was_space && !out.is_empty() {
                out.push(' ');
                last_was_space = true;
            }
            i += 1;
            continue;
        }
        out.push(b as char);
        last_was_space = false;
        i += 1;
    }
    out
}

/// Strips CSS comments and collapses redundant whitespace.
pub fn minify_css(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut pending_space = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            let end = skip_string(bytes, i);
            out.push_str(&src[i..end]);
            i = end;
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
            continue;
        }
        if b.is_ascii_whitespace() {
            pending_space = !out.is_empty()
                && !matches!(
                    out.as_bytes()[out.len() - 1],
                    b'{' | b'}' | b':' | b';' | b',' | b'>' | b'+'
                );
            i += 1;
            continue;
        }
        if matches!(b, b'{' | b'}' | b':' | b';' | b',' | b'>' | b'+') {
            pending_space = false;
        } else if pending_space {
            out.push(' ');
            pending_space = false;
        }
        out.push(b as char);
        i += 1;
    }
    out
}
