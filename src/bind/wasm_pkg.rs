//! WebAssembly `wasm32-simd128` Package Generator (`noesis bind --lang wasm`).
//!
//! Emits:
//! - `<pkg>.o` (compiled `wasm32-simd128` WebAssembly object via `TargetSpec::wasm32_simd128()`)
//! - `<pkg>.wasm` (linked standalone executable `wasm32-simd128` module when `wasm-ld` or
//!   `rust-lld` is available on the host; always valid `\0asm` binary!)
//! - `index.mjs` (ES module loader with zero-copy `WebAssembly.Memory` TypedArray views,
//!   16-byte SIMD-aligned linear memory allocator, `SoA` views, and `res<T, E>` sret decoding)
//! - `index.d.ts` (strict TypeScript declarations)
//! - `package.json` (`"type": "module"` ESM manifest)

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::bind::{
    c_symbol_name, escape_json_str, llvm_build_opts, record_existing_file, to_pascal_case,
    write_and_record, BindArtifactSet, BindError, BindOptions, BindTarget, NormalizedMeta,
};
use crate::nir::ir::{NirFunction, NirModule, NirSchema, NirType};
use crate::nir::llvm::abi::scalar_size_align;
use crate::nir::llvm::{compile_nir_llvm, CrateType, TargetSpec, TargetTriple};
use crate::sys::ast::ScalarType;

pub(crate) fn generate_wasm_package(
    module: &NirModule,
    options: &BindOptions,
    meta: &NormalizedMeta,
) -> Result<BindArtifactSet, BindError> {
    let module_blake3 = module.structural_hash_hex();
    let wasm_target = TargetSpec::wasm32_simd128();

    let mut files = Vec::new();
    let mut compiled_artifacts = Vec::new();

    // 1. Compile `wasm32-simd128` object via Tier-2 Direct LLVM 18 backend
    let obj_rel = format!("{}.o", meta.ident);
    let obj_path = options.out_dir.join(&obj_rel);
    let obj_opts = llvm_build_opts(options, wasm_target, CrateType::Obj);
    compile_nir_llvm(module, &obj_opts, &obj_path)?;
    let obj_path = record_existing_file(&options.out_dir, &obj_rel, &mut files)?;
    compiled_artifacts.push(obj_path.clone());

    // 2. Link standalone executable `<ident>.wasm` when `wasm-ld` or `rust-lld` is available
    let wasm_rel = format!("{}.wasm", meta.ident);
    let wasm_out = options.out_dir.join(&wasm_rel);
    let linked_wasm = try_link_wasm_module(&obj_path, &wasm_out)?;
    let primary_binary = if linked_wasm {
        let p = record_existing_file(&options.out_dir, &wasm_rel, &mut files)?;
        compiled_artifacts.push(p.clone());
        p
    } else {
        obj_path
    };

    // 3. ES module loader `index.mjs`
    let index_mjs = emit_wasm_index_mjs(module, meta, &module_blake3);
    write_and_record(
        &options.out_dir,
        "index.mjs",
        index_mjs.as_bytes(),
        &mut files,
    )?;

    // 4. Strict TypeScript declarations `index.d.ts`
    let index_dts = emit_wasm_index_dts(module, meta, &module_blake3);
    write_and_record(
        &options.out_dir,
        "index.d.ts",
        index_dts.as_bytes(),
        &mut files,
    )?;

    // 5. ESM `package.json`
    let pkg_json = emit_wasm_package_json(meta, &module_blake3, linked_wasm);
    write_and_record(
        &options.out_dir,
        "package.json",
        pkg_json.as_bytes(),
        &mut files,
    )?;

    Ok(BindArtifactSet {
        target: BindTarget::Wasm,
        package_name: meta.package_name.clone(),
        normalized_ident: meta.ident.clone(),
        version: meta.version.clone(),
        symbol_prefix: meta.symbol_prefix.clone(),
        module_blake3_hex: module_blake3,
        out_dir: options.out_dir.clone(),
        primary_artifact: primary_binary,
        compiled_artifacts,
        files,
        exported_functions: module.functions.len(),
        bound_schemas: module.schemas.len(),
    })
}

enum WasmLinker {
    WasmLd(String),
    RustLld(PathBuf),
}

fn detect_wasm_linker() -> Option<WasmLinker> {
    for cand in ["wasm-ld", "wasm-ld-18", "wasm-ld-19", "wasm-ld-17"] {
        if let Ok(out) = Command::new(cand).arg("--version").output() {
            if out.status.success() {
                return Some(WasmLinker::WasmLd(cand.to_string()));
            }
        }
    }
    if let Ok(sysroot_out) = Command::new("rustc").args(["--print", "sysroot"]).output() {
        if sysroot_out.status.success() {
            let sysroot = String::from_utf8_lossy(&sysroot_out.stdout)
                .trim()
                .to_string();
            let host_triple = if cfg!(target_arch = "aarch64") {
                "aarch64-unknown-linux-gnu"
            } else {
                "x86_64-unknown-linux-gnu"
            };
            let rust_lld = PathBuf::from(&sysroot)
                .join("lib")
                .join("rustlib")
                .join(host_triple)
                .join("bin")
                .join("rust-lld");
            if rust_lld.is_file() {
                return Some(WasmLinker::RustLld(rust_lld));
            }
        }
    }
    None
}

fn try_link_wasm_module(obj_path: &Path, wasm_out: &Path) -> Result<bool, BindError> {
    let Some(linker) = detect_wasm_linker() else {
        return Ok(false);
    };
    let (tool_name, mut cmd) = match linker {
        WasmLinker::WasmLd(bin) => (bin.clone(), Command::new(bin)),
        WasmLinker::RustLld(path) => {
            let mut c = Command::new(&path);
            c.args(["-flavor", "wasm"]);
            (path.display().to_string(), c)
        }
    };
    let out = cmd
        .args([
            "--no-entry",
            "--export-all",
            "--allow-undefined",
            "--export-memory",
            "--initial-memory=1048576",
        ])
        .arg("-o")
        .arg(wasm_out)
        .arg(obj_path)
        .output()
        .map_err(|e| BindError::Io(format!("failed to invoke `{tool_name}`: {e}")))?;

    if !out.status.success() {
        return Err(BindError::LinkFailed {
            tool: tool_name,
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        });
    }
    Ok(true)
}

fn emit_wasm_package_json(
    meta: &NormalizedMeta,
    module_blake3: &str,
    has_linked_wasm: bool,
) -> String {
    let wasm_entry = if has_linked_wasm {
        format!(",\n    \"{}.wasm\"", meta.ident)
    } else {
        String::new()
    };
    format!(
        "{{\n\
           \"name\": \"{name}\",\n\
           \"version\": \"{ver}\",\n\
           \"description\": \"{desc}\",\n\
           \"type\": \"module\",\n\
           \"main\": \"./index.mjs\",\n\
           \"types\": \"./index.d.ts\",\n\
           \"exports\": {{\n\
             \".\": {{\n\
               \"types\": \"./index.d.ts\",\n\
               \"import\": \"./index.mjs\"\n\
             }}\n\
           }},\n\
           \"license\": \"MIT OR Apache-2.0\",\n\
           \"files\": [\n\
             \"index.mjs\",\n\
             \"index.d.ts\",\n\
             \"{ident}.o\"{wasm_entry}\n\
           ],\n\
           \"noesis\": {{\n\
             \"generator\": \"noesis-bind/{gen_ver}\",\n\
             \"target\": \"wasm32-unknown-unknown\",\n\
             \"features\": [\"simd128\"],\n\
             \"moduleBlake3\": \"{module_blake3}\",\n\
             \"symbolPrefix\": \"{prefix}\"\n\
           }}\n\
         }}\n",
        name = escape_json_str(&meta.crate_name),
        ver = escape_json_str(&meta.version),
        desc = escape_json_str(&meta.description),
        ident = meta.ident,
        gen_ver = env!("CARGO_PKG_VERSION"),
        prefix = escape_json_str(&meta.symbol_prefix),
    )
}

fn align_up_u32(offset: u32, align: u32) -> u32 {
    (offset + (align - 1)) & !(align - 1)
}

struct WasmResLayout {
    o_ok: u32,
    o_err: u32,
    size: u32,
    align: u32,
}

fn wasm_res_layout(ok: ScalarType, err: ScalarType) -> WasmResLayout {
    let (s_ok, a_ok) = scalar_size_align(ok, TargetTriple::Wasm32Simd128);
    let (s_err, a_err) = scalar_size_align(err, TargetTriple::Wasm32Simd128);
    let o_ok = align_up_u32(1, a_ok);
    let o_err = align_up_u32(o_ok + s_ok, a_err);
    let align = a_ok.max(a_err).max(1);
    let size = align_up_u32(o_err + s_err, align);
    WasmResLayout {
        o_ok,
        o_err,
        size,
        align,
    }
}

fn wasm_dv_get(s: ScalarType, dv: &str, off: &str) -> String {
    match s {
        ScalarType::Bool => format!("({dv}.getUint8({off}) !== 0)"),
        ScalarType::I8 => format!("{dv}.getInt8({off})"),
        ScalarType::U8 => format!("{dv}.getUint8({off})"),
        ScalarType::I16 => format!("{dv}.getInt16({off}, true)"),
        ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => {
            format!("{dv}.getUint16({off}, true)")
        }
        ScalarType::I32 => format!("{dv}.getInt32({off}, true)"),
        ScalarType::U32 | ScalarType::Usize => format!("{dv}.getUint32({off}, true)"),
        ScalarType::I64 => format!("{dv}.getBigInt64({off}, true)"),
        ScalarType::U64 => format!("{dv}.getBigUint64({off}, true)"),
        ScalarType::F32 => format!("{dv}.getFloat32({off}, true)"),
        ScalarType::F64 => format!("{dv}.getFloat64({off}, true)"),
        ScalarType::I128 => format!(
            "((BigInt.asIntN(64, {dv}.getBigInt64(({off}) + 8, true)) << 64n) | {dv}.getBigUint64({off}, true))"
        ),
        ScalarType::U128 => format!(
            "(({dv}.getBigUint64(({off}) + 8, true) << 64n) | {dv}.getBigUint64({off}, true))"
        ),
    }
}

fn wasm_dv_set(s: ScalarType, dv: &str, off: &str, val: &str) -> String {
    match s {
        ScalarType::Bool => format!("{dv}.setUint8({off}, ({val}) ? 1 : 0);"),
        ScalarType::I8 => format!("{dv}.setInt8({off}, Number({val}));"),
        ScalarType::U8 => format!("{dv}.setUint8({off}, Number({val}));"),
        ScalarType::I16 => format!("{dv}.setInt16({off}, Number({val}), true);"),
        ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => {
            format!("{dv}.setUint16({off}, Number({val}), true);")
        }
        ScalarType::I32 => format!("{dv}.setInt32({off}, Number({val}), true);"),
        ScalarType::U32 | ScalarType::Usize => {
            format!("{dv}.setUint32({off}, Number({val}) >>> 0, true);")
        }
        ScalarType::I64 => {
            format!("{dv}.setBigInt64({off}, BigInt.asIntN(64, BigInt({val})), true);")
        }
        ScalarType::U64 => {
            format!("{dv}.setBigUint64({off}, BigInt.asUintN(64, BigInt({val})), true);")
        }
        ScalarType::F32 => format!("{dv}.setFloat32({off}, Number({val}), true);"),
        ScalarType::F64 => format!("{dv}.setFloat64({off}, Number({val}), true);"),
        ScalarType::I128 | ScalarType::U128 => format!(
            "{{ const _v128 = BigInt({val}); {dv}.setBigUint64({off}, BigInt.asUintN(64, _v128), true); {dv}.setBigUint64(({off}) + 8, BigInt.asUintN(64, _v128 >> 64n), true); }}"
        ),
    }
}

fn wasm_typed_array_ctor(s: ScalarType) -> &'static str {
    match s {
        ScalarType::I8 => "Int8Array",
        ScalarType::U8 | ScalarType::Bool => "Uint8Array",
        ScalarType::I16 => "Int16Array",
        ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "Uint16Array",
        ScalarType::I32 => "Int32Array",
        ScalarType::U32 | ScalarType::Usize => "Uint32Array",
        ScalarType::I64 => "BigInt64Array",
        ScalarType::U64 => "BigUint64Array",
        ScalarType::F32 => "Float32Array",
        ScalarType::F64 => "Float64Array",
        ScalarType::I128 | ScalarType::U128 => "BigUint64Array",
    }
}

fn wasm_elem_align(s: ScalarType) -> u32 {
    scalar_size_align(s, TargetTriple::Wasm32Simd128).1.max(16)
}

fn wasm_scalar_in_expr(s: ScalarType, var: &str) -> String {
    match s {
        ScalarType::Bool => format!("({var} ? 1 : 0)"),
        ScalarType::I64 => format!("BigInt.asIntN(64, BigInt({var}))"),
        ScalarType::U64 => format!("BigInt.asUintN(64, BigInt({var}))"),
        ScalarType::Usize | ScalarType::U32 => format!("(Number({var}) >>> 0)"),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => format!("(Number({var}) | 0)"),
        ScalarType::U8 => format!("(Number({var}) & 0xFF)"),
        ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => format!("(Number({var}) & 0xFFFF)"),
        ScalarType::F32 => format!("Math.fround(Number({var}))"),
        ScalarType::F64 => format!("Number({var})"),
        ScalarType::I128 | ScalarType::U128 => {
            format!("BigInt.asUintN(64, BigInt({var})), BigInt.asUintN(64, BigInt({var}) >> 64n)")
        }
    }
}

fn wasm_scalar_out_expr(s: ScalarType, var: &str) -> String {
    match s {
        ScalarType::Bool => format!("({var} !== 0)"),
        ScalarType::U8 => format!("({var} & 0xFF)"),
        ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => format!("({var} & 0xFFFF)"),
        ScalarType::U32 | ScalarType::Usize => format!("({var} >>> 0)"),
        ScalarType::U64 => format!("BigInt.asUintN(64, {var})"),
        ScalarType::I64 => format!("BigInt.asIntN(64, {var})"),
        _ => var.to_string(),
    }
}

fn emit_wasm_index_mjs(module: &NirModule, meta: &NormalizedMeta, module_blake3: &str) -> String {
    let schemas: HashMap<&str, &NirSchema> = module
        .schemas
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let cls_name = format!("{}Wasm", meta.pascal_name);

    let mut out = String::with_capacity(8192);
    out.push_str(&format!(
        "// AUTO-GENERATED ESM LOADER BY NOESIS BIND v{gen_ver} — DO NOT EDIT BY HAND\n\
         // Package: {pkg} v{ver} | Target: wasm32-simd128 | NIR BLAKE3-256: {module_blake3}\n\n\
         export const MODULE_BLAKE3_HEX = \"{module_blake3}\";\n\
         export const PACKAGE_VERSION = \"{ver}\";\n\
         export const WASM_FILENAME = \"{ident}.wasm\";\n\n\
         function alignUp(n, align) {{\n\
           return (n + (align - 1)) & ~(align - 1);\n\
         }}\n\n\
         export class {cls_name} {{\n\
           constructor(instance) {{\n\
             this.instance = instance;\n\
             this.exports = instance.exports;\n\
             this.raw = instance.exports;\n\
             this.memory = instance.exports.memory;\n\
             const rawBase = instance.exports.__heap_base;\n\
             const baseVal =\n\
               typeof rawBase === \"number\"\n\
                 ? rawBase\n\
                 : rawBase && typeof rawBase.value === \"number\"\n\
                   ? rawBase.value\n\
                   : 65536;\n\
             this._heapBase = alignUp(Math.max(baseVal, 4096), 16);\n\
             this._heapPtr = this._heapBase;\n\
           }}\n\n\
           heapMark() {{\n\
             return this._heapPtr;\n\
           }}\n\n\
           restoreHeap(mark) {{\n\
             this._heapPtr = Math.max(this._heapBase, mark | 0);\n\
           }}\n\n\
           resetHeap() {{\n\
             this._heapPtr = this._heapBase;\n\
           }}\n\n\
           alloc(byteLength, align = 16) {{\n\
             const ptr = alignUp(this._heapPtr, Math.max(align, 1));\n\
             const end = ptr + (byteLength >>> 0);\n\
             const cur = this.memory.buffer.byteLength;\n\
             if (end > cur) {{\n\
               const pages = Math.ceil((end - cur) / 65536);\n\
               this.memory.grow(pages);\n\
             }}\n\
             this._heapPtr = end;\n\
             return ptr;\n\
           }}\n\n\
           u8View(ptr, len) {{ return new Uint8Array(this.memory.buffer, ptr, len); }}\n\
           i8View(ptr, len) {{ return new Int8Array(this.memory.buffer, ptr, len); }}\n\
           u16View(ptr, len) {{ return new Uint16Array(this.memory.buffer, ptr, len); }}\n\
           i16View(ptr, len) {{ return new Int16Array(this.memory.buffer, ptr, len); }}\n\
           u32View(ptr, len) {{ return new Uint32Array(this.memory.buffer, ptr, len); }}\n\
           i32View(ptr, len) {{ return new Int32Array(this.memory.buffer, ptr, len); }}\n\
           f32View(ptr, len) {{ return new Float32Array(this.memory.buffer, ptr, len); }}\n\
           f64View(ptr, len) {{ return new Float64Array(this.memory.buffer, ptr, len); }}\n\
           u64View(ptr, len) {{ return new BigUint64Array(this.memory.buffer, ptr, len); }}\n\
           i64View(ptr, len) {{ return new BigInt64Array(this.memory.buffer, ptr, len); }}\n\n\
           allocTyped(Ctor, len, align = 16) {{\n\
             const byteLen = (len >>> 0) * Ctor.BYTES_PER_ELEMENT;\n\
             const ptr = this.alloc(byteLen, Math.max(align, Ctor.BYTES_PER_ELEMENT));\n\
             return {{ ptr, len: len >>> 0, view: new Ctor(this.memory.buffer, ptr, len >>> 0) }};\n\
           }}\n\n\
           allocU8(len) {{ return this.allocTyped(Uint8Array, len, 16); }}\n\
           allocI8(len) {{ return this.allocTyped(Int8Array, len, 16); }}\n\
           allocU16(len) {{ return this.allocTyped(Uint16Array, len, 16); }}\n\
           allocI16(len) {{ return this.allocTyped(Int16Array, len, 16); }}\n\
           allocU32(len) {{ return this.allocTyped(Uint32Array, len, 16); }}\n\
           allocI32(len) {{ return this.allocTyped(Int32Array, len, 16); }}\n\
           allocF32(len) {{ return this.allocTyped(Float32Array, len, 16); }}\n\
           allocF64(len) {{ return this.allocTyped(Float64Array, len, 16); }}\n\
           allocU64(len) {{ return this.allocTyped(BigUint64Array, len, 16); }}\n\
           allocI64(len) {{ return this.allocTyped(BigInt64Array, len, 16); }}\n\n\
           _bindSlice(input, Ctor, align, writable, writebacks) {{\n\
             const view = input && input.view && ArrayBuffer.isView(input.view) ? input.view : input;\n\
             if (!(view instanceof Ctor)) {{\n\
               throw new TypeError(`expected ${{Ctor.name}} or linear-memory slice view`);\n\
             }}\n\
             const len = view.length >>> 0;\n\
             if (len === 0) {{\n\
               return {{ ptr: 0, len: 0 }};\n\
             }}\n\
             if (view.buffer === this.memory.buffer) {{\n\
               return {{ ptr: view.byteOffset >>> 0, len }};\n\
             }}\n\
             const ptr = this.alloc(view.byteLength, align);\n\
             const srcBytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength);\n\
             new Uint8Array(this.memory.buffer, ptr, view.byteLength).set(srcBytes);\n\
             if (writable) {{\n\
               writebacks.push(() => {{\n\
                 const dstBytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength);\n\
                 dstBytes.set(new Uint8Array(this.memory.buffer, ptr, view.byteLength));\n\
               }});\n\
             }}\n\
             return {{ ptr, len }};\n\
           }}\n\n",
        gen_ver = env!("CARGO_PKG_VERSION"),
        pkg = meta.package_name,
        ver = escape_json_str(&meta.version),
        ident = meta.ident,
    ));

    for func in &module.functions {
        emit_wasm_js_method(&mut out, func, &schemas, meta);
    }

    out.push_str(&format!(
        "}}\n\n\
         function defaultWasmImports(memRef, extraImports) {{\n\
           const baseEnv = {{\n\
             memset: (dst, val, len) => {{\n\
               new Uint8Array(memRef.memory.buffer, dst >>> 0, len >>> 0).fill(val & 0xFF);\n\
               return dst >>> 0;\n\
             }},\n\
             memcpy: (dst, src, len) => {{\n\
               const u8 = new Uint8Array(memRef.memory.buffer);\n\
               u8.copyWithin(dst >>> 0, src >>> 0, (src >>> 0) + (len >>> 0));\n\
               return dst >>> 0;\n\
             }},\n\
             memmove: (dst, src, len) => {{\n\
               const u8 = new Uint8Array(memRef.memory.buffer);\n\
               u8.copyWithin(dst >>> 0, src >>> 0, (src >>> 0) + (len >>> 0));\n\
               return dst >>> 0;\n\
             }},\n\
             sinf: Math.sin,\n\
             sin: Math.sin,\n\
             cosf: Math.cos,\n\
             cos: Math.cos,\n\
             expf: Math.exp,\n\
             exp: Math.exp,\n\
             tanhf: Math.tanh,\n\
             tanh: Math.tanh,\n\
             atan2f: Math.atan2,\n\
             atan2: Math.atan2,\n\
             fmaf: (a, b, c) => Math.fround(a * b + c),\n\
             fma: (a, b, c) => a * b + c,\n\
             ...(extraImports && extraImports.env ? extraImports.env : {{}}),\n\
           }};\n\
           return {{ ...(extraImports || {{}}), env: baseEnv }};\n\
         }}\n\n\
         export async function loadModule(wasmSource, extraImports = {{}}) {{\n\
           const memRef = {{ memory: null }};\n\
           const imports = defaultWasmImports(memRef, extraImports);\n\
           if (wasmSource instanceof WebAssembly.Module) {{\n\
             const instance = await WebAssembly.instantiate(wasmSource, imports);\n\
             memRef.memory = instance.exports.memory;\n\
             return new {cls_name}(instance);\n\
           }}\n\
           let bytes;\n\
           if (wasmSource == null) {{\n\
             const url = new URL(\"./{ident}.wasm\", import.meta.url);\n\
             if (typeof process !== \"undefined\" && process.versions && process.versions.node) {{\n\
               const fs = await import(\"node:fs/promises\");\n\
               bytes = await fs.readFile(url);\n\
             }} else {{\n\
               const resp = await fetch(url);\n\
               bytes = await resp.arrayBuffer();\n\
             }}\n\
           }} else if (typeof wasmSource === \"string\" || wasmSource instanceof URL) {{\n\
             if (typeof process !== \"undefined\" && process.versions && process.versions.node) {{\n\
               const fs = await import(\"node:fs/promises\");\n\
               bytes = await fs.readFile(wasmSource);\n\
             }} else {{\n\
               const resp = await fetch(wasmSource);\n\
               bytes = await resp.arrayBuffer();\n\
             }}\n\
           }} else {{\n\
             bytes = wasmSource;\n\
           }}\n\
           const {{ instance }} = await WebAssembly.instantiate(bytes, imports);\n\
           memRef.memory = instance.exports.memory;\n\
           return new {cls_name}(instance);\n\
         }}\n\n\
         export default loadModule;\n",
        ident = meta.ident,
    ));

    out
}

fn emit_wasm_js_method(
    out: &mut String,
    func: &NirFunction,
    schemas: &HashMap<&str, &NirSchema>,
    meta: &NormalizedMeta,
) {
    let sym = c_symbol_name(&meta.symbol_prefix, &func.name);
    let params: Vec<String> = (0..func.params.len()).map(|i| format!("arg{i}")).collect();
    out.push_str(&format!(
        "  {}({}) {{\n\
             const _mark = this.heapMark();\n\
             const _writebacks = [];\n\
             try {{\n",
        func.name,
        params.join(", ")
    ));

    let mut wasm_args = Vec::new();

    // If return type uses wasm32 sret (`Res` or `Own`), reserve hidden sret buffer first.
    match &func.ret_type {
        NirType::Res(ok, err) => {
            let lay = wasm_res_layout(*ok, *err);
            out.push_str(&format!(
                "      const _sretPtr = this.alloc({}, {});\n",
                lay.size,
                lay.align.max(4)
            ));
            wasm_args.push("_sretPtr".to_string());
        }
        NirType::Own(_) => {
            out.push_str("      const _sretPtr = this.alloc(8, 4);\n");
            wasm_args.push("_sretPtr".to_string());
        }
        _ => {}
    }

    for (i, p) in func.params.iter().enumerate() {
        match &p.ty {
            NirType::Scalar(s) => {
                wasm_args.push(wasm_scalar_in_expr(*s, &format!("arg{i}")));
            }
            NirType::RoSlice(s) => {
                let ctor = wasm_typed_array_ctor(*s);
                let align = wasm_elem_align(*s);
                out.push_str(&format!(
                    "      const _s{i} = this._bindSlice(arg{i}, {ctor}, {align}, false, _writebacks);\n"
                ));
                wasm_args.push(format!("_s{i}.ptr, _s{i}.len"));
            }
            NirType::MutSlice(s) => {
                let ctor = wasm_typed_array_ctor(*s);
                let align = wasm_elem_align(*s);
                out.push_str(&format!(
                    "      const _s{i} = this._bindSlice(arg{i}, {ctor}, {align}, true, _writebacks);\n"
                ));
                wasm_args.push(format!("_s{i}.ptr, _s{i}.len"));
            }
            NirType::Arena => {
                out.push_str(&format!(
                    "      const _s{i} = this._bindSlice(arg{i}, Uint8Array, 16, true, _writebacks);\n"
                ));
                wasm_args.push(format!("_s{i}.ptr, _s{i}.len"));
            }
            NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
                let writable = if matches!(p.ty, NirType::SoaMut(_)) {
                    "true"
                } else {
                    "false"
                };
                let schema = schemas[sname.as_str()];
                out.push_str(&format!("      let _soaLen{i} = -1;\n"));
                for fld in &schema.fields {
                    let fname = &fld.name;
                    let ctor = wasm_typed_array_ctor(fld.ty);
                    let align = wasm_elem_align(fld.ty);
                    out.push_str(&format!(
                        "      const _col_{i}_{fname} = this._bindSlice(arg{i}.{fname}, {ctor}, {align}, {writable}, _writebacks);\n\
                         \x20     if (_soaLen{i} < 0) {{\n\
                         \x20       _soaLen{i} = _col_{i}_{fname}.len;\n\
                         \x20     }} else if (_col_{i}_{fname}.len !== _soaLen{i}) {{\n\
                         \x20       throw new RangeError(\"SoA column `{sname}.{fname}` length mismatch\");\n\
                         \x20     }}\n"
                    ));
                    wasm_args.push(format!("_col_{i}_{fname}.ptr"));
                }
                wasm_args.push(format!("(_soaLen{i} < 0 ? 0 : _soaLen{i})"));
            }
            NirType::Res(ok, err) => {
                let lay = wasm_res_layout(*ok, *err);
                out.push_str(&format!(
                    "      const _resPtr{i} = this.alloc({size}, {align});\n\
                     \x20     {{\n\
                     \x20       const _dv = new DataView(this.memory.buffer);\n\
                     \x20       _dv.setUint8(_resPtr{i}, arg{i}.ok ? 1 : 0);\n\
                     \x20       if (arg{i}.ok) {{\n\
                     \x20         {set_ok}\n\
                     \x20       }} else {{\n\
                     \x20         {set_err}\n\
                     \x20       }}\n\
                     \x20     }}\n",
                    size = lay.size,
                    align = lay.align.max(4),
                    set_ok = wasm_dv_set(
                        *ok,
                        "_dv",
                        &format!("_resPtr{i} + {}", lay.o_ok),
                        &format!("arg{i}.value")
                    ),
                    set_err = wasm_dv_set(
                        *err,
                        "_dv",
                        &format!("_resPtr{i} + {}", lay.o_err),
                        &format!("arg{i}.error")
                    ),
                ));
                wasm_args.push(format!("_resPtr{i}"));
            }
            NirType::Own(_) => {
                out.push_str(&format!(
                    "      const _ownPtr{i} = this.alloc(8, 4);\n\
                     \x20     {{\n\
                     \x20       const _dv = new DataView(this.memory.buffer);\n\
                     \x20       _dv.setUint32(_ownPtr{i}, (arg{i} && arg{i}.ptr) ? (arg{i}.ptr >>> 0) : 0, true);\n\
                     \x20       _dv.setUint32(_ownPtr{i} + 4, (arg{i} && arg{i}.len) ? (arg{i}.len >>> 0) : 0, true);\n\
                     \x20     }}\n"
                ));
                wasm_args.push(format!("_ownPtr{i}"));
            }
            _ => {}
        }
    }

    let call = format!("this.exports.{sym}({})", wasm_args.join(", "));
    match &func.ret_type {
        NirType::Void => {
            out.push_str(&format!(
                "      {call};\n\
                 \x20     for (const _wb of _writebacks) _wb();\n"
            ));
        }
        NirType::Scalar(s) => {
            out.push_str(&format!(
                "      const _raw = {call};\n\
                 \x20     for (const _wb of _writebacks) _wb();\n\
                 \x20     return {};\n",
                wasm_scalar_out_expr(*s, "_raw")
            ));
        }
        NirType::Res(ok, err) => {
            let lay = wasm_res_layout(*ok, *err);
            out.push_str(&format!(
                "      {call};\n\
                 \x20     for (const _wb of _writebacks) _wb();\n\
                 \x20     const _dv = new DataView(this.memory.buffer);\n\
                 \x20     if (_dv.getUint8(_sretPtr) !== 0) {{\n\
                 \x20       return {{ ok: true, value: {get_ok} }};\n\
                 \x20     }}\n\
                 \x20     return {{ ok: false, error: {get_err} }};\n",
                get_ok = wasm_dv_get(*ok, "_dv", &format!("_sretPtr + {}", lay.o_ok)),
                get_err = wasm_dv_get(*err, "_dv", &format!("_sretPtr + {}", lay.o_err)),
            ));
        }
        NirType::Own(_) => {
            out.push_str(&format!(
                "      {call};\n\
                 \x20     for (const _wb of _writebacks) _wb();\n\
                 \x20     const _dv = new DataView(this.memory.buffer);\n\
                 \x20     return {{ ptr: _dv.getUint32(_sretPtr, true), len: _dv.getUint32(_sretPtr + 4, true) }};\n"
            ));
        }
        _ => {}
    }

    out.push_str(
        "    } finally {\n\
           this.restoreHeap(_mark);\n\
         }\n\
       }\n\n",
    );
}

fn wasm_ts_scalar_in(s: ScalarType) -> &'static str {
    match s {
        ScalarType::Bool => "boolean",
        ScalarType::I64 | ScalarType::U64 => "number | bigint",
        ScalarType::I128 | ScalarType::U128 => "bigint",
        _ => "number",
    }
}

fn wasm_ts_scalar_out(s: ScalarType) -> &'static str {
    match s {
        ScalarType::Bool => "boolean",
        ScalarType::I64 | ScalarType::U64 | ScalarType::I128 | ScalarType::U128 => "bigint",
        _ => "number",
    }
}

fn wasm_ts_slice_type(s: ScalarType) -> String {
    let ctor = wasm_typed_array_ctor(s);
    format!("{ctor} | WasmSlice<{ctor}>")
}

fn emit_wasm_index_dts(module: &NirModule, meta: &NormalizedMeta, module_blake3: &str) -> String {
    let cls_name = format!("{}Wasm", meta.pascal_name);
    let mut out = String::with_capacity(4096);
    out.push_str(&format!(
        "// AUTO-GENERATED STRICT TYPESCRIPT DECLARATIONS BY NOESIS BIND v{}\n\
         // Package: {} v{} | Target: wasm32-simd128 | NIR BLAKE3-256: {module_blake3}\n\n\
         export const MODULE_BLAKE3_HEX: string;\n\
         export const PACKAGE_VERSION: string;\n\
         export const WASM_FILENAME: string;\n\n\
         export interface WasmSlice<T extends ArrayBufferView> {{\n\
           readonly ptr: number;\n\
           readonly len: number;\n\
           readonly view: T;\n\
         }}\n\n\
         export interface WasmOwnedHandle {{\n\
           readonly ptr: number;\n\
           readonly len: number;\n\
         }}\n\n\
         export type NoesisResult<T, E> =\n\
           | {{ readonly ok: true; readonly value: T }}\n\
           | {{ readonly ok: false; readonly error: E }};\n\n",
        env!("CARGO_PKG_VERSION"),
        meta.package_name,
        meta.version,
    ));

    for schema in &module.schemas {
        let ro_name = format!("{}SoaView", to_pascal_case(&schema.name));
        let mut_name = format!("{}SoaMutView", to_pascal_case(&schema.name));
        for iface in [&ro_name, &mut_name] {
            out.push_str(&format!("export interface {iface} {{\n"));
            for fld in &schema.fields {
                out.push_str(&format!(
                    "  readonly {}: {};\n",
                    fld.name,
                    wasm_ts_slice_type(fld.ty)
                ));
            }
            out.push_str("}\n\n");
        }
    }

    out.push_str(&format!(
        "export class {cls_name} {{\n\
           readonly instance: WebAssembly.Instance;\n\
           readonly exports: WebAssembly.Exports;\n\
           readonly raw: WebAssembly.Exports;\n\
           readonly memory: WebAssembly.Memory;\n\n\
           constructor(instance: WebAssembly.Instance);\n\
           heapMark(): number;\n\
           restoreHeap(mark: number): void;\n\
           resetHeap(): void;\n\
           alloc(byteLength: number, align?: number): number;\n\n\
           u8View(ptr: number, len: number): Uint8Array;\n\
           i8View(ptr: number, len: number): Int8Array;\n\
           u16View(ptr: number, len: number): Uint16Array;\n\
           i16View(ptr: number, len: number): Int16Array;\n\
           u32View(ptr: number, len: number): Uint32Array;\n\
           i32View(ptr: number, len: number): Int32Array;\n\
           f32View(ptr: number, len: number): Float32Array;\n\
           f64View(ptr: number, len: number): Float64Array;\n\
           u64View(ptr: number, len: number): BigUint64Array;\n\
           i64View(ptr: number, len: number): BigInt64Array;\n\n\
           allocU8(len: number): WasmSlice<Uint8Array>;\n\
           allocI8(len: number): WasmSlice<Int8Array>;\n\
           allocU16(len: number): WasmSlice<Uint16Array>;\n\
           allocI16(len: number): WasmSlice<Int16Array>;\n\
           allocU32(len: number): WasmSlice<Uint32Array>;\n\
           allocI32(len: number): WasmSlice<Int32Array>;\n\
           allocF32(len: number): WasmSlice<Float32Array>;\n\
           allocF64(len: number): WasmSlice<Float64Array>;\n\
           allocU64(len: number): WasmSlice<BigUint64Array>;\n\
           allocI64(len: number): WasmSlice<BigInt64Array>;\n\n"
    ));

    for func in &module.functions {
        let mut params = Vec::new();
        for (i, p) in func.params.iter().enumerate() {
            let ty = match &p.ty {
                NirType::Scalar(s) => wasm_ts_scalar_in(*s).to_string(),
                NirType::RoSlice(s) | NirType::MutSlice(s) => wasm_ts_slice_type(*s),
                NirType::Arena => "Uint8Array | WasmSlice<Uint8Array>".to_string(),
                NirType::SoaRo(sname) => format!("{}SoaView", to_pascal_case(sname)),
                NirType::SoaMut(sname) => format!("{}SoaMutView", to_pascal_case(sname)),
                NirType::Res(ok, err) => format!(
                    "NoesisResult<{}, {}>",
                    wasm_ts_scalar_in(*ok),
                    wasm_ts_scalar_in(*err)
                ),
                NirType::Own(_) => "WasmOwnedHandle".to_string(),
                _ => "unknown".to_string(),
            };
            params.push(format!("arg{i}: {ty}"));
        }
        let ret = match &func.ret_type {
            NirType::Void => "void".to_string(),
            NirType::Scalar(s) => wasm_ts_scalar_out(*s).to_string(),
            NirType::Res(ok, err) => format!(
                "NoesisResult<{}, {}>",
                wasm_ts_scalar_out(*ok),
                wasm_ts_scalar_out(*err)
            ),
            NirType::Own(_) => "WasmOwnedHandle".to_string(),
            _ => "void".to_string(),
        };
        out.push_str(&format!("  {}({}): {ret};\n", func.name, params.join(", ")));
    }

    out.push_str(&format!(
        "}}\n\n\
         export type WasmInput = BufferSource | WebAssembly.Module | string | URL | undefined;\n\
         export function loadModule(\n\
           wasmSource?: WasmInput,\n\
           extraImports?: WebAssembly.Imports\n\
         ): Promise<{cls_name}>;\n\
         export default loadModule;\n"
    ));

    out
}
