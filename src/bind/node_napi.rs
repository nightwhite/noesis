//! Node.js N-API Zero-Copy Native Addon & Strict TypeScript Generator (`noesis bind --lang node`).
//!
//! Emits:
//! - `package.json`
//! - `binding.gyp`
//! - `include/<pkg>.h`
//! - `lib/lib<pkg>.a` (compiled native static archive via LLVM 18)
//! - `src/addon.c` (N-API v8 zero-copy bindings using `napi_get_typedarray_info` /
//!   `napi_get_buffer_info` directly over TypedArrays and Node Buffers)
//! - `index.js` (CommonJS addon loader & module metadata)
//! - `index.d.ts` (strict TypeScript declarations including SoA interfaces & `NoesisResult<T, E>`)

use std::collections::HashMap;

use crate::bind::{
    c_symbol_name, emit_c_header_from_nir, escape_json_str, llvm_build_opts, own_c_type_name,
    probe_llvm_link_needs, record_existing_file, res_c_type_name, to_pascal_case, write_and_record,
    BindArtifactSet, BindError, BindOptions, BindTarget, NormalizedMeta,
};
use crate::nir::ir::{NirFunction, NirModule, NirSchema, NirType};
use crate::nir::llvm::{compile_nir_llvm, CrateType};
use crate::sys::ast::ScalarType;

pub(crate) fn generate_node_napi_package(
    module: &NirModule,
    options: &BindOptions,
    meta: &NormalizedMeta,
) -> Result<BindArtifactSet, BindError> {
    let module_blake3 = module.structural_hash_hex();
    let target = options.native_target.clone();
    let (uses_libm, _uses_libc_alloc) = probe_llvm_link_needs(module, options, target.clone())?;

    let mut files = Vec::new();

    // 1. C header `include/<ident>.h`
    let header_rel = format!("include/{}.h", meta.ident);
    let header_src = emit_c_header_from_nir(module, meta, &module_blake3);
    write_and_record(
        &options.out_dir,
        &header_rel,
        header_src.as_bytes(),
        &mut files,
    )?;

    // 2. Native static archive `lib/lib<ident>.a`
    let static_rel = format!("lib/lib{}.a", meta.ident);
    let static_path = options.out_dir.join(&static_rel);
    let static_opts = llvm_build_opts(options, target, CrateType::Staticlib);
    compile_nir_llvm(module, &static_opts, &static_path)?;
    let static_path = record_existing_file(&options.out_dir, &static_rel, &mut files)?;

    // 3. Zero-copy N-API native C addon `src/addon.c`
    let addon_c = emit_node_addon_c(module, meta, &module_blake3);
    write_and_record(
        &options.out_dir,
        "src/addon.c",
        addon_c.as_bytes(),
        &mut files,
    )?;

    // 4. `binding.gyp`
    let binding_gyp = emit_binding_gyp(meta, uses_libm);
    write_and_record(
        &options.out_dir,
        "binding.gyp",
        binding_gyp.as_bytes(),
        &mut files,
    )?;

    // 5. `index.js`
    let index_js = emit_index_js(module, meta, &module_blake3);
    write_and_record(
        &options.out_dir,
        "index.js",
        index_js.as_bytes(),
        &mut files,
    )?;

    // 6. Strict TypeScript `index.d.ts`
    let index_dts = emit_index_dts(module, meta, &module_blake3);
    write_and_record(
        &options.out_dir,
        "index.d.ts",
        index_dts.as_bytes(),
        &mut files,
    )?;

    // 7. `package.json`
    let pkg_json = emit_package_json(meta, &module_blake3);
    let pkg_path = write_and_record(
        &options.out_dir,
        "package.json",
        pkg_json.as_bytes(),
        &mut files,
    )?;

    Ok(BindArtifactSet {
        target: BindTarget::Node,
        package_name: meta.package_name.clone(),
        normalized_ident: meta.ident.clone(),
        version: meta.version.clone(),
        symbol_prefix: meta.symbol_prefix.clone(),
        module_blake3_hex: module_blake3,
        out_dir: options.out_dir.clone(),
        primary_artifact: pkg_path,
        compiled_artifacts: vec![static_path],
        files,
        exported_functions: module.functions.len(),
        bound_schemas: module.schemas.len(),
    })
}

fn emit_package_json(meta: &NormalizedMeta, module_blake3: &str) -> String {
    format!(
        "{{\n\
           \"name\": \"{name}\",\n\
           \"version\": \"{ver}\",\n\
           \"description\": \"{desc}\",\n\
           \"main\": \"index.js\",\n\
           \"types\": \"index.d.ts\",\n\
           \"gypfile\": true,\n\
           \"license\": \"MIT OR Apache-2.0\",\n\
           \"scripts\": {{\n\
             \"install\": \"node-gyp rebuild\",\n\
             \"build\": \"node-gyp rebuild\"\n\
           }},\n\
           \"files\": [\n\
             \"index.js\",\n\
             \"index.d.ts\",\n\
             \"binding.gyp\",\n\
             \"src/\",\n\
             \"include/\",\n\
             \"lib/\"\n\
           ],\n\
           \"noesis\": {{\n\
             \"generator\": \"noesis-bind/{gen_ver}\",\n\
             \"abi\": \"node-api-v8\",\n\
             \"moduleBlake3\": \"{module_blake3}\",\n\
             \"symbolPrefix\": \"{prefix}\"\n\
           }}\n\
         }}\n",
        name = escape_json_str(&meta.crate_name),
        ver = escape_json_str(&meta.version),
        desc = escape_json_str(&meta.description),
        gen_ver = env!("CARGO_PKG_VERSION"),
        prefix = escape_json_str(&meta.symbol_prefix),
    )
}

fn emit_binding_gyp(meta: &NormalizedMeta, uses_libm: bool) -> String {
    let libm_entry = if uses_libm { ",\n        \"-lm\"" } else { "" };
    format!(
        "{{\n\
           \"targets\": [\n\
             {{\n\
               \"target_name\": \"{ident}\",\n\
               \"sources\": [\n\
                 \"src/addon.c\"\n\
               ],\n\
               \"include_dirs\": [\n\
                 \"include\"\n\
               ],\n\
               \"libraries\": [\n\
                 \"<(module_root_dir)/lib/lib{ident}.a\"{libm_entry}\n\
               ],\n\
               \"defines\": [\n\
                 \"NAPI_VERSION=8\",\n\
                 \"NAPI_DISABLE_CPP_EXCEPTIONS\"\n\
               ]\n\
             }}\n\
           ]\n\
         }}\n",
        ident = meta.ident,
    )
}

fn emit_index_js(module: &NirModule, meta: &NormalizedMeta, module_blake3: &str) -> String {
    let fn_names: Vec<String> = module
        .functions
        .iter()
        .map(|f| format!("\"{}\"", f.name))
        .collect();
    let mut out = format!(
        "\"use strict\";\n\
         // AUTO-GENERATED BY NOESIS BIND v{gen_ver} — DO NOT EDIT BY HAND\n\
         // NIR BLAKE3-256: {module_blake3}\n\n\
         const path = require(\"path\");\n\n\
         const MODULE_BLAKE3_HEX = \"{module_blake3}\";\n\
         const PACKAGE_VERSION = \"{ver}\";\n\
         const EXPORTED_FUNCTIONS = Object.freeze([{fns}]);\n\n\
         function loadNativeAddon() {{\n\
           const candidates = [\n\
             path.join(__dirname, \"build\", \"Release\", \"{ident}.node\"),\n\
             path.join(__dirname, \"build\", \"Debug\", \"{ident}.node\"),\n\
             path.join(__dirname, \"{ident}.node\"),\n\
           ];\n\
           let lastErr = null;\n\
           for (const candidate of candidates) {{\n\
             try {{\n\
               return require(candidate);\n\
             }} catch (err) {{\n\
               lastErr = err;\n\
             }}\n\
           }}\n\
           throw new Error(\n\
             \"Noesis native N-API addon `{ident}.node` is not built yet. Run `npm run build` (node-gyp rebuild).\" +\n\
               (lastErr ? \" Last error: \" + lastErr.message : \"\")\n\
           );\n\
         }}\n\n\
         const native = loadNativeAddon();\n\n\
         module.exports = {{\n\
           MODULE_BLAKE3_HEX,\n\
           PACKAGE_VERSION,\n\
           EXPORTED_FUNCTIONS,\n",
        gen_ver = env!("CARGO_PKG_VERSION"),
        ver = escape_json_str(&meta.version),
        fns = fn_names.join(", "),
        ident = meta.ident,
    );
    for func in &module.functions {
        out.push_str(&format!("  {0}: native.{0},\n", func.name));
    }
    out.push_str("};\n");
    out
}

fn ts_scalar_param_type(s: ScalarType) -> &'static str {
    match s {
        ScalarType::Bool => "boolean",
        ScalarType::I64 | ScalarType::U64 | ScalarType::Usize => "number | bigint",
        ScalarType::I128 | ScalarType::U128 => "bigint",
        _ => "number",
    }
}

fn ts_scalar_ret_type(s: ScalarType) -> &'static str {
    match s {
        ScalarType::Bool => "boolean",
        ScalarType::I64
        | ScalarType::U64
        | ScalarType::Usize
        | ScalarType::I128
        | ScalarType::U128 => "bigint",
        _ => "number",
    }
}

fn ts_typed_array_type(s: ScalarType, allow_buffer: bool) -> &'static str {
    match s {
        ScalarType::I8 => "Int8Array",
        ScalarType::U8 | ScalarType::Bool => {
            if allow_buffer {
                "Uint8Array | Buffer"
            } else {
                "Uint8Array"
            }
        }
        ScalarType::I16 => "Int16Array",
        ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "Uint16Array",
        ScalarType::I32 => "Int32Array",
        ScalarType::U32 => "Uint32Array",
        ScalarType::I64 => "BigInt64Array",
        ScalarType::U64 | ScalarType::Usize => "BigUint64Array",
        ScalarType::F32 => "Float32Array",
        ScalarType::F64 => "Float64Array",
        ScalarType::I128 | ScalarType::U128 => "BigUint64Array",
    }
}

fn ts_soa_interface_name(schema_name: &str, mutable: bool) -> String {
    if mutable {
        format!("{}SoaMutView", to_pascal_case(schema_name))
    } else {
        format!("{}SoaView", to_pascal_case(schema_name))
    }
}

fn emit_index_dts(module: &NirModule, meta: &NormalizedMeta, module_blake3: &str) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str(&format!(
        "// AUTO-GENERATED STRICT TYPESCRIPT DECLARATIONS BY NOESIS BIND v{}\n\
         // Package: {} v{} | NIR BLAKE3-256: {module_blake3}\n\n\
         export const MODULE_BLAKE3_HEX: string;\n\
         export const PACKAGE_VERSION: string;\n\
         export const EXPORTED_FUNCTIONS: readonly string[];\n\n\
         export type NoesisResult<T, E> =\n\
           | {{ readonly ok: true; readonly value: T }}\n\
           | {{ readonly ok: false; readonly error: E }};\n\n",
        env!("CARGO_PKG_VERSION"),
        meta.package_name,
        meta.version,
    ));

    for schema in &module.schemas {
        let ro_iface = ts_soa_interface_name(&schema.name, false);
        let mut_iface = ts_soa_interface_name(&schema.name, true);
        out.push_str(&format!("export interface {ro_iface} {{\n"));
        for fld in &schema.fields {
            out.push_str(&format!(
                "  readonly {}: {};\n",
                fld.name,
                ts_typed_array_type(fld.ty, matches!(fld.ty, ScalarType::U8 | ScalarType::Bool))
            ));
        }
        out.push_str("}\n\n");

        out.push_str(&format!("export interface {mut_iface} {{\n"));
        for fld in &schema.fields {
            out.push_str(&format!(
                "  readonly {}: {};\n",
                fld.name,
                ts_typed_array_type(fld.ty, matches!(fld.ty, ScalarType::U8 | ScalarType::Bool))
            ));
        }
        out.push_str("}\n\n");
    }

    for func in &module.functions {
        let mut params = Vec::new();
        for (i, p) in func.params.iter().enumerate() {
            let pty = match &p.ty {
                NirType::Scalar(s) => ts_scalar_param_type(*s).to_string(),
                NirType::RoSlice(s) | NirType::MutSlice(s) => {
                    ts_typed_array_type(*s, matches!(s, ScalarType::U8 | ScalarType::Bool))
                        .to_string()
                }
                NirType::Arena => "Uint8Array | Buffer".to_string(),
                NirType::SoaRo(sname) => ts_soa_interface_name(sname, false),
                NirType::SoaMut(sname) => ts_soa_interface_name(sname, true),
                NirType::Res(ok, err) => format!(
                    "NoesisResult<{}, {}>",
                    ts_scalar_param_type(*ok),
                    ts_scalar_param_type(*err)
                ),
                NirType::Own(_) => "Uint8Array | Buffer".to_string(),
                _ => "unknown".to_string(),
            };
            params.push(format!("arg{i}: {pty}"));
        }
        let ret = match &func.ret_type {
            NirType::Void => "void".to_string(),
            NirType::Scalar(s) => ts_scalar_ret_type(*s).to_string(),
            NirType::Res(ok, err) => format!(
                "NoesisResult<{}, {}>",
                ts_scalar_ret_type(*ok),
                ts_scalar_ret_type(*err)
            ),
            NirType::Own(_) => "Buffer".to_string(),
            _ => "void".to_string(),
        };
        out.push_str(&format!(
            "export function {}({}): {ret};\n",
            func.name,
            params.join(", ")
        ));
    }

    out
}

fn napi_typedarray_enum(s: ScalarType) -> &'static str {
    match s {
        ScalarType::I8 => "napi_int8_array",
        ScalarType::U8 | ScalarType::Bool => "napi_uint8_array",
        ScalarType::I16 => "napi_int16_array",
        ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "napi_uint16_array",
        ScalarType::I32 => "napi_int32_array",
        ScalarType::U32 => "napi_uint32_array",
        ScalarType::I64 => "napi_bigint64_array",
        ScalarType::U64 => "napi_biguint64_array",
        ScalarType::Usize => "(sizeof(size_t) == 8 ? napi_biguint64_array : napi_uint32_array)",
        ScalarType::F32 => "napi_float32_array",
        ScalarType::F64 => "napi_float64_array",
        ScalarType::I128 | ScalarType::U128 => "napi_biguint64_array",
    }
}

fn napi_slice_len_divisor(s: ScalarType) -> usize {
    match s {
        ScalarType::I128 | ScalarType::U128 => 2, // 2 x u64 per 128-bit element
        _ => 1,
    }
}

fn napi_scalar_extract(s: ScalarType, js_var: &str, c_var: &str) -> String {
    match s {
        ScalarType::Bool => format!(
            "    bool {c_var} = false;\n\
             \x20   if (napi_get_value_bool(env, {js_var}, &{c_var}) != napi_ok) {{\n\
             \x20       napi_throw_type_error(env, NULL, \"expected boolean argument\");\n\
             \x20       return NULL;\n\
             \x20   }}\n"
        ),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => format!(
            "    int32_t _i32_{c_var} = 0;\n\
             \x20   if (napi_get_value_int32(env, {js_var}, &_i32_{c_var}) != napi_ok) {{\n\
             \x20       napi_throw_type_error(env, NULL, \"expected signed integer number\");\n\
             \x20       return NULL;\n\
             \x20   }}\n\
             \x20   {} {c_var} = ({})_i32_{c_var};\n",
            s.c_type(),
            s.c_type()
        ),
        ScalarType::U8 | ScalarType::U16 | ScalarType::U32 | ScalarType::F16 | ScalarType::BF16 => {
            format!(
                "    uint32_t _u32_{c_var} = 0;\n\
                 \x20   if (napi_get_value_uint32(env, {js_var}, &_u32_{c_var}) != napi_ok) {{\n\
                 \x20       napi_throw_type_error(env, NULL, \"expected unsigned integer number\");\n\
                 \x20       return NULL;\n\
                 \x20   }}\n\
                 \x20   {} {c_var} = ({})_u32_{c_var};\n",
                s.c_type(),
                s.c_type()
            )
        }
        ScalarType::F32 => format!(
            "    double _f64_{c_var} = 0.0;\n\
             \x20   if (napi_get_value_double(env, {js_var}, &_f64_{c_var}) != napi_ok) {{\n\
             \x20       napi_throw_type_error(env, NULL, \"expected number argument\");\n\
             \x20       return NULL;\n\
             \x20   }}\n\
             \x20   float {c_var} = (float)_f64_{c_var};\n"
        ),
        ScalarType::F64 => format!(
            "    double {c_var} = 0.0;\n\
             \x20   if (napi_get_value_double(env, {js_var}, &{c_var}) != napi_ok) {{\n\
             \x20       napi_throw_type_error(env, NULL, \"expected number argument\");\n\
             \x20       return NULL;\n\
             \x20   }}\n"
        ),
        ScalarType::I64 => format!(
            "    int64_t {c_var} = 0;\n\
             \x20   if (noesis_napi_get_i64(env, {js_var}, &{c_var}) != napi_ok) {{ return NULL; }}\n"
        ),
        ScalarType::U64 => format!(
            "    uint64_t {c_var} = 0;\n\
             \x20   if (noesis_napi_get_u64(env, {js_var}, &{c_var}) != napi_ok) {{ return NULL; }}\n"
        ),
        ScalarType::Usize => format!(
            "    uint64_t _sz_{c_var} = 0;\n\
             \x20   if (noesis_napi_get_u64(env, {js_var}, &_sz_{c_var}) != napi_ok) {{ return NULL; }}\n\
             \x20   size_t {c_var} = (size_t)_sz_{c_var};\n"
        ),
        ScalarType::I128 => format!(
            "    __int128 {c_var} = 0;\n\
             \x20   if (noesis_napi_get_i128(env, {js_var}, &{c_var}) != napi_ok) {{ return NULL; }}\n"
        ),
        ScalarType::U128 => format!(
            "    unsigned __int128 {c_var} = 0;\n\
             \x20   if (noesis_napi_get_u128(env, {js_var}, &{c_var}) != napi_ok) {{ return NULL; }}\n"
        ),
    }
}

fn napi_scalar_create(s: ScalarType, c_expr: &str, out_var: &str) -> String {
    match s {
        ScalarType::Bool => format!("    napi_get_boolean(env, ({c_expr}), &{out_var});\n"),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => {
            format!("    napi_create_int32(env, (int32_t)({c_expr}), &{out_var});\n")
        }
        ScalarType::U8 | ScalarType::U16 | ScalarType::U32 | ScalarType::F16 | ScalarType::BF16 => {
            format!("    napi_create_uint32(env, (uint32_t)({c_expr}), &{out_var});\n")
        }
        ScalarType::F32 | ScalarType::F64 => {
            format!("    napi_create_double(env, (double)({c_expr}), &{out_var});\n")
        }
        ScalarType::I64 => {
            format!("    napi_create_bigint_int64(env, (int64_t)({c_expr}), &{out_var});\n")
        }
        ScalarType::U64 | ScalarType::Usize => {
            format!("    napi_create_bigint_uint64(env, (uint64_t)({c_expr}), &{out_var});\n")
        }
        ScalarType::I128 => {
            format!("    noesis_napi_create_i128(env, ({c_expr}), &{out_var});\n")
        }
        ScalarType::U128 => {
            format!("    noesis_napi_create_u128(env, ({c_expr}), &{out_var});\n")
        }
    }
}

fn emit_node_addon_c(module: &NirModule, meta: &NormalizedMeta, module_blake3: &str) -> String {
    let schemas: HashMap<&str, &NirSchema> = module
        .schemas
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let mut out = String::with_capacity(8192);

    out.push_str(&format!(
        "/* AUTO-GENERATED ZERO-COPY NODE.JS N-API ADDON BY NOESIS BIND v{} */\n\
         /* Package: {} v{} | NIR BLAKE3-256: {module_blake3} */\n\
         #define NAPI_VERSION 8\n\
         #include <node_api.h>\n\
         #include <stdbool.h>\n\
         #include <stddef.h>\n\
         #include <stdint.h>\n\
         #include <stdlib.h>\n\
         #include \"{ident}.h\"\n\n\
         #ifndef NODE_GYP_MODULE_NAME\n\
         #define NODE_GYP_MODULE_NAME {ident}\n\
         #endif\n\n\
         static napi_status noesis_napi_get_slice(\n\
             napi_env env,\n\
             napi_value val,\n\
             napi_typedarray_type expected_ta,\n\
             int allow_buffer,\n\
             size_t len_divisor,\n\
             void **out_ptr,\n\
             size_t *out_len\n\
         ) {{\n\
             if (allow_buffer) {{\n\
                 bool is_buf = false;\n\
                 if (napi_is_buffer(env, val, &is_buf) == napi_ok && is_buf) {{\n\
                     void *buf_data = NULL;\n\
                     size_t buf_len = 0;\n\
                     if (napi_get_buffer_info(env, val, &buf_data, &buf_len) != napi_ok) {{\n\
                         napi_throw_type_error(env, NULL, \"failed to extract Buffer pointer\");\n\
                         return napi_invalid_arg;\n\
                     }}\n\
                     *out_ptr = buf_data;\n\
                     *out_len = buf_len;\n\
                     return napi_ok;\n\
                 }}\n\
             }}\n\
             bool is_ta = false;\n\
             if (napi_is_typedarray(env, val, &is_ta) != napi_ok || !is_ta) {{\n\
                 napi_throw_type_error(env, NULL, \"expected TypedArray or Buffer for zero-copy slice\");\n\
                 return napi_invalid_arg;\n\
             }}\n\
             napi_typedarray_type actual_ta;\n\
             size_t ta_len = 0;\n\
             void *ta_data = NULL;\n\
             if (napi_get_typedarray_info(env, val, &actual_ta, &ta_len, &ta_data, NULL, NULL) != napi_ok) {{\n\
                 napi_throw_type_error(env, NULL, \"failed to extract TypedArray info\");\n\
                 return napi_invalid_arg;\n\
             }}\n\
             if (actual_ta != expected_ta) {{\n\
                 napi_throw_type_error(env, NULL, \"TypedArray element type mismatch for Noesis kernel\");\n\
                 return napi_invalid_arg;\n\
             }}\n\
             if (len_divisor > 1 && (ta_len % len_divisor) != 0) {{\n\
                 napi_throw_range_error(env, NULL, \"TypedArray length is not aligned to element stride\");\n\
                 return napi_invalid_arg;\n\
             }}\n\
             *out_ptr = ta_data;\n\
             *out_len = ta_len / len_divisor;\n\
             return napi_ok;\n\
         }}\n\n\
         static napi_status noesis_napi_get_u64(napi_env env, napi_value val, uint64_t *out) {{\n\
             napi_valuetype vt;\n\
             if (napi_typeof(env, val, &vt) != napi_ok) return napi_invalid_arg;\n\
             if (vt == napi_bigint) {{\n\
                 bool lossless = false;\n\
                 if (napi_get_value_bigint_uint64(env, val, out, &lossless) != napi_ok || !lossless) {{\n\
                     napi_throw_range_error(env, NULL, \"BigInt out of u64 range\");\n\
                     return napi_invalid_arg;\n\
                 }}\n\
                 return napi_ok;\n\
             }}\n\
             if (vt == napi_number) {{\n\
                 int64_t signed_val = 0;\n\
                 if (napi_get_value_int64(env, val, &signed_val) != napi_ok || signed_val < 0) {{\n\
                     napi_throw_range_error(env, NULL, \"expected non-negative integer for u64/usize\");\n\
                     return napi_invalid_arg;\n\
                 }}\n\
                 *out = (uint64_t)signed_val;\n\
                 return napi_ok;\n\
             }}\n\
             napi_throw_type_error(env, NULL, \"expected number or BigInt for u64/usize\");\n\
             return napi_invalid_arg;\n\
         }}\n\n\
         static napi_status noesis_napi_get_i64(napi_env env, napi_value val, int64_t *out) {{\n\
             napi_valuetype vt;\n\
             if (napi_typeof(env, val, &vt) != napi_ok) return napi_invalid_arg;\n\
             if (vt == napi_bigint) {{\n\
                 bool lossless = false;\n\
                 if (napi_get_value_bigint_int64(env, val, out, &lossless) != napi_ok || !lossless) {{\n\
                     napi_throw_range_error(env, NULL, \"BigInt out of i64 range\");\n\
                     return napi_invalid_arg;\n\
                 }}\n\
                 return napi_ok;\n\
             }}\n\
             if (vt == napi_number) {{\n\
                 if (napi_get_value_int64(env, val, out) != napi_ok) {{\n\
                     napi_throw_type_error(env, NULL, \"expected integer for i64\");\n\
                     return napi_invalid_arg;\n\
                 }}\n\
                 return napi_ok;\n\
             }}\n\
             napi_throw_type_error(env, NULL, \"expected number or BigInt for i64\");\n\
             return napi_invalid_arg;\n\
         }}\n\n\
         static napi_status noesis_napi_get_u128(napi_env env, napi_value val, unsigned __int128 *out) {{\n\
             int sign_bit = 0;\n\
             size_t word_count = 2;\n\
             uint64_t words[2] = {{0, 0}};\n\
             if (napi_get_value_bigint_words(env, val, &sign_bit, &word_count, words) != napi_ok || sign_bit != 0 || word_count > 2) {{\n\
                 napi_throw_range_error(env, NULL, \"expected non-negative BigInt fitting in u128\");\n\
                 return napi_invalid_arg;\n\
             }}\n\
             *out = (((unsigned __int128)words[1]) << 64) | (unsigned __int128)words[0];\n\
             return napi_ok;\n\
         }}\n\n\
         static napi_status noesis_napi_get_i128(napi_env env, napi_value val, __int128 *out) {{\n\
             int sign_bit = 0;\n\
             size_t word_count = 2;\n\
             uint64_t words[2] = {{0, 0}};\n\
             if (napi_get_value_bigint_words(env, val, &sign_bit, &word_count, words) != napi_ok || word_count > 2) {{\n\
                 napi_throw_range_error(env, NULL, \"expected BigInt fitting in i128\");\n\
                 return napi_invalid_arg;\n\
             }}\n\
             unsigned __int128 mag = (((unsigned __int128)words[1]) << 64) | (unsigned __int128)words[0];\n\
             *out = sign_bit ? -((__int128)mag) : (__int128)mag;\n\
             return napi_ok;\n\
         }}\n\n\
         static napi_status noesis_napi_create_u128(napi_env env, unsigned __int128 v, napi_value *out) {{\n\
             uint64_t words[2] = {{ (uint64_t)v, (uint64_t)(v >> 64) }};\n\
             return napi_create_bigint_words(env, 0, 2, words, out);\n\
         }}\n\n\
         static napi_status noesis_napi_create_i128(napi_env env, __int128 v, napi_value *out) {{\n\
             int sign = (v < 0) ? 1 : 0;\n\
             unsigned __int128 mag = sign ? ((unsigned __int128)(-(v + 1)) + 1) : (unsigned __int128)v;\n\
             uint64_t words[2] = {{ (uint64_t)mag, (uint64_t)(mag >> 64) }};\n\
             return napi_create_bigint_words(env, sign, 2, words, out);\n\
         }}\n\n",
        env!("CARGO_PKG_VERSION"),
        meta.package_name,
        meta.version,
        ident = meta.ident,
    ));

    for func in &module.functions {
        emit_napi_wrapper_fn(&mut out, func, &schemas, meta);
    }

    out.push_str("static napi_value noesis_addon_init(napi_env env, napi_value exports) {\n");
    out.push_str(&format!(
        "    napi_value blake3_str = NULL;\n\
         \x20   napi_create_string_utf8(env, \"{module_blake3}\", NAPI_AUTO_LENGTH, &blake3_str);\n\
         \x20   napi_set_named_property(env, exports, \"MODULE_BLAKE3_HEX\", blake3_str);\n\
         \x20   napi_property_descriptor descs[] = {{\n"
    ));
    for func in &module.functions {
        out.push_str(&format!(
            "        {{ \"{0}\", NULL, napi_wrap_{0}, NULL, NULL, NULL, napi_default, NULL }},\n",
            func.name
        ));
    }
    out.push_str(
        "    };\n\
         \x20   napi_define_properties(env, exports, sizeof(descs) / sizeof(descs[0]), descs);\n\
         \x20   return exports;\n\
         }\n\n\
         NAPI_MODULE(NODE_GYP_MODULE_NAME, noesis_addon_init)\n",
    );

    out
}

fn emit_napi_wrapper_fn(
    out: &mut String,
    func: &NirFunction,
    schemas: &HashMap<&str, &NirSchema>,
    meta: &NormalizedMeta,
) {
    let sym = c_symbol_name(&meta.symbol_prefix, &func.name);
    let n = func.params.len();
    out.push_str(&format!(
        "static napi_value napi_wrap_{}(napi_env env, napi_callback_info info) {{\n",
        func.name
    ));
    if n == 0 {
        out.push_str("    (void)info;\n");
    } else {
        out.push_str(&format!(
            "    size_t argc = {n};\n\
             \x20   napi_value argv[{n}];\n\
             \x20   if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok || argc < {n}) {{\n\
             \x20       napi_throw_type_error(env, NULL, \"expected {n} argument(s) for `{}`\");\n\
             \x20       return NULL;\n\
             \x20   }}\n",
            func.name
        ));
    }

    let mut call_args = Vec::new();
    for (i, p) in func.params.iter().enumerate() {
        match &p.ty {
            NirType::Scalar(s) => {
                out.push_str(&napi_scalar_extract(
                    *s,
                    &format!("argv[{i}]"),
                    &format!("c_arg{i}"),
                ));
                call_args.push(format!("c_arg{i}"));
            }
            NirType::RoSlice(s) => {
                let allow_buf = if matches!(s, ScalarType::U8 | ScalarType::Bool) {
                    1
                } else {
                    0
                };
                out.push_str(&format!(
                    "    void *ptr_{i} = NULL;\n\
                     \x20   size_t len_{i} = 0;\n\
                     \x20   if (noesis_napi_get_slice(env, argv[{i}], {ta}, {allow_buf}, {div}, &ptr_{i}, &len_{i}) != napi_ok) {{ return NULL; }}\n",
                    ta = napi_typedarray_enum(*s),
                    div = napi_slice_len_divisor(*s),
                ));
                call_args.push(format!("(const {} *)ptr_{i}, len_{i}", s.c_type()));
            }
            NirType::MutSlice(s) => {
                let allow_buf = if matches!(s, ScalarType::U8 | ScalarType::Bool) {
                    1
                } else {
                    0
                };
                out.push_str(&format!(
                    "    void *ptr_{i} = NULL;\n\
                     \x20   size_t len_{i} = 0;\n\
                     \x20   if (noesis_napi_get_slice(env, argv[{i}], {ta}, {allow_buf}, {div}, &ptr_{i}, &len_{i}) != napi_ok) {{ return NULL; }}\n",
                    ta = napi_typedarray_enum(*s),
                    div = napi_slice_len_divisor(*s),
                ));
                call_args.push(format!("({} *)ptr_{i}, len_{i}", s.c_type()));
            }
            NirType::Arena => {
                out.push_str(&format!(
                    "    void *ptr_{i} = NULL;\n\
                     \x20   size_t len_{i} = 0;\n\
                     \x20   if (noesis_napi_get_slice(env, argv[{i}], napi_uint8_array, 1, 1, &ptr_{i}, &len_{i}) != napi_ok) {{ return NULL; }}\n"
                ));
                call_args.push(format!("(uint8_t *)ptr_{i}, len_{i}"));
            }
            NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
                let const_kw = if matches!(p.ty, NirType::SoaRo(_)) {
                    "const "
                } else {
                    ""
                };
                let schema = schemas[sname.as_str()];
                out.push_str(&format!("    size_t soa_len_{i} = 0;\n"));
                for (ci, fld) in schema.fields.iter().enumerate() {
                    let fname = &fld.name;
                    let allow_buf = if matches!(fld.ty, ScalarType::U8 | ScalarType::Bool) {
                        1
                    } else {
                        0
                    };
                    out.push_str(&format!(
                        "    napi_value col_val_{i}_{fname} = NULL;\n\
                         \x20   if (napi_get_named_property(env, argv[{i}], \"{fname}\", &col_val_{i}_{fname}) != napi_ok) {{\n\
                         \x20       napi_throw_type_error(env, NULL, \"missing SoA column `{sname}.{fname}`\");\n\
                         \x20       return NULL;\n\
                         \x20   }}\n\
                         \x20   void *ptr_{i}_{fname} = NULL;\n\
                         \x20   size_t len_{i}_{fname} = 0;\n\
                         \x20   if (noesis_napi_get_slice(env, col_val_{i}_{fname}, {ta}, {allow_buf}, {div}, &ptr_{i}_{fname}, &len_{i}_{fname}) != napi_ok) {{ return NULL; }}\n",
                        ta = napi_typedarray_enum(fld.ty),
                        div = napi_slice_len_divisor(fld.ty),
                    ));
                    if ci == 0 {
                        out.push_str(&format!("    soa_len_{i} = len_{i}_{fname};\n"));
                    } else {
                        out.push_str(&format!(
                            "    if (len_{i}_{fname} != soa_len_{i}) {{\n\
                             \x20       napi_throw_range_error(env, NULL, \"SoA column `{sname}.{fname}` length mismatch\");\n\
                             \x20       return NULL;\n\
                             \x20   }}\n"
                        ));
                    }
                    call_args.push(format!("({const_kw}{} *)ptr_{i}_{fname}", fld.ty.c_type()));
                }
                call_args.push(format!("soa_len_{i}"));
            }
            NirType::Res(ok, err) => {
                let rty = res_c_type_name(*ok, *err);
                out.push_str(&format!(
                    "    napi_value r_ok_prop_{i} = NULL;\n\
                     \x20   if (napi_get_named_property(env, argv[{i}], \"ok\", &r_ok_prop_{i}) != napi_ok) {{ return NULL; }}\n\
                     \x20   bool r_is_ok_{i} = false;\n\
                     \x20   if (napi_get_value_bool(env, r_ok_prop_{i}, &r_is_ok_{i}) != napi_ok) {{\n\
                     \x20       napi_throw_type_error(env, NULL, \"expected NoesisResult {{ ok: boolean }}\");\n\
                     \x20       return NULL;\n\
                     \x20   }}\n\
                     \x20   {rty} c_arg{i};\n\
                     \x20   c_arg{i}.is_ok = r_is_ok_{i};\n\
                     \x20   c_arg{i}.ok = {ok_zero};\n\
                     \x20   c_arg{i}.err = {err_zero};\n\
                     \x20   if (r_is_ok_{i}) {{\n\
                     \x20       napi_value r_val_{i} = NULL;\n\
                     \x20       napi_get_named_property(env, argv[{i}], \"value\", &r_val_{i});\n",
                    ok_zero = ok.zero_c_literal(),
                    err_zero = err.zero_c_literal(),
                ));
                out.push_str(&napi_scalar_extract(
                    *ok,
                    &format!("r_val_{i}"),
                    &format!("r_ok_v_{i}"),
                ));
                out.push_str(&format!(
                    "        c_arg{i}.ok = r_ok_v_{i};\n\
                     \x20   }} else {{\n\
                     \x20       napi_value r_err_{i} = NULL;\n\
                     \x20       napi_get_named_property(env, argv[{i}], \"error\", &r_err_{i});\n"
                ));
                out.push_str(&napi_scalar_extract(
                    *err,
                    &format!("r_err_{i}"),
                    &format!("r_err_v_{i}"),
                ));
                out.push_str(&format!("        c_arg{i}.err = r_err_v_{i};\n    }}\n"));
                call_args.push(format!("c_arg{i}"));
            }
            NirType::Own(elem) => {
                let oty = own_c_type_name(*elem);
                out.push_str(&format!(
                    "    {oty} c_arg{i} = {{ NULL, 0 }};\n\
                     \x20   (void)argv[{i}];\n"
                ));
                call_args.push(format!("c_arg{i}"));
            }
            _ => {}
        }
    }

    let call_expr = format!("{sym}({})", call_args.join(", "));
    out.push_str("    napi_value js_ret = NULL;\n");
    match &func.ret_type {
        NirType::Void => {
            out.push_str(&format!(
                "    {call_expr};\n\
                 \x20   napi_get_undefined(env, &js_ret);\n"
            ));
        }
        NirType::Scalar(s) => {
            out.push_str(&format!("    {} c_ret = {call_expr};\n", s.c_type()));
            out.push_str(&napi_scalar_create(*s, "c_ret", "js_ret"));
        }
        NirType::Res(ok, err) => {
            let rty = res_c_type_name(*ok, *err);
            out.push_str(&format!(
                "    {rty} c_ret = {call_expr};\n\
                 \x20   napi_create_object(env, &js_ret);\n\
                 \x20   napi_value js_ok_flag = NULL;\n\
                 \x20   napi_get_boolean(env, c_ret.is_ok, &js_ok_flag);\n\
                 \x20   napi_set_named_property(env, js_ret, \"ok\", js_ok_flag);\n\
                 \x20   if (c_ret.is_ok) {{\n\
                 \x20       napi_value js_val = NULL;\n"
            ));
            out.push_str(&napi_scalar_create(*ok, "c_ret.ok", "js_val"));
            out.push_str(
                "        napi_set_named_property(env, js_ret, \"value\", js_val);\n\
                 \x20   } else {\n\
                 \x20       napi_value js_err = NULL;\n",
            );
            out.push_str(&napi_scalar_create(*err, "c_ret.err", "js_err"));
            out.push_str(
                "        napi_set_named_property(env, js_ret, \"error\", js_err);\n    }\n",
            );
        }
        NirType::Own(elem) => {
            let oty = own_c_type_name(*elem);
            out.push_str(&format!(
                "    {oty} c_ret = {call_expr};\n\
                 \x20   napi_create_buffer_copy(env, c_ret.len * sizeof({}), c_ret.ptr, NULL, &js_ret);\n\
                 \x20   if (c_ret.ptr) {{ free(c_ret.ptr); }}\n",
                elem.c_type()
            ));
        }
        _ => {
            out.push_str("    napi_get_undefined(env, &js_ret);\n");
        }
    }
    out.push_str("    return js_ret;\n}\n\n");
}
