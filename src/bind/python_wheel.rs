//! Zero-Copy Python C-ABI / PEP 3118 Buffer-Protocol Package & PEP 427 Wheel Generator
//! (`noesis bind --lang python`).
//!
//! Emits:
//! - `pyproject.toml` (PEP 621 package manifest)
//! - `include/<pkg>.h` (C-ABI header)
//! - `src/_<pkg>_py.c` (CPython C extension using PEP 3118 `PyObject_GetBuffer` + GIL release)
//! - `<pkg>/lib<pkg>.so` (compiled native shared library via LLVM 18)
//! - `<pkg>/__init__.py` (zero-copy `ctypes` + `PyObject_GetBuffer` wrapper accepting
//!   `memoryview`, `bytearray`, `bytes`, `array.array`, and NumPy arrays directly)
//! - `<pkg>/__init__.pyi` & `<pkg>/py.typed` (PEP 484 / PEP 561 typing metadata)
//! - `dist/<pkg>-<version>-py3-none-<platform>.whl` (pure-Rust deterministic PEP 427 ZIP
//!   archive with `METADATA`, `WHEEL`, and `RECORD` SHA-256 digests — zero Cargo deps!)

use std::collections::HashMap;

use crate::bind::{
    base64url_nopad, c_symbol_name, collect_own_types, collect_res_types, emit_c_header_from_nir,
    escape_toml_str, llvm_build_opts, own_c_type_name, probe_llvm_link_needs, record_existing_file,
    res_c_type_name, to_pascal_case, wheel_platform_tag, write_and_record, BindArtifactSet,
    BindError, BindOptions, BindTarget, NormalizedMeta,
};
use crate::nir::ir::{NirFunction, NirModule, NirSchema, NirType};
use crate::nir::llvm::{compile_nir_llvm, CrateType};
use crate::sec_std::compress::crc32;
use crate::sec_std::crypto::sha256;
use crate::sys::ast::ScalarType;

pub(crate) fn generate_python_package(
    module: &NirModule,
    options: &BindOptions,
    meta: &NormalizedMeta,
) -> Result<BindArtifactSet, BindError> {
    let module_blake3 = module.structural_hash_hex();
    let target = options.native_target.clone();
    let (uses_libm, _uses_libc_alloc) = probe_llvm_link_needs(module, options, target.clone())?;
    let platform_tag = wheel_platform_tag(target.triple);
    let wheel_version = normalize_wheel_version(&meta.version);

    let mut files = Vec::new();

    // 1. C header for CPython C extension compilation
    let header_rel = format!("include/{}.h", meta.ident);
    let header_src = emit_c_header_from_nir(module, meta, &module_blake3);
    write_and_record(
        &options.out_dir,
        &header_rel,
        header_src.as_bytes(),
        &mut files,
    )?;

    // 2. Compiled native shared library `<pkg>/lib<pkg>.so`
    let so_rel = format!("{}/lib{}.so", meta.ident, meta.ident);
    let so_path = options.out_dir.join(&so_rel);
    let so_opts = llvm_build_opts(options, target, CrateType::Cdylib);
    compile_nir_llvm(module, &so_opts, &so_path)?;
    let so_path = record_existing_file(&options.out_dir, &so_rel, &mut files)?;
    let so_bytes = std::fs::read(&so_path)
        .map_err(|e| BindError::Io(format!("failed to read `{}`: {e}", so_path.display())))?;

    // 3. `<pkg>/__init__.py` (zero-copy ctypes + PEP 3118 PyObject_GetBuffer wrapper)
    let init_rel = format!("{}/__init__.py", meta.ident);
    let init_py = emit_python_init_py(module, meta, &module_blake3);
    write_and_record(&options.out_dir, &init_rel, init_py.as_bytes(), &mut files)?;

    // 4. `<pkg>/__init__.pyi` (PEP 484 type stubs) & `<pkg>/py.typed`
    let pyi_rel = format!("{}/__init__.pyi", meta.ident);
    let init_pyi = emit_python_stub_pyi(module, meta);
    write_and_record(&options.out_dir, &pyi_rel, init_pyi.as_bytes(), &mut files)?;

    let py_typed_rel = format!("{}/py.typed", meta.ident);
    write_and_record(&options.out_dir, &py_typed_rel, b"", &mut files)?;

    // 5. CPython C extension `src/_<pkg>_py.c`
    let c_ext_rel = format!("src/_{}_py.c", meta.ident);
    let c_ext_src = emit_cpython_ext_c(module, meta, &module_blake3);
    write_and_record(
        &options.out_dir,
        &c_ext_rel,
        c_ext_src.as_bytes(),
        &mut files,
    )?;

    // 6. `pyproject.toml`
    let pyproject = emit_pyproject_toml(meta, &module_blake3, uses_libm);
    write_and_record(
        &options.out_dir,
        "pyproject.toml",
        pyproject.as_bytes(),
        &mut files,
    )?;

    // 7. PEP 427 `.whl` ZIP archive with METADATA, WHEEL, and SHA-256 RECORD
    let dist_info = format!("{}-{}.dist-info", meta.ident, wheel_version);
    let metadata_txt = emit_wheel_metadata(meta, &module_blake3);
    let wheel_txt = emit_wheel_file(platform_tag);

    let mut wheel_entries: Vec<ZipEntry<'_>> = vec![
        ZipEntry {
            name: init_rel.clone(),
            data: init_py.as_bytes(),
            unix_mode: 0o100644,
        },
        ZipEntry {
            name: pyi_rel.clone(),
            data: init_pyi.as_bytes(),
            unix_mode: 0o100644,
        },
        ZipEntry {
            name: so_rel.clone(),
            data: &so_bytes,
            unix_mode: 0o100755,
        },
        ZipEntry {
            name: py_typed_rel.clone(),
            data: b"",
            unix_mode: 0o100644,
        },
        ZipEntry {
            name: format!("{dist_info}/METADATA"),
            data: metadata_txt.as_bytes(),
            unix_mode: 0o100644,
        },
        ZipEntry {
            name: format!("{dist_info}/WHEEL"),
            data: wheel_txt.as_bytes(),
            unix_mode: 0o100644,
        },
    ];
    wheel_entries.sort_by(|a, b| a.name.cmp(&b.name));

    let record_name = format!("{dist_info}/RECORD");
    let record_txt = build_wheel_record(&wheel_entries, &record_name);
    wheel_entries.push(ZipEntry {
        name: record_name,
        data: record_txt.as_bytes(),
        unix_mode: 0o100644,
    });

    let wheel_bytes = build_stored_zip(&wheel_entries)?;
    let wheel_rel = format!(
        "dist/{}-{}-py3-none-{}.whl",
        meta.ident, wheel_version, platform_tag
    );
    let wheel_path = write_and_record(&options.out_dir, &wheel_rel, &wheel_bytes, &mut files)?;

    Ok(BindArtifactSet {
        target: BindTarget::Python,
        package_name: meta.package_name.clone(),
        normalized_ident: meta.ident.clone(),
        version: meta.version.clone(),
        symbol_prefix: meta.symbol_prefix.clone(),
        module_blake3_hex: module_blake3,
        out_dir: options.out_dir.clone(),
        primary_artifact: wheel_path.clone(),
        compiled_artifacts: vec![so_path, wheel_path],
        files,
        exported_functions: module.functions.len(),
        bound_schemas: module.schemas.len(),
    })
}

fn normalize_wheel_version(version: &str) -> String {
    version.replace(['-', '+'], ".")
}

fn emit_pyproject_toml(meta: &NormalizedMeta, module_blake3: &str, uses_libm: bool) -> String {
    let extra_libs = if uses_libm {
        "libraries = [\"m\"]\n"
    } else {
        ""
    };
    format!(
        "# AUTO-GENERATED BY NOESIS BIND v{ver}\n\
         # NIR BLAKE3-256: {module_blake3}\n\
         [build-system]\n\
         requires = [\"setuptools>=64\"]\n\
         build-backend = \"setuptools.build_meta\"\n\n\
         [project]\n\
         name = \"{pkg}\"\n\
         version = \"{pkg_ver}\"\n\
         description = \"{desc}\"\n\
         requires-python = \">=3.9\"\n\
         license = {{ text = \"MIT OR Apache-2.0\" }}\n\n\
         [tool.setuptools]\n\
         packages = [\"{ident}\"]\n\n\
         [tool.setuptools.package-data]\n\
         {ident} = [\"lib{ident}.so\", \"py.typed\", \"__init__.pyi\"]\n\n\
         [tool.noesis]\n\
         module_blake3 = \"{module_blake3}\"\n\
         symbol_prefix = \"{prefix}\"\n\
         c_extension = \"src/_{ident}_py.c\"\n\
         {extra_libs}",
        ver = env!("CARGO_PKG_VERSION"),
        pkg = escape_toml_str(&meta.package_name),
        pkg_ver = escape_toml_str(&meta.version),
        desc = escape_toml_str(&meta.description),
        ident = meta.ident,
        prefix = escape_toml_str(&meta.symbol_prefix),
    )
}

fn emit_wheel_metadata(meta: &NormalizedMeta, module_blake3: &str) -> String {
    format!(
        "Metadata-Version: 2.1\n\
         Name: {name}\n\
         Version: {ver}\n\
         Summary: {desc}\n\
         Requires-Python: >=3.9\n\n\
         Zero-copy native Python bindings generated by Noesis.\n\
         NIR BLAKE3-256: {module_blake3}\n",
        name = meta.package_name,
        ver = meta.version,
        desc = meta.description,
    )
}

fn emit_wheel_file(platform_tag: &str) -> String {
    format!(
        "Wheel-Version: 1.0\n\
         Generator: noesis-bind ({ver})\n\
         Root-Is-Purelib: false\n\
         Tag: py3-none-{platform_tag}\n",
        ver = env!("CARGO_PKG_VERSION"),
    )
}

fn build_wheel_record(entries: &[ZipEntry<'_>], record_name: &str) -> String {
    let mut out = String::new();
    for entry in entries {
        let digest = sha256(entry.data);
        let b64 = base64url_nopad(&digest);
        out.push_str(&format!(
            "{},sha256={b64},{}\n",
            entry.name,
            entry.data.len()
        ));
    }
    // PEP 427: RECORD itself is listed with an empty hash and empty size.
    out.push_str(&format!("{record_name},,\n"));
    out
}

fn py_ctypes_scalar(s: ScalarType) -> &'static str {
    match s {
        ScalarType::I8 => "ctypes.c_int8",
        ScalarType::I16 => "ctypes.c_int16",
        ScalarType::I32 => "ctypes.c_int32",
        ScalarType::I64 => "ctypes.c_int64",
        ScalarType::I128 => "_NoesisI128",
        ScalarType::U8 => "ctypes.c_uint8",
        ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "ctypes.c_uint16",
        ScalarType::U32 => "ctypes.c_uint32",
        ScalarType::U64 => "ctypes.c_uint64",
        ScalarType::U128 => "_NoesisU128",
        ScalarType::Usize => "ctypes.c_size_t",
        ScalarType::F32 => "ctypes.c_float",
        ScalarType::F64 => "ctypes.c_double",
        ScalarType::Bool => "ctypes.c_bool",
    }
}

fn py_elem_size_expr(s: ScalarType) -> &'static str {
    match s {
        ScalarType::I8 | ScalarType::U8 | ScalarType::Bool => "1",
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "2",
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => "4",
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => "8",
        ScalarType::I128 | ScalarType::U128 => "16",
        ScalarType::Usize => "ctypes.sizeof(ctypes.c_size_t)",
    }
}

fn py_scalar_in_expr(s: ScalarType, var: &str) -> String {
    match s {
        ScalarType::Bool => format!("bool({var})"),
        ScalarType::F32 | ScalarType::F64 => format!("float({var})"),
        ScalarType::I128 => format!("_NoesisI128.from_int(int({var}))"),
        ScalarType::U128 => format!("_NoesisU128.from_int(int({var}))"),
        _ => format!("int({var})"),
    }
}

fn py_scalar_out_expr(s: ScalarType, var: &str) -> String {
    match s {
        ScalarType::Bool => format!("bool({var})"),
        ScalarType::F32 | ScalarType::F64 => format!("float({var})"),
        ScalarType::I128 | ScalarType::U128 => format!("{var}.to_int()"),
        _ => format!("int({var})"),
    }
}

fn py_res_ctype_name(ok: ScalarType, err: ScalarType) -> String {
    format!("_NoesisRes_{}_{}", ok.name(), err.name())
}

fn py_own_ctype_name(elem: ScalarType) -> String {
    format!("_NoesisOwn_{}", elem.name())
}

fn py_soa_class_name(schema_name: &str, mutable: bool) -> String {
    if mutable {
        format!("{}SoaMutView", to_pascal_case(schema_name))
    } else {
        format!("{}SoaView", to_pascal_case(schema_name))
    }
}

fn py_type_annotation(ty: &NirType) -> String {
    match ty {
        NirType::Void => "None".to_string(),
        NirType::Scalar(s) => match s {
            ScalarType::Bool => "bool".to_string(),
            ScalarType::F32 | ScalarType::F64 => "float".to_string(),
            _ => "int".to_string(),
        },
        NirType::RoSlice(_) => "BufferLike".to_string(),
        NirType::MutSlice(_) | NirType::Arena => "WritableBufferLike".to_string(),
        NirType::Res(ok, err) => format!(
            "NoesisResult[{}, {}]",
            py_type_annotation(&NirType::Scalar(*ok)),
            py_type_annotation(&NirType::Scalar(*err))
        ),
        NirType::Own(_) => "NoesisOwnedBuffer".to_string(),
        NirType::SoaRo(s) => format!("{} | dict[str, BufferLike]", py_soa_class_name(s, false)),
        NirType::SoaMut(s) => {
            format!(
                "{} | dict[str, WritableBufferLike]",
                py_soa_class_name(s, true)
            )
        }
        _ => "Any".to_string(),
    }
}

fn emit_python_init_py(module: &NirModule, meta: &NormalizedMeta, module_blake3: &str) -> String {
    let schemas: HashMap<&str, &NirSchema> = module
        .schemas
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let res_types = collect_res_types(module);
    let own_types = collect_own_types(module);

    let mut out = String::with_capacity(8192);
    out.push_str(&format!(
        "\"\"\"Zero-copy Python C-ABI / PEP 3118 buffer-protocol bindings for `{}` v{}.\"\"\"\n\
# AUTO-GENERATED BY NOESIS BIND v{} — DO NOT EDIT BY HAND\n\
# NIR BLAKE3-256: {module_blake3}\n\n\
from __future__ import annotations\n\n\
import ctypes\n\
import ctypes.util\n\
from pathlib import Path\n\
from typing import Any, Generic, TypeVar\n\n\
MODULE_BLAKE3_HEX: str = \"{module_blake3}\"\n\
PACKAGE_VERSION: str = \"{}\"\n\n",
        meta.package_name,
        meta.version,
        env!("CARGO_PKG_VERSION"),
        escape_toml_str(&meta.version),
    ));

    out.push_str(
        r#"_T = TypeVar("_T")
_E = TypeVar("_E")

_PYBUF_CONTIG_RO = 0x0008
_PYBUF_CONTIG = 0x0009


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


_py_get_buffer = ctypes.pythonapi.PyObject_GetBuffer
_py_get_buffer.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
_py_get_buffer.restype = ctypes.c_int

_py_release_buffer = ctypes.pythonapi.PyBuffer_Release
_py_release_buffer.argtypes = [ctypes.POINTER(_PyBuffer)]
_py_release_buffer.restype = None


def _acquire_zero_copy(
    obj: Any, elem_size: int, writable: bool, held: list[_PyBuffer]
) -> tuple[int | None, int]:
    """Acquires a direct zero-copy pointer & element length via PEP 3118."""
    pb = _PyBuffer()
    flags = _PYBUF_CONTIG if writable else _PYBUF_CONTIG_RO
    rc = _py_get_buffer(obj, ctypes.byref(pb), flags)
    if rc != 0:
        raise TypeError("object does not expose a compatible contiguous PEP 3118 buffer")
    held.append(pb)
    nbytes = int(pb.len)
    if nbytes % elem_size != 0:
        raise ValueError(
            f"buffer byte length {nbytes} is not a multiple of element size {elem_size}"
        )
    count = nbytes // elem_size
    return (pb.buf if count > 0 else None, count)


def _release_all(held: list[_PyBuffer]) -> None:
    for pb in reversed(held):
        _py_release_buffer(ctypes.byref(pb))


class _NoesisI128(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_int64)]

    @classmethod
    def from_int(cls, val: int) -> "_NoesisI128":
        lo = val & 0xFFFFFFFFFFFFFFFF
        hi = val >> 64
        return cls(lo=lo, hi=hi)

    def to_int(self) -> int:
        return (int(self.hi) << 64) | int(self.lo)


class _NoesisU128(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]

    @classmethod
    def from_int(cls, val: int) -> "_NoesisU128":
        lo = val & 0xFFFFFFFFFFFFFFFF
        hi = (val >> 64) & 0xFFFFFFFFFFFFFFFF
        return cls(lo=lo, hi=hi)

    def to_int(self) -> int:
        return (int(self.hi) << 64) | int(self.lo)


class NoesisResult(Generic[_T, _E]):
    """Algebraic result returned by Noesis `res<T, E>` kernels."""

    __slots__ = ("is_ok", "ok", "err")

    def __init__(self, is_ok: bool, ok: _T, err: _E) -> None:
        self.is_ok = bool(is_ok)
        self.ok = ok
        self.err = err

    def unwrap(self) -> _T:
        if self.is_ok:
            return self.ok
        raise RuntimeError(f"NoesisResult Err({self.err!r})")

    def unwrap_err(self) -> _E:
        if not self.is_ok:
            return self.err
        raise RuntimeError(f"NoesisResult Ok({self.ok!r})")

    def __repr__(self) -> str:
        return f"Ok({self.ok!r})" if self.is_ok else f"Err({self.err!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NoesisResult):
            return False
        return self.is_ok == other.is_ok and (
            self.ok == other.ok if self.is_ok else self.err == other.err
        )


"#,
    );

    if !own_types.is_empty() {
        out.push_str(
            r#"_libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
_libc.free.argtypes = [ctypes.c_void_p]
_libc.free.restype = None


class NoesisOwnedBuffer:
    """RAII wrapper over a linear Noesis `own<T>` heap allocation."""

    def __init__(self, ptr: int | None, length: int, elem_size: int) -> None:
        self._ptr = ptr
        self._len = int(length)
        self._elem_size = int(elem_size)

    def __len__(self) -> int:
        return self._len

    def as_bytes(self) -> bytes:
        if not self._ptr or self._len == 0:
            return b""
        return ctypes.string_at(self._ptr, self._len * self._elem_size)

    def close(self) -> None:
        if self._ptr:
            _libc.free(self._ptr)
            self._ptr = None
            self._len = 0

    def __enter__(self) -> "NoesisOwnedBuffer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


"#,
        );
    }

    // ctypes Structures for `res<T, E>` and `own<T>`
    for &(ok, err) in &res_types {
        let cname = py_res_ctype_name(ok, err);
        out.push_str(&format!(
            "class {cname}(ctypes.Structure):\n    _fields_ = [\n        (\"is_ok\", ctypes.c_bool),\n        (\"ok\", {}),\n        (\"err\", {}),\n    ]\n\n",
            py_ctypes_scalar(ok),
            py_ctypes_scalar(err),
        ));
    }

    for &elem in &own_types {
        let cname = py_own_ctype_name(elem);
        out.push_str(&format!(
            "class {cname}(ctypes.Structure):\n    _fields_ = [(\"ptr\", ctypes.c_void_p), (\"len\", ctypes.c_size_t)]\n\n"
        ));
    }

    // Typed SoA view classes
    for schema in &module.schemas {
        for mutable in [false, true] {
            let cls_name = py_soa_class_name(&schema.name, mutable);
            let slots: Vec<String> = schema
                .fields
                .iter()
                .map(|f| format!("\"{}\"", f.name))
                .collect();
            let init_args: Vec<String> = schema
                .fields
                .iter()
                .map(|f| format!("{}: Any", f.name))
                .collect();
            out.push_str(&format!(
                "class {cls_name}:\n    __slots__ = ({},)\n    def __init__(self, {}) -> None:\n",
                slots.join(", "),
                init_args.join(", ")
            ));
            for fld in &schema.fields {
                out.push_str(&format!("        self.{0} = {0}\n", fld.name));
            }
            out.push('\n');
        }
    }

    // Load native `.so` library located alongside `__init__.py`
    out.push_str(&format!(
        "_LIB_PATH = Path(__file__).resolve().parent / \"lib{}.so\"\n_LIB = ctypes.CDLL(str(_LIB_PATH))\n\n",
        meta.ident
    ));

    // Configure argtypes & restype and emit zero-copy Python wrapper functions
    let mut exported_names = vec![
        "\"MODULE_BLAKE3_HEX\"".to_string(),
        "\"PACKAGE_VERSION\"".to_string(),
        "\"NoesisResult\"".to_string(),
    ];
    if !own_types.is_empty() {
        exported_names.push("\"NoesisOwnedBuffer\"".to_string());
    }
    for schema in &module.schemas {
        exported_names.push(format!("\"{}\"", py_soa_class_name(&schema.name, false)));
        exported_names.push(format!("\"{}\"", py_soa_class_name(&schema.name, true)));
    }

    for func in &module.functions {
        exported_names.push(format!("\"{}\"", func.name));
        let sym = c_symbol_name(&meta.symbol_prefix, &func.name);
        let mut argtypes = Vec::new();
        for p in &func.params {
            match &p.ty {
                NirType::Scalar(s) => argtypes.push(py_ctypes_scalar(*s).to_string()),
                NirType::Res(ok, err) => argtypes.push(py_res_ctype_name(*ok, *err)),
                NirType::Own(elem) => argtypes.push(py_own_ctype_name(*elem)),
                NirType::RoSlice(_) | NirType::MutSlice(_) | NirType::Arena => {
                    argtypes.push("ctypes.c_void_p".to_string());
                    argtypes.push("ctypes.c_size_t".to_string());
                }
                NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
                    let schema = schemas[sname.as_str()];
                    for _ in &schema.fields {
                        argtypes.push("ctypes.c_void_p".to_string());
                    }
                    argtypes.push("ctypes.c_size_t".to_string());
                }
                _ => {}
            }
        }
        let restype = match &func.ret_type {
            NirType::Void => "None".to_string(),
            NirType::Scalar(s) => py_ctypes_scalar(*s).to_string(),
            NirType::Res(ok, err) => py_res_ctype_name(*ok, *err),
            NirType::Own(elem) => py_own_ctype_name(*elem),
            _ => "None".to_string(),
        };

        out.push_str(&format!(
            "_fn_{name} = _LIB.{sym}\n_fn_{name}.argtypes = [{args}]\n_fn_{name}.restype = {restype}\n\n",
            name = func.name,
            args = argtypes.join(", "),
        ));

        let py_params: Vec<String> = func
            .params
            .iter()
            .enumerate()
            .map(|(i, _)| format!("arg{i}: Any"))
            .collect();
        out.push_str(&format!(
            "def {name}({params}) -> Any:\n    \"\"\"Zero-copy invocation of Noesis native kernel `{sym}`.\"\"\"\n    _held: list[_PyBuffer] = []\n    try:\n",
            name = func.name,
            params = py_params.join(", ")
        ));

        let mut call_args = Vec::new();
        for (i, p) in func.params.iter().enumerate() {
            match &p.ty {
                NirType::Scalar(s) => {
                    call_args.push(py_scalar_in_expr(*s, &format!("arg{i}")));
                }
                NirType::RoSlice(s) => {
                    out.push_str(&format!(
                        "        _p{i}, _l{i} = _acquire_zero_copy(arg{i}, {}, False, _held)\n",
                        py_elem_size_expr(*s)
                    ));
                    call_args.push(format!("_p{i}, _l{i}"));
                }
                NirType::MutSlice(s) => {
                    out.push_str(&format!(
                        "        _p{i}, _l{i} = _acquire_zero_copy(arg{i}, {}, True, _held)\n",
                        py_elem_size_expr(*s)
                    ));
                    call_args.push(format!("_p{i}, _l{i}"));
                }
                NirType::Arena => {
                    out.push_str(&format!(
                        "        _p{i}, _l{i} = _acquire_zero_copy(arg{i}, 1, True, _held)\n"
                    ));
                    call_args.push(format!("_p{i}, _l{i}"));
                }
                NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
                    let writable = matches!(p.ty, NirType::SoaMut(_));
                    let w_str = if writable { "True" } else { "False" };
                    let schema = schemas[sname.as_str()];
                    out.push_str(&format!("        _soa_len_{i}: int | None = None\n"));
                    for fld in &schema.fields {
                        let fname = &fld.name;
                        let esz = py_elem_size_expr(fld.ty);
                        out.push_str(&format!(
                            "        _col_{i}_{fname} = arg{i}[\"{fname}\"] if isinstance(arg{i}, dict) else getattr(arg{i}, \"{fname}\")\n"
                        ));
                        out.push_str(&format!(
                            "        _p_{i}_{fname}, _l_{i}_{fname} = _acquire_zero_copy(_col_{i}_{fname}, {esz}, {w_str}, _held)\n"
                        ));
                        out.push_str(&format!(
                            "        if _soa_len_{i} is None:\n            _soa_len_{i} = _l_{i}_{fname}\n"
                        ));
                        out.push_str(&format!(
                            "        elif _l_{i}_{fname} != _soa_len_{i}:\n            raise ValueError(f\"SoA column `{sname}.{fname}` length mismatch: expected {{_soa_len_{i}}}, got {{_l_{i}_{fname}}}\")\n"
                        ));
                        call_args.push(format!("_p_{i}_{}", fld.name));
                    }
                    call_args.push(format!("int(_soa_len_{i} or 0)"));
                }
                NirType::Res(ok, err) => {
                    let cname = py_res_ctype_name(*ok, *err);
                    out.push_str(&format!(
                        "        if isinstance(arg{i}, NoesisResult):\n            _r{i} = {cname}(is_ok=bool(arg{i}.is_ok), ok={ok_v}, err={err_v})\n        else:\n            raise TypeError(\"expected NoesisResult for `res<T, E>` parameter\")\n",
                        ok_v = py_scalar_in_expr(*ok, &format!("arg{i}.ok")),
                        err_v = py_scalar_in_expr(*err, &format!("arg{i}.err")),
                    ));
                    call_args.push(format!("_r{i}"));
                }
                NirType::Own(elem) => {
                    let cname = py_own_ctype_name(*elem);
                    out.push_str(&format!(
                        "        if not isinstance(arg{i}, NoesisOwnedBuffer):\n            raise TypeError(\"expected NoesisOwnedBuffer for `own<T>` parameter\")\n        _o{i} = {cname}(ptr=arg{i}._ptr, len=arg{i}._len)\n        arg{i}._ptr = None\n        arg{i}._len = 0\n"
                    ));
                    call_args.push(format!("_o{i}"));
                }
                _ => {}
            }
        }

        let call = format!("_fn_{}({})", func.name, call_args.join(", "));
        match &func.ret_type {
            NirType::Void => {
                out.push_str(&format!("        {call}\n        return None\n"));
            }
            NirType::Scalar(s) => {
                out.push_str(&format!(
                    "        _raw = {call}\n        return {}\n",
                    py_scalar_out_expr(*s, "_raw")
                ));
            }
            NirType::Res(ok, err) => {
                out.push_str(&format!(
                    "        _raw = {call}\n        return NoesisResult(bool(_raw.is_ok), {}, {})\n",
                    py_scalar_out_expr(*ok, "_raw.ok"),
                    py_scalar_out_expr(*err, "_raw.err"),
                ));
            }
            NirType::Own(elem) => {
                out.push_str(&format!(
                    "        _raw = {call}\n        return NoesisOwnedBuffer(_raw.ptr, int(_raw.len), {})\n",
                    py_elem_size_expr(*elem)
                ));
            }
            _ => {
                out.push_str(&format!("        {call}\n        return None\n"));
            }
        }

        out.push_str("    finally:\n        _release_all(_held)\n\n");
    }

    out.push_str(&format!("__all__ = [{}]\n", exported_names.join(", ")));
    out
}

fn emit_python_stub_pyi(module: &NirModule, meta: &NormalizedMeta) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Type stubs for Noesis package `{}` v{}\n",
        meta.package_name, meta.version
    ));
    out.push_str(
        r#"from typing import Any, Generic, TypeVar

BufferLike = bytes | bytearray | memoryview | Any
WritableBufferLike = bytearray | memoryview | Any

_T = TypeVar("_T")
_E = TypeVar("_E")

MODULE_BLAKE3_HEX: str
PACKAGE_VERSION: str


class NoesisResult(Generic[_T, _E]):
    is_ok: bool
    ok: _T
    err: _E
    def __init__(self, is_ok: bool, ok: _T, err: _E) -> None: ...
    def unwrap(self) -> _T: ...
    def unwrap_err(self) -> _E: ...

"#,
    );

    if !collect_own_types(module).is_empty() {
        out.push_str(
            r#"class NoesisOwnedBuffer:
    def __len__(self) -> int: ...
    def as_bytes(self) -> bytes: ...
    def close(self) -> None: ...
    def __enter__(self) -> NoesisOwnedBuffer: ...
    def __exit__(self, *exc: Any) -> None: ...

"#,
        );
    }

    for schema in &module.schemas {
        for mutable in [false, true] {
            let cls = py_soa_class_name(&schema.name, mutable);
            let col_ty = if mutable {
                "WritableBufferLike"
            } else {
                "BufferLike"
            };
            let args: Vec<String> = schema
                .fields
                .iter()
                .map(|f| format!("{}: {col_ty}", f.name))
                .collect();
            out.push_str(&format!("class {cls}:\n"));
            for fld in &schema.fields {
                out.push_str(&format!("    {}: {col_ty}\n", fld.name));
            }
            out.push_str(&format!(
                "    def __init__(self, {}) -> None: ...\n\n",
                args.join(", ")
            ));
        }
    }

    for func in &module.functions {
        let params: Vec<String> = func
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| format!("arg{i}: {}", py_type_annotation(&p.ty)))
            .collect();
        out.push_str(&format!(
            "def {}({}) -> {}: ...\n",
            func.name,
            params.join(", "),
            py_type_annotation(&func.ret_type)
        ));
    }
    out
}

fn cpython_scalar_parse(s: ScalarType, py_var: &str, c_var: &str, label: &str) -> String {
    match s {
        ScalarType::Bool => format!(
            "    int _b_{c_var} = PyObject_IsTrue({py_var});\n\
             \x20   if (_b_{c_var} < 0) {{ goto {label}; }}\n\
             \x20   bool {c_var} = (_b_{c_var} != 0);\n"
        ),
        ScalarType::F32 => format!(
            "    double _d_{c_var} = PyFloat_AsDouble({py_var});\n\
             \x20   if (_d_{c_var} == -1.0 && PyErr_Occurred()) {{ goto {label}; }}\n\
             \x20   float {c_var} = (float)_d_{c_var};\n"
        ),
        ScalarType::F64 => format!(
            "    double {c_var} = PyFloat_AsDouble({py_var});\n\
             \x20   if ({c_var} == -1.0 && PyErr_Occurred()) {{ goto {label}; }}\n"
        ),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => format!(
            "    long long _ll_{c_var} = PyLong_AsLongLong({py_var});\n\
             \x20   if (_ll_{c_var} == -1LL && PyErr_Occurred()) {{ goto {label}; }}\n\
             \x20   {} {c_var} = ({})_ll_{c_var};\n",
            s.c_type(),
            s.c_type()
        ),
        ScalarType::U8
        | ScalarType::U16
        | ScalarType::U32
        | ScalarType::U64
        | ScalarType::Usize
        | ScalarType::F16
        | ScalarType::BF16 => format!(
            "    unsigned long long _ull_{c_var} = PyLong_AsUnsignedLongLong({py_var});\n\
             \x20   if (_ull_{c_var} == (unsigned long long)-1 && PyErr_Occurred()) {{ goto {label}; }}\n\
             \x20   {} {c_var} = ({})_ull_{c_var};\n",
            s.c_type(),
            s.c_type()
        ),
        ScalarType::I128 => format!(
            "    __int128 {c_var} = 0;\n\
             \x20   if (noesis_py_to_i128({py_var}, &{c_var}) != 0) {{ goto {label}; }}\n"
        ),
        ScalarType::U128 => format!(
            "    unsigned __int128 {c_var} = 0;\n\
             \x20   if (noesis_py_to_u128({py_var}, &{c_var}) != 0) {{ goto {label}; }}\n"
        ),
    }
}

fn cpython_scalar_build(s: ScalarType, expr: &str) -> String {
    match s {
        ScalarType::Bool => format!("PyBool_FromLong(({expr}) ? 1L : 0L)"),
        ScalarType::F32 | ScalarType::F64 => format!("PyFloat_FromDouble((double)({expr}))"),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
            format!("PyLong_FromLongLong((long long)({expr}))")
        }
        ScalarType::U8
        | ScalarType::U16
        | ScalarType::U32
        | ScalarType::U64
        | ScalarType::Usize
        | ScalarType::F16
        | ScalarType::BF16 => format!("PyLong_FromUnsignedLongLong((unsigned long long)({expr}))"),
        ScalarType::I128 => format!("noesis_py_from_i128({expr})"),
        ScalarType::U128 => format!("noesis_py_from_u128({expr})"),
    }
}

fn emit_cpython_ext_c(module: &NirModule, meta: &NormalizedMeta, module_blake3: &str) -> String {
    let schemas: HashMap<&str, &NirSchema> = module
        .schemas
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let mut out = String::with_capacity(8192);

    out.push_str(&format!(
        "/* AUTO-GENERATED CPython PEP 3118 ZERO-COPY C EXTENSION BY NOESIS BIND v{} */\n\
         /* Package: {} v{} | NIR BLAKE3-256: {module_blake3} */\n\
         #define PY_SSIZE_T_CLEAN\n\
         #include <Python.h>\n\
         #include <stdbool.h>\n\
         #include <stddef.h>\n\
         #include <stdint.h>\n\
         #include \"{}.h\"\n\n\
         static int noesis_acquire_buf(PyObject *obj, Py_buffer *view, size_t elem_size, int writable, size_t *out_len) {{\n\
             int flags = writable ? PyBUF_CONTIG : PyBUF_CONTIG_RO;\n\
             if (PyObject_GetBuffer(obj, view, flags) != 0) {{\n\
                 return -1;\n\
             }}\n\
             if ((size_t)view->len % elem_size != 0) {{\n\
                 PyBuffer_Release(view);\n\
                 PyErr_SetString(PyExc_ValueError, \"buffer byte length is not a multiple of element size\");\n\
                 return -1;\n\
             }}\n\
             *out_len = (size_t)view->len / elem_size;\n\
             return 0;\n\
         }}\n\n\
         static int noesis_py_to_u128(PyObject *obj, unsigned __int128 *out) {{\n\
             PyObject *lo_shift = PyLong_FromLong(64);\n\
             if (!lo_shift) return -1;\n\
             PyObject *hi_obj = PyNumber_Rshift(obj, lo_shift);\n\
             Py_DECREF(lo_shift);\n\
             if (!hi_obj) return -1;\n\
             unsigned long long hi = PyLong_AsUnsignedLongLong(hi_obj);\n\
             Py_DECREF(hi_obj);\n\
             if (hi == (unsigned long long)-1 && PyErr_Occurred()) return -1;\n\
             PyObject *mask = PyLong_FromUnsignedLongLong(0xFFFFFFFFFFFFFFFFULL);\n\
             if (!mask) return -1;\n\
             PyObject *lo_obj = PyNumber_And(obj, mask);\n\
             Py_DECREF(mask);\n\
             if (!lo_obj) return -1;\n\
             unsigned long long lo = PyLong_AsUnsignedLongLong(lo_obj);\n\
             Py_DECREF(lo_obj);\n\
             if (lo == (unsigned long long)-1 && PyErr_Occurred()) return -1;\n\
             *out = (((unsigned __int128)hi) << 64) | (unsigned __int128)lo;\n\
             return 0;\n\
         }}\n\n\
         static int noesis_py_to_i128(PyObject *obj, __int128 *out) {{\n\
             unsigned __int128 u = 0;\n\
             PyObject *zero = PyLong_FromLong(0);\n\
             if (!zero) return -1;\n\
             int neg = PyObject_RichCompareBool(obj, zero, Py_LT);\n\
             Py_DECREF(zero);\n\
             if (neg < 0) return -1;\n\
             PyObject *abs_obj = neg ? PyNumber_Negative(obj) : Py_NewRef(obj);\n\
             if (!abs_obj) return -1;\n\
             int rc = noesis_py_to_u128(abs_obj, &u);\n\
             Py_DECREF(abs_obj);\n\
             if (rc != 0) return -1;\n\
             *out = neg ? -((__int128)u) : (__int128)u;\n\
             return 0;\n\
         }}\n\n\
         static PyObject *noesis_py_from_u128(unsigned __int128 v) {{\n\
             PyObject *hi = PyLong_FromUnsignedLongLong((unsigned long long)(v >> 64));\n\
             PyObject *lo = PyLong_FromUnsignedLongLong((unsigned long long)v);\n\
             PyObject *sh = PyLong_FromLong(64);\n\
             if (!hi || !lo || !sh) {{ Py_XDECREF(hi); Py_XDECREF(lo); Py_XDECREF(sh); return NULL; }}\n\
             PyObject *hi_s = PyNumber_Lshift(hi, sh);\n\
             Py_DECREF(hi); Py_DECREF(sh);\n\
             if (!hi_s) {{ Py_DECREF(lo); return NULL; }}\n\
             PyObject *res = PyNumber_Or(hi_s, lo);\n\
             Py_DECREF(hi_s); Py_DECREF(lo);\n\
             return res;\n\
         }}\n\n\
         static PyObject *noesis_py_from_i128(__int128 v) {{\n\
             if (v < 0) {{\n\
                 PyObject *pos = noesis_py_from_u128((unsigned __int128)(-(v + 1)) + 1);\n\
                 if (!pos) return NULL;\n\
                 PyObject *neg = PyNumber_Negative(pos);\n\
                 Py_DECREF(pos);\n\
                 return neg;\n\
             }}\n\
             return noesis_py_from_u128((unsigned __int128)v);\n\
         }}\n\n",
        env!("CARGO_PKG_VERSION"),
        meta.package_name,
        meta.version,
        meta.ident
    ));

    for func in &module.functions {
        emit_cpython_wrapper_fn(&mut out, func, &schemas, meta);
    }

    out.push_str("static PyMethodDef noesis_methods[] = {\n");
    for func in &module.functions {
        out.push_str(&format!(
            "    {{\"{0}\", py_wrap_{0}, METH_VARARGS, \"Zero-copy PEP 3118 wrapper for `{0}`.\"}},\n",
            func.name
        ));
    }
    out.push_str("    {NULL, NULL, 0, NULL}\n};\n\n");

    let ext_name = format!("_{}_py", meta.ident);
    out.push_str(&format!(
        "static struct PyModuleDef noesis_module_def = {{\n\
             PyModuleDef_HEAD_INIT,\n\
             \"{ext_name}\",\n\
             \"Zero-copy Noesis PEP 3118 native extension for `{}`\",\n\
             -1,\n\
             noesis_methods,\n\
             NULL,\n\
             NULL,\n\
             NULL,\n\
             NULL\n\
         }};\n\n\
         PyMODINIT_FUNC PyInit_{ext_name}(void) {{\n\
             PyObject *m = PyModule_Create(&noesis_module_def);\n\
             if (!m) return NULL;\n\
             PyModule_AddStringConstant(m, \"MODULE_BLAKE3_HEX\", \"{module_blake3}\");\n\
             PyModule_AddStringConstant(m, \"PACKAGE_VERSION\", \"{}\");\n\
             return m;\n\
         }}\n",
        meta.package_name,
        escape_toml_str(&meta.version),
    ));

    out
}

fn emit_cpython_wrapper_fn(
    out: &mut String,
    func: &NirFunction,
    schemas: &HashMap<&str, &NirSchema>,
    meta: &NormalizedMeta,
) {
    let sym = c_symbol_name(&meta.symbol_prefix, &func.name);
    let n = func.params.len();
    out.push_str(&format!(
        "static PyObject *py_wrap_{}(PyObject *self, PyObject *args) {{\n\
             (void)self;\n",
        func.name
    ));
    if n == 0 {
        out.push_str("    if (!PyArg_ParseTuple(args, \"\")) { return NULL; }\n");
    } else {
        for i in 0..n {
            out.push_str(&format!("    PyObject *py_arg{i} = NULL;\n"));
        }
        let fmt_os = "O".repeat(n);
        let refs: Vec<String> = (0..n).map(|i| format!("&py_arg{i}")).collect();
        out.push_str(&format!(
            "    if (!PyArg_ParseTuple(args, \"{fmt_os}\", {})) {{ return NULL; }}\n",
            refs.join(", ")
        ));
    }

    // Track all Py_buffers that must be released in cleanup
    let mut buf_vars: Vec<String> = Vec::new();
    for (i, p) in func.params.iter().enumerate() {
        match &p.ty {
            NirType::RoSlice(_) | NirType::MutSlice(_) | NirType::Arena => {
                let bv = format!("buf_{i}");
                out.push_str(&format!(
                    "    Py_buffer {bv} = {{0}};\n    int has_{bv} = 0;\n    size_t len_{i} = 0;\n"
                ));
                buf_vars.push(bv);
            }
            NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
                let schema = schemas[sname.as_str()];
                out.push_str(&format!("    size_t soa_len_{i} = 0;\n"));
                for fld in &schema.fields {
                    let bv = format!("buf_{i}_{}", fld.name);
                    out.push_str(&format!(
                        "    Py_buffer {bv} = {{0}};\n    int has_{bv} = 0;\n    size_t len_{i}_{} = 0;\n",
                        fld.name
                    ));
                    buf_vars.push(bv);
                }
            }
            _ => {}
        }
    }

    out.push_str("    PyObject *py_ret = NULL;\n");

    let mut call_args = Vec::new();
    for (i, p) in func.params.iter().enumerate() {
        match &p.ty {
            NirType::Scalar(s) => {
                out.push_str(&cpython_scalar_parse(
                    *s,
                    &format!("py_arg{i}"),
                    &format!("c_arg{i}"),
                    "cleanup",
                ));
                call_args.push(format!("c_arg{i}"));
            }
            NirType::RoSlice(s) => {
                out.push_str(&format!(
                    "    if (noesis_acquire_buf(py_arg{i}, &buf_{i}, sizeof({}), 0, &len_{i}) != 0) {{ goto cleanup; }}\n\
                     \x20   has_buf_{i} = 1;\n",
                    s.c_type()
                ));
                call_args.push(format!("(const {} *)buf_{i}.buf, len_{i}", s.c_type()));
            }
            NirType::MutSlice(s) => {
                out.push_str(&format!(
                    "    if (noesis_acquire_buf(py_arg{i}, &buf_{i}, sizeof({}), 1, &len_{i}) != 0) {{ goto cleanup; }}\n\
                     \x20   has_buf_{i} = 1;\n",
                    s.c_type()
                ));
                call_args.push(format!("({} *)buf_{i}.buf, len_{i}", s.c_type()));
            }
            NirType::Arena => {
                out.push_str(&format!(
                    "    if (noesis_acquire_buf(py_arg{i}, &buf_{i}, 1, 1, &len_{i}) != 0) {{ goto cleanup; }}\n\
                     \x20   has_buf_{i} = 1;\n"
                ));
                call_args.push(format!("(uint8_t *)buf_{i}.buf, len_{i}"));
            }
            NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
                let writable = if matches!(p.ty, NirType::SoaMut(_)) {
                    1
                } else {
                    0
                };
                let const_kw = if writable == 0 { "const " } else { "" };
                let schema = schemas[sname.as_str()];
                for (ci, fld) in schema.fields.iter().enumerate() {
                    let fname = &fld.name;
                    out.push_str(&format!(
                        "    PyObject *col_{i}_{fname} = PyMapping_Check(py_arg{i}) && PyDict_Check(py_arg{i})\n\
                         \x20       ? PyDict_GetItemString(py_arg{i}, \"{fname}\")\n\
                         \x20       : NULL;\n\
                         \x20   PyObject *col_own_{i}_{fname} = NULL;\n\
                         \x20   if (!col_{i}_{fname}) {{\n\
                         \x20       col_own_{i}_{fname} = PyObject_GetAttrString(py_arg{i}, \"{fname}\");\n\
                         \x20       if (!col_own_{i}_{fname}) {{ goto cleanup; }}\n\
                         \x20       col_{i}_{fname} = col_own_{i}_{fname};\n\
                         \x20   }}\n\
                         \x20   int rc_{i}_{fname} = noesis_acquire_buf(col_{i}_{fname}, &buf_{i}_{fname}, sizeof({cty}), {writable}, &len_{i}_{fname});\n\
                         \x20   Py_XDECREF(col_own_{i}_{fname});\n\
                         \x20   if (rc_{i}_{fname} != 0) {{ goto cleanup; }}\n\
                         \x20   has_buf_{i}_{fname} = 1;\n",
                        cty = fld.ty.c_type()
                    ));
                    if ci == 0 {
                        out.push_str(&format!("    soa_len_{i} = len_{i}_{fname};\n"));
                    } else {
                        out.push_str(&format!(
                            "    if (len_{i}_{fname} != soa_len_{i}) {{\n\
                             \x20       PyErr_SetString(PyExc_ValueError, \"SoA column `{sname}.{fname}` length mismatch\");\n\
                             \x20       goto cleanup;\n\
                             \x20   }}\n"
                        ));
                    }
                    call_args.push(format!(
                        "({const_kw}{} *)buf_{i}_{fname}.buf",
                        fld.ty.c_type()
                    ));
                }
                call_args.push(format!("soa_len_{i}"));
            }
            NirType::Res(ok, err) => {
                let rty = res_c_type_name(*ok, *err);
                out.push_str(&format!(
                    "    PyObject *ok_flag_{i} = PyObject_GetAttrString(py_arg{i}, \"is_ok\");\n\
                     \x20   PyObject *ok_val_{i} = PyObject_GetAttrString(py_arg{i}, \"ok\");\n\
                     \x20   PyObject *err_val_{i} = PyObject_GetAttrString(py_arg{i}, \"err\");\n\
                     \x20   if (!ok_flag_{i} || !ok_val_{i} || !err_val_{i}) {{\n\
                     \x20       Py_XDECREF(ok_flag_{i}); Py_XDECREF(ok_val_{i}); Py_XDECREF(err_val_{i});\n\
                     \x20       goto cleanup;\n\
                     \x20   }}\n\
                     \x20   {rty} c_arg{i};\n\
                     \x20   c_arg{i}.is_ok = (PyObject_IsTrue(ok_flag_{i}) > 0);\n"
                ));
                out.push_str(&cpython_scalar_parse(
                    *ok,
                    &format!("ok_val_{i}"),
                    &format!("res_ok_{i}"),
                    "cleanup",
                ));
                out.push_str(&cpython_scalar_parse(
                    *err,
                    &format!("err_val_{i}"),
                    &format!("res_err_{i}"),
                    "cleanup",
                ));
                out.push_str(&format!(
                    "    c_arg{i}.ok = res_ok_{i};\n\
                     \x20   c_arg{i}.err = res_err_{i};\n\
                     \x20   Py_DECREF(ok_flag_{i}); Py_DECREF(ok_val_{i}); Py_DECREF(err_val_{i});\n"
                ));
                call_args.push(format!("c_arg{i}"));
            }
            NirType::Own(elem) => {
                let oty = own_c_type_name(*elem);
                out.push_str(&format!(
                    "    {oty} c_arg{i} = {{ NULL, 0 }};\n\
                     \x20   (void)py_arg{i};\n"
                ));
                call_args.push(format!("c_arg{i}"));
            }
            _ => {}
        }
    }

    let call_expr = format!("{sym}({})", call_args.join(", "));
    match &func.ret_type {
        NirType::Void => {
            out.push_str(&format!(
                "    Py_BEGIN_ALLOW_THREADS\n\
                 \x20   {call_expr};\n\
                 \x20   Py_END_ALLOW_THREADS\n\
                 \x20   Py_INCREF(Py_None);\n\
                 \x20   py_ret = Py_None;\n"
            ));
        }
        NirType::Scalar(s) => {
            out.push_str(&format!(
                "    {} c_ret;\n\
                 \x20   Py_BEGIN_ALLOW_THREADS\n\
                 \x20   c_ret = {call_expr};\n\
                 \x20   Py_END_ALLOW_THREADS\n\
                 \x20   py_ret = {};\n",
                s.c_type(),
                cpython_scalar_build(*s, "c_ret")
            ));
        }
        NirType::Res(ok, err) => {
            let rty = res_c_type_name(*ok, *err);
            out.push_str(&format!(
                "    {rty} c_ret;\n\
                 \x20   Py_BEGIN_ALLOW_THREADS\n\
                 \x20   c_ret = {call_expr};\n\
                 \x20   Py_END_ALLOW_THREADS\n\
                 \x20   py_ret = PyDict_New();\n\
                 \x20   if (py_ret) {{\n\
                 \x20       PyObject *v_is_ok = PyBool_FromLong(c_ret.is_ok ? 1L : 0L);\n\
                 \x20       PyObject *v_ok = {ok_b};\n\
                 \x20       PyObject *v_err = {err_b};\n\
                 \x20       if (v_is_ok && v_ok && v_err) {{\n\
                 \x20           PyDict_SetItemString(py_ret, \"is_ok\", v_is_ok);\n\
                 \x20           PyDict_SetItemString(py_ret, \"ok\", v_ok);\n\
                 \x20           PyDict_SetItemString(py_ret, \"err\", v_err);\n\
                 \x20       }} else {{\n\
                 \x20           Py_CLEAR(py_ret);\n\
                 \x20       }}\n\
                 \x20       Py_XDECREF(v_is_ok); Py_XDECREF(v_ok); Py_XDECREF(v_err);\n\
                 \x20   }}\n",
                ok_b = cpython_scalar_build(*ok, "c_ret.ok"),
                err_b = cpython_scalar_build(*err, "c_ret.err"),
            ));
        }
        NirType::Own(elem) => {
            let oty = own_c_type_name(*elem);
            out.push_str(&format!(
                "    {oty} c_ret;\n\
                 \x20   Py_BEGIN_ALLOW_THREADS\n\
                 \x20   c_ret = {call_expr};\n\
                 \x20   Py_END_ALLOW_THREADS\n\
                 \x20   py_ret = PyBytes_FromStringAndSize((const char *)c_ret.ptr, (Py_ssize_t)(c_ret.len * sizeof({})));\n\
                 \x20   if (c_ret.ptr) {{ free(c_ret.ptr); }}\n",
                elem.c_type()
            ));
        }
        _ => {}
    }

    out.push_str("cleanup:\n");
    if buf_vars.is_empty() {
        out.push_str("    (void)0;\n");
    } else {
        for bv in buf_vars.iter().rev() {
            out.push_str(&format!(
                "    if (has_{bv}) {{ PyBuffer_Release(&{bv}); }}\n"
            ));
        }
    }
    out.push_str("    return py_ret;\n}\n\n");
}

// =============================================================================
// Pure-Rust Zero-Dependency Deterministic ZIP (Stored Method 0) for PEP 427 `.whl`
// =============================================================================

struct ZipEntry<'a> {
    name: String,
    data: &'a [u8],
    unix_mode: u32,
}

fn build_stored_zip(entries: &[ZipEntry<'_>]) -> Result<Vec<u8>, BindError> {
    // Deterministic DOS timestamp: 1980-01-01 00:00:00
    const DOS_TIME: u16 = 0x0000;
    const DOS_DATE: u16 = 0x0021;

    let mut out = Vec::new();
    let mut cd_entries: Vec<(u32, u32, u32, u32, &str, u32)> = Vec::with_capacity(entries.len());

    for entry in entries {
        let name_bytes = entry.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| BindError::Io(format!("wheel entry path too long: `{}`", entry.name)))?;
        let data_len = u32::try_from(entry.data.len())
            .map_err(|_| BindError::Io(format!("wheel entry exceeds 4 GiB: `{}`", entry.name)))?;
        let local_offset = u32::try_from(out.len())
            .map_err(|_| BindError::Io("wheel archive exceeds 4 GiB".to_string()))?;
        let checksum = crc32(entry.data);

        // Local File Header (`PK\x03\x04`)
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        out.extend_from_slice(&0u16.to_le_bytes()); // general purpose flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression method: 0 (stored)
        out.extend_from_slice(&DOS_TIME.to_le_bytes());
        out.extend_from_slice(&DOS_DATE.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes()); // compressed size
        out.extend_from_slice(&data_len.to_le_bytes()); // uncompressed size
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(entry.data);

        cd_entries.push((
            local_offset,
            checksum,
            data_len,
            entry.unix_mode,
            &entry.name,
            u32::from(name_len),
        ));
    }

    let cd_offset = u32::try_from(out.len())
        .map_err(|_| BindError::Io("wheel central directory offset exceeds 4 GiB".to_string()))?;

    for (local_offset, checksum, data_len, unix_mode, name, name_len) in &cd_entries {
        // Central Directory File Header (`PK\x01\x02`)
        out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        out.extend_from_slice(&((3u16 << 8) | 20u16).to_le_bytes()); // UNIX + 2.0
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression: stored
        out.extend_from_slice(&DOS_TIME.to_le_bytes());
        out.extend_from_slice(&DOS_DATE.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&(*name_len as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&(unix_mode << 16).to_le_bytes()); // external UNIX attrs
        out.extend_from_slice(&local_offset.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }

    let cd_size = u32::try_from(out.len() - cd_offset as usize)
        .map_err(|_| BindError::Io("wheel central directory exceeds 4 GiB".to_string()))?;
    let entry_count = u16::try_from(cd_entries.len())
        .map_err(|_| BindError::Io("wheel entry count exceeds u16".to_string()))?;

    // End of Central Directory Record (`PK\x05\x06`)
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // start disk
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    Ok(out)
}
