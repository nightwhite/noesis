//! Pure-Rust Binary Header, Section, Symbol Table, Bitstream, and `no_std` Object Inspector.
//!
//! Parses real binary formats directly from raw emitted bytes with `#![forbid(unsafe_code)]`,
//! zero external dependencies, and zero external CLI tools (`readelf`/`nm`/`objdump`):
//! - **ELF64 & ELF32**: `\x7fELF`, `e_machine` (`EM_X86_64=62`, `EM_AARCH64=183`,
//!   `EM_RISCV=243`, `EM_ARM=40`), section headers + `.shstrtab`, `.symtab` + `.strtab`,
//!   `.text` code size, `.eh_frame` detection, and undefined symbol extraction.
//! - **Mach-O 64-bit (LE)**: `0xFEEDFACF`, `cputype` (`CPU_TYPE_ARM64=0x0100000C`),
//!   `LC_SEGMENT_64` sections (`__text`, `__eh_frame`), and `LC_SYMTAB` symbols.
//! - **PE/COFF**: `Machine` (`IMAGE_FILE_MACHINE_AMD64=0x8664`), section headers,
//!   COFF symbol table + string table, and `.text` code size.
//! - **WebAssembly**: `\0asm\x01\0\0\0` magic/version, section IDs, Code section size,
//!   Import/Export symbol extraction.
//! - **LLVM Bitcode (`.bc`)**: Raw `BC\xc0\xde` & wrapper `0x0B17C0DE`, full pure-Rust
//!   LLVM bitstream top-level and `MODULE_BLOCK` subblock scanner verifying
//!   `GLOBALVAL_SUMMARY_BLOCK_ID (20)` (ThinLTO) vs `FULL_LTO_GLOBALVAL_SUMMARY_BLOCK_ID (24)`
//!   (Full LTO).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::release_matrix::MatrixError;

/// ELF `e_machine` constant for AMD x86-64.
pub const ELF_MACHINE_X86_64: u32 = 62;
/// ELF `e_machine` constant for ARM AArch64.
pub const ELF_MACHINE_AARCH64: u32 = 183;
/// ELF `e_machine` constant for RISC-V.
pub const ELF_MACHINE_RISCV: u32 = 243;
/// ELF `e_machine` constant for 32-bit ARM / Thumb.
pub const ELF_MACHINE_ARM: u32 = 40;

/// Mach-O 64-bit little-endian magic (`MH_MAGIC_64`).
pub const MACHO_MAGIC_64_LE: u32 = 0xFEED_FACF;
/// Mach-O `cputype` constant for ARM64 (`CPU_TYPE_ARM | CPU_ARCH_ABI64`).
pub const MACHO_CPU_TYPE_ARM64: u32 = 0x0100_000C;

/// COFF `Machine` constant for Windows x64 (`IMAGE_FILE_MACHINE_AMD64`).
pub const COFF_MACHINE_AMD64: u32 = 0x8664;

/// Raw LLVM Bitcode magic bytes (`"BC\xc0\xde"`).
pub const LLVM_BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];
/// LLVM Bitcode wrapper magic word (`0x0B17C0DE` little-endian).
pub const LLVM_BITCODE_WRAPPER_MAGIC: u32 = 0x0B17_C0DE;

/// Forbidden host libc / heap allocator / stdio / OS / unwind symbols in bare-metal `no_std`.
const FORBIDDEN_NO_STD_SYMBOLS: &[&str] = &[
    // Heap allocators
    "malloc",
    "calloc",
    "realloc",
    "free",
    "posix_memalign",
    "aligned_alloc",
    "valloc",
    "mmap",
    "munmap",
    "sbrk",
    "brk",
    // Stdio & libc I/O
    "printf",
    "fprintf",
    "sprintf",
    "snprintf",
    "vprintf",
    "vfprintf",
    "puts",
    "putchar",
    "fputs",
    "fwrite",
    "fread",
    "fopen",
    "fclose",
    "fflush",
    "perror",
    // Process / OS / libc runtime
    "exit",
    "_exit",
    "abort",
    "raise",
    "kill",
    "syscall",
    "open",
    "close",
    "read",
    "write",
    "getenv",
    "strerror",
    "__errno_location",
    "__stack_chk_fail",
    "__assert_fail",
    "__libc_start_main",
    // Unwinding / C++ / Rust EH runtime
    "_Unwind_Resume",
    "_Unwind_RaiseException",
    "_Unwind_Backtrace",
    "__gxx_personality_v0",
    "__gcc_personality_v0",
    "rust_eh_personality",
];

/// Binary container format detected directly from emitted object bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryFormat {
    Elf64,
    Elf32,
    MachO64,
    Coff,
    Wasm,
    LlvmBitcode,
}

impl BinaryFormat {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Elf64 => "ELF64",
            Self::Elf32 => "ELF32",
            Self::MachO64 => "Mach-O 64",
            Self::Coff => "PE/COFF",
            Self::Wasm => "WASM",
            Self::LlvmBitcode => "LLVM Bitcode",
        }
    }
}

impl fmt::Display for BinaryFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// CPU / ISA architecture detected directly from binary headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetArch {
    X86_64,
    Aarch64,
    Riscv64,
    ArmThumb,
    Wasm32,
    BitcodeIr,
}

impl TargetArch {
    pub const fn name(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::Riscv64 => "riscv64",
            Self::ArmThumb => "thumbv7em",
            Self::Wasm32 => "wasm32",
            Self::BitcodeIr => "llvm-bc",
        }
    }
}

impl fmt::Display for TargetArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Full pure-Rust inspection report for an emitted object/library/module binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectInspection {
    pub format: BinaryFormat,
    pub arch: TargetArch,
    /// Raw architecture / machine identifier (`e_machine`, `cputype`, COFF `Machine`, or WASM version).
    pub machine_id: u32,
    pub is_64_bit: bool,
    pub is_little_endian: bool,
    pub file_size: usize,
    /// Size of the primary executable code section (`.text`, `__text`, or WASM Code section).
    pub text_size_bytes: usize,
    /// All section names discovered in the object header.
    pub section_names: Vec<String>,
    /// Defined non-local symbols exported/present in the object.
    pub defined_symbols: Vec<String>,
    /// Undefined external symbols referenced by the object.
    pub undefined_symbols: Vec<String>,
    /// `true` if `.eh_frame`, `.eh_frame_hdr`, or `__eh_frame` unwind tables are present.
    pub has_eh_frame: bool,
    /// Subset of `undefined_symbols` matching forbidden libc/malloc/stdio/unwind symbols.
    pub forbidden_no_std_symbols: Vec<String>,
    /// `true` iff `!has_eh_frame && forbidden_no_std_symbols.is_empty()`.
    pub is_no_std_clean: bool,
}

/// Detailed pure-Rust inspection of an LLVM Bitcode (`.bc`) artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitcodeInspection {
    pub is_wrapper: bool,
    pub magic_hex: String,
    pub byte_len: usize,
    /// Top-level LLVM bitstream block IDs encountered (e.g. `8` = `MODULE_BLOCK`, `25` = `SYMTAB`, `23` = `STRTAB`).
    pub top_level_block_ids: Vec<u32>,
    /// Subblock IDs inside `MODULE_BLOCK` (e.g. `20` = ThinLTO summary, `24` = Full LTO summary).
    pub module_subblock_ids: Vec<u32>,
    pub has_module_block: bool,
    pub has_symtab_block: bool,
    pub has_strtab_block: bool,
    /// `true` when `GLOBALVAL_SUMMARY_BLOCK_ID` (20) is present (`-flto=thin`).
    pub has_thinlto_summary: bool,
    /// `true` when `FULL_LTO_GLOBALVAL_SUMMARY_BLOCK_ID` (24) is present (`-flto=full`).
    pub has_full_lto_summary: bool,
}

/// Inspects any emitted object, shared library, WASM module, or bitcode binary purely in Rust.
pub fn inspect_object(bytes: &[u8]) -> Result<ObjectInspection, MatrixError> {
    if bytes.len() < 8 {
        return Err(MatrixError::InvalidArtifact(format!(
            "binary too small ({} bytes) to contain a valid object header",
            bytes.len()
        )));
    }

    // 1. ELF (`\x7fELF`)
    if &bytes[0..4] == b"\x7fELF" {
        return match bytes[4] {
            2 => parse_elf64(bytes),
            1 => parse_elf32(bytes),
            cls => Err(MatrixError::InvalidArtifact(format!(
                "unsupported ELF class byte: {cls}"
            ))),
        };
    }

    // 2. Mach-O 64-bit little-endian (`0xFEEDFACF`)
    let magic_le = read_u32_le(bytes, 0)?;
    if magic_le == MACHO_MAGIC_64_LE {
        return parse_macho64(bytes);
    }

    // 3. WebAssembly (`\0asm\x01\0\0\0`)
    if &bytes[0..4] == b"\0asm" {
        return parse_wasm(bytes);
    }

    // 4. LLVM Bitcode (`BC\xc0\xde` or `0x0B17C0DE`)
    if bytes[0..4] == LLVM_BITCODE_MAGIC || magic_le == LLVM_BITCODE_WRAPPER_MAGIC {
        let _bc = inspect_bitcode(bytes)?;
        return Ok(ObjectInspection {
            format: BinaryFormat::LlvmBitcode,
            arch: TargetArch::BitcodeIr,
            machine_id: magic_le,
            is_64_bit: true,
            is_little_endian: true,
            file_size: bytes.len(),
            text_size_bytes: 0,
            section_names: vec!["MODULE_BLOCK".to_string()],
            defined_symbols: Vec::new(),
            undefined_symbols: Vec::new(),
            has_eh_frame: false,
            forbidden_no_std_symbols: Vec::new(),
            is_no_std_clean: true,
        });
    }

    // 5. PE/COFF object (`IMAGE_FILE_MACHINE_AMD64 = 0x8664` at byte offset 0)
    let coff_machine = read_u16_le(bytes, 0)?;
    if coff_machine == COFF_MACHINE_AMD64 as u16 {
        return parse_coff_x86_64(bytes);
    }

    Err(MatrixError::InvalidArtifact(format!(
        "unrecognized binary header magic: {:02x} {:02x} {:02x} {:02x}",
        bytes[0], bytes[1], bytes[2], bytes[3]
    )))
}

/// Checks whether a symbol name (normalized for leading `_` on Darwin/COFF) is forbidden in `no_std`.
fn is_forbidden_no_std_symbol(sym: &str) -> bool {
    let stripped = sym.strip_prefix('_').unwrap_or(sym);
    // Strip ELF `@GLIBC_...` version suffix if any.
    let base = stripped.split('@').next().unwrap_or(stripped);
    let raw_base = sym.split('@').next().unwrap_or(sym);
    FORBIDDEN_NO_STD_SYMBOLS
        .iter()
        .any(|&f| f == raw_base || f == base)
}

struct RawObjectParts {
    format: BinaryFormat,
    arch: TargetArch,
    machine_id: u32,
    is_64_bit: bool,
    is_little_endian: bool,
    file_size: usize,
    text_size_bytes: usize,
    section_names: Vec<String>,
    defined_symbols: Vec<String>,
    undefined_symbols: Vec<String>,
}

fn finalize_inspection(parts: RawObjectParts) -> ObjectInspection {
    let has_eh_frame = parts.section_names.iter().any(|s| {
        s == ".eh_frame"
            || s == ".eh_frame_hdr"
            || s == "__eh_frame"
            || s.ends_with(",__eh_frame")
            || s.starts_with(".eh_frame.")
    });
    let forbidden_no_std_symbols: Vec<String> = parts
        .undefined_symbols
        .iter()
        .filter(|sym| is_forbidden_no_std_symbol(sym))
        .cloned()
        .collect();
    let is_no_std_clean = !has_eh_frame && forbidden_no_std_symbols.is_empty();

    ObjectInspection {
        format: parts.format,
        arch: parts.arch,
        machine_id: parts.machine_id,
        is_64_bit: parts.is_64_bit,
        is_little_endian: parts.is_little_endian,
        file_size: parts.file_size,
        text_size_bytes: parts.text_size_bytes,
        section_names: parts.section_names,
        defined_symbols: parts.defined_symbols,
        undefined_symbols: parts.undefined_symbols,
        has_eh_frame,
        forbidden_no_std_symbols,
        is_no_std_clean,
    }
}

fn elf_machine_to_arch(e_machine: u32) -> Result<TargetArch, MatrixError> {
    match e_machine {
        ELF_MACHINE_X86_64 => Ok(TargetArch::X86_64),
        ELF_MACHINE_AARCH64 => Ok(TargetArch::Aarch64),
        ELF_MACHINE_RISCV => Ok(TargetArch::Riscv64),
        ELF_MACHINE_ARM => Ok(TargetArch::ArmThumb),
        other => Err(MatrixError::InvalidArtifact(format!(
            "unexpected ELF e_machine value: {other}"
        ))),
    }
}

fn parse_elf64(bytes: &[u8]) -> Result<ObjectInspection, MatrixError> {
    if bytes.len() < 64 {
        return Err(MatrixError::InvalidArtifact(
            "ELF64 header truncated (< 64 bytes)".to_string(),
        ));
    }
    let is_le = bytes[5] == 1;
    if !is_le {
        return Err(MatrixError::InvalidArtifact(
            "big-endian ELF64 not supported".to_string(),
        ));
    }
    let e_machine = u32::from(read_u16_le(bytes, 18)?);
    let arch = elf_machine_to_arch(e_machine)?;
    let e_shoff = read_u64_le(bytes, 40)? as usize;
    let e_shentsize = usize::from(read_u16_le(bytes, 58)?);
    let e_shnum = usize::from(read_u16_le(bytes, 60)?);
    let e_shstrndx = usize::from(read_u16_le(bytes, 62)?);

    struct Shdr {
        sh_name: usize,
        sh_type: u32,
        sh_offset: usize,
        sh_size: usize,
        sh_link: usize,
        sh_entsize: usize,
    }

    let mut shdrs = Vec::with_capacity(e_shnum);
    if e_shoff > 0 && e_shnum > 0 && e_shentsize >= 64 {
        for i in 0..e_shnum {
            let off = e_shoff.saturating_add(i * e_shentsize);
            if off.saturating_add(64) > bytes.len() {
                break;
            }
            shdrs.push(Shdr {
                sh_name: read_u32_le(bytes, off)? as usize,
                sh_type: read_u32_le(bytes, off + 4)?,
                sh_offset: read_u64_le(bytes, off + 24)? as usize,
                sh_size: read_u64_le(bytes, off + 32)? as usize,
                sh_link: read_u32_le(bytes, off + 40)? as usize,
                sh_entsize: read_u64_le(bytes, off + 56)? as usize,
            });
        }
    }

    let shstr_slice = shdrs
        .get(e_shstrndx)
        .and_then(|s| bytes.get(s.sh_offset..s.sh_offset.saturating_add(s.sh_size)))
        .unwrap_or(&[]);

    let mut section_names = Vec::with_capacity(shdrs.len());
    let mut text_size_bytes = 0usize;
    let mut defined = BTreeSet::new();
    let mut undefined = BTreeSet::new();

    for sh in &shdrs {
        let name = read_cstr(shstr_slice, sh.sh_name);
        if !name.is_empty() {
            if name == ".text" || name.starts_with(".text.") {
                text_size_bytes = text_size_bytes.saturating_add(sh.sh_size);
            }
            section_names.push(name);
        }
    }

    // SHT_SYMTAB = 2, SHT_DYNSYM = 11
    for sh in &shdrs {
        if sh.sh_type != 2 && sh.sh_type != 11 {
            continue;
        }
        let entsize = if sh.sh_entsize >= 24 {
            sh.sh_entsize
        } else {
            24
        };
        let strtab = shdrs
            .get(sh.sh_link)
            .and_then(|s| bytes.get(s.sh_offset..s.sh_offset.saturating_add(s.sh_size)))
            .unwrap_or(&[]);
        let count = sh.sh_size / entsize;
        for idx in 0..count {
            let soff = sh.sh_offset.saturating_add(idx * entsize);
            if soff.saturating_add(24) > bytes.len() {
                break;
            }
            let st_name = read_u32_le(bytes, soff)? as usize;
            let st_info = bytes[soff + 4];
            let st_shndx = read_u16_le(bytes, soff + 6)?;
            if st_name == 0 {
                continue;
            }
            let sym_name = read_cstr(strtab, st_name);
            if sym_name.is_empty() {
                continue;
            }
            let bind = st_info >> 4; // 0=LOCAL, 1=GLOBAL, 2=WEAK
            let sym_type = st_info & 0x0F; // 2=FUNC, 1=OBJECT, 0=NOTYPE
            if st_shndx == 0 {
                undefined.insert(sym_name);
            } else if bind >= 1 && (sym_type == 0 || sym_type == 1 || sym_type == 2) {
                defined.insert(sym_name);
            }
        }
    }

    Ok(finalize_inspection(RawObjectParts {
        format: BinaryFormat::Elf64,
        arch,
        machine_id: e_machine,
        is_64_bit: true,
        is_little_endian: true,
        file_size: bytes.len(),
        text_size_bytes,
        section_names,
        defined_symbols: defined.into_iter().collect(),
        undefined_symbols: undefined.into_iter().collect(),
    }))
}

fn parse_elf32(bytes: &[u8]) -> Result<ObjectInspection, MatrixError> {
    if bytes.len() < 52 {
        return Err(MatrixError::InvalidArtifact(
            "ELF32 header truncated (< 52 bytes)".to_string(),
        ));
    }
    let is_le = bytes[5] == 1;
    if !is_le {
        return Err(MatrixError::InvalidArtifact(
            "big-endian ELF32 not supported".to_string(),
        ));
    }
    let e_machine = u32::from(read_u16_le(bytes, 18)?);
    let arch = elf_machine_to_arch(e_machine)?;
    let e_shoff = read_u32_le(bytes, 32)? as usize;
    let e_shentsize = usize::from(read_u16_le(bytes, 46)?);
    let e_shnum = usize::from(read_u16_le(bytes, 48)?);
    let e_shstrndx = usize::from(read_u16_le(bytes, 50)?);

    struct Shdr32 {
        sh_name: usize,
        sh_type: u32,
        sh_offset: usize,
        sh_size: usize,
        sh_link: usize,
        sh_entsize: usize,
    }

    let mut shdrs = Vec::with_capacity(e_shnum);
    if e_shoff > 0 && e_shnum > 0 && e_shentsize >= 40 {
        for i in 0..e_shnum {
            let off = e_shoff.saturating_add(i * e_shentsize);
            if off.saturating_add(40) > bytes.len() {
                break;
            }
            shdrs.push(Shdr32 {
                sh_name: read_u32_le(bytes, off)? as usize,
                sh_type: read_u32_le(bytes, off + 4)?,
                sh_offset: read_u32_le(bytes, off + 16)? as usize,
                sh_size: read_u32_le(bytes, off + 20)? as usize,
                sh_link: read_u32_le(bytes, off + 24)? as usize,
                sh_entsize: read_u32_le(bytes, off + 36)? as usize,
            });
        }
    }

    let shstr_slice = shdrs
        .get(e_shstrndx)
        .and_then(|s| bytes.get(s.sh_offset..s.sh_offset.saturating_add(s.sh_size)))
        .unwrap_or(&[]);

    let mut section_names = Vec::with_capacity(shdrs.len());
    let mut text_size_bytes = 0usize;
    let mut defined = BTreeSet::new();
    let mut undefined = BTreeSet::new();

    for sh in &shdrs {
        let name = read_cstr(shstr_slice, sh.sh_name);
        if !name.is_empty() {
            if name == ".text" || name.starts_with(".text.") {
                text_size_bytes = text_size_bytes.saturating_add(sh.sh_size);
            }
            section_names.push(name);
        }
    }

    for sh in &shdrs {
        if sh.sh_type != 2 && sh.sh_type != 11 {
            continue;
        }
        let entsize = if sh.sh_entsize >= 16 {
            sh.sh_entsize
        } else {
            16
        };
        let strtab = shdrs
            .get(sh.sh_link)
            .and_then(|s| bytes.get(s.sh_offset..s.sh_offset.saturating_add(s.sh_size)))
            .unwrap_or(&[]);
        let count = sh.sh_size / entsize;
        for idx in 0..count {
            let soff = sh.sh_offset.saturating_add(idx * entsize);
            if soff.saturating_add(16) > bytes.len() {
                break;
            }
            let st_name = read_u32_le(bytes, soff)? as usize;
            let st_info = bytes[soff + 12];
            let st_shndx = read_u16_le(bytes, soff + 14)?;
            if st_name == 0 {
                continue;
            }
            let sym_name = read_cstr(strtab, st_name);
            if sym_name.is_empty() {
                continue;
            }
            let bind = st_info >> 4;
            let sym_type = st_info & 0x0F;
            if st_shndx == 0 {
                undefined.insert(sym_name);
            } else if bind >= 1 && (sym_type == 0 || sym_type == 1 || sym_type == 2) {
                defined.insert(sym_name);
            }
        }
    }

    Ok(finalize_inspection(RawObjectParts {
        format: BinaryFormat::Elf32,
        arch,
        machine_id: e_machine,
        is_64_bit: false,
        is_little_endian: true,
        file_size: bytes.len(),
        text_size_bytes,
        section_names,
        defined_symbols: defined.into_iter().collect(),
        undefined_symbols: undefined.into_iter().collect(),
    }))
}

fn parse_macho64(bytes: &[u8]) -> Result<ObjectInspection, MatrixError> {
    if bytes.len() < 32 {
        return Err(MatrixError::InvalidArtifact(
            "Mach-O 64 header truncated (< 32 bytes)".to_string(),
        ));
    }
    let cputype = read_u32_le(bytes, 4)?;
    let arch = match cputype {
        MACHO_CPU_TYPE_ARM64 => TargetArch::Aarch64,
        0x0100_0007 => TargetArch::X86_64,
        other => {
            return Err(MatrixError::InvalidArtifact(format!(
                "unexpected Mach-O 64 cputype: 0x{other:08X}"
            )));
        }
    };
    let ncmds = read_u32_le(bytes, 16)? as usize;

    let mut offset = 32usize;
    let mut section_names = Vec::new();
    let mut text_size_bytes = 0usize;
    let mut defined = BTreeSet::new();
    let mut undefined = BTreeSet::new();

    for _ in 0..ncmds {
        if offset.saturating_add(8) > bytes.len() {
            break;
        }
        let cmd = read_u32_le(bytes, offset)?;
        let cmdsize = read_u32_le(bytes, offset + 4)? as usize;
        if cmdsize < 8 || offset.saturating_add(cmdsize) > bytes.len() {
            break;
        }

        // LC_SEGMENT_64 = 0x19
        if cmd == 0x19 && cmdsize >= 72 {
            let nsects = read_u32_le(bytes, offset + 64)? as usize;
            let mut soff = offset + 72;
            for _ in 0..nsects {
                if soff.saturating_add(80) > offset + cmdsize {
                    break;
                }
                let sectname = read_fixed_cstr(&bytes[soff..soff + 16]);
                let segname = read_fixed_cstr(&bytes[soff + 16..soff + 32]);
                let sect_size = read_u64_le(bytes, soff + 40)? as usize;
                if sectname == "__text" {
                    text_size_bytes = text_size_bytes.saturating_add(sect_size);
                }
                if !segname.is_empty() {
                    section_names.push(format!("{segname},{sectname}"));
                } else if !sectname.is_empty() {
                    section_names.push(sectname);
                }
                soff += 80;
            }
        }
        // LC_SYMTAB = 0x2
        else if cmd == 0x2 && cmdsize >= 24 {
            let symoff = read_u32_le(bytes, offset + 8)? as usize;
            let nsyms = read_u32_le(bytes, offset + 12)? as usize;
            let stroff = read_u32_le(bytes, offset + 16)? as usize;
            let strsize = read_u32_le(bytes, offset + 20)? as usize;
            let strtab = bytes
                .get(stroff..stroff.saturating_add(strsize))
                .unwrap_or(&[]);
            for i in 0..nsyms {
                let noff = symoff.saturating_add(i * 16);
                if noff.saturating_add(16) > bytes.len() {
                    break;
                }
                let n_strx = read_u32_le(bytes, noff)? as usize;
                let n_type = bytes[noff + 4];
                // Skip STAB debug symbols (N_STAB = 0xE0).
                if (n_type & 0xE0) != 0 {
                    continue;
                }
                let sym = read_cstr(strtab, n_strx);
                if sym.is_empty() {
                    continue;
                }
                let kind = n_type & 0x0E;
                let is_ext = (n_type & 0x01) != 0;
                if kind == 0 {
                    // N_UNDF
                    undefined.insert(sym);
                } else if kind == 0x0E && is_ext {
                    // N_SECT + N_EXT
                    defined.insert(sym);
                }
            }
        }

        offset += cmdsize;
    }

    Ok(finalize_inspection(RawObjectParts {
        format: BinaryFormat::MachO64,
        arch,
        machine_id: cputype,
        is_64_bit: true,
        is_little_endian: true,
        file_size: bytes.len(),
        text_size_bytes,
        section_names,
        defined_symbols: defined.into_iter().collect(),
        undefined_symbols: undefined.into_iter().collect(),
    }))
}

fn parse_coff_x86_64(bytes: &[u8]) -> Result<ObjectInspection, MatrixError> {
    if bytes.len() < 20 {
        return Err(MatrixError::InvalidArtifact(
            "COFF header truncated (< 20 bytes)".to_string(),
        ));
    }
    let machine = u32::from(read_u16_le(bytes, 0)?);
    let num_sections = usize::from(read_u16_le(bytes, 2)?);
    let ptr_symtab = read_u32_le(bytes, 8)? as usize;
    let num_symbols = read_u32_le(bytes, 12)? as usize;
    let size_opt_hdr = usize::from(read_u16_le(bytes, 16)?);

    let strtab_off = ptr_symtab.saturating_add(num_symbols.saturating_mul(18));
    let strtab = if ptr_symtab > 0 && strtab_off < bytes.len() {
        &bytes[strtab_off..]
    } else {
        &[]
    };

    let mut section_names = Vec::with_capacity(num_sections);
    let mut text_size_bytes = 0usize;
    let sec_start = 20usize.saturating_add(size_opt_hdr);
    for i in 0..num_sections {
        let off = sec_start.saturating_add(i * 40);
        if off.saturating_add(40) > bytes.len() {
            break;
        }
        let raw_name = read_fixed_cstr(&bytes[off..off + 8]);
        let name = if let Some(digits) = raw_name.strip_prefix('/') {
            if let Ok(soff) = digits.parse::<usize>() {
                read_cstr(strtab, soff)
            } else {
                raw_name
            }
        } else {
            raw_name
        };
        let size_of_raw_data = read_u32_le(bytes, off + 16)? as usize;
        if name == ".text" || name.starts_with(".text$") {
            text_size_bytes = text_size_bytes.saturating_add(size_of_raw_data);
        }
        if !name.is_empty() {
            section_names.push(name);
        }
    }

    let mut defined = BTreeSet::new();
    let mut undefined = BTreeSet::new();
    if ptr_symtab > 0 && num_symbols > 0 {
        let mut idx = 0usize;
        while idx < num_symbols {
            let off = ptr_symtab.saturating_add(idx * 18);
            if off.saturating_add(18) > bytes.len() {
                break;
            }
            let first_u32 = read_u32_le(bytes, off)?;
            let sym_name = if first_u32 == 0 {
                let str_off = read_u32_le(bytes, off + 4)? as usize;
                read_cstr(strtab, str_off)
            } else {
                read_fixed_cstr(&bytes[off..off + 8])
            };
            let section_number = i16::from_le_bytes([bytes[off + 12], bytes[off + 13]]);
            let storage_class = bytes[off + 16];
            let num_aux = usize::from(bytes[off + 17]);

            // IMAGE_SYM_CLASS_EXTERNAL = 2
            if storage_class == 2 && !sym_name.is_empty() {
                if section_number == 0 {
                    undefined.insert(sym_name);
                } else if section_number > 0 {
                    defined.insert(sym_name);
                }
            }
            idx += 1 + num_aux;
        }
    }

    Ok(finalize_inspection(RawObjectParts {
        format: BinaryFormat::Coff,
        arch: TargetArch::X86_64,
        machine_id: machine,
        is_64_bit: true,
        is_little_endian: true,
        file_size: bytes.len(),
        text_size_bytes,
        section_names,
        defined_symbols: defined.into_iter().collect(),
        undefined_symbols: undefined.into_iter().collect(),
    }))
}

fn parse_wasm(bytes: &[u8]) -> Result<ObjectInspection, MatrixError> {
    if bytes.len() < 8 || &bytes[0..4] != b"\0asm" {
        return Err(MatrixError::InvalidArtifact(
            "invalid WebAssembly magic bytes".to_string(),
        ));
    }
    let version = read_u32_le(bytes, 4)?;
    if version != 1 {
        return Err(MatrixError::InvalidArtifact(format!(
            "unsupported WebAssembly version: {version}"
        )));
    }

    let mut pos = 8usize;
    let mut section_names = Vec::new();
    let mut text_size_bytes = 0usize;
    let mut defined = BTreeSet::new();
    let mut undefined = BTreeSet::new();

    while pos < bytes.len() {
        let sec_id = bytes[pos];
        pos += 1;
        let (sec_len, next_pos) = read_uleb128(bytes, pos)?;
        pos = next_pos;
        let sec_end = pos.saturating_add(sec_len as usize);
        if sec_end > bytes.len() {
            break;
        }
        let payload = &bytes[pos..sec_end];
        match sec_id {
            0 => {
                // Custom section: leading name string
                if let Ok((name, rest)) = read_wasm_name(payload, 0) {
                    section_names.push(format!("custom:{name}"));
                    // Parse relocatable "linking" symbol table (subsection 8 = WASM_SYMBOL_TABLE)
                    if name == "linking" {
                        parse_wasm_linking_symbols(rest, &mut defined, &mut undefined);
                    }
                } else {
                    section_names.push("custom".to_string());
                }
            }
            1 => section_names.push("type".to_string()),
            2 => {
                section_names.push("import".to_string());
                parse_wasm_imports(payload, &mut undefined);
            }
            3 => section_names.push("function".to_string()),
            4 => section_names.push("table".to_string()),
            5 => section_names.push("memory".to_string()),
            6 => section_names.push("global".to_string()),
            7 => {
                section_names.push("export".to_string());
                parse_wasm_exports(payload, &mut defined);
            }
            8 => section_names.push("start".to_string()),
            9 => section_names.push("element".to_string()),
            10 => {
                section_names.push("code".to_string());
                text_size_bytes = text_size_bytes.saturating_add(payload.len());
            }
            11 => section_names.push("data".to_string()),
            12 => section_names.push("datacount".to_string()),
            other => section_names.push(format!("section_{other}")),
        }
        pos = sec_end;
    }

    Ok(finalize_inspection(RawObjectParts {
        format: BinaryFormat::Wasm,
        arch: TargetArch::Wasm32,
        machine_id: version,
        is_64_bit: false,
        is_little_endian: true,
        file_size: bytes.len(),
        text_size_bytes,
        section_names,
        defined_symbols: defined.into_iter().collect(),
        undefined_symbols: undefined.into_iter().collect(),
    }))
}

fn parse_wasm_imports(payload: &[u8], undefined: &mut BTreeSet<String>) {
    let Ok((count, mut pos)) = read_uleb128(payload, 0) else {
        return;
    };
    for _ in 0..count {
        let Ok((module, rest_after_mod)) = read_wasm_name(payload, pos) else {
            return;
        };
        let used_mod = payload.len().saturating_sub(rest_after_mod.len());
        let Ok((field, rest_after_field)) = read_wasm_name(payload, used_mod) else {
            return;
        };
        pos = payload.len().saturating_sub(rest_after_field.len());
        if pos >= payload.len() {
            return;
        }
        let kind = payload[pos];
        pos += 1;
        // Only record imported functions (kind == 0) as undefined code symbols; skip memory/table/global.
        match kind {
            0 => {
                let Ok((_, p2)) = read_uleb128(payload, pos) else {
                    return;
                };
                pos = p2;
                if module == "env" {
                    undefined.insert(field);
                } else {
                    undefined.insert(format!("{module}.{field}"));
                }
            }
            1 => {
                // Table: elemtype(1B) + limits
                if pos >= payload.len() {
                    return;
                }
                pos += 1;
                let Ok(p2) = skip_wasm_limits(payload, pos) else {
                    return;
                };
                pos = p2;
            }
            2 => {
                // Memory: limits
                let Ok(p2) = skip_wasm_limits(payload, pos) else {
                    return;
                };
                pos = p2;
            }
            3 => {
                // Global: valtype(1B) + mut(1B)
                pos = pos.saturating_add(2);
            }
            _ => return,
        }
    }
}

fn parse_wasm_exports(payload: &[u8], defined: &mut BTreeSet<String>) {
    let Ok((count, mut pos)) = read_uleb128(payload, 0) else {
        return;
    };
    for _ in 0..count {
        let Ok((name, rest)) = read_wasm_name(payload, pos) else {
            return;
        };
        pos = payload.len().saturating_sub(rest.len());
        if pos >= payload.len() {
            return;
        }
        let kind = payload[pos];
        pos += 1;
        let Ok((_, p2)) = read_uleb128(payload, pos) else {
            return;
        };
        pos = p2;
        if kind == 0 && !name.is_empty() {
            defined.insert(name);
        }
    }
}

fn parse_wasm_linking_symbols(
    payload: &[u8],
    defined: &mut BTreeSet<String>,
    undefined: &mut BTreeSet<String>,
) {
    // linking version (varuint32, expected 2)
    let Ok((_ver, mut pos)) = read_uleb128(payload, 0) else {
        return;
    };
    while pos < payload.len() {
        let sub_id = payload[pos];
        pos += 1;
        let Ok((sub_len, p2)) = read_uleb128(payload, pos) else {
            return;
        };
        pos = p2;
        let sub_end = pos.saturating_add(sub_len as usize);
        if sub_end > payload.len() {
            return;
        }
        // WASM_SYMBOL_TABLE = 8
        if sub_id == 8 {
            let sub = &payload[pos..sub_end];
            if let Ok((count, mut spos)) = read_uleb128(sub, 0) {
                for _ in 0..count {
                    if spos >= sub.len() {
                        break;
                    }
                    let kind = sub[spos];
                    spos += 1;
                    let Ok((flags, p_flags)) = read_uleb128(sub, spos) else {
                        break;
                    };
                    spos = p_flags;
                    let is_undef = (flags & 0x10) != 0;
                    let explicit_name = (flags & 0x40) != 0;
                    // SYMTAB_FUNCTION = 0, SYMTAB_DATA = 1, SYMTAB_GLOBAL = 2, SYMTAB_SECTION = 3
                    match kind {
                        0 | 2 => {
                            let Ok((_idx, p_idx)) = read_uleb128(sub, spos) else {
                                break;
                            };
                            spos = p_idx;
                            if !is_undef || explicit_name {
                                if let Ok((name, rest)) = read_wasm_name(sub, spos) {
                                    spos = sub.len().saturating_sub(rest.len());
                                    if kind == 0 && !name.is_empty() {
                                        if is_undef {
                                            undefined.insert(name);
                                        } else {
                                            defined.insert(name);
                                        }
                                    }
                                } else {
                                    break;
                                }
                            }
                        }
                        1 => {
                            let Ok((_name, rest)) = read_wasm_name(sub, spos) else {
                                break;
                            };
                            spos = sub.len().saturating_sub(rest.len());
                            if !is_undef {
                                let Ok((_, p1)) = read_uleb128(sub, spos) else {
                                    break;
                                };
                                let Ok((_, p2)) = read_uleb128(sub, p1) else {
                                    break;
                                };
                                let Ok((_, p3)) = read_uleb128(sub, p2) else {
                                    break;
                                };
                                spos = p3;
                            }
                        }
                        3 => {
                            let Ok((_, p1)) = read_uleb128(sub, spos) else {
                                break;
                            };
                            spos = p1;
                        }
                        _ => break,
                    }
                }
            }
        }
        pos = sub_end;
    }
}

fn skip_wasm_limits(data: &[u8], pos: usize) -> Result<usize, MatrixError> {
    if pos >= data.len() {
        return Err(MatrixError::InvalidArtifact(
            "truncated WASM limits".to_string(),
        ));
    }
    let flags = data[pos];
    let (_, p1) = read_uleb128(data, pos + 1)?;
    if (flags & 1) != 0 {
        let (_, p2) = read_uleb128(data, p1)?;
        Ok(p2)
    } else {
        Ok(p1)
    }
}

fn read_wasm_name(data: &[u8], pos: usize) -> Result<(String, &[u8]), MatrixError> {
    let (len, start) = read_uleb128(data, pos)?;
    let end = start.saturating_add(len as usize);
    if end > data.len() {
        return Err(MatrixError::InvalidArtifact(
            "truncated WASM name string".to_string(),
        ));
    }
    let s = String::from_utf8_lossy(&data[start..end]).into_owned();
    Ok((s, &data[end..]))
}

fn read_uleb128(data: &[u8], mut pos: usize) -> Result<(u64, usize), MatrixError> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if pos >= data.len() || shift >= 64 {
            return Err(MatrixError::InvalidArtifact(
                "invalid ULEB128 encoding in WASM binary".to_string(),
            ));
        }
        let b = data[pos];
        pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok((val, pos));
        }
        shift += 7;
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust LLVM Bitcode & Bitstream Scanner (ThinLTO / Full LTO Summaries)
// ---------------------------------------------------------------------------

/// Inspects an LLVM Bitcode (`.bc`) artifact, validating its magic header and scanning
/// LLVM bitstream top-level and `MODULE_BLOCK` subblocks to confirm ThinLTO / Full LTO summaries.
pub fn inspect_bitcode(bytes: &[u8]) -> Result<BitcodeInspection, MatrixError> {
    if bytes.len() < 8 {
        return Err(MatrixError::InvalidArtifact(format!(
            "LLVM bitcode too short ({} bytes)",
            bytes.len()
        )));
    }

    let magic_le = read_u32_le(bytes, 0)?;
    let (is_wrapper, bc_slice) = if bytes[0..4] == LLVM_BITCODE_MAGIC {
        (false, bytes)
    } else if magic_le == LLVM_BITCODE_WRAPPER_MAGIC {
        if bytes.len() < 20 {
            return Err(MatrixError::InvalidArtifact(
                "truncated LLVM bitcode wrapper (< 20 bytes)".to_string(),
            ));
        }
        let offset = read_u32_le(bytes, 8)? as usize;
        let size = read_u32_le(bytes, 12)? as usize;
        let slice = bytes
            .get(offset..offset.saturating_add(size))
            .ok_or_else(|| {
                MatrixError::InvalidArtifact("LLVM bitcode wrapper bounds out of range".to_string())
            })?;
        if slice.len() < 4 || slice[0..4] != LLVM_BITCODE_MAGIC {
            return Err(MatrixError::InvalidArtifact(
                "LLVM bitcode wrapper does not contain `BC\\xc0\\xde` payload".to_string(),
            ));
        }
        (true, slice)
    } else {
        return Err(MatrixError::InvalidArtifact(format!(
            "invalid LLVM bitcode magic: {:02x} {:02x} {:02x} {:02x}",
            bytes[0], bytes[1], bytes[2], bytes[3]
        )));
    };

    let (top_level_block_ids, module_subblock_ids) = scan_llvm_bitstream(bc_slice);

    let has_module_block = top_level_block_ids.contains(&8);
    let has_symtab_block = top_level_block_ids.contains(&25);
    let has_strtab_block = top_level_block_ids.contains(&23);
    // LLVM Bitcode standard block IDs (Bitcode/LLVMBitCodes.h):
    //   GLOBALVAL_SUMMARY_BLOCK_ID          = 20 (ThinLTO per-module summary index)
    //   FULL_LTO_GLOBALVAL_SUMMARY_BLOCK_ID = 24 (Full LTO summary index)
    let has_thinlto_summary = module_subblock_ids.contains(&20);
    let has_full_lto_summary = module_subblock_ids.contains(&24);

    Ok(BitcodeInspection {
        is_wrapper,
        magic_hex: format!(
            "{:02x}{:02x}{:02x}{:02x}",
            bytes[0], bytes[1], bytes[2], bytes[3]
        ),
        byte_len: bytes.len(),
        top_level_block_ids,
        module_subblock_ids,
        has_module_block,
        has_symtab_block,
        has_strtab_block,
        has_thinlto_summary,
        has_full_lto_summary,
    })
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    bit_end: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], bit_pos: usize, bit_end: usize) -> Self {
        let max_bits = data.len().saturating_mul(8);
        Self {
            data,
            bit_pos: bit_pos.min(max_bits),
            bit_end: bit_end.min(max_bits),
        }
    }

    fn read(&mut self, bits: usize) -> Option<u64> {
        if bits > 64 || self.bit_pos.saturating_add(bits) > self.bit_end {
            return None;
        }
        let mut val = 0u64;
        for i in 0..bits {
            let byte_idx = self.bit_pos >> 3;
            let bit_idx = self.bit_pos & 7;
            let bit = u64::from((self.data[byte_idx] >> bit_idx) & 1);
            val |= bit << i;
            self.bit_pos += 1;
        }
        Some(val)
    }

    fn read_vbr(&mut self, width: usize) -> Option<u64> {
        if !(2..=32).contains(&width) {
            return None;
        }
        let mut val = 0u64;
        let mut shift = 0u32;
        let mask = (1u64 << (width - 1)) - 1;
        let cont = 1u64 << (width - 1);
        loop {
            let chunk = self.read(width)?;
            if shift < 64 {
                val |= (chunk & mask).wrapping_shl(shift);
            }
            if (chunk & cont) == 0 {
                return Some(val);
            }
            shift = shift.saturating_add((width - 1) as u32);
            if shift > 70 {
                return None;
            }
        }
    }

    fn align32(&mut self) {
        let rem = self.bit_pos & 31;
        if rem != 0 {
            self.bit_pos = self.bit_pos.saturating_add(32 - rem).min(self.bit_end);
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum AbbrevOp {
    Literal,
    Fixed(usize),
    Vbr(usize),
    Array,
    Char6,
    Blob,
}

fn read_abbrev_def(br: &mut BitReader<'_>) -> Option<Vec<AbbrevOp>> {
    let n = br.read_vbr(5)? as usize;
    if n > 256 {
        return None;
    }
    let mut ops = Vec::with_capacity(n);
    for _ in 0..n {
        let is_lit = br.read(1)?;
        if is_lit == 1 {
            let _ = br.read_vbr(8)?;
            ops.push(AbbrevOp::Literal);
        } else {
            match br.read(3)? {
                1 => ops.push(AbbrevOp::Fixed(br.read_vbr(5)? as usize)),
                2 => ops.push(AbbrevOp::Vbr(br.read_vbr(5)? as usize)),
                3 => ops.push(AbbrevOp::Array),
                4 => ops.push(AbbrevOp::Char6),
                5 => ops.push(AbbrevOp::Blob),
                _ => return None,
            }
        }
    }
    Some(ops)
}

fn skip_abbrev_op(br: &mut BitReader<'_>, op: AbbrevOp) -> Option<()> {
    match op {
        AbbrevOp::Literal => Some(()),
        AbbrevOp::Fixed(w) => {
            if w <= 64 {
                br.read(w)?;
            } else {
                br.bit_pos = br.bit_pos.saturating_add(w);
            }
            Some(())
        }
        AbbrevOp::Vbr(w) => {
            br.read_vbr(w)?;
            Some(())
        }
        AbbrevOp::Char6 => {
            br.read(6)?;
            Some(())
        }
        AbbrevOp::Blob => {
            let nbytes = br.read_vbr(6)? as usize;
            br.align32();
            br.bit_pos = br.bit_pos.saturating_add(nbytes.saturating_mul(8));
            br.align32();
            if br.bit_pos <= br.bit_end {
                Some(())
            } else {
                None
            }
        }
        AbbrevOp::Array => None,
    }
}

fn skip_abbrev_record(br: &mut BitReader<'_>, ops: &[AbbrevOp]) -> Option<()> {
    let mut i = 0usize;
    while i < ops.len() {
        if matches!(ops[i], AbbrevOp::Array) {
            let cnt = br.read_vbr(6)? as usize;
            let elem = *ops.get(i + 1)?;
            for _ in 0..cnt {
                skip_abbrev_op(br, elem)?;
            }
            i += 2;
        } else {
            skip_abbrev_op(br, ops[i])?;
            i += 1;
        }
    }
    Some(())
}

fn scan_llvm_bitstream(bc: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let mut top_blocks = Vec::new();
    let mut module_subs = Vec::new();
    let mut blockinfo: BTreeMap<u32, Vec<Vec<AbbrevOp>>> = BTreeMap::new();

    let total_bits = bc.len().saturating_mul(8);
    let mut br = BitReader::new(bc, 32, total_bits);

    while br.bit_pos < total_bits {
        let Some(abbrev) = br.read(2) else {
            break;
        };
        if abbrev == 0 {
            br.align32();
            break;
        }
        if abbrev != 1 {
            break;
        }
        let (Some(bid), Some(new_ab)) = (br.read_vbr(8), br.read_vbr(4)) else {
            break;
        };
        br.align32();
        let Some(word_len) = br.read(32) else {
            break;
        };
        let body_start = br.bit_pos;
        let body_end = body_start.saturating_add((word_len as usize).saturating_mul(32));
        if body_end > total_bits {
            break;
        }
        top_blocks.push(bid as u32);

        if bid == 8 {
            // Scan inside MODULE_BLOCK (ID 8) for all subblocks (including BLOCKINFO=0,
            // GLOBALVAL_SUMMARY_BLOCK_ID=20, FULL_LTO_GLOBALVAL_SUMMARY_BLOCK_ID=24).
            let mut abbrevs = blockinfo.get(&8).cloned().unwrap_or_default();
            let mut mbr = BitReader::new(bc, body_start, body_end);
            let ab_w = (new_ab as usize).max(2);
            while mbr.bit_pos < body_end {
                let Some(a) = mbr.read(ab_w) else {
                    break;
                };
                match a {
                    0 => {
                        mbr.align32();
                        break;
                    }
                    1 => {
                        let (Some(sbid), Some(sab)) = (mbr.read_vbr(8), mbr.read_vbr(4)) else {
                            break;
                        };
                        mbr.align32();
                        let Some(swords) = mbr.read(32) else {
                            break;
                        };
                        let sstart = mbr.bit_pos;
                        let send = sstart.saturating_add((swords as usize).saturating_mul(32));
                        if send > body_end {
                            break;
                        }
                        module_subs.push(sbid as u32);
                        if sbid == 0 {
                            // BLOCKINFO_BLOCK: collect shared abbreviations for MODULE_BLOCK (ID 8).
                            let mut bbr = BitReader::new(bc, sstart, send);
                            let sab_w = (sab as usize).max(2);
                            let mut cur_bid: Option<u32> = None;
                            while bbr.bit_pos < send {
                                let Some(ba) = bbr.read(sab_w) else {
                                    break;
                                };
                                match ba {
                                    0 => {
                                        bbr.align32();
                                        break;
                                    }
                                    2 => {
                                        let Some(adef) = read_abbrev_def(&mut bbr) else {
                                            break;
                                        };
                                        if let Some(target_bid) = cur_bid {
                                            blockinfo
                                                .entry(target_bid)
                                                .or_default()
                                                .push(adef.clone());
                                            if target_bid == 8 {
                                                abbrevs.push(adef);
                                            }
                                        }
                                    }
                                    3 => {
                                        let (Some(code), Some(nops)) =
                                            (bbr.read_vbr(6), bbr.read_vbr(6))
                                        else {
                                            break;
                                        };
                                        let mut first = None;
                                        for i in 0..nops {
                                            let Some(v) = bbr.read_vbr(6) else {
                                                break;
                                            };
                                            if i == 0 {
                                                first = Some(v as u32);
                                            }
                                        }
                                        if code == 1 {
                                            // BLOCKINFO_CODE_SETBID
                                            cur_bid = first;
                                        }
                                    }
                                    _ => break,
                                }
                            }
                        }
                        mbr.bit_pos = send;
                    }
                    2 => {
                        let Some(adef) = read_abbrev_def(&mut mbr) else {
                            break;
                        };
                        abbrevs.push(adef);
                    }
                    3 => {
                        let (Some(_code), Some(nops)) = (mbr.read_vbr(6), mbr.read_vbr(6)) else {
                            break;
                        };
                        for _ in 0..nops {
                            if mbr.read_vbr(6).is_none() {
                                break;
                            }
                        }
                    }
                    other => {
                        let idx = (other as usize).saturating_sub(4);
                        let Some(ops) = abbrevs.get(idx) else {
                            break;
                        };
                        if skip_abbrev_record(&mut mbr, ops).is_none() {
                            break;
                        }
                    }
                }
            }
        }

        br.bit_pos = body_end;
    }

    (top_blocks, module_subs)
}

// ---------------------------------------------------------------------------
// Low-level safe byte readers (zero unsafe!)
// ---------------------------------------------------------------------------

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, MatrixError> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| MatrixError::InvalidArtifact(format!("truncated u16 at offset {off}")))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, MatrixError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| MatrixError::InvalidArtifact(format!("truncated u32 at offset {off}")))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, MatrixError> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or_else(|| MatrixError::InvalidArtifact(format!("truncated u64 at offset {off}")))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_cstr(table: &[u8], off: usize) -> String {
    if off >= table.len() {
        return String::new();
    }
    let slice = &table[off..];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

fn read_fixed_cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}
