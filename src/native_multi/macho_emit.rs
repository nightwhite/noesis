//! Zero-Linker macOS Mach-O 64-bit `.dylib` Direct Binary Emitter.
//!
//! Emits spec-compliant macOS Mach-O 64-bit (`MH_MAGIC_64 = 0xFEEDFACF`, `MH_DYLIB`)
//! dynamically linked shared libraries directly for:
//! - Apple Silicon ARM64 (`CPU_TYPE_ARM64 = 0x0100000C`, 16 KiB page-aligned)
//! - Intel x86_64 (`CPU_TYPE_X86_64 = 0x01000007`, 4 KiB page-aligned)
//!
//! Includes `LC_SEGMENT_64` (`__TEXT` with `__text` & `__const`, plus `__LINKEDIT`),
//! `LC_ID_DYLIB`, `LC_BUILD_VERSION` (macOS 13.0 / SDK 14.0), `LC_SYMTAB`, and
//! `LC_DYSYMTAB` with standard Mach-O underscore-prefixed external symbols (`_noesis_<fn>`).

use crate::native_multi::aarch64::CompiledSymbol;
use crate::native_multi::elf64_emit::EmittedBinary;

pub const MH_MAGIC_64: u32 = 0xFEED_FACF;
pub const CPU_TYPE_X86_64: u32 = 0x0100_0007;
pub const CPU_TYPE_ARM64: u32 = 0x0100_000C;
pub const CPU_SUBTYPE_ALL: u32 = 0;
pub const CPU_SUBTYPE_X86_64_ALL: u32 = 3;

const MH_DYLIB: u32 = 6;
const MH_NOUNDEFS: u32 = 0x1;
const MH_DYLDLINK: u32 = 0x4;
const MH_TWOLEVEL: u32 = 0x80;

const LC_SYMTAB: u32 = 0x02;
const LC_DYSYMTAB: u32 = 0x0B;
const LC_ID_DYLIB: u32 = 0x0D;
const LC_SEGMENT_64: u32 = 0x19;
const LC_BUILD_VERSION: u32 = 0x32;

const VM_PROT_READ: u32 = 1;
const VM_PROT_EXECUTE: u32 = 4;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Emits a complete macOS Mach-O 64-bit `.dylib` shared library with zero external linkers.
pub fn emit_macho64_dylib(
    cputype: u32,
    install_name: &str,
    code: &[u8],
    rodata: &[u8],
    symbols: &[CompiledSymbol],
    sym_prefix: &str,
) -> EmittedBinary {
    let is_arm64 = cputype == CPU_TYPE_ARM64;
    let page_size: usize = if is_arm64 { 0x4000 } else { 0x1000 };
    let cpusubtype = if is_arm64 {
        CPU_SUBTYPE_ALL
    } else {
        CPU_SUBTYPE_X86_64_ALL
    };

    // Build Mach-O string table (first byte NUL) and symbol list (`_noesis_<fn>`).
    let mut strtab = vec![0u8];
    let mut sym_entries: Vec<(String, u32, usize)> = Vec::with_capacity(symbols.len());
    for sym in symbols {
        let mname = if sym_prefix.is_empty() {
            format!("_{}", sym.name)
        } else {
            format!("_{sym_prefix}_{}", sym.name)
        };
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(mname.as_bytes());
        strtab.push(0);
        sym_entries.push((mname, strx, sym.offset));
    }
    while (strtab.len() & 7) != 0 {
        strtab.push(0);
    }

    // Load commands sizes:
    // 1. LC_SEGMENT_64 __TEXT: 72 + nsects * 80 (nsects = 1 or 2)
    let has_rodata = !rodata.is_empty();
    let nsects_text: u32 = if has_rodata { 2 } else { 1 };
    let lc_text_size = 72 + (nsects_text as usize) * 80;
    // 2. LC_SEGMENT_64 __LINKEDIT: 72
    let lc_linkedit_size = 72usize;
    // 3. LC_ID_DYLIB: 24 + aligned install_name + NUL
    let id_name_bytes = install_name.as_bytes();
    let lc_id_dylib_size = align_up(24 + id_name_bytes.len() + 1, 8);
    // 4. LC_BUILD_VERSION: 24 (platform=1 macOS, minos=13.0.0, sdk=14.0.0, ntools=0)
    let lc_build_ver_size = 24usize;
    // 5. LC_SYMTAB: 24
    let lc_symtab_size = 24usize;
    // 6. LC_DYSYMTAB: 80
    let lc_dysymtab_size = 80usize;

    let ncmds: u32 = 6;
    let sizeofcmds = lc_text_size
        + lc_linkedit_size
        + lc_id_dylib_size
        + lc_build_ver_size
        + lc_symtab_size
        + lc_dysymtab_size;

    let header_end = 32 + sizeofcmds;
    let text_off = align_up(header_end, 16);
    let rodata_off = align_up(text_off + code.len(), 16);
    let text_seg_end = align_up(rodata_off + rodata.len(), page_size);

    let linkedit_off = text_seg_end;
    let symoff = linkedit_off;
    let nsyms = sym_entries.len();
    let symtab_bytes = nsyms * 16;
    let stroff = align_up(symoff + symtab_bytes, 8);
    let linkedit_size = (stroff + strtab.len()) - linkedit_off;
    let linkedit_vmsize = align_up(linkedit_size.max(1), page_size);
    let total_size = linkedit_off + linkedit_size;

    let mut buf = vec![0u8; total_size];

    // 1. mach_header_64 (32 bytes)
    put_u32(&mut buf, 0, MH_MAGIC_64);
    put_u32(&mut buf, 4, cputype);
    put_u32(&mut buf, 8, cpusubtype);
    put_u32(&mut buf, 12, MH_DYLIB);
    put_u32(&mut buf, 16, ncmds);
    put_u32(&mut buf, 20, sizeofcmds as u32);
    put_u32(&mut buf, 24, MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL);
    put_u32(&mut buf, 28, 0); // reserved

    let mut lc = 32usize;

    // LC 1: LC_SEGMENT_64 (__TEXT)
    put_u32(&mut buf, lc, LC_SEGMENT_64);
    put_u32(&mut buf, lc + 4, lc_text_size as u32);
    put_fixed_str(&mut buf, lc + 8, 16, "__TEXT");
    put_u64(&mut buf, lc + 24, 0); // vmaddr
    put_u64(&mut buf, lc + 32, text_seg_end as u64); // vmsize
    put_u64(&mut buf, lc + 40, 0); // fileoff
    put_u64(&mut buf, lc + 48, text_seg_end as u64); // filesize
    put_u32(&mut buf, lc + 56, VM_PROT_READ | VM_PROT_EXECUTE); // maxprot
    put_u32(&mut buf, lc + 60, VM_PROT_READ | VM_PROT_EXECUTE); // initprot
    put_u32(&mut buf, lc + 64, nsects_text);
    put_u32(&mut buf, lc + 68, 0); // flags

    // section_64 #1: __TEXT,__text
    let s1 = lc + 72;
    put_fixed_str(&mut buf, s1, 16, "__text");
    put_fixed_str(&mut buf, s1 + 16, 16, "__TEXT");
    put_u64(&mut buf, s1 + 32, text_off as u64); // addr
    put_u64(&mut buf, s1 + 40, code.len() as u64); // size
    put_u32(&mut buf, s1 + 48, text_off as u32); // offset
    put_u32(&mut buf, s1 + 52, 4); // align = 2^4 = 16
    put_u32(&mut buf, s1 + 56, 0); // reloff
    put_u32(&mut buf, s1 + 60, 0); // nreloc
    put_u32(
        &mut buf,
        s1 + 64,
        S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
    );

    if has_rodata {
        let s2 = s1 + 80;
        put_fixed_str(&mut buf, s2, 16, "__const");
        put_fixed_str(&mut buf, s2 + 16, 16, "__TEXT");
        put_u64(&mut buf, s2 + 32, rodata_off as u64);
        put_u64(&mut buf, s2 + 40, rodata.len() as u64);
        put_u32(&mut buf, s2 + 48, rodata_off as u32);
        put_u32(&mut buf, s2 + 52, 4);
    }
    lc += lc_text_size;

    // LC 2: LC_SEGMENT_64 (__LINKEDIT)
    put_u32(&mut buf, lc, LC_SEGMENT_64);
    put_u32(&mut buf, lc + 4, lc_linkedit_size as u32);
    put_fixed_str(&mut buf, lc + 8, 16, "__LINKEDIT");
    put_u64(&mut buf, lc + 24, linkedit_off as u64);
    put_u64(&mut buf, lc + 32, linkedit_vmsize as u64);
    put_u64(&mut buf, lc + 40, linkedit_off as u64);
    put_u64(&mut buf, lc + 48, linkedit_size as u64);
    put_u32(&mut buf, lc + 56, VM_PROT_READ);
    put_u32(&mut buf, lc + 60, VM_PROT_READ);
    put_u32(&mut buf, lc + 64, 0);
    lc += lc_linkedit_size;

    // LC 3: LC_ID_DYLIB
    put_u32(&mut buf, lc, LC_ID_DYLIB);
    put_u32(&mut buf, lc + 4, lc_id_dylib_size as u32);
    put_u32(&mut buf, lc + 8, 24); // name offset
    put_u32(&mut buf, lc + 12, 2); // timestamp
    put_u32(&mut buf, lc + 16, 0x0001_0000); // current_version 1.0.0
    put_u32(&mut buf, lc + 20, 0x0001_0000); // compatibility_version 1.0.0
    buf[lc + 24..lc + 24 + id_name_bytes.len()].copy_from_slice(id_name_bytes);
    lc += lc_id_dylib_size;

    // LC 4: LC_BUILD_VERSION (macOS 13.0 / SDK 14.0)
    put_u32(&mut buf, lc, LC_BUILD_VERSION);
    put_u32(&mut buf, lc + 4, lc_build_ver_size as u32);
    put_u32(&mut buf, lc + 8, 1); // PLATFORM_MACOS
    put_u32(&mut buf, lc + 12, 0x000D_0000); // minos 13.0.0
    put_u32(&mut buf, lc + 16, 0x000E_0000); // sdk 14.0.0
    put_u32(&mut buf, lc + 20, 0); // ntools
    lc += lc_build_ver_size;

    // LC 5: LC_SYMTAB
    put_u32(&mut buf, lc, LC_SYMTAB);
    put_u32(&mut buf, lc + 4, lc_symtab_size as u32);
    put_u32(&mut buf, lc + 8, symoff as u32);
    put_u32(&mut buf, lc + 12, nsyms as u32);
    put_u32(&mut buf, lc + 16, stroff as u32);
    put_u32(&mut buf, lc + 20, strtab.len() as u32);
    lc += lc_symtab_size;

    // LC 6: LC_DYSYMTAB
    put_u32(&mut buf, lc, LC_DYSYMTAB);
    put_u32(&mut buf, lc + 4, lc_dysymtab_size as u32);
    put_u32(&mut buf, lc + 16, 0); // iextdefsym
    put_u32(&mut buf, lc + 20, nsyms as u32); // nextdefsym
    put_u32(&mut buf, lc + 24, nsyms as u32); // iundefsym
    put_u32(&mut buf, lc + 28, 0); // nundefsym

    // Payload: __text & __const
    buf[text_off..text_off + code.len()].copy_from_slice(code);
    if has_rodata {
        buf[rodata_off..rodata_off + rodata.len()].copy_from_slice(rodata);
    }

    // Symbol table (`nlist_64`: 16 bytes each)
    let mut exported_symbols = Vec::with_capacity(sym_entries.len());
    for (i, (name, strx, fn_off)) in sym_entries.iter().enumerate() {
        let o = symoff + i * 16;
        put_u32(&mut buf, o, *strx);
        buf[o + 4] = 0x0F; // N_SECT (0x0E) | N_EXT (0x01)
        buf[o + 5] = 1; // n_sect = 1 (__TEXT,__text)
        put_u16(&mut buf, o + 6, 0); // n_desc
        put_u64(&mut buf, o + 8, (text_off + *fn_off) as u64);
        exported_symbols.push((name.clone(), *fn_off));
    }

    // String table
    buf[stroff..stroff + strtab.len()].copy_from_slice(&strtab);

    EmittedBinary {
        bytes: buf,
        text_file_offset: text_off,
        text_size: code.len(),
        exported_symbols,
    }
}

fn put_fixed_str(buf: &mut [u8], off: usize, len: usize, s: &str) {
    let b = s.as_bytes();
    let n = b.len().min(len);
    buf[off..off + n].copy_from_slice(&b[..n]);
}

fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
