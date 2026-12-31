//! Zero-Linker Windows PE32+ (`.dll` / `.exe`) Direct Binary Emitter & Verifier.
//!
//! Emits spec-compliant Windows PE32+ 64-bit binaries directly without `link.exe`,
//! `lld-link`, or MSVC SDKs for:
//! - Windows x86-64 (`IMAGE_FILE_MACHINE_AMD64 = 0x8664`) with automatic Microsoft x64
//!   ABI -> System V AMD64 ABI thunks on every exported function!
//! - Windows ARM64 (`IMAGE_FILE_MACHINE_ARM64 = 0xAA64`) with direct AAPCS64 NEON code!
//!
//! Includes DOS `MZ` header, `PE\0\0` signature, COFF FileHeader, PE32+ OptionalHeader
//! (`Magic = 0x020B`, computed Windows PE `CheckSum`), `.text` (`DllMain` / entry stub +
//! functions), `.rdata`, and `.edata` (`IMAGE_EXPORT_DIRECTORY` with sorted ASCII export
//! names, exact RVAs, and ordinals).

use crate::native_multi::aarch64::CompiledSymbol;
use crate::native_multi::elf64_emit::EmittedBinary;

pub const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
pub const IMAGE_FILE_MACHINE_ARM64: u16 = 0xAA64;

const IMAGE_FILE_EXECUTABLE_IMAGE: u16 = 0x0002;
const IMAGE_FILE_LARGE_ADDRESS_AWARE: u16 = 0x0020;
const IMAGE_FILE_DLL: u16 = 0x2000;

const PE32_PLUS_MAGIC: u16 = 0x020B;
const SUBSYSTEM_WINDOWS_CUI: u16 = 3;
const DLL_CHAR_HIGH_ENTROPY_VA: u16 = 0x0020;
const DLL_CHAR_DYNAMIC_BASE: u16 = 0x0040;
const DLL_CHAR_NX_COMPAT: u16 = 0x0100;

const SCN_CNT_CODE: u32 = 0x0000_0020;
const SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const SCN_MEM_READ: u32 = 0x4000_0000;

const SECTION_ALIGN: usize = 0x1000;
const FILE_ALIGN: usize = 0x200;

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Emits a 32-byte Win64 -> SysV AMD64 ABI wrapper thunk jumping into `target_off`
/// (relative to the start of `.text`).
///
/// Win64 integer args: `rcx, rdx, r8, r9, [rsp+40], [rsp+48]` (and `rdi, rsi` callee-saved).
/// SysV  integer args: `rdi, rsi, rdx, rcx, r8, r9`.
fn emit_win64_to_sysv_thunk(buf: &mut Vec<u8>, target_off: usize) {
    // push rdi (0x57); push rsi (0x56); sub rsp, 8 (48 83 ec 08) -> 16-byte aligned for call
    // Note: stack before push had return addr (8 mod 16). +2 pushes = +16 -> +8 = 0 mod 16!
    // Caller stack args `[rsp_orig+40]` and `[rsp_orig+48]` are now at `[rsp+64]` and `[rsp+72]`.
    buf.extend_from_slice(&[
        0x57, // push rdi
        0x56, // push rsi
        0x48, 0x83, 0xEC, 0x08, // sub rsp, 8
        0x4D, 0x89, 0xC2, // mov r10, r8
        0x4D, 0x89, 0xCB, // mov r11, r9
        0x48, 0x89, 0xCF, // mov rdi, rcx
        0x48, 0x89, 0xD6, // mov rsi, rdx
        0x4C, 0x89, 0xD2, // mov rdx, r10
        0x4C, 0x89, 0xD9, // mov rcx, r11
        0x4C, 0x8B, 0x44, 0x24, 0x40, // mov r8, [rsp + 0x40]
        0x4C, 0x8B, 0x4C, 0x24, 0x48, // mov r9, [rsp + 0x48]
    ]);
    // call rel32 to `target_off`
    let call_next = buf.len() + 5;
    let rel = (target_off as isize) - (call_next as isize);
    buf.push(0xE8);
    buf.extend_from_slice(&(rel as i32).to_le_bytes());
    buf.extend_from_slice(&[
        0x48, 0x83, 0xC4, 0x08, // add rsp, 8
        0x5E, // pop rsi
        0x5F, // pop rdi
        0xC3, // ret
    ]);
}

/// Emits a complete Windows PE32+ `.dll` or `.exe` binary directly with zero external linkers.
pub fn emit_pe32plus(
    machine: u16,
    is_dll: bool,
    dll_name: &str,
    code: &[u8],
    rodata: &[u8],
    symbols: &[CompiledSymbol],
    sym_prefix: &str,
) -> EmittedBinary {
    // 1. Assemble `.text`:
    //    - Entry stub at offset 0 (`DllMain` returning 1 / `mainCRTStartup` returning 0)
    //    - Raw compiled machine code at 16-byte aligned `code_base_off`
    //    - For AMD64: Win64 -> SysV thunks appended after `code` (each exported RVA points to thunk)
    let mut text = Vec::with_capacity(code.len() + symbols.len() * 48 + 32);
    if machine == IMAGE_FILE_MACHINE_AMD64 {
        if is_dll {
            // mov eax, 1; ret
            text.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
        } else {
            // xor eax, eax; ret
            text.extend_from_slice(&[0x31, 0xC0, 0xC3]);
        }
    } else {
        // ARM64: movz w0, #1/#0; ret
        let mov_w0: u32 = if is_dll { 0x5280_0020 } else { 0x5280_0000 };
        text.extend_from_slice(&mov_w0.to_le_bytes());
        text.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
    }
    while (text.len() & 15) != 0 {
        text.push(if machine == IMAGE_FILE_MACHINE_AMD64 {
            0x90
        } else {
            0x00
        });
    }

    let code_base_off = text.len();
    text.extend_from_slice(code);

    let mut export_pairs: Vec<(String, usize)> = Vec::with_capacity(symbols.len());
    for sym in symbols {
        let exp_name = if sym_prefix.is_empty() {
            sym.name.clone()
        } else {
            format!("{sym_prefix}_{}", sym.name)
        };
        let target_in_text = code_base_off + sym.offset;
        let export_off_in_text = if machine == IMAGE_FILE_MACHINE_AMD64 {
            while (text.len() & 15) != 0 {
                text.push(0x90);
            }
            let thunk_off = text.len();
            emit_win64_to_sysv_thunk(&mut text, target_in_text);
            thunk_off
        } else {
            target_in_text
        };
        export_pairs.push((exp_name, export_off_in_text));
    }
    // PE Export Name Pointer Table MUST be sorted lexicographically by ASCII name!
    export_pairs.sort_by(|a, b| a.0.cmp(&b.0));

    // 2. Plan section layout:
    //    Headers: 0x000..0x200 (SizeOfHeaders = 0x200)
    //    .text  : RVA 0x1000
    //    .rdata : RVA after .text (always emitted even if tiny, 16-byte pad)
    //    .edata : RVA after .rdata (contains IMAGE_EXPORT_DIRECTORY)
    let rdata_payload = if rodata.is_empty() {
        b"noesis-pe32+\0\0\0\0".to_vec()
    } else {
        rodata.to_vec()
    };

    let text_rva = SECTION_ALIGN;
    let text_raw_size = align_up(text.len(), FILE_ALIGN);
    let text_virt_size = text.len();

    let rdata_rva = text_rva + align_up(text_virt_size, SECTION_ALIGN);
    let rdata_raw_size = align_up(rdata_payload.len(), FILE_ALIGN);
    let rdata_virt_size = rdata_payload.len();

    let edata_rva = rdata_rva + align_up(rdata_virt_size, SECTION_ALIGN);
    let edata = build_edata_section(edata_rva, text_rva, dll_name, &export_pairs);
    let edata_virt_size = edata.len();
    let edata_raw_size = align_up(edata_virt_size, FILE_ALIGN);

    let size_of_headers = FILE_ALIGN;
    let text_file_off = size_of_headers;
    let rdata_file_off = text_file_off + text_raw_size;
    let edata_file_off = rdata_file_off + rdata_raw_size;
    let total_file_size = edata_file_off + edata_raw_size;
    let size_of_image = edata_rva + align_up(edata_virt_size, SECTION_ALIGN);

    let mut buf = vec![0u8; total_file_size];

    // DOS Header (`MZ`) + `e_lfanew = 0x80`
    buf[0] = b'M';
    buf[1] = b'Z';
    put_u16(&mut buf, 2, 0x0090);
    put_u16(&mut buf, 4, 0x0003);
    put_u16(&mut buf, 8, 0x0004);
    put_u16(&mut buf, 12, 0xFFFF);
    put_u16(&mut buf, 16, 0x00B8);
    put_u16(&mut buf, 24, 0x0040);
    put_u32(&mut buf, 0x3C, 0x80); // e_lfanew

    // PE Signature at 0x80
    let pe_off = 0x80usize;
    buf[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");

    // COFF File Header (20 bytes at 0x84)
    let coff = pe_off + 4;
    let num_sections = 3u16;
    let opt_hdr_size = 240u16; // PE32+ standard OptionalHeader (112 + 16*8)
    let mut chars = IMAGE_FILE_EXECUTABLE_IMAGE | IMAGE_FILE_LARGE_ADDRESS_AWARE;
    if is_dll {
        chars |= IMAGE_FILE_DLL;
    }
    put_u16(&mut buf, coff, machine);
    put_u16(&mut buf, coff + 2, num_sections);
    put_u32(&mut buf, coff + 4, 0); // TimeDateStamp (deterministic)
    put_u32(&mut buf, coff + 8, 0); // PointerToSymbolTable
    put_u32(&mut buf, coff + 12, 0); // NumberOfSymbols
    put_u16(&mut buf, coff + 16, opt_hdr_size);
    put_u16(&mut buf, coff + 18, chars);

    // PE32+ Optional Header (240 bytes at 0x98)
    let opt = coff + 20;
    let image_base: u64 = if is_dll {
        0x0000_0001_8000_0000
    } else {
        0x0000_0001_4000_0000
    };
    put_u16(&mut buf, opt, PE32_PLUS_MAGIC);
    buf[opt + 2] = 14; // MajorLinkerVersion
    buf[opt + 3] = 0;
    put_u32(&mut buf, opt + 4, text_raw_size as u32); // SizeOfCode
    put_u32(&mut buf, opt + 8, (rdata_raw_size + edata_raw_size) as u32); // SizeOfInitializedData
    put_u32(&mut buf, opt + 16, text_rva as u32); // AddressOfEntryPoint
    put_u32(&mut buf, opt + 20, text_rva as u32); // BaseOfCode
    put_u64(&mut buf, opt + 24, image_base);
    put_u32(&mut buf, opt + 32, SECTION_ALIGN as u32);
    put_u32(&mut buf, opt + 36, FILE_ALIGN as u32);
    put_u16(&mut buf, opt + 40, 6); // MajorOperatingSystemVersion (6.0+)
    put_u16(&mut buf, opt + 48, 6); // MajorSubsystemVersion (6.0+)
    put_u32(&mut buf, opt + 56, size_of_image as u32);
    put_u32(&mut buf, opt + 60, size_of_headers as u32);
    let checksum_off = opt + 64;
    put_u16(&mut buf, opt + 68, SUBSYSTEM_WINDOWS_CUI);
    put_u16(
        &mut buf,
        opt + 70,
        DLL_CHAR_HIGH_ENTROPY_VA | DLL_CHAR_DYNAMIC_BASE | DLL_CHAR_NX_COMPAT,
    );
    put_u64(&mut buf, opt + 72, 0x0010_0000); // SizeOfStackReserve
    put_u64(&mut buf, opt + 80, 0x0000_1000); // SizeOfStackCommit
    put_u64(&mut buf, opt + 88, 0x0010_0000); // SizeOfHeapReserve
    put_u64(&mut buf, opt + 96, 0x0000_1000); // SizeOfHeapCommit
    put_u32(&mut buf, opt + 108, 16); // NumberOfRvaAndSizes

    // DataDirectory[0]: Export Table -> .edata
    put_u32(&mut buf, opt + 112, edata_rva as u32);
    put_u32(&mut buf, opt + 116, edata_virt_size as u32);

    // Section Table (3 * 40 bytes immediately after Optional Header)
    let sect = opt + opt_hdr_size as usize;
    write_pe_section(
        &mut buf,
        sect,
        b".text\0\0\0",
        text_virt_size,
        text_rva,
        text_raw_size,
        text_file_off,
        SCN_CNT_CODE | SCN_MEM_EXECUTE | SCN_MEM_READ,
    );
    write_pe_section(
        &mut buf,
        sect + 40,
        b".rdata\0\0",
        rdata_virt_size,
        rdata_rva,
        rdata_raw_size,
        rdata_file_off,
        SCN_CNT_INITIALIZED_DATA | SCN_MEM_READ,
    );
    write_pe_section(
        &mut buf,
        sect + 80,
        b".edata\0\0",
        edata_virt_size,
        edata_rva,
        edata_raw_size,
        edata_file_off,
        SCN_CNT_INITIALIZED_DATA | SCN_MEM_READ,
    );

    // Copy section payloads
    buf[text_file_off..text_file_off + text.len()].copy_from_slice(&text);
    buf[rdata_file_off..rdata_file_off + rdata_payload.len()].copy_from_slice(&rdata_payload);
    buf[edata_file_off..edata_file_off + edata.len()].copy_from_slice(&edata);

    // Compute and store standard Windows PE CheckSum
    let csum = compute_pe_checksum(&buf, checksum_off);
    put_u32(&mut buf, checksum_off, csum);

    // Return exported symbol offsets relative to raw `.text` payload
    EmittedBinary {
        bytes: buf,
        text_file_offset: text_file_off + code_base_off,
        text_size: code.len(),
        exported_symbols: symbols
            .iter()
            .map(|s| {
                let n = if sym_prefix.is_empty() {
                    s.name.clone()
                } else {
                    format!("{sym_prefix}_{}", s.name)
                };
                (n, s.offset)
            })
            .collect(),
    }
}

fn build_edata_section(
    edata_rva: usize,
    text_rva: usize,
    dll_name: &str,
    exports: &[(String, usize)],
) -> Vec<u8> {
    let n = exports.len();
    // IMAGE_EXPORT_DIRECTORY (40 bytes)
    // Export Address Table: n * 4
    // Name Pointer Table  : n * 4
    // Ordinal Table       : n * 2
    // Strings: dll_name\0 + each export name\0
    let eat_off = 40usize;
    let npt_off = eat_off + n * 4;
    let ord_off = npt_off + n * 4;
    let mut str_cursor = align_up(ord_off + n * 2, 4);

    let dll_name_off = str_cursor;
    str_cursor += dll_name.len() + 1;
    let mut name_offs = Vec::with_capacity(n);
    for (name, _) in exports {
        name_offs.push(str_cursor);
        str_cursor += name.len() + 1;
    }

    let mut ed = vec![0u8; str_cursor];
    put_u32(&mut ed, 12, (edata_rva + dll_name_off) as u32); // Name RVA
    put_u32(&mut ed, 16, 1); // Base ordinal
    put_u32(&mut ed, 20, n as u32); // NumberOfFunctions
    put_u32(&mut ed, 24, n as u32); // NumberOfNames
    put_u32(&mut ed, 28, (edata_rva + eat_off) as u32); // AddressOfFunctions
    put_u32(&mut ed, 32, (edata_rva + npt_off) as u32); // AddressOfNames
    put_u32(&mut ed, 36, (edata_rva + ord_off) as u32); // AddressOfNameOrdinals

    for (i, (name, text_off)) in exports.iter().enumerate() {
        put_u32(&mut ed, eat_off + i * 4, (text_rva + *text_off) as u32);
        put_u32(&mut ed, npt_off + i * 4, (edata_rva + name_offs[i]) as u32);
        put_u16(&mut ed, ord_off + i * 2, i as u16);
        let no = name_offs[i];
        ed[no..no + name.len()].copy_from_slice(name.as_bytes());
    }
    ed[dll_name_off..dll_name_off + dll_name.len()].copy_from_slice(dll_name.as_bytes());
    ed
}

#[allow(clippy::too_many_arguments)]
fn write_pe_section(
    buf: &mut [u8],
    off: usize,
    name: &[u8; 8],
    virt_size: usize,
    virt_addr: usize,
    raw_size: usize,
    raw_ptr: usize,
    chars: u32,
) {
    buf[off..off + 8].copy_from_slice(name);
    put_u32(buf, off + 8, virt_size as u32);
    put_u32(buf, off + 12, virt_addr as u32);
    put_u32(buf, off + 16, raw_size as u32);
    put_u32(buf, off + 20, raw_ptr as u32);
    put_u32(buf, off + 36, chars);
}

/// Standard Windows `CheckSumMappedFile` algorithm (16-bit one's-complement folded sum + file len).
pub fn compute_pe_checksum(bytes: &[u8], checksum_offset: usize) -> u32 {
    let mut sum: u64 = 0;
    let mut i = 0usize;
    while i < bytes.len() {
        if i == checksum_offset || i == checksum_offset + 2 {
            i += 2;
            continue;
        }
        let lo = u64::from(bytes[i]);
        let hi = if i + 1 < bytes.len() {
            u64::from(bytes[i + 1])
        } else {
            0
        };
        let word = lo | (hi << 8);
        sum += word;
        sum = (sum & 0xFFFF) + (sum >> 16);
        i += 2;
    }
    sum = (sum & 0xFFFF) + (sum >> 16);
    (sum as u32).wrapping_add(bytes.len() as u32)
}

/// Parsed summary of a Windows PE32+ binary's headers and Export Directory.
#[derive(Debug, Clone)]
pub struct PeExportInfo {
    pub machine: u16,
    pub is_dll: bool,
    pub checksum_valid: bool,
    pub exports: Vec<(String, u32)>,
}

/// Pure-Rust verifier that parses a PE32+ binary, validates its DOS/PE headers,
/// PE CheckSum, and `.edata` Export Directory Table.
pub fn parse_pe_exports(bytes: &[u8]) -> Result<PeExportInfo, String> {
    if bytes.len() < 0x100 || &bytes[0..2] != b"MZ" {
        return Err("not a valid DOS MZ executable".to_string());
    }
    let pe_off = u32::from_le_bytes(bytes[0x3C..0x40].try_into().unwrap()) as usize;
    if pe_off + 24 > bytes.len() || &bytes[pe_off..pe_off + 4] != b"PE\0\0" {
        return Err("missing PE\\0\\0 signature".to_string());
    }
    let coff = pe_off + 4;
    let machine = u16::from_le_bytes(bytes[coff..coff + 2].try_into().unwrap());
    let num_sections = u16::from_le_bytes(bytes[coff + 2..coff + 4].try_into().unwrap()) as usize;
    let opt_size = u16::from_le_bytes(bytes[coff + 16..coff + 18].try_into().unwrap()) as usize;
    let chars = u16::from_le_bytes(bytes[coff + 18..coff + 20].try_into().unwrap());
    let is_dll = (chars & IMAGE_FILE_DLL) != 0;

    let opt = coff + 20;
    let magic = u16::from_le_bytes(bytes[opt..opt + 2].try_into().unwrap());
    if magic != PE32_PLUS_MAGIC {
        return Err(format!("expected PE32+ magic 0x020B, got 0x{magic:04X}"));
    }
    let stored_csum = u32::from_le_bytes(bytes[opt + 64..opt + 68].try_into().unwrap());
    let calc_csum = compute_pe_checksum(bytes, opt + 64);
    let checksum_valid = stored_csum == calc_csum;

    let exp_rva = u32::from_le_bytes(bytes[opt + 112..opt + 116].try_into().unwrap()) as usize;
    let sect_off = opt + opt_size;
    let mut sections: Vec<(usize, usize, usize)> = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let s = sect_off + i * 40;
        let v_size = u32::from_le_bytes(bytes[s + 8..s + 12].try_into().unwrap()) as usize;
        let v_addr = u32::from_le_bytes(bytes[s + 12..s + 16].try_into().unwrap()) as usize;
        let r_ptr = u32::from_le_bytes(bytes[s + 20..s + 24].try_into().unwrap()) as usize;
        sections.push((v_addr, v_size.max(0x200), r_ptr));
    }

    let rva_to_off = |rva: usize| -> Option<usize> {
        for &(va, vs, rp) in &sections {
            if rva >= va && rva < va + vs {
                return Some(rp + (rva - va));
            }
        }
        None
    };

    let mut exports = Vec::new();
    if exp_rva != 0 {
        let ed = rva_to_off(exp_rva).ok_or("export directory RVA out of section bounds")?;
        let num_names = u32::from_le_bytes(bytes[ed + 24..ed + 28].try_into().unwrap()) as usize;
        let eat_rva = u32::from_le_bytes(bytes[ed + 28..ed + 32].try_into().unwrap()) as usize;
        let npt_rva = u32::from_le_bytes(bytes[ed + 32..ed + 36].try_into().unwrap()) as usize;
        let ord_rva = u32::from_le_bytes(bytes[ed + 36..ed + 40].try_into().unwrap()) as usize;
        let eat_off = rva_to_off(eat_rva).ok_or("EAT RVA invalid")?;
        let npt_off = rva_to_off(npt_rva).ok_or("NPT RVA invalid")?;
        let ord_off = rva_to_off(ord_rva).ok_or("ORD RVA invalid")?;

        for i in 0..num_names {
            let name_rva = u32::from_le_bytes(
                bytes[npt_off + i * 4..npt_off + i * 4 + 4]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let ord = u16::from_le_bytes(
                bytes[ord_off + i * 2..ord_off + i * 2 + 2]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let fn_rva = u32::from_le_bytes(
                bytes[eat_off + ord * 4..eat_off + ord * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            let name_off = rva_to_off(name_rva).ok_or("export name RVA invalid")?;
            let end = bytes[name_off..].iter().position(|&b| b == 0).unwrap_or(0);
            let name = String::from_utf8_lossy(&bytes[name_off..name_off + end]).to_string();
            exports.push((name, fn_rva));
        }
    }

    Ok(PeExportInfo {
        machine,
        is_dll,
        checksum_valid,
        exports,
    })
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
