//! Zero-Linker ELF64 Shared Library (`ET_DYN`) & Standalone Static Executable (`ET_EXEC`)
//! Direct Binary Emitter.
//!
//! Emits complete, spec-compliant ELF64 `.so` shared libraries and zero-libc standalone
//! static `ET_EXEC` executables for `EM_AARCH64 (183)` and `EM_X86_64 (62)` with full
//! Program Headers and Section Header Tables (passes `readelf -h -l -S`, `file(1)`, and
//! `noesis::release_matrix::inspect::inspect_object`).

use crate::native_multi::aarch64::CompiledSymbol;

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;
pub const ELF64_EXEC_VADDR: usize = 0x40_0000;
const START_STUB_LEN: usize = 16;

/// Metadata about where `.text` was placed inside the emitted ELF64 binary.
#[derive(Debug, Clone)]
pub struct EmittedBinary {
    pub bytes: Vec<u8>,
    pub text_file_offset: usize,
    pub text_size: usize,
    pub exported_symbols: Vec<(String, usize)>, // (exported_name, offset_within_text)
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn elf_sysv_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &b in name {
        h = (h << 4).wrapping_add(u32::from(b));
        let g = h & 0xF000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

/// Emits a complete ELF64 `ET_DYN` shared object with exported symbols `noesis_<fn>`.
pub fn emit_elf64_shared_lib(
    e_machine: u16,
    code: &[u8],
    rodata: &[u8],
    symbols: &[CompiledSymbol],
    sym_prefix: &str,
) -> EmittedBinary {
    // 1. Build `.dynstr` and `.dynsym` (entry 0 is STN_UNDEF).
    let mut dynstr = vec![0u8];
    let mut exported_names: Vec<(String, usize, usize, u32)> = Vec::with_capacity(symbols.len());
    for sym in symbols {
        let exp_name = if sym_prefix.is_empty() {
            sym.name.clone()
        } else {
            format!("{sym_prefix}_{}", sym.name)
        };
        let str_off = dynstr.len() as u32;
        dynstr.extend_from_slice(exp_name.as_bytes());
        dynstr.push(0);
        exported_names.push((exp_name, sym.offset, sym.size, str_off));
    }

    // 2. Build SysV `.hash` table (`nbucket`, `nchain`, buckets[], chains[]).
    let nchain = (exported_names.len() + 1) as u32;
    let nbucket = nchain.max(1);
    let mut buckets = vec![0u32; nbucket as usize];
    let mut chains = vec![0u32; nchain as usize];
    for (i, (name, _, _, _)) in exported_names.iter().enumerate() {
        let sym_idx = (i + 1) as u32;
        let b = (elf_sysv_hash(name.as_bytes()) % nbucket) as usize;
        chains[sym_idx as usize] = buckets[b];
        buckets[b] = sym_idx;
    }
    let mut hash_bytes = Vec::with_capacity((2 + nbucket as usize + nchain as usize) * 4);
    hash_bytes.extend_from_slice(&nbucket.to_le_bytes());
    hash_bytes.extend_from_slice(&nchain.to_le_bytes());
    for b in buckets {
        hash_bytes.extend_from_slice(&b.to_le_bytes());
    }
    for c in chains {
        hash_bytes.extend_from_slice(&c.to_le_bytes());
    }

    // 3. Build `.shstrtab`
    let mut shstrtab = vec![0u8];
    let mut add_shstr = |s: &str| -> u32 {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(s.as_bytes());
        shstrtab.push(0);
        off
    };
    let sh_hash = add_shstr(".hash");
    let sh_dynsym = add_shstr(".dynsym");
    let sh_dynstr = add_shstr(".dynstr");
    let sh_text = add_shstr(".text");
    let sh_rodata = add_shstr(".rodata");
    let sh_dynamic = add_shstr(".dynamic");
    let sh_shstrtab = add_shstr(".shstrtab");

    // 4. Layout inside a single RX+R PT_LOAD (file offset == vaddr) + PT_DYNAMIC:
    //    0x0000: ELF64 header (64B)
    //    0x0040: Program headers (2 on AArch64; 3 on x86-64, ending at 0x00e8)
    //    0x0100: .hash, .dynsym, .dynstr, .dynamic
    //    0x1000: .text (page-aligned RX)
    //    aligned: .rodata
    //    aligned: .shstrtab
    //    aligned: Section Header Table (8 entries * 64B)
    let phoff = 64usize;
    let phnum = if e_machine == EM_X86_64 { 3 } else { 2 };

    let hash_off = 0x100usize;
    let dynsym_off = align_up(hash_off + hash_bytes.len(), 8);
    let dynsym_size = (exported_names.len() + 1) * 24;
    let dynstr_off = align_up(dynsym_off + dynsym_size, 8);
    let dynamic_off = align_up(dynstr_off + dynstr.len(), 8);
    let dynamic_size = 7 * 16; // 6 tags + DT_NULL

    let text_off = align_up(dynamic_off + dynamic_size, 0x1000);
    let text_size = code.len().max(4);
    let rodata_off = align_up(text_off + text_size, 16);
    let rodata_size = rodata.len();

    let load_end = rodata_off + rodata_size;
    let shstrtab_off = align_up(load_end, 8);
    let shoff = align_up(shstrtab_off + shstrtab.len(), 8);
    let shnum = 8u16;
    let total_size = shoff + (shnum as usize) * 64;

    let mut buf = vec![0u8; total_size];

    // Write ELF64 Header (64 bytes)
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[7] = 0; // ELFOSABI_NONE
    put_u16(&mut buf, 16, 3); // ET_DYN
    put_u16(&mut buf, 18, e_machine);
    put_u32(&mut buf, 20, 1); // EV_CURRENT
    put_u64(&mut buf, 24, text_off as u64); // e_entry
    put_u64(&mut buf, 32, phoff as u64); // e_phoff
    put_u64(&mut buf, 40, shoff as u64); // e_shoff
    put_u32(&mut buf, 48, 0); // e_flags
    put_u16(&mut buf, 52, 64); // e_ehsize
    put_u16(&mut buf, 54, 56); // e_phentsize
    put_u16(&mut buf, 56, phnum);
    put_u16(&mut buf, 58, 64); // e_shentsize
    put_u16(&mut buf, 60, shnum);
    put_u16(&mut buf, 62, 7); // e_shstrndx (.shstrtab is section #7)

    // Program Header 0: PT_LOAD (PF_R | PF_X = 5)
    put_u32(&mut buf, phoff, 1); // PT_LOAD
    put_u32(&mut buf, phoff + 4, 5); // PF_R | PF_X
    put_u64(&mut buf, phoff + 8, 0); // p_offset
    put_u64(&mut buf, phoff + 16, 0); // p_vaddr
    put_u64(&mut buf, phoff + 24, 0); // p_paddr
    put_u64(&mut buf, phoff + 32, load_end as u64);
    put_u64(&mut buf, phoff + 40, load_end as u64);
    put_u64(&mut buf, phoff + 48, 0x1000);

    // Keep PT_DYNAMIC read-only, matching the RX PT_LOAD. glibc uses PF_W
    // to decide whether it may relocate dynamic-table pointers in place.
    let ph1 = phoff + 56;
    put_u32(&mut buf, ph1, 2); // PT_DYNAMIC
    put_u32(&mut buf, ph1 + 4, 4); // PF_R
    put_u64(&mut buf, ph1 + 8, dynamic_off as u64);
    put_u64(&mut buf, ph1 + 16, dynamic_off as u64);
    put_u64(&mut buf, ph1 + 24, dynamic_off as u64);
    put_u64(&mut buf, ph1 + 32, dynamic_size as u64);
    put_u64(&mut buf, ph1 + 40, dynamic_size as u64);
    put_u64(&mut buf, ph1 + 48, 8);

    // glibc on x86-64 treats a missing PT_GNU_STACK as requiring an executable
    // stack. This marker occupies existing padding and maps no bytes.
    if e_machine == EM_X86_64 {
        let stack = ph1 + 56;
        put_u32(&mut buf, stack, 0x6474_e551); // PT_GNU_STACK
        put_u32(&mut buf, stack + 4, 6); // PF_R | PF_W
        put_u64(&mut buf, stack + 48, 16); // p_align; addresses and sizes stay zero
    }

    // Copy .hash, .dynsym, .dynstr, .dynamic, .text, .rodata, .shstrtab
    buf[hash_off..hash_off + hash_bytes.len()].copy_from_slice(&hash_bytes);

    let mut exported_symbols = Vec::with_capacity(exported_names.len());
    for (i, (name, fn_off, fn_size, str_off)) in exported_names.iter().enumerate() {
        let entry = dynsym_off + (i + 1) * 24;
        put_u32(&mut buf, entry, *str_off);
        buf[entry + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
        buf[entry + 5] = 0; // STV_DEFAULT
        put_u16(&mut buf, entry + 6, 4); // shndx = 4 (.text)
        put_u64(&mut buf, entry + 8, (text_off + *fn_off) as u64);
        put_u64(&mut buf, entry + 16, *fn_size as u64);
        exported_symbols.push((name.clone(), *fn_off));
    }

    buf[dynstr_off..dynstr_off + dynstr.len()].copy_from_slice(&dynstr);

    // .dynamic tags
    let dyn_entries: [(u64, u64); 7] = [
        (4, hash_off as u64),      // DT_HASH
        (5, dynstr_off as u64),    // DT_STRTAB
        (6, dynsym_off as u64),    // DT_SYMTAB
        (10, dynstr.len() as u64), // DT_STRSZ
        (11, 24),                  // DT_SYMENT
        (0x6fff_fffb, 0),          // DT_FLAGS_1
        (0, 0),                    // DT_NULL
    ];
    for (idx, (tag, val)) in dyn_entries.iter().enumerate() {
        put_u64(&mut buf, dynamic_off + idx * 16, *tag);
        put_u64(&mut buf, dynamic_off + idx * 16 + 8, *val);
    }

    buf[text_off..text_off + code.len()].copy_from_slice(code);
    if !rodata.is_empty() {
        buf[rodata_off..rodata_off + rodata.len()].copy_from_slice(rodata);
    }
    buf[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(&shstrtab);

    // Section Header Table (8 entries):
    // 0: SHT_NULL
    // 1: .hash     (SHT_HASH=5, link=2, entsize=4)
    write_shdr(
        &mut buf,
        shoff + 64,
        sh_hash,
        5,
        2,
        hash_off,
        hash_off,
        hash_bytes.len(),
        2,
        0,
        4,
        4,
    );
    // 2: .dynsym   (SHT_DYNSYM=11, link=3, info=1, entsize=24)
    write_shdr(
        &mut buf,
        shoff + 2 * 64,
        sh_dynsym,
        11,
        2,
        dynsym_off,
        dynsym_off,
        dynsym_size,
        3,
        1,
        8,
        24,
    );
    // 3: .dynstr   (SHT_STRTAB=3)
    write_shdr(
        &mut buf,
        shoff + 3 * 64,
        sh_dynstr,
        3,
        2,
        dynstr_off,
        dynstr_off,
        dynstr.len(),
        0,
        0,
        1,
        0,
    );
    // 4: .text     (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6)
    write_shdr(
        &mut buf,
        shoff + 4 * 64,
        sh_text,
        1,
        6,
        text_off,
        text_off,
        code.len(),
        0,
        0,
        16,
        0,
    );
    // 5: .rodata   (SHT_PROGBITS=1, SHF_ALLOC=2)
    write_shdr(
        &mut buf,
        shoff + 5 * 64,
        sh_rodata,
        1,
        2,
        rodata_off,
        rodata_off,
        rodata.len(),
        0,
        0,
        16,
        0,
    );
    // 6: .dynamic  (SHT_DYNAMIC=6, SHF_ALLOC=2, link=3, entsize=16)
    write_shdr(
        &mut buf,
        shoff + 6 * 64,
        sh_dynamic,
        6,
        2,
        dynamic_off,
        dynamic_off,
        dynamic_size,
        3,
        0,
        8,
        16,
    );
    // 7: .shstrtab (SHT_STRTAB=3)
    write_shdr(
        &mut buf,
        shoff + 7 * 64,
        sh_shstrtab,
        3,
        0,
        0,
        shstrtab_off,
        shstrtab.len(),
        0,
        0,
        1,
        0,
    );

    EmittedBinary {
        bytes: buf,
        text_file_offset: text_off,
        text_size: code.len(),
        exported_symbols,
    }
}

/// Emits a standalone, zero-libc, static Linux ELF64 `ET_EXEC` executable with a
/// 16-byte `_start` raw-syscall trampoline calling `main` and terminating via
/// `SYS_exit_group` (x86_64: `231`, AArch64: `94`).
/// The raw caller supplies `main` returning its exit status in the integer result register.
pub fn emit_elf64_executable(
    e_machine: u16,
    code: &[u8],
    rodata: &[u8],
    symbols: &[CompiledSymbol],
) -> Result<EmittedBinary, String> {
    emit_elf64_executable_with_status(e_machine, code, rodata, symbols, X64ExitStatus::FromMain)
}

pub(super) enum X64ExitStatus {
    FromMain,
    Zero,
}

pub(super) fn emit_elf64_executable_with_status(
    e_machine: u16,
    code: &[u8],
    rodata: &[u8],
    symbols: &[CompiledSymbol],
    x64_status: X64ExitStatus,
) -> Result<EmittedBinary, String> {
    let main_sym = symbols.iter().find(|s| s.name == "main").ok_or_else(|| {
        "cannot emit standalone Linux ELF64 executable: no `main` function defined in module"
            .to_string()
    })?;

    // 1. Build 16-byte `_start` raw Linux syscall trampoline at offset 0 of `.text`.
    //    Prepending exactly 16 bytes keeps every function in `code` 16-byte aligned and
    //    preserves all internal PC-relative call/branch displacements unchanged.
    let mut start_stub = [0u8; START_STUB_LEN];
    let main_text_off = START_STUB_LEN
        .checked_add(main_sym.offset)
        .ok_or_else(|| "overflow computing `main` offset in `.text`".to_string())?;

    match e_machine {
        EM_X86_64 => {
            // On Linux x86_64 entry, `%rsp` is 16-byte aligned; `call rel32` pushes the
            // 8-byte return address so `main` enters with `%rsp % 16 == 8` (System V ABI).
            //   0x00: e8 <disp32>          call main
            //   0x05: 48 89 c7             mov rdi, rax (or xor rdi, rdi for void)
            //   0x08: b8 e7 00 00 00       mov eax, 231 (SYS_exit_group)
            //   0x0d: 0f 05                syscall
            //   0x0f: 90                   nop (pad to 16 bytes)
            let disp64 = i64::try_from(main_text_off)
                .map_err(|_| "`main` offset exceeds i64 range".to_string())?
                - 5;
            let disp32 = i32::try_from(disp64)
                .map_err(|_| "`main` offset exceeds x86_64 rel32 call range".to_string())?;
            start_stub[0] = 0xE8;
            start_stub[1..5].copy_from_slice(&disp32.to_le_bytes());
            start_stub[5..8].copy_from_slice(match x64_status {
                X64ExitStatus::FromMain => &[0x48, 0x89, 0xC7],
                X64ExitStatus::Zero => &[0x48, 0x31, 0xFF],
            });
            start_stub[8..13].copy_from_slice(&[0xB8, 0xE7, 0x00, 0x00, 0x00]);
            start_stub[13..15].copy_from_slice(&[0x0F, 0x05]);
            start_stub[15] = 0x90;
        }
        EM_AARCH64 => {
            // On Linux AArch64 entry, `sp` is 16-byte aligned and `main` returns in `x0`,
            // which is already arg0 (`status`) of `__NR_exit_group (94)`.
            //   0x00: bl main              (0x9400_0000 | ((delta_bytes / 4) & 0x03ff_ffff))
            //   0x04: mov x8, #94          (0xd280_0bc8)
            //   0x08: svc #0               (0xd400_0001)
            //   0x0c: nop                  (0xd503_201f)
            if main_text_off % 4 != 0 {
                return Err(format!(
                    "AArch64 `main` offset ({main_text_off}) is not 4-byte aligned"
                ));
            }
            let imm26 = main_text_off / 4;
            if imm26 >= (1usize << 25) {
                return Err("`main` offset exceeds AArch64 26-bit `bl` range".to_string());
            }
            let bl_word = 0x9400_0000u32 | ((imm26 as u32) & 0x03ff_ffff);
            start_stub[0..4].copy_from_slice(&bl_word.to_le_bytes());
            start_stub[4..8].copy_from_slice(&0xd280_0bc8u32.to_le_bytes());
            start_stub[8..12].copy_from_slice(&0xd400_0001u32.to_le_bytes());
            start_stub[12..16].copy_from_slice(&0xd503_201fu32.to_le_bytes());
        }
        other => {
            return Err(format!(
                "unsupported ELF64 e_machine ({other}) for standalone executable"
            ));
        }
    }

    let mut text_bytes = Vec::with_capacity(START_STUB_LEN + code.len());
    text_bytes.extend_from_slice(&start_stub);
    text_bytes.extend_from_slice(code);

    // 2. Build `.strtab` and symbol entries (`_start` + compiled module functions).
    let mut strtab = vec![0u8];
    let mut add_str = |s: &str| -> u32 {
        let off = strtab.len() as u32;
        strtab.extend_from_slice(s.as_bytes());
        strtab.push(0);
        off
    };
    let mut sym_records: Vec<(String, usize, usize, u32)> = Vec::with_capacity(symbols.len() + 1);
    let start_str_off = add_str("_start");
    sym_records.push(("_start".to_string(), 0, START_STUB_LEN, start_str_off));
    for sym in symbols {
        let str_off = add_str(&sym.name);
        sym_records.push((
            sym.name.clone(),
            START_STUB_LEN + sym.offset,
            sym.size,
            str_off,
        ));
    }

    // 3. Build `.shstrtab`.
    let has_rodata = !rodata.is_empty();
    let mut shstrtab = vec![0u8];
    let mut add_shstr = |s: &str| -> u32 {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(s.as_bytes());
        shstrtab.push(0);
        off
    };
    let sh_text = add_shstr(".text");
    let sh_rodata = if has_rodata { add_shstr(".rodata") } else { 0 };
    let sh_symtab = add_shstr(".symtab");
    let sh_strtab = add_shstr(".strtab");
    let sh_shstrtab = add_shstr(".shstrtab");

    // 4. Layout: single clean `PT_LOAD` (`PF_R | PF_X = 5`) mapped at `ELF64_EXEC_VADDR`.
    //    0x0000: ELF64 header (64 B)
    //    0x0040: Program header (1 * 56 B = 56 B)
    //    0x1000: .text (`_start` 16 B + compiled code)
    //    [opt]:  .rodata (16-byte aligned)
    //    non-ALLOC: .symtab, .strtab, .shstrtab, Section Header Table
    let vaddr = ELF64_EXEC_VADDR;
    let phoff = 64usize;
    let phnum = 1u16;

    let text_off = 0x1000usize;
    let text_size = text_bytes.len();
    let rodata_off = align_up(text_off + text_size, 16);
    let load_end = if has_rodata {
        rodata_off + rodata.len()
    } else {
        text_off + text_size
    };

    let symtab_off = align_up(load_end, 8);
    let symtab_size = (sym_records.len() + 1) * 24;
    let strtab_off = symtab_off + symtab_size;
    let shstrtab_off = strtab_off + strtab.len();
    let shoff = align_up(shstrtab_off + shstrtab.len(), 8);

    // Section numbering:
    //   with .rodata:    0=NULL, 1=.text, 2=.rodata, 3=.symtab, 4=.strtab, 5=.shstrtab
    //   without .rodata: 0=NULL, 1=.text,            2=.symtab, 3=.strtab, 4=.shstrtab
    let symtab_shndx: u32 = if has_rodata { 3 } else { 2 };
    let strtab_shndx: u32 = symtab_shndx + 1;
    let shstrtab_shndx: u16 = (strtab_shndx + 1) as u16;
    let shnum: u16 = shstrtab_shndx + 1;
    let total_size = shoff + (shnum as usize) * 64;

    let mut buf = vec![0u8; total_size];

    // Write ELF64 Header (64 bytes)
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[7] = 0; // ELFOSABI_NONE
    put_u16(&mut buf, 16, 2); // ET_EXEC
    put_u16(&mut buf, 18, e_machine);
    put_u32(&mut buf, 20, 1); // EV_CURRENT
    put_u64(&mut buf, 24, (vaddr + text_off) as u64); // e_entry -> `_start`
    put_u64(&mut buf, 32, phoff as u64); // e_phoff
    put_u64(&mut buf, 40, shoff as u64); // e_shoff
    put_u32(&mut buf, 48, 0); // e_flags
    put_u16(&mut buf, 52, 64); // e_ehsize
    put_u16(&mut buf, 54, 56); // e_phentsize
    put_u16(&mut buf, 56, phnum);
    put_u16(&mut buf, 58, 64); // e_shentsize
    put_u16(&mut buf, 60, shnum);
    put_u16(&mut buf, 62, shstrtab_shndx);

    // Program Header 0: single PT_LOAD (PF_R | PF_X = 5)
    put_u32(&mut buf, phoff, 1); // PT_LOAD
    put_u32(&mut buf, phoff + 4, 5); // PF_R | PF_X
    put_u64(&mut buf, phoff + 8, 0); // p_offset
    put_u64(&mut buf, phoff + 16, vaddr as u64); // p_vaddr
    put_u64(&mut buf, phoff + 24, vaddr as u64); // p_paddr
    put_u64(&mut buf, phoff + 32, load_end as u64); // p_filesz
    put_u64(&mut buf, phoff + 40, load_end as u64); // p_memsz
    put_u64(&mut buf, phoff + 48, 0x1000); // p_align

    // Copy `.text`, optional `.rodata`, `.symtab`, `.strtab`, `.shstrtab`
    buf[text_off..text_off + text_size].copy_from_slice(&text_bytes);
    if has_rodata {
        buf[rodata_off..rodata_off + rodata.len()].copy_from_slice(rodata);
    }

    let mut exported_symbols = Vec::with_capacity(sym_records.len());
    for (i, (name, fn_off, fn_size, str_off)) in sym_records.iter().enumerate() {
        let entry = symtab_off + (i + 1) * 24;
        put_u32(&mut buf, entry, *str_off);
        buf[entry + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
        buf[entry + 5] = 0; // STV_DEFAULT
        put_u16(&mut buf, entry + 6, 1); // shndx = 1 (.text)
        put_u64(&mut buf, entry + 8, (vaddr + text_off + *fn_off) as u64);
        put_u64(&mut buf, entry + 16, *fn_size as u64);
        exported_symbols.push((name.clone(), *fn_off));
    }
    buf[strtab_off..strtab_off + strtab.len()].copy_from_slice(&strtab);
    buf[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(&shstrtab);

    // Section Header Table
    // 0: SHT_NULL (already zeroed)
    // 1: .text (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6)
    write_shdr(
        &mut buf,
        shoff + 64,
        sh_text,
        1,
        6,
        vaddr + text_off,
        text_off,
        text_size,
        0,
        0,
        16,
        0,
    );
    if has_rodata {
        // 2: .rodata (SHT_PROGBITS=1, SHF_ALLOC=2)
        write_shdr(
            &mut buf,
            shoff + 2 * 64,
            sh_rodata,
            1,
            2,
            vaddr + rodata_off,
            rodata_off,
            rodata.len(),
            0,
            0,
            16,
            0,
        );
    }
    // .symtab (SHT_SYMTAB=2, link=.strtab, info=1, entsize=24)
    write_shdr(
        &mut buf,
        shoff + (symtab_shndx as usize) * 64,
        sh_symtab,
        2,
        0,
        0,
        symtab_off,
        symtab_size,
        strtab_shndx,
        1,
        8,
        24,
    );
    // .strtab (SHT_STRTAB=3)
    write_shdr(
        &mut buf,
        shoff + (strtab_shndx as usize) * 64,
        sh_strtab,
        3,
        0,
        0,
        strtab_off,
        strtab.len(),
        0,
        0,
        1,
        0,
    );
    // .shstrtab (SHT_STRTAB=3)
    write_shdr(
        &mut buf,
        shoff + (shstrtab_shndx as usize) * 64,
        sh_shstrtab,
        3,
        0,
        0,
        shstrtab_off,
        shstrtab.len(),
        0,
        0,
        1,
        0,
    );

    Ok(EmittedBinary {
        bytes: buf,
        text_file_offset: text_off,
        text_size,
        exported_symbols,
    })
}

#[allow(clippy::too_many_arguments)]
fn write_shdr(
    buf: &mut [u8],
    off: usize,
    name: u32,
    ty: u32,
    flags: u64,
    addr: usize,
    file_off: usize,
    size: usize,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
) {
    put_u32(buf, off, name);
    put_u32(buf, off + 4, ty);
    put_u64(buf, off + 8, flags);
    put_u64(buf, off + 16, addr as u64);
    put_u64(buf, off + 24, file_off as u64);
    put_u64(buf, off + 32, size as u64);
    put_u32(buf, off + 40, link);
    put_u32(buf, off + 44, info);
    put_u64(buf, off + 48, align);
    put_u64(buf, off + 56, entsize);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::release_matrix::inspect::{inspect_object, BinaryFormat, TargetArch};

    // Validate both users of the portable ELF shared-object emitter directly.
    // The Linux x86_64 host CLI uses a separate self-hosted emitter.
    #[test]
    fn shared_elf_dynamic_metadata_matches_load_for_both_arches() {
        let arm_code = [0xe0, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6];
        let x64_code = [0xb8, 0x07, 0x00, 0x00, 0x00, 0xc3];
        for (machine, code) in [
            (EM_AARCH64, arm_code.as_slice()),
            (EM_X86_64, x64_code.as_slice()),
        ] {
            let sym = CompiledSymbol {
                name: "main".to_string(),
                offset: 0,
                size: code.len(),
            };
            let emitted = emit_elf64_shared_lib(machine, code, &[], &[sym], "noesis");
            let b = &emitted.bytes;
            let u16_at = |i: usize| u16::from_le_bytes(b[i..i + 2].try_into().unwrap());
            let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
            let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
            assert_eq!(u16_at(16), 3);
            assert_eq!(u16_at(18), machine);
            let phoff = u64_at(32) as usize;
            let phentsize = usize::from(u16_at(54));
            let phnum = usize::from(u16_at(56));
            let phdrs = (0..phnum).map(|i| phoff + i * phentsize);
            let load = phdrs.clone().find(|&i| u32_at(i) == 1).unwrap();
            let dynamic = phdrs.clone().find(|&i| u32_at(i) == 2).unwrap();
            for i in phdrs.filter(|&i| u32_at(i) == 1) {
                assert_ne!(u32_at(i + 4) & 3, 3, "writable executable mapping");
            }
            assert_eq!(u32_at(load + 4), 5);
            assert_eq!(u32_at(dynamic + 4), 4, "PT_DYNAMIC must be read-only");
            let start = u64_at(dynamic + 16);
            let size = u64_at(dynamic + 32);
            assert!(start >= u64_at(load + 16));
            assert!(start + size <= u64_at(load + 16) + u64_at(load + 40));
            let shoff = u64_at(40) as usize;
            let shentsize = usize::from(u16_at(58));
            let shnum = usize::from(u16_at(60));
            let dynsh = (0..shnum)
                .map(|i| shoff + i * shentsize)
                .find(|&i| u32_at(i + 4) == 6)
                .unwrap();
            assert_eq!(u64_at(dynsh + 8), 2, "SHT_DYNAMIC flags");
            assert_eq!(u64_at(dynsh + 16), start);
            assert_eq!(u64_at(dynsh + 32), size);
            assert_eq!(
                emitted.exported_symbols,
                vec![("noesis_main".to_string(), 0)]
            );
        }
    }

    #[test]
    fn emit_elf64_executable_with_rodata_and_error_paths() {
        // Minimal `main` returning 7 on x86_64: mov eax, 7; ret
        let code = [0xb8, 0x07, 0x00, 0x00, 0x00, 0xc3];
        let rodata = b"noesis-rodata-check\0";
        let syms = vec![CompiledSymbol {
            name: "main".to_string(),
            offset: 0,
            size: code.len(),
        }];

        let emitted = emit_elf64_executable(EM_X86_64, &code, rodata, &syms)
            .expect("emit x86_64 executable with rodata");
        let insp = inspect_object(&emitted.bytes).expect("inspect x86_64 executable with rodata");
        assert_eq!(insp.format, BinaryFormat::Elf64);
        assert_eq!(insp.arch, TargetArch::X86_64);
        assert!(insp.section_names.iter().any(|s| s == ".text"));
        assert!(insp.section_names.iter().any(|s| s == ".rodata"));
        assert!(insp.defined_symbols.iter().any(|s| s == "_start"));
        assert!(insp.defined_symbols.iter().any(|s| s == "main"));
        assert!(insp.is_no_std_clean);

        // Missing `main` symbol returns clear error
        let no_main = emit_elf64_executable(
            EM_X86_64,
            &code,
            &[],
            &[CompiledSymbol {
                name: "helper".to_string(),
                offset: 0,
                size: code.len(),
            }],
        )
        .expect_err("missing main must fail");
        assert!(no_main.contains("main"));

        // Unsupported e_machine returns clear error
        let bad_arch = emit_elf64_executable(40, &code, &[], &syms)
            .expect_err("unsupported e_machine must fail");
        assert!(bad_arch.contains("unsupported"));
    }
}
