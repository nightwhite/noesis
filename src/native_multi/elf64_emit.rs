//! Zero-Linker ELF64 Shared Library (`ET_DYN`) Direct Binary Emitter.
//!
//! Emits complete, spec-compliant ELF64 `.so` binaries for `EM_AARCH64 (183)` and
//! `EM_X86_64 (62)` with `PT_LOAD`, `PT_DYNAMIC`, `.text`, `.rodata`, `.dynsym`,
//! `.dynstr`, `.hash`, `.dynamic`, `.shstrtab`, and a full Section Header Table
//! (passes `readelf -a`, `file(1)`, and `noesis::release_matrix::inspect::inspect_object`).

use crate::native_multi::aarch64::CompiledSymbol;

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;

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
    //    0x0040: Program headers (2 * 56B = 112B)
    //    0x0100: .hash, .dynsym, .dynstr, .dynamic
    //    0x1000: .text (page-aligned RX)
    //    aligned: .rodata
    //    aligned: .shstrtab
    //    aligned: Section Header Table (8 entries * 64B)
    let phoff = 64usize;
    let phnum = 2u16;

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

    // Program Header 1: PT_DYNAMIC (PF_R | PF_W = 6)
    let ph1 = phoff + 56;
    put_u32(&mut buf, ph1, 2); // PT_DYNAMIC
    put_u32(&mut buf, ph1 + 4, 6); // PF_R | PF_W
    put_u64(&mut buf, ph1 + 8, dynamic_off as u64);
    put_u64(&mut buf, ph1 + 16, dynamic_off as u64);
    put_u64(&mut buf, ph1 + 24, dynamic_off as u64);
    put_u64(&mut buf, ph1 + 32, dynamic_size as u64);
    put_u64(&mut buf, ph1 + 40, dynamic_size as u64);
    put_u64(&mut buf, ph1 + 48, 8);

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
    // 6: .dynamic  (SHT_DYNAMIC=6, SHF_WRITE|SHF_ALLOC=3, link=3, entsize=16)
    write_shdr(
        &mut buf,
        shoff + 6 * 64,
        sh_dynamic,
        6,
        3,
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
