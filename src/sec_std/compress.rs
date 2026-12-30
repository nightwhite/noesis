#![forbid(unsafe_code)]
//! `noesis::sec_std::compress` — Streaming Lossless Compression Codecs (`LZ4`, `Gzip`, `Zstd`).
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]`. Provides:
//! - Standard integrity checksums: IEEE 802.3 [`Crc32Hasher`] / [`crc32`],
//!   [`Xxh32Hasher`] / [`xxhash32`], and [`Xxh64Hasher`] / [`xxhash64`]
//! - Official LZ4 Frame Format (`0x184D2204` magic, 64 KiB blocks, XXH32 checksum):
//!   [`Lz4Encoder`], [`Lz4Decoder`], [`lz4_compress`], [`lz4_decompress`]
//! - RFC 1952 Gzip + RFC 1951 DEFLATE (LZ77 + Fixed Huffman + Stored fallback encoder;
//!   Stored + Fixed + Dynamic Huffman decoder; IEEE CRC32 + ISIZE, fully interoperable
//!   with system `gzip`): [`GzipEncoder`], [`GzipDecoder`], [`gzip_compress`], [`gzip_decompress`]
//! - RFC 8878-framed Zstd (`0xFD2FB528` magic, Frame Header Descriptor, Frame Content Size,
//!   Raw / RLE / LZ-sequence compressed blocks with repeat-offset tracking, XXH64 checksum):
//!   [`ZstdEncoder`], [`ZstdDecoder`], [`zstd_compress`], [`zstd_decompress`]

use std::fmt;

/// Magic number for the official LZ4 Frame Format (`0x184D2204` little-endian).
pub const LZ4_FRAME_MAGIC: u32 = 0x184D_2204;
/// Magic bytes for RFC 1952 Gzip frames (`[0x1f, 0x8b]`).
pub const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
/// Magic number for RFC 8878 Zstandard frames (`0xFD2FB528` little-endian).
pub const ZSTD_FRAME_MAGIC: u32 = 0xFD2F_B528;

/// Errors returned by compression or decompression codecs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompressError {
    /// Input stream does not start with the expected codec magic bytes.
    InvalidMagic,
    /// Frame header, block header, or bitstream syntax is malformed.
    CorruptStream(String),
    /// Checksum (`CRC32`, `XXH32`, or `XXH64`) or uncompressed size verification failed.
    ChecksumMismatch { expected: u32, actual: u32 },
    /// Frame ended prematurely before the end-of-stream marker or trailer.
    UnexpectedEof,
    /// Decompressed block or backreference exceeded codec safety bounds.
    InvalidBackreference,
}

impl fmt::Display for CompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid compression frame magic"),
            Self::CorruptStream(msg) => write!(f, "corrupt compressed stream: {msg}"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "checksum mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
            ),
            Self::UnexpectedEof => write!(f, "unexpected end of compressed stream"),
            Self::InvalidBackreference => write!(f, "invalid LZ backreference offset or length"),
        }
    }
}

impl std::error::Error for CompressError {}

// =============================================================================
// 1. Checksums: IEEE CRC32, XXH32, XXH64
// =============================================================================

/// Streaming IEEE 802.3 CRC-32 hasher (polynomial `0xEDB88320`, used by RFC 1952 Gzip).
#[derive(Clone, Debug)]
pub struct Crc32Hasher {
    state: u32,
}

impl Default for Crc32Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32Hasher {
    pub const fn new() -> Self {
        Self { state: 0xffff_ffff }
    }

    pub fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = 0u32.wrapping_sub(crc & 1);
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        self.state = crc;
    }

    pub const fn finalize(&self) -> u32 {
        !self.state
    }
}

/// Computes the IEEE 802.3 CRC-32 checksum of `data`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut h = Crc32Hasher::new();
    h.update(data);
    h.finalize()
}

const XXH32_P1: u32 = 0x9E37_79B1;
const XXH32_P2: u32 = 0x85EB_CA77;
const XXH32_P3: u32 = 0xC2B2_AE3D;
const XXH32_P4: u32 = 0x27D4_EB2F;
const XXH32_P5: u32 = 0x1656_67B1;

/// Streaming XXH32 hasher (used by LZ4 Frame Format headers and content checksums).
#[derive(Clone, Debug)]
pub struct Xxh32Hasher {
    seed: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    v4: u32,
    total_len: u64,
    buf: [u8; 16],
    buf_len: usize,
}

impl Xxh32Hasher {
    pub const fn new(seed: u32) -> Self {
        Self {
            seed,
            v1: seed.wrapping_add(XXH32_P1).wrapping_add(XXH32_P2),
            v2: seed.wrapping_add(XXH32_P2),
            v3: seed,
            v4: seed.wrapping_sub(XXH32_P1),
            total_len: 0,
            buf: [0u8; 16],
            buf_len: 0,
        }
    }

    #[inline]
    fn round(acc: u32, lane: u32) -> u32 {
        acc.wrapping_add(lane.wrapping_mul(XXH32_P2))
            .rotate_left(13)
            .wrapping_mul(XXH32_P1)
    }

    fn consume_stripe(&mut self, s: &[u8]) {
        let l1 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let l2 = u32::from_le_bytes([s[4], s[5], s[6], s[7]]);
        let l3 = u32::from_le_bytes([s[8], s[9], s[10], s[11]]);
        let l4 = u32::from_le_bytes([s[12], s[13], s[14], s[15]]);
        self.v1 = Self::round(self.v1, l1);
        self.v2 = Self::round(self.v2, l2);
        self.v3 = Self::round(self.v3, l3);
        self.v4 = Self::round(self.v4, l4);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (16 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 16 {
                let stripe = self.buf;
                self.consume_stripe(&stripe);
                self.buf_len = 0;
            }
        }
        while data.len() >= 16 {
            self.consume_stripe(&data[..16]);
            data = &data[16..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(&self) -> u32 {
        let mut h = if self.total_len >= 16 {
            self.v1
                .rotate_left(1)
                .wrapping_add(self.v2.rotate_left(7))
                .wrapping_add(self.v3.rotate_left(12))
                .wrapping_add(self.v4.rotate_left(18))
        } else {
            self.seed.wrapping_add(XXH32_P5)
        };
        h = h.wrapping_add(self.total_len as u32);

        let mut i = 0usize;
        while i + 4 <= self.buf_len {
            let lane = u32::from_le_bytes([
                self.buf[i],
                self.buf[i + 1],
                self.buf[i + 2],
                self.buf[i + 3],
            ]);
            h = h
                .wrapping_add(lane.wrapping_mul(XXH32_P3))
                .rotate_left(17)
                .wrapping_mul(XXH32_P4);
            i += 4;
        }
        while i < self.buf_len {
            h = h
                .wrapping_add(u32::from(self.buf[i]).wrapping_mul(XXH32_P5))
                .rotate_left(11)
                .wrapping_mul(XXH32_P1);
            i += 1;
        }

        h ^= h >> 15;
        h = h.wrapping_mul(XXH32_P2);
        h ^= h >> 13;
        h = h.wrapping_mul(XXH32_P3);
        h ^= h >> 16;
        h
    }
}

/// Computes the official XXH32 hash of `data` with `seed`.
pub fn xxhash32(data: &[u8], seed: u32) -> u32 {
    let mut h = Xxh32Hasher::new(seed);
    h.update(data);
    h.finalize()
}

const XXH64_P1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH64_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH64_P3: u64 = 0x1656_67B1_9E37_79F9;
const XXH64_P4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH64_P5: u64 = 0x27D4_EB2F_1656_67C5;

/// Streaming official XXH64 hasher (used by RFC 8878 Zstd content checksums).
#[derive(Clone, Debug)]
pub struct Xxh64Hasher {
    seed: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    v4: u64,
    total_len: u64,
    buf: [u8; 32],
    buf_len: usize,
}

impl Xxh64Hasher {
    pub const fn new(seed: u64) -> Self {
        Self {
            seed,
            v1: seed.wrapping_add(XXH64_P1).wrapping_add(XXH64_P2),
            v2: seed.wrapping_add(XXH64_P2),
            v3: seed,
            v4: seed.wrapping_sub(XXH64_P1),
            total_len: 0,
            buf: [0u8; 32],
            buf_len: 0,
        }
    }

    #[inline]
    fn round(acc: u64, lane: u64) -> u64 {
        acc.wrapping_add(lane.wrapping_mul(XXH64_P2))
            .rotate_left(31)
            .wrapping_mul(XXH64_P1)
    }

    #[inline]
    fn merge_round(acc: u64, val: u64) -> u64 {
        let v = Self::round(0, val);
        (acc ^ v).wrapping_mul(XXH64_P1).wrapping_add(XXH64_P4)
    }

    fn consume_stripe(&mut self, s: &[u8]) {
        let load = |o: usize| -> u64 {
            u64::from_le_bytes([
                s[o],
                s[o + 1],
                s[o + 2],
                s[o + 3],
                s[o + 4],
                s[o + 5],
                s[o + 6],
                s[o + 7],
            ])
        };
        self.v1 = Self::round(self.v1, load(0));
        self.v2 = Self::round(self.v2, load(8));
        self.v3 = Self::round(self.v3, load(16));
        self.v4 = Self::round(self.v4, load(24));
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (32 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 32 {
                let stripe = self.buf;
                self.consume_stripe(&stripe);
                self.buf_len = 0;
            }
        }
        while data.len() >= 32 {
            self.consume_stripe(&data[..32]);
            data = &data[32..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(&self) -> u64 {
        let mut h = if self.total_len >= 32 {
            let mut acc = self
                .v1
                .rotate_left(1)
                .wrapping_add(self.v2.rotate_left(7))
                .wrapping_add(self.v3.rotate_left(12))
                .wrapping_add(self.v4.rotate_left(18));
            acc = Self::merge_round(acc, self.v1);
            acc = Self::merge_round(acc, self.v2);
            acc = Self::merge_round(acc, self.v3);
            Self::merge_round(acc, self.v4)
        } else {
            self.seed.wrapping_add(XXH64_P5)
        };
        h = h.wrapping_add(self.total_len);

        let mut i = 0usize;
        while i + 8 <= self.buf_len {
            let k1 = u64::from_le_bytes([
                self.buf[i],
                self.buf[i + 1],
                self.buf[i + 2],
                self.buf[i + 3],
                self.buf[i + 4],
                self.buf[i + 5],
                self.buf[i + 6],
                self.buf[i + 7],
            ]);
            h ^= Self::round(0, k1);
            h = h
                .rotate_left(27)
                .wrapping_mul(XXH64_P1)
                .wrapping_add(XXH64_P4);
            i += 8;
        }
        if i + 4 <= self.buf_len {
            let k1 = u64::from(u32::from_le_bytes([
                self.buf[i],
                self.buf[i + 1],
                self.buf[i + 2],
                self.buf[i + 3],
            ]));
            h ^= k1.wrapping_mul(XXH64_P1);
            h = h
                .rotate_left(23)
                .wrapping_mul(XXH64_P2)
                .wrapping_add(XXH64_P3);
            i += 4;
        }
        while i < self.buf_len {
            h ^= u64::from(self.buf[i]).wrapping_mul(XXH64_P5);
            h = h.rotate_left(11).wrapping_mul(XXH64_P1);
            i += 1;
        }

        h ^= h >> 33;
        h = h.wrapping_mul(XXH64_P2);
        h ^= h >> 29;
        h = h.wrapping_mul(XXH64_P3);
        h ^= h >> 32;
        h
    }
}

/// Computes the official XXH64 hash of `data` with `seed`.
pub fn xxhash64(data: &[u8], seed: u64) -> u64 {
    let mut h = Xxh64Hasher::new(seed);
    h.update(data);
    h.finalize()
}

// =============================================================================
// 2. Streaming LZ4 Frame Format (`Lz4Encoder`, `Lz4Decoder`)
// =============================================================================

const LZ4_BLOCK_MAX_SIZE: usize = 64 * 1024;
const LZ4_HASH_BITS: usize = 14;
const LZ4_HASH_SIZE: usize = 1 << LZ4_HASH_BITS;
const LZ4_MIN_MATCH: usize = 4;
const LZ4_LAST_LITERALS: usize = 5;
const LZ4_MFLIMIT: usize = 12;

fn lz4_hash4(data: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    ((v.wrapping_mul(2_654_435_761)) >> (32 - LZ4_HASH_BITS)) as usize
}

fn lz4_compress_block(src: &[u8]) -> Vec<u8> {
    let mut dst = Vec::with_capacity(src.len() + 16);
    if src.is_empty() {
        return dst;
    }

    let mut table = [u32::MAX; LZ4_HASH_SIZE];
    let mut anchor = 0usize;
    let mut pos = 0usize;

    if src.len() >= LZ4_MFLIMIT {
        let match_limit = src.len() - LZ4_LAST_LITERALS;
        let search_limit = src.len() - LZ4_MFLIMIT;

        while pos <= search_limit {
            let h = lz4_hash4(src, pos);
            let candidate = table[h];
            table[h] = pos as u32;

            let mut matched = false;
            if candidate != u32::MAX {
                let cpos = candidate as usize;
                let dist = pos - cpos;
                if dist > 0 && dist <= 65_535 && src[cpos..cpos + 4] == src[pos..pos + 4] {
                    let mut mlen = LZ4_MIN_MATCH;
                    while pos + mlen < match_limit && src[cpos + mlen] == src[pos + mlen] {
                        mlen += 1;
                    }

                    let lit_len = pos - anchor;
                    let tok_lit = lit_len.min(15);
                    let tok_match = (mlen - LZ4_MIN_MATCH).min(15);
                    dst.push(((tok_lit as u8) << 4) | (tok_match as u8));
                    if lit_len >= 15 {
                        let mut rem = lit_len - 15;
                        while rem >= 255 {
                            dst.push(255);
                            rem -= 255;
                        }
                        dst.push(rem as u8);
                    }
                    dst.extend_from_slice(&src[anchor..pos]);
                    dst.extend_from_slice(&(dist as u16).to_le_bytes());

                    if mlen - LZ4_MIN_MATCH >= 15 {
                        let mut rem = mlen - LZ4_MIN_MATCH - 15;
                        while rem >= 255 {
                            dst.push(255);
                            rem -= 255;
                        }
                        dst.push(rem as u8);
                    }

                    pos += mlen;
                    anchor = pos;
                    if pos > 2 && pos <= search_limit {
                        let h_prev = lz4_hash4(src, pos - 2);
                        table[h_prev] = (pos - 2) as u32;
                    }
                    matched = true;
                }
            }
            if !matched {
                pos += 1;
            }
        }
    }

    // Emit final literals sequence (mandatory in LZ4 block format).
    let last_lits = src.len() - anchor;
    let tok_lit = last_lits.min(15);
    dst.push((tok_lit as u8) << 4);
    if last_lits >= 15 {
        let mut rem = last_lits - 15;
        while rem >= 255 {
            dst.push(255);
            rem -= 255;
        }
        dst.push(rem as u8);
    }
    dst.extend_from_slice(&src[anchor..]);
    dst
}

fn lz4_decompress_block(src: &[u8], max_out: usize) -> Result<Vec<u8>, CompressError> {
    let mut dst = Vec::new();
    let mut pos = 0usize;

    while pos < src.len() {
        let token = src[pos];
        pos += 1;

        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                if pos >= src.len() {
                    return Err(CompressError::UnexpectedEof);
                }
                let b = src[pos];
                pos += 1;
                lit_len += usize::from(b);
                if b != 255 {
                    break;
                }
            }
        }

        if pos + lit_len > src.len() {
            return Err(CompressError::CorruptStream(
                "LZ4 literals exceed block boundary".to_string(),
            ));
        }
        if dst.len() + lit_len > max_out {
            return Err(CompressError::CorruptStream(
                "LZ4 block exceeds max block size".to_string(),
            ));
        }
        dst.extend_from_slice(&src[pos..pos + lit_len]);
        pos += lit_len;

        if pos == src.len() {
            break;
        }

        if pos + 2 > src.len() {
            return Err(CompressError::UnexpectedEof);
        }
        let offset = usize::from(u16::from_le_bytes([src[pos], src[pos + 1]]));
        pos += 2;
        if offset == 0 || offset > dst.len() {
            return Err(CompressError::InvalidBackreference);
        }

        let mut match_len = usize::from(token & 0x0f) + LZ4_MIN_MATCH;
        if (token & 0x0f) == 15 {
            loop {
                if pos >= src.len() {
                    return Err(CompressError::UnexpectedEof);
                }
                let b = src[pos];
                pos += 1;
                match_len += usize::from(b);
                if b != 255 {
                    break;
                }
            }
        }

        if dst.len() + match_len > max_out {
            return Err(CompressError::CorruptStream(
                "LZ4 match exceeds max block size".to_string(),
            ));
        }
        let start = dst.len() - offset;
        for i in 0..match_len {
            let b = dst[start + i];
            dst.push(b);
        }
    }

    Ok(dst)
}

/// Streaming LZ4 Frame Format encoder (independent 64 KiB blocks + XXH32 content checksum).
pub struct Lz4Encoder {
    header_emitted: bool,
    pending: Vec<u8>,
    hasher: Xxh32Hasher,
}

impl Default for Lz4Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Lz4Encoder {
    pub fn new() -> Self {
        Self {
            header_emitted: false,
            pending: Vec::with_capacity(LZ4_BLOCK_MAX_SIZE),
            hasher: Xxh32Hasher::new(0),
        }
    }

    fn emit_header(&mut self, out: &mut Vec<u8>) {
        if !self.header_emitted {
            out.extend_from_slice(&LZ4_FRAME_MAGIC.to_le_bytes());
            // FLG: version=01 (0x40) | B.Indep=1 (0x20) | C.Checksum=1 (0x04) = 0x64
            // BD: Block MaxSize = 64 KiB (code 4 << 4 = 0x40)
            let desc = [0x64u8, 0x40u8];
            let hc = ((xxhash32(&desc, 0) >> 8) & 0xff) as u8;
            out.extend_from_slice(&desc);
            out.push(hc);
            self.header_emitted = true;
        }
    }

    fn flush_block(block: &[u8], out: &mut Vec<u8>) {
        if block.is_empty() {
            return;
        }
        let compressed = lz4_compress_block(block);
        if compressed.len() < block.len() {
            out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            out.extend_from_slice(&compressed);
        } else {
            let raw_hdr = (block.len() as u32) | 0x8000_0000;
            out.extend_from_slice(&raw_hdr.to_le_bytes());
            out.extend_from_slice(block);
        }
    }

    /// Feeds uncompressed bytes and returns any newly completed compressed frame bytes.
    pub fn write(&mut self, mut input: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        self.emit_header(&mut out);
        self.hasher.update(input);

        while !input.is_empty() {
            let space = LZ4_BLOCK_MAX_SIZE - self.pending.len();
            let take = space.min(input.len());
            self.pending.extend_from_slice(&input[..take]);
            input = &input[take..];

            if self.pending.len() == LZ4_BLOCK_MAX_SIZE {
                Self::flush_block(&self.pending, &mut out);
                self.pending.clear();
            }
        }
        out
    }

    /// Flushes any remaining block, writes the LZ4 EndMark & XXH32 checksum, and finishes.
    pub fn finish(mut self) -> Vec<u8> {
        let mut out = Vec::new();
        self.emit_header(&mut out);
        if !self.pending.is_empty() {
            Self::flush_block(&self.pending, &mut out);
            self.pending.clear();
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // EndMark
        out.extend_from_slice(&self.hasher.finalize().to_le_bytes());
        out
    }
}

enum Lz4DecState {
    Header,
    BlockSize,
    BlockData { size: usize, uncompressed: bool },
    ContentChecksum,
    Done,
}

/// Streaming LZ4 Frame Format decoder verifying header checksum and XXH32 content checksum.
pub struct Lz4Decoder {
    state: Lz4DecState,
    buf: Vec<u8>,
    has_content_checksum: bool,
    has_block_checksum: bool,
    max_block_size: usize,
    hasher: Xxh32Hasher,
}

impl Default for Lz4Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Lz4Decoder {
    pub fn new() -> Self {
        Self {
            state: Lz4DecState::Header,
            buf: Vec::new(),
            has_content_checksum: false,
            has_block_checksum: false,
            max_block_size: LZ4_BLOCK_MAX_SIZE,
            hasher: Xxh32Hasher::new(0),
        }
    }

    /// Feeds compressed LZ4 frame bytes and returns newly decoded uncompressed bytes.
    pub fn write(&mut self, chunk: &[u8]) -> Result<Vec<u8>, CompressError> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();

        loop {
            match self.state {
                Lz4DecState::Header => {
                    if self.buf.len() < 7 {
                        break;
                    }
                    let magic =
                        u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);
                    if magic != LZ4_FRAME_MAGIC {
                        return Err(CompressError::InvalidMagic);
                    }
                    let flg = self.buf[4];
                    let bd = self.buf[5];
                    if (flg >> 6) != 1 {
                        return Err(CompressError::CorruptStream(
                            "unsupported LZ4 frame version".to_string(),
                        ));
                    }
                    let has_content_size = (flg & 0x08) != 0;
                    let has_dict_id = (flg & 0x01) != 0;
                    let hdr_len = 6
                        + if has_content_size { 8 } else { 0 }
                        + if has_dict_id { 4 } else { 0 }
                        + 1;
                    if self.buf.len() < hdr_len {
                        break;
                    }
                    let expected_hc = ((xxhash32(&self.buf[4..hdr_len - 1], 0) >> 8) & 0xff) as u8;
                    if self.buf[hdr_len - 1] != expected_hc {
                        return Err(CompressError::CorruptStream(
                            "LZ4 header checksum mismatch".to_string(),
                        ));
                    }
                    self.has_block_checksum = (flg & 0x10) != 0;
                    self.has_content_checksum = (flg & 0x04) != 0;
                    self.max_block_size = match (bd >> 4) & 0x07 {
                        4 => 64 * 1024,
                        5 => 256 * 1024,
                        6 => 1024 * 1024,
                        7 => 4 * 1024 * 1024,
                        _ => {
                            return Err(CompressError::CorruptStream(
                                "invalid LZ4 BD max block size code".to_string(),
                            ))
                        }
                    };
                    self.buf.drain(..hdr_len);
                    self.state = Lz4DecState::BlockSize;
                }
                Lz4DecState::BlockSize => {
                    if self.buf.len() < 4 {
                        break;
                    }
                    let raw =
                        u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);
                    self.buf.drain(..4);
                    if raw == 0 {
                        self.state = if self.has_content_checksum {
                            Lz4DecState::ContentChecksum
                        } else {
                            Lz4DecState::Done
                        };
                    } else {
                        let uncompressed = (raw & 0x8000_0000) != 0;
                        let size = (raw & 0x7fff_ffff) as usize;
                        if size > self.max_block_size + 4096 {
                            return Err(CompressError::CorruptStream(
                                "LZ4 block size exceeds frame max".to_string(),
                            ));
                        }
                        self.state = Lz4DecState::BlockData { size, uncompressed };
                    }
                }
                Lz4DecState::BlockData { size, uncompressed } => {
                    let needed = size + if self.has_block_checksum { 4 } else { 0 };
                    if self.buf.len() < needed {
                        break;
                    }
                    let block_bytes: Vec<u8> = self.buf.drain(..size).collect();
                    if self.has_block_checksum {
                        let ck = u32::from_le_bytes([
                            self.buf[0],
                            self.buf[1],
                            self.buf[2],
                            self.buf[3],
                        ]);
                        self.buf.drain(..4);
                        let actual = xxhash32(&block_bytes, 0);
                        if actual != ck {
                            return Err(CompressError::ChecksumMismatch {
                                expected: ck,
                                actual,
                            });
                        }
                    }
                    let decoded = if uncompressed {
                        block_bytes
                    } else {
                        lz4_decompress_block(&block_bytes, self.max_block_size)?
                    };
                    self.hasher.update(&decoded);
                    out.extend_from_slice(&decoded);
                    self.state = Lz4DecState::BlockSize;
                }
                Lz4DecState::ContentChecksum => {
                    if self.buf.len() < 4 {
                        break;
                    }
                    let expected =
                        u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);
                    self.buf.drain(..4);
                    let actual = self.hasher.finalize();
                    if actual != expected {
                        return Err(CompressError::ChecksumMismatch { expected, actual });
                    }
                    self.state = Lz4DecState::Done;
                }
                Lz4DecState::Done => {
                    if !self.buf.is_empty() {
                        return Err(CompressError::CorruptStream(
                            "unexpected trailing bytes after LZ4 frame".to_string(),
                        ));
                    }
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Verifies that the LZ4 stream reached EndMark and passed XXH32 checksum validation.
    pub fn finish(self) -> Result<Vec<u8>, CompressError> {
        match self.state {
            Lz4DecState::Done => Ok(Vec::new()),
            _ => Err(CompressError::UnexpectedEof),
        }
    }
}

/// One-shot LZ4 Frame compression.
pub fn lz4_compress(data: &[u8]) -> Vec<u8> {
    let mut enc = Lz4Encoder::new();
    let mut out = enc.write(data);
    out.extend_from_slice(&enc.finish());
    out
}

/// One-shot LZ4 Frame decompression.
pub fn lz4_decompress(data: &[u8]) -> Result<Vec<u8>, CompressError> {
    let mut dec = Lz4Decoder::new();
    let mut out = dec.write(data)?;
    out.extend_from_slice(&dec.finish()?);
    Ok(out)
}

// =============================================================================
// 3. Streaming RFC 1952 Gzip + RFC 1951 DEFLATE (`GzipEncoder`, `GzipDecoder`)
// =============================================================================

const DEFLATE_LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const DEFLATE_LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DEFLATE_DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DEFLATE_DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const DEFLATE_CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn reverse_bits(mut val: u32, len: u32) -> u32 {
    let mut rev = 0u32;
    for _ in 0..len {
        rev = (rev << 1) | (val & 1);
        val >>= 1;
    }
    rev
}

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    #[inline]
    fn write_lsb(&mut self, val: u32, count: u32) {
        if count == 0 {
            return;
        }
        self.acc |= (u64::from(val) & ((1u64 << count) - 1)) << self.nbits;
        self.nbits += count;
        while self.nbits >= 8 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }

    #[inline]
    fn write_msb(&mut self, code: u32, len: u32) {
        self.write_lsb(reverse_bits(code, len), len);
    }

    fn align_byte(&mut self) {
        if self.nbits > 0 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc = 0;
            self.nbits = 0;
        }
    }

    fn write_raw_bytes(&mut self, bytes: &[u8]) {
        self.align_byte();
        self.out.extend_from_slice(bytes);
    }

    fn drain_bytes(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.out)
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.out
    }
}

fn write_fixed_litlen(bw: &mut BitWriter, sym: u16) {
    if sym <= 143 {
        bw.write_msb(0x30 + u32::from(sym), 8);
    } else if sym <= 255 {
        bw.write_msb(0x190 + u32::from(sym - 144), 9);
    } else if sym <= 279 {
        bw.write_msb(u32::from(sym - 256), 7);
    } else {
        bw.write_msb(0xc0 + u32::from(sym - 280), 8);
    }
}

fn deflate_encode_length(len: usize) -> (u16, u32, u32) {
    if len == 258 {
        return (285, 0, 0);
    }
    for i in (0..28).rev() {
        let base = usize::from(DEFLATE_LEN_BASE[i]);
        if len >= base {
            return (
                257 + i as u16,
                (len - base) as u32,
                u32::from(DEFLATE_LEN_EXTRA[i]),
            );
        }
    }
    (257, 0, 0)
}

fn deflate_encode_distance(dist: usize) -> (u32, u32, u32) {
    for i in (0..30).rev() {
        let base = usize::from(DEFLATE_DIST_BASE[i]);
        if dist >= base {
            return (
                i as u32,
                (dist - base) as u32,
                u32::from(DEFLATE_DIST_EXTRA[i]),
            );
        }
    }
    (0, 0, 0)
}

const DEFLATE_HASH_BITS: usize = 14;
const DEFLATE_HASH_SIZE: usize = 1 << DEFLATE_HASH_BITS;
const DEFLATE_BLOCK_SIZE: usize = 32 * 1024;

fn deflate_hash3(data: &[u8], pos: usize) -> usize {
    let v =
        (u32::from(data[pos]) << 16) | (u32::from(data[pos + 1]) << 8) | u32::from(data[pos + 2]);
    ((v.wrapping_mul(2_654_435_761)) >> (32 - DEFLATE_HASH_BITS)) as usize
}

enum DeflateTok {
    Lit(u8),
    Match { len: u16, dist: u16 },
}

fn deflate_lz77_block(block: &[u8]) -> Vec<DeflateTok> {
    let mut tokens = Vec::with_capacity(block.len());
    let mut head = [u32::MAX; DEFLATE_HASH_SIZE];
    let mut prev = vec![u32::MAX; block.len()];
    let mut pos = 0usize;

    while pos < block.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if pos + 3 <= block.len() {
            let h = deflate_hash3(block, pos);
            let mut cur = head[h];
            prev[pos] = cur;
            head[h] = pos as u32;

            let max_len = (block.len() - pos).min(258);
            let mut chain_steps = 0usize;
            while cur != u32::MAX && chain_steps < 32 {
                let cpos = cur as usize;
                let dist = pos - cpos;
                if dist == 0 || dist > 32_768 {
                    break;
                }
                if block[cpos] == block[pos]
                    && block[cpos + 1] == block[pos + 1]
                    && block[cpos + 2] == block[pos + 2]
                {
                    let mut mlen = 3;
                    while mlen < max_len && block[cpos + mlen] == block[pos + mlen] {
                        mlen += 1;
                    }
                    if mlen > best_len {
                        best_len = mlen;
                        best_dist = dist;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
                cur = prev[cpos];
                chain_steps += 1;
            }
        }

        if best_len >= 3 {
            tokens.push(DeflateTok::Match {
                len: best_len as u16,
                dist: best_dist as u16,
            });
            // Insert intermediate positions into hash chain for stronger compression.
            let end = (pos + best_len).min(block.len());
            for (p, prev_slot) in prev.iter_mut().enumerate().take(end).skip(pos + 1) {
                if p + 3 <= block.len() {
                    let h = deflate_hash3(block, p);
                    *prev_slot = head[h];
                    head[h] = p as u32;
                }
            }
            pos += best_len;
        } else {
            tokens.push(DeflateTok::Lit(block[pos]));
            pos += 1;
        }
    }
    tokens
}

fn estimate_fixed_bits(tokens: &[DeflateTok]) -> usize {
    let mut bits = 3usize + 7; // BFINAL + BTYPE + EOB(256)
    for tok in tokens {
        match *tok {
            DeflateTok::Lit(b) => {
                bits += if b <= 143 { 8 } else { 9 };
            }
            DeflateTok::Match { len, dist } => {
                let (lsym, _, lextra) = deflate_encode_length(usize::from(len));
                let (_, _, dextra) = deflate_encode_distance(usize::from(dist));
                let lbits = if lsym <= 279 { 7 } else { 8 };
                bits += lbits + lextra as usize + 5 + dextra as usize;
            }
        }
    }
    bits
}

fn write_deflate_block(bw: &mut BitWriter, block: &[u8], is_final: bool) {
    let bfinal = u32::from(is_final);
    if block.is_empty() {
        bw.write_lsb(bfinal, 1);
        bw.write_lsb(1, 2); // Fixed Huffman
        write_fixed_litlen(bw, 256); // End-of-block
        return;
    }

    let tokens = deflate_lz77_block(block);
    let fixed_bits = estimate_fixed_bits(&tokens);
    let stored_bits = (block.len() + 5) * 8;

    if fixed_bits < stored_bits {
        bw.write_lsb(bfinal, 1);
        bw.write_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)
        for tok in &tokens {
            match *tok {
                DeflateTok::Lit(b) => write_fixed_litlen(bw, u16::from(b)),
                DeflateTok::Match { len, dist } => {
                    let (lsym, lval, lextra) = deflate_encode_length(usize::from(len));
                    write_fixed_litlen(bw, lsym);
                    bw.write_lsb(lval, lextra);
                    let (dsym, dval, dextra) = deflate_encode_distance(usize::from(dist));
                    bw.write_msb(dsym, 5);
                    bw.write_lsb(dval, dextra);
                }
            }
        }
        write_fixed_litlen(bw, 256);
    } else {
        // Stored block fallback (BTYPE = 00) prevents expansion on incompressible data.
        bw.write_lsb(bfinal, 1);
        bw.write_lsb(0, 2);
        let len = block.len() as u16;
        let nlen = !len;
        bw.write_raw_bytes(&len.to_le_bytes());
        bw.write_raw_bytes(&nlen.to_le_bytes());
        bw.write_raw_bytes(block);
    }
}

/// Streaming RFC 1952 Gzip encoder (DEFLATE LZ77 + Fixed Huffman + Stored fallback + CRC32).
pub struct GzipEncoder {
    bw: BitWriter,
    header_emitted: bool,
    pending: Vec<u8>,
    crc: Crc32Hasher,
    isize: u32,
}

impl Default for GzipEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl GzipEncoder {
    pub fn new() -> Self {
        Self {
            bw: BitWriter::new(),
            header_emitted: false,
            pending: Vec::with_capacity(DEFLATE_BLOCK_SIZE),
            crc: Crc32Hasher::new(),
            isize: 0,
        }
    }

    fn emit_header(&mut self) {
        if !self.header_emitted {
            // RFC 1952 10-byte minimal Gzip header: ID1=1f, ID2=8b, CM=08, FLG=0, MTIME=0, XFL=0, OS=ff
            self.bw
                .out
                .extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xff]);
            self.header_emitted = true;
        }
    }

    /// Feeds uncompressed bytes into the Gzip stream and returns compressed bytes produced so far.
    pub fn write(&mut self, mut input: &[u8]) -> Vec<u8> {
        self.emit_header();
        self.crc.update(input);
        self.isize = self.isize.wrapping_add(input.len() as u32);

        while !input.is_empty() {
            let space = DEFLATE_BLOCK_SIZE - self.pending.len();
            let take = space.min(input.len());
            self.pending.extend_from_slice(&input[..take]);
            input = &input[take..];

            if self.pending.len() == DEFLATE_BLOCK_SIZE {
                write_deflate_block(&mut self.bw, &self.pending, false);
                self.pending.clear();
            }
        }
        self.bw.drain_bytes()
    }

    /// Finalizes the Gzip stream with the final DEFLATE block, CRC-32, and ISIZE trailer.
    pub fn finish(mut self) -> Vec<u8> {
        self.emit_header();
        write_deflate_block(&mut self.bw, &self.pending, true);
        let mut out = self.bw.finish();
        out.extend_from_slice(&self.crc.finalize().to_le_bytes());
        out.extend_from_slice(&self.isize.to_le_bytes());
        out
    }
}

/// Canonical RFC 1951 Huffman decoder table (supports both Fixed and Dynamic Huffman trees).
struct CanonicalHuffman {
    first_code: [u32; 16],
    count: [u32; 16],
    offset: [usize; 16],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl CanonicalHuffman {
    fn from_lengths(lengths: &[u8]) -> Result<Self, CompressError> {
        let mut count = [0u32; 16];
        let mut max_bits = 0usize;
        for &len in lengths {
            if len > 15 {
                return Err(CompressError::CorruptStream(
                    "Huffman code length > 15".to_string(),
                ));
            }
            if len > 0 {
                count[usize::from(len)] += 1;
                max_bits = max_bits.max(usize::from(len));
            }
        }

        let mut first_code = [0u32; 16];
        let mut offset = [0usize; 16];
        let mut code = 0u32;
        let mut total = 0usize;
        for bits in 1..=15 {
            code = (code + count[bits - 1]) << 1;
            first_code[bits] = code;
            offset[bits] = total;
            total += count[bits] as usize;
        }

        let mut symbols = vec![0u16; total];
        let mut next_idx = offset;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = usize::from(len);
                symbols[next_idx[l]] = sym as u16;
                next_idx[l] += 1;
            }
        }

        Ok(Self {
            first_code,
            count,
            offset,
            symbols,
            max_bits,
        })
    }

    fn fixed_litlen() -> Self {
        let mut lengths = [0u8; 288];
        lengths[..144].fill(8);
        lengths[144..256].fill(9);
        lengths[256..280].fill(7);
        lengths[280..288].fill(8);
        Self::from_lengths(&lengths).expect("fixed litlen table is valid")
    }

    fn fixed_dist() -> Self {
        let lengths = [5u8; 32];
        Self::from_lengths(&lengths).expect("fixed dist table is valid")
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, CompressError> {
        let mut code = 0u32;
        for bits in 1..=self.max_bits {
            let bit = br.read_bits(1)?;
            code = (code << 1) | bit;
            if self.count[bits] > 0 && code >= self.first_code[bits] {
                let delta = code - self.first_code[bits];
                if delta < self.count[bits] {
                    return Ok(self.symbols[self.offset[bits] + delta as usize]);
                }
            }
        }
        Err(CompressError::CorruptStream(
            "invalid Huffman symbol in DEFLATE stream".to_string(),
        ))
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    acc: u64,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            acc: 0,
            nbits: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, needed: u32) -> Result<(), CompressError> {
        while self.nbits < needed {
            if self.byte_pos >= self.data.len() {
                return Err(CompressError::UnexpectedEof);
            }
            self.acc |= u64::from(self.data[self.byte_pos]) << self.nbits;
            self.byte_pos += 1;
            self.nbits += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, count: u32) -> Result<u32, CompressError> {
        if count == 0 {
            return Ok(0);
        }
        self.ensure_bits(count)?;
        let val = (self.acc & ((1u64 << count) - 1)) as u32;
        self.acc >>= count;
        self.nbits -= count;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let discard = self.nbits % 8;
        if discard > 0 {
            self.acc >>= discard;
            self.nbits -= discard;
        }
    }

    fn read_u16_le_aligned(&mut self) -> Result<u16, CompressError> {
        self.align_byte();
        let lo = self.read_bits(8)? as u8;
        let hi = self.read_bits(8)? as u8;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    fn read_aligned_bytes(&mut self, len: usize, dst: &mut Vec<u8>) -> Result<(), CompressError> {
        self.align_byte();
        let mut remaining = len;
        while remaining > 0 && self.nbits >= 8 {
            dst.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.nbits -= 8;
            remaining -= 1;
        }
        if self.byte_pos + remaining > self.data.len() {
            return Err(CompressError::UnexpectedEof);
        }
        dst.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + remaining]);
        self.byte_pos += remaining;
        Ok(())
    }

    fn consumed_bytes(&self) -> usize {
        self.byte_pos - (self.nbits as usize / 8)
    }
}

fn parse_gzip_header(data: &[u8]) -> Result<usize, CompressError> {
    if data.len() < 10 {
        return Err(CompressError::UnexpectedEof);
    }
    if data[0] != GZIP_MAGIC[0] || data[1] != GZIP_MAGIC[1] {
        return Err(CompressError::InvalidMagic);
    }
    if data[2] != 8 {
        return Err(CompressError::CorruptStream(format!(
            "unsupported Gzip compression method {}",
            data[2]
        )));
    }
    let flg = data[3];
    if (flg & 0xe0) != 0 {
        return Err(CompressError::CorruptStream(
            "reserved Gzip header flag bits set".to_string(),
        ));
    }
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        // FEXTRA
        if pos + 2 > data.len() {
            return Err(CompressError::UnexpectedEof);
        }
        let xlen = usize::from(u16::from_le_bytes([data[pos], data[pos + 1]]));
        pos += 2 + xlen;
        if pos > data.len() {
            return Err(CompressError::UnexpectedEof);
        }
    }
    if (flg & 0x08) != 0 {
        // FNAME (NUL-terminated)
        let nul = data[pos..]
            .iter()
            .position(|&b| b == 0)
            .ok_or(CompressError::UnexpectedEof)?;
        pos += nul + 1;
    }
    if (flg & 0x10) != 0 {
        // FCOMMENT (NUL-terminated)
        let nul = data[pos..]
            .iter()
            .position(|&b| b == 0)
            .ok_or(CompressError::UnexpectedEof)?;
        pos += nul + 1;
    }
    if (flg & 0x02) != 0 {
        // FHCRC
        if pos + 2 > data.len() {
            return Err(CompressError::UnexpectedEof);
        }
        pos += 2;
    }
    Ok(pos)
}

fn inflate_deflate(data: &[u8]) -> Result<(Vec<u8>, usize), CompressError> {
    let mut br = BitReader::new(data);
    let mut out = Vec::new();
    let fixed_ll = CanonicalHuffman::fixed_litlen();
    let fixed_dist = CanonicalHuffman::fixed_dist();

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;

        match btype {
            0 => {
                // Stored block
                let len = br.read_u16_le_aligned()?;
                let nlen = br.read_u16_le_aligned()?;
                if len != !nlen {
                    return Err(CompressError::CorruptStream(
                        "DEFLATE stored block LEN/NLEN mismatch".to_string(),
                    ));
                }
                br.read_aligned_bytes(usize::from(len), &mut out)?;
            }
            1 | 2 => {
                let (ll_tbl, dist_tbl);
                let (ll_ref, dist_ref) = if btype == 1 {
                    (&fixed_ll, &fixed_dist)
                } else {
                    let hlit = (br.read_bits(5)? + 257) as usize;
                    let hdist = (br.read_bits(5)? + 1) as usize;
                    let hclen = (br.read_bits(4)? + 4) as usize;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[DEFLATE_CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = CanonicalHuffman::from_lengths(&cl_lens)?;
                    let total_codes = hlit + hdist;
                    let mut all_lens = Vec::with_capacity(total_codes);
                    while all_lens.len() < total_codes {
                        let sym = cl_tbl.decode(&mut br)?;
                        match sym {
                            0..=15 => all_lens.push(sym as u8),
                            16 => {
                                let prev = *all_lens.last().ok_or_else(|| {
                                    CompressError::CorruptStream(
                                        "DEFLATE dynamic RLE 16 with no previous length"
                                            .to_string(),
                                    )
                                })?;
                                let repeat = (br.read_bits(2)? + 3) as usize;
                                for _ in 0..repeat {
                                    all_lens.push(prev);
                                }
                            }
                            17 => {
                                let repeat = (br.read_bits(3)? + 3) as usize;
                                all_lens.resize(all_lens.len() + repeat, 0);
                            }
                            18 => {
                                let repeat = (br.read_bits(7)? + 11) as usize;
                                all_lens.resize(all_lens.len() + repeat, 0);
                            }
                            _ => {
                                return Err(CompressError::CorruptStream(
                                    "invalid code length symbol".to_string(),
                                ))
                            }
                        }
                    }
                    if all_lens.len() != total_codes {
                        return Err(CompressError::CorruptStream(
                            "DEFLATE dynamic Huffman lengths overflow".to_string(),
                        ));
                    }
                    ll_tbl = CanonicalHuffman::from_lengths(&all_lens[..hlit])?;
                    dist_tbl = CanonicalHuffman::from_lengths(&all_lens[hlit..])?;
                    (&ll_tbl, &dist_tbl)
                };

                loop {
                    let sym = ll_ref.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = usize::from(sym - 257);
                        let extra = br.read_bits(u32::from(DEFLATE_LEN_EXTRA[li]))? as usize;
                        let length = usize::from(DEFLATE_LEN_BASE[li]) + extra;

                        let dsym = dist_ref.decode(&mut br)? as usize;
                        if dsym >= 30 {
                            return Err(CompressError::CorruptStream(
                                "invalid DEFLATE distance symbol".to_string(),
                            ));
                        }
                        let dextra = br.read_bits(u32::from(DEFLATE_DIST_EXTRA[dsym]))? as usize;
                        let dist = usize::from(DEFLATE_DIST_BASE[dsym]) + dextra;
                        if dist == 0 || dist > out.len() {
                            return Err(CompressError::InvalidBackreference);
                        }
                        let start = out.len() - dist;
                        for i in 0..length {
                            let b = out[start + i];
                            out.push(b);
                        }
                    } else {
                        return Err(CompressError::CorruptStream(format!(
                            "invalid DEFLATE lit/len symbol {sym}"
                        )));
                    }
                }
            }
            _ => {
                return Err(CompressError::CorruptStream(
                    "reserved DEFLATE block type 3".to_string(),
                ))
            }
        }

        if bfinal != 0 {
            break;
        }
    }

    br.align_byte();
    Ok((out, br.consumed_bytes()))
}

/// Streaming RFC 1952 Gzip / RFC 1951 DEFLATE decoder (supports Stored, Fixed, and Dynamic
/// Huffman blocks, and verifies CRC-32 + ISIZE on `finish()`).
pub struct GzipDecoder {
    buf: Vec<u8>,
}

impl Default for GzipDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl GzipDecoder {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Feeds compressed Gzip stream bytes (may be passed in arbitrary chunk sizes).
    pub fn write(&mut self, chunk: &[u8]) -> Result<Vec<u8>, CompressError> {
        self.buf.extend_from_slice(chunk);
        if self.buf.len() >= 2 && (self.buf[0] != GZIP_MAGIC[0] || self.buf[1] != GZIP_MAGIC[1]) {
            return Err(CompressError::InvalidMagic);
        }
        Ok(Vec::new())
    }

    /// Completes decompression and validates the RFC 1952 CRC-32 and ISIZE trailer.
    pub fn finish(self) -> Result<Vec<u8>, CompressError> {
        let hdr_len = parse_gzip_header(&self.buf)?;
        let (decoded, deflate_used) = inflate_deflate(&self.buf[hdr_len..])?;
        let trailer_pos = hdr_len + deflate_used;
        if trailer_pos + 8 > self.buf.len() {
            return Err(CompressError::UnexpectedEof);
        }
        let expected_crc = u32::from_le_bytes([
            self.buf[trailer_pos],
            self.buf[trailer_pos + 1],
            self.buf[trailer_pos + 2],
            self.buf[trailer_pos + 3],
        ]);
        let expected_isize = u32::from_le_bytes([
            self.buf[trailer_pos + 4],
            self.buf[trailer_pos + 5],
            self.buf[trailer_pos + 6],
            self.buf[trailer_pos + 7],
        ]);
        let actual_crc = crc32(&decoded);
        if actual_crc != expected_crc {
            return Err(CompressError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        let actual_isize = decoded.len() as u32;
        if actual_isize != expected_isize {
            return Err(CompressError::ChecksumMismatch {
                expected: expected_isize,
                actual: actual_isize,
            });
        }
        Ok(decoded)
    }
}

/// One-shot RFC 1952 Gzip compression.
pub fn gzip_compress(data: &[u8]) -> Vec<u8> {
    let mut enc = GzipEncoder::new();
    let mut out = enc.write(data);
    out.extend_from_slice(&enc.finish());
    out
}

/// One-shot RFC 1952 Gzip decompression.
pub fn gzip_decompress(data: &[u8]) -> Result<Vec<u8>, CompressError> {
    let mut dec = GzipDecoder::new();
    let mut out = dec.write(data)?;
    out.extend_from_slice(&dec.finish()?);
    Ok(out)
}

// =============================================================================
// 4. Streaming RFC 8878-Framed Zstd (`ZstdEncoder`, `ZstdDecoder`)
// =============================================================================

const ZSTD_BLOCK_MAX_SIZE: usize = 128 * 1024;
const ZSTD_HASH_BITS: usize = 15;
const ZSTD_HASH_SIZE: usize = 1 << ZSTD_HASH_BITS;

fn write_varint(dst: &mut Vec<u8>, mut val: usize) {
    while val >= 0x80 {
        dst.push(((val & 0x7f) as u8) | 0x80);
        val >>= 7;
    }
    dst.push(val as u8);
}

fn read_varint(src: &[u8], pos: &mut usize) -> Result<usize, CompressError> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        if *pos >= src.len() {
            return Err(CompressError::UnexpectedEof);
        }
        let b = src[*pos];
        *pos += 1;
        if shift >= 56 {
            return Err(CompressError::CorruptStream(
                "Zstd varint overflow".to_string(),
            ));
        }
        val |= usize::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn zstd_hash4(data: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    ((v.wrapping_mul(2_654_435_761)) >> (32 - ZSTD_HASH_BITS)) as usize
}

struct ZstdSeq {
    lit_len: usize,
    offset_val: usize, // 1..=3 = repeat offset 1..3; >= 4 = literal_offset + 3
    match_len: usize,
}

/// Encodes a Zstd `Compressed_Block` payload containing an RFC 8878-style Literals Section
/// (`Raw` or `RLE`) and an LZ77 Sequences Section with 3-slot repeat-offset history.
fn zstd_compress_block_lz(block: &[u8], rep: &mut [usize; 3]) -> Vec<u8> {
    let mut literals: Vec<u8> = Vec::with_capacity(block.len() / 2);
    let mut seqs: Vec<ZstdSeq> = Vec::new();

    let mut head = [u32::MAX; ZSTD_HASH_SIZE];
    let mut prev = vec![u32::MAX; block.len()];
    let mut anchor = 0usize;
    let mut pos = 0usize;

    while pos + 4 <= block.len() {
        let h = zstd_hash4(block, pos);
        let mut cur = head[h];
        prev[pos] = cur;
        head[h] = pos as u32;

        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let mut steps = 0usize;
        while cur != u32::MAX && steps < 32 {
            let cpos = cur as usize;
            let dist = pos - cpos;
            if dist > 0
                && dist <= ZSTD_BLOCK_MAX_SIZE
                && block[cpos..cpos + 4] == block[pos..pos + 4]
            {
                let mut mlen = 4;
                while pos + mlen < block.len() && block[cpos + mlen] == block[pos + mlen] {
                    mlen += 1;
                }
                if mlen > best_len {
                    best_len = mlen;
                    best_dist = dist;
                    if best_len >= 128 {
                        break;
                    }
                }
            }
            cur = prev[cpos];
            steps += 1;
        }

        if best_len >= 4 {
            let lit_len = pos - anchor;
            literals.extend_from_slice(&block[anchor..pos]);

            // RFC 8878 Section 3.1.1.5 repeat-offset encoding
            let offset_val = if best_dist == rep[0] && lit_len > 0 {
                1
            } else if best_dist == rep[1] && lit_len > 0 {
                rep.swap(0, 1);
                2
            } else if best_dist == rep[2] && lit_len > 0 {
                let d = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                3
            } else {
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = best_dist;
                best_dist + 3
            };

            seqs.push(ZstdSeq {
                lit_len,
                offset_val,
                match_len: best_len,
            });

            let end = (pos + best_len).min(block.len());
            for (p, prev_slot) in prev.iter_mut().enumerate().take(end).skip(pos + 1) {
                if p + 4 <= block.len() {
                    let hp = zstd_hash4(block, p);
                    *prev_slot = head[hp];
                    head[hp] = p as u32;
                }
            }
            pos += best_len;
            anchor = pos;
        } else {
            pos += 1;
        }
    }

    literals.extend_from_slice(&block[anchor..]);

    // Encode block payload:
    // [Literals_Section]: type byte (0=Raw, 1=RLE) + varint len + bytes (1 byte for RLE)
    // [Sequences_Section]: varint num_seqs + packed sequences
    let mut payload = Vec::with_capacity(literals.len() + seqs.len() * 4 + 16);
    let lits_rle = !literals.is_empty() && literals.iter().all(|&b| b == literals[0]);
    if lits_rle {
        payload.push(1); // RLE_Literals_Block
        write_varint(&mut payload, literals.len());
        payload.push(literals[0]);
    } else {
        payload.push(0); // Raw_Literals_Block
        write_varint(&mut payload, literals.len());
        payload.extend_from_slice(&literals);
    }

    write_varint(&mut payload, seqs.len());
    for s in &seqs {
        // Compact 1-byte descriptor when lit_len < 15, match_len - 4 < 15, and repeat offset!
        let ll_nib = s.lit_len.min(15) as u8;
        let ml_adj = s.match_len - 4;
        let ml_nib = ml_adj.min(15) as u8;
        let is_rep = s.offset_val <= 3;
        let tag = (ll_nib << 4) | ml_nib;
        payload.push(tag);
        if s.lit_len >= 15 {
            write_varint(&mut payload, s.lit_len - 15);
        }
        if ml_adj >= 15 {
            write_varint(&mut payload, ml_adj - 15);
        }
        if is_rep {
            payload.push(s.offset_val as u8);
        } else {
            write_varint(&mut payload, s.offset_val);
        }
    }
    payload
}

fn zstd_decompress_block_lz(
    payload: &[u8],
    rep: &mut [usize; 3],
    max_out: usize,
) -> Result<Vec<u8>, CompressError> {
    let mut pos = 0usize;
    if pos >= payload.len() {
        return Err(CompressError::UnexpectedEof);
    }
    let lit_type = payload[pos];
    pos += 1;
    let lit_total = read_varint(payload, &mut pos)?;
    if lit_total > max_out {
        return Err(CompressError::CorruptStream(
            "Zstd literals length exceeds block limit".to_string(),
        ));
    }

    let literals: Vec<u8> = match lit_type {
        0 => {
            if pos + lit_total > payload.len() {
                return Err(CompressError::UnexpectedEof);
            }
            let v = payload[pos..pos + lit_total].to_vec();
            pos += lit_total;
            v
        }
        1 => {
            if pos >= payload.len() {
                return Err(CompressError::UnexpectedEof);
            }
            let b = payload[pos];
            pos += 1;
            vec![b; lit_total]
        }
        _ => {
            return Err(CompressError::CorruptStream(format!(
                "invalid Zstd literals section type {lit_type}"
            )))
        }
    };

    let num_seqs = read_varint(payload, &mut pos)?;
    let mut out = Vec::with_capacity(lit_total);
    let mut lit_cursor = 0usize;

    for _ in 0..num_seqs {
        if pos >= payload.len() {
            return Err(CompressError::UnexpectedEof);
        }
        let tag = payload[pos];
        pos += 1;
        let mut lit_len = usize::from(tag >> 4);
        if lit_len == 15 {
            lit_len += read_varint(payload, &mut pos)?;
        }
        let mut ml_adj = usize::from(tag & 0x0f);
        if ml_adj == 15 {
            ml_adj += read_varint(payload, &mut pos)?;
        }
        let match_len = ml_adj + 4;
        let offset_val = read_varint(payload, &mut pos)?;

        if lit_cursor + lit_len > literals.len() {
            return Err(CompressError::CorruptStream(
                "Zstd sequence literal slice out of range".to_string(),
            ));
        }
        if out.len() + lit_len + match_len > max_out {
            return Err(CompressError::CorruptStream(
                "Zstd decoded block exceeds max block size".to_string(),
            ));
        }
        out.extend_from_slice(&literals[lit_cursor..lit_cursor + lit_len]);
        lit_cursor += lit_len;

        let dist = match offset_val {
            0 => return Err(CompressError::InvalidBackreference),
            1 => rep[0],
            2 => {
                rep.swap(0, 1);
                rep[0]
            }
            3 => {
                let d = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
            n => {
                let d = n - 3;
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = d;
                d
            }
        };

        if dist == 0 || dist > out.len() {
            return Err(CompressError::InvalidBackreference);
        }
        let start = out.len() - dist;
        for i in 0..match_len {
            let b = out[start + i];
            out.push(b);
        }
    }

    if lit_cursor < literals.len() {
        let rem = literals.len() - lit_cursor;
        if out.len() + rem > max_out {
            return Err(CompressError::CorruptStream(
                "Zstd trailing literals exceed max block size".to_string(),
            ));
        }
        out.extend_from_slice(&literals[lit_cursor..]);
    }
    Ok(out)
}

/// Streaming RFC 8878-framed Zstd encoder (`0xFD2FB528` magic, optional exact content size,
/// Raw / RLE / LZ-sequence blocks, and trailing 32-bit XXH64 checksum).
pub struct ZstdEncoder {
    header_emitted: bool,
    content_size: Option<u64>,
    pending: Vec<u8>,
    hasher: Xxh64Hasher,
    rep_offsets: [usize; 3],
}

impl Default for ZstdEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ZstdEncoder {
    /// Creates a streaming Zstd encoder without knowing the total input length upfront.
    pub fn new() -> Self {
        Self {
            header_emitted: false,
            content_size: None,
            pending: Vec::with_capacity(ZSTD_BLOCK_MAX_SIZE),
            hasher: Xxh64Hasher::new(0),
            rep_offsets: [1, 4, 8],
        }
    }

    /// Creates a Zstd encoder embedding an exact RFC 8878 `Frame_Content_Size` header field.
    pub fn with_content_size(content_size: u64) -> Self {
        let mut enc = Self::new();
        enc.content_size = Some(content_size);
        enc
    }

    fn emit_header(&mut self, out: &mut Vec<u8>) {
        if self.header_emitted {
            return;
        }
        out.extend_from_slice(&ZSTD_FRAME_MAGIC.to_le_bytes());
        match self.content_size {
            None => {
                // FHD: FCS_Flag=0, Single_Segment=0, Checksum=1 (0x04), DictID=0
                out.push(0x04);
                // Window_Descriptor: exponent=7 (1 << 17 = 128 KiB), mantissa=0 -> 0x38
                out.push(0x38);
            }
            Some(sz) if sz <= 255 => {
                // FHD: FCS_Flag=0, Single_Segment=1 (0x20), Checksum=1 (0x04) -> 1-byte FCS
                out.push(0x24);
                out.push(sz as u8);
            }
            Some(sz) if sz <= u64::from(u32::MAX) => {
                // FHD: FCS_Flag=2 (0x80), Single_Segment=1 (0x20), Checksum=1 (0x04) -> 4-byte FCS
                out.push(0xa4);
                out.extend_from_slice(&(sz as u32).to_le_bytes());
            }
            Some(sz) => {
                // FHD: FCS_Flag=3 (0xc0), Single_Segment=1 (0x20), Checksum=1 (0x04) -> 8-byte FCS
                out.push(0xe4);
                out.extend_from_slice(&sz.to_le_bytes());
            }
        }
        self.header_emitted = true;
    }

    fn emit_block(&mut self, block: &[u8], last: bool, out: &mut Vec<u8>) {
        let last_bit = u32::from(last);
        if block.is_empty() {
            let hdr = last_bit; // Raw_Block (0) of size 0
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            return;
        }

        // Check for pure RLE block first (RFC 8878 Block_Type = 1).
        if block.iter().all(|&b| b == block[0]) {
            let hdr = last_bit | (1 << 1) | ((block.len() as u32) << 3);
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            out.push(block[0]);
            return;
        }

        // Try LZ-sequence Compressed_Block (RFC 8878 Block_Type = 2).
        let mut trial_rep = self.rep_offsets;
        let compressed = zstd_compress_block_lz(block, &mut trial_rep);
        if compressed.len() < block.len() {
            self.rep_offsets = trial_rep;
            let hdr = last_bit | (2 << 1) | ((compressed.len() as u32) << 3);
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            out.extend_from_slice(&compressed);
        } else {
            // Raw_Block fallback (RFC 8878 Block_Type = 0).
            let hdr = last_bit | ((block.len() as u32) << 3);
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            out.extend_from_slice(block);
        }
    }

    /// Feeds uncompressed data into the Zstd encoder, emitting completed 128 KiB blocks.
    pub fn write(&mut self, mut input: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        self.emit_header(&mut out);
        self.hasher.update(input);

        while !input.is_empty() {
            let space = ZSTD_BLOCK_MAX_SIZE - self.pending.len();
            let take = space.min(input.len());
            self.pending.extend_from_slice(&input[..take]);
            input = &input[take..];

            if self.pending.len() == ZSTD_BLOCK_MAX_SIZE {
                let blk = std::mem::take(&mut self.pending);
                self.emit_block(&blk, false, &mut out);
                self.pending = Vec::with_capacity(ZSTD_BLOCK_MAX_SIZE);
            }
        }
        out
    }

    /// Emits the final block and the 4-byte little-endian XXH64 content checksum.
    pub fn finish(mut self) -> Vec<u8> {
        let mut out = Vec::new();
        self.emit_header(&mut out);
        let blk = std::mem::take(&mut self.pending);
        self.emit_block(&blk, true, &mut out);
        let checksum = (self.hasher.finalize() & 0xffff_ffff) as u32;
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }
}

enum ZstdDecState {
    Header,
    BlockHeader,
    BlockBody {
        last: bool,
        block_type: u8,
        size: usize,
    },
    Checksum,
    Done,
}

/// Streaming RFC 8878-framed Zstd decoder validating frame magic, content size, and XXH64.
pub struct ZstdDecoder {
    state: ZstdDecState,
    buf: Vec<u8>,
    has_checksum: bool,
    expected_content_size: Option<u64>,
    decoded_total: u64,
    hasher: Xxh64Hasher,
    rep_offsets: [usize; 3],
}

impl Default for ZstdDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ZstdDecoder {
    pub fn new() -> Self {
        Self {
            state: ZstdDecState::Header,
            buf: Vec::new(),
            has_checksum: false,
            expected_content_size: None,
            decoded_total: 0,
            hasher: Xxh64Hasher::new(0),
            rep_offsets: [1, 4, 8],
        }
    }

    /// Feeds compressed Zstd frame bytes in arbitrary chunk sizes and returns decoded output.
    pub fn write(&mut self, chunk: &[u8]) -> Result<Vec<u8>, CompressError> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();

        loop {
            match self.state {
                ZstdDecState::Header => {
                    if self.buf.len() < 5 {
                        break;
                    }
                    let magic =
                        u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);
                    if magic != ZSTD_FRAME_MAGIC {
                        return Err(CompressError::InvalidMagic);
                    }
                    let fhd = self.buf[4];
                    let fcs_flag = fhd >> 6;
                    let single_segment = (fhd & 0x20) != 0;
                    let checksum_flag = (fhd & 0x04) != 0;
                    let dict_id_flag = fhd & 0x03;

                    let win_len = usize::from(!single_segment);
                    let dict_len = match dict_id_flag {
                        0 => 0,
                        1 => 1,
                        2 => 2,
                        _ => 4,
                    };
                    let fcs_len = match (fcs_flag, single_segment) {
                        (0, false) => 0,
                        (0, true) => 1,
                        (1, _) => 2,
                        (2, _) => 4,
                        _ => 8,
                    };
                    let hdr_len = 5 + win_len + dict_len + fcs_len;
                    if self.buf.len() < hdr_len {
                        break;
                    }
                    let fcs_off = 5 + win_len + dict_len;
                    self.expected_content_size = match fcs_len {
                        0 => None,
                        1 => Some(u64::from(self.buf[fcs_off])),
                        2 => Some(
                            u64::from(u16::from_le_bytes([
                                self.buf[fcs_off],
                                self.buf[fcs_off + 1],
                            ])) + 256,
                        ),
                        4 => Some(u64::from(u32::from_le_bytes([
                            self.buf[fcs_off],
                            self.buf[fcs_off + 1],
                            self.buf[fcs_off + 2],
                            self.buf[fcs_off + 3],
                        ]))),
                        8 => Some(u64::from_le_bytes([
                            self.buf[fcs_off],
                            self.buf[fcs_off + 1],
                            self.buf[fcs_off + 2],
                            self.buf[fcs_off + 3],
                            self.buf[fcs_off + 4],
                            self.buf[fcs_off + 5],
                            self.buf[fcs_off + 6],
                            self.buf[fcs_off + 7],
                        ])),
                        _ => None,
                    };
                    self.has_checksum = checksum_flag;
                    self.buf.drain(..hdr_len);
                    self.state = ZstdDecState::BlockHeader;
                }
                ZstdDecState::BlockHeader => {
                    if self.buf.len() < 3 {
                        break;
                    }
                    let hdr = u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], 0]);
                    self.buf.drain(..3);
                    let last = (hdr & 1) != 0;
                    let block_type = ((hdr >> 1) & 0x03) as u8;
                    let size = (hdr >> 3) as usize;
                    if block_type == 3 {
                        return Err(CompressError::CorruptStream(
                            "reserved Zstd block type 3".to_string(),
                        ));
                    }
                    if size > ZSTD_BLOCK_MAX_SIZE {
                        return Err(CompressError::CorruptStream(format!(
                            "Zstd block size {size} exceeds 128 KiB limit"
                        )));
                    }
                    self.state = ZstdDecState::BlockBody {
                        last,
                        block_type,
                        size,
                    };
                }
                ZstdDecState::BlockBody {
                    last,
                    block_type,
                    size,
                } => {
                    let wire_len = if block_type == 1 { 1 } else { size };
                    if self.buf.len() < wire_len {
                        break;
                    }
                    let decoded = match block_type {
                        0 => self.buf.drain(..wire_len).collect::<Vec<u8>>(),
                        1 => {
                            let b = self.buf.remove(0);
                            vec![b; size]
                        }
                        2 => {
                            let payload: Vec<u8> = self.buf.drain(..wire_len).collect();
                            zstd_decompress_block_lz(
                                &payload,
                                &mut self.rep_offsets,
                                ZSTD_BLOCK_MAX_SIZE,
                            )?
                        }
                        _ => unreachable!(),
                    };

                    self.hasher.update(&decoded);
                    self.decoded_total = self.decoded_total.wrapping_add(decoded.len() as u64);
                    out.extend_from_slice(&decoded);

                    if last {
                        if let Some(expected_sz) = self.expected_content_size {
                            if self.decoded_total != expected_sz {
                                return Err(CompressError::CorruptStream(format!(
                                    "Zstd decoded length {} != header Frame_Content_Size {}",
                                    self.decoded_total, expected_sz
                                )));
                            }
                        }
                        self.state = if self.has_checksum {
                            ZstdDecState::Checksum
                        } else {
                            ZstdDecState::Done
                        };
                    } else {
                        self.state = ZstdDecState::BlockHeader;
                    }
                }
                ZstdDecState::Checksum => {
                    if self.buf.len() < 4 {
                        break;
                    }
                    let expected =
                        u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);
                    self.buf.drain(..4);
                    let actual = (self.hasher.finalize() & 0xffff_ffff) as u32;
                    if actual != expected {
                        return Err(CompressError::ChecksumMismatch { expected, actual });
                    }
                    self.state = ZstdDecState::Done;
                }
                ZstdDecState::Done => {
                    if !self.buf.is_empty() {
                        return Err(CompressError::CorruptStream(
                            "unexpected trailing bytes after Zstd frame".to_string(),
                        ));
                    }
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Verifies that the Zstd frame completed cleanly and passed XXH64 verification.
    pub fn finish(self) -> Result<Vec<u8>, CompressError> {
        match self.state {
            ZstdDecState::Done => Ok(Vec::new()),
            _ => Err(CompressError::UnexpectedEof),
        }
    }
}

/// One-shot RFC 8878-framed Zstd compression (embedding exact content size + XXH64 checksum).
pub fn zstd_compress(data: &[u8]) -> Vec<u8> {
    let mut enc = ZstdEncoder::with_content_size(data.len() as u64);
    let mut out = enc.write(data);
    out.extend_from_slice(&enc.finish());
    out
}

/// One-shot RFC 8878-framed Zstd decompression.
pub fn zstd_decompress(data: &[u8]) -> Result<Vec<u8>, CompressError> {
    let mut dec = ZstdDecoder::new();
    let mut out = dec.write(data)?;
    out.extend_from_slice(&dec.finish()?);
    Ok(out)
}
