#![forbid(unsafe_code)]
//! `noesis::sec_std::crypto` — Constant-Time Pure-Rust Cryptographic Primitives.
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]`. Implements:
//! - Constant-time comparison ([`ct_eq`]), branchless selection, and memory zeroization
//! - FIPS 180-4 [`Sha256Hasher`] / [`sha256`] and [`Sha512Hasher`] / [`sha512`]
//! - RFC 2104 [`hmac_sha256`] and RFC 5869 [`hkdf_extract`] / [`hkdf_expand`] /
//!   RFC 8446 [`hkdf_expand_label`]
//! - Official BLAKE3 unkeyed hash, keyed MAC ([`blake3_keyed_hash`]), and KDF
//!   ([`blake3_derive_key`])
//! - RFC 8439 [`chacha20_block`], [`chacha20_xor`], [`poly1305_mac`], and
//!   [`chacha20_poly1305_encrypt`] / [`chacha20_poly1305_decrypt`] AEAD
//! - RFC 7748 [`x25519`] / [`x25519_basepoint`] / [`x25519_checked`] over
//!   $\mathbb{F}_{2^{255}-19}$ using a constant-time Montgomery ladder
//! - RFC 8032 [`ed25519_public_key`], [`ed25519_sign`], [`ed25519_verify`], and
//!   [`Ed25519Keypair`] over Twisted Edwards25519 + SHA-512

use std::fmt;
use std::sync::OnceLock;

use crate::sec_std::csprng;

/// Cryptographic operation errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CryptoError {
    /// Requested output length exceeds the algorithm's RFC limit (e.g., HKDF > 255 * 32).
    InvalidLength,
    /// AEAD authentication tag verification failed (ciphertext, AAD, nonce, or tag tampered).
    AuthenticationFailed,
    /// X25519 peer public key yielded the all-zero low-order shared secret.
    LowOrderPoint,
    /// Invalid key or label encoding.
    InvalidInput(&'static str),
}

impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength => write!(f, "invalid cryptographic output length"),
            Self::AuthenticationFailed => write!(f, "AEAD authentication tag verification failed"),
            Self::LowOrderPoint => {
                write!(f, "X25519 shared secret is the all-zero low-order point")
            }
            Self::InvalidInput(msg) => write!(f, "invalid cryptographic input: {msg}"),
        }
    }
}

impl std::error::Error for CryptoError {}

// =============================================================================
// 1. Constant-Time Utilities
// =============================================================================

/// Constant-time byte slice equality comparison.
///
/// Compares every byte without early-exit branches when `a.len() == b.len()`,
/// passing the accumulated XOR difference through [`std::hint::black_box`] to
/// inhibit compiler short-circuiting.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// Branchless constant-time selection: returns `a` if `choice == 1`, `b` if `choice == 0`.
#[inline]
pub fn ct_select_u8(choice: u8, a: u8, b: u8) -> u8 {
    let mask = 0u8.wrapping_sub(std::hint::black_box(choice & 1));
    (a & mask) | (b & !mask)
}

/// Branchless constant-time selection for `u64`: returns `a` if `choice == 1`, `b` if `choice == 0`.
#[inline]
pub fn ct_select_u64(choice: u64, a: u64, b: u64) -> u64 {
    let mask = 0u64.wrapping_sub(std::hint::black_box(choice & 1));
    (a & mask) | (b & !mask)
}

/// Best-effort zero-`unsafe` overwrite of secret bytes inhibited from dead-store elimination.
pub fn zeroize(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = 0;
    }
    std::hint::black_box(buf);
}

// =============================================================================
// 2. FIPS 180-4 SHA-256
// =============================================================================

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher.
#[derive(Clone)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    /// Creates a fresh SHA-256 hasher.
    pub const fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (word, chunk) in w[..16].iter_mut().zip(block.chunks_exact(4)) {
            *word = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    /// Feeds arbitrary bytes into the SHA-256 state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress_block(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }

        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            Self::compress_block(&mut self.state, &blk);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Finalizes and returns the 32-byte SHA-256 digest without consuming `self`.
    pub fn finalize_cloned(&self) -> [u8; 32] {
        self.clone().finalize()
    }

    /// Finalizes the SHA-256 digest, consuming the hasher.
    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            Self::compress_block(&mut self.state, &blk);
            self.buf = [0u8; 64];
            self.buf_len = 0;
        } else {
            self.buf[self.buf_len..56].fill(0);
        }

        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        Self::compress_block(&mut self.state, &blk);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize()
}

// =============================================================================
// 3. FIPS 180-4 SHA-512 (Required for RFC 8032 Ed25519)
// =============================================================================

const SHA512_H0: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const SHA512_K: [u64; 80] = [
    0x428a_2f98_d728_ae22,
    0x7137_4491_23ef_65cd,
    0xb5c0_fbcf_ec4d_3b2f,
    0xe9b5_dba5_8189_dbbc,
    0x3956_c25b_f348_b538,
    0x59f1_11f1_b605_d019,
    0x923f_82a4_af19_4f9b,
    0xab1c_5ed5_da6d_8118,
    0xd807_aa98_a303_0242,
    0x1283_5b01_4570_6fbe,
    0x2431_85be_4ee4_b28c,
    0x550c_7dc3_d5ff_b4e2,
    0x72be_5d74_f27b_896f,
    0x80de_b1fe_3b16_96b1,
    0x9bdc_06a7_25c7_1235,
    0xc19b_f174_cf69_2694,
    0xe49b_69c1_9ef1_4ad2,
    0xefbe_4786_384f_25e3,
    0x0fc1_9dc6_8b8c_d5b5,
    0x240c_a1cc_77ac_9c65,
    0x2de9_2c6f_592b_0275,
    0x4a74_84aa_6ea6_e483,
    0x5cb0_a9dc_bd41_fbd4,
    0x76f9_88da_8311_53b5,
    0x983e_5152_ee66_dfab,
    0xa831_c66d_2db4_3210,
    0xb003_27c8_98fb_213f,
    0xbf59_7fc7_beef_0ee4,
    0xc6e0_0bf3_3da8_8fc2,
    0xd5a7_9147_930a_a725,
    0x06ca_6351_e003_826f,
    0x1429_2967_0a0e_6e70,
    0x27b7_0a85_46d2_2ffc,
    0x2e1b_2138_5c26_c926,
    0x4d2c_6dfc_5ac4_2aed,
    0x5338_0d13_9d95_b3df,
    0x650a_7354_8baf_63de,
    0x766a_0abb_3c77_b2a8,
    0x81c2_c92e_47ed_aee6,
    0x9272_2c85_1482_353b,
    0xa2bf_e8a1_4cf1_0364,
    0xa81a_664b_bc42_3001,
    0xc24b_8b70_d0f8_9791,
    0xc76c_51a3_0654_be30,
    0xd192_e819_d6ef_5218,
    0xd699_0624_5565_a910,
    0xf40e_3585_5771_202a,
    0x106a_a070_32bb_d1b8,
    0x19a4_c116_b8d2_d0c8,
    0x1e37_6c08_5141_ab53,
    0x2748_774c_df8e_eb99,
    0x34b0_bcb5_e19b_48a8,
    0x391c_0cb3_c5c9_5a63,
    0x4ed8_aa4a_e341_8acb,
    0x5b9c_ca4f_7763_e373,
    0x682e_6ff3_d6b2_b8a3,
    0x748f_82ee_5def_b2fc,
    0x78a5_636f_4317_2f60,
    0x84c8_7814_a1f0_ab72,
    0x8cc7_0208_1a64_39ec,
    0x90be_fffa_2363_1e28,
    0xa450_6ceb_de82_bde9,
    0xbef9_a3f7_b2c6_7915,
    0xc671_78f2_e372_532b,
    0xca27_3ece_ea26_619c,
    0xd186_b8c7_21c0_c207,
    0xeada_7dd6_cde0_eb1e,
    0xf57d_4f7f_ee6e_d178,
    0x06f0_67aa_7217_6fba,
    0x0a63_7dc5_a2c8_98a6,
    0x113f_9804_bef9_0dae,
    0x1b71_0b35_131c_471b,
    0x28db_77f5_2304_7d84,
    0x32ca_ab7b_40c7_2493,
    0x3c9e_be0a_15c9_bebc,
    0x431d_67c4_9c10_0d4c,
    0x4cc5_d4be_cb3e_42b6,
    0x597f_299c_fc65_7e2a,
    0x5fcb_6fab_3ad6_faec,
    0x6c44_198c_4a47_5817,
];

/// Streaming FIPS 180-4 SHA-512 hasher.
#[derive(Clone)]
pub struct Sha512Hasher {
    state: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_len: u128,
}

impl Default for Sha512Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512Hasher {
    /// Creates a fresh SHA-512 hasher.
    pub const fn new() -> Self {
        Self {
            state: SHA512_H0,
            buf: [0u8; 128],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress_block(state: &mut [u64; 8], block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for (word, chunk) in w[..16].iter_mut().zip(block.chunks_exact(8)) {
            *word = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    /// Feeds arbitrary bytes into the SHA-512 state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u128);

        if self.buf_len > 0 {
            let take = (128 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 128 {
                let blk = self.buf;
                Self::compress_block(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }

        while data.len() >= 128 {
            let mut blk = [0u8; 128];
            blk.copy_from_slice(&data[..128]);
            Self::compress_block(&mut self.state, &blk);
            data = &data[128..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Finalizes and returns the 64-byte SHA-512 digest.
    pub fn finalize(mut self) -> [u8; 64] {
        let total_bits = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 112 {
            self.buf[self.buf_len..128].fill(0);
            let blk = self.buf;
            Self::compress_block(&mut self.state, &blk);
            self.buf = [0u8; 128];
            self.buf_len = 0;
        } else {
            self.buf[self.buf_len..112].fill(0);
        }

        self.buf[112..128].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        Self::compress_block(&mut self.state, &blk);

        let mut out = [0u8; 64];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Computes the FIPS 180-4 SHA-512 digest of `data`.
pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512Hasher::new();
    h.update(data);
    h.finalize()
}

// =============================================================================
// 4. HMAC-SHA256 & HKDF-SHA256 (RFC 2104, RFC 5869, RFC 8446 Section 7.1)
// =============================================================================

/// Computes RFC 2104 `HMAC-SHA256(key, data)`.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }

    let mut inner = Sha256Hasher::new();
    inner.update(&ipad);
    inner.update(data);
    let inner_hash = inner.finalize();

    let mut outer = Sha256Hasher::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    let out = outer.finalize();

    zeroize(&mut k_block);
    zeroize(&mut ipad);
    zeroize(&mut opad);
    out
}

/// Verifies an `HMAC-SHA256` MAC in constant time.
pub fn hmac_sha256_verify(key: &[u8], data: &[u8], expected: &[u8; 32]) -> bool {
    let actual = hmac_sha256(key, data);
    ct_eq(&actual, expected)
}

/// Computes RFC 5869 `HKDF-Extract(salt, ikm)` using SHA-256.
pub fn hkdf_extract(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    if salt.is_empty() {
        hmac_sha256(&[0u8; 32], ikm)
    } else {
        hmac_sha256(salt, ikm)
    }
}

/// Computes RFC 5869 `HKDF-Expand(prk, info, out.len())` using SHA-256.
pub fn hkdf_expand(prk: &[u8], info: &[u8], out: &mut [u8]) -> Result<(), CryptoError> {
    if out.len() > 255 * 32 {
        return Err(CryptoError::InvalidLength);
    }
    if out.is_empty() {
        return Ok(());
    }

    let mut prev = [0u8; 32];
    let mut prev_len = 0usize;
    let mut offset = 0usize;
    let mut counter: u8 = 1;

    while offset < out.len() {
        // Compute HMAC-SHA256(prk, prev || info || [counter])
        let mut k_block = [0u8; 64];
        if prk.len() > 64 {
            let hashed = sha256(prk);
            k_block[..32].copy_from_slice(&hashed);
        } else {
            k_block[..prk.len()].copy_from_slice(prk);
        }
        let mut ipad = [0x36u8; 64];
        let mut opad = [0x5cu8; 64];
        for i in 0..64 {
            ipad[i] ^= k_block[i];
            opad[i] ^= k_block[i];
        }

        let mut inner = Sha256Hasher::new();
        inner.update(&ipad);
        inner.update(&prev[..prev_len]);
        inner.update(info);
        inner.update(&[counter]);
        let inner_hash = inner.finalize();

        let mut outer = Sha256Hasher::new();
        outer.update(&opad);
        outer.update(&inner_hash);
        prev = outer.finalize();
        prev_len = 32;

        let take = (out.len() - offset).min(32);
        out[offset..offset + take].copy_from_slice(&prev[..take]);
        offset += take;
        counter = counter.wrapping_add(1);
    }

    zeroize(&mut prev);
    Ok(())
}

/// Computes RFC 8446 Section 7.1 `HKDF-Expand-Label(Secret, Label, Context, Length)`
/// with the mandatory `"tls13 "` prefix and zero heap allocations.
pub fn hkdf_expand_label(
    secret: &[u8; 32],
    label: &[u8],
    context: &[u8],
    out: &mut [u8],
) -> Result<(), CryptoError> {
    const PREFIX: &[u8] = b"tls13 ";
    let full_label_len = PREFIX.len() + label.len();
    if out.len() > u16::MAX as usize || full_label_len > 255 || context.len() > 255 {
        return Err(CryptoError::InvalidLength);
    }

    let mut hkdf_label = [0u8; 2 + 1 + 255 + 1 + 255];
    let mut pos = 0usize;
    let len_bytes = (out.len() as u16).to_be_bytes();
    hkdf_label[pos..pos + 2].copy_from_slice(&len_bytes);
    pos += 2;
    hkdf_label[pos] = full_label_len as u8;
    pos += 1;
    hkdf_label[pos..pos + PREFIX.len()].copy_from_slice(PREFIX);
    pos += PREFIX.len();
    hkdf_label[pos..pos + label.len()].copy_from_slice(label);
    pos += label.len();
    hkdf_label[pos] = context.len() as u8;
    pos += 1;
    hkdf_label[pos..pos + context.len()].copy_from_slice(context);
    pos += context.len();

    hkdf_expand(secret, &hkdf_label[..pos], out)
}

// =============================================================================
// 5. Keyed & KDF BLAKE3 (Official BLAKE3 Specification)
// =============================================================================

const B3_BLOCK_LEN: usize = 64;
const B3_CHUNK_LEN: usize = 1024;

const B3_CHUNK_START: u32 = 1 << 0;
const B3_CHUNK_END: u32 = 1 << 1;
const B3_PARENT: u32 = 1 << 2;
const B3_ROOT: u32 = 1 << 3;
const B3_KEYED_HASH: u32 = 1 << 4;
const B3_DERIVE_KEY_CONTEXT: u32 = 1 << 5;
const B3_DERIVE_KEY_MATERIAL: u32 = 1 << 6;

const B3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const B3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline]
fn b3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn b3_round(state: &mut [u32; 16], m: &[u32; 16]) {
    b3_g(state, 0, 4, 8, 12, m[0], m[1]);
    b3_g(state, 1, 5, 9, 13, m[2], m[3]);
    b3_g(state, 2, 6, 10, 14, m[4], m[5]);
    b3_g(state, 3, 7, 11, 15, m[6], m[7]);
    b3_g(state, 0, 5, 10, 15, m[8], m[9]);
    b3_g(state, 1, 6, 11, 12, m[10], m[11]);
    b3_g(state, 2, 7, 8, 13, m[12], m[13]);
    b3_g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn b3_permute(m: &mut [u32; 16]) {
    let mut out = [0u32; 16];
    for i in 0..16 {
        out[i] = m[B3_MSG_PERM[i]];
    }
    *m = out;
}

fn b3_compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        B3_IV[0],
        B3_IV[1],
        B3_IV[2],
        B3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut block = *block_words;
    for r in 0..7 {
        b3_round(&mut state, &block);
        if r < 6 {
            b3_permute(&mut block);
        }
    }
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

fn b3_first8(words: [u32; 16]) -> [u32; 8] {
    let mut out = [0u32; 8];
    out.copy_from_slice(&words[..8]);
    out
}

fn b3_words_le_16(bytes: &[u8; B3_BLOCK_LEN]) -> [u32; 16] {
    let mut words = [0u32; 16];
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    words
}

fn b3_words_le_8(bytes: &[u8; 32]) -> [u32; 8] {
    let mut words = [0u32; 8];
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    words
}

struct B3Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl B3Output {
    fn chaining_value(&self) -> [u32; 8] {
        b3_first8(b3_compress(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_output_bytes(&self, out: &mut [u8]) {
        for (idx, chunk) in out.chunks_mut(64).enumerate() {
            let words = b3_compress(
                &self.input_cv,
                &self.block_words,
                idx as u64,
                self.block_len,
                self.flags | B3_ROOT,
            );
            for (word, dst) in words.iter().zip(chunk.chunks_mut(4)) {
                let le = word.to_le_bytes();
                dst.copy_from_slice(&le[..dst.len()]);
            }
        }
    }
}

struct B3ChunkState {
    cv: [u32; 8],
    chunk_counter: u64,
    block: [u8; B3_BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl B3ChunkState {
    fn new(key_words: [u32; 8], chunk_counter: u64, flags: u32) -> Self {
        Self {
            cv: key_words,
            chunk_counter,
            block: [0u8; B3_BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    fn len(&self) -> usize {
        B3_BLOCK_LEN * usize::from(self.blocks_compressed) + usize::from(self.block_len)
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            B3_CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if usize::from(self.block_len) == B3_BLOCK_LEN {
                let words = b3_words_le_16(&self.block);
                self.cv = b3_first8(b3_compress(
                    &self.cv,
                    &words,
                    self.chunk_counter,
                    B3_BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; B3_BLOCK_LEN];
                self.block_len = 0;
            }
            let want = B3_BLOCK_LEN - usize::from(self.block_len);
            let take = want.min(input.len());
            let start = usize::from(self.block_len);
            self.block[start..start + take].copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> B3Output {
        B3Output {
            input_cv: self.cv,
            block_words: b3_words_le_16(&self.block),
            counter: self.chunk_counter,
            block_len: u32::from(self.block_len),
            flags: self.flags | self.start_flag() | B3_CHUNK_END,
        }
    }
}

fn b3_parent_output(
    left: &[u32; 8],
    right: &[u32; 8],
    key_words: &[u32; 8],
    flags: u32,
) -> B3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(left);
    block_words[8..].copy_from_slice(right);
    B3Output {
        input_cv: *key_words,
        block_words,
        counter: 0,
        block_len: B3_BLOCK_LEN as u32,
        flags: B3_PARENT | flags,
    }
}

/// Streaming BLAKE3 hasher supporting unkeyed hash, keyed MAC, and KDF modes with XOF output.
pub struct KeyedBlake3Hasher {
    chunk_state: B3ChunkState,
    key_words: [u32; 8],
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
    flags: u32,
}

impl Default for KeyedBlake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyedBlake3Hasher {
    /// Creates an unkeyed BLAKE3 hasher.
    pub fn new() -> Self {
        Self::new_internal(B3_IV, 0)
    }

    /// Creates a keyed BLAKE3 MAC hasher using a 32-byte key.
    pub fn new_keyed(key: &[u8; 32]) -> Self {
        Self::new_internal(b3_words_le_8(key), B3_KEYED_HASH)
    }

    /// Creates a BLAKE3 key derivation hasher bound to `context`.
    pub fn new_derive_key(context: &str) -> Self {
        let mut ctx_hasher = Self::new_internal(B3_IV, B3_DERIVE_KEY_CONTEXT);
        ctx_hasher.update(context.as_bytes());
        let ctx_key = ctx_hasher.finalize();
        Self::new_internal(b3_words_le_8(&ctx_key), B3_DERIVE_KEY_MATERIAL)
    }

    fn new_internal(key_words: [u32; 8], flags: u32) -> Self {
        Self {
            chunk_state: B3ChunkState::new(key_words, 0, flags),
            key_words,
            cv_stack: [[0u32; 8]; 54],
            cv_stack_len: 0,
            flags,
        }
    }

    fn add_chunk_cv(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            self.cv_stack_len -= 1;
            let left = self.cv_stack[usize::from(self.cv_stack_len)];
            new_cv = b3_parent_output(&left, &new_cv, &self.key_words, self.flags).chaining_value();
            total_chunks >>= 1;
        }
        self.cv_stack[usize::from(self.cv_stack_len)] = new_cv;
        self.cv_stack_len += 1;
    }

    /// Feeds bytes into the BLAKE3 state.
    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_state.len() == B3_CHUNK_LEN {
                let cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_cv(cv, total_chunks);
                self.chunk_state = B3ChunkState::new(self.key_words, total_chunks, self.flags);
            }
            let want = B3_CHUNK_LEN - self.chunk_state.len();
            let take = want.min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
    }

    /// Finalizes 32 bytes of BLAKE3 output.
    pub fn finalize(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        self.finalize_xof(&mut out);
        out
    }

    /// Finalizes arbitrary-length BLAKE3 XOF output into `out`.
    pub fn finalize_xof(&self, out: &mut [u8]) {
        let mut output = self.chunk_state.output();
        let mut rem = usize::from(self.cv_stack_len);
        while rem > 0 {
            rem -= 1;
            output = b3_parent_output(
                &self.cv_stack[rem],
                &output.chaining_value(),
                &self.key_words,
                self.flags,
            );
        }
        output.root_output_bytes(out);
    }
}

/// Computes the standard 32-byte BLAKE3 digest of `data`.
pub fn blake3_hash(data: &[u8]) -> [u8; 32] {
    let mut h = KeyedBlake3Hasher::new();
    h.update(data);
    h.finalize()
}

/// Computes a 32-byte keyed BLAKE3 MAC of `data` under `key`.
pub fn blake3_keyed_hash(key: &[u8; 32], data: &[u8]) -> [u8; 32] {
    let mut h = KeyedBlake3Hasher::new_keyed(key);
    h.update(data);
    h.finalize()
}

/// Verifies a keyed BLAKE3 MAC in constant time.
pub fn blake3_keyed_verify(key: &[u8; 32], data: &[u8], expected: &[u8; 32]) -> bool {
    let actual = blake3_keyed_hash(key, data);
    ct_eq(&actual, expected)
}

/// Derives arbitrary-length key material using official BLAKE3 `derive_key` mode.
pub fn blake3_derive_key(context: &str, key_material: &[u8], out: &mut [u8]) {
    let mut h = KeyedBlake3Hasher::new_derive_key(context);
    h.update(key_material);
    h.finalize_xof(out);
}

// =============================================================================
// 6. RFC 8439 ChaCha20, Poly1305, and ChaCha20-Poly1305 AEAD
// =============================================================================

#[inline]
fn chacha_quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

/// Computes a single 64-byte RFC 8439 ChaCha20 keystream block.
pub fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut init = [0u32; 16];
    init[0] = 0x6170_7865;
    init[1] = 0x3320_646e;
    init[2] = 0x7962_2d32;
    init[3] = 0x6b20_6574;
    for i in 0..8 {
        let j = i * 4;
        init[4 + i] = u32::from_le_bytes([key[j], key[j + 1], key[j + 2], key[j + 3]]);
    }
    init[12] = counter;
    for i in 0..3 {
        let j = i * 4;
        init[13 + i] = u32::from_le_bytes([nonce[j], nonce[j + 1], nonce[j + 2], nonce[j + 3]]);
    }

    let mut state = init;
    for _ in 0..10 {
        // Column rounds
        chacha_quarter_round(&mut state, 0, 4, 8, 12);
        chacha_quarter_round(&mut state, 1, 5, 9, 13);
        chacha_quarter_round(&mut state, 2, 6, 10, 14);
        chacha_quarter_round(&mut state, 3, 7, 11, 15);
        // Diagonal rounds
        chacha_quarter_round(&mut state, 0, 5, 10, 15);
        chacha_quarter_round(&mut state, 1, 6, 11, 12);
        chacha_quarter_round(&mut state, 2, 7, 8, 13);
        chacha_quarter_round(&mut state, 3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = state[i].wrapping_add(init[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Applies RFC 8439 ChaCha20 keystream XOR in-place starting at `initial_counter`.
pub fn chacha20_xor(key: &[u8; 32], initial_counter: u32, nonce: &[u8; 12], data: &mut [u8]) {
    let mut counter = initial_counter;
    for chunk in data.chunks_mut(64) {
        let block = chacha20_block(key, counter, nonce);
        for (dst, &ks) in chunk.iter_mut().zip(block.iter()) {
            *dst ^= ks;
        }
        counter = counter.wrapping_add(1);
    }
}

/// Streaming constant-time RFC 8439 Poly1305 authenticator using 26-bit limbs mod $2^{130}-5$.
struct Poly1305 {
    r: [u64; 5],
    s: [u64; 5],
    h: [u64; 5],
    pad: [u8; 16],
    buf: [u8; 16],
    buf_len: usize,
}

impl Poly1305 {
    fn new(key: &[u8; 32]) -> Self {
        let mut r_bytes = [0u8; 16];
        r_bytes.copy_from_slice(&key[..16]);
        // RFC 8439 Section 2.5 clamping
        r_bytes[3] &= 15;
        r_bytes[7] &= 15;
        r_bytes[11] &= 15;
        r_bytes[15] &= 15;
        r_bytes[4] &= 252;
        r_bytes[8] &= 252;
        r_bytes[12] &= 252;

        let t0 = u32::from_le_bytes([r_bytes[0], r_bytes[1], r_bytes[2], r_bytes[3]]);
        let t1 = u32::from_le_bytes([r_bytes[4], r_bytes[5], r_bytes[6], r_bytes[7]]);
        let t2 = u32::from_le_bytes([r_bytes[8], r_bytes[9], r_bytes[10], r_bytes[11]]);
        let t3 = u32::from_le_bytes([r_bytes[12], r_bytes[13], r_bytes[14], r_bytes[15]]);

        let r0 = u64::from(t0 & 0x03ff_ffff);
        let r1 = u64::from(((t0 >> 26) | (t1 << 6)) & 0x03ff_ffff);
        let r2 = u64::from(((t1 >> 20) | (t2 << 12)) & 0x03ff_ffff);
        let r3 = u64::from(((t2 >> 14) | (t3 << 18)) & 0x03ff_ffff);
        let r4 = u64::from(t3 >> 8);

        let mut pad = [0u8; 16];
        pad.copy_from_slice(&key[16..32]);

        Self {
            r: [r0, r1, r2, r3, r4],
            s: [0, r1 * 5, r2 * 5, r3 * 5, r4 * 5],
            h: [0u64; 5],
            pad,
            buf: [0u8; 16],
            buf_len: 0,
        }
    }

    fn process_chunk(&mut self, chunk: &[u8]) {
        let mut block = [0u8; 17];
        block[..chunk.len()].copy_from_slice(chunk);
        block[chunk.len()] = 1;

        let t0 = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
        let t1 = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
        let t2 = u32::from_le_bytes([block[8], block[9], block[10], block[11]]);
        let t3 = u32::from_le_bytes([block[12], block[13], block[14], block[15]]);
        let t4 = u32::from(block[16]);

        let h0 = u128::from(self.h[0] + u64::from(t0 & 0x03ff_ffff));
        let h1 = u128::from(self.h[1] + u64::from(((t0 >> 26) | (t1 << 6)) & 0x03ff_ffff));
        let h2 = u128::from(self.h[2] + u64::from(((t1 >> 20) | (t2 << 12)) & 0x03ff_ffff));
        let h3 = u128::from(self.h[3] + u64::from(((t2 >> 14) | (t3 << 18)) & 0x03ff_ffff));
        let h4 = u128::from(self.h[4] + u64::from((t3 >> 8) | (t4 << 24)));

        let r0 = u128::from(self.r[0]);
        let r1 = u128::from(self.r[1]);
        let r2 = u128::from(self.r[2]);
        let r3 = u128::from(self.r[3]);
        let r4 = u128::from(self.r[4]);
        let s1 = u128::from(self.s[1]);
        let s2 = u128::from(self.s[2]);
        let s3 = u128::from(self.s[3]);
        let s4 = u128::from(self.s[4]);

        let mut d0 = h0 * r0 + h1 * s4 + h2 * s3 + h3 * s2 + h4 * s1;
        let mut d1 = h0 * r1 + h1 * r0 + h2 * s4 + h3 * s3 + h4 * s2;
        let mut d2 = h0 * r2 + h1 * r1 + h2 * r0 + h3 * s4 + h4 * s3;
        let mut d3 = h0 * r3 + h1 * r2 + h2 * r1 + h3 * r0 + h4 * s4;
        let mut d4 = h0 * r4 + h1 * r3 + h2 * r2 + h3 * r1 + h4 * r0;

        let mut c = d0 >> 26;
        d0 &= 0x03ff_ffff;
        d1 += c;
        c = d1 >> 26;
        d1 &= 0x03ff_ffff;
        d2 += c;
        c = d2 >> 26;
        d2 &= 0x03ff_ffff;
        d3 += c;
        c = d3 >> 26;
        d3 &= 0x03ff_ffff;
        d4 += c;
        c = d4 >> 26;
        d4 &= 0x03ff_ffff;
        d0 += c * 5;
        c = d0 >> 26;
        d0 &= 0x03ff_ffff;
        d1 += c;

        self.h = [d0 as u64, d1 as u64, d2 as u64, d3 as u64, d4 as u64];
    }

    fn update(&mut self, mut data: &[u8]) {
        if self.buf_len > 0 {
            let take = (16 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 16 {
                let blk = self.buf;
                self.process_chunk(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 16 {
            self.process_chunk(&data[..16]);
            data = &data[16..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn pad_to_16(&mut self) {
        if self.buf_len > 0 {
            self.buf[self.buf_len..16].fill(0);
            let blk = self.buf;
            self.process_chunk(&blk);
            self.buf_len = 0;
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        if self.buf_len > 0 {
            let mut rem = [0u8; 16];
            rem[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
            let len = self.buf_len;
            self.process_chunk(&rem[..len]);
            self.buf_len = 0;
        }

        // Full carry propagation
        let [mut h0, mut h1, mut h2, mut h3, mut h4] = self.h;
        let mut c = h1 >> 26;
        h1 &= 0x03ff_ffff;
        h2 += c;
        c = h2 >> 26;
        h2 &= 0x03ff_ffff;
        h3 += c;
        c = h3 >> 26;
        h3 &= 0x03ff_ffff;
        h4 += c;
        c = h4 >> 26;
        h4 &= 0x03ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c;

        // Constant-time conditional subtraction of p = 2^130 - 5
        let mut g0 = h0 + 5;
        c = g0 >> 26;
        g0 &= 0x03ff_ffff;
        let mut g1 = h1 + c;
        c = g1 >> 26;
        g1 &= 0x03ff_ffff;
        let mut g2 = h2 + c;
        c = g2 >> 26;
        g2 &= 0x03ff_ffff;
        let mut g3 = h3 + c;
        c = g3 >> 26;
        g3 &= 0x03ff_ffff;
        let g4 = h4 + c;

        let use_g = g4 >> 26; // 1 iff h >= 2^130 - 5, else 0
        h0 = ct_select_u64(use_g, g0, h0);
        h1 = ct_select_u64(use_g, g1, h1);
        h2 = ct_select_u64(use_g, g2, h2);
        h3 = ct_select_u64(use_g, g3, h3);
        h4 = ct_select_u64(use_g, g4 & 0x03ff_ffff, h4);

        let f0 = h0 | (h1 << 26);
        let f1 = (h1 >> 6) | (h2 << 20);
        let f2 = (h2 >> 12) | (h3 << 14);
        let f3 = (h3 >> 18) | (h4 << 8);

        let acc = (u128::from(f0 as u32))
            | (u128::from(f1 as u32) << 32)
            | (u128::from(f2 as u32) << 64)
            | (u128::from(f3 as u32) << 96);
        let s = u128::from_le_bytes(self.pad);
        acc.wrapping_add(s).to_le_bytes()
    }
}

/// Computes an RFC 8439 Poly1305 one-time MAC over `msg` using a 32-byte one-time key.
pub fn poly1305_mac(one_time_key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    let mut p = Poly1305::new(one_time_key);
    p.update(msg);
    p.finalize()
}

fn poly1305_aead_tag(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
    let block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);

    let mut poly = Poly1305::new(&otk);
    poly.update(aad);
    poly.pad_to_16();
    poly.update(ciphertext);
    poly.pad_to_16();
    poly.update(&(aad.len() as u64).to_le_bytes());
    poly.update(&(ciphertext.len() as u64).to_le_bytes());
    let tag = poly.finalize();
    zeroize(&mut otk);
    tag
}

/// Encrypts `plaintext` with RFC 8439 ChaCha20-Poly1305 AEAD, returning `(ciphertext, tag)`.
pub fn chacha20_poly1305_encrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> (Vec<u8>, [u8; 16]) {
    let mut ciphertext = plaintext.to_vec();
    chacha20_xor(key, 1, nonce, &mut ciphertext);
    let tag = poly1305_aead_tag(key, nonce, aad, &ciphertext);
    (ciphertext, tag)
}

/// Decrypts and authenticates RFC 8439 ChaCha20-Poly1305 AEAD ciphertext.
///
/// Always verifies the 16-byte authentication tag in constant time BEFORE returning
/// any plaintext bytes.
pub fn chacha20_poly1305_decrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
) -> Result<Vec<u8>, CryptoError> {
    let expected = poly1305_aead_tag(key, nonce, aad, ciphertext);
    if !ct_eq(&expected, tag) {
        return Err(CryptoError::AuthenticationFailed);
    }
    let mut plaintext = ciphertext.to_vec();
    chacha20_xor(key, 1, nonce, &mut plaintext);
    Ok(plaintext)
}

// =============================================================================
// 7. Curve25519 Prime Field F_{2^255 - 19} & RFC 7748 X25519
// =============================================================================

const MASK51: u64 = (1u64 << 51) - 1;
const TWO_P0: u64 = 2 * ((1u64 << 51) - 19);
const TWO_P1234: u64 = 2 * ((1u64 << 51) - 1);

/// Element of the Curve25519 prime field $\mathbb{F}_{2^{255}-19}$ in 5 x 51-bit limbs.
#[derive(Clone, Copy, Debug)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    const fn from_u64(v: u64) -> Self {
        Self([v & MASK51, v >> 51, 0, 0, 0])
    }

    #[inline]
    fn reduce_weak(mut h: [u64; 5]) -> Self {
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;
        let c1 = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c1;
        let c2 = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c2;
        let c3 = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c3;
        let c4 = h[4] >> 51;
        h[4] &= MASK51;
        h[0] += c4 * 19;
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;
        Self(h)
    }

    fn from_bytes_masked(bytes: &[u8; 32]) -> Self {
        let load64 = |offset: usize| -> u64 {
            u64::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ])
        };
        let l0 = load64(0) & MASK51;
        let l1 = (load64(6) >> 3) & MASK51;
        let l2 = (load64(12) >> 6) & MASK51;
        let l3 = (load64(19) >> 1) & MASK51;
        let l4 = (load64(24) >> 12) & MASK51;
        Self([l0, l1, l2, l3, l4])
    }

    fn to_bytes(self) -> [u8; 32] {
        // Two weak reductions ensure h < 2^255 strictly.
        let mut h = Self::reduce_weak(Self::reduce_weak(self.0).0).0;
        let c1 = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c1;
        let c2 = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c2;
        let c3 = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c3;
        let c4 = h[4] >> 51;
        h[4] &= MASK51;
        h[0] += c4 * 19;
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;

        // q == 1 iff h >= 2^255 - 19, else 0 (constant time).
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;

        h[0] += 19 * q;
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;
        let c1 = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c1;
        let c2 = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c2;
        let c3 = h[3] >> 51;
        h[3] &= MASK51;
        h[4] = (h[4] + c3) & MASK51;

        let mut out = [0u8; 32];
        let w0 = h[0] | (h[1] << 51);
        let w1 = (h[1] >> 13) | (h[2] << 38);
        let w2 = (h[2] >> 26) | (h[3] << 25);
        let w3 = (h[3] >> 39) | (h[4] << 12);
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    #[inline]
    fn add(&self, rhs: &Self) -> Self {
        Self::reduce_weak([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    #[inline]
    fn sub(&self, rhs: &Self) -> Self {
        Self::reduce_weak([
            self.0[0] + TWO_P0 - rhs.0[0],
            self.0[1] + TWO_P1234 - rhs.0[1],
            self.0[2] + TWO_P1234 - rhs.0[2],
            self.0[3] + TWO_P1234 - rhs.0[3],
            self.0[4] + TWO_P1234 - rhs.0[4],
        ])
    }

    #[inline]
    fn neg(&self) -> Self {
        Self::ZERO.sub(self)
    }

    #[inline]
    fn mul(&self, rhs: &Self) -> Self {
        let a = self.0.map(u128::from);
        let b = rhs.0.map(u128::from);
        let b1_19 = b[1] * 19;
        let b2_19 = b[2] * 19;
        let b3_19 = b[3] * 19;
        let b4_19 = b[4] * 19;

        let mut t0 = a[0] * b[0] + a[1] * b4_19 + a[2] * b3_19 + a[3] * b2_19 + a[4] * b1_19;
        let mut t1 = a[0] * b[1] + a[1] * b[0] + a[2] * b4_19 + a[3] * b3_19 + a[4] * b2_19;
        let mut t2 = a[0] * b[2] + a[1] * b[1] + a[2] * b[0] + a[3] * b4_19 + a[4] * b3_19;
        let mut t3 = a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0] + a[4] * b4_19;
        let mut t4 = a[0] * b[4] + a[1] * b[3] + a[2] * b[2] + a[3] * b[1] + a[4] * b[0];

        let mask = u128::from(MASK51);
        let c0 = t0 >> 51;
        t0 &= mask;
        t1 += c0;
        let c1 = t1 >> 51;
        t1 &= mask;
        t2 += c1;
        let c2 = t2 >> 51;
        t2 &= mask;
        t3 += c2;
        let c3 = t3 >> 51;
        t3 &= mask;
        t4 += c3;
        let c4 = t4 >> 51;
        t4 &= mask;
        t0 += c4 * 19;
        let c0 = t0 >> 51;
        t0 &= mask;
        t1 += c0;

        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    #[inline]
    fn mul_small(&self, k: u64) -> Self {
        let ku = u128::from(k);
        let mask = u128::from(MASK51);
        let mut t0 = u128::from(self.0[0]) * ku;
        let mut t1 = u128::from(self.0[1]) * ku;
        let mut t2 = u128::from(self.0[2]) * ku;
        let mut t3 = u128::from(self.0[3]) * ku;
        let mut t4 = u128::from(self.0[4]) * ku;

        let c0 = t0 >> 51;
        t0 &= mask;
        t1 += c0;
        let c1 = t1 >> 51;
        t1 &= mask;
        t2 += c1;
        let c2 = t2 >> 51;
        t2 &= mask;
        t3 += c2;
        let c3 = t3 >> 51;
        t3 &= mask;
        t4 += c3;
        let c4 = t4 >> 51;
        t4 &= mask;
        t0 += c4 * 19;
        let c0 = t0 >> 51;
        t0 &= mask;
        t1 += c0;

        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    #[inline]
    fn square(&self) -> Self {
        self.mul(self)
    }

    fn pow2k(&self, k: usize) -> Self {
        let mut r = *self;
        for _ in 0..k {
            r = r.square();
        }
        r
    }

    /// Computes `self^(2^250 - 1)` and returns `(x250, x11)` where `x11 = self^11`.
    fn pow_2_250_minus_1(&self) -> (Self, Self) {
        let x2 = self.square();
        let x3 = x2.mul(self);
        let x8 = x2.pow2k(2);
        let x11 = x8.mul(&x3);
        let x4 = x3.pow2k(2).mul(&x3); // 2^4 - 1 = 15
        let x5 = x4.square().mul(self); // 2^5 - 1 = 31
        let x10 = x5.pow2k(5).mul(&x5);
        let x20 = x10.pow2k(10).mul(&x10);
        let x40 = x20.pow2k(20).mul(&x20);
        let x50 = x40.pow2k(10).mul(&x10);
        let x100 = x50.pow2k(50).mul(&x50);
        let x200 = x100.pow2k(100).mul(&x100);
        let x250 = x200.pow2k(50).mul(&x50);
        (x250, x11)
    }

    /// Multiplicative inverse in $\mathbb{F}_{2^{255}-19}$ via $a^{p-2} = a^{2^{255}-21}$.
    fn invert(&self) -> Self {
        let (x250, x11) = self.pow_2_250_minus_1();
        x250.pow2k(5).mul(&x11)
    }

    /// Computes $a^{(p-5)/8} = a^{2^{252}-3}$ in $\mathbb{F}_{2^{255}-19}$.
    fn pow22523(&self) -> Self {
        let (x250, _) = self.pow_2_250_minus_1();
        x250.pow2k(2).mul(self)
    }

    #[inline]
    fn ct_swap(a: &mut Self, b: &mut Self, swap: u64) {
        let mask = 0u64.wrapping_sub(std::hint::black_box(swap & 1));
        for i in 0..5 {
            let t = mask & (a.0[i] ^ b.0[i]);
            a.0[i] ^= t;
            b.0[i] ^= t;
        }
    }

    #[inline]
    fn ct_select(choice: u64, a: &Self, b: &Self) -> Self {
        let mask = 0u64.wrapping_sub(std::hint::black_box(choice & 1));
        let mut out = [0u64; 5];
        for i in 0..5 {
            out[i] = (a.0[i] & mask) | (b.0[i] & !mask);
        }
        Self(out)
    }

    fn eq_ct(&self, other: &Self) -> bool {
        ct_eq(&self.to_bytes(), &other.to_bytes())
    }
}

/// Official RFC 7748 X25519 basepoint $u = 9$.
pub const X25519_BASEPOINT: [u8; 32] = [
    9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// Computes RFC 7748 `X25519(scalar, u_coord)` using a constant-time Montgomery ladder.
pub fn x25519(scalar: &[u8; 32], u_coord: &[u8; 32]) -> [u8; 32] {
    let mut k = *scalar;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;

    let x_1 = Fe::from_bytes_masked(u_coord);
    let mut x_2 = Fe::ONE;
    let mut z_2 = Fe::ZERO;
    let mut x_3 = x_1;
    let mut z_3 = Fe::ONE;
    let mut swap: u64 = 0;

    for t in (0..255).rev() {
        let k_t = u64::from((k[t >> 3] >> (t & 7)) & 1);
        swap ^= k_t;
        Fe::ct_swap(&mut x_2, &mut x_3, swap);
        Fe::ct_swap(&mut z_2, &mut z_3, swap);
        swap = k_t;

        let a = x_2.add(&z_2);
        let aa = a.square();
        let b = x_2.sub(&z_2);
        let bb = b.square();
        let e = aa.sub(&bb);
        let c = x_3.add(&z_3);
        let d = x_3.sub(&z_3);
        let da = d.mul(&a);
        let cb = c.mul(&b);
        x_3 = da.add(&cb).square();
        z_3 = x_1.mul(&da.sub(&cb).square());
        x_2 = aa.mul(&bb);
        z_2 = e.mul(&aa.add(&e.mul_small(121_665)));
    }

    Fe::ct_swap(&mut x_2, &mut x_3, swap);
    Fe::ct_swap(&mut z_2, &mut z_3, swap);

    let out = x_2.mul(&z_2.invert()).to_bytes();
    zeroize(&mut k);
    out
}

/// Computes the X25519 public key `X25519(scalar, 9)` from a 32-byte private scalar.
pub fn x25519_basepoint(scalar: &[u8; 32]) -> [u8; 32] {
    x25519(scalar, &X25519_BASEPOINT)
}

/// Computes RFC 7748 `X25519` and rejects the all-zero low-order shared secret per
/// RFC 7748 Section 6.1 and RFC 8446 Section 7.4.2.
pub fn x25519_checked(scalar: &[u8; 32], peer_public: &[u8; 32]) -> Result<[u8; 32], CryptoError> {
    let shared = x25519(scalar, peer_public);
    if ct_eq(&shared, &[0u8; 32]) {
        return Err(CryptoError::LowOrderPoint);
    }
    Ok(shared)
}

// =============================================================================
// 8. RFC 8032 Ed25519 (Twisted Edwards25519 + SHA-512)
// =============================================================================

/// Ed25519 group order $L = 2^{252} + 27742317777372353535851937790883648493$ in 64-bit LE limbs.
const ED_L: [u64; 4] = [
    0x5812_631a_5cf5_d3ed,
    0x14de_f9de_a2f7_9cd6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

/// Extended homogeneous Twisted Edwards25519 point `(X : Y : Z : T)` where
/// $x = X/Z, y = Y/Z, xy = T/Z$.
#[derive(Clone, Copy, Debug)]
struct EdPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

struct EdConstants {
    d: Fe,
    d2: Fe,
    sqrt_m1: Fe,
    basepoint: EdPoint,
}

fn ed_constants() -> &'static EdConstants {
    static CONSTANTS: OnceLock<EdConstants> = OnceLock::new();
    CONSTANTS.get_or_init(|| {
        // d = -121665 / 121666 mod p
        let d = Fe::from_u64(121_665)
            .neg()
            .mul(&Fe::from_u64(121_666).invert());
        let d2 = d.add(&d);
        // sqrt(-1) = 2^((p - 1)/4) = (2^((p - 5)/8))^2 * 2 mod p
        let two = Fe::from_u64(2);
        let sqrt_m1 = two.pow22523().square().mul(&two);

        // Basepoint y = 4 / 5 mod p, positive (even) x coordinate.
        let by = Fe::from_u64(4).mul(&Fe::from_u64(5).invert());
        let by2 = by.square();
        let u = by2.sub(&Fe::ONE);
        let v = d.mul(&by2).add(&Fe::ONE);
        let v3 = v.square().mul(&v);
        let v7 = v3.square().mul(&v);
        let mut bx = u.mul(&v3).mul(&u.mul(&v7).pow22523());
        if !v.mul(&bx.square()).eq_ct(&u) {
            bx = bx.mul(&sqrt_m1);
        }
        if (bx.to_bytes()[0] & 1) != 0 {
            bx = bx.neg();
        }
        let basepoint = EdPoint {
            x: bx,
            y: by,
            z: Fe::ONE,
            t: bx.mul(&by),
        };
        EdConstants {
            d,
            d2,
            sqrt_m1,
            basepoint,
        }
    })
}

impl EdPoint {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    #[inline]
    fn ct_select(choice: u64, a: &Self, b: &Self) -> Self {
        Self {
            x: Fe::ct_select(choice, &a.x, &b.x),
            y: Fe::ct_select(choice, &a.y, &b.y),
            z: Fe::ct_select(choice, &a.z, &b.z),
            t: Fe::ct_select(choice, &a.t, &b.t),
        }
    }

    /// Complete unified point addition for Twisted Edwards25519 (RFC 8032 Section 5.1.4).
    fn add(&self, other: &Self, c: &EdConstants) -> Self {
        let a = self.y.sub(&self.x).mul(&other.y.sub(&other.x));
        let b = self.y.add(&self.x).mul(&other.y.add(&other.x));
        let cc = self.t.mul(&c.d2).mul(&other.t);
        let dd = self.z.add(&self.z).mul(&other.z);
        let e = b.sub(&a);
        let f = dd.sub(&cc);
        let g = dd.add(&cc);
        let h = b.add(&a);
        Self {
            x: e.mul(&f),
            y: g.mul(&h),
            z: f.mul(&g),
            t: e.mul(&h),
        }
    }

    /// Point doubling for Twisted Edwards25519 (RFC 8032 Section 5.1.4).
    fn double(&self) -> Self {
        let a = self.x.square();
        let b = self.y.square();
        let z2 = self.z.square();
        let c = z2.add(&z2);
        let h = a.add(&b);
        let e = h.sub(&self.x.add(&self.y).square());
        let g = a.sub(&b);
        let f = c.add(&g);
        Self {
            x: e.mul(&f),
            y: g.mul(&h),
            z: f.mul(&g),
            t: e.mul(&h),
        }
    }

    /// Constant-time 256-bit scalar multiplication `[scalar] * self`.
    fn scalar_mul(&self, scalar: &[u8; 32], c: &EdConstants) -> Self {
        let mut acc = Self::IDENTITY;
        for bit_idx in (0..256).rev() {
            acc = acc.double();
            let bit = u64::from((scalar[bit_idx >> 3] >> (bit_idx & 7)) & 1);
            let added = acc.add(self, c);
            acc = Self::ct_select(bit, &added, &acc);
        }
        acc
    }

    /// Encodes this point to its canonical 32-byte RFC 8032 compressed representation.
    fn encode(&self) -> [u8; 32] {
        let z_inv = self.z.invert();
        let x = self.x.mul(&z_inv);
        let y = self.y.mul(&z_inv);
        let mut bytes = y.to_bytes();
        bytes[31] |= (x.to_bytes()[0] & 1) << 7;
        bytes
    }

    /// Decodes a canonical 32-byte RFC 8032 compressed point (rejecting non-canonical `y >= p`).
    fn decode(bytes: &[u8; 32], c: &EdConstants) -> Option<Self> {
        let x_sign = bytes[31] >> 7;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7f;

        // Reject non-canonical y >= p = 2^255 - 19.
        let y = Fe::from_bytes_masked(&y_bytes);
        if !ct_eq(&y.to_bytes(), &y_bytes) {
            return None;
        }

        let y2 = y.square();
        let u = y2.sub(&Fe::ONE);
        let v = c.d.mul(&y2).add(&Fe::ONE);
        let v3 = v.square().mul(&v);
        let v7 = v3.square().mul(&v);
        let mut x = u.mul(&v3).mul(&u.mul(&v7).pow22523());

        let vx2 = v.mul(&x.square());
        if !vx2.eq_ct(&u) {
            if vx2.eq_ct(&u.neg()) {
                x = x.mul(&c.sqrt_m1);
            } else {
                return None;
            }
        }

        let x_bytes = x.to_bytes();
        if ct_eq(&x_bytes, &[0u8; 32]) && x_sign == 1 {
            return None;
        }
        if (x_bytes[0] & 1) != x_sign {
            x = x.neg();
        }

        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(&y),
        })
    }
}

/// Constant-time exact modular reduction of a 512-bit little-endian integer modulo $L$.
fn scalar_reduce_64(bytes: &[u8; 64]) -> [u8; 32] {
    let mut rem = [0u64; 5];
    for bit_idx in (0..512).rev() {
        let bit = u64::from((bytes[bit_idx >> 3] >> (bit_idx & 7)) & 1);
        // rem = (rem << 1) | bit
        let mut carry = bit;
        for limb in &mut rem {
            let next_carry = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next_carry;
        }
        // Trial subtract L
        let mut diff = [0u64; 5];
        let mut borrow = 0u64;
        for i in 0..4 {
            let (d1, b1) = rem[i].overflowing_sub(ED_L[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            diff[i] = d2;
            borrow = u64::from(b1) + u64::from(b2);
        }
        let (d4, b4) = rem[4].overflowing_sub(borrow);
        diff[4] = d4;
        let ge = 1u64 ^ u64::from(b4);
        for i in 0..5 {
            rem[i] = ct_select_u64(ge, diff[i], rem[i]);
        }
    }

    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&rem[i].to_le_bytes());
    }
    out
}

/// Constant-time `(a * b + c) mod L` for 256-bit little-endian scalars.
fn scalar_mul_add(a: &[u8; 32], b: &[u8; 32], c: &[u8; 32]) -> [u8; 32] {
    let mut al = [0u64; 4];
    let mut bl = [0u64; 4];
    let mut cl = [0u64; 4];
    for i in 0..4 {
        let j = i * 8;
        al[i] = u64::from_le_bytes([
            a[j],
            a[j + 1],
            a[j + 2],
            a[j + 3],
            a[j + 4],
            a[j + 5],
            a[j + 6],
            a[j + 7],
        ]);
        bl[i] = u64::from_le_bytes([
            b[j],
            b[j + 1],
            b[j + 2],
            b[j + 3],
            b[j + 4],
            b[j + 5],
            b[j + 6],
            b[j + 7],
        ]);
        cl[i] = u64::from_le_bytes([
            c[j],
            c[j + 1],
            c[j + 2],
            c[j + 3],
            c[j + 4],
            c[j + 5],
            c[j + 6],
            c[j + 7],
        ]);
    }

    let mut acc = [0u128; 8];
    for i in 0..4 {
        acc[i] = u128::from(cl[i]);
    }
    for i in 0..4 {
        let mut carry: u128 = 0;
        for j in 0..4 {
            let prod = u128::from(al[i]) * u128::from(bl[j]) + acc[i + j] + carry;
            acc[i + j] = prod & 0xffff_ffff_ffff_ffff;
            carry = prod >> 64;
        }
        acc[i + 4] += carry;
    }

    // Final carry normalize across all 8 limbs.
    let mut wide = [0u8; 64];
    let mut carry: u128 = 0;
    for i in 0..8 {
        let v = acc[i] + carry;
        wide[i * 8..i * 8 + 8].copy_from_slice(&(v as u64).to_le_bytes());
        carry = v >> 64;
    }

    scalar_reduce_64(&wide)
}

/// Checks whether a 32-byte little-endian scalar `s` is strictly canonical (`s < L`).
fn scalar_is_canonical(s: &[u8; 32]) -> bool {
    let mut limbs = [0u64; 4];
    for (limb, chunk) in limbs.iter_mut().zip(s.chunks_exact(8)) {
        *limb = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
    }
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d1, b1) = limbs[i].overflowing_sub(ED_L[i]);
        let (_, b2) = d1.overflowing_sub(borrow);
        borrow = u64::from(b1) + u64::from(b2);
    }
    borrow != 0
}

fn ed25519_expand_seed(seed: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    let h = sha512(seed);
    let mut a = [0u8; 32];
    let mut prefix = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    prefix.copy_from_slice(&h[32..64]);
    a[0] &= 248;
    a[31] &= 63;
    a[31] |= 64;
    (a, prefix)
}

/// Derives the 32-byte RFC 8032 Ed25519 public key from a 32-byte secret seed.
pub fn ed25519_public_key(seed: &[u8; 32]) -> [u8; 32] {
    let c = ed_constants();
    let (mut a, mut prefix) = ed25519_expand_seed(seed);
    let pk = c.basepoint.scalar_mul(&a, c).encode();
    zeroize(&mut a);
    zeroize(&mut prefix);
    pk
}

/// Produces a deterministic 64-byte RFC 8032 Ed25519 signature over `msg` using `seed`.
pub fn ed25519_sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let c = ed_constants();
    let (mut a, mut prefix) = ed25519_expand_seed(seed);
    let pk = c.basepoint.scalar_mul(&a, c).encode();

    let mut h_r = Sha512Hasher::new();
    h_r.update(&prefix);
    h_r.update(msg);
    let mut r = scalar_reduce_64(&h_r.finalize());

    let r_enc = c.basepoint.scalar_mul(&r, c).encode();

    let mut h_k = Sha512Hasher::new();
    h_k.update(&r_enc);
    h_k.update(&pk);
    h_k.update(msg);
    let k = scalar_reduce_64(&h_k.finalize());

    let s = scalar_mul_add(&k, &a, &r);

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_enc);
    sig[32..64].copy_from_slice(&s);

    zeroize(&mut a);
    zeroize(&mut prefix);
    zeroize(&mut r);
    sig
}

/// Verifies an RFC 8032 Ed25519 signature over `msg` under `public_key`.
///
/// Rejects non-canonical `S >= L`, non-canonical point encodings, and invalid equations.
pub fn ed25519_verify(public_key: &[u8; 32], msg: &[u8], signature: &[u8; 64]) -> bool {
    let c = ed_constants();

    let mut r_bytes = [0u8; 32];
    let mut s_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    s_bytes.copy_from_slice(&signature[32..64]);

    if !scalar_is_canonical(&s_bytes) {
        return false;
    }

    let Some(a_point) = EdPoint::decode(public_key, c) else {
        return false;
    };
    let Some(r_point) = EdPoint::decode(&r_bytes, c) else {
        return false;
    };

    let mut h_k = Sha512Hasher::new();
    h_k.update(&r_bytes);
    h_k.update(public_key);
    h_k.update(msg);
    let k = scalar_reduce_64(&h_k.finalize());

    let sb = c.basepoint.scalar_mul(&s_bytes, c);
    let rhs = r_point.add(&a_point.scalar_mul(&k, c), c);

    ct_eq(&sb.encode(), &rhs.encode())
}

/// Convenience Ed25519 keypair holding a 32-byte seed and its derived 32-byte public key.
#[derive(Clone)]
pub struct Ed25519Keypair {
    seed: [u8; 32],
    public_key: [u8; 32],
}

impl Ed25519Keypair {
    /// Generates a fresh Ed25519 keypair from the OS CSPRNG.
    pub fn generate() -> std::io::Result<Self> {
        let seed: [u8; 32] = csprng::random_bytes()?;
        Ok(Self::from_seed(seed))
    }

    /// Constructs an Ed25519 keypair deterministically from a 32-byte seed.
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let public_key = ed25519_public_key(&seed);
        Self { seed, public_key }
    }

    /// Returns the 32-byte Ed25519 public key.
    pub const fn public_key(&self) -> &[u8; 32] {
        &self.public_key
    }

    /// Signs `msg` with RFC 8032 Ed25519.
    pub fn sign(&self, msg: &[u8]) -> [u8; 64] {
        ed25519_sign(&self.seed, msg)
    }

    /// Verifies `signature` over `msg` against this keypair's public key.
    pub fn verify(&self, msg: &[u8], signature: &[u8; 64]) -> bool {
        ed25519_verify(&self.public_key, msg, signature)
    }
}

impl Drop for Ed25519Keypair {
    fn drop(&mut self) {
        zeroize(&mut self.seed);
    }
}

impl fmt::Debug for Ed25519Keypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ed25519Keypair")
            .field("public_key", &self.public_key)
            .field("seed", &"[REDACTED]")
            .finish()
    }
}
