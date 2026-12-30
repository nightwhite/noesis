//! `noesis::sec_std` — Production Security, Cryptography, TLS 1.3/HTTPS,
//! Streaming Compression, Zero-Allocation Formatting, and Linear-Time Regex Stdlib.
//!
//! Built with **zero external Cargo dependencies**:
//! - [`csprng`]: OS-backed `CSPRNG` via Linux `getrandom(2)` syscall with `/dev/urandom` fallback.
//! - [`crypto`]: Zero-`unsafe`, constant-time FIPS 180-4 `SHA-256` & `SHA-512`, `HMAC-SHA256`,
//!   RFC 5869 `HKDF-SHA256`, keyed/KDF `BLAKE3`, RFC 8439 `ChaCha20-Poly1305` AEAD,
//!   RFC 7748 `X25519`, and RFC 8032 `Ed25519` sign/verify.
//! - [`tls13`]: Zero-`unsafe` RFC 8446 TLS 1.3 client & server handshake, encrypted record
//!   framing (`TLS_CHACHA20_POLY1305_SHA256` + `X25519` + `Ed25519`), `KeyUpdate`, alerts,
//!   and live loopback `TlsServer` / `TlsClient` / `HttpsServer` / `HttpsClient` over
//!   [`crate::net_std`].
//! - [`compress`]: Zero-`unsafe` streaming `LZ4` Frame, RFC 1952/1951 `Gzip` (DEFLATE + CRC32),
//!   and RFC 8878-framed `Zstd` (`0xFD2FB528` magic + `XXH64` + Raw/RLE/LZ blocks) codecs.
//! - [`fmt_regex`]: Zero-`unsafe`, zero-allocation UTF-8 formatter [`FixedFmtBuf`] and
//!   guaranteed linear-time $O(n \cdot m)$ Thompson NFA / bounded ASCII DFA [`Regex`] engine.

pub mod compress;
pub mod crypto;
pub mod csprng;
pub mod fmt_regex;
pub mod tls13;

pub use compress::{
    crc32, gzip_compress, gzip_decompress, lz4_compress, lz4_decompress, xxhash32, xxhash64,
    zstd_compress, zstd_decompress, CompressError, Crc32Hasher, GzipDecoder, GzipEncoder,
    Lz4Decoder, Lz4Encoder, Xxh32Hasher, Xxh64Hasher, ZstdDecoder, ZstdEncoder, GZIP_MAGIC,
    LZ4_FRAME_MAGIC, ZSTD_FRAME_MAGIC,
};
pub use crypto::{
    blake3_derive_key, blake3_hash, blake3_keyed_hash, blake3_keyed_verify, chacha20_block,
    chacha20_poly1305_decrypt, chacha20_poly1305_encrypt, chacha20_xor, ct_eq, ct_select_u64,
    ct_select_u8, ed25519_public_key, ed25519_sign, ed25519_verify, hkdf_expand, hkdf_expand_label,
    hkdf_extract, hmac_sha256, hmac_sha256_verify, poly1305_mac, sha256, sha512, x25519,
    x25519_basepoint, x25519_checked, zeroize, CryptoError, Ed25519Keypair, KeyedBlake3Hasher,
    Sha256Hasher, Sha512Hasher, X25519_BASEPOINT,
};
pub use csprng::{fill_bytes, random_bytes, random_u64, Csprng, EntropySource, OsRng};
pub use fmt_regex::{FixedFmtBuf, FmtError, Regex, RegexError, RegexMatch};
pub use tls13::{
    build_server_cert_verify_input, HttpsClient, HttpsServer, HttpsServerHandle, NetTcpTransport,
    TlsCertificate, TlsClient, TlsClientConfig, TlsError, TlsServer, TlsServerIdentity, TlsStream,
    TlsTcpStream, TlsTransport, CONTENT_TYPE_ALERT, CONTENT_TYPE_APPLICATION_DATA,
    CONTENT_TYPE_HANDSHAKE, NAMED_GROUP_X25519, SIGNATURE_SCHEME_ED25519,
    TLS_CHACHA20_POLY1305_SHA256, TLS_VERSION_1_3,
};
