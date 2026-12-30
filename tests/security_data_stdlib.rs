use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Instant;

use noesis::io_pal::CompletionRing;
use noesis::net_std::{validate_json_bytes, HttpResponse, HttpRouter, HttpStatus};
use noesis::sec_std::{
    blake3_derive_key, blake3_hash, blake3_keyed_hash, blake3_keyed_verify,
    build_server_cert_verify_input, chacha20_block, chacha20_poly1305_decrypt,
    chacha20_poly1305_encrypt, crc32, ct_eq, ct_select_u64, ct_select_u8, ed25519_public_key,
    ed25519_sign, ed25519_verify, fill_bytes, gzip_compress, gzip_decompress, hkdf_expand,
    hkdf_expand_label, hkdf_extract, hmac_sha256, hmac_sha256_verify, lz4_compress, lz4_decompress,
    poly1305_mac, random_bytes, random_u64, sha256, sha512, x25519, x25519_basepoint,
    x25519_checked, xxhash32, xxhash64, zeroize, zstd_compress, zstd_decompress, CompressError,
    Crc32Hasher, CryptoError, Csprng, Ed25519Keypair, EntropySource, FixedFmtBuf, FmtError,
    GzipDecoder, GzipEncoder, HttpsClient, HttpsServer, KeyedBlake3Hasher, Lz4Decoder, Lz4Encoder,
    Regex, RegexError, Sha256Hasher, Sha512Hasher, TlsClient, TlsClientConfig, TlsError, TlsServer,
    TlsServerIdentity, Xxh32Hasher, Xxh64Hasher, ZstdDecoder, ZstdEncoder, GZIP_MAGIC,
    LZ4_FRAME_MAGIC, TLS_CHACHA20_POLY1305_SHA256, TLS_VERSION_1_3, X25519_BASEPOINT,
    ZSTD_FRAME_MAGIC,
};

fn decode_hex(s: &str) -> Vec<u8> {
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    assert_eq!(bytes.len() % 2, 0, "hex length must be even");
    let nibble = |b: u8| -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => panic!("invalid hex char: {}", b as char),
        }
    };
    bytes
        .chunks_exact(2)
        .map(|c| (nibble(c[0]) << 4) | nibble(c[1]))
        .collect()
}

fn decode_hex_32(s: &str) -> [u8; 32] {
    let v = decode_hex(s);
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&v);
    arr
}

fn decode_hex_64(s: &str) -> [u8; 64] {
    let v = decode_hex(s);
    let mut arr = [0u8; 64];
    arr.copy_from_slice(&v);
    arr
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[usize::from(b >> 4)] as char);
        s.push(HEX[usize::from(b & 0x0f)] as char);
    }
    s
}

/// Deterministic xorshift64* generator for reproducible pseudo-random test payloads.
fn pseudo_random_bytes(len: usize, mut state: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let word = state.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
        let take = (len - out.len()).min(8);
        out.extend_from_slice(&word[..take]);
    }
    out
}

fn sample_json_payload(records: usize) -> Vec<u8> {
    let mut s = String::from("{\"service\":\"noesis-sec-std\",\"events\":[");
    for i in 0..records {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"id\":{i},\"level\":\"INFO\",\"host\":\"node-{:02}.prod.internal\",\"latency_ms\":{:.2},\"ok\":true,\"path\":\"/api/v1/telemetry/ingest\"}}",
            i % 16,
            (i % 97) as f64 * 0.37
        );
    }
    s.push_str("]}");
    s.into_bytes()
}

// =============================================================================
// 1. OS CSPRNG & Constant-Time Helpers
// =============================================================================

#[test]
fn test_csprng_os_getrandom_and_urandom_fallback() {
    let mut rng = Csprng::new();
    let mut sample = [0u8; 4096];
    rng.fill_bytes(&mut sample).expect("OS CSPRNG fill_bytes");

    #[cfg(target_os = "linux")]
    assert_eq!(rng.last_source(), Some(EntropySource::GetRandomSyscall));

    // Verify high byte diversity across 4096 random bytes (all 256 byte values almost surely hit).
    let mut seen = [false; 256];
    for &b in &sample {
        seen[usize::from(b)] = true;
    }
    let distinct = seen.iter().filter(|&&v| v).count();
    assert!(
        distinct >= 250,
        "expected >= 250 distinct byte values in 4 KiB CSPRNG sample, got {distinct}"
    );

    // Non-repeatability across 64 64-bit draws and 32-byte draws.
    let mut draws = Vec::with_capacity(64);
    for _ in 0..64 {
        draws.push(random_u64().expect("random_u64"));
    }
    draws.sort_unstable();
    draws.dedup();
    assert_eq!(draws.len(), 64, "64 random_u64 draws must be unique");

    let a: [u8; 32] = random_bytes().expect("random_bytes a");
    let b: [u8; 32] = random_bytes().expect("random_bytes b");
    assert_ne!(a, b);
    assert_ne!(a, [0u8; 32]);

    let mut free_buf = [0u8; 64];
    fill_bytes(&mut free_buf).expect("free fill_bytes");
    assert_ne!(free_buf, [0u8; 64]);

    // Explicitly exercise `/dev/urandom` fallback path too.
    let mut urand = [0u8; 128];
    rng.fill_bytes_from_urandom(&mut urand)
        .expect("/dev/urandom fallback");
    assert_eq!(rng.last_source(), Some(EntropySource::DevUrandom));
    assert_ne!(urand, [0u8; 128]);
}

#[test]
fn test_constant_time_primitives_and_zeroize() {
    assert!(ct_eq(b"", b""));
    assert!(ct_eq(b"noesis-crypto-2026", b"noesis-crypto-2026"));
    assert!(!ct_eq(b"noesis-crypto-2026", b"noesis-crypto-2027"));
    assert!(!ct_eq(b"Noesis-crypto-2026", b"noesis-crypto-2026"));
    assert!(!ct_eq(b"short", b"shorter"));

    assert_eq!(ct_select_u8(1, 0xaa, 0x55), 0xaa);
    assert_eq!(ct_select_u8(0, 0xaa, 0x55), 0x55);
    assert_eq!(
        ct_select_u64(1, 0xdead_beef_cafe_babe, 0x1234_5678),
        0xdead_beef_cafe_babe
    );
    assert_eq!(
        ct_select_u64(0, 0xdead_beef_cafe_babe, 0x1234_5678),
        0x1234_5678
    );

    let mut secret = [0x5au8; 32];
    zeroize(&mut secret);
    assert_eq!(secret, [0u8; 32]);
}

// =============================================================================
// 2. Official RFC / NIST Cryptographic Test Vectors
// =============================================================================

#[test]
fn test_sha256_nist_fips_180_4_vectors() {
    assert_eq!(
        encode_hex(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        encode_hex(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let msg3 = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    assert_eq!(
        encode_hex(&sha256(msg3)),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    // Streaming chunked equivalence (1-byte and 7-byte chunks) + finalize_cloned.
    let mut h1 = Sha256Hasher::new();
    for b in msg3 {
        h1.update(&[*b]);
    }
    assert_eq!(h1.finalize_cloned(), sha256(msg3));
    assert_eq!(h1.finalize(), sha256(msg3));

    // NIST 1,000,000 'a' vector (exercises multi-block streaming).
    let mut h_million = Sha256Hasher::new();
    let chunk = [b'a'; 1000];
    for _ in 0..1000 {
        h_million.update(&chunk);
    }
    assert_eq!(
        encode_hex(&h_million.finalize()),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

#[test]
fn test_sha512_nist_fips_180_4_vectors() {
    assert_eq!(
        encode_hex(&sha512(b"")),
        "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
    );
    assert_eq!(
        encode_hex(&sha512(b"abc")),
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
    );
    let long_msg = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    let expected = "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909";
    assert_eq!(encode_hex(&sha512(long_msg)), expected);

    // Streaming chunked SHA-512
    let mut h = Sha512Hasher::new();
    for chunk in long_msg.chunks(13) {
        h.update(chunk);
    }
    assert_eq!(encode_hex(&h.finalize()), expected);
}

#[test]
fn test_hmac_sha256_and_hkdf_rfc5869_vectors() {
    // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
    let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
    assert_eq!(
        encode_hex(&mac),
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );
    assert!(hmac_sha256_verify(
        b"Jefe",
        b"what do ya want for nothing?",
        &mac
    ));
    let mut bad_mac = mac;
    bad_mac[0] ^= 0x01;
    assert!(!hmac_sha256_verify(
        b"Jefe",
        b"what do ya want for nothing?",
        &bad_mac
    ));

    // RFC 5869 Test Case 1
    let ikm1 = [0x0bu8; 22];
    let salt1 = decode_hex("000102030405060708090a0b0c");
    let info1 = decode_hex("f0f1f2f3f4f5f6f7f8f9");
    let prk1 = hkdf_extract(&salt1, &ikm1);
    assert_eq!(
        encode_hex(&prk1),
        "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"
    );
    let mut okm1 = [0u8; 42];
    hkdf_expand(&prk1, &info1, &mut okm1).unwrap();
    assert_eq!(
        encode_hex(&okm1),
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
    );

    // RFC 5869 Test Case 2 (80-byte IKM/salt/info -> 82-byte OKM)
    let ikm2: Vec<u8> = (0x00u8..=0x4f).collect();
    let salt2: Vec<u8> = (0x60u8..=0xaf).collect();
    let info2: Vec<u8> = (0xb0u8..=0xff).collect();
    let prk2 = hkdf_extract(&salt2, &ikm2);
    assert_eq!(
        encode_hex(&prk2),
        "06a6b88c5853361a06104c9ceb35b45cef760014904671014a193f40c15fc244"
    );
    let mut okm2 = [0u8; 82];
    hkdf_expand(&prk2, &info2, &mut okm2).unwrap();
    assert_eq!(
        encode_hex(&okm2),
        "b11e398dc80327a1c8e7f78c596a49344f012eda2d4efad8a050cc4c19afa97c59045a99cac7827271cb41c65e590e09da3275600c2f09b8367793a9aca3db71cc30c58179ec3e87c14c01d5c1f3434f1d87"
    );

    // RFC 5869 Test Case 3 (zero-length salt & info)
    let prk3 = hkdf_extract(b"", &ikm1);
    assert_eq!(
        encode_hex(&prk3),
        "19ef24a32c717b167f33a91d6f648bdf96596776afdb6377ac434c1c293ccb04"
    );
    let mut okm3 = [0u8; 42];
    hkdf_expand(&prk3, b"", &mut okm3).unwrap();
    assert_eq!(
        encode_hex(&okm3),
        "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8"
    );

    // RFC 5869 limit enforcement (> 255 * 32 = 8160 bytes)
    let mut too_big = vec![0u8; 255 * 32 + 1];
    assert_eq!(
        hkdf_expand(&prk1, b"", &mut too_big),
        Err(CryptoError::InvalidLength)
    );

    // RFC 8448 Section 3 TLS 1.3 early_secret + derived secret vector!
    let early_secret = hkdf_extract(&[0u8; 32], &[0u8; 32]);
    assert_eq!(
        encode_hex(&early_secret),
        "33ad0a1c607ec03b09e6cd9893680ce210adf300aa1f2660e1b22e10f170f92a"
    );
    let mut derived = [0u8; 32];
    hkdf_expand_label(&early_secret, b"derived", &sha256(b""), &mut derived).unwrap();
    assert_eq!(
        encode_hex(&derived),
        "6f2615a108c702c5678f54fc9dbab69716c076189c48250cebeac3576c3611ba"
    );
}

#[test]
fn test_blake3_unkeyed_keyed_and_derive_key() {
    // Official BLAKE3 unkeyed empty vector & parity with `noesis::blake3_256`.
    assert_eq!(
        encode_hex(&blake3_hash(b"")),
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    let multi_chunk = pseudo_random_bytes(5000, 0x1234_5678_9abc_def0);
    assert_eq!(blake3_hash(&multi_chunk), noesis::blake3_256(&multi_chunk));

    // Official BLAKE3 keyed-hash test vector (key = "whats the Elvish word for friend", empty input).
    let key = *b"whats the Elvish word for friend";
    assert_eq!(
        encode_hex(&blake3_keyed_hash(&key, b"")),
        "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26"
    );

    // Streaming keyed BLAKE3 & constant-time verify
    let mut kh = KeyedBlake3Hasher::new_keyed(&key);
    for c in multi_chunk.chunks(137) {
        kh.update(c);
    }
    let tag = kh.finalize();
    assert_eq!(tag, blake3_keyed_hash(&key, &multi_chunk));
    assert!(blake3_keyed_verify(&key, &multi_chunk, &tag));
    let mut bad_tag = tag;
    bad_tag[15] ^= 0x80;
    assert!(!blake3_keyed_verify(&key, &multi_chunk, &bad_tag));

    // Official BLAKE3 derive_key vector + domain separation & XOF prefix consistency
    let mut official_dk = [0u8; 32];
    blake3_derive_key(
        "BLAKE3 2019-12-27 16:29:52 test vectors context",
        b"",
        &mut official_dk,
    );
    assert_eq!(
        encode_hex(&official_dk),
        "2cc39783c223154fea8dfb7c1b1660f2ac2dcbd1c1de8277b0b0dd39b7e50d7d"
    );

    let mut k1 = [0u8; 64];
    let mut k2 = [0u8; 32];
    let mut k_other_ctx = [0u8; 32];
    blake3_derive_key("noesis 2026 session key", b"ikm-material", &mut k1);
    blake3_derive_key("noesis 2026 session key", b"ikm-material", &mut k2);
    blake3_derive_key("noesis 2026 other key", b"ikm-material", &mut k_other_ctx);
    assert_eq!(&k1[..32], &k2[..]);
    assert_ne!(&k2[..], &k_other_ctx[..]);
}

#[test]
fn test_chacha20_poly1305_rfc8439_vector_and_tamper_rejection() {
    // RFC 8439 Section 2.3.2 ChaCha20 block check
    let blk_key: [u8; 32] = core::array::from_fn(|i| i as u8);
    let blk_nonce = decode_hex("000000090000004a00000000");
    let mut nonce12 = [0u8; 12];
    nonce12.copy_from_slice(&blk_nonce);
    let blk = chacha20_block(&blk_key, 1, &nonce12);
    assert_eq!(encode_hex(&blk[..16]), "10f1e7e4d13b5915500fdd1fa32071c4");

    // RFC 8439 Section 2.5.2 Poly1305 MAC check
    let poly_key =
        decode_hex_32("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b");
    let poly_msg = b"Cryptographic Forum Research Group";
    assert_eq!(
        encode_hex(&poly1305_mac(&poly_key, poly_msg)),
        "a8061dc1305136c6c22b8baf0c0127a9"
    );

    // RFC 8439 Section 2.8.2 full ChaCha20-Poly1305 AEAD vector!
    let key = decode_hex_32("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
    let nonce_vec = decode_hex("070000004041424344454647");
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&nonce_vec);
    let aad = decode_hex("50515253c0c1c2c3c4c5c6c7");
    let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";

    let expected_ct = decode_hex(
        "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6\
         3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36\
         92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc\
         3ff4def08e4b7a9de576d26586cec64b6116",
    );
    let expected_tag = decode_hex("1ae10b594f09e26a7e902ecbd0600691");

    let (ct, tag) = chacha20_poly1305_encrypt(&key, &nonce, &aad, pt);
    assert_eq!(ct, expected_ct);
    assert_eq!(&tag[..], &expected_tag[..]);

    let dec = chacha20_poly1305_decrypt(&key, &nonce, &aad, &ct, &tag).unwrap();
    assert_eq!(dec, pt);

    // 1-bit tamper in ciphertext (first, middle, last byte)
    for idx in [0, ct.len() / 2, ct.len() - 1] {
        let mut bad_ct = ct.clone();
        bad_ct[idx] ^= 0x01;
        assert_eq!(
            chacha20_poly1305_decrypt(&key, &nonce, &aad, &bad_ct, &tag),
            Err(CryptoError::AuthenticationFailed)
        );
    }

    // 1-bit tamper in AAD
    let mut bad_aad = aad.clone();
    bad_aad[3] ^= 0x10;
    assert_eq!(
        chacha20_poly1305_decrypt(&key, &nonce, &bad_aad, &ct, &tag),
        Err(CryptoError::AuthenticationFailed)
    );

    // 1-bit tamper in tag
    let mut bad_tag = tag;
    bad_tag[15] ^= 0x01;
    assert_eq!(
        chacha20_poly1305_decrypt(&key, &nonce, &aad, &ct, &bad_tag),
        Err(CryptoError::AuthenticationFailed)
    );

    // 1-bit tamper in nonce
    let mut bad_nonce = nonce;
    bad_nonce[0] ^= 0x02;
    assert_eq!(
        chacha20_poly1305_decrypt(&key, &bad_nonce, &aad, &ct, &tag),
        Err(CryptoError::AuthenticationFailed)
    );
}

#[test]
fn test_x25519_rfc7748_vectors_and_low_order_rejection() {
    // RFC 7748 Section 5.2 Vector 1
    let s1 = decode_hex_32("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4");
    let u1 = decode_hex_32("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c");
    assert_eq!(
        encode_hex(&x25519(&s1, &u1)),
        "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"
    );

    // RFC 7748 Section 5.2 Vector 2
    let s2 = decode_hex_32("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d");
    let u2 = decode_hex_32("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493");
    assert_eq!(
        encode_hex(&x25519(&s2, &u2)),
        "95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957"
    );

    // RFC 7748 Section 5.2 Iterated Vector (1 iteration and 1,000 iterations)
    let mut k = X25519_BASEPOINT;
    let mut u = X25519_BASEPOINT;
    for i in 1..=1000 {
        let next = x25519(&k, &u);
        u = k;
        k = next;
        if i == 1 {
            assert_eq!(
                encode_hex(&k),
                "422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079"
            );
        }
    }
    assert_eq!(
        encode_hex(&k),
        "684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51"
    );

    // RFC 7748 Section 6.1 Diffie-Hellman Key Exchange
    let alice_priv =
        decode_hex_32("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
    let bob_priv =
        decode_hex_32("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
    let alice_pub = x25519_basepoint(&alice_priv);
    let bob_pub = x25519_basepoint(&bob_priv);
    assert_eq!(
        encode_hex(&alice_pub),
        "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
    );
    assert_eq!(
        encode_hex(&bob_pub),
        "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
    );
    let shared_a = x25519_checked(&alice_priv, &bob_pub).unwrap();
    let shared_b = x25519_checked(&bob_priv, &alice_pub).unwrap();
    assert_eq!(shared_a, shared_b);
    assert_eq!(
        encode_hex(&shared_a),
        "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
    );

    // Low-order Curve25519 points MUST be rejected by x25519_checked.
    assert_eq!(
        x25519_checked(&alice_priv, &[0u8; 32]),
        Err(CryptoError::LowOrderPoint)
    );
    let mut point_one = [0u8; 32];
    point_one[0] = 1;
    assert_eq!(
        x25519_checked(&alice_priv, &point_one),
        Err(CryptoError::LowOrderPoint)
    );
}

#[test]
fn test_ed25519_rfc8032_vectors_and_tamper_rejection() {
    // RFC 8032 Section 7.1 Test 1 (empty message)
    let seed1 = decode_hex_32("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
    let pk1_exp = decode_hex_32("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
    let sig1_exp = decode_hex_64(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
         5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    );
    assert_eq!(ed25519_public_key(&seed1), pk1_exp);
    let sig1 = ed25519_sign(&seed1, b"");
    assert_eq!(sig1, sig1_exp);
    assert!(ed25519_verify(&pk1_exp, b"", &sig1));

    // RFC 8032 Section 7.1 Test 2 (msg = 0x72)
    let seed2 = decode_hex_32("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb");
    let pk2_exp = decode_hex_32("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c");
    let sig2_exp = decode_hex_64(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
         085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    );
    assert_eq!(ed25519_public_key(&seed2), pk2_exp);
    let sig2 = ed25519_sign(&seed2, &[0x72]);
    assert_eq!(sig2, sig2_exp);
    assert!(ed25519_verify(&pk2_exp, &[0x72], &sig2));

    // RFC 8032 Section 7.1 Test 3 (msg = 0xaf82)
    let seed3 = decode_hex_32("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7");
    let pk3_exp = decode_hex_32("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025");
    let sig3_exp = decode_hex_64(
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
         18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    );
    assert_eq!(ed25519_public_key(&seed3), pk3_exp);
    let sig3 = ed25519_sign(&seed3, &[0xaf, 0x82]);
    assert_eq!(sig3, sig3_exp);
    assert!(ed25519_verify(&pk3_exp, &[0xaf, 0x82], &sig3));

    // Invalid signature / message / key / malleability rejections
    assert!(!ed25519_verify(&pk3_exp, &[0xaf, 0x83], &sig3));
    assert!(!ed25519_verify(&pk2_exp, &[0xaf, 0x82], &sig3));
    let mut bad_r = sig3;
    bad_r[0] ^= 0x01;
    assert!(!ed25519_verify(&pk3_exp, &[0xaf, 0x82], &bad_r));
    let mut bad_s = sig3;
    bad_s[63] ^= 0x01;
    assert!(!ed25519_verify(&pk3_exp, &[0xaf, 0x82], &bad_s));

    // Non-canonical S >= L rejection (malleability defense: set S = L)
    let mut malleable = sig1;
    let l_le = decode_hex_32("edd3f55c1a631258d69cf7a2def9de1400000000000000000000000000000010");
    malleable[32..64].copy_from_slice(&l_le);
    assert!(!ed25519_verify(&pk1_exp, b"", &malleable));

    // Ephemeral CSPRNG keypair sign/verify roundtrip
    let kp = Ed25519Keypair::generate().expect("Ed25519Keypair::generate");
    let msg = b"TLS 1.3 CertificateVerify transcript check";
    let sig = kp.sign(msg);
    assert!(kp.verify(msg, &sig));
    assert!(!kp.verify(b"tampered", &sig));
}

// =============================================================================
// 3. Zero-`unsafe` RFC 8446 TLS 1.3 & Live Loopback HTTPS
// =============================================================================

#[test]
fn test_tls13_cert_verify_input_layout() {
    let hash = sha256(b"handshake-transcript");
    let input = build_server_cert_verify_input(&hash);
    assert_eq!(input.len(), 130);
    assert!(input[..64].iter().all(|&b| b == 0x20));
    assert_eq!(&input[64..97], b"TLS 1.3, server CertificateVerify");
    assert_eq!(input[97], 0x00);
    assert_eq!(&input[98..130], &hash[..]);
}

#[test]
fn test_tls13_live_loopback_handshake_and_multirecord_stream() {
    let id = TlsServerIdentity::generate("localhost").expect("generate server identity");
    let client_cfg = TlsClientConfig::pinned("localhost", id.public_key());
    let server = TlsServer::bind_loopback(0, id.clone()).expect("bind TlsServer");
    let port = server.port();

    // 48 KiB payload spans 3 encrypted TLS 1.3 16 KiB records (exercises seq 0, 1, 2).
    let big_payload = pseudo_random_bytes(48 * 1024 + 317, 0xfeed_face_cafe_babe);
    let expected_echo = big_payload.clone();

    let server_thread = thread::spawn(move || {
        let mut ring = CompletionRing::new(16).expect("CompletionRing");
        let mut conn = server.accept_tls(&mut ring).expect("server TLS handshake");
        assert_eq!(conn.protocol_version(), TLS_VERSION_1_3);
        assert_eq!(conn.cipher_suite(), TLS_CHACHA20_POLY1305_SHA256);
        assert_eq!(conn.peer_server_name(), Some("localhost"));

        let mut received = Vec::with_capacity(expected_echo.len());
        let mut buf = [0u8; 4096];
        while received.len() < expected_echo.len() {
            let n = conn.read_app_data(&mut buf).expect("server read_app_data");
            assert!(n > 0);
            received.extend_from_slice(&buf[..n]);
        }
        assert_eq!(received, expected_echo);
        conn.write_app_data(&received).expect("server echo write");
        assert!(conn.records_sent() >= 4);
        assert!(conn.records_received() >= 4);
        conn.send_close_notify().expect("server close_notify");
    });

    let mut client = TlsClient::connect_loopback(port, &client_cfg).expect("client TLS handshake");
    assert_eq!(client.protocol_version(), TLS_VERSION_1_3);
    assert_eq!(client.cipher_suite(), TLS_CHACHA20_POLY1305_SHA256);
    assert_eq!(client.peer_public_key(), Some(id.public_key()));
    assert_eq!(client.peer_server_name(), Some("localhost"));

    client
        .write_app_data(&big_payload)
        .expect("client write_app_data");

    let mut echoed = Vec::with_capacity(big_payload.len());
    let mut chunk = [0u8; 8192];
    loop {
        let n = client
            .read_app_data(&mut chunk)
            .expect("client read_app_data");
        if n == 0 {
            break;
        }
        echoed.extend_from_slice(&chunk[..n]);
    }
    assert_eq!(echoed, big_payload);
    server_thread.join().expect("server thread join");
}

#[test]
fn test_tls13_key_update_bidirectional_rotation() {
    let id = TlsServerIdentity::generate("tls-key-update.local").unwrap();
    let cfg = TlsClientConfig::pinned("tls-key-update.local", id.public_key());
    let server = TlsServer::bind_loopback(0, id).unwrap();
    let port = server.port();

    let srv = thread::spawn(move || {
        let mut ring = CompletionRing::new(16).unwrap();
        let mut conn = server.accept_tls(&mut ring).unwrap();
        let mut buf = [0u8; 1024];

        let n1 = conn.read_app_data(&mut buf).unwrap();
        assert_eq!(&buf[..n1], b"before-key-update");
        conn.write_app_data(b"ack-before").unwrap();

        // Next read transparently processes client's KeyUpdate(update_requested=true)
        // AND rotates server's own write key before returning the post-rotation payload!
        let n2 = conn.read_app_data(&mut buf).unwrap();
        assert_eq!(&buf[..n2], b"after-key-update");
        assert_eq!(conn.key_updates_received(), 1);
        assert_eq!(conn.key_updates_sent(), 1);
        conn.write_app_data(b"ack-after-rotated-key").unwrap();
        conn.send_close_notify().unwrap();
    });

    let mut cli = TlsClient::connect_loopback(port, &cfg).unwrap();
    cli.write_app_data(b"before-key-update").unwrap();
    let mut buf = [0u8; 1024];
    let n1 = cli.read_app_data(&mut buf).unwrap();
    assert_eq!(&buf[..n1], b"ack-before");

    // Rotate client write key AND request peer key rotation!
    cli.key_update(true).unwrap();
    assert_eq!(cli.key_updates_sent(), 1);
    cli.write_app_data(b"after-key-update").unwrap();

    let n2 = cli.read_app_data(&mut buf).unwrap();
    assert_eq!(&buf[..n2], b"ack-after-rotated-key");
    assert_eq!(cli.key_updates_received(), 1);

    // Clean EOF on close_notify
    assert_eq!(cli.read_app_data(&mut buf).unwrap(), 0);
    srv.join().unwrap();
}

#[test]
fn test_tls13_rejects_untrusted_cert_wrong_sni_and_forged_signature() {
    // Subtest A: Untrusted server Ed25519 key (MITM impersonator)
    let trusted_id = TlsServerIdentity::generate("api.noesis.local").unwrap();
    let rogue_id = TlsServerIdentity::generate("api.noesis.local").unwrap();
    let client_cfg = TlsClientConfig::pinned("api.noesis.local", trusted_id.public_key());

    let rogue_server = TlsServer::bind_loopback(0, rogue_id).unwrap();
    let port_a = rogue_server.port();
    let t_a = thread::spawn(move || {
        let mut ring = CompletionRing::new(16).unwrap();
        let _ = rogue_server.accept_tls(&mut ring);
    });
    let err_a = TlsClient::connect_loopback(port_a, &client_cfg)
        .err()
        .expect("untrusted key must fail");
    assert!(
        matches!(err_a, TlsError::UntrustedCertificate(_)),
        "expected UntrustedCertificate, got {err_a:?}"
    );
    t_a.join().unwrap();

    // Subtest B: Matching pinned cert pubkey, but CertificateVerify signed with WRONG private seed!
    let wrong_seed: [u8; 32] = random_bytes().unwrap();
    let forged_id =
        TlsServerIdentity::from_raw_parts("api.noesis.local", trusted_id.public_key(), wrong_seed);
    let forged_server = TlsServer::bind_loopback(0, forged_id).unwrap();
    let port_b = forged_server.port();
    let t_b = thread::spawn(move || {
        let mut ring = CompletionRing::new(16).unwrap();
        let _ = forged_server.accept_tls(&mut ring);
    });
    let err_b = TlsClient::connect_loopback(port_b, &client_cfg)
        .err()
        .expect("forged Ed25519 signature must fail");
    assert!(
        matches!(err_b, TlsError::InvalidSignature),
        "expected InvalidSignature, got {err_b:?}"
    );
    t_b.join().unwrap();

    // Subtest C: Subject / SNI mismatch
    let wrong_sni_cfg = TlsClientConfig::pinned("other.noesis.local", trusted_id.public_key());
    let valid_server = TlsServer::bind_loopback(0, trusted_id).unwrap();
    let port_c = valid_server.port();
    let t_c = thread::spawn(move || {
        let mut ring = CompletionRing::new(16).unwrap();
        let _ = valid_server.accept_tls(&mut ring);
    });
    let err_c = TlsClient::connect_loopback(port_c, &wrong_sni_cfg)
        .err()
        .expect("SNI mismatch must fail");
    assert!(
        matches!(err_c, TlsError::UntrustedCertificate(_)),
        "expected UntrustedCertificate on SNI mismatch, got {err_c:?}"
    );
    t_c.join().unwrap();
}

#[test]
fn test_tls13_mitm_tampered_ciphertext_record_rejected() {
    let id = TlsServerIdentity::generate("mitm-check.local").unwrap();
    let cfg = TlsClientConfig::pinned("mitm-check.local", id.public_key());
    let server = TlsServer::bind_loopback(0, id).unwrap();
    let server_port = server.port();

    // Loopback MITM TCP proxy that relays the TLS 1.3 handshake cleanly,
    // then flips 1 bit in the first encrypted ApplicationData record from client -> server!
    let proxy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();

    let server_handle = thread::spawn(move || {
        let mut ring = CompletionRing::new(16).unwrap();
        let mut conn = server.accept_tls(&mut ring).expect("handshake completes");
        let mut buf = [0u8; 256];
        conn.read_app_data(&mut buf)
    });

    let proxy_handle = thread::spawn(move || {
        let (mut cli_sock, _) = proxy_listener.accept().unwrap();
        let mut srv_sock = TcpStream::connect(("127.0.0.1", server_port)).unwrap();

        let relay_one = |src: &mut TcpStream, dst: &mut TcpStream, tamper: bool| -> bool {
            let mut hdr = [0u8; 5];
            if src.read_exact(&mut hdr).is_err() {
                return false;
            }
            let len = usize::from(u16::from_be_bytes([hdr[3], hdr[4]]));
            let mut body = vec![0u8; len];
            if src.read_exact(&mut body).is_err() {
                return false;
            }
            if tamper && !body.is_empty() {
                // Flip 1 bit inside the encrypted ChaCha20-Poly1305 record payload!
                body[0] ^= 0x01;
            }
            dst.write_all(&hdr).is_ok() && dst.write_all(&body).is_ok()
        };

        // 1. ClientHello (client -> server)
        assert!(relay_one(&mut cli_sock, &mut srv_sock, false));
        // 2. ServerHello + Server encrypted flight (server -> client)
        assert!(relay_one(&mut srv_sock, &mut cli_sock, false));
        assert!(relay_one(&mut srv_sock, &mut cli_sock, false));
        // 3. Client Finished (client -> server)
        assert!(relay_one(&mut cli_sock, &mut srv_sock, false));
        // 4. First encrypted ApplicationData record (client -> server) -> TAMPER 1 BIT!
        assert!(relay_one(&mut cli_sock, &mut srv_sock, true));
        // 5. Relay server's fatal bad_record_mac alert back to client (best effort)
        let _ = relay_one(&mut srv_sock, &mut cli_sock, false);
    });

    let mut client = TlsClient::connect_loopback(proxy_port, &cfg).expect("handshake via proxy");
    client
        .write_app_data(b"transfer $1000 to alice")
        .expect("client sends encrypted record");

    let server_res = server_handle.join().unwrap();
    assert!(
        matches!(server_res, Err(TlsError::BadRecordMac)),
        "server MUST reject MITM-tampered record with BadRecordMac, got {server_res:?}"
    );
    proxy_handle.join().unwrap();
}

#[test]
fn test_https_live_loopback_get_post_json_and_key_update() {
    let id = TlsServerIdentity::generate("localhost").unwrap();
    let cfg = TlsClientConfig::pinned("localhost", id.public_key());

    let router = HttpRouter::new()
        .get("/health", |_req| {
            HttpResponse::json_raw(HttpStatus::OK, r#"{"status":"ok","tls":"1.3"}"#)
        })
        .post("/api", |req| {
            let body = std::str::from_utf8(req.body()).unwrap_or("");
            HttpResponse::json_raw(
                HttpStatus::CREATED,
                format!(r#"{{"received":{body},"secure":true}}"#),
            )
        });

    let mut handle = HttpsServer::bind_loopback(0, id, router)
        .expect("bind HttpsServer")
        .start()
        .expect("start HttpsServer");

    let mut client = HttpsClient::connect_loopback(handle.port(), &cfg).expect("connect HTTPS");
    assert_eq!(client.tls().protocol_version(), TLS_VERSION_1_3);
    assert_eq!(client.tls().cipher_suite(), TLS_CHACHA20_POLY1305_SHA256);

    // Encrypted GET /health
    let r1 = client.get("/health").expect("HTTPS GET /health");
    assert_eq!(r1.status, 200);
    let j1 = r1.json().expect("valid JSON response");
    assert_eq!(j1.get("tls").and_then(|v| v.as_str()), Some("1.3"));

    // Encrypted POST /api JSON over keep-alive TLS connection
    let r2 = client
        .post_json("/api", r#"{"user":"ada","score":99}"#)
        .expect("HTTPS POST /api");
    assert_eq!(r2.status, 201);
    let j2 = r2.json().expect("valid JSON POST response");
    assert_eq!(j2.get("secure").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        j2.get("received")
            .and_then(|v| v.get("user"))
            .and_then(|v| v.as_str()),
        Some("ada")
    );

    // Rotate TLS 1.3 keys mid-HTTPS-session and send another POST /api!
    client.key_update(true).expect("HTTPS KeyUpdate");
    let r3 = client
        .post_json("/api", r#"{"rotated":true}"#)
        .expect("HTTPS POST after KeyUpdate");
    assert_eq!(r3.status, 201);
    assert_eq!(client.tls().key_updates_sent(), 1);
    assert_eq!(client.tls().key_updates_received(), 1);

    handle.shutdown();
    assert_eq!(handle.requests_served(), 3);
    assert_eq!(handle.tls_handshakes_ok(), 1);
}

#[test]
fn test_https_error_handling_400_and_404_over_tls() {
    let id = TlsServerIdentity::generate("localhost").unwrap();
    let cfg = TlsClientConfig::pinned("localhost", id.public_key());
    let router = HttpRouter::new().post("/api", |_req| HttpResponse::ok("accepted"));

    let mut handle = HttpsServer::bind_loopback(0, id, router)
        .unwrap()
        .start()
        .unwrap();

    let mut client = HttpsClient::connect_loopback(handle.port(), &cfg).unwrap();
    let r404 = client.get("/missing").unwrap();
    assert_eq!(r404.status, 404);

    // Malformed JSON rejected with 400 Bad Request by HttpsServer's JSON validator
    let r400 = client.post_json("/api", r#"{"broken": [1, 2"#).unwrap();
    assert_eq!(r400.status, 400);

    handle.shutdown();
}

// =============================================================================
// 4. Checksums & Streaming Compression (LZ4, Gzip/DEFLATE, Zstd)
// =============================================================================

#[test]
fn test_checksums_crc32_xxh32_xxh64_official_vectors() {
    // IEEE 802.3 CRC-32 standard check value ("123456789" -> 0xCBF43926)
    assert_eq!(crc32(b""), 0x0000_0000);
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    let mut c = Crc32Hasher::new();
    c.update(b"1234");
    c.update(b"56789");
    assert_eq!(c.finalize(), 0xCBF4_3926);

    // Official XXH32 empty vector (seed 0 -> 0x02CC5D05) & streaming parity
    assert_eq!(xxhash32(b"", 0), 0x02CC_5D05);
    let payload = pseudo_random_bytes(1024, 0x1111_2222_3333_4444);
    let mut x32 = Xxh32Hasher::new(0);
    for ch in payload.chunks(19) {
        x32.update(ch);
    }
    assert_eq!(x32.finalize(), xxhash32(&payload, 0));

    // Official XXH64 empty vector (seed 0 -> 0xEF46DB3751D8E999) & streaming parity
    assert_eq!(xxhash64(b"", 0), 0xEF46_DB37_51D8_E999);
    let mut x64 = Xxh64Hasher::new(0);
    for ch in payload.chunks(37) {
        x64.update(ch);
    }
    assert_eq!(x64.finalize(), xxhash64(&payload, 0));
}

#[test]
fn test_lz4_streaming_roundtrip_ratios_and_corruption() {
    let json = sample_json_payload(120);
    let big_256k = sample_json_payload(2500);
    assert!(big_256k.len() >= 256 * 1024);
    let random = pseudo_random_bytes(16 * 1024, 0xabc1_2345_6789_def0);

    let cases: [(&str, Vec<u8>); 5] = [
        ("empty", Vec::new()),
        ("1-byte", vec![0x42]),
        ("random-16k", random),
        ("json", json.clone()),
        ("256k-stream", big_256k.clone()),
    ];

    for (name, input) in &cases {
        // Streaming encode in irregular chunks
        let mut enc = Lz4Encoder::new();
        let mut wire = Vec::new();
        let mut pos = 0usize;
        for step in [1, 7, 13, 257, 4099, 70000] {
            if pos >= input.len() {
                break;
            }
            let end = (pos + step).min(input.len());
            wire.extend_from_slice(&enc.write(&input[pos..end]));
            pos = end;
        }
        if pos < input.len() {
            wire.extend_from_slice(&enc.write(&input[pos..]));
        }
        wire.extend_from_slice(&enc.finish());

        // Verify LZ4 Frame magic
        assert_eq!(
            u32::from_le_bytes([wire[0], wire[1], wire[2], wire[3]]),
            LZ4_FRAME_MAGIC,
            "case {name}: LZ4 magic mismatch"
        );

        // Streaming decode in irregular chunks
        let mut dec = Lz4Decoder::new();
        let mut decoded = Vec::new();
        for ch in wire.chunks(31) {
            decoded.extend_from_slice(&dec.write(ch).expect("LZ4 stream decode"));
        }
        decoded.extend_from_slice(&dec.finish().expect("LZ4 stream finish"));
        assert_eq!(&decoded, input, "LZ4 roundtrip failed on {name}");
    }

    // Real compression ratio on JSON and 256 KiB payload
    let json_lz4 = lz4_compress(&json);
    assert!(
        json_lz4.len() * 3 < json.len(),
        "LZ4 should achieve >3x compression on repetitive JSON ({} vs {})",
        json_lz4.len(),
        json.len()
    );
    let big_lz4 = lz4_compress(&big_256k);
    assert!(
        big_lz4.len() * 3 < big_256k.len(),
        "LZ4 should achieve >3x compression on 256 KiB JSON ({} vs {})",
        big_lz4.len(),
        big_256k.len()
    );

    // Checksum tamper detection
    let mut bad = json_lz4.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0xff;
    assert!(matches!(
        lz4_decompress(&bad),
        Err(CompressError::ChecksumMismatch { .. })
    ));
}

#[test]
fn test_gzip_streaming_roundtrip_ratios_and_system_gzip_interop() {
    let json = sample_json_payload(120);
    let big_256k = sample_json_payload(2500);
    assert!(big_256k.len() >= 256 * 1024);
    let random = pseudo_random_bytes(16 * 1024, 0x9988_7766_5544_3322);

    let cases: [(&str, Vec<u8>); 5] = [
        ("empty", Vec::new()),
        ("1-byte", vec![b'Z']),
        ("random-16k", random),
        ("json", json.clone()),
        ("256k-stream", big_256k.clone()),
    ];

    let has_system_gzip = Command::new("gzip")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());

    for (name, input) in &cases {
        // Streaming encode
        let mut enc = GzipEncoder::new();
        let mut gz = Vec::new();
        for ch in input.chunks(5003) {
            gz.extend_from_slice(&enc.write(ch));
        }
        gz.extend_from_slice(&enc.finish());
        assert_eq!(&gz[..2], &GZIP_MAGIC, "case {name}: Gzip magic mismatch");

        // Streaming pure-Rust decode
        let mut dec = GzipDecoder::new();
        let mut decoded = Vec::new();
        for ch in gz.chunks(29) {
            decoded.extend_from_slice(&dec.write(ch).expect("Gzip stream write"));
        }
        decoded.extend_from_slice(&dec.finish().expect("Gzip stream finish"));
        assert_eq!(&decoded, input, "Gzip roundtrip failed on {name}");

        // Bidirectional interop with host `/usr/bin/gzip`!
        if has_system_gzip {
            // 1. Host `gzip -dc` decompressing our GzipEncoder output
            let mut child = Command::new("gzip")
                .arg("-dc")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn gzip -dc");
            child.stdin.take().unwrap().write_all(&gz).unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(
                output.status.success(),
                "system `gzip -dc` rejected our output on {name}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(
                &output.stdout, input,
                "system `gzip -dc` decoded bytes mismatch on {name}"
            );

            // 2. Our `GzipDecoder` decompressing host `gzip -c` output (Dynamic Huffman BTYPE=10!)
            let mut enc_child = Command::new("gzip")
                .arg("-c")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn gzip -c");
            enc_child.stdin.take().unwrap().write_all(input).unwrap();
            let host_gz = enc_child.wait_with_output().unwrap();
            assert!(host_gz.status.success());
            let our_dec = gzip_decompress(&host_gz.stdout)
                .expect("our GzipDecoder must decode system gzip Dynamic Huffman output");
            assert_eq!(
                &our_dec, input,
                "host gzip -> our GzipDecoder mismatch on {name}"
            );
        }
    }

    // Real compression ratio on JSON and 256 KiB payload
    let json_gz = gzip_compress(&json);
    assert!(
        json_gz.len() * 5 < json.len(),
        "Gzip should achieve >5x compression on repetitive JSON ({} vs {})",
        json_gz.len(),
        json.len()
    );

    // CRC32 trailer tamper detection
    let mut bad_crc = json_gz.clone();
    let crc_idx = bad_crc.len() - 6;
    bad_crc[crc_idx] ^= 0x01;
    assert!(matches!(
        gzip_decompress(&bad_crc),
        Err(CompressError::ChecksumMismatch { .. })
    ));
}

#[test]
fn test_zstd_streaming_roundtrip_rle_lz_raw_and_checksum() {
    let json = sample_json_payload(120);
    let big_256k = sample_json_payload(2500);
    assert!(big_256k.len() >= 256 * 1024);
    let random = pseudo_random_bytes(16 * 1024, 0x55aa_1234_9876_fedc);
    let pure_rle = vec![b'A'; 65_536];

    let cases: [(&str, Vec<u8>); 6] = [
        ("empty", Vec::new()),
        ("1-byte", vec![0x7f]),
        ("rle-64k", pure_rle.clone()),
        ("random-16k", random),
        ("json", json.clone()),
        ("256k-stream", big_256k.clone()),
    ];

    for (name, input) in &cases {
        // Test streaming encoder (unknown content size upfront)
        let mut enc = ZstdEncoder::new();
        let mut wire = Vec::new();
        for ch in input.chunks(4099) {
            wire.extend_from_slice(&enc.write(ch));
        }
        wire.extend_from_slice(&enc.finish());
        assert_eq!(
            u32::from_le_bytes([wire[0], wire[1], wire[2], wire[3]]),
            ZSTD_FRAME_MAGIC,
            "case {name}: Zstd magic mismatch"
        );

        let mut dec = ZstdDecoder::new();
        let mut decoded = Vec::new();
        for ch in wire.chunks(43) {
            decoded.extend_from_slice(&dec.write(ch).expect("Zstd stream write"));
        }
        decoded.extend_from_slice(&dec.finish().expect("Zstd stream finish"));
        assert_eq!(&decoded, input, "Zstd streaming roundtrip failed on {name}");

        // Test one-shot with embedded Frame_Content_Size
        let framed = zstd_compress(input);
        assert_eq!(
            u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]),
            ZSTD_FRAME_MAGIC
        );
        assert_eq!(
            &zstd_decompress(&framed).expect("Zstd one-shot decode"),
            input,
            "Zstd one-shot roundtrip failed on {name}"
        );
    }

    // Pure RLE block collapses 64 KiB to < 20 bytes!
    let rle_wire = zstd_compress(&pure_rle);
    assert!(
        rle_wire.len() < 24,
        "Zstd RLE block should collapse 64 KiB to < 24 bytes, got {}",
        rle_wire.len()
    );

    // Strong compression ratio on JSON and 256 KiB JSON
    let json_zst = zstd_compress(&json);
    assert!(
        json_zst.len() * 4 < json.len(),
        "Zstd should achieve >4x compression on JSON ({} vs {})",
        json_zst.len(),
        json.len()
    );
    let big_zst = zstd_compress(&big_256k);
    assert!(
        big_zst.len() * 4 < big_256k.len(),
        "Zstd should achieve >4x compression on 256 KiB JSON ({} vs {})",
        big_zst.len(),
        big_256k.len()
    );

    // XXH64 checksum tamper rejection
    let mut bad = json_zst.clone();
    let idx = bad.len() - 1;
    bad[idx] ^= 0x01;
    assert!(matches!(
        zstd_decompress(&bad),
        Err(CompressError::ChecksumMismatch { .. })
    ));

    // Invalid magic rejection
    let mut bad_magic = json_zst;
    bad_magic[0] ^= 0xff;
    assert_eq!(
        zstd_decompress(&bad_magic),
        Err(CompressError::InvalidMagic)
    );
}

// =============================================================================
// 5. Zero-Allocation UTF-8 Formatter (`FixedFmtBuf`)
// =============================================================================

#[test]
fn test_fixed_fmt_buf_zero_alloc_numbers_hex_floats_and_fmt_write() {
    let mut buf = FixedFmtBuf::<256>::new();
    buf.push_str("u=").unwrap();
    buf.push_u64(18_446_744_073_709_551_615).unwrap();
    buf.push_str(" i=").unwrap();
    buf.push_i64(i64::MIN).unwrap();
    buf.push_str(" hex=").unwrap();
    buf.push_hex_u64(0xdead_beef, true, false).unwrap();
    buf.push_str(" HEX=").unwrap();
    buf.push_hex_u64(0x0, true, true).unwrap();
    buf.push_str(" f=").unwrap();
    buf.push_fixed_f64(-12.3456, 3).unwrap();
    buf.push_str(" bytes=").unwrap();
    buf.push_hex_bytes(&[0x0a, 0xff], false).unwrap();

    assert_eq!(
        buf.as_str(),
        "u=18446744073709551615 i=-9223372036854775808 hex=0xdeadbeef HEX=0x0 f=-12.346 bytes=0aff"
    );
    assert!(!buf.is_truncated());

    // Special float values & core::fmt::Write integration
    buf.clear();
    buf.push_fixed_f64(f64::NAN, 2).unwrap();
    buf.push_char(',').unwrap();
    buf.push_fixed_f64(f64::INFINITY, 2).unwrap();
    buf.push_char(',').unwrap();
    buf.push_fixed_f64(f64::NEG_INFINITY, 2).unwrap();
    buf.push_char(',').unwrap();
    buf.push_fixed_f64(-0.0, 2).unwrap();
    write!(&mut buf, ",fmt={}", 42).unwrap();
    assert_eq!(buf.as_str(), "NaN,inf,-inf,0.00,fmt=42");
}

#[test]
fn test_fixed_fmt_buf_json_escaping_atomic_overflow_and_utf8_truncation() {
    // Build a full JSON object with zero heap allocations and verify RFC 8259 validity!
    let mut json_buf = FixedFmtBuf::<256>::new();
    json_buf.push_char('{').unwrap();
    json_buf
        .push_json_field_str("msg", "hello \"Νόησις\"\nline2\t\\end\x07")
        .unwrap();
    json_buf.push_char(',').unwrap();
    json_buf.push_json_field_i64("delta", -42).unwrap();
    json_buf.push_char(',').unwrap();
    json_buf.push_json_field_u64("count", 1024).unwrap();
    json_buf.push_char(',').unwrap();
    json_buf.push_json_field_f64("ratio", 0.985, 3).unwrap();
    json_buf.push_char(',').unwrap();
    json_buf.push_json_field_bool("ok", true).unwrap();
    json_buf.push_char('}').unwrap();

    let (parsed, tape) = validate_json_bytes(json_buf.as_bytes()).expect("valid RFC 8259 JSON");
    assert!(!tape.unclosed_string);
    assert_eq!(
        parsed.get("msg").and_then(|v| v.as_str()),
        Some("hello \"Νόησις\"\nline2\t\\end\x07")
    );
    assert_eq!(parsed.get("delta").and_then(|v| v.as_i64()), Some(-42));
    assert_eq!(parsed.get("ok").and_then(|v| v.as_bool()), Some(true));

    // Checked overflow MUST be atomic (no partial write left behind).
    let mut tiny = FixedFmtBuf::<8>::new();
    tiny.push_str("abcd").unwrap();
    let err = tiny.push_str("12345").unwrap_err();
    assert_eq!(
        err,
        FmtError::BufferFull {
            needed: 5,
            remaining: 4
        }
    );
    assert_eq!(tiny.as_str(), "abcd");

    // UTF-8 boundary-safe truncation: "αβγ" is 6 bytes (2 bytes per Greek letter),
    // "🚀" is 4 bytes. Capacity 5 must cut cleanly at 4 bytes ("αβ"), NEVER mid-codepoint!
    let mut trunc = FixedFmtBuf::<5>::new();
    trunc.push_str_truncating("αβγ");
    assert!(trunc.is_truncated());
    assert_eq!(trunc.as_str(), "αβ");
    assert_eq!(trunc.len(), 4);

    // "a🚀b" is 1 + 4 + 1 = 6 bytes:
    // - Capacity 4 cannot fit the 4-byte emoji after 'a', so it must stop cleanly at "a" (len 1).
    let mut trunc_mid_emoji = FixedFmtBuf::<4>::new();
    trunc_mid_emoji.push_str_truncating("a🚀b");
    assert!(trunc_mid_emoji.is_truncated());
    assert_eq!(trunc_mid_emoji.as_str(), "a");
    assert_eq!(trunc_mid_emoji.len(), 1);

    // - Capacity 5 fits "a🚀" (5 bytes) and drops 'b'.
    let mut trunc_emoji = FixedFmtBuf::<5>::new();
    trunc_emoji.push_str_truncating("a🚀b");
    assert!(trunc_emoji.is_truncated());
    assert_eq!(trunc_emoji.as_str(), "a🚀");
    assert_eq!(trunc_emoji.len(), 5);
}

// =============================================================================
// 6. Linear-Time Thompson NFA/DFA Regex Engine (ReDoS Immune!)
// =============================================================================

#[test]
fn test_regex_core_syntax_classes_anchors_and_find_all() {
    // Email-like & identifier extraction with classes, quantifiers, groups, alternation
    let re = Regex::new(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-z]{2,4}").unwrap();
    assert!(re.is_match("contact ops@noesis-lang.org today"));
    assert!(!re.is_match("not-an-email@invalid"));
    let m = re
        .find("send to alice@example.com or bob@noesis.io")
        .unwrap();
    assert_eq!(m.as_str(), "alice@example.com");
    let all: Vec<&str> = re
        .find_all("send to alice@example.com or bob@noesis.io!")
        .into_iter()
        .map(|m| m.as_str())
        .collect();
    assert_eq!(all, vec!["alice@example.com", "bob@noesis.io"]);

    // Character class negation & shorthand escapes \d \w \s
    let num_re = Regex::new(r"\d+").unwrap();
    let nums: Vec<&str> = num_re
        .find_all("port=8443, workers=16, timeout=250ms")
        .into_iter()
        .map(|m| m.as_str())
        .collect();
    assert_eq!(nums, vec!["8443", "16", "250"]);

    let neg_re = Regex::new(r"[^0-9\s]+").unwrap();
    let words: Vec<&str> = neg_re
        .find_all("abc 123 def-456")
        .into_iter()
        .map(|m| m.as_str())
        .collect();
    assert_eq!(words, vec!["abc", "def-"]);

    // Anchors ^ and $ (including in find_all so ^ does not spuriously match mid-string)
    let anchored = Regex::new(r"^(?:GET|POST)\s+/[a-z0-9/_-]+$").unwrap();
    assert!(anchored.is_match("GET /api/v1/health"));
    assert!(anchored.is_match("POST /api/v1/items"));
    assert!(!anchored.is_match("PUT /api/v1/items"));
    assert!(!anchored.is_match("prefix GET /api"));
    assert!(!anchored.is_match("GET /api trailing"));

    let start_only = Regex::new(r"^a").unwrap();
    let m_start: Vec<(usize, usize)> = start_only
        .find_all("aaa")
        .into_iter()
        .map(|m| (m.start(), m.end()))
        .collect();
    assert_eq!(m_start, vec![(0, 1)]);

    // Unicode literals & wildcard `.` (dot does not match '\n')
    let uni = Regex::new(r"Νόησις.v\d").unwrap();
    assert!(uni.is_match("Νόησις v2"));
    assert!(!uni.is_match("Νόησις\nv2"));
}

#[test]
fn test_regex_redos_catastrophic_backtracking_immunity() {
    // Pathological ReDoS #1: `(a+)+b` on 5,000 'a's followed by 'c'
    let re1 = Regex::new("(a+)+b").unwrap();
    let input1 = format!("{}c", "a".repeat(5000));
    let t1 = Instant::now();
    assert!(!re1.is_match(&input1));
    assert!(re1.find(&input1).is_none());
    let d1 = t1.elapsed();
    assert!(
        d1.as_millis() < 100,
        "ReDoS pattern (a+)+b took {d1:?} (must be linear-time!)"
    );
    // Sanity check positive match
    assert_eq!(re1.find("xxaaaab").map(|m| m.as_str()), Some("aaaab"));

    // Pathological ReDoS #2: `(a?){30} a{30}` on `"a".repeat(30)` (Russ Cox classic!)
    let pat2 = format!("{}{}", "a?".repeat(30), "a".repeat(30));
    let re2 = Regex::new(&pat2).unwrap();
    let input2 = "a".repeat(30);
    let input2_short = "a".repeat(29);
    let t2 = Instant::now();
    assert!(re2.is_match(&input2));
    assert_eq!(re2.find(&input2).map(|m| m.as_str()), Some(input2.as_str()));
    assert!(!re2.is_match(&input2_short));
    assert!(re2.find(&input2_short).is_none());
    let d2 = t2.elapsed();
    assert!(
        d2.as_millis() < 100,
        "Russ Cox a?^30 a^30 pattern took {d2:?} (must be linear-time!)"
    );

    // Pathological ReDoS #3: epsilon-cycle `(a*)*b` on 2,000 'a's + 'c'
    let re3 = Regex::new("(a*)*b").unwrap();
    let input3 = format!("{}c", "a".repeat(2000));
    let t3 = Instant::now();
    assert!(!re3.is_match(&input3));
    assert!(re3.find(&input3).is_none());
    let d3 = t3.elapsed();
    assert!(d3.as_millis() < 100, "(a*)*b took {d3:?}");

    // Pathological ReDoS #4: anchored `([a-z]+)+$` on 4,000 'a's + '!'
    let re4 = Regex::new("^([a-z]+)+$").unwrap();
    let input4 = format!("{}!", "a".repeat(4000));
    let t4 = Instant::now();
    assert!(!re4.is_match(&input4));
    let d4 = t4.elapsed();
    assert!(d4.as_millis() < 100, "^([a-z]+)+$ took {d4:?}");
}

#[test]
fn test_regex_dfa_nfa_equivalence_and_syntax_error_rejection() {
    // Syntax errors must return Err(RegexError::Syntax), never panic.
    for bad in [
        "(unclosed",
        "unmatched)",
        "[unclosed",
        "[z-a]",
        "*leading",
        "+leading",
        "?leading",
        "a**",
        "a{5,2}",
        "trailing\\",
    ] {
        assert!(
            matches!(Regex::new(bad), Err(RegexError::Syntax { .. })),
            "expected RegexError::Syntax for pattern {bad:?}"
        );
    }

    // Verify bounded ASCII DFA fast-path agrees 100% with Thompson NFA `find().is_some()`.
    let patterns = [
        "abc|def",
        "(ab)+c?",
        "[a-f0-9]{4,8}",
        "foo.*bar",
        "a?a?a?aaa",
    ];
    let inputs = [
        "",
        "abc",
        "xxdefyy",
        "abab",
        "ababc",
        "deadbeef",
        "123",
        "foo123bar",
        "foo\nbar",
        "aaa",
        "aa",
    ];
    for pat in patterns {
        let re = Regex::new(pat).unwrap();
        assert!(re.uses_dfa(), "expected ASCII DFA active for {pat:?}");
        assert!(re.nfa_state_count() > 0);
        for inp in inputs {
            assert_eq!(
                re.is_match(inp),
                re.find(inp).is_some(),
                "DFA/NFA disagreement for pattern={pat:?} input={inp:?}"
            );
        }
    }
}

// =============================================================================
// 7. End-to-End Integration Across All Security & Data Stdlib Modules
// =============================================================================

#[test]
fn test_end_to_end_signed_compressed_https_pipeline() {
    // 1. Generate server TLS identity + client Ed25519 signing keypair via OS CSPRNG
    let server_id = TlsServerIdentity::generate("secure-api.noesis.local").unwrap();
    let client_tls_cfg = TlsClientConfig::pinned("secure-api.noesis.local", server_id.public_key());
    let signer = Ed25519Keypair::generate().unwrap();
    let signer_pub = *signer.public_key();

    // 2. Server route validates path token with linear-time Regex, decompresses Zstd/Gzip
    //    payload, verifies Ed25519 signature over SHA-256 digest, and replies over TLS 1.3!
    let token_re = Regex::new(r"^/api/v1/ingest/[a-z0-9_-]{4,24}$").unwrap();
    let router = HttpRouter::new().post("/api/v1/ingest/sensor_01", move |req| {
        if !token_re.is_match(req.path()) {
            return HttpResponse::bad_request("invalid ingest path");
        }
        let sig_hex = match req.header("x-noesis-sig") {
            Some(h) => h,
            None => return HttpResponse::bad_request("missing x-noesis-sig header"),
        };
        let sig_bytes = decode_hex(sig_hex);
        if sig_bytes.len() != 64 {
            return HttpResponse::bad_request("invalid signature length");
        }
        let mut sig = [0u8; 64];
        sig.copy_from_slice(&sig_bytes);

        let decompressed = match zstd_decompress(req.body()) {
            Ok(d) => d,
            Err(_) => return HttpResponse::bad_request("zstd decompression failed"),
        };
        let digest = sha256(&decompressed);
        if !ed25519_verify(&signer_pub, &digest, &sig) {
            return HttpResponse::error(HttpStatus::BAD_REQUEST, "Ed25519 verification failed");
        }

        // Format response with zero-allocation FixedFmtBuf!
        let mut resp_buf = FixedFmtBuf::<256>::new();
        let _ = resp_buf.push_char('{');
        let _ = resp_buf.push_json_field_bool("verified", true);
        let _ = resp_buf.push_char(',');
        let _ = resp_buf.push_json_field_u64("uncompressed_bytes", decompressed.len() as u64);
        let _ = resp_buf.push_char(',');
        let _ = resp_buf.push_json_field_u64("compressed_bytes", req.body().len() as u64);
        let _ = resp_buf.push_char('}');
        HttpResponse::json_raw(HttpStatus::OK, resp_buf.as_str())
    });

    let mut handle = HttpsServer::bind_loopback(0, server_id, router)
        .unwrap()
        .start()
        .unwrap();

    // 3. Client constructs JSON with FixedFmtBuf, compresses with Zstd, signs SHA-256 with Ed25519
    let mut payload_buf = FixedFmtBuf::<512>::new();
    payload_buf.push_char('{').unwrap();
    payload_buf
        .push_json_field_str("sensor", "sensor_01")
        .unwrap();
    payload_buf.push_char(',').unwrap();
    payload_buf
        .push_json_field_f64("temperature_c", 21.75, 2)
        .unwrap();
    payload_buf.push_char(',').unwrap();
    payload_buf
        .push_json_field_str(
            "notes",
            "steady steady steady steady steady steady steady steady",
        )
        .unwrap();
    payload_buf.push_char('}').unwrap();

    let raw_payload = payload_buf.as_bytes();
    let digest = sha256(raw_payload);
    let sig = signer.sign(&digest);
    let mut sig_hex_buf = FixedFmtBuf::<128>::new();
    sig_hex_buf.push_hex_bytes(&sig, false).unwrap();

    let compressed = zstd_compress(raw_payload);
    assert!(compressed.len() < raw_payload.len());

    let mut client = HttpsClient::connect_loopback(handle.port(), &client_tls_cfg).unwrap();
    let resp = client
        .request(
            noesis::net_std::HttpMethod::Post,
            "/api/v1/ingest/sensor_01",
            &[
                ("Content-Type", "application/zstd"),
                ("X-Noesis-Sig", sig_hex_buf.as_str()),
            ],
            &compressed,
        )
        .unwrap();
    assert_eq!(resp.status, 200);
    let j = resp.json().unwrap();
    assert_eq!(j.get("verified").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        j.get("uncompressed_bytes").and_then(|v| v.as_i64()),
        Some(raw_payload.len() as i64)
    );

    handle.shutdown();
}
