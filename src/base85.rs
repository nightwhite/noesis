//! Canonical RFC-1924 Base85 codec for inline `@Q8` Reflex Cells.
//!
//! Designed for maximum LLM token and byte density without quotes, whitespace,
//! backslashes, or multibyte UTF-8 escape hazards.

const ALPHABET: &[u8; 85] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Base85Error(pub String);

impl std::fmt::Display for Base85Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "base85 decode error: {}", self.0)
    }
}

impl std::error::Error for Base85Error {}

/// Encodes arbitrary binary bytes into canonical Base85 ASCII string.
pub fn encode(data: &[u8]) -> String {
    if data.is_empty() {
        return String::new();
    }
    let full_chunks = data.len() / 4;
    let rem = data.len() % 4;
    let out_len = full_chunks * 5 + if rem == 0 { 0 } else { rem + 1 };
    let mut out = Vec::with_capacity(out_len);

    for chunk in data.chunks_exact(4) {
        let mut v = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let mut digits = [0u8; 5];
        for i in (0..5).rev() {
            digits[i] = ALPHABET[(v % 85) as usize];
            v /= 85;
        }
        out.extend_from_slice(&digits);
    }

    if rem > 0 {
        let mut tail = [0u8; 4];
        tail[..rem].copy_from_slice(&data[full_chunks * 4..]);
        let mut v = u32::from_be_bytes(tail);
        let mut digits = [0u8; 5];
        for i in (0..5).rev() {
            digits[i] = ALPHABET[(v % 85) as usize];
            v /= 85;
        }
        out.extend_from_slice(&digits[..rem + 1]);
    }

    // SAFETY: ALPHABET consists strictly of 7-bit printable ASCII bytes.
    String::from_utf8(out).expect("base85 alphabet is valid ASCII")
}

/// Decodes a canonical Base85 ASCII string back into raw bytes.
pub fn decode(encoded: &str) -> Result<Vec<u8>, Base85Error> {
    if encoded.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = encoded.as_bytes();
    let rem = bytes.len() % 5;
    if rem == 1 {
        return Err(Base85Error(format!(
            "invalid base85 payload length {} (remainder 1 modulo 5)",
            bytes.len()
        )));
    }

    let mut rev = [255u8; 256];
    for (idx, &ch) in ALPHABET.iter().enumerate() {
        rev[ch as usize] = idx as u8;
    }

    let full_chunks = bytes.len() / 5;
    let out_len = full_chunks * 4 + if rem == 0 { 0 } else { rem - 1 };
    let mut out = Vec::with_capacity(out_len);

    for (chunk_idx, chunk) in bytes.chunks_exact(5).enumerate() {
        let mut acc: u64 = 0;
        for (offset, &b) in chunk.iter().enumerate() {
            let d = rev[b as usize];
            if d == 255 {
                return Err(Base85Error(format!(
                    "unexpected byte 0x{b:02x} at offset {}",
                    chunk_idx * 5 + offset
                )));
            }
            acc = acc * 85 + u64::from(d);
        }
        if acc > u64::from(u32::MAX) {
            return Err(Base85Error(format!(
                "base85 5-tuple overflow at chunk {chunk_idx}"
            )));
        }
        out.extend_from_slice(&(acc as u32).to_be_bytes());
    }

    if rem > 0 {
        let mut acc: u64 = 0;
        let base_offset = full_chunks * 5;
        for i in 0..5 {
            let d = if i < rem {
                let b = bytes[base_offset + i];
                let val = rev[b as usize];
                if val == 255 {
                    return Err(Base85Error(format!(
                        "unexpected byte 0x{b:02x} at offset {}",
                        base_offset + i
                    )));
                }
                val
            } else {
                84 // Pad missing digits with max digit '~' to prevent division truncation
            };
            acc = acc * 85 + u64::from(d);
        }
        if acc > u64::from(u32::MAX) {
            return Err(Base85Error("base85 tail overflow".to_string()));
        }
        let decoded = (acc as u32).to_be_bytes();
        out.extend_from_slice(&decoded[..rem - 1]);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_remainders() {
        for len in 0..=64 {
            let payload: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            let enc = encode(&payload);
            let dec = decode(&enc).expect("should decode");
            assert_eq!(payload, dec, "mismatch at len={len}");
        }
    }
}
