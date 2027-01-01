fn emit_literals(src: &[u8], dst: &mut [u8], mut pos: usize, end: usize, mut out: usize) -> usize {
    if end > src.len() {
        return out;
    }
    while pos < end {
        let chunk = (end - pos).min(128);
        if out + 1 + chunk <= dst.len() && pos + chunk <= src.len() {
            dst[out] = (chunk - 1) as u8;
            dst[out + 1..out + 1 + chunk].copy_from_slice(&src[pos..pos + chunk]);
            out += 1 + chunk;
        }
        pos += chunk;
    }
    out
}

pub fn rust_lz4_block_compress(src: &[u8], dst: &mut [u8], ht: &mut [u32]) -> u64 {
    assert_eq!(ht.len(), 4096);
    ht.fill(0);
    if src.len() < 12 {
        return emit_literals(src, dst, 0, src.len(), 0) as u64;
    }
    let ip_limit = src.len() - 8;
    let mut ip = 0usize;
    let mut anchor = 0usize;
    let mut out = 0usize;
    while ip < ip_limit {
        let v = u32::from_le_bytes([src[ip], src[ip + 1], src[ip + 2], src[ip + 3]]);
        let h = ((v.wrapping_mul(2_654_435_761) >> 20) as usize) & 4095;
        let prev = ht[h];
        ht[h] = (ip + 1) as u32;
        if prev > 0 {
            let cand = (prev - 1) as usize;
            if cand < ip && (ip - cand) <= 65535 && cand + 4 <= src.len() {
                let cv =
                    u32::from_le_bytes([src[cand], src[cand + 1], src[cand + 2], src[cand + 3]]);
                if cv == v {
                    out = emit_literals(src, dst, anchor, ip, out);
                    let max_mlen = (src.len() - ip).min(131);
                    let mut mlen = 4usize;
                    while mlen < max_mlen && src[ip + mlen] == src[cand + mlen] {
                        mlen += 1;
                    }
                    if out + 3 <= dst.len() {
                        let dist = ip - cand;
                        dst[out] = ((mlen - 4) + 128) as u8;
                        dst[out + 1] = (dist & 0xff) as u8;
                        dst[out + 2] = ((dist >> 8) & 0xff) as u8;
                        out += 3;
                    }
                    ip += mlen;
                    anchor = ip;
                    continue;
                }
            }
        }
        ip += 1;
    }
    emit_literals(src, dst, anchor, src.len(), out) as u64
}

use std::slice::{from_raw_parts as view, from_raw_parts_mut as view_mut};
/// # Safety
/// The shared driver supplies aligned, initialized, nonoverlapping buffers valid
/// for the given element counts (including a non-null sentinel for length zero).
#[no_mangle]
pub unsafe extern "C" fn noesis_lz4_block_compress(
    src: *const u8,
    n: usize,
    dst: *mut u8,
    m: usize,
    scratch: *mut u32,
    cap: usize,
) -> u64 {
    rust_lz4_block_compress(view(src, n), view_mut(dst, m), view_mut(scratch, cap))
}
