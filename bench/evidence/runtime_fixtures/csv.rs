pub fn rust_csv_scan_delims(buf: &[u8], tape: &mut [u32]) -> u64 {
    if buf.len() > tape.len() {
        return 0;
    }
    let mut in_quote = false;
    let mut w = 0usize;
    let mut rows = 0u64;
    for (i, &b) in buf.iter().enumerate() {
        if b == b'"' {
            in_quote = !in_quote;
        } else if !in_quote {
            if b == b',' {
                tape[w] = i as u32;
                w += 1;
            } else if b == b'\n' {
                tape[w] = (i as u32) | 0x8000_0000;
                w += 1;
                rows += 1;
            }
        }
    }
    (rows << 32) | (w as u64)
}

use std::slice::{from_raw_parts as view, from_raw_parts_mut as view_mut};
/// # Safety
/// The shared driver supplies aligned, initialized, nonoverlapping buffers valid
/// for the given element counts (including a non-null sentinel for length zero).
#[no_mangle]
pub unsafe extern "C" fn noesis_csv_scan_delims(
    src: *const u8,
    n: usize,
    dst: *mut u32,
    m: usize,
) -> u64 {
    rust_csv_scan_delims(view(src, n), view_mut(dst, m))
}
