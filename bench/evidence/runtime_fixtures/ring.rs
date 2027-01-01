pub fn rust_ringbuffer_batch_xchg(
    ring: &mut [u64],
    in_msgs: &[u64],
    out_msgs: &mut [u64],
    mut head: usize,
    mut tail: usize,
    burst: usize,
) -> u64 {
    let cap = ring.len();
    if cap == 0 || !cap.is_power_of_two() || burst == 0 {
        return 0;
    }
    let mask = cap - 1;
    let n = in_msgs.len().min(out_msgs.len());
    let burst = burst.min(cap);
    let mut done = 0usize;
    let mut chk = 0x9e37_79b9_7f4a_7c15_u64;
    while done < n {
        let step = (n - done).min(burst);
        for k in 0..step {
            ring[(tail + k) & mask] = in_msgs[done + k];
        }
        tail += step;
        for k in 0..step {
            let v = ring[(head + k) & mask];
            out_msgs[done + k] = v;
            chk = chk.rotate_left(7) ^ v;
        }
        head += step;
        done += step;
    }
    chk
}

use std::slice::{from_raw_parts as view, from_raw_parts_mut as view_mut};
/// # Safety
/// The shared driver supplies aligned, initialized, nonoverlapping buffers valid
/// for the given element counts (including a non-null sentinel for length zero).
#[no_mangle]
pub unsafe extern "C" fn noesis_ringbuffer_batch_xchg(
    ring: *mut u64,
    cap: usize,
    src: *const u64,
    n: usize,
    dst: *mut u64,
    m: usize,
    h: usize,
    t: usize,
    b: usize,
) -> u64 {
    rust_ringbuffer_batch_xchg(view_mut(ring, cap), view(src, n), view_mut(dst, m), h, t, b)
}
