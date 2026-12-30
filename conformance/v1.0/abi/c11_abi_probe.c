/*
 * Noesis v1.0 Conformance Suite — C11 ABI & Cross-Call Parity Probe.
 *
 * Compiled with `noesis::nir::detect_llvm_clang()` against the generated
 * `noesis bind --lang c` header (`conf_soa_res.h`) and static library
 * (`libconf_soa_res.a`) produced from `n2_04_schema_soa_res_try.noe`.
 */

#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

#include "conf_soa_res.h"

/* Frozen v1.0 C11 layout assertions for `res<T, E>` (64-bit System V / AAPCS64) */
_Static_assert(sizeof(noesis_res_u8_u8) == 3, "res<u8, u8> size must be 3");
_Static_assert(alignof(noesis_res_u8_u8) == 1, "res<u8, u8> align must be 1");
_Static_assert(offsetof(noesis_res_u8_u8, is_ok) == 0, "res<u8, u8>.is_ok offset");
_Static_assert(offsetof(noesis_res_u8_u8, ok) == 1, "res<u8, u8>.ok offset");
_Static_assert(offsetof(noesis_res_u8_u8, err) == 2, "res<u8, u8>.err offset");

_Static_assert(sizeof(noesis_res_i64_u32) == 24, "res<i64, u32> size must be 24");
_Static_assert(alignof(noesis_res_i64_u32) == 8, "res<i64, u32> align must be 8");
_Static_assert(offsetof(noesis_res_i64_u32, is_ok) == 0, "res<i64, u32>.is_ok offset");
_Static_assert(offsetof(noesis_res_i64_u32, ok) == 8, "res<i64, u32>.ok offset");
_Static_assert(offsetof(noesis_res_i64_u32, err) == 16, "res<i64, u32>.err offset");

_Static_assert(sizeof(noesis_res_i128_u64) == 48, "res<i128, u64> size must be 48");
_Static_assert(alignof(noesis_res_i128_u64) == 16, "res<i128, u64> align must be 16");
_Static_assert(offsetof(noesis_res_i128_u64, is_ok) == 0, "res<i128, u64>.is_ok offset");
_Static_assert(offsetof(noesis_res_i128_u64, ok) == 16, "res<i128, u64>.ok offset");
_Static_assert(offsetof(noesis_res_i128_u64, err) == 32, "res<i128, u64>.err offset");

/* Frozen v1.0 C11 layout assertions for typed columnar SoA view structs */
_Static_assert(sizeof(conf_soa_res_particle_soa_ro_t) == 5 * sizeof(void *),
               "Particle soa_ro view must hold 4 column ptrs + size_t len");
_Static_assert(offsetof(conf_soa_res_particle_soa_ro_t, x) == 0, "soa_ro.x offset");
_Static_assert(offsetof(conf_soa_res_particle_soa_ro_t, y) == 8, "soa_ro.y offset");
_Static_assert(offsetof(conf_soa_res_particle_soa_ro_t, mass) == 16, "soa_ro.mass offset");
_Static_assert(offsetof(conf_soa_res_particle_soa_ro_t, tag) == 24, "soa_ro.tag offset");
_Static_assert(offsetof(conf_soa_res_particle_soa_ro_t, len) == 32, "soa_ro.len offset");

int main(void) {
    /* 1. DirectInt res<u8, u8> */
    noesis_res_u8_u8 r_small_ok = noesis_res_small_direct(77, true);
    if (!r_small_ok.is_ok || r_small_ok.ok != 77) {
        fprintf(stderr, "FAIL: res_small_direct(ok)\n");
        return 1;
    }
    noesis_res_u8_u8 r_small_err = noesis_res_small_direct(77, false);
    if (r_small_err.is_ok || r_small_err.err != 42) {
        fprintf(stderr, "FAIL: res_small_direct(err)\n");
        return 2;
    }

    /* 2. SretByval res<i64, u32> & try_ret propagation + by-value Res param */
    noesis_res_i64_u32 r_ok = noesis_chained_try_div(120, 4, 3);
    if (!r_ok.is_ok || r_ok.ok != 20) {
        fprintf(stderr, "FAIL: chained_try_div(120,4,3) got ok=%d val=%lld\n",
                (int)r_ok.is_ok, (long long)r_ok.ok);
        return 3;
    }
    if (noesis_inspect_res_pair(r_ok) != 20) {
        fprintf(stderr, "FAIL: inspect_res_pair(ok)\n");
        return 4;
    }
    noesis_res_i64_u32 r_err = noesis_chained_try_div(120, 0, 3);
    if (r_err.is_ok || r_err.err != 1) {
        fprintf(stderr, "FAIL: chained_try_div(120,0,3)\n");
        return 5;
    }
    if (noesis_inspect_res_pair(r_err) != -1) {
        fprintf(stderr, "FAIL: inspect_res_pair(err)\n");
        return 6;
    }

    /* 3. Wide SretByval res<i128, u64> */
    __int128 big = ((__int128)0x123456789ABCDEF0ULL << 64) | (__int128)0x0FEDCBA987654321ULL;
    noesis_res_i128_u64 r_wide = noesis_res_wide_sret(big, true);
    if (!r_wide.is_ok || r_wide.ok != big) {
        fprintf(stderr, "FAIL: res_wide_sret(ok)\n");
        return 7;
    }
    noesis_res_i128_u64 r_wide_err = noesis_res_wide_sret(big, false);
    if (r_wide_err.is_ok || r_wide_err.err != 99) {
        fprintf(stderr, "FAIL: res_wide_sret(err)\n");
        return 8;
    }

    /* 4. Columnar SoA inline wrapper + mutating SoA kernel */
    float xs[3] = {3.0f, 1.0f, 5.0f};
    float ys[3] = {4.0f, 2.0f, 12.0f};
    float masses[3] = {2.0f, 10.0f, 0.5f};
    uint32_t tags[3] = {1u, 2u, 1u};

    conf_soa_res_particle_soa_ro_t ro_view = {xs, ys, masses, tags, 3};
    float ke = noesis_soa_kinetic_sum_soa(&ro_view, 1u);
    /* (3^2 + 4^2)*2 + (5^2 + 12^2)*0.5 = 50 + 84.5 = 134.5 */
    if (fabsf(ke - 134.5f) > 1e-4f) {
        fprintf(stderr, "FAIL: soa_kinetic_sum expected 134.5 got %f\n", ke);
        return 9;
    }

    conf_soa_res_particle_soa_mut_t mut_view = {xs, ys, masses, tags, 3};
    noesis_soa_scale_x_soa(&mut_view, 2.0f);
    if (fabsf(xs[0] - 8.0f) > 1e-5f || fabsf(xs[1] - 12.0f) > 1e-5f || fabsf(xs[2] - 10.5f) > 1e-5f) {
        fprintf(stderr, "FAIL: soa_scale_x mismatch (%f, %f, %f)\n", xs[0], xs[1], xs[2]);
        return 10;
    }

    return 0;
}
