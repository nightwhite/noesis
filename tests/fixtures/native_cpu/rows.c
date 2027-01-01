/* Small externally compiled ABI driver keeps QEMU translation traces bounded. */
#include <cpuid.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>

typedef void (*rerank_fn)(const float *, size_t, const uint8_t *, size_t,
                          float *, size_t, size_t, size_t, float, float);
typedef float (*tick_fn)(const float *, size_t, const float *, size_t,
                         const uint32_t *, size_t, float);
typedef uint64_t (*scan_fn)(const uint8_t *, size_t);

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) return 3;
    rerank_fn f = (rerank_fn)dlsym(h, "noesis_q8_batch_rerank");
    tick_fn tick = (tick_fn)dlsym(h, "noesis_soa_tick_filter");
    scan_fn scan = (scan_fn)dlsym(h, "noesis_json_delim_scan");
    if (!f || !tick || !scan) return 4;
    printf("q8=%p\n", (void *)f);

    unsigned a, b, c, d, leaf1, leaf7 = 0, xcr0 = 0;
    __cpuid(1, a, b, c, d);
    leaf1 = c;
    if (__get_cpuid_max(0, 0) >= 7) {
        __cpuid_count(7, 0, a, b, c, d);
        leaf7 = b;
    }
    if ((leaf1 & 0x0c000000) == 0x0c000000) {
        __asm__ volatile("xgetbv" : "=a"(xcr0), "=d"(d) : "c"(0));
    }
    printf("leaf1=%x leaf7=%x xcr0=%x\n", leaf1, leaf7, xcr0);

    enum { rows = 8, cols = 64, tail = 67 };
    float q[tail], out[rows];
    uint8_t bank[rows * tail], bytes[tail];
    uint32_t flags[tail];
    for (size_t i = 0; i < tail; i++) {
        q[i] = 2;
        flags[i] = 1;
        bytes[i] = ':';
    }
    for (size_t i = 0; i < sizeof(bank); i++) bank[i] = 3;
    for (int repeat = 0; repeat < 2; repeat++) {
        f(q, cols, bank, sizeof(bank), out, rows, rows, cols, 0.5, -1);
        for (size_t i = 0; i < rows; i++) if (out[i] != 128) return 5;
    }
    // Fewer than a vector's worth of data must not discover ISA features.
    for (size_t repeat = 0; repeat < 2; repeat++) {
        f(q, 15, bank, rows * 15, out, rows, rows, 15, 0.5, -1);
        for (size_t j = 0; j < rows; j++) if (out[j] != 30) return 6;
    }
    if (tick(q, tail, q, tail, flags, tail, 1) != 5 * tail) return 7;
    if (scan(bytes, tail) != tail) return 8;
    dlclose(h);
    return 0;
}
