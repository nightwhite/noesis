#include "cpu.h"
#include <dlfcn.h>
#include <stddef.h>
#include <string.h>

typedef float (*dot_fn)(const float *, size_t, const float *, size_t);

int main(int argc, char **argv) {
    struct cpu_state cpu = read_cpu();
    if (argc == 2 && strcmp(argv[1], "--control") == 0) return 0;
    if (argc != 3) return 2;
    int capable = (cpu.leaf1 & 0x1c000000) == 0x1c000000
               && (cpu.leaf7 & 0x30000) == 0x30000
               && (cpu.xcr0 & 0xe6) == 0xe6;
    if (capable != (strcmp(argv[2], "vector") == 0)) return 3;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "%s\n", dlerror()); return 4; }
    dot_fn f = (dot_fn)dlsym(h, "noesis_f32_dot");
    if (!f) return 5;
    enum { count = 67 };
    float a[count], b[count];
    const size_t lengths[] = {4, 0, count};
    for (size_t i = 0; i < count; i++) {
        a[i] = (float)(i + 1);
        b[i] = (float)(i + 5);
    }
    for (size_t k = 0; k < sizeof(lengths)/sizeof(lengths[0]); k++) {
        size_t n = lengths[k];
        float expected = 0;
        for (size_t i = 0; i < n; i++) expected += a[i] * b[i];
        float actual = f(a, n, b, n);
        if (actual != expected) {
            fprintf(stderr, "dot(%zu): %g != %g\n", n, actual, expected);
            return 6;
        }
    }
    // Scalar f32 additions lose each 1 after 2**24; the 16-lane reduction
    // groups them first. Proves the fast path really runs on a capable CPU.
    for (size_t i = 0; i < count; i++) a[i] = b[i] = 1;
    a[0] = 16777216.0f;
    float expected = capable ? 16777280.0f : 16777216.0f;
    float actual = f(a, count, b, count);
    if (actual != expected) {
        fprintf(stderr, "rounding witness: %g != %g\n", actual, expected);
        return 7;
    }
    dlclose(h);
    return 0;
}
