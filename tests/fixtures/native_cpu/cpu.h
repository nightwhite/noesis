#ifndef NOESIS_TEST_CPU_H
#define NOESIS_TEST_CPU_H
#include <cpuid.h>
#include <stdio.h>

struct cpu_state { unsigned leaf1, leaf7, xcr0; };
static struct cpu_state read_cpu(void) {
    unsigned a, b, c, d;
    struct cpu_state state = {0};
    __cpuid(1, a, b, c, d);
    state.leaf1 = c;
    if (__get_cpuid_max(0, 0) >= 7) {
        __cpuid_count(7, 0, a, b, c, d);
        state.leaf7 = b;
    }
    if ((state.leaf1 & 0x0c000000) == 0x0c000000) {
        __asm__ volatile("xgetbv" : "=a"(state.xcr0), "=d"(d) : "c"(0));
    }
    printf("leaf1=%x leaf7=%x xcr0=%x\n", state.leaf1, state.leaf7, state.xcr0);
    fflush(stdout);
    return state;
}
#endif
