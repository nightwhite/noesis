/* Linux x86-64 / LE v1. Single trusted dlopen/ABI boundary for both languages. */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

typedef struct { unsigned char *data; size_t len; } Buffer;
enum { PAD = 64, LIMIT = 8*1024*1024 };

static void fail(const char *why) { fprintf(stderr,"%s\n",why); exit(2); }

static Buffer buffer(size_t n, int init) {
    void *mem;
    if (posix_memalign(&mem,PAD,n+2*PAD)) fail("allocation");
    memset(mem,0xcd,n+2*PAD);
    Buffer b = { (unsigned char*)mem+PAD, n };
    memset(b.data,init,n);
    return b;
}

static void check(Buffer b) {
    for (size_t i=0; i<PAD; ++i)
        if ((b.data-PAD)[i]!=0xcd || b.data[b.len+i]!=0xcd) fail("buffer canary");
}

static uint64_t now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC,&ts)) fail("clock");
    return (uint64_t)ts.tv_sec*1000000000+ts.tv_nsec;
}

/* getrusage().ru_maxrss may include the large Python parent's pre-exec
 * footprint after fork. /proc/self/status VmHWM measures this exec's mm. */
static unsigned long long peak_rss_kib(void) {
    FILE *status=fopen("/proc/self/status","r");
    if (!status) fail("VmHWM unavailable");
    char line[256];
    unsigned long long kib=0;
    while (fgets(line,sizeof line,status)) {
        if (sscanf(line,"VmHWM: %llu kB",&kib)==1) break;
    }
    if (fclose(status) || !kib) fail("VmHWM unavailable");
    return kib;
}

static void write_all(FILE *f,const void *p,size_t n) {
    if (fwrite(p,1,n,f)!=n) fail("short output");
}

static void *symbol(void *so,const char *name) {
    void *fn=dlsym(so,name);
    if (!fn) fail("missing symbol");
    return fn;
}

typedef uint64_t (*RingFn)(uint64_t*,size_t,const uint64_t*,size_t,uint64_t*,size_t,size_t,size_t,size_t);
typedef uint64_t (*BlockFn)(const uint8_t*,size_t,uint8_t*,size_t,uint32_t*,size_t);
typedef uint64_t (*CsvFn)(const uint8_t*,size_t,uint32_t*,size_t);

int main(int argc,char **argv) {
    if (argc!=5) fail("usage: driver ring|lz4|csv library input output");
    const int ring=!strcmp(argv[1],"ring"),lz4=!strcmp(argv[1],"lz4"),csv=!strcmp(argv[1],"csv");
    if (!ring && !lz4 && !csv) fail("unknown case");
    void *so=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);
    if (!so) fail(dlerror());
    FILE *in=fopen(argv[3],"rb");
    struct stat st;
    if (!in || fstat(fileno(in),&st) || st.st_size<0 || st.st_size>LIMIT) fail("input size");
    size_t n=(size_t)st.st_size;
    if (ring && n%8) fail("unaligned ring input");
    Buffer src=buffer(n,0);
    if (fread(src.data,1,n,in)!=n || fclose(in)) fail("input read/close");
    Buffer dst=buffer(ring?n:lz4?2*n+16:n*4,0);
    Buffer aux=buffer(ring?8192:lz4?16384:0,lz4?0xa5:0);
    uint64_t result,start,stop;
    if (ring) {
        RingFn fn=(RingFn)symbol(so,"noesis_ringbuffer_batch_xchg");
        start=now();
        result=fn((uint64_t*)aux.data,1024,(const uint64_t*)src.data,n/8,(uint64_t*)dst.data,n/8,1000,1000,64);
        stop=now();
    } else if (lz4) {
        BlockFn fn=(BlockFn)symbol(so,"noesis_lz4_block_compress");
        start=now();
        result=fn(src.data,n,dst.data,dst.len,(uint32_t*)aux.data,4096);
        stop=now();
        if (result>dst.len) fail("encoded length");
    } else {
        CsvFn fn=(CsvFn)symbol(so,"noesis_csv_scan_delims");
        start=now();
        result=fn(src.data,n,(uint32_t*)dst.data,n);
        stop=now();
        if ((result&UINT32_MAX)>n || (result>>32)>(result&UINT32_MAX)) fail("CSV length");
    }
    check(src); check(dst); check(aux);
    FILE *out=fopen(argv[4],"wb");
    if (!out) fail("output open");
    if (!lz4) write_all(out,&result,8);
    size_t bytes=ring?n:lz4?(size_t)result:(size_t)(result&UINT32_MAX)*4;
    write_all(out,dst.data,bytes);
    if (ring) write_all(out,aux.data,aux.len);
    if (fclose(out)) fail("output close");
    printf("{\"kernel_ns\":%llu,\"peak_rss_kib\":%llu,\"output_bytes\":%zu}\n",
           (unsigned long long)(stop-start),peak_rss_kib(),bytes+(lz4?0:8)+(ring?aux.len:0));
    return 0;
}
