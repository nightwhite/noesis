/*
 * libnoesis_rt.c — Embedded Standalone C11 Runtime for Noesis Native Executables.
 *
 * Zero external dependencies. Compiles cleanly with `clang -std=c11 -O2 -Wall -Wextra`
 * on Linux and macOS. Automatically linked into standalone `noesis build --crate-type bin`
 * executables whenever a module declares `extern fn`.
 *
 * Provides:
 *   1. Heap Allocation & Exact Live-Handle Leak Tracker (`noesis_rt_live_allocs`, `noesis_rt_init_args`)
 *   2. UTF-8 Growable `String` (`noesis_str_*`)
 *   3. Growable `Vec<i64>` (`noesis_vec_*`)
 *   4. Open-Addressing `Map<String, i64>` (`noesis_map_*`)
 *   5. System I/O, Env, FS, Time (`noesis_io_*`, `noesis_env_*`, `noesis_fs_*`, `noesis_time_*`)
 *   6. Persistent ACID CRC32 WAL KV (`NKV1` binary-compatible with `NoesisKv`, `fsync`-durable)
 *   7. Live POSIX HTTP/1.1 Server (`127.0.0.1:<port>`, `SO_REUSEADDR`, ephemeral port `0` support)
 */

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  ifndef _DEFAULT_SOURCE
#    define _DEFAULT_SOURCE 1
#  endif
#endif

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(_WIN32)
#  include <arpa/inet.h>
#  include <fcntl.h>
#  include <netinet/in.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

/* ========================================================================= */
/* 1. Handle Table, Live Allocation Tracker & Process Arguments              */
/* ========================================================================= */

typedef enum {
    NOESIS_KIND_FREE = 0,
    NOESIS_KIND_STR = 1,
    NOESIS_KIND_VEC = 2,
    NOESIS_KIND_MAP = 3,
    NOESIS_KIND_KV = 4,
    NOESIS_KIND_HTTP_SRV = 5,
    NOESIS_KIND_HTTP_REQ = 6
} NoesisKind;

typedef struct {
    void *ptr;
    uint32_t gen;
    uint32_t next_free;
    uint8_t kind;
} NoesisSlot;

static NoesisSlot *g_slots = NULL;
static uint32_t g_slot_cap = 0;
static uint32_t g_slot_used = 0;
static uint32_t g_free_head = UINT32_MAX;
static int64_t g_live_allocs = 0;

static int32_t g_argc = 0;
static char **g_argv = NULL;

static int64_t handle_alloc(NoesisKind kind, void *ptr) {
    if (ptr == NULL) {
        return 0;
    }
    uint32_t idx;
    if (g_free_head != UINT32_MAX) {
        idx = g_free_head;
        g_free_head = g_slots[idx].next_free;
    } else {
        if (g_slot_used == g_slot_cap) {
            uint32_t new_cap = g_slot_cap == 0 ? 64u : g_slot_cap * 2u;
            if (new_cap < g_slot_cap) {
                return 0;
            }
            NoesisSlot *next = (NoesisSlot *)realloc(g_slots, (size_t)new_cap * sizeof(NoesisSlot));
            if (next == NULL) {
                return 0;
            }
            g_slots = next;
            g_slot_cap = new_cap;
        }
        idx = g_slot_used++;
        g_slots[idx].gen = 0;
    }
    g_slots[idx].ptr = ptr;
    g_slots[idx].kind = (uint8_t)kind;
    g_slots[idx].next_free = UINT32_MAX;
    g_live_allocs += 1;
    uint64_t h = (((uint64_t)(g_slots[idx].gen & 0x7FFFFFFFu)) << 32) | (uint64_t)(idx + 1u);
    return (int64_t)h;
}

static void *handle_get(int64_t h, NoesisKind expected_kind) {
    if (h <= 0) {
        return NULL;
    }
    uint64_t uh = (uint64_t)h;
    uint32_t idx_plus_1 = (uint32_t)(uh & 0xFFFFFFFFu);
    if (idx_plus_1 == 0) {
        return NULL;
    }
    uint32_t idx = idx_plus_1 - 1u;
    if (idx >= g_slot_used) {
        return NULL;
    }
    uint32_t gen = (uint32_t)((uh >> 32) & 0x7FFFFFFFu);
    if (g_slots[idx].kind != (uint8_t)expected_kind || g_slots[idx].gen != gen) {
        return NULL;
    }
    return g_slots[idx].ptr;
}

static void *handle_take(int64_t h, NoesisKind expected_kind) {
    if (h <= 0) {
        return NULL;
    }
    uint64_t uh = (uint64_t)h;
    uint32_t idx_plus_1 = (uint32_t)(uh & 0xFFFFFFFFu);
    if (idx_plus_1 == 0) {
        return NULL;
    }
    uint32_t idx = idx_plus_1 - 1u;
    if (idx >= g_slot_used) {
        return NULL;
    }
    uint32_t gen = (uint32_t)((uh >> 32) & 0x7FFFFFFFu);
    if (g_slots[idx].kind != (uint8_t)expected_kind || g_slots[idx].gen != gen) {
        return NULL;
    }
    void *ptr = g_slots[idx].ptr;
    g_slots[idx].ptr = NULL;
    g_slots[idx].kind = (uint8_t)NOESIS_KIND_FREE;
    g_slots[idx].gen = (g_slots[idx].gen + 1u) & 0x7FFFFFFFu;
    g_slots[idx].next_free = g_free_head;
    g_free_head = idx;
    g_live_allocs -= 1;
    return ptr;
}

int64_t noesis_rt_live_allocs(void) {
    return g_live_allocs;
}

void noesis_rt_init_args(int32_t argc, char **argv) {
    g_argc = argc > 0 ? argc : 0;
    g_argv = argv;
}

/* ========================================================================= */
/* 2. String (UTF-8 / Byte-Safe Growable Buffer, NUL-Terminated)             */
/* ========================================================================= */

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} NoesisStr;

static NoesisStr *str_get(int64_t h) {
    return (NoesisStr *)handle_get(h, NOESIS_KIND_STR);
}

int64_t noesis_str_new(const uint8_t *ptr, size_t len) {
    NoesisStr *s = (NoesisStr *)malloc(sizeof(NoesisStr));
    if (s == NULL) {
        return 0;
    }
    size_t alloc_cap = len + 1u;
    uint8_t *buf = (uint8_t *)malloc(alloc_cap);
    if (buf == NULL) {
        free(s);
        return 0;
    }
    if (ptr != NULL && len > 0) {
        memcpy(buf, ptr, len);
    }
    buf[len] = 0;
    s->data = buf;
    s->len = len;
    s->cap = alloc_cap;
    int64_t h = handle_alloc(NOESIS_KIND_STR, s);
    if (h == 0) {
        free(buf);
        free(s);
    }
    return h;
}

int64_t noesis_str_empty(void) {
    return noesis_str_new(NULL, 0);
}

int64_t noesis_str_from_i64(int64_t val) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)val);
    if (n < 0) {
        return noesis_str_empty();
    }
    size_t len = (size_t)n;
    if (len >= sizeof(tmp)) {
        len = sizeof(tmp) - 1u;
    }
    return noesis_str_new((const uint8_t *)tmp, len);
}

int64_t noesis_str_concat(int64_t a, int64_t b) {
    NoesisStr *sa = str_get(a);
    NoesisStr *sb = str_get(b);
    size_t la = sa != NULL ? sa->len : 0u;
    size_t lb = sb != NULL ? sb->len : 0u;
    size_t total = la + lb;

    NoesisStr *out = (NoesisStr *)malloc(sizeof(NoesisStr));
    if (out == NULL) {
        return 0;
    }
    uint8_t *buf = (uint8_t *)malloc(total + 1u);
    if (buf == NULL) {
        free(out);
        return 0;
    }
    if (la > 0) {
        memcpy(buf, sa->data, la);
    }
    if (lb > 0) {
        memcpy(buf + la, sb->data, lb);
    }
    buf[total] = 0;
    out->data = buf;
    out->len = total;
    out->cap = total + 1u;
    int64_t h = handle_alloc(NOESIS_KIND_STR, out);
    if (h == 0) {
        free(buf);
        free(out);
    }
    return h;
}

int64_t noesis_str_slice(int64_t s, int64_t lo, int64_t hi) {
    NoesisStr *str = str_get(s);
    if (str == NULL) {
        return noesis_str_empty();
    }
    int64_t slen = (int64_t)str->len;
    if (lo < 0) {
        lo = 0;
    }
    if (lo > slen) {
        lo = slen;
    }
    if (hi < lo) {
        hi = lo;
    }
    if (hi > slen) {
        hi = slen;
    }
    size_t u_lo = (size_t)lo;
    size_t u_len = (size_t)(hi - lo);
    return noesis_str_new(str->data + u_lo, u_len);
}

int64_t noesis_str_clone(int64_t s) {
    NoesisStr *str = str_get(s);
    if (str == NULL) {
        return noesis_str_empty();
    }
    return noesis_str_new(str->data, str->len);
}

int64_t noesis_str_len(int64_t s) {
    NoesisStr *str = str_get(s);
    return str != NULL ? (int64_t)str->len : 0;
}

int64_t noesis_str_byte_at(int64_t s, int64_t idx) {
    NoesisStr *str = str_get(s);
    if (str == NULL || idx < 0 || (size_t)idx >= str->len) {
        return -1;
    }
    return (int64_t)str->data[(size_t)idx];
}

int64_t noesis_str_eq(int64_t a, int64_t b) {
    NoesisStr *sa = str_get(a);
    NoesisStr *sb = str_get(b);
    if (sa == NULL || sb == NULL) {
        return (sa == NULL && sb == NULL) ? 1 : 0;
    }
    if (sa->len != sb->len) {
        return 0;
    }
    if (sa->len == 0) {
        return 1;
    }
    return memcmp(sa->data, sb->data, sa->len) == 0 ? 1 : 0;
}

int64_t noesis_str_starts_with(int64_t s, int64_t prefix) {
    NoesisStr *str = str_get(s);
    NoesisStr *pre = str_get(prefix);
    if (str == NULL || pre == NULL) {
        return 0;
    }
    if (pre->len > str->len) {
        return 0;
    }
    if (pre->len == 0) {
        return 1;
    }
    return memcmp(str->data, pre->data, pre->len) == 0 ? 1 : 0;
}

int64_t noesis_str_contains(int64_t s, int64_t needle) {
    NoesisStr *str = str_get(s);
    NoesisStr *ndl = str_get(needle);
    if (str == NULL || ndl == NULL) {
        return 0;
    }
    if (ndl->len == 0) {
        return 1;
    }
    if (ndl->len > str->len) {
        return 0;
    }
    size_t limit = str->len - ndl->len;
    for (size_t i = 0; i <= limit; i++) {
        if (str->data[i] == ndl->data[0] && memcmp(str->data + i, ndl->data, ndl->len) == 0) {
            return 1;
        }
    }
    return 0;
}

int64_t noesis_str_to_i64(int64_t s) {
    NoesisStr *str = str_get(s);
    if (str == NULL || str->len == 0) {
        return 0;
    }
    size_t i = 0;
    while (i < str->len && isspace((unsigned char)str->data[i])) {
        i++;
    }
    if (i >= str->len) {
        return 0;
    }
    bool neg = false;
    if (str->data[i] == '-') {
        neg = true;
        i++;
    } else if (str->data[i] == '+') {
        i++;
    }
    if (i >= str->len || !isdigit((unsigned char)str->data[i])) {
        return 0;
    }
    uint64_t acc = 0;
    uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1u) : (uint64_t)INT64_MAX;
    while (i < str->len && isdigit((unsigned char)str->data[i])) {
        uint64_t digit = (uint64_t)(str->data[i] - '0');
        if (acc > (limit - digit) / 10u) {
            return 0;
        }
        acc = acc * 10u + digit;
        i++;
    }
    while (i < str->len && isspace((unsigned char)str->data[i])) {
        i++;
    }
    if (i != str->len) {
        return 0;
    }
    if (neg) {
        if (acc == (uint64_t)INT64_MAX + 1u) {
            return INT64_MIN;
        }
        return -(int64_t)acc;
    }
    return (int64_t)acc;
}

void noesis_str_drop(int64_t s) {
    NoesisStr *str = (NoesisStr *)handle_take(s, NOESIS_KIND_STR);
    if (str == NULL) {
        return;
    }
    free(str->data);
    free(str);
}

/* ========================================================================= */
/* 3. Vec<i64> (Growable Dynamic Array)                                      */
/* ========================================================================= */

typedef struct {
    int64_t *data;
    size_t len;
    size_t cap;
} NoesisVec;

static NoesisVec *vec_get(int64_t h) {
    return (NoesisVec *)handle_get(h, NOESIS_KIND_VEC);
}

int64_t noesis_vec_new(void) {
    NoesisVec *v = (NoesisVec *)calloc(1, sizeof(NoesisVec));
    if (v == NULL) {
        return 0;
    }
    int64_t h = handle_alloc(NOESIS_KIND_VEC, v);
    if (h == 0) {
        free(v);
    }
    return h;
}

void noesis_vec_push(int64_t vh, int64_t elem) {
    NoesisVec *v = vec_get(vh);
    if (v == NULL) {
        return;
    }
    if (v->len == v->cap) {
        size_t new_cap = v->cap == 0 ? 8u : v->cap * 2u;
        int64_t *next = (int64_t *)realloc(v->data, new_cap * sizeof(int64_t));
        if (next == NULL) {
            return;
        }
        v->data = next;
        v->cap = new_cap;
    }
    v->data[v->len++] = elem;
}

int64_t noesis_vec_pop(int64_t vh) {
    NoesisVec *v = vec_get(vh);
    if (v == NULL || v->len == 0) {
        return 0;
    }
    return v->data[--v->len];
}

int64_t noesis_vec_get(int64_t vh, int64_t idx) {
    NoesisVec *v = vec_get(vh);
    if (v == NULL || idx < 0 || (size_t)idx >= v->len) {
        return 0;
    }
    return v->data[(size_t)idx];
}

void noesis_vec_set(int64_t vh, int64_t idx, int64_t elem) {
    NoesisVec *v = vec_get(vh);
    if (v == NULL || idx < 0 || (size_t)idx >= v->len) {
        return;
    }
    v->data[(size_t)idx] = elem;
}

int64_t noesis_vec_len(int64_t vh) {
    NoesisVec *v = vec_get(vh);
    return v != NULL ? (int64_t)v->len : 0;
}

void noesis_vec_drop(int64_t vh) {
    NoesisVec *v = (NoesisVec *)handle_take(vh, NOESIS_KIND_VEC);
    if (v == NULL) {
        return;
    }
    free(v->data);
    free(v);
}

/* ========================================================================= */
/* 4. Map<String, i64> (Open-Addressing Hash Map Keyed by String Content)    */
/* ========================================================================= */

static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

enum {
    MAP_EMPTY = 0,
    MAP_OCCUPIED = 1,
    MAP_TOMBSTONE = 2
};

typedef struct {
    uint8_t *key;
    size_t key_len;
    uint64_t hash;
    int64_t val;
    uint8_t state;
} NoesisMapEntry;

typedef struct {
    NoesisMapEntry *entries;
    size_t cap;
    size_t len;
    size_t used;
} NoesisMap;

static NoesisMap *map_get_ptr(int64_t h) {
    return (NoesisMap *)handle_get(h, NOESIS_KIND_MAP);
}

static bool map_rehash(NoesisMap *m, size_t new_cap) {
    NoesisMapEntry *ne = (NoesisMapEntry *)calloc(new_cap, sizeof(NoesisMapEntry));
    if (ne == NULL) {
        return false;
    }
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < m->cap; i++) {
        if (m->entries[i].state == MAP_OCCUPIED) {
            size_t slot = (size_t)(m->entries[i].hash & mask);
            while (ne[slot].state == MAP_OCCUPIED) {
                slot = (slot + 1u) & mask;
            }
            ne[slot] = m->entries[i];
        }
    }
    free(m->entries);
    m->entries = ne;
    m->cap = new_cap;
    m->used = m->len;
    return true;
}

static NoesisMapEntry *map_find_entry(NoesisMap *m, const uint8_t *key, size_t key_len, uint64_t hash) {
    if (m->cap == 0) {
        return NULL;
    }
    size_t mask = m->cap - 1u;
    size_t slot = (size_t)(hash & mask);
    for (size_t probe = 0; probe < m->cap; probe++) {
        NoesisMapEntry *e = &m->entries[slot];
        if (e->state == MAP_EMPTY) {
            return NULL;
        }
        if (e->state == MAP_OCCUPIED && e->hash == hash && e->key_len == key_len &&
            (key_len == 0 || memcmp(e->key, key, key_len) == 0)) {
            return e;
        }
        slot = (slot + 1u) & mask;
    }
    return NULL;
}

int64_t noesis_map_new(void) {
    NoesisMap *m = (NoesisMap *)calloc(1, sizeof(NoesisMap));
    if (m == NULL) {
        return 0;
    }
    int64_t h = handle_alloc(NOESIS_KIND_MAP, m);
    if (h == 0) {
        free(m);
    }
    return h;
}

void noesis_map_set(int64_t mh, int64_t key_str_h, int64_t val) {
    NoesisMap *m = map_get_ptr(mh);
    NoesisStr *ks = str_get(key_str_h);
    if (m == NULL || ks == NULL) {
        return;
    }
    if (m->cap == 0) {
        if (!map_rehash(m, 16u)) {
            return;
        }
    } else if ((m->used + 1u) * 10u >= m->cap * 7u) {
        size_t next_cap = (m->len * 2u >= m->cap) ? (m->cap * 2u) : m->cap;
        if (!map_rehash(m, next_cap)) {
            return;
        }
    }
    uint64_t hash = fnv1a_64(ks->data, ks->len);
    size_t mask = m->cap - 1u;
    size_t slot = (size_t)(hash & mask);
    size_t first_tomb = SIZE_MAX;

    for (size_t probe = 0; probe < m->cap; probe++) {
        NoesisMapEntry *e = &m->entries[slot];
        if (e->state == MAP_EMPTY) {
            size_t dst = first_tomb != SIZE_MAX ? first_tomb : slot;
            uint8_t *kcopy = (uint8_t *)malloc(ks->len > 0 ? ks->len : 1u);
            if (kcopy == NULL) {
                return;
            }
            if (ks->len > 0) {
                memcpy(kcopy, ks->data, ks->len);
            }
            if (m->entries[dst].state == MAP_EMPTY) {
                m->used += 1u;
            }
            m->entries[dst].key = kcopy;
            m->entries[dst].key_len = ks->len;
            m->entries[dst].hash = hash;
            m->entries[dst].val = val;
            m->entries[dst].state = MAP_OCCUPIED;
            m->len += 1u;
            return;
        }
        if (e->state == MAP_TOMBSTONE) {
            if (first_tomb == SIZE_MAX) {
                first_tomb = slot;
            }
        } else if (e->hash == hash && e->key_len == ks->len &&
                   (ks->len == 0 || memcmp(e->key, ks->data, ks->len) == 0)) {
            e->val = val;
            return;
        }
        slot = (slot + 1u) & mask;
    }
}

int64_t noesis_map_get(int64_t mh, int64_t key_str_h) {
    NoesisMap *m = map_get_ptr(mh);
    NoesisStr *ks = str_get(key_str_h);
    if (m == NULL || ks == NULL) {
        return 0;
    }
    uint64_t hash = fnv1a_64(ks->data, ks->len);
    NoesisMapEntry *e = map_find_entry(m, ks->data, ks->len, hash);
    return e != NULL ? e->val : 0;
}

int64_t noesis_map_has(int64_t mh, int64_t key_str_h) {
    NoesisMap *m = map_get_ptr(mh);
    NoesisStr *ks = str_get(key_str_h);
    if (m == NULL || ks == NULL) {
        return 0;
    }
    uint64_t hash = fnv1a_64(ks->data, ks->len);
    return map_find_entry(m, ks->data, ks->len, hash) != NULL ? 1 : 0;
}

int64_t noesis_map_del(int64_t mh, int64_t key_str_h) {
    NoesisMap *m = map_get_ptr(mh);
    NoesisStr *ks = str_get(key_str_h);
    if (m == NULL || ks == NULL) {
        return 0;
    }
    uint64_t hash = fnv1a_64(ks->data, ks->len);
    NoesisMapEntry *e = map_find_entry(m, ks->data, ks->len, hash);
    if (e == NULL) {
        return 0;
    }
    free(e->key);
    e->key = NULL;
    e->key_len = 0;
    e->val = 0;
    e->state = MAP_TOMBSTONE;
    m->len -= 1u;
    return 1;
}

int64_t noesis_map_len(int64_t mh) {
    NoesisMap *m = map_get_ptr(mh);
    return m != NULL ? (int64_t)m->len : 0;
}

void noesis_map_drop(int64_t mh) {
    NoesisMap *m = (NoesisMap *)handle_take(mh, NOESIS_KIND_MAP);
    if (m == NULL) {
        return;
    }
    for (size_t i = 0; i < m->cap; i++) {
        if (m->entries[i].state == MAP_OCCUPIED) {
            free(m->entries[i].key);
        }
    }
    free(m->entries);
    free(m);
}

/* ========================================================================= */
/* 5. System I/O, Env, FS, Time                                              */
/* ========================================================================= */

void noesis_io_println(int64_t str_h) {
    NoesisStr *s = str_get(str_h);
    if (s != NULL && s->len > 0) {
        (void)fwrite(s->data, 1, s->len, stdout);
    }
    (void)fputc('\n', stdout);
    (void)fflush(stdout);
}

void noesis_io_eprintln(int64_t str_h) {
    NoesisStr *s = str_get(str_h);
    if (s != NULL && s->len > 0) {
        (void)fwrite(s->data, 1, s->len, stderr);
    }
    (void)fputc('\n', stderr);
    (void)fflush(stderr);
}

void noesis_io_print_i64(int64_t v) {
    (void)printf("%lld\n", (long long)v);
    (void)fflush(stdout);
}

int64_t noesis_env_argc(void) {
    return (int64_t)g_argc;
}

int64_t noesis_env_argv(int64_t idx) {
    if (idx < 0 || idx >= (int64_t)g_argc || g_argv == NULL || g_argv[idx] == NULL) {
        return noesis_str_empty();
    }
    const char *arg = g_argv[idx];
    return noesis_str_new((const uint8_t *)arg, strlen(arg));
}

int64_t noesis_env_get(int64_t name_h) {
    NoesisStr *name = str_get(name_h);
    if (name == NULL || name->len == 0) {
        return noesis_str_empty();
    }
    const char *val = getenv((const char *)name->data);
    if (val == NULL) {
        return noesis_str_empty();
    }
    return noesis_str_new((const uint8_t *)val, strlen(val));
}

int64_t noesis_fs_write(int64_t path_h, int64_t data_h) {
    NoesisStr *path = str_get(path_h);
    NoesisStr *data = str_get(data_h);
    if (path == NULL || data == NULL || path->len == 0) {
        return -1;
    }
    FILE *f = fopen((const char *)path->data, "wb");
    if (f == NULL) {
        return -1;
    }
    int64_t rc = 0;
    if (data->len > 0) {
        if (fwrite(data->data, 1, data->len, f) != data->len) {
            rc = -1;
        }
    }
    if (fclose(f) != 0) {
        rc = -1;
    }
    return rc;
}

int64_t noesis_fs_read(int64_t path_h) {
    NoesisStr *path = str_get(path_h);
    if (path == NULL || path->len == 0) {
        return noesis_str_empty();
    }
    FILE *f = fopen((const char *)path->data, "rb");
    if (f == NULL) {
        return noesis_str_empty();
    }
    size_t cap = 4096u;
    size_t len = 0u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (buf == NULL) {
        (void)fclose(f);
        return noesis_str_empty();
    }
    for (;;) {
        if (len == cap) {
            size_t new_cap = cap * 2u;
            uint8_t *next = (uint8_t *)realloc(buf, new_cap);
            if (next == NULL) {
                free(buf);
                (void)fclose(f);
                return noesis_str_empty();
            }
            buf = next;
            cap = new_cap;
        }
        size_t n = fread(buf + len, 1, cap - len, f);
        len += n;
        if (n == 0) {
            break;
        }
    }
    int has_err = ferror(f);
    (void)fclose(f);
    if (has_err) {
        free(buf);
        return noesis_str_empty();
    }
    int64_t res = noesis_str_new(buf, len);
    free(buf);
    return res;
}

int64_t noesis_fs_exists(int64_t path_h) {
    NoesisStr *path = str_get(path_h);
    if (path == NULL || path->len == 0) {
        return 0;
    }
#if !defined(_WIN32)
    struct stat st;
    return stat((const char *)path->data, &st) == 0 ? 1 : 0;
#else
    FILE *f = fopen((const char *)path->data, "rb");
    if (f != NULL) {
        (void)fclose(f);
        return 1;
    }
    return 0;
#endif
}

void noesis_time_sleep_ms(int64_t ms) {
    if (ms <= 0) {
        return;
    }
#if !defined(_WIN32)
    struct timespec req;
    req.tv_sec = (time_t)(ms / 1000);
    req.tv_nsec = (long)((ms % 1000) * 1000000L);
    struct timespec rem;
    while (nanosleep(&req, &rem) == -1 && errno == EINTR) {
        req = rem;
    }
#else
    (void)ms;
#endif
}

int64_t noesis_time_now_ms(void) {
#if !defined(_WIN32)
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) == 0) {
        return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000L);
    }
#endif
    return (int64_t)time(NULL) * 1000;
}

/* ========================================================================= */
/* 6. Persistent ACID CRC32 WAL KV (`NKV1` compatible with `NoesisKv`)       */
/* ========================================================================= */

#define NKV_OP_PUT 1u
#define NKV_OP_DEL 2u
#define NKV_HEADER_LEN 13u

static uint32_t g_crc32_table[256];
static bool g_crc32_init = false;

static void crc32_init_table(void) {
    if (g_crc32_init) {
        return;
    }
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int bit = 0; bit < 8; bit++) {
            if ((c & 1u) != 0u) {
                c = 0xEDB88320u ^ (c >> 1);
            } else {
                c >>= 1;
            }
        }
        g_crc32_table[i] = c;
    }
    g_crc32_init = true;
}

static uint32_t noesis_crc32(const uint8_t *data, size_t len) {
    crc32_init_table();
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc = g_crc32_table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

static uint32_t read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           (((uint32_t)p[1]) << 8) |
           (((uint32_t)p[2]) << 16) |
           (((uint32_t)p[3]) << 24);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

typedef struct {
    uint8_t *key;
    size_t key_len;
    uint8_t *val;
    size_t val_len;
    uint64_t hash;
    uint8_t state;
} NoesisKvEntry;

typedef struct {
    int fd;
    NoesisKvEntry *entries;
    size_t cap;
    size_t len;
    size_t used;
    bool write_poisoned; /* rollback could not be confirmed; reopen before writing */
} NoesisKvStore;

static NoesisKvStore *kv_get_ptr(int64_t h) {
    return (NoesisKvStore *)handle_get(h, NOESIS_KIND_KV);
}

static bool kv_rehash(NoesisKvStore *kv, size_t new_cap) {
    NoesisKvEntry *ne = (NoesisKvEntry *)calloc(new_cap, sizeof(NoesisKvEntry));
    if (ne == NULL) {
        return false;
    }
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->entries[i].state == MAP_OCCUPIED) {
            size_t slot = (size_t)(kv->entries[i].hash & mask);
            while (ne[slot].state == MAP_OCCUPIED) {
                slot = (slot + 1u) & mask;
            }
            ne[slot] = kv->entries[i];
        }
    }
    free(kv->entries);
    kv->entries = ne;
    kv->cap = new_cap;
    kv->used = kv->len;
    return true;
}

static NoesisKvEntry *kv_find(NoesisKvStore *kv, const uint8_t *key, size_t key_len, uint64_t hash) {
    if (kv->cap == 0) {
        return NULL;
    }
    size_t mask = kv->cap - 1u;
    size_t slot = (size_t)(hash & mask);
    for (size_t probe = 0; probe < kv->cap; probe++) {
        NoesisKvEntry *e = &kv->entries[slot];
        if (e->state == MAP_EMPTY) {
            return NULL;
        }
        if (e->state == MAP_OCCUPIED && e->hash == hash && e->key_len == key_len &&
            (key_len == 0 || memcmp(e->key, key, key_len) == 0)) {
            return e;
        }
        slot = (slot + 1u) & mask;
    }
    return NULL;
}

/* Rehash may relocate the table but cannot change its logical contents.
 * Reserve/copy everything needed before attempting the WAL append. */
typedef struct {
    NoesisKvEntry *slot;
    NoesisKvEntry entry;
} KvPreparedPut;

static bool kv_prepare_put(NoesisKvStore *kv, const uint8_t *key, size_t key_len,
                           const uint8_t *val, size_t val_len, KvPreparedPut *p) {
    uint64_t hash = fnv1a_64(key, key_len);
    p->slot = kv_find(kv, key, key_len, hash);
    if (p->slot == NULL) {
        if (kv->cap == 0 || kv->used + 1u >= kv->cap - kv->cap / 3u) {
            size_t cap = kv->cap;
            if (cap == 0) {
                cap = 16u;
            } else if (kv->len >= cap / 2u) {
                if (cap > SIZE_MAX / 2u) return false;
                cap *= 2u;
            }
            if (!kv_rehash(kv, cap)) return false;
        }
        size_t slot = (size_t)hash & (kv->cap - 1u);
        while (kv->entries[slot].state == MAP_OCCUPIED) slot = (slot + 1u) & (kv->cap - 1u);
        p->slot = &kv->entries[slot];
        p->entry.key = (uint8_t *)malloc(key_len ? key_len : 1u);
        if (!p->entry.key) return false;
        if (key_len) memcpy(p->entry.key, key, key_len);
    }
    p->entry.val = (uint8_t *)malloc(val_len ? val_len : 1u);
    if (!p->entry.val) {
        free(p->entry.key);
        return false;
    }
    if (val_len) memcpy(p->entry.val, val, val_len);
    p->entry.hash = hash;
    p->entry.key_len = key_len;
    p->entry.val_len = val_len;
    p->entry.state = MAP_OCCUPIED;
    return true;
}

static void kv_publish_put(NoesisKvStore *kv, KvPreparedPut *p) {
    if (p->slot->state == MAP_OCCUPIED) {
        free(p->slot->val);
        p->entry.key = p->slot->key;
    } else {
        if (p->slot->state == MAP_EMPTY) kv->used++;
        kv->len++;
    }
    *p->slot = p->entry;
}

static int64_t kv_mem_del(NoesisKvStore *kv, const uint8_t *key, size_t key_len) {
    uint64_t hash = fnv1a_64(key, key_len);
    NoesisKvEntry *e = kv_find(kv, key, key_len, hash);
    if (e == NULL) {
        return 0;
    }
    free(e->key);
    free(e->val);
    e->key = NULL;
    e->val = NULL;
    e->key_len = 0;
    e->val_len = 0;
    e->state = MAP_TOMBSTONE;
    kv->len -= 1u;
    return 1;
}

#if !defined(_WIN32)
static bool write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static void ensure_parent_dirs(const char *path) {
    size_t len = strlen(path);
    if (len == 0) {
        return;
    }
    char *copy = (char *)malloc(len + 1u);
    if (copy == NULL) {
        return;
    }
    memcpy(copy, path, len + 1u);
    for (size_t i = 1; i < len; i++) {
        if (copy[i] == '/') {
            copy[i] = '\0';
            (void)mkdir(copy, 0755);
            copy[i] = '/';
        }
    }
    free(copy);
}

static bool kv_append_record(NoesisKvStore *kv, uint8_t op, const uint8_t *key, size_t key_len, const uint8_t *val, size_t val_len) {
    if (key_len > UINT32_MAX || val_len > UINT32_MAX ||
        key_len > SIZE_MAX - NKV_HEADER_LEN - 4u ||
        val_len > SIZE_MAX - NKV_HEADER_LEN - 4u - key_len) {
        return false;
    }
    size_t body_len = NKV_HEADER_LEN + key_len + val_len;
    size_t total_len = body_len + 4u;
    uint8_t *rec = (uint8_t *)malloc(total_len);
    if (rec == NULL) {
        return false;
    }
    rec[0] = 'N';
    rec[1] = 'K';
    rec[2] = 'V';
    rec[3] = '1';
    rec[4] = op;
    write_u32_le(rec + 5, (uint32_t)key_len);
    write_u32_le(rec + 9, (uint32_t)val_len);
    if (key_len > 0) {
        memcpy(rec + NKV_HEADER_LEN, key, key_len);
    }
    if (val_len > 0) {
        memcpy(rec + NKV_HEADER_LEN + key_len, val, val_len);
    }
    uint32_t crc = noesis_crc32(rec, body_len);
    write_u32_le(rec + body_len, crc);

    int fd = kv->fd;
    struct stat st;
    off_t start = lseek(fd, 0, SEEK_CUR);
    if (start < 0 || fstat(fd, &st) != 0 || start != st.st_size) {
        kv->write_poisoned = true;
        free(rec);
        return false;
    }
    bool ok = write_all_fd(fd, rec, total_len) && fsync(fd) == 0;
    free(rec);
    if (!ok) {
        /* A full record may already be visible even though its sync failed.
         * A later acknowledged record must never follow a torn/unknown tail. */
        if (ftruncate(fd, start) != 0 || fsync(fd) != 0 || lseek(fd, start, SEEK_SET) != start) {
            kv->write_poisoned = true;
        }
    }
    return ok;
}
#endif

int64_t noesis_kv_open(int64_t path_h) {
#if defined(_WIN32)
    (void)path_h;
    return 0;
#else
    NoesisStr *path = str_get(path_h);
    if (path == NULL || path->len == 0) {
        return 0;
    }
    ensure_parent_dirs((const char *)path->data);
    int fd = open((const char *)path->data, O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
        return 0;
    }

    NoesisKvStore *kv = (NoesisKvStore *)calloc(1, sizeof(NoesisKvStore));
    if (kv == NULL) {
        (void)close(fd);
        return 0;
    }
    kv->fd = fd;

    struct stat st;
    uint8_t *buf = NULL;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uintmax_t)st.st_size > SIZE_MAX) goto fail;
    size_t extent = (size_t)st.st_size, pos = 0;
    if (extent > 0) {
        buf = (uint8_t *)malloc(extent);
        if (!buf) goto fail;
        for (size_t got = 0; got < extent; ) {
            size_t count = extent - got;
            if (count > (size_t)SSIZE_MAX) count = (size_t)SSIZE_MAX;
            ssize_t n = read(fd, buf + got, count);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) goto fail; /* short read is not a valid torn-tail diagnosis */
            got += (size_t)n;
        }
        while (extent - pos >= NKV_HEADER_LEN + 4u) {
            if (memcmp(buf + pos, "NKV1", 4) != 0) break;
            uint8_t op = buf[pos + 4u];
            size_t klen = read_u32_le(buf + pos + 5u), vlen = read_u32_le(buf + pos + 9u);
            size_t remaining = extent - pos - NKV_HEADER_LEN - 4u;
            if (klen > remaining || vlen > remaining - klen) break;
            size_t body_len = NKV_HEADER_LEN + klen + vlen;
            if (noesis_crc32(buf + pos, body_len) != read_u32_le(buf + pos + body_len)) break;
            const uint8_t *key = buf + pos + NKV_HEADER_LEN;
            if (op == NKV_OP_PUT) {
                KvPreparedPut p = {0};
                if (!kv_prepare_put(kv, key, klen, key + klen, vlen, &p)) goto fail;
                kv_publish_put(kv, &p);
            } else if (op == NKV_OP_DEL) {
                (void)kv_mem_del(kv, key, klen);
            } else {
                break;
            }
            pos += body_len + 4u;
        }
        if (pos < extent && (ftruncate(fd, (off_t)pos) != 0 || fsync(fd) != 0)) goto fail;
    }
    if (lseek(fd, (off_t)pos, SEEK_SET) != (off_t)pos) goto fail;
    int64_t h = handle_alloc(NOESIS_KIND_KV, kv);
    if (!h) goto fail;
    free(buf);
    return h;

fail:
    free(buf);
    (void)close(fd);
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->entries[i].state == MAP_OCCUPIED) {
            free(kv->entries[i].key);
            free(kv->entries[i].val);
        }
    }
    free(kv->entries);
    free(kv);
    return 0;
#endif
}

int64_t noesis_kv_put(int64_t kvh, int64_t key_h, int64_t val_h) {
#if defined(_WIN32)
    (void)kvh;
    (void)key_h;
    (void)val_h;
    return -1;
#else
    NoesisKvStore *kv = kv_get_ptr(kvh);
    NoesisStr *k = str_get(key_h);
    NoesisStr *v = str_get(val_h);
    if (kv == NULL || k == NULL || v == NULL) {
        return -1;
    }
    KvPreparedPut p = {0};
    if (kv->write_poisoned || !kv_prepare_put(kv, k->data, k->len, v->data, v->len, &p)) return -1;
    if (!kv_append_record(kv, NKV_OP_PUT, k->data, k->len, v->data, v->len)) {
        free(p.entry.key);
        free(p.entry.val);
        return -1;
    }
    kv_publish_put(kv, &p);
    return 0;
#endif
}

int64_t noesis_kv_get(int64_t kvh, int64_t key_h) {
    NoesisKvStore *kv = kv_get_ptr(kvh);
    NoesisStr *k = str_get(key_h);
    if (kv == NULL || k == NULL) {
        return 0;
    }
    uint64_t hash = fnv1a_64(k->data, k->len);
    NoesisKvEntry *e = kv_find(kv, k->data, k->len, hash);
    if (e == NULL) {
        return 0;
    }
    return noesis_str_new(e->val, e->val_len);
}

int64_t noesis_kv_has(int64_t kvh, int64_t key_h) {
    NoesisKvStore *kv = kv_get_ptr(kvh);
    NoesisStr *k = str_get(key_h);
    if (kv == NULL || k == NULL) {
        return 0;
    }
    uint64_t hash = fnv1a_64(k->data, k->len);
    return kv_find(kv, k->data, k->len, hash) != NULL ? 1 : 0;
}

int64_t noesis_kv_del(int64_t kvh, int64_t key_h) {
#if defined(_WIN32)
    (void)kvh;
    (void)key_h;
    return 0;
#else
    NoesisKvStore *kv = kv_get_ptr(kvh);
    NoesisStr *k = str_get(key_h);
    if (kv == NULL || k == NULL) {
        return 0;
    }
    if (kv->write_poisoned || !kv_find(kv, k->data, k->len, fnv1a_64(k->data, k->len))) return 0;
    if (!kv_append_record(kv, NKV_OP_DEL, k->data, k->len, NULL, 0u)) return 0;
    return kv_mem_del(kv, k->data, k->len);
#endif
}

int64_t noesis_kv_count(int64_t kvh) {
    NoesisKvStore *kv = kv_get_ptr(kvh);
    return kv != NULL ? (int64_t)kv->len : 0;
}

void noesis_kv_close(int64_t kvh) {
    NoesisKvStore *kv = (NoesisKvStore *)handle_take(kvh, NOESIS_KIND_KV);
    if (kv == NULL) {
        return;
    }
#if !defined(_WIN32)
    if (kv->fd >= 0) {
        (void)fsync(kv->fd);
        (void)close(kv->fd);
    }
#endif
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->entries[i].state == MAP_OCCUPIED) {
            free(kv->entries[i].key);
            free(kv->entries[i].val);
        }
    }
    free(kv->entries);
    free(kv);
}

/* ========================================================================= */
/* 7. Live POSIX HTTP/1.1 Server (`127.0.0.1:<port>`, ephemeral port 0)      */
/* ========================================================================= */

typedef struct {
    int fd;
    uint16_t port;
} NoesisHttpSrv;

typedef struct {
    int client_fd;
    uint8_t *method;
    size_t method_len;
    uint8_t *path;
    size_t path_len;
    uint8_t *body;
    size_t body_len;
} NoesisHttpReq;

#if !defined(_WIN32)
static bool ascii_ieq_prefix(const uint8_t *line, size_t line_len, const char *prefix) {
    size_t plen = strlen(prefix);
    if (line_len < plen) {
        return false;
    }
    for (size_t i = 0; i < plen; i++) {
        if (tolower((unsigned char)line[i]) != tolower((unsigned char)prefix[i])) {
            return false;
        }
    }
    return true;
}

static size_t find_header_end(const uint8_t *buf, size_t len) {
    if (len < 4u) {
        return SIZE_MAX;
    }
    for (size_t i = 0; i + 3u < len; i++) {
        if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n') {
            return i + 4u;
        }
    }
    return SIZE_MAX;
}

static size_t parse_content_length(const uint8_t *hdr, size_t hdr_len) {
    size_t pos = 0;
    while (pos < hdr_len) {
        size_t eol = pos;
        while (eol < hdr_len && hdr[eol] != '\n') {
            eol++;
        }
        size_t line_len = eol - pos;
        if (line_len > 0 && hdr[pos + line_len - 1u] == '\r') {
            line_len--;
        }
        if (ascii_ieq_prefix(hdr + pos, line_len, "content-length:")) {
            size_t i = 15u;
            while (i < line_len && (hdr[pos + i] == ' ' || hdr[pos + i] == '\t')) {
                i++;
            }
            size_t val = 0;
            while (i < line_len && isdigit((unsigned char)hdr[pos + i])) {
                size_t d = (size_t)(hdr[pos + i] - '0');
                if (val > (16u * 1024u * 1024u - d) / 10u) {
                    return 16u * 1024u * 1024u;
                }
                val = val * 10u + d;
                i++;
            }
            return val;
        }
        pos = eol + 1u;
    }
    return 0;
}

static const char *http_reason_phrase(int64_t status) {
    switch (status) {
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}
#endif

int64_t noesis_http_listen(int64_t port) {
#if defined(_WIN32)
    (void)port;
    return 0;
#else
    if (port < 0 || port > 65535) {
        return 0;
    }
    (void)signal(SIGPIPE, SIG_IGN);

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return 0;
    }
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, (socklen_t)sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);

    if (bind(fd, (struct sockaddr *)&addr, (socklen_t)sizeof(addr)) != 0) {
        (void)close(fd);
        return 0;
    }
    if (listen(fd, 128) != 0) {
        (void)close(fd);
        return 0;
    }

    struct sockaddr_in bound;
    socklen_t bound_len = (socklen_t)sizeof(bound);
    memset(&bound, 0, sizeof(bound));
    if (getsockname(fd, (struct sockaddr *)&bound, &bound_len) != 0) {
        (void)close(fd);
        return 0;
    }

    NoesisHttpSrv *srv = (NoesisHttpSrv *)malloc(sizeof(NoesisHttpSrv));
    if (srv == NULL) {
        (void)close(fd);
        return 0;
    }
    srv->fd = fd;
    srv->port = ntohs(bound.sin_port);
    int64_t h = handle_alloc(NOESIS_KIND_HTTP_SRV, srv);
    if (h == 0) {
        (void)close(fd);
        free(srv);
    }
    return h;
#endif
}

int64_t noesis_http_port(int64_t srvh) {
    NoesisHttpSrv *srv = (NoesisHttpSrv *)handle_get(srvh, NOESIS_KIND_HTTP_SRV);
    return srv != NULL ? (int64_t)srv->port : 0;
}

int64_t noesis_http_accept(int64_t srvh) {
#if defined(_WIN32)
    (void)srvh;
    return 0;
#else
    NoesisHttpSrv *srv = (NoesisHttpSrv *)handle_get(srvh, NOESIS_KIND_HTTP_SRV);
    if (srv == NULL || srv->fd < 0) {
        return 0;
    }
    int cfd;
    for (;;) {
        cfd = accept(srv->fd, NULL, NULL);
        if (cfd < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    if (cfd < 0) {
        return 0;
    }

    size_t cap = 4096u;
    size_t len = 0u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (buf == NULL) {
        (void)close(cfd);
        return 0;
    }

    size_t header_end = SIZE_MAX;
    size_t content_len = 0u;
    const size_t max_header = 64u * 1024u;
    const size_t max_total = 16u * 1024u * 1024u + max_header;

    for (;;) {
        if (header_end == SIZE_MAX) {
            header_end = find_header_end(buf, len);
            if (header_end != SIZE_MAX) {
                content_len = parse_content_length(buf, header_end);
                if (header_end + content_len > max_total) {
                    free(buf);
                    (void)close(cfd);
                    return 0;
                }
            } else if (len >= max_header) {
                free(buf);
                (void)close(cfd);
                return 0;
            }
        }
        if (header_end != SIZE_MAX && len >= header_end + content_len) {
            break;
        }
        if (len == cap) {
            size_t new_cap = cap * 2u;
            if (new_cap > max_total) {
                new_cap = max_total;
            }
            if (new_cap <= cap) {
                free(buf);
                (void)close(cfd);
                return 0;
            }
            uint8_t *next = (uint8_t *)realloc(buf, new_cap);
            if (next == NULL) {
                free(buf);
                (void)close(cfd);
                return 0;
            }
            buf = next;
            cap = new_cap;
        }
        ssize_t n = recv(cfd, buf + len, cap - len, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            (void)close(cfd);
            return 0;
        }
        if (n == 0) {
            break;
        }
        len += (size_t)n;
    }

    if (header_end == SIZE_MAX) {
        free(buf);
        (void)close(cfd);
        return 0;
    }

    /* Parse request line: `<METHOD> <PATH> HTTP/1.x\r\n` */
    size_t line_end = 0;
    while (line_end < header_end && buf[line_end] != '\r' && buf[line_end] != '\n') {
        line_end++;
    }
    size_t sp1 = 0;
    while (sp1 < line_end && buf[sp1] != ' ') {
        sp1++;
    }
    size_t sp2 = sp1 + 1u;
    while (sp2 < line_end && buf[sp2] != ' ') {
        sp2++;
    }
    if (sp1 == 0 || sp1 >= line_end || sp2 <= sp1 + 1u) {
        free(buf);
        (void)close(cfd);
        return 0;
    }
    size_t mlen = sp1;
    size_t plen = sp2 - (sp1 + 1u);
    size_t avail_body = len > header_end ? (len - header_end) : 0u;
    size_t blen = avail_body < content_len ? avail_body : content_len;

    NoesisHttpReq *req = (NoesisHttpReq *)calloc(1, sizeof(NoesisHttpReq));
    if (req == NULL) {
        free(buf);
        (void)close(cfd);
        return 0;
    }
    req->client_fd = cfd;
    req->method = (uint8_t *)malloc(mlen + 1u);
    req->path = (uint8_t *)malloc(plen + 1u);
    req->body = (uint8_t *)malloc(blen + 1u);
    if (req->method == NULL || req->path == NULL || req->body == NULL) {
        free(req->method);
        free(req->path);
        free(req->body);
        free(req);
        free(buf);
        (void)close(cfd);
        return 0;
    }
    memcpy(req->method, buf, mlen);
    req->method[mlen] = 0;
    req->method_len = mlen;

    memcpy(req->path, buf + sp1 + 1u, plen);
    req->path[plen] = 0;
    req->path_len = plen;

    if (blen > 0) {
        memcpy(req->body, buf + header_end, blen);
    }
    req->body[blen] = 0;
    req->body_len = blen;
    free(buf);

    int64_t h = handle_alloc(NOESIS_KIND_HTTP_REQ, req);
    if (h == 0) {
        free(req->method);
        free(req->path);
        free(req->body);
        free(req);
        (void)close(cfd);
    }
    return h;
#endif
}

int64_t noesis_http_req_method(int64_t reqh) {
    NoesisHttpReq *req = (NoesisHttpReq *)handle_get(reqh, NOESIS_KIND_HTTP_REQ);
    if (req == NULL) {
        return noesis_str_empty();
    }
    return noesis_str_new(req->method, req->method_len);
}

int64_t noesis_http_req_path(int64_t reqh) {
    NoesisHttpReq *req = (NoesisHttpReq *)handle_get(reqh, NOESIS_KIND_HTTP_REQ);
    if (req == NULL) {
        return noesis_str_empty();
    }
    return noesis_str_new(req->path, req->path_len);
}

int64_t noesis_http_req_body(int64_t reqh) {
    NoesisHttpReq *req = (NoesisHttpReq *)handle_get(reqh, NOESIS_KIND_HTTP_REQ);
    if (req == NULL) {
        return noesis_str_empty();
    }
    return noesis_str_new(req->body, req->body_len);
}

int64_t noesis_http_respond(int64_t reqh, int64_t status, int64_t ctype_h, int64_t body_h) {
#if defined(_WIN32)
    (void)reqh;
    (void)status;
    (void)ctype_h;
    (void)body_h;
    return -1;
#else
    NoesisHttpReq *req = (NoesisHttpReq *)handle_take(reqh, NOESIS_KIND_HTTP_REQ);
    if (req == NULL) {
        return -1;
    }
    NoesisStr *ctype = str_get(ctype_h);
    NoesisStr *body = str_get(body_h);
    const char *ct_str = (ctype != NULL && ctype->len > 0)
                             ? (const char *)ctype->data
                             : "text/plain; charset=utf-8";
    size_t body_len = body != NULL ? body->len : 0u;
    const char *reason = http_reason_phrase(status);

    char hdr[512];
    int hlen = snprintf(
        hdr,
        sizeof(hdr),
        "HTTP/1.1 %lld %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "\r\n",
        (long long)status,
        reason,
        ct_str,
        body_len
    );

    bool ok = false;
    if (hlen > 0 && (size_t)hlen < sizeof(hdr)) {
        ok = write_all_fd(req->client_fd, (const uint8_t *)hdr, (size_t)hlen);
        if (ok && body_len > 0) {
            ok = write_all_fd(req->client_fd, body->data, body_len);
        }
    }

    (void)close(req->client_fd);
    free(req->method);
    free(req->path);
    free(req->body);
    free(req);
    return ok ? 0 : -1;
#endif
}

void noesis_http_close(int64_t srvh) {
    NoesisHttpSrv *srv = (NoesisHttpSrv *)handle_take(srvh, NOESIS_KIND_HTTP_SRV);
    if (srv == NULL) {
        return;
    }
#if !defined(_WIN32)
    if (srv->fd >= 0) {
        (void)close(srv->fd);
    }
#endif
    free(srv);
}
