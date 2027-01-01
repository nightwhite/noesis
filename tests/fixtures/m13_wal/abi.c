/* Run: wal_abi commit-results|recovery|allocation TEMP_DIR SHIM.so */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

int64_t noesis_str_new(const uint8_t *, size_t);
int64_t noesis_str_eq(int64_t, int64_t);
int64_t noesis_str_slice(int64_t, int64_t, int64_t);
int64_t noesis_kv_has(int64_t, int64_t);
int64_t noesis_kv_open(int64_t);
int64_t noesis_kv_put(int64_t, int64_t, int64_t);
int64_t noesis_kv_del(int64_t, int64_t);
int64_t noesis_kv_get(int64_t, int64_t);
int64_t noesis_kv_count(int64_t);
void noesis_kv_close(int64_t);

static const char *path, *events;
static const char *old = "old committed bytes", *value = "a new uncommitted test value";
static size_t fail_size;
static int alloc_fired;

/* Only the Cargo fixture's separate runtime object redirects malloc here. */
void *m13_test_malloc(size_t size) {
    if (size == fail_size && size) { fail_size = 0; alloc_fired++; return NULL; }
    return malloc(size);
}
static int64_t str(const char *s) { return noesis_str_new((const uint8_t *)s, strlen(s)); }
static int64_t open_db(void) { return noesis_kv_open(str(path)); }
static int64_t put(int64_t db, const char *k, const char *v) { return noesis_kv_put(db, str(k), str(v)); }
static int64_t del(int64_t db, const char *k) { return noesis_kv_del(db, str(k)); }

static void check(int64_t db, const char *key, const char *expected) {
    int64_t found = noesis_kv_get(db, str(key));
    if (expected) assert(found && noesis_str_eq(found, str(expected)));
    else assert(found == 0);
}
static off_t length(void) {
    struct stat s;
    assert(stat(path, &s) == 0);
    return s.st_size;
}
static void snapshot(unsigned char *buf, size_t size) {
    FILE *f = fopen(path, "rb");
    assert(f && fread(buf, 1, size, f) == size && fclose(f) == 0);
}
static void arm(const char *m) { assert(setenv("M13_WAL_FAULT", m, 1) == 0); }
static void disarm(void) { assert(unsetenv("M13_WAL_FAULT") == 0); }
static void log_is(const char *expected) {
    char buf[32] = {0};
    FILE *f = fopen(events, "rb");
    if (f) { assert(fread(buf, 1, sizeof(buf)-1, f) < sizeof(buf)-1); assert(!fclose(f)); }
    if (strcmp(buf, expected)) {
        fprintf(stderr, "fault events: expected [%s], got [%s]\n", expected, buf);
        exit(1);
    }
}
static void rc_is(const char *op, int64_t rc, int64_t expected) {
    if (rc != expected) {
        fprintf(stderr, "%s: expected %" PRId64 ", got %" PRId64 "\n", op, expected, rc);
        exit(1);
    }
}
static void mutation(const char *op, const char *fault, const char *expected_log) {
    int64_t db = open_db();
    assert(db && put(db, "prefix", "safe") == 0 && put(db, "keep", old) == 0);
    int remove = !strcmp(op, "DELETE"), insert = !strcmp(op, "INSERT");
    int uncertain = !strcmp(fault, "sync-truncate") || !strcmp(fault, "sync-sync");
    int success = !strcmp(fault, "short");
    /* Allocate FFI args before arming a targeted allocation failure. */
    int64_t k = str(insert ? "new" : "keep"), v = str(value);
    off_t before = length();
    unsigned char image[256], observed[256];
    assert(before > 0 && (size_t)before < sizeof(image));
    snapshot(image, (size_t)before);

    arm(fault);
    if (!strcmp(fault, "alloc")) fail_size = strlen(value);
    int64_t rc = remove ? noesis_kv_del(db, k) : noesis_kv_put(db, k, v);
    /* Public result domain: zero is not an acknowledged removal. It does
     * not distinguish absence, known failure and an indeterminate outcome. */
    rc_is(op, rc, remove ? success : (success ? 0 : -1));
    disarm();
    log_is(expected_log);
    if (!strcmp(fault, "alloc")) assert(alloc_fired == 1);

    if (uncertain) {
        off_t stopped = length();
        assert(put(db, "blocked", "x") == -1 && del(db, "keep") == 0 && length() == stopped);
        noesis_kv_close(db);
        db = open_db();
        assert(db);
        check(db, "blocked", NULL);
        /* No assertion about the operation whose rollback failed. */
    } else {
        if (!success) {
            assert(length() == before);
            snapshot(observed, (size_t)before);
            assert(!memcmp(observed, image, (size_t)before));
        }
        const char *keep = success && !insert ? (remove ? NULL : value) : old;
        const char *new_val = success && insert ? value : NULL;
        for (int reopened = 0; reopened < 2; reopened++) {
            check(db, "keep", keep);
            check(db, "new", new_val);
            assert(noesis_kv_count(db) == 1 + !!keep + !!new_val + reopened);
            if (!reopened) {
                /* Must append successfully on the original handle, not after repair at reopen. */
                assert(put(db, "after", "ok") == 0);
                noesis_kv_close(db);
                db = open_db();
                assert(db);
            } else check(db, "after", "ok");
        }
    }
    check(db, "prefix", "safe");
    assert(put(db, "after", "ok") == 0);
    noesis_kv_close(db);
    db = open_db(); assert(db);
    check(db, "after", "ok");
}
static void repair(const char *op, const char *fault, const char *cut) {
    int64_t db = open_db();
    assert(db && put(db, "prefix", old) == 0);
    off_t prefix = length();
    if (!strcmp(op, "DELETE")) assert(del(db, "prefix") == 1);
    else assert(put(db, "tail", value) == 0);
    off_t all = length();
    noesis_kv_close(db);
    off_t torn = !strcmp(cut, "header") ? prefix + 3 : (!strcmp(cut, "payload") ? prefix + 14 : all - 1);
    if (strcmp(fault, "alloc")) assert(truncate(path, torn) == 0);
    arm(fault);
    if (!strcmp(fault, "alloc")) fail_size = strlen(value);
    db = open_db();
    if (strcmp(fault, "healthy")) {
        rc_is("open after failed replay/repair", db, 0);
        disarm();
        if (!strcmp(fault, "alloc")) assert(alloc_fired == 1 && length() == all);
        else log_is(!strcmp(fault, "truncate") ? "T" : "Y");
        db = open_db();
    }
    assert(db);
    check(db, "prefix", old);
    check(db, "tail", !strcmp(fault, "alloc") ? value : NULL);
    assert(put(db, "after", "ok") == 0);
    /* No close: the driver waits for _exit before independently reopening. */
}
/* The old ABI aliases allocation failure with "absent". Characterize the
 * raw API without changing it: the HTTP route must guard these null handles. */
static void read_allocations(void) {
    const char *name = "slice-probe-key";
    const char *route = "/api/kv/slice-probe-key";
    int64_t db = open_db(), key = str(name), req_path = str(route);
    assert(db && key && req_path && put(db, name, old) == 0);
    off_t before = length();
    fail_size = strlen(name) + 1;
    int64_t missing_key = noesis_str_slice(req_path, 8, strlen(route));
    assert(alloc_fired == 1 && missing_key == 0);
    assert(noesis_kv_has(db, missing_key) == 0);
    assert(noesis_kv_del(db, missing_key) == 0);
    assert(noesis_kv_has(db, key) == 1);
    fail_size = strlen(old) + 1;
    assert(noesis_kv_get(db, key) == 0 && alloc_fired == 2);
    assert(noesis_kv_has(db, key) == 1 && length() == before);
    check(db, name, old);
    noesis_kv_close(db);
    db = open_db();
    assert(db);
    check(db, name, old);
    noesis_kv_close(db);
}

static void run(const char *self, const char *shim, const char *stage,
                const char *a, const char *b, const char *c) {
    unlink(path);
    unlink(events);
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        assert(setenv("LD_PRELOAD", shim, 1) == 0);
        execl(self, self, "child", stage, a, b, c, (char *)NULL);
        _exit(127);
    }
    int status;
    assert(waitpid(pid, &status, 0) == pid);
    if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        fprintf(stderr, "FAILED %s %s %s %s (status %d)\n", stage, a, b, c, status);
        exit(1);
    }
}
int main(int argc, char **argv) {
    if (argc == 6 && !strcmp(argv[1], "child")) {
        path = getenv("M13_WAL_PATH"); events = getenv("M13_WAL_EVENTS");
        if (!strcmp(argv[2], "mutation")) mutation(argv[3], argv[4], argv[5]);
        else if (!strcmp(argv[2], "read-allocation")) read_allocations();
        else repair(argv[3], argv[4], argv[5]);
        _exit(0);
    }
    assert(argc == 4);
    char root[4096], dbname[4096], logname[4096];
    assert(snprintf(root, sizeof(root), "%s/case-XXXXXX", argv[2]) < (int)sizeof(root));
    assert(mkdtemp(root));
    assert(snprintf(dbname, sizeof(dbname), "%s/test.nkv", root) < (int)sizeof(dbname));
    assert(snprintf(logname, sizeof(logname), "%s/events", root) < (int)sizeof(logname));
    path = dbname; events = logname;
    assert(setenv("M13_WAL_PATH", path, 1) == 0 && setenv("M13_WAL_EVENTS", events, 1) == 0);
    const char *ops[] = {"DELETE", "OVERWRITE", "INSERT"};
    const char *modes[] = {"full", "short-error", "zero", "sync", "short", "sync-truncate", "sync-sync"};
    const char *logs[] = {"F", "SE", "Z", "Y", "S", "YT", "YY"};
    if (!strcmp(argv[1], "commit-results")) {
        for (size_t i=0; i<3; i++) for (size_t j=0; j<7; j++)
            run(argv[0], argv[3], "mutation", ops[i], modes[j], logs[j]);
    } else if (!strcmp(argv[1], "allocation")) {
        for (size_t i=1; i<3; i++) run(argv[0], argv[3], "mutation", ops[i], "alloc", "");
        run(argv[0], argv[3], "repair", "PUT", "alloc", "none");
    } else if (!strcmp(argv[1], "read-allocation")) {
        run(argv[0], argv[3], "read-allocation", "-", "-", "-");
    } else {
        assert(!strcmp(argv[1], "recovery"));
        const char *cuts[] = {"header","payload","crc"}, *faults[] = {"healthy","truncate","sync"};
        for (size_t i=0; i<2; i++) for (size_t j=0; j<3; j++) for (size_t k=0; k<3; k++) {
            run(argv[0], argv[3], "repair", i ? "PUT" : "DELETE", faults[k], cuts[j]);
            int64_t db = open_db(); assert(db);
            check(db, "prefix", old); check(db, "tail", NULL); check(db, "after", "ok");
            assert(noesis_kv_count(db) == 2);
            noesis_kv_close(db);
        }
    }
    unlink(events);
    assert(unlink(path) == 0 && rmdir(root) == 0);
    printf("wal_abi %s: PASS\n", argv[1]);
    return 0;
}
