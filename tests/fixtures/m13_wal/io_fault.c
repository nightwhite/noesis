/* Linux test child only. Match a regular file's device/inode: never inject
 * errors on HTTP sockets, standard streams or unrelated files. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static unsigned writes, syncs;

static const char *mode(int fd) {
    const char *path = getenv("M13_WAL_PATH"), *fault = getenv("M13_WAL_FAULT");
    struct stat s, target;
    if (!path || !fault || fstat(fd, &s) || !S_ISREG(s.st_mode) ||
        stat(path, &target) || s.st_dev != target.st_dev || s.st_ino != target.st_ino) return "";
    return fault;
}

/* A byte per injection for independent verification in the test. */
static void fired(char event) {
    const char *name = getenv("M13_WAL_EVENTS");
    if (!name) _exit(119);
    int fd = open(name, O_WRONLY | O_APPEND | O_CREAT, 0600);
    if (fd < 0 || syscall(SYS_write, fd, &event, 1) != 1 || close(fd)) _exit(119);
}

ssize_t write(int fd, const void *buf, size_t n) {
    const char *m = mode(fd);
    if (!strcmp(m, "full")) { fired('F'); errno = ENOSPC; return -1; }
    if (!strcmp(m, "zero")) { fired('Z'); return 0; }
    if (!strcmp(m, "short") || !strcmp(m, "short-error")) {
        if (++writes == 1 && n > 1) {
            fired('S');
            return syscall(SYS_write, fd, buf, n / 2);
        }
        if (!strcmp(m, "short-error")) { fired('E'); errno = EIO; return -1; }
    }
    return syscall(SYS_write, fd, buf, n);
}

int fsync(int fd) {
    const char *m = mode(fd);
    if ((!strcmp(m, "sync") || !strcmp(m, "sync-truncate") || !strcmp(m, "sync-sync")) &&
        (++syncs == 1 || !strcmp(m, "sync-sync"))) {
        fired('Y');
        errno = EIO;
        return -1;
    }
    return syscall(SYS_fsync, fd);
}

int ftruncate(int fd, off_t offset) {
    const char *m = mode(fd);
    if (!strcmp(m, "truncate") || !strcmp(m, "sync-truncate")) {
        fired('T');
        errno = EIO;
        return -1;
    }
    return syscall(SYS_ftruncate, fd, offset);
}

/* glibc-only HTTP allocation injection. Arm after the real socket receive,
 * never during startup/replay. The two test requests use distinct lengths so
 * only the key slice or the GET value copy has the selected allocation size.
 * This is a separate process with a test-owned WAL, not a production switch.
 */
#if defined(__GLIBC__)
#include <sys/socket.h>

extern void *__libc_malloc(size_t);
static size_t alloc_size;
static int alloc_done;

ssize_t recv(int fd, void *buf, size_t len, int flags) {
    ssize_t n = recvfrom(fd, buf, len, flags, NULL, NULL);
    if (n > 0 && !alloc_done) {
        const char *fault = getenv("M13_WAL_FAULT"), *path = getenv("M13_WAL_PATH");
        const char *size = getenv("M13_WAL_ALLOC_SIZE");
        struct stat st;
        if (fault && !strcmp(fault, "allocation") && size && path &&
            !stat(path, &st) && S_ISREG(st.st_mode)) {
            alloc_size = (size_t)strtoul(size, NULL, 10);
        }
    }
    return n;
}

void *malloc(size_t n) {
    if (alloc_size && n == alloc_size && !alloc_done) {
        alloc_done = 1;
        alloc_size = 0;
        fired('A');
        errno = ENOMEM;
        return NULL;
    }
    return __libc_malloc(n);
}
#endif
