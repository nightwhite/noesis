/* Qualification only: all paths are synthetic disposable fixtures, all socket
 * checks request creation only (no bind, connect, send or external target). */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char b[256] = {0};
    struct stat s;
    extern char **environ;
    const char *expected[] = {"LANG=C", "LC_ALL=C", "TZ=UTC0",
                              "SOURCE_DATE_EPOCH=1718756837", "TMPDIR=/work"};
    for (size_t i = 0; i < sizeof expected / sizeof *expected; ++i)
        if (!environ[i] || strcmp(environ[i], expected[i])) return 52;
    if (environ[5]) return 52;
    if (argc != 3) return 41;
    if (!getcwd(b, sizeof b) || strcmp(b, "/work")) return 42;
    if (read(0, b, 1) != 1 || b[0] != 'S') return 43;
    int f = open("/r/input", O_RDONLY);
    if (f < 0 || read(f, b, 1) != 1 || b[0] != 'S') return 44;
    close(f);
    if (open(argv[1], O_RDONLY) >= 0 || stat(argv[1], &s) == 0 ||
        access(argv[1], F_OK) == 0 || readlink(argv[2], b, sizeof b) >= 0 ||
        stat("host-cwd-marker", &s) == 0 || stat("/proc/self", &s) == 0) return 45;
    if (open("/r/input", O_WRONLY) >= 0 || unlink("/r/input") == 0 ||
        open("/r/extra", O_CREAT | O_WRONLY, 0600) >= 0) return 46;
    for (int n = 3; n < 256; ++n) {
        errno = 0;
        if (fcntl(n, F_GETFD) != -1 || errno != EBADF) return 47;
    }
    const int families[] = {AF_INET,AF_INET,AF_UNIX};
    const int types[] = {SOCK_STREAM,SOCK_DGRAM,SOCK_STREAM};
    for (int n = 0; n < 3; ++n) {
        errno = 0;
        if (socket(families[n], types[n], 0) >= 0 || errno != EPERM) return 48;
    }
    /* A second, harmless exit-41 executable is visible for reading only. */
    char *const av[] = {"decoy", 0}, *const ev[] = {0};
    errno = 0;
    execve("/r/decoy", av, ev);
    if (errno != EPERM) return 49;
    f = open("commit.tmp", O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (f < 0 || write(f, "F", 1) != 1 || close(f) ||
        rename("commit.tmp", "commit.final") || stat("commit.tmp", &s) == 0)
        return 50;
    f = open("commit.final", O_RDONLY);
    if (f < 0 || read(f, b, 1) != 1 || b[0] != 'F') return 51;
    close(f);
    return 17;
}
