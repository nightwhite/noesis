#!/usr/bin/env python3
"""Trusted test producer for the experimental, fixed x86-64 SDK. Not a user installer.

Run via test_m13_sealed_profile.sh. No self-issued SDK is a consumer trust anchor.
The approved builder records *its* pin outside the role tree; distribution is separate.
"""

import contextlib
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import urllib.request

TAG = "76caf4176cd7877ad5952737d56da6f515ee4602"
COMMIT = "3b5b5c1ec4a3095ab096dd780e84d7ab81f3d7ff"
RELEASE = "llvmorg-18.1.8"
TARGET = "x86_64-pc-linux-gnu"
ROLES = (
    "clang",
    "lld",
    "crt1.o",
    "crti.o",
    "crtbeginT.o",
    "libgcc.a",
    "libgcc_eh.a",
    "libc.a",
    "crtend.o",
    "crtn.o",
)
HEADER = b"noesis-sealed-llvm-v1\ntarget x86_64-pc-linux-gnu\ncpu x86-64\n"
MIB = 1 << 20
BLOCK = 4096
MAX_VOLUME = 2 << 30
GCC = "/usr/bin/gcc-13"
GXX = "/usr/bin/g++-13"
FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures/m13_sealed_profile"


class Rejected(RuntimeError):
    """Named fail-closed stage; no skips in positive qualification."""


def need(condition, stage, message):
    if not condition:
        raise Rejected(f"{stage}: {message}")


def run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, **kwargs)


def output(*args, **kwargs):
    return run(*args, text=True, stdout=subprocess.PIPE, **kwargs).stdout.strip()


def verify_tag(receipt, annotated, commit):
    obj = receipt.get("object", {})
    sig = receipt.get("verification", {})
    need(
        receipt.get("tag") == RELEASE
        and receipt.get("sha") == annotated == TAG
        and obj.get("type") == "commit"
        and obj.get("sha") == commit == COMMIT
        and sig.get("verified") is True
        and sig.get("reason") == "valid",
        "provenance",
        "expected verified official signed annotated tag and exact commit",
    )


def lock_bytes(rows):
    need(tuple(r[0] for r in rows) == ROLES, "manifest", "role set/order differs")
    result = bytearray(HEADER)
    for name, size, digest in rows:
        need(
            type(size) is int
            and 0 < size <= MAX_VOLUME
            and type(digest) is bytes
            and len(digest) == 32,
            "manifest",
            "size/digest invalid",
        )
        result.extend(f"role {name} {size} sha256 {digest.hex()}\n".encode("ascii"))
    return bytes(result)


def required_volume(sizes):
    total = 128 * MIB
    for size in sizes:
        need(0 < size <= MAX_VOLUME, "capacity", "impossible role length")
        blocks = (size + BLOCK - 1) // BLOCK
        total += (size + 65535) // 65536 * 65536 + MIB
        while blocks > 1:
            blocks = (blocks + 127) // 128
            total += blocks * BLOCK
    return total


def capacity(sizes, volume_bytes, volume_inodes, backing_bytes):
    needed = required_volume(sizes)
    need(
        needed <= min(volume_bytes, MAX_VOLUME)
        and volume_inodes >= len(sizes) + 128
        and backing_bytes >= needed + 256 * MIB,
        "capacity",
        "volume/host/inode reserve insufficient",
    )


@contextlib.contextmanager
def read_regular(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise Rejected(f"regular: unable to open {Path(path).name} ({e.errno})") from e
    try:
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "regular", "type/alias")
        with os.fdopen(fd, "rb", closefd=False) as f:
            yield f
    finally:
        os.close(fd)


def inspect_role(name, f):
    """Inspect exactly this open description. Only static ET_EXEC tools and ET_REL CRTs."""
    f.seek(0)
    if name.endswith(".a"):
        need(f.read(8) == b"!<arch>\n", "archive", "not an ordinary embedded archive")
        return
    head = f.read(64)
    need(len(head) == 64 and head[:7] == b"\x7fELF\x02\x01\x01", "ELF", "not little-endian ELF64")
    typ, machine, version = struct.unpack_from("<HHI", head, 16)
    need(machine == 62 and version == 1, "ELF", "not x86-64")
    if name.endswith(".o"):
        need(typ == 1, "ELF", "startup role is not relocatable")
        return
    phoff = struct.unpack_from("<Q", head, 32)[0]
    ehsize, entsize, count = struct.unpack_from("<HHH", head, 52)
    size = os.fstat(f.fileno()).st_size
    need(
        name in ("clang", "lld")
        and typ == 2
        and ehsize == 64
        and entsize == 56
        and 0 < count <= 1024
        and 64 <= phoff <= size - count * 56,
        "ELF",
        "invalid static executable",
    )
    f.seek(phoff)
    headers = [struct.unpack("<II6Q", f.read(56)) for _ in range(count)]
    need(any(p[0] == 1 and p[1] & 1 for p in headers), "ELF", "missing executable load")
    # This intentionally stricter recipe disallows *all* PT_DYNAMIC, not just DT_NEEDED.
    need(
        all(p[0] not in (2, 3) and p[2] + p[5] <= size for p in headers),
        "ELF",
        "interpreter, dynamic table or invalid load extent",
    )


def descriptor_digest(f):
    """Independent SHA-256 fs-verity v1 descriptor, 4096-byte blocks, empty salt."""
    f.seek(0)
    size = os.fstat(f.fileno()).st_size
    need(size <= MAX_VOLUME, "verity", "file exceeds bounded volume")
    hashes = [
        hashlib.sha256(block.ljust(BLOCK, b"\0")).digest()
        for block in iter(lambda: f.read(BLOCK), b"")
    ]
    while len(hashes) > 1:
        hashes = [
            hashlib.sha256(b"".join(hashes[i : i + 128]).ljust(BLOCK, b"\0")).digest()
            for i in range(0, len(hashes), 128)
        ]
    root = hashes[0] if hashes else bytes(32)
    return hashlib.sha256(struct.pack("<BBBBIQ", 1, 1, 12, 0, 0, size) + root + bytes(208)).digest()


def measure(fd):
    buf = bytearray(68)
    struct.pack_into("=HH", buf, 0, 0, 64)
    try:
        fcntl.ioctl(fd, 0xC0046686, buf, True)
    except OSError as e:
        raise Rejected(f"verity: FS_IOC_MEASURE_VERITY errno {e.errno}") from e
    need(struct.unpack_from("=HH", buf) == (1, 32), "verity", "unexpected algorithm or length")
    return bytes(buf[4:36])


def enable(f, expected):
    arg = struct.pack("=IIIIQIIQ", 1, 1, BLOCK, 0, 0, 0, 0, 0) + bytes(88)
    try:
        fcntl.ioctl(f.fileno(), 0x40806685, arg)
    except OSError as e:
        raise Rejected(f"verity: FS_IOC_ENABLE_VERITY errno {e.errno}") from e
    need(measure(f.fileno()) == expected, "verity", "digest differs from producer")


def review_abi(abi):
    need(4 <= abi <= 8, "provider", f"unreviewed Landlock ABI {abi}")


def seal(source, destination, mode, role=None, expected_sha256=None):
    # Source, digest and contents all come from one trusted-producer FD. A2 re-opens its
    # own consumer FDs and checks the separately retained lock; this is not a receipt cache.
    with read_regular(source) as src:
        if expected_sha256 is not None:
            need(
                hashlib.file_digest(src, "sha256").hexdigest() == expected_sha256,
                "provenance",
                "source bytes differ from trusted input",
            )
        if role:
            inspect_role(role, src)
        expected = descriptor_digest(src)
        src.seek(0)
        with destination.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        # The kernel requires a read-only open FD *and* write permission on the inode
        # for ENABLE_VERITY. Tighten permissions on the same FD only after enrollment.
        destination.chmod(0o600)
        with read_regular(destination) as enrolled:
            enable(enrolled, expected)
            os.fchmod(enrolled.fileno(), mode)
            if expected_sha256 is not None:
                enrolled.seek(0)
                need(
                    hashlib.file_digest(enrolled, "sha256").hexdigest() == expected_sha256,
                    "provenance",
                    "enrolled immutable bytes differ from trusted input",
                )
            if role:
                inspect_role(role, enrolled)
            return os.fstat(enrolled.fileno()).st_size, expected


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def diskfree(directory):
    v = os.statvfs(directory)
    return v.f_frsize * v.f_bavail, v.f_favail


def preflight(root, volume):
    a, b = root / "known.a", root / "known.b"
    a.write_bytes(b"known A" + bytes(9000))
    b.write_bytes(b"known B" + bytes(9000))
    pa, pb = volume / "known.a", volume / "known.b"
    _, ha = seal(a, pa, 0o600)
    _, hb = seal(b, pb, 0o600)
    need(ha != hb, "verity", "substitution control identical")
    with read_regular(pa) as fa, read_regular(pb) as fb:
        fixed = 1234567890000000000

        def fields(f):
            s = os.fstat(f.fileno())
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

        for f, path in ((fa, pa), (fb, pb)):
            # ext4 enrollment may change mtime; normalize the synthetic test fixtures *after*.
            os.utime(f.fileno(), ns=(fixed, fixed))
            try:
                writefd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW)
            except OSError as e:
                need(e.errno == errno.EPERM, "verity", f"expected EPERM, saw {e.errno}")
            else:
                os.close(writefd)
                raise Rejected("verity: sealed fixture writable")
        av, bv = fields(fa), fields(fb)
        need(
            av[0] == bv[0] and av[1] != bv[1] and av[2:] == bv[2:] == (9007, fixed),
            "verity",
            "same-size/mtime independent fixture identity not established",
        )
        os.rename(pa, volume / "held.a")
        os.rename(pb, pa)
        with read_regular(pa) as replacement:
            need(
                fields(fa) == av
                and fields(replacement) == bv
                and measure(fa.fileno()) == ha
                and measure(replacement.fileno()) == hb
                and fa.read(7) == b"known A"
                and replacement.read(7) == b"known B",
                "verity",
                "held/replacement disagreement",
            )
        print(
            "VERITY_FD_PASS",
            "sha256",
            ha.hex(),
            hb.hex(),
            "size/mtime",
            *av[2:],
            "distinct inodes",
            av[1],
            bv[1],
            "EPERM on both",
            flush=True,
        )
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, None, ctypes.c_size_t(0), ctypes.c_uint(1))
    review_abi(abi)
    print("Landlock ABI", abi, "(actual provider probe follows)", flush=True)


def rust_test(name, env):
    cmd = ("cargo", "test", "--locked", "--offline", "--lib", name, "--")
    listed = output(*cmd, "--ignored", "--exact", "--list", env=env)
    need(listed.splitlines().count(name + ": test") == 1, "provider", "exact required test missing")
    proc = subprocess.run(
        [*cmd, "--ignored", "--exact", "--nocapture"],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(proc.stdout, flush=True)
    need(
        proc.returncode == 0
        and re.search(r"(?m)^test result: ok\. 1 passed; 0 failed; 0 ignored;", proc.stdout),
        "provider",
        "actual exact qualified test did not run and pass",
    )


def proof_of_origin(src):
    url = "https://api.github.com/repos/llvm/llvm-project/git/tags/" + TAG
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"}), timeout=30
    ) as response:
        need(response.geturl() == url, "provenance", "unexpected tag API redirect")
        data = response.read(65537)
    need(len(data) <= 65536, "provenance", "oversized tag response")
    receipt = json.loads(data)
    verify_tag(receipt, TAG, COMMIT)
    # Fetch the official Git object graph, not a release binary or unpinned tarball.
    run("git", "init", "-q", src)
    env = dict(
        os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null"
    )
    git = ("git", "-C", src, "-c", "credential.helper=", "-c", "transfer.fsckObjects=true")
    run(
        *git,
        "fetch",
        "--no-recurse-submodules",
        "--depth=1",
        "https://github.com/llvm/llvm-project.git",
        f"refs/tags/{RELEASE}:refs/tags/{RELEASE}",
        env=env,
        timeout=480,
    )
    verify_tag(
        receipt,
        output(*git, "rev-parse", f"refs/tags/{RELEASE}", env=env),
        output(*git, "rev-parse", f"refs/tags/{RELEASE}^{{commit}}", env=env),
    )
    run(*git, "-c", "advice.detachedHead=false", "checkout", "--detach", COMMIT, env=env)
    need(output(*git, "rev-parse", "HEAD", env=env) == COMMIT, "provenance", "checkout mismatch")
    print(
        "SOURCE_VERIFIED official HTTPS GitHub signed-tag API (not local GPG)",
        TAG,
        COMMIT,
        flush=True,
    )


SNAPSHOT = "https://snapshot.ubuntu.com/ubuntu/20261129T000000Z/"


def package_pin(package, version):
    # These exact artifact hashes came from the authenticated, frozen, image-date
    # Ubuntu Packages index. Do not negotiate versions against the running host.
    name = package.removesuffix(":amd64")
    pins = json.loads((FIXTURES / "ubuntu-packages-v1.json").read_bytes())
    pin = pins["packages"].get(name)
    need(pin and pin["version"] == version, "provenance", f"unapproved package {package}={version}")
    return pin


def verify_package_bytes(path, pin):
    need(
        path.stat().st_size == pin["bytes"] and sha256(path) == pin["sha256"],
        "provenance",
        "download differs from approved snapshot artifact",
    )


def producer_inputs(root):
    """Match exact host files to preapproved Ubuntu image-date archive artifacts.
    No apt install/upgrade, system index write, maintainer hook, or host change.
    This attests enumerated inputs, not the entire bootstrap/build host.
    """
    need(
        output(GCC, "-dumpfullversion") == output(GXX, "-dumpfullversion") == "13.3.0"
        and output("getconf", "GNU_LIBC_VERSION") == "glibc 2.39",
        "provenance",
        "unsupported GCC/glibc",
    )
    work = root / "ubuntu-provenance"
    work.mkdir()
    packages = {}
    paths = {}

    def attest(path):
        path = Path(path).resolve(strict=True)
        if path in paths:
            return paths[path]
        # Debian usrmerge may register the original /bin or /lib spelling.
        names = [str(path)]
        if str(path).startswith(("/usr/bin/", "/usr/lib/")):
            names.append(str(path)[4:])
        for loc in names:
            cp = subprocess.run(["dpkg-query", "-S", loc], capture_output=True, text=True)
            if cp.returncode == 0:
                break
        need(
            cp.returncode == 0 and len(cp.stdout.splitlines()) == 1,
            "provenance",
            "ambiguous package owner",
        )
        package = cp.stdout.strip().rsplit(": ", 1)[0]
        need(
            re.fullmatch(r"[a-z0-9][a-z0-9+.-]*(?::amd64)?", package),
            "provenance",
            "invalid package",
        )
        if package not in packages:
            version = output("dpkg-query", "-W", "-f=${Version}", package)
            exact = package + "=" + version
            pin = package_pin(package, version)
            pdir = work / package
            pdir.mkdir()
            archive = pdir / "package.deb"
            run(
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-time",
                "240",
                "--max-filesize",
                pin["bytes"],
                "--output",
                archive,
                SNAPSHOT + pin["file"],
            )
            verify_package_bytes(archive, pin)
            pristine = pdir / "contents"
            run("dpkg-deb", "-x", archive, pristine)
            packages[package] = pristine
            print("UBUNTU_PINNED_PACKAGE", exact, "sha256", pin["sha256"], flush=True)
        pristine = packages[package] / loc.lstrip("/")
        actual = sha256(path)
        need(
            pristine.is_file() and not pristine.is_symlink() and sha256(pristine) == actual,
            "provenance",
            "installed file differs from authenticated package: " + loc,
        )
        print("PRODUCER_INPUT", loc, "sha256", actual, flush=True)
        paths[path] = actual
        return actual

    startup = {}
    for name in ROLES[2:]:
        p = Path(output(GCC, "-print-file-name=" + name))
        need(
            p.is_absolute() and p.name == name and not p.is_symlink(),
            "provenance",
            "unexpected CRT/archive source",
        )
        p = p.resolve(strict=True)
        startup[name] = (p, attest(p))
    for tool in [
        GCC,
        GXX,
        "/usr/lib/x86_64-linux-gnu/libc.so.6",
        "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        shutil.which("as"),
        shutil.which("ld"),
        output(GCC, "-print-prog-name=cc1"),
        output(GXX, "-print-prog-name=cc1plus"),
        output(GCC, "-print-prog-name=collect2"),
        output(GXX, "-print-file-name=libstdc++.a"),
    ]:
        attest(tool)
    for name in ("cmake", "ninja", "git", "rustc", "cargo"):
        p = Path(shutil.which(name)).resolve(strict=True)
        print(
            "BUILD_HOST_TOOL",
            name,
            output(name, "--version").splitlines()[0],
            "sha256",
            sha256(p),
            flush=True,
        )
    return startup


CMAKE_OPTIONS = (
    "-DCMAKE_BUILD_TYPE=Release",
    f"-DCMAKE_C_COMPILER={GCC}",
    f"-DCMAKE_CXX_COMPILER={GXX}",
    "-DLLVM_ENABLE_PROJECTS=clang;lld",
    "-DLLVM_TARGETS_TO_BUILD=X86",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DLLVM_BUILD_LLVM_DYLIB=OFF",
    "-DLLVM_LINK_LLVM_DYLIB=OFF",
    "-DCLANG_LINK_CLANG_DYLIB=OFF",
    "-DCMAKE_EXE_LINKER_FLAGS=-static",
    "-DLLVM_ENABLE_ZLIB=OFF",
    "-DLLVM_ENABLE_ZSTD=OFF",
    "-DLLVM_ENABLE_TERMINFO=OFF",
    "-DLLVM_ENABLE_LIBXML2=OFF",
    "-DLLVM_ENABLE_LIBEDIT=OFF",
    "-DLLVM_ENABLE_BINDINGS=OFF",
    "-DLLVM_ENABLE_THREADS=OFF",
    "-DLLVM_INCLUDE_TESTS=OFF",
    "-DLLVM_INCLUDE_EXAMPLES=OFF",
    "-DLLVM_INCLUDE_BENCHMARKS=OFF",
    "-DLLVM_INCLUDE_DOCS=OFF",
    "-DCLANG_INCLUDE_TESTS=OFF",
    "-DLLD_INCLUDE_TESTS=OFF",
    "-DLLVM_PARALLEL_LINK_JOBS=1",
    "-DLLVM_PARALLEL_COMPILE_JOBS=3",
)


def build_tools(root, startup):
    sources = root / "llvm-src"
    build = root / "llvm-build"
    need(diskfree(root)[0] >= 12 << 30, "capacity", "less than 12 GiB before source acquisition")
    proof_of_origin(sources)
    need(diskfree(root)[0] >= 8 << 30, "capacity", "less than 8 GiB before build")
    print("CMAKE_FLAGS", *CMAKE_OPTIONS, flush=True)
    run("cmake", "-S", sources / "llvm", "-B", build, "-G", "Ninja", *CMAKE_OPTIONS)
    with (root / "llvm-build.log").open("xb") as log:
        result = subprocess.run(
            [
                "timeout",
                "--signal=TERM",
                "--kill-after=30s",
                "70m",
                "cmake",
                "--build",
                str(build),
                "--target",
                "clang",
                "lld",
                "--parallel",
                "3",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    run("tail", "-n", "25", root / "llvm-build.log")
    need(result.returncode == 0, "build", f"static LLVM build exit {result.returncode}")
    out = build / "bin"
    # CMake normally makes clang -> clang-18; never accept an arbitrary symlink as a role.
    clang = out / "clang"
    if clang.is_symlink():
        need(os.readlink(clang) == "clang-18", "build", "unexpected clang symlink")
        clang = out / "clang-18"
    lld = out / "lld"
    sources = {"clang": clang, "lld": lld}
    for name, path in sources.items():
        with read_regular(path) as f:
            inspect_role(name, f)
    # Do not execute new tools in an ambient process for a version banner. CMake
    # writes the version header from the already authenticated source revision.
    version = (build / "include/llvm/Config/llvm-config.h").read_text()
    need(
        re.search(r'^#define LLVM_VERSION_STRING "18\.1\.8"$', version, re.M),
        "build",
        "configured LLVM version differs from pinned source",
    )
    tool_hashes = {role: sha256(path) for role, path in sources.items()}
    for role, digest in tool_hashes.items():
        print("STATIC_TOOL", role, "sha256", digest, flush=True)
    for name, (path, expected) in startup.items():
        sources[name] = path
        tool_hashes[name] = expected
    return sources, tool_hashes


def issue(root, volume, emit, folder, sources, trusted_sha256=None, synthetic=False):
    dest = volume / folder
    dest.mkdir(mode=0o700)
    need(tuple(sources) == ROLES, "manifest", "source roles/order differ")
    need(
        synthetic or trusted_sha256 is not None and tuple(trusted_sha256) == ROLES,
        "manifest",
        "missing trusted role byte digests",
    )
    sizes = [p.lstat().st_size for p in sources.values()]
    available, inodes = diskfree(dest)
    capacity(sizes, available, inodes, diskfree(root)[0])
    print(
        "ROLE_CAPACITY",
        folder,
        "bytes",
        sum(sizes),
        "with reserve",
        required_volume(sizes),
        "free",
        available,
        "inodes",
        inodes,
        flush=True,
    )
    rows = []
    for name, src in sources.items():
        path = dest / name
        size, expected = seal(
            src,
            path,
            0o555 if name in ROLES[:2] else 0o444,
            None if synthetic else name,
            None if synthetic else trusted_sha256[name],
        )
        if synthetic:
            fixed = 1234567890000000000
            os.utime(path, ns=(fixed, fixed))
        print("ROLE", folder, name, size, "verity_sha256", expected.hex(), flush=True)
        rows.append((name, size, expected))
    receipt = lock_bytes(rows)
    retained = root / (folder + ".operator.lock")
    with retained.open("xb") as f:
        f.write(receipt)
    retained.chmod(0o400)
    # Hash *outside* SDK and before writing the local copy. Never authorize using a local hash.
    pin = output(emit, "hash", retained)
    need(re.fullmatch(r"[a-f0-9]{64}", pin), "manifest", "invalid producer lock hash")
    local = dest / "profile.lock"
    with local.open("xb") as f:
        f.write(receipt)
    local.chmod(0o444)
    wrong = root / (folder + ".wrong.lock")
    wrong.write_bytes(receipt + b"\n")
    need(
        output(emit, "hash", local) == pin and output(emit, "hash", wrong) != pin,
        "manifest",
        "wrong lock control",
    )
    print("INDEPENDENT_OPERATOR_TEST_PIN", folder, pin, flush=True)
    return pin + ":" + str(dest)


def harness(root):
    repo = FIXTURES.parents[2]
    os.chdir(repo)
    volume = root / "volume"
    need(
        os.getuid() != 0
        and os.environ.get("NOESIS_M13_DISPOSABLE") == "1"
        and os.environ.get("GITHUB_ACTIONS") == "true"
        and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"
        and os.environ.get("GITHUB_REPOSITORY") == "nightwhite/noesis"
        and os.environ.get("GITHUB_EVENT_NAME") == "push"
        and os.environ.get("GITHUB_RUN_ATTEMPT") == "1"
        and os.environ.get("GITHUB_REF", "").startswith("refs/heads/dot/")
        and os.environ.get("ImageOS") == "ubuntu24"
        and os.uname().machine == "x86_64"
        and root.parent == Path(os.environ["RUNNER_TEMP"]).resolve()
        and root.name.startswith("noesis-131.")
        and os.path.ismount(volume),
        "disposable",
        "unsupported input or host",
    )
    preflight(root, volume)
    exercise(root, volume)


def exercise(root, volume, existing=None):
    os.chdir(FIXTURES.parents[2])
    scratch = volume / "scratch"
    scratch.mkdir(mode=0o700)
    target = root / "noesis-target"
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        CARGO_INCREMENTAL="0",
        CARGO_PROFILE_DEV_DEBUG="0",
        CARGO_PROFILE_TEST_DEBUG="0",
        CARGO_NET_OFFLINE="true",
        RUSTUP_AUTO_INSTALL="0",
        CARGO_BUILD_JOBS="2",
        NOESIS_SEALED_SCRATCH=str(scratch),
    )
    rust_test("nir::llvm::sealed::runner::tests::qualification_controls", env)
    print("PREFLIGHT_PASS: actual restricted probe and verity; SDK not qualified yet", flush=True)
    # No large network acquisition or LLVM build before BOTH actual positive controls above.
    run("cargo", "build", "--locked", "--offline", "--lib", env=env)
    emit = root / "emit"
    run(
        "rustc",
        "--edition",
        "2021",
        FIXTURES / "emit.rs",
        "--extern",
        f"noesis={target}/debug/libnoesis.rlib",
        "-L",
        f"dependency={target}/debug/deps",
        "-o",
        emit,
        env=env,
    )
    if existing is None:
        sources, trusted = build_tools(root, producer_inputs(root))
        env["NOESIS_SEALED_PROFILE"] = issue(root, volume, emit, "sdk", sources, trusted)
    else:
        env["NOESIS_SEALED_PROFILE"] = existing
    for code, var in (("main", "NOESIS_SEALED_IR17"), ("edit", "NOESIS_SEALED_IR29")):
        ll = root / (code + ".ll")
        run(emit, FIXTURES / (code + ".noe"), ll)
        env[var] = str(ll)
    # Dedicated non-tool fixtures only for held-FD replacement. Never fed to the compiler.
    for side in ("A", "B"):
        pool = root / ("synthetic-" + side)
        pool.mkdir()
        for i, name in enumerate(ROLES):
            (pool / name).write_bytes(bytes([65 + i + (side == "B")]) + bytes(9006))
        env["NOESIS_M13_SWAP_" + side] = issue(
            root, volume, emit, "swap-" + side, {n: pool / n for n in ROLES}, synthetic=True
        )
    rust_test("nir::llvm::sealed::roles::tests::qualified_held_fd_replacement", env)
    rust_test("nir::llvm::sealed::runner::tests::qualification_tools", env)
    print(
        "SDK_CONTROL_PASS: qualified exact fixture; no general SDK, product or performance claim.",
        flush=True,
    )

    return env["NOESIS_SEALED_PROFILE"]


def publish_files(source, dest, trusted, pin, receipts):
    """Finalize files only. Caller must separately pass all real gates and verify the external pin."""
    with read_regular(source / "profile.lock") as local, read_regular(trusted) as retained:
        need(
            os.fstat(retained.fileno()).st_size <= 65536
            and os.fstat(local.fileno()).st_size == os.fstat(retained.fileno()).st_size
            and local.read() == retained.read(),
            "provisioning",
            "lock differs from independently retained bytes",
        )
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(source), -100, os.fsencode(dest), 1) != 0:
        raise Rejected(
            f"provisioning: publish candidate without overwrite: errno {ctypes.get_errno()}"
        )
    # Never overwrite an operator file. The presence of qualified.pin, issued last,
    # is the completion marker; a partially written SDK/receipt alone is not authority.
    os.link(trusted, receipts / "operator.lock")
    with tempfile.NamedTemporaryFile(dir=receipts) as f:
        f.write(pin.encode("ascii") + b"\n")
        f.flush()
        os.fchmod(f.fileno(), 0o400)
        os.link(f.name, receipts / "qualified.pin")


def provision_local(sdk_parent, receipts):
    """Explicit provisioning only: existing owner-private directories, never mount/install."""
    sdk_parent, receipts = Path(sdk_parent), Path(receipts)
    for path in (sdk_parent, receipts):
        need(
            path.is_absolute()
            and path.resolve(strict=True) == path
            and path.is_dir()
            and path.stat().st_uid == os.getuid()
            and not path.stat().st_mode & 0o077
            and not any(path.iterdir()),
            "provisioning",
            "require two existing empty owner-private directories",
        )
    need(
        sdk_parent != receipts
        and sdk_parent not in receipts.parents
        and receipts not in sdk_parent.parents,
        "provisioning",
        "SDK and retained trust directory must be disjoint",
    )
    need(
        os.getuid() != 0
        and os.uname().machine == "x86_64"
        and output("findmnt", "-n", "-T", sdk_parent, "-o", "FSTYPE") == "ext4",
        "provisioning",
        "requires unprivileged Linux x64 and an existing compatible ext4 filesystem",
    )
    # Candidate + temporary profiles stay private until all three real gates have passed.
    # Rename only our own staging dir; never overwrite a preexisting file or directory.
    with (
        tempfile.TemporaryDirectory(prefix=".build-", dir=receipts) as tmp,
        tempfile.TemporaryDirectory(prefix=".candidate-", dir=sdk_parent) as stage,
    ):
        root, volume = Path(tmp), Path(stage)
        preflight(root, volume)
        spec = exercise(root, volume)
        pin, _, source = spec.partition(":")
        need(Path(source) == volume / "sdk", "provisioning", "unexpected candidate location")
        need(
            output(root / "emit", "hash", root / "sdk.operator.lock") == pin,
            "provisioning",
            "independently retained lock changed",
        )
        dest = sdk_parent / "sdk"
        publish_files(Path(source), dest, root / "sdk.operator.lock", pin, receipts)
        print(
            "OPERATOR_QUALIFIED",
            pin + ":" + str(dest),
            "retain",
            receipts / "qualified.pin",
            flush=True,
        )


def existing_sdk(spec, scratch_parent):
    pin, sep, location = spec.partition(":")
    need(
        sep
        and re.fullmatch(r"[a-f0-9]{64}", pin)
        and location.startswith("/")
        and "\x00" not in location,
        "manifest",
        "expected independently supplied pin:absolute_root",
    )
    path = Path(scratch_parent)
    need(
        os.getuid() != 0
        and os.uname().machine == "x86_64"
        and path.is_absolute()
        and path.resolve(strict=True) == path
        and path.is_dir()
        and path.stat().st_uid == os.getuid()
        and path.stat().st_mode & 0o077 == 0,
        "provider",
        "scratch must be an existing owner-private directory",
    )
    # Use separate temporary build backing (Rust outputs may exceed the small verity volume).
    # Both contexts were created by this invocation only. Nothing inside the operator SDK is modified.
    with (
        tempfile.TemporaryDirectory(prefix="noesis-131-op.") as tmp,
        tempfile.TemporaryDirectory(prefix="noesis-131-test.", dir=path) as scratch,
    ):
        root = Path(tmp)
        preflight(root, Path(scratch))
        exercise(root, Path(scratch), spec)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 4 and sys.argv[1] == "--provision-local":
            provision_local(sys.argv[2], sys.argv[3])
        elif len(sys.argv) == 4 and sys.argv[1] == "--existing-sdk":
            existing_sdk(sys.argv[2], sys.argv[3])
        else:
            need(len(sys.argv) == 2, "disposable", "requires private job directory")
            harness(Path(sys.argv[1]).resolve(strict=True))
    except (Rejected, OSError, ValueError, subprocess.SubprocessError) as exc:
        print("BLOCKED:", exc, file=sys.stderr)
        sys.exit(1)
