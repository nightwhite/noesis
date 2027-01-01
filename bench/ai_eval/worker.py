"""Linux x86-64 sandbox for the paired pilot. Never fall back to a host process."""
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import re
import selectors
import signal
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
BUILD_TIME, CASE_TIME = 30, 5
BINARY_LIMIT = 8 << 20


@dataclass
class Receipt:
    rc: int
    out: bytes
    err: bytes
    timeout: bool = False
    overflow: bool = False
    ready: bool = False


ISOLATED = b'isolated-v1\n'
READY = b'ready-v1\n'


def bounded(argv, data, seconds, limit, case_seconds=None):
    """One disposable worker; if requested, withhold input until trusted readiness.

    The preparation clock covers namespace setup and adapter compilation/JIT.
    The separate execution clock starts when both markers arrive on stderr.
    Only then can the worker receive the current case. Both output streams and
    the input pipe are serviced nonblockingly under the external wall deadline.
    """
    with tempfile.TemporaryFile() as inp, selectors.DefaultSelector() as sel:
        if case_seconds is None:
            inp.write(data)
            inp.seek(0)
        p = subprocess.Popen(
            argv, stdin=inp if case_seconds is None else subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'}, start_new_session=True)
        streams = [bytearray(), bytearray()]
        timeout = overflow = ready = False
        offset = 0
        deadline = time.monotonic() + seconds
        try:
            for i, stream in enumerate((p.stdout, p.stderr)):
                sel.register(stream, selectors.EVENT_READ, i)
            while sel.get_map():
                dt = deadline - time.monotonic()
                if dt <= 0:
                    timeout = True
                    break
                for key, _ in sel.select(dt):
                    if key.data == 2:
                        try:
                            offset += os.write(key.fd, data[offset:offset + 16384])
                        except BlockingIOError:
                            continue
                        except BrokenPipeError:
                            offset = len(data)
                        if offset == len(data):
                            sel.unregister(p.stdin)
                            p.stdin.close()
                        continue
                    buf = os.read(key.fd, 16384)
                    if not buf:
                        sel.unregister(key.fileobj)
                    elif sum(map(len, streams)) + len(buf) > limit:
                        overflow = True
                        break
                    else:
                        streams[key.data].extend(buf)
                    if (case_seconds is not None and not ready
                            and streams[1].startswith(ISOLATED + READY)):
                        ready = True
                        deadline = time.monotonic() + case_seconds
                        if data:
                            os.set_blocking(p.stdin.fileno(), False)
                            sel.register(p.stdin, selectors.EVENT_WRITE, 2)
                        else:
                            p.stdin.close()
                if overflow:
                    break
            if not (overflow or timeout):
                try:
                    p.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    timeout = True
        finally:
            if p.returncode is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            p.wait(timeout=5)
            if p.stdin:
                p.stdin.close()
            p.stdout.close()
            p.stderr.close()
    return Receipt(p.returncode, *map(bytes, streams), timeout, overflow, ready)


def compile_status(r):
    if r.timeout:
        return 'timeout', 'not_applicable'
    if r.overflow or (r.rc in (64,65) and r.out):
        return 'invalid_output', 'not_applicable'
    if r.rc in (64,65):
        return ('static_reject' if r.rc == 64 else 'entry_mismatch',
                'present' if r.err.strip() else 'missing')
    if r.rc == 70:
        return 'infrastructure_error', 'not_applicable'
    return ('crash' if r.rc else 'pass'), 'not_applicable'


# This trusted guard executes before any compiler or candidate in every invocation.
GATE = r'''
set -eu
for kind in net user pid mnt; do
    current=$(/bin/readlink "/proc/self/ns/$kind") || exit 70
    [ -n "$current" ] && [ -n "$1" ] && [ "$current" != "$1" ] || exit 70
    shift
done
while read -r iface rest; do
    case "$iface" in Inter-*|face|lo:) ;; *) exit 70;; esac
done </proc/net/dev
caps= nnp= uid=
while read -r k v rest; do
  case "$k" in CapEff:) caps=$v;; NoNewPrivs:) nnp=$v;; Uid:) uid=$v;; esac
done </proc/self/status
[ "$caps:$nnp:$uid" = '0000000000000000:1:1000' ] || exit 70
printf 'isolated-v1\n' >&2
exec "$@"
'''


class Sandbox:
    def __init__(self, language):
        if (platform.system(), platform.machine()) != ('Linux','x86_64'):
            raise OSError('unsupported host')
        self.binds = {}
        for src, dst in [('/bin/sh','/bin/sh'),('/usr/bin/readlink','/bin/readlink'),
                         ('/usr/bin/prlimit','/bin/prlimit'),
                         ('/lib64/ld-linux-x86-64.so.2','/lib64/ld-linux-x86-64.so.2')]:
            self.bind(src,dst)
        multi = Path('/usr/lib/x86_64-linux-gnu')
        libs = ['libc.so.6','libm.so.6','libgcc_s.so.1','libstdc++.so.6',
                'libdl.so.2','libpthread.so.0','librt.so.1','libsmartcols.so.1']
        if language == 'rust':
            # Never invoke rustup/host tools to discover paths: rustup may auto-install.
            configured = os.environ.get('AI_EVAL_RUST_SYSROOT')
            if configured:
                root = Path(configured).resolve(strict=True)
            else:
                driver = shutil.which('rustc')
                if not driver:
                    raise OSError('no installed Rust toolchain')
                root = Path(driver).resolve(strict=True).parent.parent
            self.bind(root/'bin/rustc','/rust/bin/rustc')
            for lib in (root/'lib').glob('*.so*'):
                self.bind(lib,'/rust/lib/'+lib.name)
            triple = 'lib/rustlib/x86_64-unknown-linux-gnu/lib'
            self.bind(root/triple,'/rust/'+triple)
            self.bind('/usr/bin/cc','/usr/bin/cc')
            self.bind('/usr/bin/ld','/bin/ld')
            self.bind('/bin/cat','/bin/cat')
            cc = Path('/usr/bin/cc').resolve(strict=True)
            version = re.fullmatch(r'(?:x86_64-linux-gnu-)?gcc-(\d+)', cc.name)
            if not version:
                raise OSError('expected Debian-style GCC toolchain')
            gccroot = Path('/usr/lib/gcc/x86_64-linux-gnu') / version[1]
            self.bind(gccroot,str(gccroot))
            collect = Path('/usr/libexec/gcc/x86_64-linux-gnu') / version[1] / 'collect2'
            if not collect.is_file():
                collect = gccroot / 'collect2'
            self.bind(collect,str(collect))
            plugin = collect.with_name('liblto_plugin.so')
            if plugin.is_file():
                self.bind(plugin,str(plugin))
            libs += ['*crt*.o','libc.so','libc_nonshared.a','libm.so','libmvec.so*',
                     'libdl.a','libpthread.a','librt.a','libutil.a','libgcc_s.so*',
                     'ld-linux-x86-64.so.2','libbfd-*-system.so','libctf.so*',
                     'libsframe.so*','libz.so*','libzstd.so*','libjansson.so*']
        else:
            base = Path(os.environ.get('CARGO_TARGET_DIR',ROOT/'target'))
            self.bind(os.environ.get('AI_EVAL_NOESIS_WORKER',base/'debug/examples/ai_eval_noesis_worker'),'/noesis')
        for pattern in libs:
            for f in multi.glob(pattern):
                self.bind(f,str(f))

    def bind(self, src, dst):
        self.binds[dst] = str(Path(src).resolve(strict=True))

    def run(self, command, files=None, data=b'', seconds=BUILD_TIME, limit=65536, *, case_seconds=None):
        ns = [os.readlink('/proc/self/ns/'+k) for k in ('net','user','pid','mnt')]
        opts = ['/usr/bin/unshare','--user','--map-current-user','--net','--','/usr/bin/bwrap',
                '--unshare-user','--disable-userns','--uid','1000','--gid','1000',
                '--unshare-pid','--unshare-ipc','--unshare-uts','--cap-drop','ALL',
                '--die-with-parent','--new-session','--clearenv','--setenv','PATH','/bin',
                '--setenv','TMPDIR','/work','--setenv','LC_ALL','C','--symlink','usr/lib','/lib',
                '--proc','/proc','--dev','/dev','--size',str(128<<20),'--tmpfs','/work']
        for dst,src in {**self.binds, **(files or {})}.items():
            opts += ['--ro-bind',str(src),dst]
        opts += ['--remount-ro','/','--chdir','/work','--','/bin/prlimit','--as=3221225472',
                 '--nproc=64','--fsize=33554432','--core=0','--nofile=64',
                 '--','/bin/sh','-c',GATE,'gate',*ns,*command]
        r = bounded(opts,data,seconds,limit,case_seconds)
        if not r.err.startswith(ISOLATED):
            raise OSError('sandbox setup failed')
        r.err = r.err[len(ISOLATED):]
        if r.ready:
            if not r.err.startswith(READY):
                raise OSError('invalid readiness protocol')
            r.err = r.err[len(READY):]
        return r

    def run_case(self, command, files, data, *, prepare_seconds=BUILD_TIME, case_seconds=CASE_TIME):
        return self.run(command, files, data, seconds=prepare_seconds, limit=4096,
                        case_seconds=case_seconds)


def rust_policy(src):
    # Forbid attributes, macros, external modules/crates, strings, and foreign
    # calls even in safe Rust. Positive restriction on comments avoids ambiguous
    # token boundaries. rustc separately forbids unsafe in the no_std crate.
    code = re.sub(r'//[^\n]*','',src)
    return (code.isascii() and not re.search(
        r'''/\*|[#"'$\\]|\b(?:unsafe|extern|mod|use|macro_rules|asm|std)\b|!\s*[({\[]''',code))


RUST_BUILD = '''
set -eu
/rust/bin/rustc --edition=2021 --forbid=unsafe_code --crate-name candidate --crate-type=rlib /input -o libcandidate.rlib || { s=$?; [ "$s" = 1 ] && exit 64; exit 70; }
/rust/bin/rustc --edition=2021 --emit=metadata /adapter.rs --extern candidate=libcandidate.rlib || { s=$?; [ "$s" = 1 ] && exit 65; exit 70; }
/rust/bin/rustc --edition=2021 -C linker=/usr/bin/cc -C linker-features=-lld -C strip=symbols /adapter.rs --extern candidate=libcandidate.rlib -o program || exit 70
exec /bin/cat program
'''


def rust_adapter(task):
    ty = 'u64' if task == 'lower_bound_u64' else 'u8'
    return f'''use std::io::Read;
fn main() {{
    let f: fn(&[{ty}], {ty}) -> u64 = candidate::{task};
    eprintln!("ready-v1");
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let mut nums = input.split_ascii_whitespace().map(|s| s.parse::<{ty}>().unwrap());
    let k = nums.next().unwrap();
    println!("{{}}", f(&nums.collect::<Vec<_>>(), k));
}}'''
