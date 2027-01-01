#!/usr/bin/env python3
"""Score submitted bytes, never a reference implementation. Offline only.

Pilot calibration on a Debian-style Linux x86-64 host:
  cargo build --locked --example ai_eval_noesis_worker
  python3 bench/ai_eval/score.py --manifest bench/ai_eval/v1/tasks.json \
    --case-pack bench/ai_eval/v1/calibration.json \
    --sha256 80bb6cbdc5086760c95bb68dcd03a58effe291465955bd64cf28a894816b5bb8 \
    --task lower_bound_u64 --language rust --candidate submitted.rs

Needs unprivileged user/net/PID/mount namespaces, bubblewrap with --disable-userns,
util-linux prlimit/unshare, GCC+binutils, an official Linux GNU rustc with
-C linker-features support, and the Noesis adapter above. A missing prerequisite
is not a model failure. AI_EVAL_NOESIS_WORKER may select a trusted build of the
adapter. If rustc on PATH is a rustup proxy, set AI_EVAL_RUST_SYSROOT to the
already installed toolchain directory, not the rustup home; no auto-install or
toolchain manager is invoked. Toolchain and controller are trusted operator inputs.

Each phase gets a fresh namespace, a private 128 MiB scratch mount, non-root
UID, no capabilities, no external network, 64 processes, 3 GiB address space per
process and a 32 MiB file limit. Both arms have 30 s for the build and 5 s per
case; Noesis rebuilds its JIT in each case. Elapsed time is NOT compile or runtime
benchmark evidence. Only the rustc sysroot/link support and named system binaries
are mounted, not the operator home, repo, environment, case pack or references.

For campaign use, precommit a separate private case pack digest before collection
and keep the pack outside prompts/model environments. The public calibration is
not a secret holdout, a model trial, a leaderboard score, or evidence of 10×.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from corpus import IDS, load_corpus, oracle
from worker import BINARY_LIMIT, CASE_TIME, RUST_BUILD, Sandbox, compile_status, rust_adapter, rust_policy


def decode_output(data):
    if not re.fullmatch(rb'(0|[1-9][0-9]{0,19})\n',data) or int(data) >= 1 << 64:
        raise ValueError("expected exactly one u64")
    return int(data)


def named_function(src, task):
    """Find a monomorphic *top-level* function item, not a coercible const/generic.
    Caller has excluded macros, block comments, strings, attributes and modules.
    rustc independently checks visibility and every parameter/return type.
    """
    clean = re.sub(r'//[^\n]*','',src)
    depth = 0
    tokens = re.finditer(r'[{}]|\bpub\s+fn\s+'+task+r'\s*\(', clean)
    for match in tokens:
        token = match.group()
        if token == '{':
            depth += 1
        elif token == '}':
            depth -= 1
        elif depth == 0:
            return True
    return False


def evaluate(v, sandbox, tmp, task, lang, raw, cases):
    # No policy verdict before we know a real worker and its tool can start.
    probe = ['/rust/bin/rustc','-V'] if lang == 'rust' else ['/noesis','probe']
    receipt = sandbox.run(probe)
    if receipt.rc or receipt.timeout or receipt.overflow:
        return
    if len(raw) > 65536:
        v.update(status='static_reject',static_ok=False,diagnostics_state='present')
        return
    source = tmp/'source'
    if lang == 'rust':
        try:
            src = raw.decode('ascii')
        except UnicodeDecodeError:
            src = ''
        if not src or not rust_policy(src):
            v.update(status='static_reject',static_ok=False,diagnostics_state='present')
            return
        source.write_bytes(b'#![no_std]\n'+raw)
        adapter = tmp/'adapter'
        adapter.write_text(rust_adapter(task))
        r = sandbox.run(['/bin/sh','-c',RUST_BUILD],{'/input': source,'/adapter.rs': adapter},
                        limit=BINARY_LIMIT)
    else:
        source.write_bytes(raw)
        r = sandbox.run(['/noesis','check',task],{'/input':source})
    status, diag = compile_status(r)
    if status != 'pass':
        v.update(status=status,diagnostics_state=diag,
                 static_ok={'static_reject':False,'entry_mismatch':True}.get(status))
        return
    if lang == 'rust':
        if not named_function(src,task):
            v.update(status='entry_mismatch',static_ok=True,diagnostics_state='present')
            return
        if not r.out.startswith(b'\x7fELF'):
            v['status']='invalid_output'
            return
        # Treat the artifact as opaque data; execution is always in a new worker.
        binary=tmp/'program'
        binary.write_bytes(r.out)
        binary.chmod(0o500)
        cmd, mounts=['/program'],{'/program':binary}
    else:
        if r.out or r.err:
            v['status']='invalid_output'
            return
        cmd, mounts=['/noesis','run',task],{'/input':source}
    v['static_ok']=True
    for values,key in cases:
        data=(' '.join(map(str,[key,*values]))+'\n').encode()
        r=sandbox.run(cmd,mounts,data,seconds=CASE_TIME,limit=4096)
        if r.timeout or r.overflow or r.rc:
            v['status']=('timeout' if r.timeout else 'invalid_output' if r.overflow else
                         'infrastructure_error' if lang=='noesis' and r.rc==70 else 'crash')
            return
        try:
            if r.err:
                raise ValueError('extra output')
            value=decode_output(r.out)
        except ValueError:
            v['status']='invalid_output'
            return
        if value != oracle(task,values,key):
            v['status']='wrong_output'
            return
    v['status']='pass'


def score(args):
    start=time.monotonic()
    v=dict(schema='ai-verdict-v1',task=args.task,language=args.language,source_sha256=None,
           corpus_sha256=None,static_ok=None,status='infrastructure_error',diagnostics_state='not_applicable')
    try:
        # Hash even oversized submissions, without reading them all into memory.
        h=sha256()
        with Path(args.candidate).open('rb') as f:
            raw=f.read(65537)
            h.update(raw)
            for chunk in iter(lambda:f.read(65536), b''):
                h.update(chunk)
        v['source_sha256']=h.hexdigest()
        c=load_corpus(args.manifest,args.case_pack,args.sha256)
        v['corpus_sha256']=c.sha256
        with tempfile.TemporaryDirectory() as d:
            evaluate(v,Sandbox(args.language),Path(d),args.task,args.language,raw,c.cases[args.task])
    except (KeyError, TypeError, OSError, ValueError, subprocess.SubprocessError):
        v['status']='infrastructure_error'
    v['elapsed_ms']=round((time.monotonic()-start)*1000)
    return v


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','manifest','case-pack','sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--task',required=True,choices=IDS)
    parser.add_argument('--language',required=True,choices=['rust','noesis'])
    print(json.dumps(score(parser.parse_args()),separators=(',',':')))
