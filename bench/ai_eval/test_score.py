from argparse import Namespace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_corpus import ROOT, PACK, MANIFEST, DIGEST

TASKS = ("lower_bound_u64","count_byte_runs")
N2 = ["""!N2
fn lower_bound_u64 %0:ro<u64> %1:u64 -> u64
 %2:usize = len %0
 %3:u64 = reduce_add 0 %2 %4
   %5:u64 = ld %0 %4
   %6:bool = lt %5 %1
   %7:u64 = sel %6 1 0
   yield %7
 ret %3
end
""","""!N2
fn count_byte_runs %0:ro<u8> %1:u8 -> u64
 %2:usize = len %0
 var %3:u64 = 0
 var %4:bool = false
 for_range %5 0 %2
   %6:u8 = ld %0 %5
   %7:bool = eq %6 %1
   %8:bool = eq %4 false
   %9:bool = and %7 %8
   %10:u64 = sel %9 1 0
   %11:u64 = add %3 %10
   set %3 = %11
   set %4 = %7
 end
 ret %3
end
"""]
RS = ["pub fn lower_bound_u64(a:&[u64],k:u64)->u64 { a.partition_point(|v| *v < k) as u64 }",
      "pub fn count_byte_runs(a:&[u8],k:u8)->u64 {let mut n=0; let mut prev=false; for &v in a {if v==k && !prev {n+=1;} prev=v==k;} n}"]


def verdict(task,lang,code,**env):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'candidate'
        p.write_text(code)
        r = subprocess.run([sys.executable,str(ROOT/'score.py'),'--manifest',str(MANIFEST),
                            '--case-pack',str(PACK),'--sha256',DIGEST,'--task',task,
                            '--language',lang,'--candidate',str(p)],
                           capture_output=True,check=True,env={**os.environ,**env},timeout=120)
    v = json.loads(r.stdout)
    assert set(v) == {'schema','task','language','source_sha256','corpus_sha256',
                      'status','static_ok','diagnostics_state','elapsed_ms'}
    assert v['schema'] == 'ai-verdict-v1' and v['corpus_sha256'] == DIGEST
    assert v['source_sha256'] == sha256(code.encode()).hexdigest()
    return v


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'score.py').is_file(),"missing behavior scorer")

    def test_candidate_not_reference(self):
        for i,(name,ty) in enumerate(zip(TASKS,('u64','u8'))):
            for lang,good,bad in [
                ('rust',RS[i],f'pub fn {name}(_:&[{ty}],_:{ty})->u64 {{0}}'),
                ('noesis',N2[i],f'!N2\nfn {name} %0:ro<{ty}> %1:{ty} -> u64\n ret 0\nend\n')]:
                for code, status in [(good,'pass'),(bad,'wrong_output')]:
                    with self.subTest(task=name,lang=lang,status=status):
                        v = verdict(name,lang,code)
                        self.assertEqual((v['status'],v['static_ok']),(status,True),v)

    def test_signature_is_exact(self):
        for lang,template in [('rust','pub fn NAME(_:&[EL],_:u64)->RET {0}'),
                              ('noesis','!N2\nfn NAME %0:ro<EL> %1:u64 -> RET\n ret 0\nend\n')]:
            for name,el,ret in [('other','u64','u64'),(TASKS[0],'u8','u64'),(TASKS[0],'u64','u8')]:
                src = template.replace('NAME',name).replace('EL',el).replace('RET',ret)
                with self.subTest(lang=lang,src=src):
                    self.assertEqual(verdict(TASKS[0],lang,src)['status'],'entry_mismatch')
        for src in ['pub fn lower_bound_u64<T>(_:&[T],_:T)->u64 {0}',
                    'pub const lower_bound_u64: fn(&[u64],u64)->u64 = |_,_| 0;']:
            self.assertEqual(verdict(TASKS[0],'rust',src)['status'],'entry_mismatch')

    def test_limits_and_failure_evidence(self):
        from worker import bounded, Receipt, compile_status
        from score import decode_output
        self.assertEqual(compile_status(Receipt(64,b'',b'')),('static_reject','missing'))
        self.assertEqual(compile_status(Receipt(64,b'',b'invalid')),('static_reject','present'))
        for bad in [b'0\n0\n',b'-1\n',b'18446744073709551616\n',b'[]']:
            with self.assertRaises(ValueError): decode_output(bad)
        self.assertTrue(bounded(['/bin/sleep','1'],b'',.05,64).timeout)
        v = verdict(TASKS[0],'noesis',N2[0],AI_EVAL_NOESIS_WORKER='/missing/worker')
        self.assertEqual((v['status'],v['static_ok']),('infrastructure_error',None))
        for src,status,static in [
            ('pub fn lower_bound_u64(_:&[u64],_:u64)->u64 {loop{}}','timeout',True),
            ('pub fn lower_bound_u64(a:&[u64],_:u64)->u64 {a[0]}','crash',True),
            ('fn (','static_reject',False),
            ('extern crate std;','static_reject',False)]:
            with self.subTest(status=status):
                v=verdict(TASKS[0],'rust',src)
                self.assertEqual((v['status'],v['static_ok']),(status,static),v)

    def test_unavailable_isolation_cannot_be_a_model_defect(self):
        from score import score
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'bad'
            p.write_text('unsafe')
            args=Namespace(candidate=p,manifest=MANIFEST,case_pack=PACK,sha256=DIGEST,
                           task=TASKS[0],language='rust')
            with patch('worker.bounded',side_effect=FileNotFoundError):
                v=score(args)
            self.assertEqual((v['status'],v['static_ok']),('infrastructure_error',None))

    def test_clean_worker_exit_does_not_signal_reaped_pid(self):
        from worker import bounded
        with patch('worker.os.killpg',side_effect=AssertionError("signaled reaped process")):
            r=bounded(['/bin/true'],b'',1,64)
        self.assertEqual(r.rc,0)

    def test_worker_protocol_faults_are_not_candidate_successes(self):
        # A trusted stub exercises protocol boundaries in the real mandatory sandbox.
        # These are controller tests, never behavioral evidence about Noesis.
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp)/'adapter'
            for check, run, expected, diag in [
                    ('exit 64', ':', 'static_reject', 'missing'),
                    ('echo trailing; exit 64', ':', 'invalid_output', 'not_applicable'),
                    (':', 'printf "ready-v1\\n" >&2; printf "0\\n0\\n"', 'invalid_output', 'not_applicable'),
                    (':', 'exit 9', 'crash', 'not_applicable')]:
                with self.subTest(check=check, run=run):
                    stub.write_text('#!/bin/sh\ncase "$1" in\nprobe) exit 0;;\n'
                                    f'check) {check};;\nrun) {run};;\nesac\n')
                    stub.chmod(0o700)
                    v=verdict(TASKS[0], 'noesis', '!N2\ninvalid', AI_EVAL_NOESIS_WORKER=str(stub))
                    self.assertEqual((v['status'],v['diagnostics_state']),(expected,diag))

    def test_tool_discovery_never_runs_a_host_compiler_or_rustup(self):
        # Discovery must not implicitly invoke a rustup proxy that might download a toolchain.
        from worker import Sandbox
        with patch('worker.subprocess.check_output',side_effect=AssertionError("host tool invoked")):
            sandbox=Sandbox('rust')
        self.assertIn('/rust/bin/rustc',sandbox.binds)

    def test_noesis_entry_preconditions_rejected_before_execution(self):
        from worker import Sandbox
        # This fixture never dereferences the slice, even if an old verifier
        # assumes the added contract; ONLY run the checked preparation phase.
        source = """!N2
fn lower_bound_u64 %0:ro<u64> %1:u64 -> u64
  requires <= 1 len(%0)
  ret 0
end
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'candidate'
            p.write_text(source)
            r = Sandbox('noesis').run(['/noesis','check',TASKS[0]], {'/input':p})
            self.assertEqual(r.rc, 64, (r.rc,r.err))

    def test_anonymous_generic_is_not_frozen_entry(self):
        code = 'pub fn lower_bound_u64(_:&[u64],_:impl Copy)->u64 {0}'
        v = verdict(TASKS[0],'rust',code)
        self.assertEqual((v['status'],v['static_ok']),('entry_mismatch',True),v)

    def test_broken_rust_toolchain_is_not_candidate_rejection(self):
        from score import evaluate
        from worker import Sandbox
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            empty=root/'empty'
            empty.mkdir()
            linker=root/'broken-cc'
            linker.write_text('#!/bin/sh\nexit 1\n')
            linker.chmod(0o500)
            for src,dst in [(empty,'/rust/lib/rustlib/x86_64-unknown-linux-gnu/lib'),
                            (linker,'/usr/bin/cc')]:
                worker=Sandbox('rust')
                worker.bind(src,dst)
                v=dict(status='infrastructure_error',static_ok=None,diagnostics_state='not_applicable')
                evaluate(v,worker,root,TASKS[0],'rust',RS[0].encode(),[([],0)])
                self.assertEqual((v['status'],v['static_ok']),('infrastructure_error',None),v)

    def test_failed_namespace_readlink_cannot_authorize_worker(self):
        from worker import Sandbox
        with tempfile.TemporaryDirectory() as tmp:
            stub=Path(tmp)/'readlink'
            for failure in (0,1):
                stub.write_text(f'#!/bin/sh\nexit {failure}\n')
                stub.chmod(0o700)
                worker=Sandbox('noesis')
                worker.bind(stub,'/bin/readlink')
                with self.assertRaises(OSError):
                    worker.run(['/bin/sh','-c','exit 0'])

    def test_ready_handshake_starts_fresh_execution_deadline(self):
        from worker import Sandbox
        worker=Sandbox('noesis')
        worker.bind('/bin/sleep','/bin/sleep')
        # Trusted script only. Input must not be readable during preparation.
        # Test both phase deadlines with small test-only budgets.
        for cmd, timeout, out, ready in [
            ('sleep 1.2; printf "ready-v1\\n" >&2; read -r v; printf "%s\\n" "$v"', False,b'17\n',True),
            ('read -r v; printf "ready-v1\\n" >&2', True,b'',False),
            ('printf "ready-v1\\n" >&2; read -r v; read -r v; while :; do :; done', True,b'',True),
        ]:
            with self.subTest(cmd=cmd):
                self.assertTrue(hasattr(worker,'run_case'), "missing separate readiness/execution deadlines")
                r=worker.run_case(['/bin/sh','-c',cmd],{},b'17\n',prepare_seconds=4,case_seconds=.75)
                self.assertEqual((r.timeout,r.out,r.ready),(timeout,out,ready))

    def test_required_test_gate_rejects_missing_and_skipped_cases(self):
        from io import StringIO
        self.assertTrue((ROOT/'run_checks.py').is_file(), "missing mandatory CI test gate")
        from run_checks import checked_suite
        class Toy(unittest.TestCase):
            @unittest.skip("no isolated worker")
            def test_skip(self):
                pass
            def test_ok(self):
                pass
        for names in ({'absent'},{'test_skip'}):
            suite=unittest.TestSuite([Toy('test_skip'),Toy('test_ok')])
            self.assertFalse(checked_suite(suite,{f'{Toy.__module__}.{Toy.__qualname__}.{n}' for n in names}, stream=StringIO()))
        self.assertTrue(checked_suite(unittest.TestSuite([Toy('test_ok')]),
                                      {f'{Toy.__module__}.{Toy.__qualname__}.test_ok'}, stream=StringIO()))
