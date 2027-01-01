"""Behavior/oracle tests; stub CLI copies genuine x86-64 test executables."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

MODULE = "bench.evidence.cache_latency"
CASES = ("plain", "runtime")


class LatencyTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec(MODULE), "missing latency runner")
        self.m = importlib.import_module(MODULE)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cli = self.root / "driver"
        for n in [17, 29]:
            subprocess.run(["cc", "-x", "c", "-", "-o", str(self.root / str(n))],
                           input=f"int main(void){{return {n};}}".encode(), check=True)
        self.driver()

    def driver(self, fault=""):
        self.cli.write_text("""#!/usr/bin/python3
import os, shutil, sys, time
from pathlib import Path
fault = %r
p = Path('main.noe').read_text()
n = 29 if 'const 29' in p else 17
if fault == 'mtime':
    stamp = Path('original-mtime')
    mtime = str(Path('main.noe').stat().st_mtime_ns)
    if stamp.exists():
        if stamp.read_text() != mtime:
            sys.exit(7)
    else:
        stamp.write_text(mtime)
if fault == 'timeout':
    time.sleep(5)
if fault == 'reject':
    sys.exit(1)
cache = Path('cache/artifacts/v1', str(n), 'meta.txt')
status = 'off' if '--no-cache' in sys.argv else ('hit' if cache.exists() else 'miss')
if status == 'miss':
    cache.parent.mkdir(parents=True)
    cache.touch()
if 'noesis_rt_live_allocs' in p:
    rt = Path(os.environ['TMPDIR'], 'noesis_rt_cache')
    rt.mkdir(exist_ok=True)
    (rt / 'rt.o').touch()
if fault != 'no-output':
    shutil.copy(Path(__file__).parent / str(17 if fault == 'stale' else n), 'out')
if fault == 'hit' or fault == 'off':
    status = fault
print('compiled ' + 'backend=llvm, cache=' + status + ', 0 bounds checks statically eliminated)')
""" % fault)
        self.cli.chmod(0o755)

    def member(self, case, scenario, **kwargs):
        return self.m.member(self.cli, case, scenario, self.root, **kwargs)

    def test_registration_and_balance(self):
        p = self.m.REG
        self.assertEqual((106, [3, 30], [1, 2]), (p["seed"], p["full"], p["smoke"]))
        self.assertEqual(p["refs"]["candidate"], p["refs"]["correct"])
        for n in (2, 30):
            s = self.m.orders(n)
            self.assertEqual(s, self.m.orders(n))
            self.assertEqual((n//2, n//2), (s.count("CR"), s.count("RC")))
        for fixture in CASES:
            self.assertEqual(self.m.source(fixture,17).replace(b"const 17", b"const 29"),
                             self.m.source(fixture,29))

    def test_all_scenarios_cache_execution_and_endpoints(self):
        for c in CASES:
            for s, status, expected in [('cold','miss',17),('noop','hit',17),
                                         ('edit','miss',29),('off','off',17)]:
                with self.subTest(c=c,s=s):
                    row = self.member(c, s)
                    self.assertTrue(row["ok"], row)
                    self.assertEqual(status, row["cache_status"])
                    self.assertEqual(expected, row["program"]["exit"])
                    self.assertEqual(row["cache_before"]["final_entries"], int(s != 'cold'))
                    self.assertEqual(row["cache_before"]["runtime_objects"],
                                     int(s != 'cold' and c == 'runtime'))
                    self.assertGreater(row["artifact_verified_ns"], row["build_wall_ns"])
                    self.assertEqual(64, len(row["artifact_sha256"]))

    def test_rejects_stale_cache_lies_failure_and_missing_output(self):
        for fault,scenario,why in [('stale','edit','behavior'), ('hit','cold','cache_status'),
                                   ('off','cold','cache_status'), ('reject','cold','build_exit'),
                                   ('no-output','cold','artifact')]:
            self.driver(fault)
            row = self.member('plain',scenario)
            self.assertFalse(row['ok'], (fault,row))
            self.assertEqual(why,row["reason"])

    def test_timeout_and_absent_compiler_are_explicit(self):
        self.driver('timeout')
        self.assertEqual('build_timeout', self.member('plain','cold',timeout=.1)['reason'])
        self.cli.unlink()
        self.assertEqual('build_spawn', self.member('plain','cold')['reason'])

    def test_replay_counts_warmups_rejects_failures_duplicates_and_missing_pairs(self):
        rows = []
        for k, order in enumerate(self.m.orders(1) + self.m.orders(2)):
            phase = 'warmup' if k == 0 else 'measured'
            pair = 0 if k == 0 else k - 1
            for pos,side in enumerate(order):
                rows.append(dict(phase=phase,pair=pair,position=pos,side=side,
                                 ok=True,build_wall_ns=10 if side=='R' else 20,
                                 artifact_verified_ns=30 if side=='R' else 40))
        valid = self.m.cohort(rows, 'smoke', 'historical', 'noop')
        self.assertEqual([2.0,2.0],valid['build_wall_ns']['candidate_over_reference'])
        self.assertFalse(valid['performance_evidence'])
        for invalid in (rows[:-1],rows+[rows[0]], [dict(rows[0],ok=False),*rows[1:]],
                        [*rows[:-1],dict(rows[-1],ok=False)],
                        [dict(rows[0],position=1),*rows[1:]]):
            r = self.m.cohort(invalid,'smoke','historical','noop')
            self.assertFalse(r['valid'])
            self.assertNotIn('build_wall_ns',r)

    def test_gate_inclusive_boundaries_and_disjoint_aa_reference(self):
        f = self.m.gate
        self.assertEqual('within_budget', f('historical','noop',20e6,20e6,25e6,30e6))
        self.assertEqual('over_budget', f('historical','noop',4e6,6e6,9e6,16e6+1))
        self.assertEqual('owner_disposition', f('correct','edit',100e6,110e6,126e6,150e6))
        self.assertEqual('within_budget', f('correct','edit',4e6,4e6,14e6,40e6))
        self.assertEqual('descriptive', f('correct','noop',4e6,4e6,14e6,40e6))


    def test_unavailable_host_writes_every_failure_without_ratios(self):
        out = self.root / 'evidence'
        out.mkdir()
        manifest = self.m.freeze('smoke', 'shared', {}, {}, ['missing_clang'])
        self.m.collect(manifest, {}, self.root, out)
        summary = self.m.replay(out)
        self.assertFalse(summary['valid'])
        rows = [json.loads(x) for x in (out/'samples.jsonl').read_text().splitlines()]
        self.assertEqual(96,len(rows))
        self.assertTrue(all(not r['ok'] for r in rows))
        self.assertTrue(all('build_wall_ns' not in c for c in summary['cohorts'].values()))
        self.assertFalse(summary['gate_eligible'])

    def test_preflight_rejects_bad_fixture_before_timing(self):
        self.driver('stale')
        checks = self.m.preflight({'historical':self.cli,'correct':self.cli,
                                   'candidate':self.cli},self.root)
        self.assertEqual(set(checks), {'historical','correct','candidate'})
        self.assertTrue(all(not x['ok'] and x['reason']=='behavior'
                            for run in checks.values() for x in run.values()))

    def test_replay_rejects_raw_row_with_stale_program_even_when_ok_bit_is_true(self):
        row = self.member('plain', 'edit')
        self.assertTrue(self.m.oracle(row, 'plain','edit'))
        row['program']['exit'] = 17
        self.assertFalse(self.m.oracle(row, 'plain','edit'))

    def test_role_source_mismatch_rejected_before_cargo(self):
        with self.assertRaisesRegex(ValueError, 'source_revision'):
            self.m.build_release(Path.cwd(), '1'*40, self.root, {}, None)


    def test_noop_and_off_never_rewrite_source_between_cli_processes(self):
        self.driver('mtime')
        for case in CASES:
            for scenario in ('noop','off'):
                with self.subTest(case=case, scenario=scenario):
                    row = self.member(case, scenario)
                    self.assertTrue(row['ok'],row)
                    self.assertEqual(row['prime']['source_mtime_ns'],row['source_mtime_ns'])

    def test_full_sealed_replay_checks_host_and_build_identity(self):
        import copy
        out = self.root / "evidence"
        out.mkdir()
        sha = "1"*64
        def tool(name, version):
            return dict(name=name,version=version,sha256=sha,version_banner_sha256=sha)
        host = dict(os="Linux",arch="x86_64",kernel="6.8.0",python="3.12.1",affinity=[2],
                    cpu="Example CPU model",isa=["lm","sse2"],microcode="0x1",libc=["glibc","2.39"],
                    as_limit=[-1,-1],ci=False,clang=tool("clang-18","18.1.8"),
                    linker=tool("ld","2.42"),codegen=tool("clang","18.1.8"),effective_cpu="skylake",
                    ir_driver_args=["-x","ir","-","--target=x86_64-pc-linux-gnu","-O3",
                                    "-fno-unwind-tables","-fno-asynchronous-unwind-tables",
                                    "-march=native","-mprefer-vector-width=512"],
                    release_tools={n:tool(n,"1.90.0") for n in ("rustc","cargo","cc")})
        builds = {role:dict(revision=revision,binary_sha256=("2" if role=="historical" else "3")*64,
                           cargo_toml_sha256="50b041a2f2805d206dc5879ee5392ea7415a0be3c43740a38de3a4a1d919fbc0",
                           cargo_lock_sha256="a2e18f4f5a12f42eb34c7b21dcd1dc2790bd52b19e81f39e170561a0a4a85d96")
                  for role,revision in self.m.REG["refs"].items()}
        manifest = self.m.freeze("full","dedicated",host,builds,[])
        # Deliberately synthetic full-size cohort; no production speed claim.
        # Its oracle observations come from actual fake-CLI processes.
        observations = {(c,s):self.member(c,s) for c in CASES for s in self.m.REG["scenarios"]}
        checks = {r:{c:observations[(c,"edit")] for c in CASES} for r in builds}
        self.m.write_json(out/"preflight.json",checks)
        def run_replay(m):
            self.m.write_json(out/"manifest.json",m)
            mh = self.m.file_hash(out/"manifest.json")
            with (out/"samples.jsonl").open("w") as f:
                for ref,c,s in self.m.group_keys():
                    for phase,pair,pos,side in self.m.schedule("full"):
                        role = ref if side=="R" else "candidate"
                        row = dict(observations[(c,s)],reference=ref,fixture=c,scenario=s,pair=pair,
                                   phase=phase,position=pos,side=side,revision=self.m.REG["refs"][role],
                                   manifest_sha256=mh)
                        f.write(json.dumps(row)+"\n")
            self.m.seal(out, True)
            return self.m.replay(out)
        valid = run_replay(manifest)
        self.assertTrue(valid["valid"])
        self.assertTrue(valid["gate_eligible"])
        self.assertEqual(16,len(valid["cohorts"]))
        self.assertEqual(1056,sum(g["observed_members"] for g in valid["cohorts"].values()))
        self.assertTrue(all(g["performance_evidence"] for g in valid["cohorts"].values()))
        # Missing, implausible or mismatched evidence cannot get into the gate.
        for path, value in [
            (("host",), {}), (("host","arch"),"aarch64"), (("host","affinity"),[0,1]),
            (("host","isa"),[]), (("host","isa"),["lm","hypervisor"]),
            (("host","ci"),True), (("host","release_tools"),{}),
            (("host","linker","sha256"),"bad"), (("host","ir_driver_args"),["-O0"]),
            (("builds",),{}), (("builds","historical","revision"),"f"*40),
            (("builds","correct","cargo_lock_sha256"),"f"*64),
            (("builds","candidate","binary_sha256"),"f"*64),
            (("fixture_sha256",),{}),
        ]:
            with self.subTest(path=path,value=value):
                invalid = copy.deepcopy(manifest)
                target = invalid
                for k in path[:-1]:
                    target = target[k]
                target[path[-1]] = value
                result = run_replay(invalid)
                self.assertFalse(result["valid"])
                self.assertFalse(result["gate_eligible"])
                self.assertFalse(any("build_wall_ns" in g for g in result["cohorts"].values()))

if __name__ == "__main__":
    unittest.main()
