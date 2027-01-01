"""Review regressions: actual build provenance, CI gate, worker memory and mode."""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

from bench.evidence import replay
from bench.evidence.preregister_runtime import BASE, registration, source_hashes
from bench.evidence.runtime import execute
from bench.evidence.tests.test_replay_cli import fixture

ROOT=Path(__file__).resolve().parents[1]


class RuntimeProvenanceTest(unittest.TestCase):
    def test_ci_gate_rejects_failed_runner_even_with_complete_replay(self):
        workflow=(ROOT.parents[1]/".github/workflows/evidence-runtime-smoke.yml").read_text()
        gate=workflow.split('cat "$E/replay.log"\n',1)[1].split('python3 - "$E/replay.json"',1)[0]
        shell=textwrap.dedent(gate)+"\necho accepted\n"
        for runner,reducer in ((1,0),(0,1),(1,1),(0,0)):
            p=subprocess.run(["bash","-e","-c",shell],env={**os.environ,"RUN_STATUS":str(runner),"REPLAY_STATUS":str(reducer)},capture_output=True,text=True)
            self.assertEqual(p.returncode==0,(runner,reducer)==(0,0))
            self.assertEqual("accepted" in p.stdout,(runner,reducer)==(0,0))

    def test_runtime_timer_is_bound_to_frozen_corpus(self):
        self.assertIn("runtime.py",source_hashes())

    def test_smoke_registration_does_not_allow_full_replay(self):
        from bench.evidence.tests.test_replay_cli import records
        manifest=fixture()
        manifest["profile"]["permitted_run_kind"]="smoke"
        h,rows=records(manifest)
        # Recompute the entire context and valid full cohort with smoke-only profile.
        h["manifest_sha256"]="1"*64
        for r in rows:
            r["context_sha256"]=replay.digest(h)
        s=replay.reduce_run(manifest,"1"*64,[h]+rows)
        self.assertFalse(s["headline_eligible"])
        self.assertTrue(any("kind" in reason for reason in s["reasons"]))

    def test_worker_rss_excludes_fork_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp)
            subprocess.run(["cc","-std=c11","-O2",ROOT/"runtime_fixtures/driver.c","-ldl","-o",wd/"driver"],check=True)
            (wd/"kernel.c").write_text("#include <stdint.h>\n#include <stddef.h>\nuint64_t noesis_csv_scan_delims(const uint8_t*s,size_t n,uint32_t*t,size_t m){return 0;}\n")
            subprocess.run(["cc","-shared","-fPIC",wd/"kernel.c","-o",wd/"kernel.so"],check=True)
            (wd/"in").write_bytes(b"one")
            parent=bytearray(64*1024*1024)
            for i in range(0,len(parent),4096):
                parent[i]=42
            code,out,err,_=execute(["./driver","csv","./kernel.so","in","out"],wd,5,bounded=True)
            self.assertEqual(code,0,err)
            metric=json.loads(out)["peak_rss_kib"]
            self.assertEqual(parent[-4096],42)
            self.assertLess(metric,32*1024, f"driver RSS {metric}KiB inherited fork-parent footprint")

    def test_unproven_executable_cannot_be_registered_as_baseline(self):
        with self.assertRaisesRegex(ValueError,"receipt"):
            registration(Path("/usr/bin/true"),min(os.sched_getaffinity(0)))

    def test_receipt_requires_fresh_release_artifact_and_pinned_source(self):
        from bench.evidence.build_reference import BASE_TREE, BUILD_ARGS, validate_build_record, validate_receipt_contents, verify_receipt
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp)
            cli=wd/"target/release/noesis"
            cli.parent.mkdir(parents=True)
            cli.write_bytes(b"test fixture only")
            source=wd/"source"
            artifact={"reason":"compiler-artifact","manifest_path":str(source/"Cargo.toml"),
                      "target":{"name":"noesis","kind":["bin"],"src_path":str(source/"src/main.rs")},
                      "profile":{"opt_level":"3","debug_assertions":False},"fresh":False,"executable":str(cli)}
            lines=[artifact,{"reason":"build-finished","success":True}]
            stdout="\n".join(json.dumps(x) for x in lines)+"\n"
            self.assertEqual(validate_build_record(stdout,source,cli),artifact)
            for edit in ({"fresh":True},{"profile":{"opt_level":"0","debug_assertions":True}},{"executable":"/usr/bin/true"}):
                wrong="\n".join(json.dumps(x) for x in [{**artifact,**edit},lines[1]])+"\n"
                with self.assertRaises(ValueError):
                    validate_build_record(wrong,source,cli)
            identity={"path":"/test/rustc","sha256":"a"*64,"version":"rustc synthetic","verbose_version":"rustc synthetic","sysroot":"/test"}
            from bench.evidence.preregister_runtime import sha,file_sha
            receipt={"schema":"noesis.baseline-release-receipt/1","source_revision":BASE,"source_tree":BASE_TREE,
                     "source_path":str(source),"source_clean":True,"command":BUILD_ARGS,
                     "rustc":identity,"cargo":{"path":"/test/cargo","sha256":"b"*64,"version":"cargo synthetic"},
                     "artifact":{"path":str(cli),"sha256":file_sha(cli)},
                     "stdout":stdout,"stdout_sha256":sha(stdout.encode()),"stderr":"","stderr_sha256":sha(b""),
                     "exit_code":0,"environment":{"CARGO_INCREMENTAL":"0","CARGO_NET_OFFLINE":"true"}}
            validate_receipt_contents(receipt,cli,identity) # synthetic structural control only
            with self.assertRaisesRegex(ValueError,"receipt source/CLI"):
                verify_receipt(receipt,cli,identity)  # non-existent clean source is not provenance
            for edit in ({"source_revision":"b"*40},{"source_clean":False},{"rustc":{**identity,"sha256":"0"*64}},
                         {"source_tree":"0"*40},{"exit_code":1},{"artifact":{"path":str(cli),"sha256":"d"*64}},
                         {"command":["cargo","build"]}):
                with self.assertRaises(ValueError):
                    validate_receipt_contents({**receipt,**edit},cli,identity)
            with self.assertRaises(ValueError):
                validate_receipt_contents(receipt,Path("/usr/bin/true"),identity)

    def test_rustup_shim_is_not_compiler_fingerprint(self):
        from bench.evidence.build_reference import rustc_identity
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp)
            sysroot=wd/"toolchain"
            real=sysroot/"bin/rustc"
            real.parent.mkdir(parents=True)
            real.write_text(f'#!/bin/sh\ncase "$*" in "--print sysroot") echo "{sysroot}";; "-vV") echo "rustc synthetic version";; esac\n')
            real.chmod(0o755)
            shim=wd/"shim"
            shim.write_text(f'#!/bin/sh\nexec "{real}" "$@"\n')
            shim.chmod(0o755)
            from bench.evidence.preregister_runtime import file_sha
            info=rustc_identity(shim)
            self.assertEqual(info["path"],str(real))
            self.assertEqual(info["sha256"],file_sha(real))
            self.assertNotEqual(info["sha256"],file_sha(shim))

    def test_timed_out_behavior_preflight_retains_partial_logs(self):
        from bench.evidence.runtime import preflight_case
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp)
            log=[]
            cmd=["/bin/sh","-c","echo started; echo pending >&2; sleep 3"]
            with self.assertRaises(subprocess.TimeoutExpired):
                preflight_case(wd,"csv","rust",cmd,b"",log,timeout=0.1)
            self.assertEqual(log[0]["status"],"timeout")
            self.assertIn("started",log[0]["stdout"])
            self.assertIn("pending",log[0]["stderr"])

    def test_smoke_profile_runner_refuses_full_before_workers(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from bench.evidence import runtime
        manifest=fixture()
        manifest["profile"]["permitted_run_kind"]="smoke"
        manifest["cases"]=manifest["cases"][:1]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            mf=root/"manifest.json"
            mf.write_text(json.dumps(manifest))
            args=SimpleNamespace(out=root/"run",manifest=mf,mode="full",noesis=Path("/usr/bin/true"))
            # Stand in for the two Git provenance probes; the real collector,
            # artifact writer and reducer run independently of checkout ownership.
            with patch.object(runtime,"git",return_value=b"c"*40), patch.object(runtime,"preregistered_paths",return_value="a"*40), patch.object(runtime,"execute",side_effect=AssertionError("worker started")):
                self.assertEqual(runtime.run(args),1)
            rows=replay.read_jsonl(args.out/"samples.jsonl")
            self.assertFalse(rows[0]["preflight"]["ok"])
            self.assertIn("kind",rows[0]["preflight"]["reason"])
            self.assertEqual(len(rows),1+66)
            self.assertTrue(all(row["status"]=="not_run" for row in rows[1:]))

    def test_unavailable_git_revision_fails_closed_with_stderr_and_rows(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from bench.evidence import runtime
        manifest=fixture()
        manifest["profile"]["permitted_run_kind"]="smoke"
        manifest["cases"]=manifest["cases"][:1]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            mf=root/"manifest.json"
            mf.write_text(json.dumps(manifest))
            args=SimpleNamespace(out=root/"run",manifest=mf,mode="smoke",noesis=Path("/usr/bin/true"))
            err=subprocess.CalledProcessError(128,["git","rev-parse","HEAD"],stderr=b"fatal: detected dubious ownership")
            with patch.object(runtime,"git",side_effect=err), patch.object(runtime,"execute",side_effect=AssertionError("worker started")):
                self.assertEqual(runtime.run(args),1)
            rows=replay.read_jsonl(args.out/"samples.jsonl")
            self.assertIsNone(rows[0]["runner_revision"])
            self.assertFalse(rows[0]["preflight"]["ok"])
            self.assertIn("dubious ownership",rows[0]["preflight"]["reason"])
            self.assertEqual(len(rows),1+6)
            self.assertTrue(all(row["status"]=="not_run" for row in rows[1:]))

    def test_ci_stages_only_explicit_existing_evidence_and_uses_single_upload_path(self):
        workflow=(ROOT.parents[1]/".github/workflows/evidence-runtime-smoke.yml").read_text()
        self.assertIn("Stage allowlisted evidence",workflow)
        stage=workflow.split("name: Stage allowlisted evidence",1)[1].split("      - name:",1)[0]
        script=textwrap.dedent(stage.split("run: |\n",1)[1])
        upload=workflow.split("uses: actions/upload-artifact@v4",1)[1]
        self.assertIn("path: "+chr(36)+"{{ runner.temp }}/runtime-evidence-upload",upload)
        self.assertNotIn("path: |",upload)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            evidence=d/"runtime-evidence"
            intended=["unit-tests.log","runner.log","runtime.json","registration.bundle",
                      "reference/receipt.json","reference/cargo.stderr.log","run/samples.jsonl","run/summary.json"]
            excluded=["reference/target/release/noesis","reference/cargo-home/credentials.toml",
                      "run/build/noesis","reference/unexpected.json","private.txt"]
            for name in intended+excluded:
                path=evidence/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(name)
            (evidence/"reference/cargo.stdout.log").symlink_to(evidence/"private.txt")
            subprocess.run(["bash","-e","-c",script],env={**os.environ,"RUNNER_TEMP":tmp},check=True)
            staged=d/"runtime-evidence-upload"
            self.assertEqual(sorted(str(p.relative_to(staged)) for p in staged.rglob("*") if p.is_file()),sorted(intended))
