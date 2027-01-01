"""Compile provenance: reject wrong tool paths and CI errors, bind actual receipt."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench.evidence import compile_fixtures as fx, compile_registration as reg
from bench.evidence import compile_runner as cr, replay
from bench.evidence.tests.test_replay_cli import fixture


class CompileProvenance(unittest.TestCase):
    def test_ci_gate_requires_both_processes(self):
        workflow=(fx.MANIFEST.parents[3]/".github/workflows/evidence-compile-smoke.yml").read_text()
        gate=workflow.split("          set -e\n",1)[1].split('          python3 - "$E"',1)[0]
        for capture,replay_code in ((0,0),(1,0),(0,1),(1,1)):
            process=subprocess.run(["bash","-e","-c",textwrap.dedent(gate)+"\necho accepted\n"],
                                   env={**os.environ,"capture":str(capture),"replay":str(replay_code)},capture_output=True)
            self.assertEqual(process.returncode==0,(capture,replay_code)==(0,0))
            self.assertEqual(b"accepted" in process.stdout,(capture,replay_code)==(0,0))

    def test_committed_registration_binds_exact_compiler_path(self):
        self.assertTrue(hasattr(reg,"bound_cases"),"missing registered exact tool path binding")
        p=fixture()["profile"]
        for name,path in (("rustc","/actual/rustc"),("noesis","/actual/noesis")):
            p["tools"][name]["path"]=path
        p["permitted_run_kind"]="smoke"
        manifest={**fx.corpus(),"profile":p,"cases":reg.bound_cases(fx.corpus(),p)}
        header={"type":"header","schema":replay.SCHEMA,"track":"compile","kind":"smoke","run":"u",
                "timestamp":"2027-01-01T00:00:00Z","profile":p,"preflight":{"ok":True,"reason":None},
                "runner_revision":"a"*40,"manifest_revision":"b"*40,"manifest_sha256":"f"*64,
                "protocol_sha256":replay.PROTOCOL_DIGEST}
        def fake(cid,lang,mode,work,timeout,*,tool):
            return {"status":"ok","reason":None,"elapsed_ns":15 if mode.endswith("edit") else 10,"command":cr.command(lang,tool,work),
                    "details":{"build_wall_ns":10,"artifact_verified_ns":15,"actual_sha256":cr.case_spec(cid)["oracles"][mode]}}
        paths={"rust":"/actual/rustc","noesis":"/actual/noesis"}
        with tempfile.TemporaryDirectory() as tmp:
            rows=list(cr.collect(manifest,header,Path(tmp),paths,fake))
        self.assertTrue(replay.reduce_run(manifest,"f"*64,[header,*rows])["complete"])
        rows[0]["command"][0]="/different/compiler"
        s=replay.reduce_run(manifest,"f"*64,[header,*rows])
        self.assertFalse(s["complete"])
        self.assertIsNone(s["cases"][0]["ratio"])
        self.assertIn("command mismatch",s["cases"][0]["reasons"])

    def test_unproven_compiler_and_full_ci_fail_before_timing(self):
        cpu=min(os.sched_getaffinity(0))
        # No alternate compiler can become a baseline from a caller-supplied revision.
        with patch("bench.evidence.build_reference.rustc_identity",return_value=fixture()["profile"]["tools"]["rustc"]):
            with self.assertRaisesRegex(ValueError,"receipt"):
                reg.host_profile("/usr/bin/true","/usr/bin/true",{},cpu,"smoke")
        with patch.dict(os.environ,{"CI":"true"}), \
             patch("bench.evidence.build_reference.rustc_identity",side_effect=AssertionError("tool probe started")):
            with self.assertRaisesRegex(ValueError,"non-CI"):
                reg.host_profile("/usr/bin/true","/usr/bin/true",{},cpu,"full")

    def test_source_hashes_pin_runner_and_reference_builder(self):
        h=reg.source_hashes()
        for f in ("compile_runner.py","compile_registration.py","build_reference.py","v1/compile.json"):
            self.assertEqual(h[f],cr.fingerprint(reg.HERE/f))

    def test_smoke_registration_cannot_be_full_run(self):
        self.assertTrue(hasattr(reg,"bound_cases"),"missing exact path binding")
        p=fixture()["profile"]
        p["permitted_run_kind"]="smoke"
        p["tools"]["rustc"]["path"]="/usr/bin/true"
        p["tools"]["noesis"]["path"]="/usr/bin/true"
        m={**fx.corpus(),"schema":"noesis.compile-registration/1","profile":p,"registration_required":False,
           "corpus_sha256":cr.fingerprint(fx.MANIFEST),"receipt":{}, "cases":reg.bound_cases(fx.corpus(),p)}
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp); mf=wd/"manifest.json"
            mf.write_text(json.dumps(m))
            a=SimpleNamespace(manifest=mf,mode="full",noesis=Path("/usr/bin/true"),
                              rustc=Path("/usr/bin/true"),out=wd/"run")
            with patch.object(cr,"commit_for",return_value="a"*40), \
                 patch.object(reg,"host_profile",side_effect=AssertionError("probe started")), \
                 patch.object(cr,"preflights",side_effect=AssertionError("preflight started")):
                self.assertEqual(cr.run(a),1)
            rows=replay.read_jsonl(a.out/"samples.jsonl")
            self.assertEqual(len(rows),793)
            self.assertIn("mode differs",rows[0]["preflight"]["reason"])
            self.assertTrue(all(x["status"]=="not_run" for x in rows[1:]))

    def test_git_128_retains_failed_cohort_and_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp); a=SimpleNamespace(manifest=fx.MANIFEST,mode="smoke",noesis=Path("/usr/bin/true"),
                                             rustc=Path("/usr/bin/true"),out=wd/"run")
            failure=subprocess.CalledProcessError(128,["git","rev-parse"],stderr=b"fatal: detected dubious ownership")
            with patch.object(cr,"git",side_effect=failure):
                self.assertEqual(cr.run(a),1)
            rows=replay.read_jsonl(a.out/"samples.jsonl")
            self.assertEqual(len(rows),73)
            self.assertIn("dubious ownership",rows[0]["preflight"]["reason"])
            self.assertIsNone(rows[0]["runner_revision"])
            self.assertTrue(all(r["status"]=="not_run" for r in rows[1:]))

    def test_driver_and_llvm_content_not_just_rustc_launcher(self):
        self.assertTrue(hasattr(reg,"implementation_libraries"),"missing compiler implementation identity")
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp)
            driver=wd/"librustc_driver-check.so"; llvm=wd/"libLLVM.so.99"
            driver.write_bytes(b"driver bytes"); llvm.write_bytes(b"LLVM version one")
            ldd=f"linux-vdso.so.1 (0x0)\nlibdriver => {driver} (0x0)\nlibllvm => {llvm} (0x1)"
            with patch.object(reg,"probe",return_value=ldd):
                first=reg.implementation_libraries("/toolchain/bin/rustc")
                llvm.write_bytes(b"LLVM changed")
                second=reg.implementation_libraries("/toolchain/bin/rustc")
                self.assertEqual(first[str(driver)],second[str(driver)])
                self.assertNotEqual(first[str(llvm)],second[str(llvm)])
                llvm.unlink()
                with self.assertRaises((OSError,ValueError)): reg.implementation_libraries("/toolchain/bin/rustc")
            with patch.object(reg,"probe",return_value="libdriver => not found"):
                with self.assertRaises(ValueError): reg.implementation_libraries("/toolchain/bin/rustc")
