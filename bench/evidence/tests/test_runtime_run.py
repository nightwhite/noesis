import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from bench.evidence import replay
from bench.evidence.runtime import collect, measure, execute, WorkerFailure
from bench.evidence.preregister_runtime import case_spec, source_hashes, build_corpus, frozen_corpus
from bench.evidence.runtime_oracles import canonical, input_bytes, layout
from bench.evidence.tests.test_replay_cli import fixture


class RuntimeRunnerTest(unittest.TestCase):
    def setUp(self):
        self.data=b"one,two\n"
        self.case=case_spec("csv",self.data)
        self.profile=fixture()["profile"]
        self.manifest={"track":"runtime","profile":self.profile,"cases":[self.case]}
        self.header={"type":"header","schema":replay.SCHEMA,"run":"test","track":"runtime","kind":"smoke",
                     "manifest_sha256":"e"*64,"protocol_sha256":replay.PROTOCOL_DIGEST,"profile":self.profile,
                     "timestamp":"2027-01-01T00:00:00Z","runner_revision":"a"*40,"manifest_revision":"b"*40,
                     "preflight":{"ok":True,"reason":None}}

    def test_corpus_fingerprints_and_arguments(self):
        for name in ("ring","lz4","csv"):
            item=case_spec(name,input_bytes(name,128))
            self.assertEqual(item["layout"],layout(name,128))
            self.assertEqual(len(item["input_sha256"]),64)
            self.assertIn(name+".noe",source_hashes())
            self.assertIn("--no-cache",item["build"]["noesis"])
            self.assertIn("target-cpu=native",item["build"]["rust"])
            self.assertEqual(len(item["oracles"]["execute"]),64)
        self.assertEqual({c["id"] for c in build_corpus()["cases"]},{"ring","lz4","csv"})

    def test_frozen_corpus_has_concrete_full_size_inputs_oracles_and_origin(self):
        corpus=frozen_corpus()
        self.assertEqual(corpus,build_corpus())
        self.assertEqual(corpus["origin"]["revision"],"f355b280d8d1e2618ce0884a8791224009fdbb82")
        self.assertEqual([c["input_bytes"] for c in corpus["cases"]],[8*1048576,1048576,4194304])
        self.assertEqual(corpus["small_goldens"]["csv"]["input_hex"],"612c22622c63220a")
        self.assertNotEqual(corpus["cases"][0]["class"],corpus["cases"][2]["class"])

    def test_timeout_is_never_retried_and_later_pairs_continue(self):
        calls=[]
        def worker(case,cmd):
            calls.append(cmd)
            if len(calls)==3:
                raise subprocess.TimeoutExpired(cmd,30,output=b"partial",stderr=b"timeout log")
            return {"elapsed_ns":10,"actual_sha256":case["oracles"]["execute"],"peak_rss_kib":123,
                    "output_bytes":case["output_bytes"],"valid":True}
        rows=list(collect(self.manifest,self.header,worker))
        self.assertEqual(len(rows),6)
        self.assertEqual(sum(r["status"]=="timeout" for r in rows),1)
        self.assertEqual(rows[2]["details"]["stdout"],"partial")
        self.assertEqual(rows[-1]["status"],"ok")
        self.assertEqual({r["language"] for r in rows if r["phase"]=="measured" and r["order"]==0},{"rust","noesis"})
        summary=replay.reduce_run(self.manifest,"e"*64,[self.header]+rows)
        self.assertIsNone(summary["classes"][0]["geomean"])
        self.assertFalse(summary["headline_eligible"])

    def test_worker_fresh_inputs_output_and_clock_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp)
            (wd/"csv.input").write_bytes(self.data)
            report=json.dumps({"kernel_ns":12,"peak_rss_kib":100,"output_bytes":self.case["output_bytes"]})
            gold=canonical("csv",self.data)
            (wd/"gold").write_bytes(gold)
            cmd=self.case["commands"]["execute"]["rust"]
            for succeeds in (True,False):
                script="cp gold result.bin\n" if succeeds else ""
                (wd/"driver").write_text("#!/bin/sh\n"+script+"echo '"+report+"'\n")
                os.chmod(wd/"driver",0o755)
                clock=iter([100,180]).__next__
                if succeeds:
                    result=measure(self.case,cmd,wd,self.data,gold,clock=clock)
                    self.assertEqual(result["elapsed_ns"],80)
                    self.assertTrue(result["valid"])
                else:
                    with self.assertRaises(WorkerFailure):
                        measure(self.case,cmd,wd,self.data,gold,clock=clock)
            (wd/"csv.input").write_bytes(b"drift")
            with self.assertRaisesRegex(ValueError,"input file drift"):
                measure(self.case,cmd,wd,self.data,gold)

    def test_wrong_full_output_has_fingerprint_but_no_score(self):
        def worker(case,cmd):
            return {"elapsed_ns":10,"actual_sha256":"0"*64,"peak_rss_kib":12,"output_bytes":8,"valid":False}
        rows=list(collect(self.manifest,self.header,worker))
        self.assertTrue(all(r["status"]=="wrong_output" and r["oracle"]["actual_sha256"]=="0"*64 for r in rows))
        self.assertIsNone(replay.reduce_run(self.manifest,"e"*64,[self.header]+rows)["cases"][0]["ratio"])

    def test_failed_preflight_emits_full_failure_cohort_without_worker(self):
        self.header["preflight"]={"ok":False,"reason":"missing compiler"}
        rows=list(collect(self.manifest,self.header,lambda *_: self.fail("must not time an invalid preflight")))
        self.assertEqual(len(rows),6)
        self.assertTrue(all(r["status"]=="not_run" for r in rows))
        summary=replay.reduce_run(self.manifest,"e"*64,[self.header]+rows)
        self.assertTrue(any("missing compiler" in r for r in summary["reasons"]))

    def test_real_timeout_kills_group_and_preserves_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp)
            with self.assertRaises(subprocess.TimeoutExpired) as ctx:
                execute(["/bin/sh","-c","echo started; sleep 5 & wait"],wd,0.15,bounded=True)
            self.assertIn(b"started",ctx.exception.output)

    def test_cli_build_must_report_verified_llvm_without_cache(self):
        from bench.evidence.runtime import build_case
        with tempfile.TemporaryDirectory() as tmp:
            wd=Path(tmp)
            cli=wd/"noesis"
            cli.write_text("#!/bin/sh\necho 'compiled (backend=native, cache=hit)'\n")
            os.chmod(cli,0o755)
            logs=[]
            with self.assertRaisesRegex(ValueError,"backend/cache"):
                build_case(wd,["./noesis","build"],logs)
            self.assertIn("backend=native",logs[0]["stdout"])
            cli.write_text("#!/bin/sh\necho 'compiled (backend=llvm, cache=off, 4 bounds checks statically eliminated)'\n")
            build_case(wd,["./noesis","build"],logs)
