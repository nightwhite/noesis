"""Public replay must never pool cold/warm or reward drift, missing rows or failures."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.evidence import compile_fixtures as fx, compile_runner as cr, replay
from bench.evidence.tests.test_replay_cli import fixture


class CompileReplay(unittest.TestCase):
    def test_cli_unregistered_host_is_failure_with_replayable_artifacts(self):
        with TemporaryDirectory() as td:
            out=Path(td)/"run"
            p=subprocess.run([sys.executable,"-m","bench.evidence.compile_runner","--manifest",str(fx.MANIFEST),
                              "--noesis","/absent/noesis","--rustc","/absent/rustc","--mode","smoke","--out",str(out)],
                             capture_output=True)
            self.assertNotEqual(p.returncode,0,"unregistered host is not a successful empty run")
            raw=replay.read_jsonl(out/"samples.jsonl")
            self.assertEqual(len(raw),73)
            self.assertFalse(raw[0]["preflight"]["ok"])
            self.assertTrue(all(r["elapsed_ns"] is None for r in raw[1:]))
            self.assertFalse(json.loads((out/"summary.json").read_text())["headline_eligible"])

    def test_separate_modes_preserve_failed_timeout_or_drift(self):
        self.assertTrue(hasattr(cr,"collect"), "missing shared replay integration")
        m=fx.corpus(); m["profile"]=fixture()["profile"]
        h={"type":"header","schema":replay.SCHEMA,"track":"compile","kind":"smoke","run":"unit",
           "timestamp":"2027-01-01T00:00:00Z","profile":m["profile"],"preflight":{"ok":True,"reason":None},
           "runner_revision":"a"*40,"manifest_revision":"b"*40,"protocol_sha256":replay.PROTOCOL_DIGEST,
           "manifest_sha256":"f"*64}
        def member(c,lang,mode,work,timeout,*,tool):
            return {"status":"ok","reason":None,"elapsed_ns":10,"command":cr.command(lang,tool,work),
                    "details":{"actual_sha256":fx.corpus()["cases"][list(fx.EXITS).index(c)]["oracles"][mode]}}
        with TemporaryDirectory() as td:
            rows=list(cr.collect(m,h,Path(td),{"rust":"/r","noesis":"/n"},member))
        self.assertEqual(sum(r["phase"]=="measured" for r in rows),48)
        good=replay.reduce_run(m,"f"*64,[h,*rows])
        self.assertTrue(good["complete"],good["reasons"]); self.assertFalse(good["headline_eligible"])
        self.assertEqual(len(good["classes"]),4)
        for typ in ("timeout","missing","command","version","negative"):
            hs,rs=copy.deepcopy(h),copy.deepcopy(rows)
            if typ=="timeout": rs[3].update(status="build_timeout",reason="deadline")
            elif typ=="missing": del rs[3]
            elif typ=="command": rs[3]["command"][-2]="--emit-ir"
            elif typ=="version": rs[3]["tool_sha256"]="0"*64
            else: hs["preflight"]={"ok":False,"reason":"invalid source compiled"}
            s=replay.reduce_run(m,"f"*64,[hs,*rs])
            self.assertFalse(s["complete"]); self.assertIsNone(s["cases"][0]["ratio"],typ)
            self.assertIsNone(s["classes"][0]["geomean"])
            if typ=="negative": self.assertTrue(all(c["ratio"] is None for c in s["cases"]))

