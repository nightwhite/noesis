"""Exercise the public reducer on malformed or dishonest evidence, not its internals."""
import copy
import hashlib
import json
import random
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from bench.evidence import replay

LANG = ("rust","noesis")
BACKENDS = {"rust":"rustc-llvm","noesis":"noesis-llvm"}


def fixture():
    tools = {name:{"sha256":"8"*64,"version":"test-version"} for name in ("rustc","noesis","clang","linker")}
    tools["noesis"]["revision"]="c"*40
    profile = {
        "host":{"system":"Linux","machine":"x86_64","kernel":"test","os":"test","cpu":"test",
                "flags":["sse2"],"affinity":[0],"boot_fingerprint":"d"*64},
        "tools":tools,"effective_flags":{"rust":["-O"],"noesis":["--backend","llvm"]},
        "budgets":{"seconds":30,"address_space_bytes":2**31},
        "source_revision":"c"*40,"input_seed":106,"pairing_seed":106,
    }
    cases = [{"id":cid,"class":"kernel","modes":["exec"],
              "commands":{"exec":{lang:["test",lang] for lang in LANG}},
              "backends":{"exec":dict(BACKENDS)},"oracles":{"exec":"e"*64},
              "work_units":{"unit":"bytes","count":8}} for cid in ("a","b")]
    return {"track":"runtime","profile":profile,"cases":cases}


def independent_keys(manifest,kind):
    counts = {"full": (3,30), "smoke": (1,2)}[kind]
    for c in manifest["cases"]:
        for mode in c["modes"]:
            for phase,count,seed in zip(("warmup","measured"),counts,(107,106)):
                owners = ["rust"]*((count+1)//2)+["noesis"]*(count//2)
                random.Random(seed).shuffle(owners)
                for pair,owner in enumerate(owners):
                    yield c,mode,phase,pair,0,owner
                    yield c,mode,phase,pair,1,"noesis" if owner=="rust" else "rust"


def records(manifest):
    header = {"type":"header","schema":replay.SCHEMA,"run":"cli-test","track":"runtime",
              "kind":"full","manifest_sha256":"placeholder","protocol_sha256":replay.PROTOCOL_DIGEST,
              "timestamp":"2027-01-01T00:00:00Z","runner_revision":"a"*40,"manifest_revision":"b"*40,
              "profile":manifest["profile"],"preflight":{"ok":True,"reason":None}}
    rows=[]
    for c,m,ph,p,o,l in independent_keys(manifest,"full"):
        rows.append({"type":"observation","run":header["run"],"class":c["class"],"case":c["id"],"mode":m,
                     "phase":ph,"pair":p,"order":o,"language":l,"context_sha256":"placeholder",
                     "tool_sha256":manifest["profile"]["tools"].get("rustc" if l=="rust" else "noesis",{}).get("sha256"),
                     "elapsed_ns":(100 if l=="rust" else 50),"status":"ok","reason":None,"backend":BACKENDS[l],
                     "command":c["commands"][m][l],"work_units":c["work_units"],"details":{},
                     "metrics":{"peak_rss":{"value":100,"unit":"KiB","scope":"worker"},
                                "io":{"value":None,"unit":"bytes","scope":"worker","reason":"no I/O metric"}},
                     "oracle":{"status":"ok","expected_sha256":"e"*64,"actual_sha256":"e"*64}})
    return header,rows


class ReplayCLITest(unittest.TestCase):
    def setUp(self):
        self.manifest=fixture()

    def cli(self, header, rows, *, success=False):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            mf=root/"manifest.json"
            mf.write_text(json.dumps(self.manifest))
            header["manifest_sha256"]=hashlib.sha256(mf.read_bytes()).hexdigest()
            for r in rows:
                r["context_sha256"]=replay.digest(header)
            raw=root/"samples.jsonl"
            raw.write_text("\n".join(json.dumps(r) for r in [header]+rows)+"\n")
            out=root/"summary.json"
            proc=subprocess.run([sys.executable,"-m","bench.evidence.replay","--manifest",mf,"--raw",raw,"--out",out],
                                capture_output=True,text=True)
            self.assertTrue(out.is_file(),proc.stderr)
            summary=json.loads(out.read_text())
            self.assertEqual(proc.returncode,0 if success else 1, summary)
            self.assertEqual(summary["complete"],success)
            self.assertEqual(summary["headline_eligible"],success and header["kind"]=="full")
            if not success:
                self.assertTrue(summary["reasons"])
            return summary

    def test_valid_full(self):
        h,r=records(self.manifest)
        self.assertEqual(self.cli(h,r,success=True)["classes"][0]["geomean"],2)

    def test_invalid_empty_provenance(self):
        for key,value in (("host",{}),("tools",{}),("effective_flags",{}),("budgets",{}),
                          ("source_revision",None),("input_seed",None)):
            with self.subTest(key=key):
                self.manifest=fixture()
                self.manifest["profile"][key]=value
                h,r=records(self.manifest)
                s=self.cli(h,r)
                self.assertTrue(any(key in reason for reason in s["reasons"]))
                self.assertTrue(all(c["geomean"] is None for c in s["classes"]))

    def test_backend_is_bound(self):
        h,r=records(self.manifest)
        r[0]["backend"]="unrelated"
        s=self.cli(h,r)
        self.assertTrue(any("backend" in e for e in s["reasons"]))

    def test_duplicate_case_ids_in_disjoint_modes(self):
        duplicate=copy.deepcopy(self.manifest["cases"][0])
        duplicate["modes"]=["other"]
        for key in ("commands","backends","oracles"):
            duplicate[key]["other"]=duplicate[key].pop("exec")
        self.manifest["cases"].append(duplicate)
        h,r=records(self.manifest)
        s=self.cli(h,r)
        self.assertTrue(any("duplicate" in e and "case" in e for e in s["reasons"]))

    def test_empty_modes_case_visible_and_ineligible(self):
        self.manifest["cases"].append({"id":"empty","class":"kernel","modes":[]})
        h,r=records(self.manifest)
        s=self.cli(h,r)
        self.assertTrue(any(c["case"]=="empty" for c in s["cases"]))

    def test_null_oracle_failure_keeps_other_cases_and_reason(self):
        h,r=records(self.manifest)
        r[0].update(status="worker_error",reason="process died with signal 9",oracle=None,metrics=None,elapsed_ns=None)
        s=self.cli(h,r)
        self.assertEqual({c["case"] for c in s["cases"]},{"a","b"})
        self.assertTrue(any("signal 9" in e for e in s["reasons"]))
        self.assertIsNone(s["classes"][0]["geomean"])
        self.assertIsNone(s["cases"][0]["ratio"])
        self.assertIsNotNone(s["cases"][1]["ratio"])

    def test_strict_types_and_tool_binding(self):
        for changes in ({"order":False},{"tool_sha256":"0"*64},{"work_units":{"unit":"bytes","count":8.0}}):
            with self.subTest(changes=changes):
                h,r=records(self.manifest)
                # Order zero is equal to False in Python, but not in JSON.
                self.assertEqual(r[0]["order"],0)
                r[0].update(changes)
                self.cli(h,r)
        h,r=records(self.manifest)
        h["profile"]=copy.deepcopy(self.manifest["profile"])
        h["profile"]["host"]["affinity"]=[False]
        self.cli(h,r)

    def test_duplicate_mode_and_reordered_rows_rejected(self):
        h,r=records(self.manifest)
        r[0],r[1]=r[1],r[0]
        self.cli(h,r)
        self.manifest["cases"][0]["modes"].append("exec")
        h,r=records(self.manifest)
        self.cli(h,r)

    def test_bad_jsonl_does_not_erase_known_failures(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            mf=root/"manifest.json"
            mf.write_text(json.dumps(self.manifest))
            h,r=records(self.manifest)
            h["manifest_sha256"]=hashlib.sha256(mf.read_bytes()).hexdigest()
            r[0].update(status="worker_error",reason="signal 9",elapsed_ns=None,oracle=None,metrics=None)
            for row in r:
                row["context_sha256"]=replay.digest(h)
            raw=root/"samples.jsonl"
            rows=[json.dumps(h)]+[json.dumps(row) for row in r]
            rows[2]="{bad json"
            rows[5]=rows[5].replace('"elapsed_ns": 100', '"elapsed_ns": 1e9999').replace('"elapsed_ns": 50', '"elapsed_ns": 1e9999')
            rows[3]=rows[3].replace('"order":','"order": 0, "order":',1)
            raw.write_text("\n".join(rows)+"\n")
            out=root/"summary.json"
            proc=subprocess.run([sys.executable,"-m","bench.evidence.replay","--manifest",mf,"--raw",raw,"--out",out],
                                 capture_output=True,text=True)
            self.assertEqual(proc.returncode,1)
            s=json.loads(out.read_text())
            self.assertEqual({c["case"] for c in s["cases"]},{"a","b"})
            self.assertTrue(any("signal 9" in x for x in s["reasons"]))
            self.assertTrue(any("line 3" in x for x in s["reasons"]))
            self.assertTrue(any("duplicate" in x and "line 4" in x for x in s["reasons"]))
            self.assertTrue(any("line 6" in x and "number" in x for x in s["reasons"]))

    def test_independent_unequal_case_math_and_smoke(self):
        h,r=records(self.manifest)
        for row in r:
            pair=row["pair"]
            if row["phase"]=="measured":
                if row["case"]=="a":
                    row["elapsed_ns"]=(pair+1) if row["language"]=="rust" else 2
                else:
                    row["elapsed_ns"]=1 if row["language"]=="rust" else 4
        s=self.cli(h,r,success=True)
        a,b=s["cases"]
        self.assertEqual(a["ratio"]["p50"],7.5)
        self.assertEqual(a["ratio"]["p95"],14.5)
        self.assertEqual(a["ratio"]["p99"],15)
        self.assertEqual(a["losing_pairs"],1)
        self.assertEqual(b["losing_pairs"],30)
        self.assertAlmostEqual(s["classes"][0]["geomean"], (7.5*0.25)**0.5)
        h["kind"]="smoke"
        r=[row for row in r if row["pair"]<(1 if row["phase"]=="warmup" else 2)]
        expected={}
        for c,m,ph,p,o,l in independent_keys(self.manifest,"smoke"):
            expected[(c["id"],m,ph,p,l)]=o
        for row in r:
            row["order"]=expected[(row["case"],row["mode"],row["phase"],row["pair"],row["language"])]
        r.sort(key=lambda row:(row["case"],row["phase"]=="measured",row["pair"],row["order"]))
        self.cli(h,r,success=True)

    def test_missing_metric_value_and_reason_are_not_explicit_null(self):
        h,r=records(self.manifest)
        r[0]["metrics"]["io"].pop("value")
        self.cli(h,r)
        h,r=records(self.manifest)
        r[0].pop("reason")
        self.cli(h,r)
