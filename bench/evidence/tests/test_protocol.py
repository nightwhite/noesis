import copy
import unittest
from collections import Counter

from bench.evidence import replay
from bench.evidence.pairing import schedule


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.profile={"host":{"cpu":"test"},"tools":{"cc":"test"},"effective_flags":{"cc":["-O"]},
                      "budgets":{"seconds":1},"source_revision":"c"*40,"input_seed":7,"pairing_seed":106}
        self.m={"track":"runtime","profile":self.profile,"cases":[
            {"id":i,"class":"kernel","modes":["exec"],"commands":{"exec":{"rust":["test"],"noesis":["test"]}},
             "oracles":{"exec":"e"*64},"work_units":{"unit":"bytes","count":8}} for i in ("a","b")]}
        self.h={"type":"header","run":"u","schema":replay.SCHEMA,"track":"runtime","kind":"full",
                "manifest_sha256":"1"*64,"protocol_sha256":replay.PROTOCOL_DIGEST,"profile":self.profile,
                "timestamp":"2027-01-01T00:00:00Z","runner_revision":"2"*40,"preflight":{"ok":True,"reason":None}}
        self.rows=[]
        for c,m,ph,p,o,l in replay.keys(self.m,self.h):
            row={"type":"observation","run":"u","case":c["id"],"class":c["class"],"mode":m,"phase":ph,
                 "pair":p,"order":o,"language":l,"context_sha256":replay.digest(self.h),
                 "elapsed_ns":((100,90,400) if l=="rust" else (50,90,100))[p%3],
                 "status":"ok","reason":None,"backend":"test","command":["test"],"work_units":c["work_units"],
                 "metrics":{"peak_rss":{"value":None,"reason":"test","unit":"KiB","scope":"worker"},
                            "io":{"value":None,"reason":"test","unit":"bytes","scope":"worker"}},
                 "details":{},"oracle":{"status":"ok","expected_sha256":"e"*64,"actual_sha256":"e"*64}}
            self.rows.append(row)

    def reduce(self):
        return replay.reduce_run(self.m,"1"*64,[self.h]+self.rows)

    def invalid(self):
        s=self.reduce()
        self.assertFalse(s["complete"])
        self.assertIsNone(s["classes"][0]["geomean"])
        self.assertTrue(s["reasons"])
        return s

    def test_schedule(self):
        orders=schedule(30,106)
        self.assertEqual(Counter(p[0] for p in orders),{"rust":15,"noesis":15})
        self.assertEqual(orders,schedule(30,106))
        self.assertNotEqual(orders,schedule(30,107))
        self.assertTrue(all(set(o)=={"noesis","rust"} for o in orders))

    def test_median_within_pairs(self):
        s=self.reduce()
        self.assertTrue(s["complete"],s["reasons"])
        self.assertEqual(s["cases"][0]["ratio"]["p50"],2)
        self.assertEqual(s["classes"][0]["geomean"],2)
        self.assertEqual(len(s["cases"][0]["paired_ratios"]),30)
        self.assertEqual(s["cases"][0]["noesis_ns"]["p99"],100)

    def test_missing_duplicate_and_omitted_case(self):
        orig=self.rows
        for r in (orig[1:],orig+[orig[1]],[r for r in orig if r["case"]=="a"]):
            self.rows=r
            self.invalid()

    def test_bad_header_or_mixed_host(self):
        orig=self.h
        for edits in ({"schema":"invalid"},{"manifest_sha256":"9"*64},{"protocol_sha256":"0"*64},
                      {"profile":{**copy.deepcopy(self.profile),"host":{"cpu":"other"}}},
                      {"preflight":{"ok":False,"reason":"failed control"}}):
            self.h={**orig,**edits}
            for row in self.rows:
                row["context_sha256"]=replay.digest(self.h)
            self.invalid()

    def test_failures_preserved(self):
        orig=self.rows[0]
        for edits in ({"elapsed_ns":0},{"status":"timeout","reason":"30s"},{"status":"worker_error","reason":"killed"},
                      {"oracle":{"status":"wrong","expected_sha256":"e"*64,"actual_sha256":"f"*64}}):
            self.rows[0]={**orig,**edits}
            case=self.invalid()["cases"][0]
            self.assertIsNone(case["ratio"])
            self.assertTrue(case["reasons"])

    def test_foreign_member_or_flag_drift(self):
        orig=self.rows[0]
        for edits in ({"case":"unknown"},{"order":1-orig["order"]},{"class":"different"},
                      {"context_sha256":"7"*64},{"command":["test","--skip-checks"]}):
            self.rows[0]={**orig,**edits}
            self.invalid()

    def test_equal_but_unregistered_oracle(self):
        self.rows[0]["oracle"].update(actual_sha256="d"*64,expected_sha256="d"*64)
        self.invalid()
