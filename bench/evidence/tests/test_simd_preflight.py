"""Offline CLI tests. All elapsed values and identities are synthetic."""
from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

MODULE = "bench.evidence.simd_preflight"
REVS = {
    "reference": "f355b280d8d1e2618ce0884a8791224009fdbb82",
    "first_guard": "4cba722e5be966c783655c9f88c128a0d84ebaf2",
    "memo": "d800539daddf5578b6c53fed32465e370b8896af",
    "safe": "42710cda653d655716d7b4e22b4110b3f1a255ec",
    "candidate": "b" * 40,
}
PAIRS = {"before_guard": ("reference", "first_guard"),
         "after_memo": ("reference", "memo"),
         "historical": ("reference", "candidate"),
         "current": ("safe", "candidate"), "aa": ("safe", "safe")}
DIGEST = lambda s: hashlib.sha256(s.encode()).hexdigest()


def registration():
    cells = {f"dot-{n}": None for n in (0, 4, 67)}
    cells.update({f"q8-{r}x{w}": r for r, w in
                  itertools.product((1, 8, 64, 2048), (15, 16, 64, 256))})
    variants = {}
    for role, rev in REVS.items():
        # Identical memo and safe payloads are legitimate, not independent binaries.
        artifact = "memo" if role == "safe" else role
        variants[role] = {"revision": rev, "dot": DIGEST(artifact + "dot"),
                          "q8": DIGEST(artifact + "q8")}
    registrations = {c: {"input": DIGEST("fixture" + c), "expected": DIGEST("oracle" + c),
                         "calls": {"first": 1, "steady": 4}} for c in cells}
    provenance = {k: DIGEST(k) for k in
                  ("driver", "fixtures", "oracle", "profile", "build", "commands", "reload")}
    schedule = []
    for s, b, c, phase, cmp in itertools.product(
            ("session1", "session2"), range(20), cells, ("first", "steady"), PAIRS):
        pair = f"{s}/{phase}/{c}/{cmp}/{b}"
        schedule.append({"id": pair, "first": "right" if b % 2 else "left"})
    return {"schema": "simd-plan-v1", "sessions": ["session1", "session2"],
            "order_seed": 318, "input_seed": 47, "provenance": provenance,
            "variants": variants, "cells": registrations, "schedule": schedule}


def recorded(plan, pair):
    pid, first = pair["id"], pair["first"]
    _, phase, cell, cmp, _ = pid.split("/")
    kernel = cell.split("-")[0]
    calls = plan["cells"][cell]["calls"][phase]
    rows = int(cell.split("-")[1].split("x")[0]) if kernel == "q8" else None
    arms = []
    for side, role, elapsed in zip(("left", "right"), PAIRS[cmp], (80, 144)):
        variant = plan["variants"][role]
        arms.append({"id": pid, "side": side, "role": role,
                     "revision": variant["revision"], "artifact": variant[kernel],
                     "input": plan["cells"][cell]["input"], "output": plan["cells"][cell]["expected"],
                     "validated_elements": calls * (rows or 1), "unit": "wall_ns",
                     "elapsed": elapsed, "calls": calls, "rows": None if rows is None else calls * rows})
    return {"id": pid, "observations": arms if first == "left" else list(reversed(arms))}


def control_receipts(plan):
    controls = {}
    for role in ("safe", "candidate"):
        controls[role] = {}
        for kernel in ("dot", "q8"):
            controls[role][kernel] = {
                "artifact": plan["variants"][role][kernel], "log_sha256": DIGEST(role + kernel),
                "native_vector_witness" if kernel == "dot" else "native_output": True,
                "guests": {g: {"no_library": True, "scalar_output": True}
                           for g in ("Haswell", "Haswell,-xsave", "qemu64")}}
    return controls


def jsonline(value):
    return json.dumps(value, separators=(",", ":")) + "\n"


class ReceiptCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.dir = Path(cls.temp.name)
        cls.plan = registration()
        cls.pfile = cls.dir / "plan"
        cls.pfile.write_text(jsonline(cls.plan))
        cls.pin = hashlib.sha256(cls.pfile.read_bytes()).hexdigest()
        cls.header = {"schema": "simd-raw-v1", "plan_sha256": cls.pin,
                      "provenance": cls.plan["provenance"], "controls": control_receipts(cls.plan)}
        cls.raw = cls.dir / "raw"
        with cls.raw.open("w") as f:
            f.write(jsonline(cls.header))
            for pair in cls.plan["schedule"]:
                f.write(jsonline(recorded(cls.plan, pair)))

    def invoke(self, raw=None, plan=None, pin=None, *extra):
        return subprocess.run([sys.executable, "-m", MODULE, "--plan", str(plan or self.pfile),
                               "--plan-sha256", pin or self.pin, "--raw", str(raw or self.raw),
                               *extra], text=True, capture_output=True)

    def test_full_grid_known_numerators_and_aliases(self):
        pid = "session2/steady/q8-8x16/current/1"  # deliberately right first
        result = self.invoke(None, None, None, "--show-pair", pid)
        self.assertEqual(result.returncode, 0, result.stderr)
        out = json.loads(result.stdout)
        self.assertEqual(out["status"], "structurally_consistent_only")
        self.assertEqual(out["paired_receipts"], 7600)
        self.assertEqual(out["phase_cells"], 38)
        self.assertEqual(out["artifact_aliases"]["dot"], [["memo", "safe"]])
        p = out["pair"]
        # 144/4 - 80/4 ns/call; (144-80)/(4 calls * 8 rows/call) ns/row.
        self.assertEqual(p["right_minus_left_ns_per_call"], "16")
        self.assertEqual(p["right_minus_left_ns_per_row"], "2")
        self.assertIsNone(out["performance_verdict"])
        self.assertIsNone(out["host_eligibility"])

    def test_reports_digest_of_exact_replayed_bytes(self):
        # Binary hashing must not collapse CRLF into LF.
        path = self.dir / "windows-lines"
        with self.raw.open("rb") as src, path.open("wb") as dst:
            for line in src:
                dst.write(line.rstrip(b"\n") + b"\r\n")
        result = self.invoke(path)
        self.assertEqual(result.returncode, 0, result.stderr)
        parsed = json.loads(result.stdout)
        self.assertEqual(parsed.get("plan_sha256"), self.pin)
        self.assertEqual(parsed.get("raw_sha256"), hashlib.sha256(path.read_bytes()).hexdigest())

    def test_dot_has_no_row_denominator(self):
        res = self.invoke(None, None, None, "--show-pair", "session1/first/dot-0/aa/0")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIsNone(json.loads(res.stdout)["pair"]["right_minus_left_ns_per_row"])

    def rejects(self, result, term):
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn(term, result.stderr.lower())
        self.assertEqual(result.stdout, "")

    def test_external_pin_not_raw_self_endorsement(self):
        self.rejects(self.invoke(pin="0" * 64), "plan digest")

    def test_bad_plans(self):
        for key, edit in [
            ("control", lambda p: p["variants"]["safe"].update(revision="0" * 40)),
            ("artifact", lambda p: p["variants"]["safe"].update(dot=p["variants"]["safe"]["q8"])),
            ("artifact", lambda p: p["variants"]["candidate"].update(dot=p["variants"]["memo"]["q8"])),
            ("cell", lambda p: p["cells"].pop("q8-2048x256")),
            ("session", lambda p: p["sessions"].reverse() or p["sessions"].__setitem__(1, "session2")),
            ("schedule", lambda p: p["schedule"].__setitem__(3, p["schedule"][0])),
            ("schedule", lambda p: p["schedule"].pop()),
            ("balance", lambda p: p["schedule"][0].update(first="right")),
            ("calls", lambda p: p["cells"]["dot-4"]["calls"].update(first=True)),
            ("provenance", lambda p: p["provenance"].pop("oracle")),
        ]:
            with self.subTest(key=key):
                p = registration()
                edit(p)
                path = self.dir / "changed-plan"
                path.write_text(jsonline(p))
                self.rejects(self.invoke(plan=path, pin=hashlib.sha256(path.read_bytes()).hexdigest()), key)

    def test_bad_raw_headers_and_duplicate_json(self):
        path = self.dir / "bad"
        for h, msg in [(dict(self.header, plan_sha256="0" * 64), "digest"),
                       (dict(self.header, provenance={}), "provenance")]:
            path.write_text(jsonline(h))
            self.rejects(self.invoke(path), msg)
        path.write_text('{"schema":"x","schema":"y"}\n')
        self.rejects(self.invoke(path), "duplicate")

    def test_failed_or_unbound_controls_are_not_evidence(self):
        checks = [
            (lambda c: c["safe"]["dot"].update(native_vector_witness=False), "native_vector_witness"),
            (lambda c: c["candidate"]["q8"].update(native_output=1), "native_output"),
            (lambda c: c["safe"]["q8"]["guests"]["Haswell"].update(no_library=False), "no_library"),
            (lambda c: c["candidate"]["dot"]["guests"]["qemu64"].update(scalar_output=False),
             "scalar_output"),
            (lambda c: c["safe"]["dot"]["guests"].pop("Haswell,-xsave"), "guests"),
            (lambda c: c["candidate"]["q8"].update(artifact=DIGEST("not the timed artifact")), "artifact"),
            (lambda c: c["safe"]["dot"].update(log_sha256="missing"), "log_sha256"),
        ]
        for edit, reason in checks:
            with self.subTest(reason=reason):
                h = deepcopy(self.header)
                edit(h["controls"])
                path = self.dir / "bad-controls"
                path.write_text(jsonline(h))
                self.rejects(self.invoke(path), reason)

    def test_rejects_missing_extra_and_reordered_pairs(self):
        raw = self.dir / "bad"
        first = jsonline(recorded(self.plan, self.plan["schedule"][0]))
        raw.write_text(jsonline(self.header) + first)
        self.rejects(self.invoke(raw), "missing")
        raw.write_text(jsonline(self.header) + first * 2)
        self.rejects(self.invoke(raw), "pair id")
        with self.raw.open() as src, raw.open("w") as dst:
            import shutil
            shutil.copyfileobj(src, dst)
            dst.write(first)
        self.rejects(self.invoke(raw), "extra")

    def test_rejects_wrong_member_oracle_counts_units_and_order(self):
        path = self.dir / "bad"
        for field, value in [("id", "mispaired"), ("role", "memo"), ("side", "right"),
                             ("revision", "0" * 40), ("artifact", "a" * 64),
                             ("input", "0" * 64), ("output", "f" * 64),
                             ("validated_elements", 0), ("unit", "us"), ("elapsed", False),
                             ("calls", 2), ("rows", 0)]:
            with self.subTest(field=field):
                r = recorded(self.plan, self.plan["schedule"][0])
                r["observations"][0][field] = value
                path.write_text(jsonline(self.header) + jsonline(r))
                self.rejects(self.invoke(path), field)

    def test_rejects_q8_per_call_instead_of_total_rows_and_wrong_aa(self):
        for cmp, field, value in [("historical", "rows", 8), ("aa", "artifact", "0" * 64)]:
            with self.subTest(cmp=cmp):
                target = f"session1/steady/q8-8x16/{cmp}/0"
                path = self.dir / "bad"
                with path.open("w") as f:
                    f.write(jsonline(self.header))
                    for item in self.plan["schedule"]:
                        pair = recorded(self.plan, item)
                        if item["id"] == target:
                            pair["observations"][1][field] = value
                            f.write(jsonline(pair))
                            break
                        f.write(jsonline(pair))
                self.rejects(self.invoke(path), field)
