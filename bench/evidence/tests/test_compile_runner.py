"""Real subprocess + ELF oracles, using tiny compiler substitutes to induce faults."""
import importlib.util
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


class CompileRunner(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("bench.evidence.compile_runner"),
                             "missing compile measurement runner")
        from bench.evidence.compile_runner import measure_build, negative_control
        self.measure, self.negative = measure_build, negative_control
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)
        for name, args in (("14", []), ("21", []), ("lib", ["-shared","-fPIC"])):
            subprocess.run(["cc",*args,"-xc","-","-o",str(self.tmp/name)],
                           input=f"int main(void){{return {14 if name=='lib' else name};}}",
                           text=True, check=True)
        subprocess.run(["cc","-xc","-","-o",str(self.tmp/"signals")],
                       input="#include <signal.h>\nint main(void){raise(SIGTERM);}",text=True,check=True)
        self.tool = self.tmp/"compiler"
        self.tool.write_text("""#!/usr/bin/python3
import pathlib, sys, shutil, time
args=sys.argv[1:]; root=pathlib.Path(args[1]); out=pathlib.Path(args[-1])
cache=pathlib.Path(args[args.index('--cache-dir')+1]); here=pathlib.Path(__file__).parent
flag=(here/'mode').read_text(); code=(root.parent/'helper.noe').read_text()
if 'true' in code and flag!='wrong-negative':
 if flag=='error-with-output': shutil.copy2(here/'14',out)
 msg={'unrelated':'linker not found','different-source':'elsewhere.rs: expected i64; bool found'}.get(flag,"error in `fn helper__helper_fn`: expected i64; bool found")
 print(msg, file=sys.stderr); sys.exit(1)
key='21' if 'x * 3' in code else '14'
hit=(cache/key).exists()
if flag=='stale': key='14'
if flag=='wait': time.sleep(3)
if flag=='delay': time.sleep(.08)
if flag=='ir': out.write_text('declare i32 @main()'); out.chmod(0o755)
elif flag!='omit': shutil.copy2(here/({'dylib':'lib','signal':'signals'}.get(flag,key)),out)
(cache/key).touch()
print('target=x86_64-pc-linux-gnu, backend=llvm, cache='+('off' if flag=='off' else ('hit' if hit else 'miss'))+', 0 bounds checks statically eliminated')
""")
        self.tool.chmod(0o755)
        self.serial = 0

    def run_case(self, mode="ok", scenario="clean", timeout=5, control=False):
        (self.tmp/"mode").write_text(mode)
        self.serial += 1
        work = self.tmp/f"w{self.serial}"
        if control:
            return self.negative("scale", "noesis", work, timeout, tool=self.tool)
        return self.measure("scale","noesis",scenario,work,timeout,tool=self.tool)

    def test_nonzero_exit_endpoints_and_fresh_caches(self):
        for mode in ("clean","cold_edit","warm_edit","warm_noop"):
            row=self.run_case("delay",mode)
            self.assertEqual(row["status"], "ok", row)
            d=row["details"]
            self.assertEqual(d["program"]["exit_code"], 21 if mode.endswith("edit") else 14)
            self.assertGreater(d["build_wall_ns"],70_000_000)
            self.assertGreater(d["artifact_verified_ns"],d["build_wall_ns"])
            self.assertEqual(row["elapsed_ns"],d["artifact_verified_ns" if mode.endswith("edit") else "build_wall_ns"])
            self.assertEqual(d["cache_before_files"]>0, mode.startswith("warm"))
            self.assertEqual(d["cache_label"],"hit" if mode=="warm_noop" else "miss")

    def test_stale_missing_wrong_kind_disabled_and_timeout_never_score(self):
        for fault, status, scenario in (("stale","wrong_output","warm_edit"),("omit","artifact_error","clean"),
                                        ("ir","artifact_error","clean"),("dylib","artifact_error","clean"),
                                        ("off","cache_mismatch","clean"),("wait","build_timeout","clean"),
                                        ("signal","program_error","clean")):
            with self.subTest(fault=fault):
                row=self.run_case(fault,scenario,.4 if fault=="wait" else 5)
                self.assertEqual(row["status"], status, row)
                self.assertIsNone(row["elapsed_ns"])

    def test_invalid_after_valid_needs_type_diagnostic_and_no_artifact(self):
        for mode, expected in (("ok",True),("wrong-negative",False),("unrelated",False),("different-source",False),("error-with-output",False)):
            with self.subTest(mode=mode):
                control=self.run_case(mode,control=True)
                self.assertEqual(control["ok"], expected, control)
                self.assertTrue(control["prime"]["program"]["exit_code"]==14)

