"""Corpus contract: every edit changes precisely one source, on both sides."""
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class CompileFixtures(unittest.TestCase):
    def test_paired_trees_and_oracles(self):
        self.assertIsNotNone(importlib.util.find_spec("bench.evidence.compile_fixtures"),
                             "missing compile fixture generator")
        from bench.evidence import compile_fixtures as f
        manifest = json.loads(f.MANIFEST.read_bytes())
        self.assertEqual(hashlib.sha256(Path(f.__file__).read_bytes()).hexdigest(),
                         manifest["generator_sha256"])
        cases = {c["id"]: c for c in manifest["cases"]}
        self.assertEqual(set(cases), {"sum10", "scale", "chain8"})
        for name, count, exits, leaf in (("sum10", 1, [55, 56], "main"),
                                         ("scale", 2, [14, 21], "helper"),
                                         ("chain8", 8, [232, 248], "h7")):
            c = cases[name]
            self.assertEqual(c["exits"], exits)
            for lang, ext in (("noesis", "noe"), ("rust", "rs")):
                with self.subTest(case=name, language=lang), TemporaryDirectory() as td:
                    base = None
                    for variant in ("base", "edited", "invalid"):
                        dest = Path(td)/variant
                        root = f.materialize(name, lang, variant, dest)
                        self.assertEqual(root, dest/("main."+ext))
                        files = sorted(dest.rglob("*."+ext))
                        self.assertEqual(len(files), count)
                        hashes = {p.relative_to(dest).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
                        self.assertEqual(hashes, c["trees"][lang][variant])
                        if variant == "base":
                            base = hashes
                        else:
                            changes = [p for p in hashes if hashes[p] != base[p]]
                            self.assertEqual(len(changes), 1)
                            self.assertEqual(Path(changes[0]).stem, leaf)
                            content = (dest/changes[0]).read_text()
                            if variant == "invalid":
                                self.assertIn("-> i64", content)
                                self.assertIn("true", content)

