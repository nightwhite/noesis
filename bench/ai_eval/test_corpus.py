from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'v1/tasks.json'
PACK = ROOT / 'v1/calibration.json'
DIGEST = '80bb6cbdc5086760c95bb68dcd03a58effe291465955bd64cf28a894816b5bb8'


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'corpus.py').is_file(), "missing paired task loader")
        from corpus import load_corpus, public_task
        self.load, self.public = load_corpus, public_task
        self.c = self.load(MANIFEST, PACK, DIGEST)

    def test_same_contract_both_arms(self):
        from corpus import IDS, oracle
        for task in IDS:
            a, b = [self.public(self.c, task, lang) for lang in ('rust','noesis')]
            self.assertNotEqual(a.pop('entry'), b.pop('entry'))
            self.assertEqual(a, b)
            self.assertIn("no_std", a.get("capabilities", ""))
            self.assertIn("slice reads", a.get("capabilities", ""))
        maximum = 2**64 - 1
        for task, values, key, expected in [
            (IDS[0],[],maximum,0), (IDS[1],[],255,0),
            (IDS[0],[0,4,4,maximum],4,1), (IDS[0],[0,4],maximum,2),
            (IDS[1],[255,255,0,255],255,2)]:
            self.assertIn((values,key), self.c.cases[task])
            self.assertEqual(oracle(task, values, key), expected)

    def test_holdout_commitment_and_blinding(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'private'
            pack = json.loads(PACK.read_bytes())
            pack['cases'].append(dict(id='secret-case',task='lower_bound_u64',values=[987654321],key=0))
            p.write_text(json.dumps(pack))
            digest = sha256(p.read_bytes()).hexdigest()
            c = self.load(MANIFEST,p,digest)
            view = json.dumps(self.public(c,'lower_bound_u64','rust'))
            self.assertNotIn('987654321',view)
            self.assertNotIn('secret-case',view)
            p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaises(ValueError):
                self.load(MANIFEST,p,digest)
            pack['cases'].append(pack['cases'][0])
            p.write_text(json.dumps(pack))
            with self.assertRaises(ValueError):
                self.load(MANIFEST,p,sha256(p.read_bytes()).hexdigest())
            manifest = json.loads(MANIFEST.read_bytes())
            manifest['tasks'].append(manifest['tasks'][0])
            p.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                self.load(p,PACK,DIGEST)
