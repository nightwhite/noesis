import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase

from ledger import controls, initial_prompt, replay
from protocol import ROOT, digest, freeze_protocol
from test_ledger import fixture
from test_protocol import config


class ReportTests(TestCase):
    def api(self):
        try:
            import report
        except ImportError as exc:
            self.fail('missing paired report: ' + str(exc))
        return report

    def test_known_totals(self):
        report = self.api()
        s, events = fixture()
        r = report.make_report(s, events)
        a = r['arms']['noesis']
        self.assertEqual((a['known_tokens'], a['requests'], a['pass_at_1'], a['after_repair']), (1400, 3, 0, 1))
        self.assertEqual((a['pass_at_budget'], a['scheduled'], a['started'], a['completed']), (1, 2, 2, 2))
        self.assertAlmostEqual(a['passes_per_million_tokens'], 714.2857142857)
        self.assertEqual(a['pass_at_budget_rate'], .5)
        self.assertEqual(a['time_to_correct_ms'], [230])
        self.assertEqual(a['censored_ms'], [100])
        self.assertEqual(len(r['per_task']), 2)
        self.assertEqual(len(r['per_category']), 2)
        self.assertEqual((r['provenance'], r['measured_claim_eligible']), ('mock', False))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'out.json'
            cmd = [sys.executable, str(ROOT/'report.py'), '--protocol', str(ROOT/'fixtures/mock_protocol.json'),
                   '--events', str(ROOT/'fixtures/mock_pair.jsonl'), '--out', str(path)]
            subprocess.run(cmd, check=True)
            first = path.read_bytes()
            subprocess.run(cmd, check=True)
            self.assertEqual(path.read_bytes(), first)
            self.assertEqual(json.loads(first), r)

    def test_zero_baseline_and_missingness(self):
        report = self.api()
        s, events = fixture()
        r = report.make_report(s, events)
        self.assertEqual((r['paired']['ratio'], r['paired']['reason']), (None, 'zero_baseline'))
        self.assertEqual(r['uncertainty']['reason'], 'fewer_than_five_task_clusters')
        events[0]['usage'] = None
        lang = events[0]['language']
        r = report.make_report(s, events)
        self.assertIsNone(r['paired']['ratio'])
        self.assertIsNone(r['arms'][lang]['total_tokens'])
        self.assertIsNone(r['arms'][lang]['passes_per_million_tokens'])
        self.assertEqual(r['arms'][lang]['unknown_receipts'], 1)
        self.assertGreater(r['arms'][lang]['known_tokens'], 0)
        r = report.make_report(s, [])
        self.assertEqual((r['arms']['rust']['unstarted'], r['arms']['rust']['known_tokens'],
                          r['arms']['rust']['total_tokens']), (2, 0, None))
        self.assertIsNone(r['paired']['ratio'])

    def test_paired_uncertainty_reproducible(self):
        report = self.api()
        s, src = fixture()
        samples = {}
        for e in src:
            if e['task_id'] == 'count_byte_runs':
                samples[e['language']] = e
        c = config()
        c['tasks'] = [dict(id=f'mock-{i}', category='synthetic') for i in range(5)]
        c['replicates'] = 2
        s = freeze_protocol(c)
        events = []
        for i, row in enumerate(s['rows']):
            e = copy.deepcopy(samples[row['language']])
            for k in ('context_id','task_id','replicate','protocol_digest'):
                e[k] = row[k]
            e.update(controls=controls(s,row), prompt_sha256=digest(initial_prompt(s,row)),
                     request_id=f'req-{i}', response_id=f'resp-{i}', started_ms=i*200,
                     received_ms=i*200+60, finished_ms=i*200+120)
            e['verdict'].update(task=row['task_id'],
                status='pass' if row['task_id']=='mock-0' or row['language']=='noesis' else 'wrong_output')
            e['verdict_sha256'] = digest(e['verdict'])
            events.append(e)
        first = report.make_report(s, events)
        second = report.make_report(s, list(reversed(events)))
        self.assertEqual(first, second)
        u = first['uncertainty']
        self.assertEqual((u['task_clusters'], u['draws'], u['seed']), (5, 10000, 13))
        self.assertIsNone(u['ratio_ci'])
        self.assertEqual(u['ratio_reason'], 'undefined_bootstrap_denominator')
        self.assertGreater(u['invalid_ratio_draws'], 0)
        self.assertEqual(u['pass_rate_difference_ci'][1], 1.)
        self.assertIsNotNone(u['efficiency_difference_ci'])
        # A positive Rust baseline in every task gives a defined ratio interval.
        for e in events:
            e['verdict']['status'] = 'pass'
            e['verdict_sha256'] = digest(e['verdict'])
        r = report.make_report(s, events)
        self.assertEqual(r['uncertainty']['invalid_ratio_draws'], 0)
        for bound in r['uncertainty']['ratio_ci']:
            self.assertAlmostEqual(bound, 300/180)

    def test_ineligible_receipts_and_mock_cannot_be_measured(self):
        report = self.api()
        s, events = fixture()
        for mutation in ('control','privacy','model','cost'):
            c = config()
            if mutation == 'control':
                bad = copy.deepcopy(events)
                bad[0]['controls']['temperature'] = 1
                self.assertIn('control_mismatch', report.make_report(s, bad)['ineligible_reasons'])
            else:
                c['provenance'] = 'measured'
                with self.assertRaises(ValueError):
                    freeze_protocol(c)
        c = dict(config(), provenance='measured', provider='openai', model_revision='example-2027-01-01',
                 rust_toolchain='rustc-1.96.0', corpus_sha256='a'*64)
        with self.assertRaises(ValueError):
            report.make_report(freeze_protocol(c), [], approval=None)
