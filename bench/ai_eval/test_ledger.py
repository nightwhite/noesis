import copy
from unittest import TestCase

from protocol import ROOT, digest, freeze_protocol, loads
from test_protocol import config


def fixture():
    return freeze_protocol(config()), [loads(line) for line in
        (ROOT / 'fixtures/mock_pair.jsonl').read_bytes().splitlines()]


class LedgerTests(TestCase):
    def api(self):
        try:
            import ledger
        except ImportError as exc:
            self.fail('missing actual-usage replay: ' + str(exc))
        return ledger

    def test_repair_and_failure_usage(self):
        ledger = self.api()
        schedule, events = fixture()
        rows = ledger.replay(schedule, events)
        arm = [r for r in rows if r['language'] == 'noesis']
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(r['success'] for r in arm), 1)
        self.assertEqual(sum(r['pass_at_1'] for r in arm), 0)
        self.assertEqual(sum(r['after_repair'] for r in arm), 1)
        self.assertEqual(sum(r['known_tokens'] for r in arm), 1400)
        self.assertEqual(sorted(r['elapsed_ms'] for r in arm), [100, 230])
        repaired, = [r for r in arm if r['success']]
        self.assertEqual([x['tokens'] for x in repaired['requests']], [500, 720])

    def test_timeout_and_unknown_usage(self):
        ledger = self.api()
        schedule, events = fixture()
        e = next(e for e in events if e['language'] == 'noesis' and e['task_id'] == 'count_byte_runs')
        e.update(outcome='api_timeout', response_id=None, candidate_b64=None, verdict=None, verdict_sha256=None)
        r, = [r for r in ledger.replay(schedule, events) if r['context_id'] == e['context_id']]
        self.assertEqual((r['status'], r['total_tokens'], r['success']), ('api_timeout', 180, False))
        for u in (None, {'kind':'estimated','adapter':'openai-chat-usage-v1','raw':{'total_tokens':1}},
                  {'kind':'actual','adapter':'openai-chat-usage-v1','raw':{'total_tokens':True}}):
            e['usage'] = u
            r, = [r for r in ledger.replay(schedule, events) if r['context_id'] == e['context_id']]
            self.assertIsNone(r['total_tokens'])
            self.assertEqual((r['unknown_receipts'], r['known_tokens']), (1, 0))
        r, = [r for r in ledger.replay(schedule, [x for x in events if x is not e])
              if r['context_id'] == e['context_id']]
        self.assertEqual((r['status'], r['total_tokens'], r['unknown_receipts']), ('unstarted', None, 0))

    def test_diagnostic_and_identity_failures(self):
        ledger = self.api()
        schedule, events = fixture()
        row = next(r for r in ledger.replay(schedule, events) if r['language']=='rust'
                   and r['task_id']=='lower_bound_u64')
        self.assertEqual((row['success'], row['status']), (False, 'static_reject'))
        self.assertEqual(row['requests'][0]['verdict']['diagnostics_state'], 'missing')
        for field in ('source_sha256', 'corpus_sha256', 'language', 'schema', 'task'):
            bad = copy.deepcopy(events)
            bad[0]['verdict'][field] = 'invalid'
            bad[0]['verdict_sha256'] = digest(bad[0]['verdict'])
            with self.subTest(field=field), self.assertRaises(ValueError):
                ledger.replay(schedule, bad)
        with self.assertRaises(ValueError):
            ledger.replay(schedule, events + events[:1])
        bad = copy.deepcopy(events)
        bad[0]['controls']['model_revision'] = 'different-version'
        results = ledger.replay(schedule, bad)
        self.assertTrue(any('control_mismatch' in r['issues'] for r in results))

    def test_billed_retry_and_duplicate_coverage(self):
        ledger = self.api()
        schedule, events = fixture()
        single = next(e for e in events if e['task_id']=='count_byte_runs' and e['language']=='noesis')
        retry = copy.deepcopy(single)
        retry.update(attempt=2, request_id='retry', started_ms=single['finished_ms']+1,
                     received_ms=single['finished_ms']+51, finished_ms=single['finished_ms']+101)
        single.update(outcome='api_error', response_id=None, candidate_b64=None, verdict=None, verdict_sha256=None)
        rows = ledger.replay(schedule, events+[retry])
        row = next(r for r in rows if r['context_id']==single['context_id'])
        self.assertEqual((row['total_tokens'], len(row['requests']), row['issues']), (360, 2, []))
        retry['attempt'] = 1
        with self.assertRaises(ValueError):
            ledger.replay(schedule, events+[retry])

    def test_accounting_dimensions_are_not_double_counted(self):
        ledger = self.api()
        def tokens(raw):
            return ledger.tokens({'kind':'actual','adapter':'openai-chat-usage-v1','raw':raw}, 'synthetic-provider')
        self.assertEqual(tokens(dict(prompt_tokens=110, completion_tokens=20,
                                     prompt_tokens_details={'cached_tokens':80},
                                     completion_tokens_details={'reasoning_tokens':15})), 130)
        self.assertEqual(tokens({'total_tokens':0}), 0)
        self.assertIsNone(tokens({'prompt_tokens':100}))
        self.assertIsNone(tokens({'total_tokens':42,'prompt_tokens':41,'completion_tokens':42}))

    def test_actual_output_over_frozen_output_cap_invalidates_success(self):
        ledger = self.api()
        schedule, events = fixture()
        e = next(e for e in events if e['verdict']['status'] == 'pass')
        e['usage']['raw'] = dict(total_tokens=1100, prompt_tokens=99, completion_tokens=1001)
        r = next(r for r in ledger.replay(schedule, events) if r['context_id'] == e['context_id'])
        self.assertIn('output_cap_exceeded', r['issues'])
        self.assertEqual((r['success'], r['known_tokens']), (False, 1600))

    def test_expected_snapshot_is_not_observed_billing_provider(self):
        ledger = self.api()
        s, events = fixture()
        e = events[0]
        e['controls']['provider'] = 'different-provider'
        row = next(r for r in ledger.replay(s, events) if r['context_id']==e['context_id'])
        self.assertIsNone(row['requests'][0]['tokens'])
        self.assertIn('control_mismatch', row['issues'])

    def test_excess_turn_keeps_bill_but_never_counts_as_a_success(self):
        ledger = self.api()
        s, events = fixture()
        e = copy.deepcopy(next(e for e in events if e['language']=='noesis' and e['turn']==2))
        e.update(turn=3, request_id='unexpected-third', response_id='unexpected-third-response',
                 started_ms=e['finished_ms']+1, received_ms=e['finished_ms']+60, finished_ms=e['finished_ms']+100)
        e['usage']['raw'] = {'total_tokens': 40}
        rows = ledger.replay(s, events + [e])
        r = next(r for r in rows if r['context_id']==e['context_id'])
        self.assertIn('turn_cap_exceeded', r['issues'])
        self.assertEqual((r['success'], r['total_tokens'], len(r['requests'])), (False, 1260, 3))

    def test_partial_components_can_prove_output_cap_violation(self):
        ledger = self.api()
        for raw in (
            {'total_tokens':1200, 'prompt_tokens':100},
            {'total_tokens':1200, 'completion_tokens_details':{'reasoning_tokens':1100}},
        ):
            with self.subTest(raw=raw):
                s, events = fixture()
                e = next(e for e in events if e['verdict']['status']=='pass')
                e['usage']['raw'] = raw
                r = next(r for r in ledger.replay(s, events) if r['context_id']==e['context_id'])
                self.assertEqual(r['total_tokens'], 1700)
                self.assertIn('output_cap_exceeded', r['issues'])
                self.assertFalse(r['success'])

    def test_partial_components_can_be_safe_or_indeterminate(self):
        ledger = self.api()
        for raw, eligible, total in (
            ({'total_tokens':1100,'prompt_tokens':100}, True, 1600),
            ({'total_tokens':1000}, True, 1500),
            ({'total_tokens':1200,'prompt_tokens_details':{'cached_tokens':200}}, True, 1700),
            ({'total_tokens':1200}, False, 1700),
            ({'total_tokens':1200,'completion_tokens_details':{'reasoning_tokens':900}}, False, 1700),
        ):
            with self.subTest(raw=raw):
                s, events = fixture()
                e = next(e for e in events if e['verdict']['status']=='pass')
                e['usage']['raw'] = raw
                r = next(r for r in ledger.replay(s, events) if r['context_id']==e['context_id'])
                self.assertEqual((r['success'], r['total_tokens'], r['budget_indeterminate']),
                                 (eligible, total, not eligible))
                self.assertEqual(r['output_cap_indeterminate_receipts'], int(not eligible))

    def test_details_contradicting_inferred_components_are_unknown(self):
        ledger = self.api()
        for raw in (
            {'total_tokens':100,'prompt_tokens':100,'completion_tokens_details':{'reasoning_tokens':50}},
            {'total_tokens':100,'completion_tokens':100,'prompt_tokens_details':{'cached_tokens':10}},
            {'total_tokens':100,'prompt_tokens_details':{'cached_tokens':60},
             'completion_tokens_details':{'reasoning_tokens':50}},
        ):
            with self.subTest(raw=raw):
                s, events = fixture()
                e = next(e for e in events if e['verdict']['status']=='pass')
                e['usage']['raw'] = raw
                r = next(r for r in ledger.replay(s, events) if r['context_id']==e['context_id'])
                self.assertEqual((r['known_tokens'],r['unknown_receipts'],r['total_tokens']), (500,1,None))
                self.assertFalse(r['success'])

    def test_completion_cap_can_be_proven_even_when_total_bill_is_missing(self):
        ledger = self.api()
        s, events = fixture()
        e = next(e for e in events if e['verdict']['status']=='pass')
        e['usage']['raw'] = {'completion_tokens_details':{'reasoning_tokens':1100}}
        r = next(r for r in ledger.replay(s, events) if r['context_id']==e['context_id'])
        self.assertIn('output_cap_exceeded', r['issues'])
        self.assertEqual((r['success'],r['known_tokens'],r['unknown_receipts'],r['total_tokens']),
                         (False,500,1,None))

    def test_small_integer_receipt_bounds_against_exhaustive_decompositions(self):
        from itertools import product
        ledger = self.api()
        for total, prompt, completion, prompt_detail, completion_detail in product(
                range(4), [None,0,1,2,3], [None,0,1,2,3], range(4), range(4)):
            raw = dict(total_tokens=total, prompt_tokens_details={'cached_tokens':prompt_detail},
                       completion_tokens_details={'reasoning_tokens':completion_detail})
            if prompt is not None:
                raw['prompt_tokens'] = prompt
            if completion is not None:
                raw['completion_tokens'] = completion
            possible = [c for c in range(total+1)
                        if c >= completion_detail and total-c >= prompt_detail
                        and (prompt is None or total-c == prompt)
                        and (completion is None or c == completion)]
            actual = ledger.usage_bounds(
                dict(kind='actual',adapter='openai-chat-usage-v1',raw=raw),'synthetic-provider')
            expected = (total,min(possible),max(possible)) if possible else (None,0,None)
            self.assertEqual(actual, expected, raw)
