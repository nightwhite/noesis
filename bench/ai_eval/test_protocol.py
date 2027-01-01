import copy
import json
import os
from pathlib import Path
from unittest import TestCase, mock

HERE = Path(__file__).resolve().parent


def config():
    return json.loads((HERE / 'fixtures/mock_protocol.json').read_text())


class ProtocolTests(TestCase):
    def api(self):
        try:
            import protocol
        except ImportError as exc:
            self.fail('missing preregistration: ' + str(exc))
        return protocol

    def test_balanced_pair_schedule(self):
        p = self.api()
        c = config()
        c['replicates'] = 3
        s = p.freeze_protocol(c)
        self.assertEqual(s, p.freeze_protocol(dict(reversed(list(c.items())))))
        rows = s['rows']
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({r['context_id'] for r in rows}), 12)
        self.assertEqual(len({(r['task_id'], r['replicate'], r['language']) for r in rows}), 12)
        for idx in range(0, len(rows), 2):
            a, b = rows[idx:idx + 2]
            self.assertEqual((a['task_id'], a['replicate']), (b['task_id'], b['replicate']))
            self.assertEqual({a['language'], b['language']}, {'rust', 'noesis'})
            if idx:
                self.assertNotEqual(rows[idx - 2]['language'], a['language'])
        self.assertNotEqual(s['protocol_digest'], p.freeze_protocol(dict(c, order_seed=6))['protocol_digest'])
        self.assertNotEqual(rows[0]['language'], p.freeze_protocol(dict(c, order_seed=6))['rows'][0]['language'])

    def test_mismatched_controls_rejected(self):
        p = self.api()
        for override in ({'model_revision': ''}, {'model_revision': 'latest'}, {'output_cap': True},
                         {'language_controls': {'rust': {'tools': ['extra']}}},
                         {'feedback': 'hidden_cases'}, {'trial_token_cap': 0}, {'live': True}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                p.freeze_protocol(dict(config(), **override))
        c = config()
        c['tasks'] = c['tasks'] * 2
        with self.assertRaises(ValueError):
            p.freeze_protocol(c)

    def test_no_live_dispatch(self):
        p = self.api()
        with mock.patch.dict(os.environ, {'OPENAI_API_KEY': 'dummy-never-read'}), \
             mock.patch('socket.socket', side_effect=AssertionError('network')) as outbound:
            s = p.freeze_protocol(config())
            approval = dict(schema='ai-approval-v1', protocol_digest=s['protocol_digest'],
                            provider='synthetic-provider', model_revision='synthetic-model-2027-01-01',
                            max_calls=8, max_tokens=8000, max_cost_micros=30000, currency='USD',
                            pricing_basis='mock-price-v1', start_utc='2027-01-01T00:00:00Z',
                            end_utc='2027-01-02T00:00:00Z', approval_id='synthetic-example')
            p.validate_approval(s, approval)
            for k in ('max_cost_micros', 'pricing_basis', 'start_utc', 'model_revision'):
                invalid = copy.deepcopy(approval)
                del invalid[k]
                with self.subTest(k=k), self.assertRaises(ValueError):
                    p.validate_approval(s, invalid)
            outbound.assert_not_called()

    def test_rolling_alias_is_not_an_exact_snapshot(self):
        with self.assertRaises(ValueError):
            self.api().freeze_protocol(dict(config(), model_revision='model-4'))
