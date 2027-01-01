"""CI's test gate: require named controls, actually execute all and forbid skips."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
MANDATORY = {
    'test_corpus.CorpusTests.' + name for name in (
        'test_same_contract_both_arms', 'test_holdout_commitment_and_blinding')
} | {
    'test_score.ScoreTests.' + name for name in (
        'test_candidate_not_reference', 'test_signature_is_exact',
        'test_limits_and_failure_evidence', 'test_unavailable_isolation_cannot_be_a_model_defect',
        'test_clean_worker_exit_does_not_signal_reaped_pid',
        'test_worker_protocol_faults_are_not_candidate_successes',
        'test_tool_discovery_never_runs_a_host_compiler_or_rustup',
        'test_noesis_entry_preconditions_rejected_before_execution',
        'test_anonymous_generic_is_not_frozen_entry',
        'test_broken_rust_toolchain_is_not_candidate_rejection',
        'test_failed_namespace_readlink_cannot_authorize_worker',
        'test_ready_handshake_starts_fresh_execution_deadline',
        'test_required_test_gate_rejects_missing_and_skipped_cases')
}


def tests_in(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from tests_in(item)
        else:
            yield item.id()


def checked_suite(suite, mandatory, stream=None):
    found = list(tests_in(suite))
    missing = mandatory - set(found)
    if missing or not found or len(set(found)) != len(found):
        print(f'missing or duplicate mandatory controls: {sorted(missing)}', file=stream or sys.stderr)
        return False
    result = unittest.TextTestRunner(verbosity=2, stream=stream).run(suite)
    return (result.wasSuccessful() and result.testsRun == len(found) and not result.skipped
            and not result.expectedFailures and not result.unexpectedSuccesses)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.discover(str(ROOT))
    sys.exit(0 if checked_suite(suite, MANDATORY) else 1)
