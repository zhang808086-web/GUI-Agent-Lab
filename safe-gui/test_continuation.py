import unittest
import protocol as probe


class ContinuationGuards(unittest.TestCase):
    def test_history_contains_only_seven_source_and_four_real_branch_outputs(self):
        entries = [{'prediction': str(i)} for i in range(50)]
        suffix = ['b1', 'b2', 'b3', 'b4']
        images = [object() for _ in range(11)]
        pictures, responses = probe.continuation_history(entries, suffix, images)
        self.assertEqual([r['content'] for r in responses], [str(i) for i in range(7)] + suffix)
        self.assertEqual(len(pictures), 11)
        responses[0]['content'] = 'changed'
        self.assertEqual(entries[0]['prediction'], '0')

    def test_incomplete_reconstruction_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'eleven'):
            probe.continuation_history([{'prediction': 'x'}] * 7, ['b'] * 4, [object()] * 10)

    def test_unverified_restore_does_not_call_model(self):
        calls = []
        with self.assertRaisesRegex(RuntimeError, 'restoration rejected'):
            probe.guarded_continue(False, 0, lambda: calls.append(1))
        self.assertEqual(calls, [])

    def test_logical_decision_50_is_last_and_51_is_never_called(self):
        calls = []
        for i in range(39):
            probe.guarded_continue(True, i, lambda: calls.append(i + 12))
        with self.assertRaisesRegex(RuntimeError, 'decision budget exhausted'):
            probe.guarded_continue(True, 39, lambda: calls.append(51))
        self.assertEqual(calls, list(range(12, 51)))

    def test_terminal_and_invalid_actions_are_not_wait(self):
        self.assertEqual(probe.continuation_disposition({'action_type': 'answer'}), 'execute_answer_stop')
        self.assertEqual(probe.continuation_disposition({'action_type': 'finished'}), 'stop_without_execution')
        self.assertEqual(probe.continuation_disposition({'action_type': 'error_env'}), 'operational_error')
        for kind in ['unknown', 'ask_user', 'mcp']:
            self.assertEqual(probe.continuation_disposition({'action_type': kind}), 'reject_candidate')

    def test_only_completed_trajectory_statuses_receive_terminal_label(self):
        for status in ['answer_terminated', 'agent_terminated', 'budget_exhausted']:
            self.assertTrue(probe.terminal_evaluation_allowed(status))
        for status in ['restoration_rejected', 'invalid_candidate', 'operational_error', 'execution_error']:
            self.assertFalse(probe.terminal_evaluation_allowed(status))


if __name__ == '__main__':
    unittest.main()
