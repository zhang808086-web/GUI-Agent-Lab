import copy
import unittest
import protocol as probe


class ProtocolGuards(unittest.TestCase):
    def test_only_seven_past_outputs_enter_history(self):
        entries = [{'prediction': str(i)} for i in range(50)]
        images = [object() for _ in range(7)]
        original = copy.deepcopy(entries)
        pictures, responses = probe.prefix_history(entries, images)
        self.assertEqual([x['content'] for x in responses], [str(i) for i in range(7)])
        self.assertEqual(len(pictures), 7)
        self.assertEqual(entries, original)
        responses[0]['content'] = 'modified'
        self.assertEqual(entries[0]['prediction'], '0')

    def test_missing_observation_rejects_history(self):
        with self.assertRaisesRegex(RuntimeError, 'seven'):
            probe.prefix_history([{'prediction': 'x'}] * 7, [None] * 6)

    def test_restore_failure_never_calls_policy(self):
        calls = []
        with self.assertRaisesRegex(RuntimeError, 'restoration rejected'):
            probe.guarded_generate(False, 0, lambda: calls.append('called'))
        self.assertEqual(calls, [])

    def test_four_decision_budget_never_calls_fifth(self):
        calls = []
        for i in range(4):
            probe.guarded_generate(True, i, lambda: calls.append('called'))
        with self.assertRaisesRegex(RuntimeError, 'decision budget exhausted'):
            probe.guarded_generate(True, 4, lambda: calls.append('fifth'))
        self.assertEqual(calls, ['called'] * 4)

    def test_generation_error_has_no_retry(self):
        calls = []
        def fail():
            calls.append(1)
            raise ValueError('API error')
        with self.assertRaises(ValueError):
            probe.guarded_generate(True, 0, fail)
        self.assertEqual(calls, [1])

    def test_terminal_handling_follows_official_runner(self):
        self.assertEqual(probe.action_disposition({'action_type': 'answer', 'text': '1'}), 'execute_answer_stop')
        self.assertEqual(probe.action_disposition({'action_type': 'finished'}), 'stop_without_execution')
        self.assertEqual(probe.action_disposition({'action_type': 'error_env'}), 'stop_without_execution')

    def test_invalid_or_interactive_action_is_not_wait_fallback(self):
        for kind in ['unknown', 'ask_user', 'mcp', 'invented']:
            self.assertEqual(probe.action_disposition({'action_type': kind}), 'reject_candidate')
        self.assertEqual(probe.action_disposition({'action_type': 'click', 'x': 1, 'y': 1}), 'execute_continue')


if __name__ == '__main__':
    unittest.main()
