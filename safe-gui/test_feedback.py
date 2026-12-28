import copy
import unittest
import protocol as probe


class FeedbackProtocol(unittest.TestCase):
    def setUp(self):
        self.messages = [
            {'role': 'system', 'content': 'unchanged system'},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'task'}]},
            {'role': 'assistant', 'content': 'past action'},
            {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,dGVzdA=='}}]},
        ]

    def test_control_does_not_add_feedback(self):
        self.assertEqual(probe.feedback_messages(self.messages, 'control', 1, True), self.messages)

    def test_feedback_changes_only_latest_user_message_without_mutation(self):
        original = copy.deepcopy(self.messages)
        actual = probe.feedback_messages(self.messages, 'feedback', 1, True)
        self.assertEqual(self.messages, original)
        self.assertEqual(actual[:-1], original[:-1])
        self.assertEqual(actual[-1]['content'][:-1], original[-1]['content'])
        self.assertEqual(actual[-1]['content'][-1], {'type': 'text', 'text': probe.FEEDBACK})

    def test_subsequent_requests_have_no_new_feedback(self):
        for j in [2, 3, 4]:
            self.assertEqual(probe.feedback_messages(self.messages, 'feedback', j, True), self.messages)

    def test_unverified_feedback_is_never_emitted(self):
        for condition in ['control', 'feedback']:
            with self.assertRaisesRegex(RuntimeError, 'feedback facts'):
                probe.feedback_messages(self.messages, condition, 1, False)

    def test_feedback_requires_two_same_actions_and_two_unchanged_transitions(self):
        actions = [{'action_type': 'click', 'x': 10, 'y': 20}] * 2
        self.assertTrue(probe.feedback_eligible(actions, [True, True]))
        self.assertFalse(probe.feedback_eligible(actions, [True, False]))
        self.assertFalse(probe.feedback_eligible([actions[0], {'action_type': 'click', 'x': 11, 'y': 20}], [True, True]))
        self.assertFalse(probe.feedback_eligible(actions[:1], [True, True]))

    def test_feedback_cannot_be_attached_to_missing_current_image(self):
        with self.assertRaisesRegex(RuntimeError, 'current image'):
            probe.feedback_messages(self.messages[:-1], 'feedback', 1, True)

    def test_same_seed_and_four_step_limit(self):
        self.assertEqual(probe.SEEDS, [60301, 60301])
        calls = []
        for i in range(4):
            probe.guarded_generate(True, i, lambda: calls.append(i))
        with self.assertRaisesRegex(RuntimeError, 'decision budget exhausted'):
            probe.guarded_generate(True, 4, lambda: calls.append(4))
        self.assertEqual(calls, [0, 1, 2, 3])


if __name__ == '__main__':
    unittest.main()
