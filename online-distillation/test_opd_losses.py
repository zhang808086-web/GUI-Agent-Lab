"""Numerical contract tests; these are not MobileWorld experiment results."""
import importlib.util
import unittest


class LossContract(unittest.TestCase):
    def module(self):
        spec = importlib.util.find_spec('opd_losses')
        self.assertIsNotNone(spec, 'Missing implementation of the approved three-loss objective')
        import opd_losses
        return opd_losses

    def test_opd_positive_advantage_increases_sampled_logprob(self):
        m = self.module()
        import torch
        current = torch.tensor([[-2., -3.]], requires_grad=True)
        old = torch.tensor([[-2., -3.]], requires_grad=True)
        teacher = torch.tensor([[-1., -1.]], requires_grad=True)
        loss = m.pg_opd_loss(current, old, teacher, torch.tensor([[True, True]]))
        self.assertAlmostEqual(loss.item(), 4.)
        loss.backward()
        self.assertTrue(torch.allclose(current.grad, torch.tensor([[-.5, -1.]])))
        self.assertIsNone(old.grad)
        self.assertIsNone(teacher.grad)

    def test_padding_nan_does_not_poison_opd(self):
        m = self.module()
        import torch
        p = torch.tensor([[-2., float('nan')]], requires_grad=True)
        loss = m.pg_opd_loss(p, torch.tensor([[-2., float('nan')]]),
                             torch.tensor([[-1., float('nan')]]), torch.tensor([[True, False]]))
        self.assertAlmostEqual(loss.item(), 2.)
        loss.backward()
        self.assertTrue(torch.allclose(p.grad, torch.tensor([[-1., 0.]])))

    def test_opd_rejects_nonfinite_valid_token(self):
        m = self.module()
        import torch
        with self.assertRaises(ValueError):
            m.pg_opd_loss(torch.tensor([[float('nan')]]), torch.zeros(1, 1),
                          torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool))

    def test_opd_rejects_shape_mismatch(self):
        m = self.module()
        import torch
        with self.assertRaises(ValueError):
            m.pg_opd_loss(torch.zeros(1, 2), torch.zeros(1, 3), torch.zeros(1, 2),
                          torch.ones(1, 2, dtype=torch.bool))

    def test_empty_teacher_is_unlabelled_not_zero_error(self):
        m = self.module()
        import torch
        self.assertIsNone(m.binary_mask_feedback(torch.zeros(2, 2), torch.zeros(2, 2)))

    def test_empty_student_has_minus_one_reward(self):
        m = self.module()
        import torch
        f = m.binary_mask_feedback(torch.zeros(2, 2), torch.tensor([[1., 0.], [0., 0.]]))
        self.assertEqual(f['mae_raw'], .25)
        self.assertEqual(f['reward'], -1.)

    def test_disjoint_masks_have_capped_reward(self):
        m = self.module()
        import torch
        f = m.binary_mask_feedback(torch.tensor([[0., 1.], [1., 1.]]),
                                   torch.tensor([[1., 0.], [0., 0.]]))
        self.assertEqual(f['mae_raw'], 1.)
        self.assertEqual(f['reward'], -2.)

    def test_nonbinary_masks_rejected(self):
        m = self.module()
        import torch
        with self.assertRaises(ValueError):
            m.binary_mask_feedback(torch.full((2, 2), .5), torch.ones(2, 2))

    def test_mask_loss_uses_sequence_sum_and_stops_reward_gradient(self):
        m = self.module()
        import torch
        p = torch.tensor([[-2., -3., -4.]], requires_grad=True)
        reward = torch.tensor([0.], requires_grad=True)
        baseline = torch.tensor([-1.], requires_grad=True)
        loss = m.mask_reinforce_loss(p, torch.tensor([[True, True, False]]), reward,
                                    baseline, torch.tensor([True]))
        self.assertEqual(loss.item(), 5.)
        loss.backward()
        self.assertTrue(torch.equal(p.grad, torch.tensor([[-1., -1., 0.]])))
        self.assertIsNone(reward.grad)
        self.assertIsNone(baseline.grad)

    def test_equal_mask_rewards_have_zero_gradient(self):
        m = self.module()
        import torch
        p = torch.tensor([[-2., -3.]], requires_grad=True)
        loss = m.mask_reinforce_loss(p, torch.tensor([[True, True]]), torch.tensor([-1.]),
                                    torch.tensor([-1.]), torch.tensor([True]))
        loss.backward()
        self.assertTrue(torch.equal(p.grad, torch.zeros_like(p)))

    def test_missing_mask_reward_not_counted_in_valid_mean(self):
        m = self.module()
        import torch
        p = torch.tensor([[-2.], [-3.]], requires_grad=True)
        loss = m.mask_reinforce_loss(p, torch.ones(2, 1, dtype=torch.bool),
                                    torch.tensor([0., float('nan')]),
                                    torch.tensor([-1., float('nan')]), torch.tensor([True, False]))
        self.assertEqual(loss.item(), 2.)
        loss.backward()
        self.assertTrue(torch.equal(p.grad, torch.tensor([[-1.], [0.]])))

    def test_no_valid_opd_tokens_returns_connected_zero(self):
        m = self.module()
        import torch
        p = torch.tensor([[-2.]], requires_grad=True)
        loss = m.pg_opd_loss(p, p.detach(), p.detach(), torch.tensor([[False]]))
        loss.backward()
        self.assertTrue(torch.equal(p.grad, torch.zeros_like(p)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
