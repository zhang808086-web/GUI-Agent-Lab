"""Tiny local tensors check optimizer mechanics; not ClawGUI training results."""
import importlib.util
import unittest


class TrainingContract(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('training_core'), 'Missing training core')
        import training_core
        return training_core

    def fixture(self):
        import torch
        model = torch.nn.Module()
        model.register_parameter('base', torch.nn.Parameter(torch.tensor(1.), requires_grad=False))
        model.language_model = torch.nn.Module()
        model.language_model.q_proj = torch.nn.Module()
        model.language_model.q_proj.register_parameter('lora_A', torch.nn.Parameter(torch.tensor(1.)))
        p = model.language_model.q_proj.lora_A
        return model, p, torch.optim.SGD([p], lr=.1)

    def test_three_losses_update_only_lora(self):
        m = self.module()
        model, p, optimizer = self.fixture()
        result = m.update_once(model, optimizer, p*1, p*2, p*3, max_grad_norm=10.)
        self.assertAlmostEqual(p.item(), .67, places=5)
        self.assertEqual(model.base.item(), 1.)
        self.assertAlmostEqual(result['total_loss'], 3.3, places=5)

    def test_nonfinite_loss_does_not_update(self):
        m = self.module()
        model, p, optimizer = self.fixture()
        with self.assertRaises(ValueError):
            m.update_once(model, optimizer, p, p*float('nan'), p)
        self.assertEqual(p.item(), 1.)

    def test_trainable_base_rejected(self):
        m = self.module()
        model, p, optimizer = self.fixture()
        model.base.requires_grad_(True)
        with self.assertRaises(ValueError):
            m.update_once(model, optimizer, p, p, p)
        self.assertEqual(p.item(), 1.)

    def test_wrong_optimizer_parameter_rejected(self):
        m = self.module()
        import torch
        model, p, _ = self.fixture()
        optimizer = torch.optim.SGD([model.base], lr=.1)
        with self.assertRaises(ValueError):
            m.update_once(model, optimizer, p, p, p)

    def test_detached_loss_rejected(self):
        m = self.module()
        model, p, optimizer = self.fixture()
        with self.assertRaises(ValueError):
            m.update_once(model, optimizer, p.detach(), p, p)

    def test_nonfinite_clip_threshold_never_updates(self):
        m = self.module()
        for clip in (float('nan'), float('inf')):
            with self.subTest(clip=clip):
                model, p, optimizer = self.fixture()
                with self.assertRaises(ValueError):
                    m.update_once(model, optimizer, p, p, p, max_grad_norm=clip)
                self.assertEqual(p.item(), 1.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
