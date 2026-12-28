"""Approved v1.1 objectives. No gradient is assumed through decoded text/SAM3.

Inputs are log probabilities of the SAME student-sampled tokens, not a
comparison of independently generated teacher/student strings.
"""
import torch


def _check_tokens(values, valid):
    if valid.dtype != torch.bool or valid.ndim != 2:
        raise ValueError('token_valid must be a boolean [batch, tokens] tensor')
    for value in values:
        if value.shape != valid.shape or value.device != valid.device:
            raise ValueError('log probabilities and validity must share shape/device')
        if not value.is_floating_point() or not torch.isfinite(value[valid]).all():
            raise ValueError('valid token log probabilities must be finite floats')


def pg_opd_loss(current_logp, old_logp, teacher_logp, token_valid):
    """Mean-token policy-gradient OPD, teacher and old student stopped."""
    _check_tokens((current_logp, old_logp, teacher_logp), token_valid)
    current = torch.where(token_valid, current_logp, 0.)
    old = torch.where(token_valid, old_logp.detach(), 0.)
    teacher = torch.where(token_valid, teacher_logp.detach(), 0.)
    return -((teacher - old) * current).sum() / token_valid.sum().clamp_min(1)


def binary_mask_feedback(student_mask, teacher_mask):
    """Diagnostic binary MAE plus detached area-normalized mask reward.

    Empty teacher is unlabelled (None), never a successful zero-error label.
    SAM failures must be handled by the caller, not passed as empty masks.
    """
    if student_mask.ndim != 2 or student_mask.shape != teacher_mask.shape:
        raise ValueError('masks must have identical [height, width] shape')
    if student_mask.numel() == 0 or student_mask.device != teacher_mask.device:
        raise ValueError('masks must be nonempty tensors on the same device')
    for mask in (student_mask, teacher_mask):
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError('expected binary masks, not logits or soft probabilities')
    teacher_area = teacher_mask.detach().float().sum().item()
    if teacher_area == 0:
        return None
    discrepancy = (student_mask.detach().float() - teacher_mask.detach().float()).abs().sum().item()
    return {'mae_raw': discrepancy / student_mask.numel(),
            'reward': -min(discrepancy / max(teacher_area, 1.), 2.)}


def mask_reinforce_loss(caption_logp, token_valid, rewards, baselines, example_valid):
    """Sequence-sum REINFORCE; greedy baseline never executes an action."""
    if example_valid.dtype != torch.bool or example_valid.shape != caption_logp.shape[:1]:
        raise ValueError('example_valid must be boolean [batch]')
    if example_valid.device != caption_logp.device:
        raise ValueError('example validity must share log probability device')
    if token_valid.shape != caption_logp.shape or token_valid.dtype != torch.bool:
        raise ValueError('token validity must match caption log probabilities')
    effective = token_valid & example_valid[:, None]
    _check_tokens((caption_logp,), effective)
    for value in (rewards, baselines):
        if value.shape != example_valid.shape or value.device != example_valid.device:
            raise ValueError('rewards/baselines must share batch shape/device')
        if not torch.isfinite(value[example_valid]).all():
            raise ValueError('valid mask rewards and baselines must be finite')
    if (example_valid & ~token_valid.any(dim=1)).any():
        raise ValueError('labelled examples need at least one caption token')
    reward = torch.where(example_valid, rewards.detach(), 0.)
    baseline = torch.where(example_valid, baselines.detach(), 0.)
    sequence_logp = torch.where(effective, caption_logp, 0.).sum(dim=1)
    return -((reward - baseline) * sequence_logp).sum() / example_valid.sum().clamp_min(1)
