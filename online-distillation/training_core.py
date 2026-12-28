"""One fresh-batch LoRA update. Real model/token/SAM3 integration is separate."""
import math
import torch


def update_once(student, optimizer, caption_loss, action_loss, mask_loss, max_grad_norm=1.):
    named = [(name, p) for name, p in student.named_parameters() if p.requires_grad]
    if not named or any('lora_' not in name or 'language_model' not in name
                        or not any(part in name.split('.') for part in ('q_proj', 'v_proj'))
                        for name, _ in named):
        raise ValueError('Only language q_proj/v_proj LoRA may be trainable')
    params = [p for _, p in named]
    actual = [p for group in optimizer.param_groups for p in group['params']]
    if len(actual) != len(params) or {id(p) for p in actual} != {id(p) for p in params}:
        raise ValueError('Optimizer must cover exactly the trainable LoRA parameters')
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError('Gradient clip must be positive')
    for loss in (caption_loss, action_loss, mask_loss):
        if loss.ndim != 0 or not loss.requires_grad or not torch.isfinite(loss).item():
            raise ValueError('Each component must be a finite differentiable scalar')
    total = caption_loss + action_loss + .1 * mask_loss
    if not torch.isfinite(total).item():
        raise ValueError('Nonfinite total loss')
    optimizer.zero_grad(set_to_none=True)
    try:
        total.backward()
        if all(p.grad is None for p in params):
            raise ValueError('Loss does not reach student LoRA')
        norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True)
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        raise
    optimizer.step()
    return {'total_loss': total.detach().float().item(),
            'caption_loss': caption_loss.detach().float().item(),
            'action_loss': action_loss.detach().float().item(),
            'mask_reinforce_loss': mask_loss.detach().float().item(),
            'gradient_norm_before_clip': float(norm), 'optimizer_updates': 1}
