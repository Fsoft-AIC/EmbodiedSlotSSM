"""Stage-3 initialization rules shared by training and checkpoint audits."""
import torch


ACTION_PREFIXES = (
    'object_centric_action_slot_fusion.',
    'object_centric_action_slot_projector.',
    'object_centric_action_text_projector.',
    'object_centric_action_head.',
)
MEMORY_PREFIXES = (
    'object_centric_tokenizer.', 'object_centric_bbox_head.',
    'object_centric_mask_head.', 'object_centric_pre_ssm_fusion.',
    'object_centric_ssm.', 'object_centric_latent_decoder.',
    'object_centric_correspondence.',
    'object_centric_subgoal_head.', 'object_centric_subgoal_gate',
)


def load_action_warm_start(model, state):
    """Copy only action tensors; an old policy cannot overwrite newer memory."""
    selected = {key: value for key, value in state.items() if key.startswith(ACTION_PREFIXES)}
    expected = {key for key in model.state_dict() if key.startswith(ACTION_PREFIXES)}
    if set(selected) != expected:
        raise ValueError(f'Action warm start is incomplete/incompatible: '
                         f'missing={sorted(expected-set(selected))}, extra={sorted(set(selected)-expected)}')
    model.load_state_dict(selected, strict=False)
    return len(selected)


def freeze_history_representation(model):
    """Keep only the action modules and existing language LoRA trainable."""
    for name, parameter in model.named_parameters():
        trainable = name.startswith(ACTION_PREFIXES) or (
            name.startswith('base_model.') and '.lora_' in name)
        parameter.requires_grad_(trainable)


def neutral_subgoals(slots, embedding):
    if embedding.numel() != slots.shape[-1]:
        raise ValueError('Neutral embedding must have the slot feature dimension')
    # Preserve the cached embedding's precision, as in the rollout evaluator.
    return embedding.detach().to(device=slots.device).reshape(1, 1, 1, -1).expand_as(slots)


def frozen_memory_audit(model, source):
    current = model.state_dict()
    keys = [key for key in source if key.startswith(MEMORY_PREFIXES)]
    if not keys or not any(key.startswith('object_centric_correspondence.') for key in keys):
        raise ValueError('Frozen-memory audit requires a correspondence checkpoint')
    changed = [key for key in keys if key not in current or
               not torch.equal(current[key].detach().cpu(), source[key].detach().cpu())]
    if changed:
        raise RuntimeError(f'Frozen memory changed: {changed[:20]}')
    return {'frozen_tensors_checked': len(keys), 'frozen_tensors_changed': 0}
