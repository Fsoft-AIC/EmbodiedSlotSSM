"""Differentiable one-frame SlotSSM recurrence with explicit persistent state."""
import torch
import torch.nn.functional as F


def mamba2_step(module, inputs, state=None):
    """Functional equivalent of Mamba2.step; never mutate cached tensors.

    The native inference kernels update caches in place and are unsuitable for
    training. This path retains gradients for the current step; the caller
    decides where to detach state for truncated backpropagation.
    """
    if module.ngroups != 1 or module.D_has_hdim:
        raise ValueError("Recurrent training currently requires ngroups=1 and scalar D per head")
    projected = module.in_proj(inputs)
    mlp_dim = (projected.shape[-1] - 2 * module.d_ssm - 2 * module.d_state - module.nheads) // 2
    z0, x0, z, xbc, dt = torch.split(projected, [mlp_dim, mlp_dim, module.d_ssm, module.d_ssm + 2 * module.d_state, module.nheads], dim=-1)
    if state is None:
        conv = xbc.new_zeros(xbc.shape[0], xbc.shape[1], module.d_conv)
        ssm = torch.zeros(inputs.shape[0], module.nheads, module.headdim, module.d_state, device=inputs.device, dtype=torch.float32)
    else:
        conv, ssm = state
    conv = torch.cat([conv[:, :, 1:], xbc[:, :, None]], dim=-1)
    filtered = (conv * module.conv1d.weight[:, 0, :]).sum(dim=-1)
    if module.conv1d.bias is not None:
        filtered = filtered + module.conv1d.bias
    x, b, c = torch.split(F.silu(filtered), [module.d_ssm, module.d_state, module.d_state], dim=-1)
    x = x.reshape(inputs.shape[0], module.nheads, module.headdim)
    delta = F.softplus(dt.float() + module.dt_bias.float())
    if hasattr(module, 'dt_limit'):
        delta = delta.clamp(*module.dt_limit)
    decay = torch.exp(delta * -torch.exp(module.A_log.float()))
    ssm = ssm.float() * decay[:, :, None, None] + delta[:, :, None, None] * x.float()[:, :, :, None] * b.float()[:, None, None, :]
    y = (ssm * c.float()[:, None, None, :]).sum(dim=-1)
    y = y + module.D.float()[None, :, None] * x.float()
    y = y.reshape(inputs.shape[0], module.d_ssm).to(z.dtype)
    y = module.norm(y, z) if module.rmsnorm else y * F.silu(z)
    if mlp_dim:
        y = torch.cat([F.silu(z0) * x0, y], dim=-1)
    return module.out_proj(y), (conv, ssm)


def detach_state(state):
    return [tuple(tensor.detach() for tensor in layer) for layer in state]


def slotssm_step(module, slots, visual, texts, text_mask, states=None,
                 update_gate=None, previous_layers=None, return_layers=False):
    """Apply each existing spatial/cross-attention block plus one temporal step."""
    if slots.shape[1] != 1:
        raise ValueError("Streaming SlotSSM consumes exactly one frame")
    batch, _, count, dim = slots.shape
    if module.in_proj is not None:
        slots = module.in_proj(slots)
    new_states, layers = [], []
    gate = None if update_gate is None else update_gate.reshape(batch, 1, count, 1)
    for index, block in enumerate(module.blocks):
        fallback = slots if previous_layers is None else previous_layers[index]
        if block.use_text_conditioning:
            slots, _ = block.single_modality_cross_attn(
                slots, texts, text_mask, block.textual_proj,
                block.textual_cross_attn_input_norm, block.textual_cross_attn_ref_norm,
                block.textual_cross_attn,
            )
        slots, _ = block.single_modality_cross_attn(
            slots, visual, None, block.visual_proj,
            block.visual_cross_attn_input_norm, block.visual_cross_attn_ref_norm,
            block.visual_cross_attn,
        )
        normalized = block.time_mixer_norm(slots[:, 0].reshape(batch * count, dim))
        mixed, state = mamba2_step(block.time_mixer, normalized, None if states is None else states[index])
        if gate is not None:
            old = tuple(torch.zeros_like(value) for value in state) if states is None else states[index]
            flat_gate = gate.reshape(batch * count)
            state = tuple(torch.lerp(before, after, flat_gate.reshape(-1, *([1] * (after.ndim-1))).to(after.dtype))
                          for before, after in zip(old, state))
        new_states.append(state)
        slots = slots + mixed.reshape(batch, 1, count, dim)
        if gate is not None:
            slots = torch.lerp(fallback, slots, gate.to(slots.dtype))
        space_input = block.space_attn_norm(slots[:, 0])
        attended = block.space_attn(space_input) if block.attn_impl == 'flash_attention_2' else block.space_attn(space_input, space_input, space_input)[0]
        slots = slots + attended[:, None] * (1 if gate is None else gate)
        if hasattr(block, 'ffn_norm'):
            slots = slots + block.ffn(block.ffn_norm(slots)) * (1 if gate is None else gate)
        layers.append(slots)
    if module.out_proj is not None:
        slots = module.out_proj(slots)
    return (slots, new_states, layers) if return_layers else (slots, new_states)
