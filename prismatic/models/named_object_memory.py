"""Shared training/inference routing of SlotSSM caches by oracle instance name."""

import torch

from prismatic.models.slotssm_recurrent import slotssm_step
from prismatic.models.object_association import validate_instance_names


def configure_named_memory_training(model):
    """Adapt temporal memory while keeping detection and its feature space fixed."""
    model.requires_grad_(False).eval()
    for name in ('object_centric_pre_ssm_fusion', 'object_centric_ssm', 'object_centric_latent_decoder'):
        getattr(model, name).requires_grad_(True).train()
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


class NamedObjectMemory:
    """Keep temporal state attached to an instance while retaining raw slot order.

    Names must identify instances (e.g. ``bowl 1``), not shared categories.
    Unassigned slots retain anonymous raw-index context but cannot overwrite a
    named record. Missing objects retain their last trusted state without decay.
    Call reset between episodes, or create one router per inference window.
    """

    def __init__(self, retain_graph=False, anonymous_policy='raw'):
        if anonymous_policy not in ('raw', 'reset'):
            raise ValueError('Unknown anonymous memory policy')
        self.retain_graph = retain_graph
        self.anonymous_policy = anonymous_policy
        self.reset()

    def reset(self):
        self.named_states = {}
        self.raw_states = None
        self.slot_count = None

    def step(self, module, slots, visual, texts, text_mask, object_names=None):
        with torch.set_grad_enabled(self.retain_graph and torch.is_grad_enabled()):
            return self._step(module, slots, visual, texts, text_mask, object_names)

    def detach(self):
        """Truncate all cached paths, including currently occluded objects."""
        if self.raw_states is not None:
            self.raw_states = [tuple(value.detach() for value in pair) for pair in self.raw_states]
        self.named_states = {
            name: [tuple(value.detach() for value in pair) for pair in state]
            for name, state in self.named_states.items()
        }

    def _step(self, module, slots, visual, texts, text_mask, object_names):
        if slots.ndim != 4 or slots.shape[:2] != (1, 1):
            raise ValueError("Named memory requires one batch and one frame")
        count = slots.shape[2]
        if self.slot_count is not None and count != self.slot_count:
            raise ValueError("Slot count changed without resetting memory")
        if object_names is not None:
            validate_instance_names(object_names, count)

        states = self.raw_states
        if states is not None and object_names is not None:
            routed = []
            for layer, pair in enumerate(states):
                caches = []
                for kind, value in enumerate(pair):
                    rows = []
                    for row, name in enumerate(object_names):
                        if name is None:
                            rows.append(value[row] if self.anonymous_policy == 'raw' else torch.zeros_like(value[row]))
                        elif name in self.named_states:
                            rows.append(self.named_states[name][layer][kind])
                        else:
                            rows.append(torch.zeros_like(value[row]))
                    caches.append(torch.stack(rows))
                routed.append(tuple(caches))
            states = routed

        output, updated = slotssm_step(module, slots, visual, texts, text_mask, states)
        self.slot_count = count
        def cache(value):
            return value.clone() if self.retain_graph else value.detach().clone()

        self.raw_states = [tuple(cache(value) for value in pair) for pair in updated]
        if object_names is not None:
            for row, name in enumerate(object_names):
                if name is not None:
                    self.named_states[name] = [
                        tuple(cache(value[row]) for value in pair) for pair in updated
                    ]
        return output
