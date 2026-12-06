"""Ablate temporal slot correspondence inside the official diagnostic rollout.

Shuffle complete fused detections before SlotSSM; invert the shuffle on its
outputs. The tokenizer, oracle binding, current slot order at the action head,
and official environment loop retain their original behavior.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

# Keep CLI discovery usable before installing the GPU stack.
if __name__ == "__main__" and any(flag in sys.argv for flag in ("-h", "--help")):
    from experiments.robot.libero.eval_slotssm_official import main
    main()

import hashlib
import json

import h5py
import numpy as np
import torch

from experiments.robot.libero import eval_slotssm_official as official_driver
from experiments.robot.libero.eval_slotssm_official_tracking import TrackingAdapter
from experiments.robot.libero.grounding_metrics import measure, summarize


def reorder_slots(values, indices):
    """Gather the slot axis of [B,T,N,...] with one permutation per frame."""
    shape = (*indices.shape, *([1] * (values.ndim - 3)))
    return values.gather(2, indices.reshape(shape).expand_as(values))


class RandomAssignmentAdapter(TrackingAdapter):
    randomization_seed = 73017

    def reset_binding(self):
        super().reset_binding()
        self.permutation_cache = {}
        self.routing_indices = self.routing_inverse = None
        self.routing_checked = False
        self.routed_counts = {}
        self.routed_previous = {}
        self.routed_per_object = {}

    def get_model(self, cfg):
        model = super().get_model(cfg)
        # Intervene after visual/subgoal fusion, then undo the permutation before
        # the action head and diagnostic decoder consume the temporal outputs.
        self.routing_pre_hook = model.object_centric_ssm.register_forward_pre_hook(self.route_inputs)
        self.routing_post_hook = model.object_centric_ssm.register_forward_hook(self.restore_outputs)
        self.metadata['ablation'] = dict(
            name='random_per_frame_temporal_slot_assignment', seed=self.randomization_seed,
            sampling='uniform permutations of all 16 slots; no outcome-dependent rejection',
            random_key='SHA256(seed, task, demo, absolute observation frame); separate NumPy generator',
            intervention='Permute fused visual and oracle-subgoal features before all SlotSSM blocks; invert output permutations before action fusion and diagnostic decoding.',
            preserved='Original detection set, tokenizer tracking, oracle binding, patch features, prompts, checkpoint, current action-token order, official simulator and scoring.',
            padding='Repeated initial observations share the same frame-zero permutation.',
            overlap='Each real observation reuses its permutation in overlapping causal windows.',
            interpretation='Tests dependence on consistent temporal channel correspondence in this fixed trained policy; performance loss alone does not establish universal necessity.')
        self.metadata['tracking_diagnostics']['recurrence'] = 'Original causal window with random per-frame input-channel assignment; output order restored.'
        self.metadata['model_specific_overrides'].append('random_temporal_slot_assignment_ablation')
        official_driver.atomic_json(self.args.output_dir/'protocol.json', self.metadata)
        return model

    def route_inputs(self, module, inputs):
        slots = inputs[0]
        batch, horizon, count = slots.shape[:3]
        if batch != 1 or count != 16 or horizon != self.model.evaluation_horizon:
            raise ValueError('Random assignment requires one complete 16-slot policy window')
        latest = max(0, len(getattr(self.recorder, 'agentview_boxes', [])) - 1)
        permutations = []
        for position in range(horizon):
            # Absolute frames reuse assignments in overlapping windows. Left
            # padding repeats frame zero instead of drawing new permutations.
            frame = max(0, latest - horizon + 1 + position)
            if frame not in self.permutation_cache:
                # An independent generator avoids changing simulator/model RNG.
                key = json.dumps([self.randomization_seed, self.task.name, self.demo_key, frame])
                seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')
                self.permutation_cache[frame] = np.random.default_rng(seed).permutation(count)
            permutations.append(self.permutation_cache[frame])
        self.routing_indices = torch.as_tensor(np.stack(permutations)[None], device=slots.device)
        self.routing_inverse = self.routing_indices.argsort(dim=2)
        routed = reorder_slots(slots, self.routing_indices)
        if not self.routing_checked:
            if not torch.equal(reorder_slots(routed, self.routing_inverse), slots):
                raise RuntimeError('Slot assignment did not preserve the complete detection features')
            self.routing_checked = True
        return (routed, *inputs[1:])

    def restore_outputs(self, module, inputs, output):
        latent, attentions, layer_slots = output
        if attentions:
            raise ValueError('This ablation expects the official attention-output-disabled path')
        return (reorder_slots(latent, self.routing_inverse), attentions,
                [reorder_slots(values, self.routing_inverse) for values in layer_slots])

    def open_diagnostics(self):
        super().open_diagnostics()
        budget = self.demo_budgets[self.demo_key]
        for name, shape, dtype in (
            ('ssm_source_slot_indices', (self.model.evaluation_horizon, 16), np.int16),
            ('routed_boxes', (16, 5), np.float32),
            ('routed_matched_slots', (len(self.labels),), np.int16),
        ):
            self.diagnostic_file.create_dataset(name, shape=(budget, *shape), dtype=dtype,
                chunks=(min(16, budget), *shape), compression='lzf')
        self.diagnostic_file.attrs['random_slot_assignment_json'] = json.dumps(self.metadata['ablation'])
        self.diagnostic_file.attrs['routing_index_definition'] = 'source native slot for each temporal channel, at every frame of each policy window'

    def record_diagnostics(self, model, outputs, action):
        super().record_diagnostics(model, outputs, action)
        # Report memory-channel identities separately from native slot identities.
        frame = self.diagnostic_frames - 1
        file = self.diagnostic_file
        permutations = self.routing_indices[0].cpu().numpy().astype(np.int16)
        permutation = permutations[-1]
        boxes = file['boxes'][frame][permutation]
        masks = np.unpackbits(file['masks_packbits'][frame], axis=-1)[permutation]
        counts, current = measure(boxes, masks, self.recorder.agentview_boxes[-1],
                                  file['gt_segmentation'][frame], self.routed_previous)
        for key, value in counts.items():
            self.routed_counts[key] = self.routed_counts.get(key, 0) + value
        matched = np.full(len(self.labels), -1, np.int16)
        for name in self.recorder.agentview_boxes[-1]:
            stats = self.routed_per_object.setdefault(name, dict(visible_frames=0, matched_frames=0,
                tracking_transitions=0, tracking_id_switches=0))
            stats['visible_frames'] += 1
            if name in current:
                matched[self.label_index[name]] = current[name]['slot']
                stats['matched_frames'] += 1
                if name in self.routed_previous:
                    stats['tracking_transitions'] += 1
                    stats['tracking_id_switches'] += self.routed_previous[name]['slot'] != current[name]['slot']
        file['ssm_source_slot_indices'][frame] = permutations
        file['routed_boxes'][frame] = boxes
        file['routed_matched_slots'][frame] = matched
        self.routed_previous = current

    def finish_diagnostics(self):
        routed = dict(**summarize(self.routed_counts), per_object=self.routed_per_object,
                      feature_permutation_integrity_passed=self.routing_checked,
                      scope='Slot identities at the randomized temporal-memory input; native detection metrics remain separately reported.')
        summary = super().finish_diagnostics()
        summary['random_slot_assignment'] = routed
        with h5py.File(self.diagnostic_path, 'r+') as file:
            file.attrs['metrics_json'] = json.dumps(summary)
        official_driver.atomic_json(self.diagnostic_path.with_suffix('.json'), summary)
        return summary


if __name__ == '__main__':
    official_driver.OfficialPolicyAdapter = RandomAssignmentAdapter
    official_driver.main()
