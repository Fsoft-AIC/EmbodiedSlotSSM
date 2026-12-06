"""Observation-only correspondence using appearance, motion and past SSM state.

The scorer receives no names or GT boxes. Track keys are opaque identifiers.
Training can teacher-force commits using GT correspondence, but prediction and
commit are separate, so current/future labels cannot leak into their own score.
"""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from prismatic.models.object_association import validate_instance_names


@dataclass
class Track:
    appearance: torch.Tensor
    latent: torch.Tensor
    box: torch.Tensor
    velocity: torch.Tensor
    last_seen: int
    observations: int = 1


def pair_iou(left, right):
    lo = torch.maximum(left[:, None, :2]-left[:, None, 2:4]/2, right[None, :, :2]-right[None, :, 2:4]/2)
    hi = torch.minimum(left[:, None, :2]+left[:, None, 2:4]/2, right[None, :, :2]+right[None, :, 2:4]/2)
    intersection = (hi-lo).clamp_min(0).prod(-1)
    area_left = left[:, 2:4].clamp_min(0).prod(-1)
    area_right = right[:, 2:4].clamp_min(0).prod(-1)
    return intersection/(area_left[:, None]+area_right[None]-intersection).clamp_min(1e-8)


class HistoryCorrespondence(nn.Module):
    """Learn a pair score plus separate new-object/unmatched logits.

    Geometry uses a constant-velocity prediction with age-dependent uncertainty.
    A zero-initialized residual learns corrections from past memory/context;
    temporal differences contain the result of previous object interactions.
    """
    def __init__(self, dim=512, embedding_dim=64):
        super().__init__()
        self.appearance = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, embedding_dim))
        self.memory = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, embedding_dim))
        self.velocity = nn.Linear(dim, 2)
        nn.init.zeros_(self.velocity.weight); nn.init.zeros_(self.velocity.bias)
        self.pair = nn.Sequential(nn.Linear(2*embedding_dim+11, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.pair[-1].weight); nn.init.zeros_(self.pair[-1].bias)
        self.dustbin = nn.Sequential(nn.LayerNorm(dim+5), nn.Linear(dim+5, 64), nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.dustbin[-1].weight)
        with torch.no_grad():
            self.dustbin[-1].bias.copy_(torch.tensor([0., -1.]))
        self.memory_scale = nn.Parameter(torch.zeros(()))

    def forward(self, slots, boxes, tracks, now):
        if slots.ndim != 2 or boxes.shape != (len(slots), 5):
            raise ValueError('Expected current [slots,dim] features and [slots,5] boxes')
        q = F.normalize(self.appearance(slots).float(), dim=-1)
        dust = self.dustbin(torch.cat((slots, boxes.to(slots.dtype)), -1)).float()
        if not tracks:
            return dust, {'predicted_boxes': boxes.new_empty((0, 4)), 'velocities': boxes.new_empty((0, 2))}
        appearance = torch.stack([track.appearance for track in tracks]).to(slots)
        latent = torch.stack([track.latent for track in tracks]).to(slots)
        previous = torch.stack([track.box for track in tracks]).to(boxes).float()
        measured_velocity = torch.stack([track.velocity for track in tracks]).to(boxes).float()
        ages = boxes.new_tensor([now-track.last_seen for track in tracks]).float()
        if (ages <= 0).any():
            raise ValueError('Correspondence must read strictly past observations')
        velocity = measured_velocity + .05*torch.tanh(self.velocity(latent).float())
        predicted = previous[:, :4].clone()
        predicted[:, :2] += velocity*ages.clamp_max(8)[:, None]
        uncertainty = previous[:, 2:4].clamp_min(.04)/2 + .015*ages.sqrt()[:, None]
        delta = (boxes[:, None, :2].float()-predicted[None, :, :2])/uncertainty[None]
        shape = (boxes[:, None, 2:4].float().clamp_min(.01)/previous[None, :, 2:4].clamp_min(.01)).log()
        overlap = pair_iou(boxes.float(), predicted)
        k = F.normalize(self.appearance(appearance).float(), dim=-1)
        m = F.normalize(self.memory(latent).float(), dim=-1)
        visual_similarity, memory_similarity = q@k.T, q@m.T
        n, count = len(slots), len(tracks)
        geometry = torch.cat((delta, shape, overlap[..., None],
            (ages/64).clamp_max(1)[None, :, None].expand(n, -1, -1),
            measured_velocity[None].expand(n, -1, -1),
            boxes[:, None, 4:5].expand(-1, count, -1).float(),
            visual_similarity[..., None], memory_similarity[..., None]), -1)
        pair_features = torch.cat(((q[:, None]-k[None]).abs(), q[:, None]*m[None], geometry), -1)
        correction = self.pair(pair_features.to(slots.dtype)).squeeze(-1).float()
        scores = 2*visual_similarity + self.memory_scale.tanh()*memory_similarity
        scores = scores - .5*delta.square().sum(-1).clamp_max(100) + correction
        return torch.cat((scores, dust), -1), {'predicted_boxes': predicted, 'velocities': velocity}


class HistoryTracker:
    """Hard one-to-one routing with explicit abstention and persistent occlusion.

    Stored track state changes only at commit. Rejected candidates neither overwrite a
    track nor create a new identity near an ambiguous existing hypothesis.
    """
    def __init__(self, scorer, max_tracks=16, max_age=64, confidence=.6, margin=.15, objectness=.5):
        self.scorer = scorer
        self.max_tracks, self.max_age = max_tracks, max_age
        self.confidence, self.margin, self.objectness = confidence, margin, objectness
        self.tracks, self.next_id = {}, 0

    def reset(self):
        self.tracks.clear(); self.next_id = 0

    def score(self, slots, boxes, now):
        keys = [key for key, track in self.tracks.items() if now-track.last_seen <= self.max_age]
        logits, context = self.scorer(slots, boxes, [self.tracks[key] for key in keys], now)
        return logits, keys, context

    @torch.no_grad()
    def associate(self, slots, boxes, now):
        logits, keys, context = self.score(slots, boxes, now)
        probability = logits.softmax(-1)
        result = [None]*len(slots)
        candidates = torch.where((boxes[:, 4] >= self.objectness) & torch.isfinite(boxes).all(-1)
                                 & torch.isfinite(logits).all(-1))[0]
        count = len(keys)
        if len(candidates) and count:
            # Private dustbin columns let every detection decline a track;
            # existing-track columns remain one-to-one.
            score = logits[candidates, :count]
            dust = logits[candidates, count:].max(-1).values
            extra = score.new_full((len(candidates), len(candidates)), -1e6)
            extra.diagonal().copy_(dust)
            rows, columns = linear_sum_assignment(-torch.cat((score, extra), -1).cpu().numpy())
            for row, column in zip(rows, columns):
                if column >= count:
                    continue
                slot = int(candidates[row])
                p = probability[slot, column]
                other = probability[slot].clone(); other[column] = -1
                rivals = probability[candidates, column].clone(); rivals[row] = -1
                if p >= self.confidence and p-other.max() >= self.margin and p-rivals.max() >= self.margin:
                    result[slot] = keys[column]
        alive = [key for key, track in self.tracks.items() if now-track.last_seen <= self.max_age]
        remaining = self.max_tracks-len(alive)
        # Duplicate births are uncertain too; suppress both equal hypotheses.
        overlaps = pair_iou(boxes.float(), boxes.float())
        overlaps.fill_diagonal_(0)
        for slot in candidates.tolist():
            if result[slot] is not None or remaining <= 0:
                continue
            p = probability[slot]
            if p[count] < self.confidence or p[count]-p[count+1] < self.margin:
                continue
            if count and (p[:count].max() > .2 or pair_iou(boxes[slot:slot+1], context['predicted_boxes']).max() > .3):
                continue
            rivals = candidates[candidates != slot]
            if len(rivals) and (overlaps[slot, rivals] > .8).any():
                continue
            key = f'track_{self.next_id:04d}'
            self.next_id += 1
            while key in self.tracks:
                key = f'track_{self.next_id:04d}'; self.next_id += 1
            result[slot] = key
            remaining -= 1
        return result, {'logits': logits, 'keys': keys, 'probabilities': probability, **context}

    @torch.no_grad()
    def commit(self, slots, boxes, latent, names, now):
        validate_instance_names(names, len(slots))
        expired = [key for key, track in self.tracks.items() if now-track.last_seen > self.max_age]
        for key in expired:
            del self.tracks[key]
        new = {name for name in names if name is not None and name not in self.tracks}
        if len(self.tracks)+len(new) > self.max_tracks:
            raise ValueError('Track capacity exceeded; refusing to reuse a reserved identity')
        for slot, name in enumerate(names):
            if name is None:
                continue
            if not torch.isfinite(boxes[slot]).all() or boxes[slot, 4] < self.objectness:
                raise ValueError('Cannot commit an unreliable observation to object memory')
            old = self.tracks.get(name)
            if old is not None and now <= old.last_seen:
                raise ValueError('Track updates must move forward in time')
            velocity = boxes.new_zeros(2) if old is None else (
                .5*old.velocity + .5*(boxes[slot, :2]-old.box[:2])/(now-old.last_seen))
            appearance = slots[slot] if old is None else .8*old.appearance+.2*slots[slot]
            self.tracks[name] = Track(appearance.detach().clone(), latent[slot].detach().clone(),
                boxes[slot].detach().clone(), velocity.detach().clone(), now,
                1 if old is None else old.observations+1)


def history_memory_step(model, observed, tracker, memory, now, subgoals):
    """Shared deployment step: learned association precedes fusion/SSM write.

    subgoals is either an already raw-slot-aligned tensor or callable(names).
    The scorer has no direct subgoal or GT-label inputs. With oracle subgoals,
    its past SSM latents can contain earlier oracle-conditioned information.
    """
    slots, boxes = observed['visual_tokens'], observed['bboxes']
    names, decision = tracker.associate(slots[0, 0], boxes[0, 0], now)
    conditioning = subgoals(names) if callable(subgoals) else subgoals
    fused = slots+model.object_centric_pre_ssm_fusion([slots, conditioning])
    latent = memory.step(model.object_centric_ssm, fused, observed['patch_features'],
                         observed['texts'], observed['texts_attn'], names)
    tracker.commit(slots[0, 0], boxes[0, 0], latent[0, 0], names, now)
    decision['fused_slots'] = fused
    return latent, names, conditioning, decision
