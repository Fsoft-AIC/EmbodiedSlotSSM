"""One-frame oracle instance association shared by training and evaluation."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def associate_object_names(boxes, objects, min_confidence=.5, min_iou=.5, min_margin=.05):
    """Match raw cxcywh/objectness boxes to {name: visible cxcywh/objectness}.

    Reject ambiguous objects and duplicate detections rather than arbitrarily
    merging their temporal memories. This is an oracle correspondence operation;
    it neither learns association nor supplies GT visual features to the SSM.
    """
    if torch.is_tensor(boxes):
        boxes = boxes.detach().float().cpu().numpy()
    boxes = np.asarray(boxes)
    if boxes.ndim != 2 or boxes.shape[1] != 5:
        raise ValueError('Expected raw slot boxes shaped [slots, 5]')
    if any(not 0 <= value <= 1 for value in (min_confidence, min_iou, min_margin)):
        raise ValueError('Association thresholds must lie in [0, 1]')
    if any(not isinstance(name, str) or not name.strip() for name in objects):
        raise ValueError('Oracle instance names must be nonempty strings')
    result = [None] * len(boxes)
    names = [name for name, box in objects.items() if np.isfinite(box).all() and box[4] >= .5]
    candidates = np.flatnonzero((boxes[:, 4] >= min_confidence) & np.isfinite(boxes).all(-1))
    if not names or not len(candidates):
        return result
    predicted, target = boxes[candidates, :4], np.stack([objects[name][:4] for name in names])
    pred_lo, pred_hi = predicted[:, :2] - predicted[:, 2:] / 2, predicted[:, :2] + predicted[:, 2:] / 2
    gt_lo, gt_hi = target[:, :2] - target[:, 2:] / 2, target[:, :2] + target[:, 2:] / 2
    intersection = np.maximum(np.minimum(pred_hi[:, None], gt_hi) - np.maximum(pred_lo[:, None], gt_lo), 0).prod(-1)
    union = np.maximum(predicted[:, 2:], 0).prod(-1)[:, None] + np.maximum(target[:, 2:], 0).prod(-1) - intersection
    ious = intersection / np.maximum(union, 1e-8)
    rows, columns = linear_sum_assignment(1 - ious)
    for row, column in zip(rows, columns):
        competitor = max(np.delete(ious[row], column).max(initial=0),
                         np.delete(ious[:, column], row).max(initial=0))
        if ious[row, column] >= min_iou and ious[row, column] - competitor >= min_margin:
            result[int(candidates[row])] = names[column]
    return result


def validate_instance_names(names, count):
    if len(names) != count:
        raise ValueError('Expected one instance name or None per slot')
    assigned = [name for name in names if name is not None]
    if any(not isinstance(name, str) or not name.strip() for name in assigned):
        raise ValueError('Instance names must be nonempty strings')
    if len(assigned) != len(set(assigned)):
        raise ValueError('Instance names must be unique within a frame')


def bind_named_subgoals(names, states, embedding, zero):
    """Return [slots, dim] subgoals using exactly the memory associations."""
    validate_instance_names(names, len(names))
    return torch.stack([zero if name is None else embedding(states.get(name, '0')) for name in names])
