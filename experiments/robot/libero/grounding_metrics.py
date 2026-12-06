"""Thresholded grounding metrics retained from the archived rollout diagnostics.

Box/mask overlap and matched-transition identity changes are separate metrics.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def corners(boxes):
    return np.concatenate([boxes[:, :2]-boxes[:, 2:4]/2, boxes[:, :2]+boxes[:, 2:4]/2], axis=1)


def box_iou(predicted, target):
    a, b = corners(predicted), corners(target)
    inter = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                       np.maximum(a[:, None, :2], b[None, :, :2]), 0).prod(-1)
    area_a = np.maximum(a[:, 2:]-a[:, :2], 0).prod(-1)
    area_b = np.maximum(b[:, 2:]-b[:, :2], 0).prod(-1)
    return inter / np.maximum(area_a[:, None]+area_b[None]-inter, 1e-8)


def matched_pairs(matrix, threshold):
    if not matrix.size:
        return []
    rows, cols = linear_sum_assignment(1-matrix)
    return [(int(r), int(c), float(matrix[r,c])) for r,c in zip(rows,cols) if matrix[r,c] >= threshold]


def measure(predicted, masks, annotation, segmentation, previous):
    # Predicted boxes use center coordinates; annotations use top-left corners.
    names = list(annotation)
    target = np.array([annotation[name][1] for name in names], dtype=np.float32).reshape(-1,4)
    target[:, :2] += target[:, 2:]/2
    # Filter by objectness before Hungarian box matching at the fixed IoU cutoff.
    candidates = np.flatnonzero(predicted[:,4] >= .5)
    matrix = box_iou(predicted[candidates,:4], target)
    pairs = matched_pairs(matrix, .5)
    assignment = {names[c]:dict(slot=int(candidates[r]), iou=iou) for r,c,iou in pairs}
    # A switch requires a match in both adjacent frames; misses affect coverage.
    common = previous.keys() & assignment.keys()
    # Match masks independently, using only objects visible in segmentation.
    mask_names = [name for name in names if (segmentation==int(annotation[name][0])).any()]
    gt_masks = np.stack([segmentation==int(annotation[name][0]) for name in mask_names]) if mask_names else np.empty((0,64,64),bool)
    pm = masks[candidates] >= .5
    intersection = (pm[:,None] & gt_masks[None]).sum((-1,-2))
    union = (pm[:,None] | gt_masks[None]).sum((-1,-2))
    mask_pairs = matched_pairs(intersection / np.maximum(union,1), .3)
    metrics = dict(gt_objects=len(names), predictions=len(candidates), true_positives=len(pairs),
                   false_positives=len(candidates)-len(pairs), false_negatives=len(names)-len(pairs),
                   matched_box_iou_sum=sum(row[2] for row in pairs),
                   matched_center_error_sum=sum(float(np.linalg.norm(predicted[candidates[r],:2]-target[c,:2])) for r,c,_ in pairs),
                   mask_gt_objects=len(mask_names), mask_true_positives=len(mask_pairs),
                   matched_mask_iou_sum=sum(row[2] for row in mask_pairs),
                   tracking_transitions=len(common),
                   tracking_id_switches=sum(previous[name]['slot']!=assignment[name]['slot'] for name in common),
                   duplicate_predictions=int(sum(np.count_nonzero(matrix[:,c]>=.5)-1 for c in range(len(names)) if np.any(matrix[:,c]>=.5))))
    return metrics, assignment


def summarize(counts):
    # Divide summed counts rather than averaging frame/episode percentages.
    return dict(**counts,
                precision=counts['true_positives']/max(counts['predictions'],1),
                recall=counts['true_positives']/max(counts['gt_objects'],1),
                matched_box_iou=counts['matched_box_iou_sum']/max(counts['true_positives'],1),
                matched_center_error=counts['matched_center_error_sum']/max(counts['true_positives'],1),
                mask_precision=counts['mask_true_positives']/max(counts['predictions'],1),
                mask_recall=counts['mask_true_positives']/max(counts['mask_gt_objects'],1),
                matched_mask_iou=counts['matched_mask_iou_sum']/max(counts['mask_true_positives'],1),
                tracking_switch_rate=counts['tracking_id_switches']/counts['tracking_transitions'] if counts['tracking_transitions'] else None)
