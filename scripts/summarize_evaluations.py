"""Aggregate newly generated official evaluations; no recorded reference is required."""
import argparse
import csv
import json
import math
from pathlib import Path


def csv_file(path, rows):
    """Write a populated table, keeping the union of fields in first-seen order."""
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def aggregate(document):
    """Validate a complete run and return pooled terminal scores and per-task rows."""
    tasks = []
    all_rows = []
    if document.get("protocol") != "official_libero_mem_main_slotssm_v1":
        raise ValueError("Input must use the official SlotSSM protocol")
    expected = document["episodes_per_task"]
    for task, episodes in sorted(document["task_results"].items()):
        rows = list(episodes.values())
        if len(rows) != expected:
            raise ValueError(f"Incomplete task {task}: {len(rows)}/{expected}")
        for row in rows:
            if not isinstance(row["success"], bool):
                raise ValueError(f"Non-binary success in {task}")
            if row["control_steps"] != row["max_steps"] or row["termination_reason"] != "official_full_step_budget":
                raise ValueError(f"Incomplete official rollout in {task}")
            if not 0 <= row["observed_sequence_completion"] <= 1 or not 0 <= row["tiered_success"] <= 1:
                raise ValueError(f"Invalid subgoal completion in {task}")
            if row["success"] and row["tiered_success"] != 1:
                raise ValueError(f"Successful episode has incomplete tiered score in {task}")
        tasks.append(dict(task=task, **scores(rows)))
        all_rows.extend(rows)
    if len(tasks) != 10:
        raise ValueError(f"Complete LIBERO-Mem evaluation needs ten tasks, found {len(tasks)}")
    # Recompute from episodes so a stale saved summary cannot enter the tables.
    summary = scores(all_rows)
    if summary["successes"] != document["summary"]["successes"] or summary["episodes"] != document["summary"]["episodes"]:
        raise ValueError("Saved summary does not match its episode records")
    if not math.isclose(summary["success_rate"], document["summary"]["success_rate"], abs_tol=1e-12):
        raise ValueError("Saved success rate does not match its episode records")
    return summary, tasks


def scores(rows):
    """Keep terminal success, tiered progress, and observed completion distinct."""
    return dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                success_rate=sum(r["success"] for r in rows) / len(rows),
                mean_tiered_success=sum(r["tiered_success"] for r in rows) / len(rows),
                mean_sequence_completion=sum(r["observed_sequence_completion"] for r in rows) / len(rows))


def grounding_rows(label, document):
    """Pool diagnostic counts by task/object/offset, retaining their denominators."""
    tasks, objects, temporal = [], [], []
    for task, episodes in sorted(document["task_results"].items()):
        diagnostics = [row["tracking_diagnostics"] for row in episodes.values() if "tracking_diagnostics" in row]
        if not diagnostics:
            continue
        if len(diagnostics) != len(episodes):
            raise ValueError(f"Partial diagnostic coverage in {task}")
        # Weight by observed instances/transitions, not rounded episode averages.
        def total(key):
            return sum(d[key] for d in diagnostics)

        def ratio(numerator, denominator):
            return total(numerator) / total(denominator) if total(denominator) else None

        routed = [d.get("random_slot_assignment", d) for d in diagnostics]
        channel_transitions = sum(d["tracking_transitions"] for d in routed)
        tasks.append(dict(run=label, split=document["eval_mode"], task=task, episodes=len(diagnostics),
                          frames=total("frames"), box_precision=ratio("true_positives", "predictions"),
                          box_recall=ratio("true_positives", "gt_objects"),
                          matched_box_iou=ratio("matched_box_iou_sum", "true_positives"),
                          mask_precision=ratio("mask_true_positives", "predictions"),
                          mask_recall=ratio("mask_true_positives", "mask_gt_objects"),
                          matched_mask_iou=ratio("matched_mask_iou_sum", "mask_true_positives"),
                          native_switch_rate=ratio("tracking_id_switches", "tracking_transitions"),
                          temporal_channel_switch_rate=(sum(d["tracking_id_switches"] for d in routed) / channel_transitions
                                                        if channel_transitions else None),
                          all_rng_checks_passed=all(d["rng_state_preserved"] for d in diagnostics)))
        for name in sorted({name for d in diagnostics for name in d["per_object"]}):
            values = [d["per_object"][name] for d in diagnostics if name in d["per_object"]]
            count = lambda key: sum(v[key] for v in values)
            objects.append(dict(run=label, split=document["eval_mode"], task=task, object_name=name,
                                visible_frames=count("visible_frames"), matched_frames=count("matched_frames"),
                                recall=count("matched_frames") / count("visible_frames"),
                                matched_box_iou=(count("box_iou_sum") / count("matched_frames") if count("matched_frames") else None),
                                switches=count("tracking_id_switches"), transitions=count("tracking_transitions")))
        for offset in sorted({v["offset"] for d in diagnostics for v in d["temporal_box_metrics"]}):
            values = [v for d in diagnostics for v in d["temporal_box_metrics"] if v["offset"] == offset]
            count = sum(v["eligible_anchor_object_pairs"] for v in values)
            temporal.append(dict(run=label, split=document["eval_mode"], task=task, offset=offset,
                                 eligible_object_pairs=count,
                                 anchor_identity_iou=(sum((v["anchor_identity_iou"] or 0) * v["eligible_anchor_object_pairs"]
                                                          for v in values) / count if count else None)))
    return tasks, objects, temporal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, action="append", metavar=("NAME", "JSON"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    overall, per_task, grounding, objects, temporal = [], [], [], [], []
    if len({name for name, _ in args.run}) != len(args.run):
        parser.error("Each --run name must be unique")
    for name, filename in args.run:
        document = json.loads(Path(filename).read_text())
        summary, tasks = aggregate(document)
        common = dict(run=name, split=document["eval_mode"], conditioning=document["subgoal_conditioning"])
        overall.append(dict(**common, **summary))
        per_task.extend(dict(**common, **task) for task in tasks)
        task_grounding, object_grounding, temporal_boxes = grounding_rows(name, document)
        grounding.extend(task_grounding)
        objects.extend(object_grounding)
        temporal.extend(temporal_boxes)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose a fresh, empty --output-dir")
    # Write only after every input validates, avoiding a half-aggregated report.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("overall.csv", overall), ("per-task.csv", per_task),
                       ("per-task-grounding.csv", grounding), ("per-object-grounding.csv", objects),
                       ("temporal-boxes.csv", temporal)]:
        csv_file(args.output_dir / name, rows)
    print(f"Aggregated {len(overall)} new evaluations; outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
