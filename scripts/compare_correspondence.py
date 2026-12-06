"""Compare complete, matched intact and randomized-correspondence rollouts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.summarize_evaluations import aggregate


def compare(intact, randomized):
    """Compare matched episodes only after validating protocol and integrity checks."""
    control_summary, _ = aggregate(intact)
    ablated_summary, _ = aggregate(randomized)
    keys = ("protocol", "official_source_sha256", "seed", "policy_phase", "subgoal_conditioning",
            "horizon_size", "bwd_steps", "fwd_steps", "checkpoint_sha256", "train_rotation",
            "scoring", "stopping", "eval_mode", "episodes_per_task", "legacy_subgoal_gate")
    for key in keys:
        if key not in intact or key not in randomized or intact[key] != randomized[key]:
            raise ValueError(f"Paired protocol mismatch: {key}")
    if intact["policy_phase"] != "oracle" or intact["horizon_size"] != 32:
        raise ValueError("The matched intervention is scoped to oracle conditioning")
    if "ablation" in intact or randomized.get("ablation", {}).get("name") != "random_per_frame_temporal_slot_assignment":
        raise ValueError("Expected an intact control and random temporal-assignment intervention")
    def flatten(document):
        return {(task, demo): row for task, episodes in document["task_results"].items()
                for demo, row in episodes.items()}
    control_episodes = flatten(intact)
    randomized_episodes = flatten(randomized)
    if control_episodes.keys() != randomized_episodes.keys():
        raise ValueError("Episode keys differ; comparisons require matched tasks and demonstrations")
    for key, row in control_episodes.items():
        if row["max_steps"] != randomized_episodes[key]["max_steps"]:
            raise ValueError(f"Rollout budgets differ for {key}")
        for episode in (row, randomized_episodes[key]):
            if not episode.get("tracking_diagnostics", {}).get("rng_state_preserved"):
                raise ValueError(f"Missing diagnostic RNG/action parity check for {key}")
        if not randomized_episodes[key]["tracking_diagnostics"].get("random_slot_assignment", {}).get("feature_permutation_integrity_passed"):
            raise ValueError(f"Missing feature-permutation integrity check for {key}")
    return dict(split=intact["eval_mode"], paired_episodes=len(control_episodes),
                control=control_summary, randomized=ablated_summary,
                randomized_minus_control_success_rate=ablated_summary["success_rate"] - control_summary["success_rate"],
                intact_only_successes=sum(row["success"] and not randomized_episodes[key]["success"]
                                         for key, row in control_episodes.items()),
                randomized_only_successes=sum(not row["success"] and randomized_episodes[key]["success"]
                                             for key, row in control_episodes.items()),
                assignment_seed=randomized["ablation"]["seed"], checked_protocol_fields=list(keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intact", type=Path, required=True)
    parser.add_argument("--randomized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output exists; choose a new output filename")
    report = compare(json.loads(args.intact.read_text()), json.loads(args.randomized.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {report['paired_episodes']} matched episodes; report: {args.output}")


if __name__ == "__main__":
    main()
