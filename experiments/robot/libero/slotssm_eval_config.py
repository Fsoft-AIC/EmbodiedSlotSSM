"""Validate the evaluated policy artifacts and official simulator interface.

The driver checks upstream source hashes, then resolves a variant's manifest
against its checkpoint directory and hashes its files before GPU model loading.
Manifests select matching artifacts; they do not certify training completion.
"""

import hashlib
import json
from pathlib import Path

UPSTREAM_REVISION = '0eee0defa4024e51511b6e15a79f30e9620209de'
UPSTREAM_SHA256 = {'scripts/mem_6_run_evaluation_env_pred.py': '8f371a016e9e9ad3077ac1ccd602c00527b25b384270c372b1386713aff12dca',
 'scripts/experiments/robot/openvla_utils.py': '7c3eaa8ee038df096b17ce860698b65849cdfb7a7717da73b5e0b8f30b4a8286',
 'scripts/experiments/robot/robot_utils.py': '3db9bf5cf56f12b2a9ba2d0f0108afa98edad705562b8bede4f67ebaa3842e9d',
 'scripts/experiments/robot/libero/libero_utils.py': '9e3d66bf4f7404ad54edc8f09c5b35213f90054d777a288148446f99b37c9bbf'}


def file_sha256(path):
    """Hash in bounded chunks so checkpoint validation does not load weights into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()




def atomic_json(path, document):
    """Replace a complete progress/result document in the same output directory."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n")
    temporary.replace(path)


def apply_policy_manifest(args):
    """Resolve legacy policy artifacts without inventing training verification."""
    args.policy_manifest = args.policy_manifest.expanduser().resolve()
    manifest = json.loads(args.policy_manifest.read_text())
    # Relative artifact paths are local to the selected variant, not the code tree.
    root = getattr(args, "checkpoint_dir", None) or args.policy_manifest.parent
    root = Path(root).expanduser().resolve()
    def artifact_path(value):
        path = Path(value).expanduser()
        return (path if path.is_absolute() else root / path).resolve()
    if manifest["policy_phase"] != args.policy_phase:
        raise ValueError("Policy manifest phase mismatch")
    for name in ("adapter_dir", "stage2_checkpoint", "stage3_checkpoint", "interaction_cache"):
        setattr(args, name, artifact_path(manifest[name]))
    args.base_model = str(Path(args.base_model).expanduser().resolve())
    for name in ("number_of_slots", "bwd_steps", "fwd_steps",
                 "subgoal_conditioning", "slot_memory", "train_rotation"):
        setattr(args, name, manifest[name])
    if args.subgoal_conditioning != args.policy_phase:
        raise ValueError("Policy manifest conditioning mismatch")
    if args.bwd_steps + args.fwd_steps + 1 != manifest["horizon_size"]:
        raise ValueError("Policy manifest horizon mismatch")
    if args.stage3_checkpoint.parent != args.adapter_dir:
        raise ValueError("Policy manifest must pair Stage-3 and LoRA artifacts")
    # Verify every recorded artifact before the caller imports or constructs a model.
    args.checkpoint_sha256 = {}
    for item in manifest["files"]:
        path = artifact_path(item["path"])
        actual = file_sha256(path)
        if path.stat().st_size != item["bytes"] or actual != item["sha256"]:
            raise ValueError(f"Artifact differs from policy manifest: {path}")
        args.checkpoint_sha256[str(path)] = actual
    required = {args.stage2_checkpoint, args.stage3_checkpoint,
                args.adapter_dir / "adapter_model.safetensors", args.interaction_cache}
    if not required.issubset({artifact_path(item["path"]) for item in manifest["files"]}):
        raise ValueError("Policy manifest omits required artifact hashes")
    args.legacy_subgoal_gate = manifest.get("legacy_subgoal_gate")
    if args.legacy_subgoal_gate is not None and (
            args.policy_phase != "oracle" or args.legacy_subgoal_gate != 1.0):
        raise ValueError("Only original oracle direct fusion may restore a unit gate")
    return args


def verify_upstream_source(root):
    """Reject changes to the official evaluator and imported rollout helpers."""
    root = Path(root).expanduser().resolve()
    for relative, expected in UPSTREAM_SHA256.items():
        path = root / relative
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"Official source differs from the recorded evaluation: {path}")
    return root


def full_sequence_success(satisfied_goals, total_goals):
    """Only a completed ordered goal sequence is an episode success.

    LIBERO-Mem's ``_check_success`` also returns True for individual
    subgoal transitions. Its return value cannot score the whole episode.
    """
    if total_goals < 1 or not 0 <= satisfied_goals <= total_goals:
        raise ValueError(f"Invalid goal progress: {satisfied_goals}/{total_goals}")
    return satisfied_goals == total_goals


def result_summary(task_results):
    """Pool terminal episode outcomes; retain subgoal progression as a separate metric."""
    tasks = {}
    for task, episodes in task_results.items():
        rows = list(episodes.values())
        if any(row["success"] and row["tiered_success"] != 1.0 for row in rows):
            raise ValueError(f"Incomplete goal sequence labeled successful in {task}")
        successes = sum(row["success"] for row in rows)
        tasks[task] = {
            "episodes": len(rows), "successes": successes,
            "success_rate": successes / len(rows) if rows else 0.0,
            "mean_tiered_success": sum(row["tiered_success"] for row in rows) / len(rows) if rows else 0.0,
        }
    count = sum(item["episodes"] for item in tasks.values())
    successes = sum(item["successes"] for item in tasks.values())
    return {"episodes": count, "successes": successes,
            "success_rate": successes / count if count else 0.0, "per_task": tasks}
