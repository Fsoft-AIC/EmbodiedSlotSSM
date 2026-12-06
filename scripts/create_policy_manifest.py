"""Record local artifacts from a new training run for official evaluation."""
import argparse
import hashlib
import json
from pathlib import Path


def file_record(path):
    """Record identity without deserializing or changing a checkpoint."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--interaction-cache", type=Path, required=True)
    parser.add_argument("--phase", choices=("oracle", "predicted", "neutral"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists; choose a new manifest filename")
    adapter = args.adapter_dir.expanduser().resolve()
    stage2 = args.stage2_checkpoint.expanduser().resolve()
    cache = args.interaction_cache.expanduser().resolve()
    stage3 = adapter / "object_centric_bwd25_fwd6_actionable.safetensors"
    # Capture the complete loading bundle, not just the custom action weights.
    required = [stage2, stage3, adapter / "adapter_model.safetensors", cache,
                adapter / "adapter_config.json", adapter / "dataset_statistics.json",
                adapter / "preprocessor_config.json", adapter / "tokenizer_config.json",
                adapter / "tokenizer.json"]
    for path in required:
        if not path.is_file():
            parser.error(f"Missing training artifact: {path}")
    files = {p for p in adapter.iterdir() if p.is_file()
             and p.suffix in (".json", ".model")}
    files.update(required)
    # This describes artifact identity; it makes no claim about convergence.
    manifest = dict(policy_phase=args.phase, subgoal_conditioning=args.phase,
                    adapter_dir=str(adapter), stage2_checkpoint=str(stage2),
                    stage3_checkpoint=str(stage3), interaction_cache=str(cache),
                    base_model="openvla/openvla-7b", number_of_slots=16,
                    horizon_size=32, bwd_steps=25, fwd_steps=6,
                    slot_memory="window", train_rotation=False, legacy_subgoal_gate=None,
                    files=[file_record(p) for p in sorted(files)],
                    provenance=dict(kind="local_training_artifact_hashes", training_completion_not_reverified=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
