"""Plan and launch policy evaluations from local model and dataset paths.

Flow: parse paths/options -> expand variants and splits -> check every output
directory -> print commands or launch each evaluator in its own process.
Planning uses only the standard library; GPU imports happen in the child process.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# Each variant pairs the evaluator's conditioning mode with its HF subdirectory.
VARIANTS = {"oracle": ("oracle", "oracle"), "learned-subgoal": ("predicted", "learned-subgoal"),
            "no-subgoal": ("neutral", "no-subgoal")}
MODULES = {"standard": "eval_slotssm_official", "tracking": "eval_slotssm_official_tracking",
           "random-assignment": "eval_slotssm_official_random_assignment"}


def commands(args):
    """Build argument lists without creating directories or importing the model."""
    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    if args.mode != "standard" and variants != ["oracle"]:
        raise ValueError("The replicated grounding/correspondence protocol uses --variant oracle")
    splits = ["seen", "unseen"] if args.split == "both" else [args.split]
    paths = {name: Path(getattr(args, name)).expanduser().resolve()
             for name in ("policy_root", "base_model", "libero_mem_repo", "raw_data_dir", "output_root")}
    result = []
    for variant in variants:
        phase, subdirectory = VARIANTS[variant]
        for split in splits:
            # Isolate every mode/variant/split so independent runs cannot mix outputs.
            result.append([sys.executable, "-m", "experiments.robot.libero." + MODULES[args.mode],
                           "--policy_manifest", str(ROOT / "configs" / (variant + ".json")),
                           "--checkpoint_dir", str(paths["policy_root"] / subdirectory),
                           "--base_model", str(paths["base_model"]), "--policy_phase", phase,
                           "--eval_mode", split, "--episodes_per_task", str(args.episodes_per_task),
                           "--seed", str(args.seed), "--libero_mem_repo", str(paths["libero_mem_repo"]),
                           "--raw_data_dir", str(paths["raw_data_dir"]), "--output_dir",
                           str(paths["output_root"] / args.mode / variant / split)])
    return result


def parse_args(argv=None):
    """Resolve CLI/environment settings and reject invalid plans before launch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=[*VARIANTS, "all"], default="oracle")
    parser.add_argument("--split", choices=["seen", "unseen", "both"], default="both")
    parser.add_argument("--mode", choices=MODULES, default="standard")
    parser.add_argument("--episodes-per-task", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true")
    for flag, variable in [("policy-root", "POLICY_ROOT"), ("base-model", "OPENVLA"),
                           ("libero-mem-repo", "LIBERO_MEM_REPO"), ("raw-data-dir", "LIBERO_RAW"),
                           ("output-root", "EVAL_ROOT")]:
        parser.add_argument("--" + flag, default=os.environ.get(variable), help=f"Default: ${variable}")
    args = parser.parse_args(argv)
    missing = [name for name in ("policy_root", "base_model", "libero_mem_repo", "raw_data_dir", "output_root")
               if not getattr(args, name)]
    if missing:
        parser.error("Set paths in .env or supply: " + ", ".join("--" + n.replace("_", "-") for n in missing))
    if not 1 <= args.episodes_per_task <= 20:
        parser.error("--episodes-per-task must be between 1 and 20; use 20 for complete replication")
    try:
        jobs = commands(args)
    except ValueError as error:
        parser.error(str(error))
    # Check all targets before launching the first expensive run.
    for command in jobs:
        output = Path(command[-1])
        if not args.dry_run and output.exists() and any(output.iterdir()):
            parser.error(f"Output directory is not empty: {output}; choose a fresh --output-root")
    return args, jobs


def main():
    args, jobs = parse_args()
    for command in jobs:
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            # A fresh process keeps model state and diagnostic hooks local to one run.
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
