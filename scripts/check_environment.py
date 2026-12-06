"""Check replication prerequisites without installing or downloading anything."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.robot.libero.slotssm_eval_config import UPSTREAM_REVISION, verify_upstream_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Also import PyTorch and require a visible CUDA GPU")
    args = parser.parse_args()
    failures = []
    if sys.version_info[:2] != (3, 10):
        failures.append(f"Python {sys.version_info.major}.{sys.version_info.minor}: replication requires Python 3.10")
    for requirements in ["requirements.txt", "requirements-cuda.txt"]:
        for line in (ROOT / requirements).read_text().splitlines():
            if "==" not in line or line.lstrip().startswith("#"):
                continue
            name, expected = line.strip().split("==", 1)
            try:
                actual = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                failures.append(f"Missing {name}=={expected}")
                continue
            if actual.split("+", 1)[0] != expected:
                failures.append(f"{name}: installed {actual}, pinned {expected}")
    for package in ["clip", "dlimp"]:
        try:
            importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            failures.append(f"Missing {package}; see requirements.txt")
    for variable in ["POLICY_ROOT", "OPENVLA", "LIBERO_MEM_REPO", "LIBERO_RAW"]:
        value = os.environ.get(variable)
        if not value or not Path(value).expanduser().is_dir():
            failures.append(f"{variable}: set an existing local directory in .env")
    if os.environ.get("LIBERO_MEM_REPO"):
        try:
            verify_upstream_source(os.environ["LIBERO_MEM_REPO"])
        except ValueError as error:
            failures.append(str(error))
    if args.gpu:
        try:
            import torch
            if not torch.cuda.is_available():
                failures.append("PyTorch cannot access a CUDA GPU")
            else:
                print("GPU:", torch.cuda.get_device_name(0), "CUDA runtime:", torch.version.cuda)
                if torch.version.cuda != "12.1":
                    print("Note: the recorded runtime uses CUDA 12.1; validate any different stack.")
        except ImportError as error:
            failures.append(f"Cannot import PyTorch: {error}")
    if failures:
        print("Prerequisites needing attention:\n" + "\n".join("- " + item for item in failures))
        raise SystemExit(1)
    print("Environment pins and local paths passed. Official source revision:", UPSTREAM_REVISION)
    print("This check does not execute a rollout or certify checkpoint contents; the evaluator hashes them before loading.")


if __name__ == "__main__":
    main()
