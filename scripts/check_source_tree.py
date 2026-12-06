"""Audit candidate repository files for excluded experiment artifacts."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                                    cwd=ROOT, text=True).splitlines()
    forbidden = []
    for name in names:
        p = Path(name)
        if (p.parts[0] in {"results", "reports", "outputs", "checkpoints", "weights", "runs", "logs"}
                or p.suffix.lower() in {".csv", ".h5", ".hdf5", ".safetensors", ".pt", ".pth", ".ckpt",
                                        ".mp4", ".gif", ".npz", ".npy", ".pyc", ".log"}
                or p.name.startswith(("results_", "live_progress"))):
            forbidden.append(name)
    if forbidden:
        raise SystemExit("Excluded artifacts in candidate source tree:\n" + "\n".join(forbidden))
    print(f"Source-tree audit passed for {len(names)} candidate files; no bundled results or weights.")


if __name__ == "__main__":
    main()
