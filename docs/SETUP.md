# Environment, datasets, and model artifacts

Run commands from the repository root. Install the Python 3.10 environment in
the README before continuing. `requirements.txt` and `requirements-cuda.txt` pin
the packaging and evaluation dependencies; the historical training environment
was not recovered in full.
The pinned CUDA extensions build against the installed PyTorch/CUDA toolchain.
Install PyTorch before `requirements-cuda.txt` and retain `--no-build-isolation`.

## Official simulator

```bash
git clone https://github.com/libero-mem/libero-mem.git ../libero-mem
git -C ../libero-mem checkout 0eee0defa4024e51511b6e15a79f30e9620209de
export LIBERO_MEM_REPO="$(realpath ../libero-mem)"
python -m pip install -e "$LIBERO_MEM_REPO/thirdparty/robosuite" --no-deps
export PYTHONPATH="$PWD:$LIBERO_MEM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$PWD/.libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
```

Use the customized robosuite in the pinned simulator checkout. On the first
simulator import, answer `N` to its dataset-directory prompt to write its default
asset configuration. Evaluation receives the raw demonstration directory
explicitly. The evaluator checks official source/helper hashes before loading
models; do not edit those files to resolve an interface or scoring difference.

Copy `.env.example` to `.env`, replace every placeholder with an absolute local
path, and `source .env`. Keep `EVAL_ROOT` and `TRAIN_ROOT` outside this source tree,
or under its ignored `outputs/` directory. Retain the `PYTHONPATH` and simulator
cache exports above in every new shell. Hugging Face authentication should use
its normal credential store, not a token in `.env` or source files.

## Datasets

```bash
huggingface-cli download libero-mem/LIBERO-Mem-Raw --repo-type dataset \
  --revision 61917674055e8b1cbbfd22c1b54c28d20c1a1584 \
  --include "*.hdf5" --local-dir "$LIBERO_RAW"
huggingface-cli download libero-mem/LIBERO-Mem --repo-type dataset \
  --revision 6df130c05b82e09294fa9534e84a069687b72d33 \
  --include "*.hdf5" "metainfo.json" --local-dir "$LIBERO_ANNOTATED"
```

The raw directory must contain the ten task HDF5 files directly, rather than
another nested directory. Evaluation replays their simulator states. Training
uses the separately annotated data and its `metainfo.json`.

```bash
CUDA_VISIBLE_DEVICES="" LIBERO_MEM_HDF5_DIR="$LIBERO_ANNOTATED" \
  tfds build datasets/LIBERO_Mem --data_dir "$LIBERO_RLDS"
```

The builder writes `$LIBERO_RLDS/libero_mem/1.0.0/`. It includes demonstrations
1–100, ordered numerically, and excludes held-out demonstrations 101–120. Keep
this split even when debugging a small sample.

## Foundation and policy downloads

The README contains direct links to the three model directories. Use these pins:

```bash
huggingface-cli download openvla/openvla-7b \
  --revision 47a0ec7fc4ec123775a391911046cf33cf9ed83f --local-dir "$OPENVLA"
huggingface-cli download nhatcm/EmbodiedSlotSSM \
  --revision fa659cc8e492d7ec647f4e35c21bda49e0194d40 --local-dir "$POLICY_ROOT"
```

The policy repository is public and requires no authentication. The download
creates `oracle/`, `learned-subgoal/`, and `no-subgoal/` under `$POLICY_ROOT`.
Each policy directory must retain its own adapter, slots, assets,
processor/tokenizer, and action statistics. Training instructions reuse the
cached interaction text embeddings from `$POLICY_ROOT/oracle/assets/`.

Model construction may also download the CLIP backbone used by the original
implementation. Prime this cache through normal model loading on a machine with
network access before scheduling offline GPU jobs. Do not replace the CLIP model
or its preprocessing to work around an empty cache.

## Checks and troubleshooting

```bash
python -m unittest discover -s tests -v
python scripts/check_environment.py --gpu
python scripts/evaluate.py --variant all --split both --dry-run
```

- **CUDA extensions fail to build:** check the Python, PyTorch, CUDA toolkit,
  and pinned extension versions. `ninja` and `packaging` must be installed before
  building the extensions. Do not silently upgrade the model stack.
- **`libero.libero` cannot be imported:** add the outer simulator checkout to
  `PYTHONPATH`, as above. A different pip package named `libero` is not a substitute.
- **Official source checksum mismatch:** verify the checkout revision and its
  local changes; use a clean pinned checkout rather than disabling verification.
- **Policy checksum mismatch:** re-download the pinned revision and check that
  `--checkpoint_dir` points to the selected variant's root. Do not mix adapters.
- **No visible CUDA device:** check `CUDA_VISIBLE_DEVICES`, driver visibility,
  EGL support, and `torch.cuda.is_available()` on the actual execution host.
- **Tests skip dataset conversion or routing checks:** install the indicated
  optional dependencies in the target environment and rerun. A skip is not a
  successful execution of that component.
