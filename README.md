<div align="center">

# EmbodiedSlotSSM

### Rethinking Progression of Memory State in Robotic Manipulation:<br>An Object-Centric Perspective

**Nhat Chung\*, Taisei Hanyu\*, Toan Nguyen, Huy Le,<br>
Frederick Bumgarner, Duy Minh Ho Nguyen, Khoa Vo, Kashu Yamazaki,<br>
Chase Rainwater, Tung Kieu, Anh Nguyen, Ngan Le**

**AAAI 2026** · \* Equal contribution

[![Project](https://img.shields.io/badge/Project-LIBERO--Mem-blue?style=flat-square)](https://libero-mem.github.io/)
[![Paper](https://img.shields.io/badge/arXiv-2511.11478-b31b1b?style=flat-square)](https://arxiv.org/abs/2511.11478)
[![Models](https://img.shields.io/badge/🤗_Hugging_Face-Models-yellow?style=flat-square)](https://huggingface.co/nhatcm/EmbodiedSlotSSM)
[![Data](https://img.shields.io/badge/🤗_Hugging_Face-LIBERO--Mem-yellow?style=flat-square)](https://huggingface.co/datasets/libero-mem/LIBERO-Mem)

</div>

## Introduction

**EmbodiedSlotSSM** is an object-centric memory policy for memory-dependent robotic manipulation on LIBERO-Mem. Built on OpenVLA-7B, the policy represents a scene with 16 object slots and models their progression over a causal 32-observation window. Training reconstructs 25 past steps and predicts six future steps; inference uses only current and past observations.

The repository provides implementations and instructions for:

- **Training:** object-slot learning, temporal pretraining, and action-policy training.
- **Evaluation:** oracle, learned-subgoal, and no-subgoal policies using the official LIBERO-Mem evaluator.
- **Grounding:** per-task and per-object box, mask, and identity diagnostics.
- **Correspondence ablation:** a matched comparison with randomized temporal slot assignment.

Pretrained weights are hosted on Hugging Face. Keep datasets, checkpoints, and generated evaluation outputs outside the source tree. See [replication scope](docs/REPLICATION.md) for provenance and retraining details.

For a walkthrough of the entry points and data flow, see [Code flow](docs/CODE_FLOW.md).

## Table of Contents

- [Installation](#installation)
- [Datasets](#datasets)
- [Pretrained Models](#pretrained-models)
- [Training](#training)
- [Evaluation](#evaluation)
- [Grounding and Correspondence Ablation](#grounding-and-correspondence-ablation)
- [Replication with Agents](#replication-with-agents)
- [Repository Structure](#repository-structure)
- [Citation](#citation)
- [Acknowledgement](#acknowledgement)

## Installation

Use Linux, **Python 3.10**, **PyTorch 2.2.0**, and an NVIDIA GPU with the CUDA 12.1 toolchain. CUDA extensions are pinned in `requirements-cuda.txt`. The training examples use two GPUs.

Run these commands from the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install -r requirements.txt
python -m pip install -r requirements-cuda.txt --no-build-isolation
python -m pip install -e . --no-deps
```

Follow [SETUP.md](docs/SETUP.md#official-simulator) to install the pinned LIBERO-Mem simulator and its customized robosuite, then configure local paths:

```bash
cp .env.example .env
# Edit .env: replace every placeholder with an absolute local path.
source .env
```

Set `POLICY_ROOT` and `OPENVLA` for model downloads, `LIBERO_RAW` for evaluation data, and `EVAL_ROOT` for generated outputs. Training also uses `LIBERO_ANNOTATED`, `LIBERO_RLDS`, and `TRAIN_ROOT`. Keep the simulator environment exports from the setup guide active in each shell.

## Datasets

| Dataset | Purpose |
| --- | --- |
| [LIBERO-Mem-Raw](https://huggingface.co/datasets/libero-mem/LIBERO-Mem-Raw) | Official evaluation and simulator initial states |
| [LIBERO-Mem](https://huggingface.co/datasets/libero-mem/LIBERO-Mem) | Annotated HDF5 and metadata for training |

Download and build the RLDS training split using [the dataset instructions](docs/SETUP.md#datasets). Training uses demonstrations 1–100; demonstrations 101–120 remain held out for unseen evaluation. Preserve numeric demonstration ordering.

## Pretrained Models

Download all three policies from [nhatcm/EmbodiedSlotSSM](https://huggingface.co/nhatcm/EmbodiedSlotSSM). The repository is public and contains weights, interaction embeddings, and required configuration/tokenizer files. Downloads require no authentication.

| model | Hugging Face weights | Local directory | Evaluation manifest |
| --- | --- | --- | --- |
| Oracle subgoal | [Oracle checkpoint](https://huggingface.co/nhatcm/EmbodiedSlotSSM/tree/fa659cc8e492d7ec647f4e35c21bda49e0194d40/oracle) | `$POLICY_ROOT/oracle` | [oracle.json](configs/oracle.json) |
| Learned subgoal | [Learned-subgoal checkpoint](https://huggingface.co/nhatcm/EmbodiedSlotSSM/tree/fa659cc8e492d7ec647f4e35c21bda49e0194d40/learned-subgoal) | `$POLICY_ROOT/learned-subgoal` | [learned-subgoal.json](configs/learned-subgoal.json) |
| No subgoal | [No-subgoal checkpoint](https://huggingface.co/nhatcm/EmbodiedSlotSSM/tree/fa659cc8e492d7ec647f4e35c21bda49e0194d40/no-subgoal) | `$POLICY_ROOT/no-subgoal` | [no-subgoal.json](configs/no-subgoal.json) |

After configuring `.env`, download the policies plus their [OpenVLA-7B foundation model](https://huggingface.co/openvla/openvla-7b/tree/47a0ec7fc4ec123775a391911046cf33cf9ed83f):

```bash
huggingface-cli download openvla/openvla-7b \
  --revision 47a0ec7fc4ec123775a391911046cf33cf9ed83f --local-dir "$OPENVLA"
huggingface-cli download nhatcm/EmbodiedSlotSSM \
  --revision fa659cc8e492d7ec647f4e35c21bda49e0194d40 --local-dir "$POLICY_ROOT"
```

The download places each policy in its own directory: `oracle/`, `learned-subgoal/`, and `no-subgoal/` under `$POLICY_ROOT`. Preserve this layout. Each policy needs its matching LoRA adapter, Stage-2 and Stage-3 weights, tokenizer/processor, action-normalization statistics, and interaction embeddings. The evaluator checks file sizes and SHA-256 hashes against the supplied manifests before loading.

## Training

Follow [TRAINING.md](docs/TRAINING.md) for all three stages:

1. Learn object slots from annotated demonstrations.
2. Pretrain temporal dynamics with B25/F6 targets.
3. Train the action policy with oracle, predicted, or neutral subgoal conditioning.

The guide also explains how to create a manifest for newly trained weights. Use the supplied checkpoints to replicate evaluation: the legacy oracle's complete training recipe was not recovered, so the training instructions do not promise exact reconstruction of those weights.

## Evaluation

Choose the split explicitly. To evaluate all three policies on **seen** initializations, first inspect the commands without loading the GPU stack:

```bash
python scripts/evaluate.py --variant all --split seen --dry-run
```

Then check the target environment and launch evaluation:

```bash
python scripts/check_environment.py --gpu
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --variant all --split seen
```

The protocol uses ten tasks, 20 episodes per task and split, simulator/model seed 7, full official rollout budgets, and terminal scoring. **Seen** uses the first 20 numerically ordered demonstrations; **unseen** uses the final 20 held-out demonstrations.

Use `--split unseen` for held-out evaluation. To run both splits in a separate output root:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --variant all --split both --output-root "$EVAL_ROOT/both-splits"
```

The official script's `--eval_mode` has no default. This repository's convenience wrapper defaults to `--split both` when omitted. Paths come from `.env` and can be overridden with CLI flags; each run needs a fresh output directory. See [EVALUATION.md](docs/EVALUATION.md) for direct evaluator commands and per-task aggregation of newly generated outputs.

## Grounding and Correspondence Ablation

Use the same oracle checkpoint, split, seed, and episode count for the intact diagnostic control and randomized temporal assignment:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --variant oracle --split seen --mode tracking
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --variant oracle --split seen --mode random-assignment
```

Use `--split unseen` or `--split both` consistently on both commands to extend the comparison. Grounding diagnostics record per-frame boxes, masks, matches, identities, actions, and decoded past/future boxes. The ablation randomizes temporal slot correspondence by permuting complete fused features per observation frame, then restoring output order before action fusion. Assignment seed 73017 is independent of simulator/model seed 7.

[EVALUATION.md](docs/EVALUATION.md#grounding-and-temporal-correspondence) provides per-task/per-object aggregation, detection and memory-channel identity metrics, and paired-comparison commands. This ablation measures dependence on temporal correspondence in one fixed policy; divergent action trajectories mean its grounding scores do not compare detectors on identical images.

## Replication with Agents

[AGENTS.md](AGENTS.md) guides coding agents through setup, artifact verification, evaluation, and reporting while preserving model and scoring behavior. Start with the CPU checks:

```bash
python -m unittest discover -s tests -v
python scripts/check_source_tree.py
```

These checks validate source parity, interfaces, and synthetic metric/routing behavior. GPU execution and training convergence require validation on the target machine; run `python scripts/check_environment.py --gpu` before evaluation.

## Repository Structure

```text
configs/                      # Checksummed policy manifests
datasets/LIBERO_Mem/           # Annotated HDF5 → training RLDS conversion
dlimp_openvla/                # Training data pipeline dependency
training/                     # Slot, temporal dynamics, and action training
prismatic/                    # Model, losses, and training data components
experiments/robot/libero/      # Evaluation adapters, diagnostics, official reference
scripts/                      # Launch, environment checks, new-run aggregation
tests/                        # CPU interface, provenance, and metric tests
docs/                         # Setup, training, evaluation, replication details
AGENTS.md                     # Agent-assisted replication instructions
```

## Citation

If this implementation supports your research, please cite:

```bibtex
@inproceedings{chung2026rethinking,
  title={Rethinking Progression of Memory State in Robotic Manipulation: An Object-Centric Perspective},
  author={Chung, Nhat and Hanyu, Taisei and Nguyen, Toan and Le, Huy and
          Bumgarner, Frederick and Nguyen, Duy Minh Ho and Vo, Khoa and
          Yamazaki, Kashu and Rainwater, Chase and Kieu, Tung and
          Nguyen, Anh and Le, Ngan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2026},
  url={https://arxiv.org/abs/2511.11478}
}
```

## Acknowledgement

This repository builds on [OpenVLA](https://github.com/openvla/openvla), [Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms), [LIBERO-Mem](https://github.com/libero-mem/libero-mem), [Mamba](https://github.com/state-spaces/mamba), and [CLIP](https://github.com/openai/CLIP). See [third-party notices](THIRD_PARTY_NOTICES.md) for source and licensing notes.

We thank the authors and maintainers of these projects for sharing their code, models, and datasets with the research community.
