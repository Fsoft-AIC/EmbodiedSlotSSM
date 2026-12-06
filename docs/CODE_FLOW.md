# Code flow

Start with [setup](SETUP.md), then follow the entry points below. The source
comments explain the boundaries between data preparation, model computation,
official simulator control, and output aggregation.

```mermaid
flowchart LR
    Data[Annotated HDF5] --> RLDS[RLDS episodes]
    RLDS --> Slots[Object-slot training]
    Slots --> Dynamics[Temporal pretraining]
    Dynamics --> Actions[Action training]
    Actions --> Manifest[Local policy manifest]
    Manifest --> Evaluation[Official evaluation adapter]
    HF[Pretrained HF weights and supplied manifests] --> Evaluation
    Evaluation --> Outputs[Episode results and optional diagnostics]
    Outputs --> Tables[Aggregation and paired comparison]
```

## Data and training

1. [Dataset builder](../datasets/LIBERO_Mem/LIBERO_Mem_dataset_builder.py) reads
   annotated HDF5 observations, actions, and object metadata into RLDS episodes.
   Training includes demonstrations 1–100; 101–120 remain held out. Numeric
   demonstration ordering is part of the split definition.
2. [Object-slot training](../training/train_slots.py) predicts boxes, objectness,
   and masks. A matched object loss aligns slot predictions with annotations.
   The resulting object-centric checkpoint initializes temporal pretraining.
3. [Temporal pretraining](../training/train_dynamics.py) freezes the learned
   detection components, binds interaction-state embeddings to slots, and runs
   causal dynamics. `horizon_projection` constructs latent targets at offsets
   `[-25, ..., -1, 1, ..., 6]`, excluding the current observation. Its mask excludes
   unavailable or padded targets. The optimizer uses latent reconstruction;
   detached detection heads provide additional diagnostic metrics.
4. [Action training](../training/train_actions.py) restores the representation
   and selects oracle, predicted, or neutral subgoal conditioning. It predicts
   five 7D actions per supervised observation, masks padded action chunks, and
   excludes rotation coordinates when `train_rotation=False`. Gradient
   accumulation counts optimizer updates separately from input batches.
5. [Manifest creation](../scripts/create_policy_manifest.py) hashes the completed
   run's adapter, representation/action checkpoints, processor/tokenizer, action
   statistics, and interaction embeddings. Use a separate manifest for new
   weights; the supplied manifests identify the pretrained policies.

The shared model is in
[modeling_prismatic.py](../prismatic/extern/hf/modeling_prismatic.py):
`get_obj_slots` extracts observations, `get_slot_dynamics` models their temporal
progression, and `EmbodiedDecodedSlotSSM.forward` produces action chunks.
[training_losses.py](../prismatic/losses/training_losses.py) implements matched
object losses and subgoal supervision. See [TRAINING.md](TRAINING.md) for commands
and the limits on exact reconstruction of historical checkpoints.

## Evaluation

The launcher [scripts/evaluate.py](../scripts/evaluate.py) separates three steps:

1. `parse_args` resolves CLI/environment paths and validates the whole run plan.
2. `commands` expands variants and splits into separate module invocations.
3. `main` prints the plan for `--dry-run`, or launches each evaluator in a fresh
   process after checking that every output directory is empty.

`POLICY_ROOT` is the download root containing `oracle/`, `learned-subgoal/`, and
`no-subgoal/`. The corresponding configuration in `configs/` resolves artifact
paths relative to the selected variant directory.

The [ordinary evaluation driver](../experiments/robot/libero/eval_slotssm_official.py)
then follows this sequence:

```mermaid
flowchart TD
    Check[Verify upstream source and artifact hashes] --> Load[Load foundation, LoRA, representation, action weights]
    Load --> Hooks[Install model and recorder hooks]
    Hooks --> Task[Select task, split, and episode budget]
    Task --> Observe[Official loop records observations]
    Observe --> Slots[Extract slots and choose subgoal states]
    Slots --> Action[Predict normalized action]
    Action --> Step[Official conversion and simulator step]
    Step --> Observe
    Step --> Save[At full budget: terminal score, video, and episode row]
```

- [slotssm_eval_config.py](../experiments/robot/libero/slotssm_eval_config.py)
  verifies the external simulator source and checks each artifact's size/hash.
- [slotssm_policy.py](../experiments/robot/libero/slotssm_policy.py) loads the
  foundation model, merges LoRA, restores Stage-2 representation tensors, then
  overlays Stage-3 weights. It also loads normalization statistics, the
  processor, and interaction embeddings.
- `OfficialPolicyAdapter` connects model loading, task/episode initialization,
  slot/action queries, and output saving to the original simulator loop.
  Oracle states use the online binder; learned states use the subgoal head;
  neutral states use the cached constant embedding.
- Runtime uses the pinned evaluator in `$LIBERO_MEM_REPO`. The local
  [reference](../experiments/robot/libero/eval_libero_mem_reference.py) supports
  the CPU parity test. `compile_official_main` substitutes only its model-specific
  history length; simulator stepping and terminal scoring remain in that loop.

The official script has no default `--eval_mode`. The launcher defaults to both
splits; use `--split seen` or `--split unseen` explicitly to select one.

## Grounding and correspondence

[TrackingAdapter](../experiments/robot/libero/eval_slotssm_official_tracking.py)
extends the ordinary adapter. It computes the original action first, then reads
existing slots and latent states to record diagnostics. RNG/action-parity checks
guard this instrumentation. At episode end, decoded boxes are compared with the
same physical object's ground truth at each actual target time.

[RandomAssignmentAdapter](../experiments/robot/libero/eval_slotssm_official_random_assignment.py)
extends tracking with hooks around SlotSSM. The input hook permutes complete
fused features per absolute observation frame; the output hook inverts those
permutations before action fusion and diagnostic decoding. Overlapping windows
reuse frame assignments, initial padding reuses frame zero, and a separate RNG
keeps assignment sampling independent of the policy/simulator seed.

[grounding_metrics.py](../experiments/robot/libero/grounding_metrics.py) matches
boxes and masks independently. Identity switches require matches in adjacent
frames. Native slot identities and randomized memory-channel identities have
separate counters; interpret switch rates together with detection coverage.

## Results and validation

[summarize_evaluations.py](../scripts/summarize_evaluations.py) validates complete
task/episode records before writing tables. Grounding ratios use pooled counts;
temporal IoU uses eligible object-pair counts. Terminal success, tiered progress,
and observed subgoal completion remain separate quantities.

[compare_correspondence.py](../scripts/compare_correspondence.py) accepts matched
intact/randomized runs only after checking checkpoints, split, seed, demonstration
keys, rollout budgets, and diagnostic integrity flags.

Run `python -m unittest discover -s tests -v` and
`python scripts/check_source_tree.py` before handing back changes. CPU checks
cover source parity, dataset conversion and routing when dependencies are
available, CLI planning/preflight, artifact validation, and metrics on synthetic
episodes. They do not execute a GPU rollout or demonstrate training convergence.
