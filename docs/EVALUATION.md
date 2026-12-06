# evaluation, grounding, and correspondence

All commands run from the repository root after [setup](SETUP.md). Source `.env`
and the simulator environment exports in that guide. Use fresh output roots for
independent runs. Model/processor loading and action computation retain their
source implementation; the official main loop is reused with only its history
constant replaced by the trained 32-frame length.

## Ordinary evaluation

The wrapper launches three variants and two splits sequentially on one visible
GPU, or a selected subset:

```bash
python scripts/evaluate.py --variant all --split both --dry-run
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --variant all --split both
```

Paths default to `POLICY_ROOT`, `OPENVLA`, `LIBERO_MEM_REPO`, `LIBERO_RAW`, and
`EVAL_ROOT`. Run `--help` for explicit path overrides. To inspect the underlying
interface or launch a single run directly:

```bash
python -m experiments.robot.libero.eval_slotssm_official --help
CUDA_VISIBLE_DEVICES=0 python -m experiments.robot.libero.eval_slotssm_official \
  --policy_manifest configs/learned-subgoal.json \
  --checkpoint_dir "$POLICY_ROOT/learned-subgoal" \
  --base_model "$OPENVLA" --policy_phase predicted --eval_mode unseen \
  --episodes_per_task 20 --seed 7 \
  --libero_mem_repo "$LIBERO_MEM_REPO" --raw_data_dir "$LIBERO_RAW" \
  --output_dir "$EVAL_ROOT/standard/learned-subgoal/unseen"
```

The complete protocol uses ten tasks and 20 episodes per task and split, under
simulator/model seed 7. Seen uses the first 20 numerically ordered demonstrations;
unseen uses the final 20 held-out demonstrations. Full official step budgets,
sequential-goal updates, preprocessing, settling, gripper conversion, and terminal
scoring are preserved. Untrained rotation dimensions are zeroed after action
denormalization to match these policies.

The oracle manifest restores the absent legacy gate to 1.0. The learned policy
retains its trained gate/predictor. No-subgoal uses the saved zero gate and neutral
embedding. The manifest hashes verify checkpoint identity before inference.

For a smoke run, set `--episodes-per-task 1` and a separate `--output-root`.
This samples one episode on each of the ten tasks; it is not a complete
replication. A smoke result must not be pooled with a 20-episode run.

## Summarize newly generated outputs

Each completed run produces `protocol.json`, `live_progress.json`,
`results_seen.json` or `results_unseen.json`, and rollout videos. There are no
saved reference scores in this source repository. Aggregate actual generated
JSONs with explicit labels:

```bash
python scripts/summarize_evaluations.py \
  --run oracle-seen "$EVAL_ROOT/standard/oracle/seen/results_seen.json" \
  --run oracle-unseen "$EVAL_ROOT/standard/oracle/unseen/results_unseen.json" \
  --run learned-seen "$EVAL_ROOT/standard/learned-subgoal/seen/results_seen.json" \
  --run learned-unseen "$EVAL_ROOT/standard/learned-subgoal/unseen/results_unseen.json" \
  --run neutral-seen "$EVAL_ROOT/standard/no-subgoal/seen/results_seen.json" \
  --run neutral-unseen "$EVAL_ROOT/standard/no-subgoal/unseen/results_unseen.json" \
  --output-dir "$EVAL_ROOT/summary-standard"
```

The summarizer requires all ten tasks, the declared episode count, complete
step budgets, consistent per-episode metrics, and agreement with the saved
summary. It emits `overall.csv` and `per-task.csv` from these inputs, keeping
terminal success, tiered scores, and observed subgoal completion separate.
Multiple demonstration initializations under seed 7 do not represent independent
training/evaluation seeds.

## Grounding and temporal correspondence

The diagnostic entry points accept the same arguments as ordinary evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --variant oracle --split both --mode tracking
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --variant oracle --split both --mode random-assignment
```

Use the same checkpoint, raw data, seed, and episode count for both. The intact
diagnostic control repeats an existing policy configuration; do not count it
as an additional independent policy sample. Diagnostic heads read the existing
slots/SSM state after action computation. Per-episode RNG and action-parity checks
guard the output-only instrumentation.

The randomized intervention uses seed 73017 with separate NumPy generators.
It permutes all 16 complete fused visual/subgoal features before SlotSSM and
inverts the output permutation before action fusion and decoding. A real frame
keeps the same permutation in overlapping windows; initial padding repeats the
frame-zero assignment. All features and current action-token order are retained.
An integrity check verifies permutation invertibility for every episode.

Each diagnostic rollout saves an HDF5 file and JSON sidecar under
`tracking/<task>/<demo>`. They include:

- Current predicted boxes, bit-packed masks, simulator ground truth, matches,
  normalized actions, and decoded boxes for past and future target offsets.
- Per-object coverage and identity transitions; per-task totals are computed
  from the episode records rather than averaging rounded scores.
- For random assignment: routing indices for each query window, routed boxes,
  memory-channel identities, and a permutation-integrity flag.

```bash
python scripts/summarize_evaluations.py \
  --run intact-seen "$EVAL_ROOT/tracking/oracle/seen/results_seen.json" \
  --run intact-unseen "$EVAL_ROOT/tracking/oracle/unseen/results_unseen.json" \
  --run randomized-seen "$EVAL_ROOT/random-assignment/oracle/seen/results_seen.json" \
  --run randomized-unseen "$EVAL_ROOT/random-assignment/oracle/unseen/results_unseen.json" \
  --output-dir "$EVAL_ROOT/summary-grounding"

python scripts/compare_correspondence.py \
  --intact "$EVAL_ROOT/tracking/oracle/seen/results_seen.json" \
  --randomized "$EVAL_ROOT/random-assignment/oracle/seen/results_seen.json" \
  --output "$EVAL_ROOT/comparison-seen.json"
python scripts/compare_correspondence.py \
  --intact "$EVAL_ROOT/tracking/oracle/unseen/results_unseen.json" \
  --randomized "$EVAL_ROOT/random-assignment/oracle/unseen/results_unseen.json" \
  --output "$EVAL_ROOT/comparison-unseen.json"
```

Diagnostic aggregation additionally emits `per-task-grounding.csv`,
`per-object-grounding.csv`, and `temporal-boxes.csv`. The paired comparison
rejects mismatched protocol fields, checkpoints, demonstration keys, budgets,
or missing RNG/permutation checks.

## Metric interpretation

Box detections require objectness ≥0.5 and Hungarian matching at IoU ≥0.5.
Masks match independently at IoU ≥0.3 on 64×64 masks. Matched IoU conditions on
successful matches. These are thresholded precision/recall, not mean average
precision. A low identity-switch rate may coexist with poor detection coverage.
Native slot identities and randomized temporal-memory channels are reported
separately.

Time-aligned box decoding anchors a currently matched slot to a physical object
and compares its prediction with that same object's ground truth at the actual
target frame. Out-of-range or invisible targets are excluded; low-objectness
predictions score zero. This is different from treating current boxes as
proxies for past/future accuracy.

Policies can see different images after their actions diverge. Their rollout
grounding scores therefore do not compare detectors on identical inputs. This
fixed-checkpoint intervention tests the evaluated policy's dependence on temporal
correspondence, with one assignment seed; it does not establish universal
necessity across models. Shared H16/H64 probes and external baselines are outside
this release.
