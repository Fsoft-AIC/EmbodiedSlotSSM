# Agent-assisted replication

This repository provides the implementation for `Fsoft-AIC/EmbodiedSlotSSM`.
Its scope is B25/F6 training, oracle/learned/no-subgoal official evaluation,
per-task grounding, and a matched random temporal-correspondence intervention.
Read `README.md`, `docs/SETUP.md`, and `docs/REPLICATION.md` before running work.
Use `docs/CODE_FLOW.md` to trace training, policy loading, rollout hooks, and
aggregation before changing an entry point.

## Workflow

1. Inspect `git status --short`; preserve the user's changes. Read
   the README setup instructions and the selected policy manifest in `configs/`.
2. Run `python -m unittest discover -s tests -v` and
   `python scripts/check_source_tree.py`. These are CPU checks and require no
   downloaded weights. Report optional tests that skip because dependencies are
   absent; do not describe them as passed GPU validation.
3. Set absolute local paths from `.env.example`. Install the Python 3.10 stack,
   pinned CUDA extensions, and official simulator following `docs/SETUP.md`.
   Run `python scripts/check_environment.py --gpu`. Do not print credentials or
   replace the pinned environment to silence a failure.
4. Download the pinned datasets and HF artifacts when authorized. Use the exact
   HF links and revisions in the README. A private checkpoint requires an
   account that already has access; ask for access through normal authentication
   if needed, never for a token pasted into a tracked file. Do not relabel missing
   weights or substitute an unrelated checkpoint.
5. Inspect the planned run with `python scripts/evaluate.py --variant all
   --split both --dry-run`. The runner prints the six ordinary evaluations.
   For diagnostics use `--variant oracle --mode tracking` or
   `--variant oracle --mode random-assignment`.
6. Within the user's authorized compute scope, run the requested evaluations or
   training stages. A one-episode-per-task smoke run (`--episodes-per-task 1`)
   must have its own output root and must be labeled a smoke run. A complete
   replication uses 20 episodes per task and split across all ten tasks.
7. Summarize newly generated JSON files with `scripts/summarize_evaluations.py`.
   Pair intact and randomized diagnostics with `scripts/compare_correspondence.py`.
   Report completion and protocol checks, rather than asserting that a target
   numerical score has been reached. No expected score table is distributed.
8. Before handing back code, rerun the relevant CPU tests and the source-tree
   audit. State what changed, what actually ran, what skipped, and what remains
   dependent on data, hardware, access, or historical training information.

## Scientific invariants

- Preserve the official simulator source and imported helper hashes. The adapter
  may replace only the official main loop's model-specific history constant;
  do not change task selection, preprocessing, settling, action conversion,
  gripper behavior, full rollout budgets, or terminal scoring to improve scores.
- The model has 16 slots, a causal 32-observation window, and B25/F6 training targets.
  Future target labels are not future input observations. The no-rotation
  override must match the checkpoint's recorded training configuration.
- Pair the correct Stage-2 representation, Stage-3 weights, LoRA adapter,
  tokenizer, processor, action statistics, interaction embeddings, and manifest.
  Never bypass checksum validation. Only the legacy oracle may restore an
  absent gate to 1.0; never override a saved trained gate.
- Preserve demonstration ordering: training demos 1–100, held-out unseen demos
  101–120. Seed 7 covers multiple initializations; it is not 20 independent seeds.
- Full-task success, tiered score, and observed subgoal completion are distinct.
  Earlier subgoal completion does not guarantee terminal success. Never count
  a single successful transition as completion of the whole task.
- Grounding metrics are thresholded precision/recall and matched IoU, not AP.
  Switch rates condition on adjacent matched transitions and must be reported
  with detection coverage. Native slot identity and memory-channel identity
  are different quantities.
- The correspondence intervention uses one fixed oracle checkpoint and
  assignment seed 73017, independent of simulator/model RNG. Preserve complete
  fused features, consistent per-frame permutations across overlapping windows,
  initial padding, inverse routing, and current action-token order. Keep RNG,
  action-parity, and permutation-integrity checks enabled.
- Intact diagnostic controls repeat an existing policy evaluation, not an
  independent new policy sample. Policies' different trajectories do not provide
  a same-image detector comparison. Do not claim universal necessity from one
  policy's intervention.
- Preserve historical limitations: the complete legacy oracle training recipe
  is unrecovered. A supported new training run is not an exact reconstruction
  of the old weights. H16/H64 and baseline replication are outside this release.

## Artifacts and code changes

- Keep generated results, reports, plots, logs, videos, datasets, and checkpoints
  in `$EVAL_ROOT`, `$TRAIN_ROOT`, or another ignored location. Do not commit them.
  Tiny synthetic fixtures created in temporary directories by tests are allowed.
- Retain original source and third-party notices. Avoid renaming `prismatic`
  internals because checkpoint keys and module imports depend on them.
- Make focused changes to packaging and interfaces. Preserve model, loss,
  training, and ablation computations unless explicitly asked to change them.
  Existing AST/hash checks are evidence of parity; do not update their baselines
  just to make a changed computation pass.
- Use fresh run/output directories. Do not overwrite, delete, or mix incomplete
  experiments. If an expensive run fails, inspect logs and repair the cause;
  do not repeatedly relaunch without understanding the failure.
- Respect user-approved resource limits and existing authorization. Never
  invent results or describe an unexecuted command as a completed experiment.
- Push, create a remote repository, upload artifacts, or alter access permissions
  only when the user explicitly requests it.
