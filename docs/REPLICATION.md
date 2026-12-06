# Replication scope and source provenance

This release contains B25/F6 implementations and instructions for:

- Object-slot learning, temporal pretraining, and action training.
- Oracle, learned-subgoal, and no-subgoal official evaluation.
- Per-task and per-object rollout grounding/tracking, including time-aligned
  decoded past/future boxes.
- A matched intact versus random temporal-assignment ablation using the oracle.
- Aggregation of newly generated outputs and protocol-valid paired comparison.

H16/H64 models, backward-only checkpoints, external baseline adapters, archived
reports, recorded scores, and result figures are outside this release. Generated
results are runtime outputs kept in ignored/external experiment directories.

## Retained computation

The maintained source is the
[upstream implementation](https://github.com/libero-mem/naive-e-slotssm) at
`cbb73b3`; the diagnostic archive is revision `d647b4c`. Model and dataset revision
pins are listed in the README and setup guide. The evaluator verifies its official source/helper hashes
directly, and the tests retain the inherited computation fingerprints.
Training, model, policy-loading, and official-adapter computation is retained.
The official evaluator is pinned to revision `0eee0de` of `libero-mem/libero-mem`.
The reference `experiments/robot/libero/eval_libero_mem_reference.py` sits
alongside the evaluation adapters, supports CPU parity tests, and is not patched
in place. Evaluation loads the pinned external checkout at `$LIBERO_MEM_REPO`.

The archived diagnostic adapters are retained with import/entry-point changes.
Their grounding metric functions are extracted into `grounding_metrics.py` so
that metrics do not import the archived GPU probe or depend on report manifests.
AST checks compare the adapter classes and metric functions with their source
fingerprints. The new launch, environment, aggregation, and comparison tools
operate on local paths and newly generated evaluations.

The new repository uses a fresh Git history. No historical result blobs or
archived report branches are inherited. Repository/package branding is
`EmbodiedSlotSSM` / `embodied-slotssm`; internal `prismatic` names remain stable
for checkpoint and import compatibility. Model links point to the public
`nhatcm/EmbodiedSlotSSM` HF repository and its pinned revision.

## Limits on exact retraining

The source confirms the recorded no-subgoal action trainer against its frozen
training source. The complete recipe and completion step of the legacy oracle
checkpoint were not recovered. The supplied learned checkpoint is recorded at
20k, with historical completion not independently reverified during packaging.
Stage-1 budgets and the supplied oracle training command are supported recipes,
not proof of an exact reconstruction of the published weights.

Use pinned pretrained weights to replicate the recorded evaluation setup.
Create a new manifest with `scripts/create_policy_manifest.py` for a new training
run; it records artifact identity, not training completion or numerical parity.
Do not overwrite the supplied manifests to make a different checkpoint appear
to be a published artifact.

## Validation levels

CPU checks validate source parity, the allowed official-main AST substitution,
policy path resolution, corrupt-artifact rejection, numerical metric behavior,
new-run aggregation, pair consistency, and CLI planning. Dataset conversion and
tensor-routing checks require their optional dependencies and report skips when
those dependencies are absent.

A target-machine preflight checks the installed version pins, local paths,
official-source hashes, and CUDA availability. The evaluator then hashes its
model artifacts before inference. Neither CPU tests nor preflight execute a
rollout. New GPU evaluations, training convergence, exact numerical equivalence
on another software/hardware stack, and HF access are not certified by these
checks.

## README references

The README's paper header, resource badges, setup/task sections, citation, and
acknowledgement follow patterns observed in these Fsoft-AIC repositories:

- [GraspMAS](https://github.com/Fsoft-AIC/GraspMAS/blob/main/README.md)
- [LibMoE](https://github.com/Fsoft-AIC/LibMoE/blob/main/README.md)
- [Grasp-Anything](https://github.com/Fsoft-AIC/Grasp-Anything/blob/main/README.md)
- [RoboticCLIP](https://github.com/Fsoft-AIC/RoboticCLIP/blob/master/README.md)

These are style references, rather than a claimed organization-wide template.
