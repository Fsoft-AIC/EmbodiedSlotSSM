# Third-party source and notices

This adaptation retains the implementation from
[the upstream implementation](https://github.com/libero-mem/naive-e-slotssm),
with source revisions documented in [replication instructions](docs/REPLICATION.md). Original module
docstrings, references, and available copyright/license notices are retained.

- `experiments/robot/libero/eval_libero_mem_reference.py` is the
  frozen LIBERO-Mem evaluator reference. Its accompanying MIT notice is retained
  as `experiments/robot/libero/LICENSE.libero-mem`.
- `prismatic/` derives from the OpenVLA/Prismatic implementation as adapted by
  the source repository. `dlimp_openvla/` is the accompanying RLDS pipeline.
  Upstream projects: [OpenVLA](https://github.com/openvla/openvla),
  [Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms), and
  [DLIMP](https://github.com/kvablack/dlimp).
- Mamba, FlashAttention, causal-conv1d, and CLIP are installed as external
  dependencies. Their upstream licenses and model/data terms continue to apply.
- Model weights and datasets are downloaded separately; this repository does
  not bundle or relicense them.

The source snapshot has no top-level repository license. This local adaptation
does not invent a license grant for inherited code. A top-level license for the
intended public repository remains to be selected by the repository owners;
existing third-party notices must be preserved.
