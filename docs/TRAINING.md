# training

Run all commands from the repository root with `PYTHONPATH` set as above. The
three entry points form one pipeline; the action trainer selects its subgoal mode
explicitly. Effective batch size is `batch_size × grad_accumulation_steps × GPUs`.

### 1. Learn object slots

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes 1 --nproc-per-node 2 \
  training/train_slots.py \
  --vla_path "$OPENVLA" --data_root_dir "$LIBERO_RLDS" --dataset_name libero_mem \
  --run_root_dir "$TRAIN_ROOT/slots/runs" --adapter_tmp_dir "$TRAIN_ROOT/slots/adapters" \
  --output_dir "$TRAIN_ROOT/slots/weights" \
  --batch_size 16 --grad_accumulation_steps 1 --horizon_size 16 \
  --number_of_slots 16 --max_steps 31000 --save_steps 1000 \
  --learning_rate 2e-5 --use_lora False --image_aug True --modality_key 1000
```

This writes `pretrained_slots-wo-filters_s16.safetensors` under the supplied
`output_dir`. `--load_slot_path` optionally initializes the slot components from
an existing compatible checkpoint. The example's budget is a training recipe;
the exact historical Stage-1 completion step for the legacy policy is unknown.

### 2. Pretrain temporal dynamics

```bash
export STAGE1="$TRAIN_ROOT/slots/weights/pretrained_slots-wo-filters_s16.safetensors"
mkdir -p "$TRAIN_ROOT/assets"
cp "$POLICY_ROOT/oracle/assets/cnt_text_embeddings.pt" "$TRAIN_ROOT/assets/cnt_text_embeddings.pt"
export INTERACTION_CACHE="$TRAIN_ROOT/assets/cnt_text_embeddings.pt"

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes 1 --nproc-per-node 2 \
  training/train_dynamics.py \
  --vla_path "$OPENVLA" --data_root_dir "$LIBERO_RLDS" --dataset_name libero_mem \
  --run_root_dir "$TRAIN_ROOT/dynamics/runs" --adapter_tmp_dir "$TRAIN_ROOT/dynamics/adapters" \
  --load_slot_path "$STAGE1" --interaction_cache_path "$INTERACTION_CACHE" \
  --batch_size 16 --grad_accumulation_steps 1 --horizon_size 32 \
  --bwd_steps 25 --fwd_steps 6 --number_of_slots 16 \
  --max_steps 31000 --save_steps 1000 --learning_rate 2e-5 \
  --use_lora False --image_aug True --modality_key 1000 --use_wandb False
```

The custom checkpoint is `object_centric_bwd25_fwd6.safetensors` inside the
generated experiment directory under `adapter_tmp_dir`. The script requires a
real Stage-1 checkpoint; `--load_stage2_path` can continue temporal pretraining.
The decoder sizes must satisfy `horizon_size = bwd_steps + fwd_steps + 1`.

### 3. Train actions with the selected subgoal mode

Set `STAGE2` to the generated temporal checkpoint. To train from the same temporal
initialization as the published models, use
`$POLICY_ROOT/oracle/slots/object_centric_bwd25_fwd6.safetensors` instead.

```bash
export STAGE2=/absolute/path/to/object_centric_bwd25_fwd6.safetensors
export CONDITIONING=predicted
export SUBGOAL_LOSS=1.0

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes 1 --nproc-per-node 2 \
  training/train_actions.py \
  --vla_path "$OPENVLA" --data_root_dir "$LIBERO_RLDS" --dataset_name libero_mem \
  --run_root_dir "$TRAIN_ROOT/$CONDITIONING/runs" \
  --adapter_tmp_dir "$TRAIN_ROOT/$CONDITIONING/adapters" \
  --load_slot_path "$STAGE2" --interaction_cache_path "$INTERACTION_CACHE" \
  --slot_memory window --subgoal_conditioning "$CONDITIONING" \
  --subgoal_state_loss_weight "$SUBGOAL_LOSS" \
  --batch_size 4 --grad_accumulation_steps 8 --learning_rate 2e-5 \
  --horizon_size 32 --bwd_steps 25 --fwd_steps 6 --number_of_slots 16 \
  --max_steps 20000 --save_steps 1000 --keep_checkpoint_steps 15000 \
  --action_loss_start_step 16 --train_rotation False \
  --use_lora True --lora_rank 32 --lora_dropout 0.0 --use_quantization False \
  --image_aug True --modality_key 1000 --shuffle_buffer_size 256 \
  --use_wandb False --resume False
```

| Training variant | `CONDITIONING` | `SUBGOAL_LOSS` |
| --- | --- | ---: |
| Learned subgoal | `predicted` | `1.0` |
| No subgoal | `neutral` | `0.0` |
| Oracle-conditioned training | `oracle` | `0.0` |

The learned-subgoal head is jointly optimized with the action decoder. Neutral
training disables the gate and subgoal supervision. Stage 3 saves its actionable
weights, matching LoRA, processor/tokenizer, action statistics, run configuration,
and progress metadata. Keep these artifacts together when evaluating a new run;
the checked-in evaluation manifests identify the **published** weights and reject
different checkpoint hashes. Create a separate manifest for your completed training
run, using its generated adapter directory:

```bash
export ADAPTER_DIR=/absolute/path/to/training-runs/predicted/adapters/experiment-name
python scripts/create_policy_manifest.py \
  --adapter-dir "$ADAPTER_DIR" --stage2-checkpoint "$STAGE2" \
  --interaction-cache "$INTERACTION_CACHE" --phase predicted \
  --output "$TRAIN_ROOT/predicted/policy.json"
```

Then run the evaluation command above with
`--policy_manifest "$TRAIN_ROOT/predicted/policy.json"`,
`--checkpoint_dir "$ADAPTER_DIR"`, and a fresh output directory. The manifest
records artifact identity; it does not certify training completion. Use the
matching phase when creating manifests for oracle or no-subgoal training.

For the recorded no-subgoal run, this action trainer matches its frozen source.
The published learned checkpoint is recorded as 20k, with completion not independently
reverified. The legacy oracle policy's exact training completion and full recipe
were not recovered; the oracle training option above is a supported recipe, not
a claim to regenerate that legacy checkpoint bit for bit. Use the supplied HF
checkpoints to reproduce the recorded evaluation setup.


The implementation is retained from the source snapshot; numerical equivalence of
new training runs on another software/GPU stack has not been established.
