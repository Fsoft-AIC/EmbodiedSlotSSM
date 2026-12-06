"""Load the evaluated SlotSSM policy and the upstream rollout interface.

Loading order matters: OpenVLA foundation -> merge LoRA -> construct SlotSSM
-> restore Stage-2 representation -> overlay Stage-3 action weights -> load
normalization statistics, processor, and interaction embeddings -> eval mode.
Manifest verification occurs in the driver before this module is imported.
"""

import importlib.util
import json
from pathlib import Path
import sys

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import EmbodiedDecodedSlotSSM, OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor


def import_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_upstream_rollout_tools(libero_mem_root):
    """Connect upstream imports to this model and return its loop and oracle binder."""
    modeling = sys.modules["prismatic.extern.hf.modeling_prismatic"]
    modeling.EmbodiedDecodedSlotNaive = EmbodiedDecodedSlotSSM
    modeling.EmbodiedDecodedSlotSSMv2 = EmbodiedDecodedSlotSSM
    sys.path.insert(0, str(libero_mem_root / "scripts"))
    # Keep the outer PEP 420 namespace so upstream imports of libero.libero work.
    sys.path.insert(0, str(libero_mem_root))
    import mem_6_run_evaluation_env_pred as rollout_tools

    binder_module = import_module_from_path(
        "slotssm_state_binder",
        PROJECT_ROOT / "experiments/robot/libero/slotssm_state_binder.py",
    )
    return rollout_tools, binder_module.OnlineSubgoalStateBinder


# Keep checkpoint overlay order explicit in the loader below: action checkpoints
# may also contain representation tensors, so loading them is an ordered operation.
def load_policy(args, device):
    adapter_dir = args.adapter_dir
    slot_memory = getattr(args, "slot_memory", "window")
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    base_model = AutoModelForVision2Seq.from_pretrained(
        args.base_model,
        attn_implementation=getattr(args, "attention_implementation", "flash_attention_2"),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    ).to(device)
    # Preserve the original 32-frame evaluator's policy computation.
    base_model = PeftModel.from_pretrained(base_model, adapter_dir).merge_and_unload()
    model = EmbodiedDecodedSlotSSM(
        base_model=base_model,
        number_of_slots=args.number_of_slots,
        backward_step=args.bwd_steps,
        forward_step=args.fwd_steps,
    )

    stage2_state = load_file(str(args.stage2_checkpoint), device="cpu")
    if slot_memory == "history_stream":
        from prismatic.models.history_correspondence import HistoryCorrespondence
        if not any(key.startswith("object_centric_correspondence.") for key in stage2_state):
            raise ValueError("History streaming requires a correspondence-trained Stage-2 checkpoint")
        model.object_centric_correspondence = HistoryCorrespondence()
    stage2_result = model.load_state_dict(stage2_state, strict=False)
    if stage2_result.unexpected_keys:
        raise RuntimeError(f"Unexpected Stage-2 tensors: {stage2_result.unexpected_keys[:10]}")

    stage3_state = load_file(str(args.stage3_checkpoint), device="cpu")
    stage3_result = model.load_state_dict(stage3_state, strict=False)
    if getattr(args, "legacy_subgoal_gate", None) is not None:
        if args.subgoal_conditioning != "oracle" or "object_centric_subgoal_gate" in stage3_state:
            raise ValueError("Cannot override a trained subgoal gate")
        # Legacy oracle checkpoints predate gating and fuse subgoal states directly.
        # A unit gate reproduces that original model interface exactly.
        with torch.no_grad():
            model.object_centric_subgoal_gate.fill_(args.legacy_subgoal_gate)
    required_action_groups = (
        "object_centric_action_slot_fusion.",
        "object_centric_action_slot_projector.",
        "object_centric_action_text_projector.",
        "object_centric_action_head.",
    )
    if args.subgoal_conditioning == "predicted":
        required_action_groups += ("object_centric_subgoal_head.",)
    missing_groups = [
        group
        for group in required_action_groups
        if not any(key.startswith(group) for key in stage3_state)
    ]
    if missing_groups or stage3_result.unexpected_keys:
        raise RuntimeError(
            f"Incompatible Stage-3 checkpoint; missing={missing_groups}, "
            f"unexpected={stage3_result.unexpected_keys[:10]}"
        )
    if slot_memory == "history_stream":
        # Preserve the exact frozen feature/memory space used to train this head;
        # older full Stage-3 checkpoints also contain temporal module weights.
        prefixes = ("object_centric_tokenizer.", "object_centric_bbox_head.", "object_centric_mask_head.",
                    "object_centric_pre_ssm_fusion.", "object_centric_ssm.",
                    "object_centric_latent_decoder.", "object_centric_correspondence.")
        model.load_state_dict({key: value for key, value in stage2_state.items() if key.startswith(prefixes)}, strict=False)
        if args.subgoal_conditioning == "oracle" and float(model.object_centric_subgoal_gate.detach()) != 1.0:
            raise ValueError("Oracle history policy requires the original direct fusion (fixed unit subgoal gate)")

    with (adapter_dir / "dataset_statistics.json").open() as stats_file:
        model.norm_stats = json.load(stats_file)
    model = model.to(device).eval()
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(adapter_dir, trust_remote_code=False)
    count_embeddings = torch.load(args.interaction_cache, map_location="cpu")
    for key, value in count_embeddings.items():
        count_embeddings[key] = value.reshape(-1).to(device)

    return model, processor, count_embeddings
