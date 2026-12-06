"""Run the official LIBERO-Mem loop with a trained SlotSSM policy adapter.

The official main function is compiled without changing its rollout/scoring
statements. Its one model-specific constant, the image history length, is
replaced with the trained policy's horizon. Rotation is disabled after action
denormalization for policies that did not train rotation. Additional hooks only
connect the model interface and persist progress/results/videos.
"""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.robot.libero.slotssm_eval_config import apply_policy_manifest, atomic_json, result_summary, verify_upstream_source


PROTOCOL = "official_libero_mem_main_slotssm_v1"


def compile_official_main(source, filename, namespace):
    """Only substitute the model-specific history length; preserve every other AST node."""
    tree = ast.parse(source)
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    substitutions = 0
    for node in ast.walk(main):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "horizon"
                and isinstance(node.value, ast.Constant) and node.value.value == 8):
            node.value = ast.Attribute(value=ast.Name(id="model", ctx=ast.Load()),
                                       attr="evaluation_horizon", ctx=ast.Load())
            substitutions += 1
    if substitutions != 1:
        raise RuntimeError(f"Expected one official model-history assignment, found {substitutions}")
    ast.fix_missing_locations(main)
    compiled = ast.Module(body=[main], type_ignores=[])
    exec(compile(compiled, filename, "exec"), namespace)
    return namespace["main"]


class OfficialPolicyAdapter:
    # Lifecycle: get_model -> begin_task -> begin_episode -> slot/action queries
    # -> save_video_and_result. The external official loop invokes these hooks.
    def __init__(self, args, official, binder_class):
        self.args = args
        self.official = official
        self.binder_class = binder_class
        self.model = self.processor = self.count_embeddings = self.object_loss = None
        self.recorder = self.binder = self.env = self.task = None
        self.demo_key = None
        self.demo_number = 0
        self.last_bound_frame = 0
        self.policy_queries = 0
        self.episodes = {}
        self.started_at = time.time()
        self.task_episode_counts = {}
        self.metadata = {}

    def publish(self, status, **current):
        atomic_json(self.args.output_dir / "live_progress.json", dict(
            protocol=PROTOCOL, status=status, policy_phase=self.args.policy_phase,
            eval_mode=self.args.eval_mode, summary=result_summary(self.episodes),
            elapsed_seconds=time.time() - self.started_at, updated_at_unix=time.time(), **current,
        ))

    def get_model(self, config):
        from prismatic.losses.training_losses import RobotSSMObjectLossWithTrack

        self.model, self.processor, self.count_embeddings = load_policy(self.args, torch.device("cuda:0"))
        if self.args.subgoal_conditioning == "neutral" and float(self.model.object_centric_subgoal_gate) != 0.0:
            raise ValueError("No-subgoal checkpoint must contain a fixed zero subgoal gate")
        self.model.evaluation_horizon = self.args.bwd_steps + self.args.fwd_steps + 1
        self.model.get_action_stats = lambda key: self.model.norm_stats[key]["action"]
        self.object_loss = RobotSSMObjectLossWithTrack(seg_required=False)
        return self.model

    def begin_task(self, task, env, description):
        self.task, self.env = task, env
        self.task_episode_counts[task.name] = 0
        path = self.args.raw_data_dir / f"{task.name}_demo.hdf5"
        with h5py.File(path, "r") as data:
            # Match the official loop's numeric ordering, split, and full budgets.
            keys = sorted(data["data"].keys(), key=self.official.natural_sort_key)
            count = min(self.args.episodes_per_task, len(keys))
            if self.args.eval_mode == "seen":
                self.demo_keys = keys[:count]
            else:
                self.demo_keys = keys[-min(self.args.episodes_per_task, 20):]
            self.demo_budgets = {}
            description = description.strip()
            for key in self.demo_keys:
                actions, _ = self.official.remove_initial_noops(data["data"][key]["actions"][()])
                self.demo_budgets[key] = max(self.official.TASK_LENGTHS[description], len(actions) + 20)

    def begin_episode(self, recorder):
        self.recorder = recorder
        index = self.task_episode_counts[self.task.name]
        self.demo_key = self.demo_keys[index]
        self.task_episode_counts[self.task.name] += 1
        self.demo_number += 1
        self.policy_queries = 0
        self.reset_binding()
        self.publish("running", task=self.task.name, demo=self.demo_key, control_step=0,
                     max_steps=self.demo_budgets[self.demo_key])

    def reset_binding(self):
        if self.args.subgoal_conditioning == "neutral":
            self.binder = None
            self.last_bound_frame = 0
            return
        # The binder holds causal oracle annotations for this episode/subgoal phase.
        self.binder = self.binder_class(
            self.model.evaluation_horizon, self.args.number_of_slots, self.object_loss,
            self.model.object_centric_text_encoder, self.count_embeddings,
        )
        self.last_bound_frame = 0

    def get_current_slots(self, model, batch, task_texts, device_id="cuda"):
        # The official loop owns the input history and observation timing.
        pixels = batch["pixel_values"].to(device=device_id, dtype=torch.bfloat16)
        if pixels.shape[1] != model.evaluation_horizon:
            raise RuntimeError("Official loop did not supply the trained model's horizon")
        outputs = model.get_obj_slots(pixels, task_texts, batch_vision_backbone=True, compute_masks=False)
        frames = len(getattr(self.recorder, "agentview_boxes", []))
        # All variants share the object encoder; only the subgoal states differ.
        if self.args.subgoal_conditioning == "oracle":
            if frames > self.last_bound_frame:
                self.binder.update(self.recorder)
                self.last_bound_frame = frames
            states = self.binder.bind(outputs)
        elif self.args.subgoal_conditioning == "predicted":
            states = model.predict_subgoal_states(outputs["visual_tokens"])
        elif self.args.subgoal_conditioning == "neutral":
            from prismatic.models.history_action_training import neutral_subgoals
            states = neutral_subgoals(outputs["visual_tokens"], self.count_embeddings["0"])
        else:
            raise ValueError("Unsupported subgoal conditioning mode")
        outputs["evaluation_subgoal_states"] = states
        if frames and frames % 25 == 0:
            self.publish("running", task=self.task.name, demo=self.demo_key, control_step=frames,
                         max_steps=self.demo_budgets[self.demo_key])
        return outputs

    def get_normalized_actions(self, model, batch, slot_outputs, device_id):
        # Query the final observed frame and execute the first action in its chunk.
        actions = model(
            object_outputs=slot_outputs, subgoal_states=slot_outputs["evaluation_subgoal_states"],
            llama_input_ids=batch["input_ids"].to(device_id),
            llama_attention_mask=batch["attention_mask"].to(device_id),
            action_start_step=model.evaluation_horizon - 1,
        )
        self.policy_queries += 1
        return actions[:, 0, 0, :]

    def save_video_and_result(self, images, index, success, task_description, log_file=None, saved_dir=None):
        import imageio

        frames = len(images)
        budget = self.demo_budgets[self.demo_key]
        if frames != budget:
            raise RuntimeError(f"Official rollout did not run its full budget: {frames}/{budget}")
        folder = self.args.output_dir / "videos" / self.task.name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.demo_key}-success{int(success)}.mp4"
        with imageio.get_writer(str(path), fps=30) as writer:
            for frame in images:
                writer.append_data(frame)
        satisfied = self.env.get_satisfied_subgoals(task_description)
        total_goals = self.env.get_goal_sequence_len()
        # Match the official script's saved metrics exactly, including its
        # tiered_success=1 branch when final `done` is True.
        row = dict(success=bool(success), tiered_success=1 if success else len(satisfied) / total_goals,
                   observed_sequence_completion=len(satisfied) / total_goals,
                   satisfied_goals=len(satisfied), total_goals=total_goals,
                   control_steps=frames, max_steps=budget, policy_queries=self.policy_queries,
                   termination_reason="official_full_step_budget", video_path=str(path))
        self.episodes.setdefault(self.task.name, {})[self.demo_key] = row
        atomic_json(self.args.output_dir / f"results_{self.args.eval_mode}.json",
                    {**self.metadata, "task_results": self.episodes, "summary": result_summary(self.episodes)})
        self.publish("running", task=self.task.name, demo=self.demo_key, episode_success=bool(success))
        print(f"OFFICIAL_EPISODE_RESULT {self.task.name} {self.demo_key}: success={bool(success)}, steps={frames}/{budget}", flush=True)
        return str(path)


def parse_args(argv=None):
    """Verify source, model artifacts, and paths before importing the GPU stack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy_manifest", type=Path, required=True,
                        help="One of configs/oracle.json, configs/no-subgoal.json, configs/learned-subgoal.json")
    parser.add_argument("--checkpoint_dir", type=Path, required=True,
                        help="Local directory containing this variant's adapter/, slots/, and assets/")
    parser.add_argument("--base_model", type=Path, required=True,
                        help="Local OpenVLA-7B snapshot at the revision pinned in README.md")
    parser.add_argument("--policy_phase", choices=("oracle", "predicted", "neutral"), required=True)
    parser.add_argument("--eval_mode", choices=("seen", "unseen"), required=True)
    parser.add_argument("--episodes_per_task", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--libero_mem_repo", type=Path, required=True)
    parser.add_argument("--raw_data_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.episodes_per_task < 1:
        raise ValueError("episodes_per_task must be positive")
    args.libero_mem_repo = verify_upstream_source(args.libero_mem_repo)
    args.raw_data_dir = args.raw_data_dir.expanduser().resolve()
    if not args.raw_data_dir.is_dir():
        parser.error("--raw_data_dir must point to the downloaded LIBERO-Mem-Raw directory")
    if not args.base_model.expanduser().is_dir():
        parser.error("--base_model must point to the pinned local OpenVLA snapshot")
    apply_policy_manifest(args)
    if args.slot_memory != "window":
        raise ValueError("Official adapter is scoped to the original window SlotSSM checkpoints")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / f"results_{args.eval_mode}.json").exists():
        raise RuntimeError("Official evaluation already has results; use a fresh output directory")
    return args


def main():
    args = parse_args()
    # Import heavy dependencies only after help, argument checks, and file hashes.
    global h5py, np, torch, load_policy, load_upstream_rollout_tools
    import h5py
    import numpy as np
    import torch
    from experiments.robot.libero.slotssm_policy import load_policy, load_upstream_rollout_tools
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    # Upstream asset paths and imports are relative to its scripts directory.
    os.chdir(args.libero_mem_repo / "scripts")
    official, binder_class = load_upstream_rollout_tools(args.libero_mem_repo)
    source_path = args.libero_mem_repo / "scripts/mem_6_run_evaluation_env_pred.py"
    source = source_path.read_text()
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    state = OfficialPolicyAdapter(args, official, binder_class)
    # Persist the protocol before the first rollout; episode outputs reuse it.
    state.metadata = dict(protocol=PROTOCOL, official_source=str(source_path), official_source_sha256=source_sha256,
                          eval_mode=args.eval_mode, policy_phase=args.policy_phase,
                          subgoal_conditioning=args.subgoal_conditioning, horizon_size=args.bwd_steps + args.fwd_steps + 1,
                          bwd_steps=args.bwd_steps, fwd_steps=args.fwd_steps, seed=args.seed,
                          episodes_per_task=args.episodes_per_task, checkpoint_sha256=args.checkpoint_sha256,
                          stage3_checkpoint=str(args.stage3_checkpoint), train_rotation=args.train_rotation,
                          policy_manifest=str(args.policy_manifest) if args.policy_manifest else None,
                          legacy_subgoal_gate=getattr(args, "legacy_subgoal_gate", None),
                          scoring="official_final_done", stopping="official_full_step_budget",
                          model_specific_overrides=["checkpoint_and_model_interface", "trained_history_length", "subgoal_conditioning", "zero_rotation_when_untrained"],
                          output_only_hooks=["videos_and_per_episode_json", "progress_tracking"])
    atomic_json(args.output_dir / "protocol.json", state.metadata)
    original_recorder = official.TrajectoryRecorder
    original_environment = official.get_libero_env
    original_denormalize = official.denormalize_actions

    # Wrap only the model/recording boundaries. The official main keeps ownership
    # of resets, observations, action conversion, stepping, and terminal scoring.
    class Recorder(original_recorder):
        def __init__(self, *values, **kwargs):
            super().__init__(*values, **kwargs)
            state.begin_episode(self)

        def reset_trackstate(self):
            super().reset_trackstate()
            state.reset_binding()

    def environment(*values, **kwargs):
        env, description = original_environment(*values, **kwargs)
        state.begin_task(values[0], env, description)
        return env, description

    def denormalize(model, key, actions):
        result = original_denormalize(model, key, actions)
        if not args.train_rotation:
            result[..., 3:6] = 0
        return result

    official.get_model = state.get_model
    official.get_processor = lambda config: state.processor
    official.TrajectoryRecorder = Recorder
    official.get_libero_env = environment
    official.get_current_slots = state.get_current_slots
    official.get_normalized_actions = state.get_normalized_actions
    official.denormalize_actions = denormalize
    official.save_rollout_video = state.save_video_and_result
    # All simulator steps, seed setup, preprocessing, gripper normalization,
    # tracking, step limits, and terminal scoring remain in the official main.
    official_main = compile_official_main(source, str(source_path), official.__dict__)
    config = official.GenerateConfig(pretrained_checkpoint=str(args.adapter_dir),
                                     custom_param_checkpoint=str(args.stage3_checkpoint),
                                     local_log_dir=str(args.output_dir / "logs"),
                                     saved_dir=str(args.output_dir / "videos"), seed=args.seed)
    official_args = SimpleNamespace(libero_task_suite="libero_mem", libero_raw_data_dir=str(args.raw_data_dir),
                                    libero_result_dir=str(args.output_dir), eval_mode=args.eval_mode,
                                    eval_runs=args.episodes_per_task, debug_mode=False)
    state.publish("loading")
    official_main(official_args, config)
    # Reject a run if its externally loaded evaluator changed while it was running.
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != source_sha256:
        raise RuntimeError("Official evaluator source changed during evaluation")
    state.publish("complete")


if __name__ == "__main__":
    main()
