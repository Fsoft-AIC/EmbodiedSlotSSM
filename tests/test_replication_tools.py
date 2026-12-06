"""CPU tests use synthetic episodes only; no recorded evaluation files are bundled."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_correspondence import compare
from scripts.evaluate import commands
from scripts.summarize_evaluations import aggregate, grounding_rows


def fixture():
    row = dict(success=False, tiered_success=1.0, observed_sequence_completion=1.0,
               control_steps=3, max_steps=3, termination_reason="official_full_step_budget")
    tasks = {f"synthetic_task_{task}": {"demo_1": dict(row), "demo_2": dict(row, success=True)}
             for task in range(10)}
    return dict(protocol="official_libero_mem_main_slotssm_v1", seed=7, policy_phase="oracle",
                subgoal_conditioning="oracle", horizon_size=32, bwd_steps=25, fwd_steps=6,
                checkpoint_sha256={"synthetic_checkpoint": "fixture"}, train_rotation=False,
                scoring="official_final_done", stopping="official_full_step_budget",
                eval_mode="seen", episodes_per_task=2, legacy_subgoal_gate=1.0,
                official_source_sha256="synthetic_source", task_results=tasks,
                summary=dict(episodes=20, successes=10, success_rate=0.5))


def diagnostic(gt=2):
    return dict(frames=3, gt_objects=gt, predictions=1, true_positives=1,
                matched_box_iou_sum=0.8, mask_true_positives=1, mask_gt_objects=gt,
                matched_mask_iou_sum=0.6, tracking_id_switches=0, tracking_transitions=1,
                rng_state_preserved=True,
                per_object={"synthetic_object": dict(visible_frames=gt, matched_frames=1,
                            box_iou_sum=0.8, tracking_id_switches=0, tracking_transitions=1)},
                temporal_box_metrics=[dict(offset=1, eligible_anchor_object_pairs=1, anchor_identity_iou=0.7)])


class ReplicationToolsTests(unittest.TestCase):
    def test_partial_progress_does_not_replace_terminal_scoring(self):
        summary, tasks = aggregate(fixture())
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["mean_sequence_completion"], 1.0)
        self.assertEqual(len(tasks), 10)

    def test_incomplete_tasks_steps_and_summary_are_rejected(self):
        mutations = [lambda d: d["task_results"].pop("synthetic_task_0"),
                     lambda d: d["task_results"]["synthetic_task_0"].pop("demo_1"),
                     lambda d: d["task_results"]["synthetic_task_0"]["demo_1"].update(control_steps=2),
                     lambda d: d["summary"].update(successes=19),
                     lambda d: d["task_results"]["synthetic_task_0"]["demo_1"].update(success="False")]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                document = fixture(); mutate(document)
                with self.assertRaises(ValueError):
                    aggregate(document)

    def test_grounding_uses_micro_counts_and_separates_channel_switches(self):
        document = fixture()
        for episodes in document["task_results"].values():
            for i, row in enumerate(episodes.values()):
                row["tracking_diagnostics"] = diagnostic(gt=10 if i == 0 else 1)
                row["tracking_diagnostics"]["random_slot_assignment"] = dict(tracking_id_switches=1, tracking_transitions=1)
        tasks, objects, temporal = grounding_rows("synthetic", document)
        self.assertAlmostEqual(tasks[0]["box_recall"], 2 / 11)
        self.assertEqual(tasks[0]["native_switch_rate"], 0)
        self.assertEqual(tasks[0]["temporal_channel_switch_rate"], 1)
        self.assertAlmostEqual(temporal[0]["anchor_identity_iou"], 0.7)
        self.assertEqual(len(objects), 10)

    def test_matched_protocol_and_integrity_checks(self):
        intact = fixture()
        for episodes in intact["task_results"].values():
            for row in episodes.values():
                row["tracking_diagnostics"] = diagnostic()
        randomized = copy.deepcopy(intact)
        randomized["ablation"] = dict(name="random_per_frame_temporal_slot_assignment", seed=73017)
        for episodes in randomized["task_results"].values():
            for row in episodes.values():
                row["tracking_diagnostics"]["random_slot_assignment"] = dict(feature_permutation_integrity_passed=True)
        self.assertEqual(compare(intact, randomized)["paired_episodes"], 20)
        randomized["seed"] = 8
        with self.assertRaisesRegex(ValueError, "seed"):
            compare(intact, randomized)
        randomized["seed"] = 7
        randomized["task_results"]["synthetic_task_0"]["demo_1"]["tracking_diagnostics"]["random_slot_assignment"]["feature_permutation_integrity_passed"] = False
        with self.assertRaisesRegex(ValueError, "integrity"):
            compare(intact, randomized)

    def test_six_run_plan_and_variant_directory_mapping(self):
        args = SimpleNamespace(variant="all", split="both", mode="standard", episodes_per_task=20,
                               seed=7, policy_root="/tmp/fixture policies", base_model="/tmp/foundation",
                               libero_mem_repo="/tmp/simulator", raw_data_dir="/tmp/data", output_root="/tmp/out")
        jobs = commands(args)
        self.assertEqual(len(jobs), 6)
        self.assertEqual(jobs[2][jobs[2].index("--policy_phase") + 1], "predicted")
        for index, variant in enumerate(("oracle", "learned-subgoal", "no-subgoal")):
            for job in jobs[index * 2:index * 2 + 2]:
                self.assertEqual(job[job.index("--checkpoint_dir") + 1],
                                 "/tmp/fixture policies/" + variant)
        args.mode = "random-assignment"
        with self.assertRaisesRegex(ValueError, "oracle"):
            commands(args)

    def test_all_replication_cli_help_without_gpu_dependencies(self):
        files = ["scripts/evaluate.py", "scripts/check_environment.py", "scripts/create_policy_manifest.py",
                 "scripts/summarize_evaluations.py", "scripts/compare_correspondence.py",
                 "experiments/robot/libero/eval_slotssm_official_tracking.py",
                 "experiments/robot/libero/eval_slotssm_official_random_assignment.py"]
        for filename in files:
            with self.subTest(filename=filename):
                result = subprocess.run([sys.executable, "-S", str(ROOT / filename), "--help"],
                                        capture_output=True, text=True, cwd="/tmp")
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_launcher_dry_run_and_full_output_preflight(self):
        with tempfile.TemporaryDirectory(prefix="evaluation plan ") as directory:
            root = Path(directory)
            output = root / "outputs"
            command = [sys.executable, "-S", str(ROOT / "scripts/evaluate.py"),
                       "--variant", "all", "--policy-root", str(root / "models"),
                       "--base-model", str(root / "foundation"),
                       "--libero-mem-repo", str(root / "simulator"),
                       "--raw-data-dir", str(root / "data"), "--output-root", str(output)]
            planned = subprocess.run(command + ["--dry-run"], capture_output=True, text=True,
                                     check=True, cwd=directory)
            jobs = [shlex.split(line) for line in planned.stdout.splitlines()]
            self.assertEqual(len(jobs), 6)
            self.assertEqual([job[job.index("--eval_mode") + 1] for job in jobs],
                             ["seen", "unseen"] * 3)
            self.assertFalse(output.exists())

            # A conflict in the last job must stop the entire plan before the
            # first evaluator imports GPU dependencies or writes any outputs.
            last_output = Path(jobs[-1][-1])
            last_output.mkdir(parents=True)
            marker = last_output / "existing.txt"
            marker.write_text("keep this run")
            blocked = subprocess.run(command, capture_output=True, text=True, cwd=directory)
            self.assertEqual(blocked.returncode, 2, blocked.stderr)
            self.assertIn("Output directory is not empty", blocked.stderr)
            self.assertEqual(blocked.stdout, "")
            self.assertFalse((output / "standard/oracle").exists())
            self.assertEqual(marker.read_text(), "keep this run")

    def test_frozen_diagnostic_computation_matches_archive(self):
        expected_hashes = {'experiments/robot/libero/eval_slotssm_official_tracking.py': {'TrackingAdapter': 'b1a69e6e2613a16dbcd32dfc1d358dac079dc198506c88c3c0a2c48d436d33ab'},
         'experiments/robot/libero/eval_slotssm_official_random_assignment.py': {'reorder_slots': '748407f237f06e3c1bac6aba5e541eb055339483ff68d28538b8d55105e32ba0',
                                                                                 'RandomAssignmentAdapter': 'bf021eccbd5fbc0b0413e181e6d8fe075ce47c73c26577dd6207033f61abe9c6'},
         'experiments/robot/libero/grounding_metrics.py': {'corners': '2abfb6413044c3ed3c8b8ef554f1b9e8fc9b0d1a80663dabb0f71f5939700aa8',
                                                           'box_iou': '9414fde32df469ed3eecb38f0b9197e2cfdb63d6f1d1d9ad316d97f85ca02269',
                                                           'matched_pairs': '653e40cc7219c8d50fb64605f0a9f4099c7d3634747cd38f7dec0a1f6de1aa9a',
                                                           'measure': '84f296357dbf3a403f6a41a8e0ab6c92f5094a23a852934a5768c1ded20c5368',
                                                           'summarize': '22284c6ae4d0e1c3a41223aec1a73ee8583707f83d2363df8d902a673aae051c'}}
        for filename, nodes in expected_hashes.items():
            tree = ast.parse((ROOT / filename).read_text())
            actual = {n.name: hashlib.sha256(ast.dump(n).replace(", type_params=[]", "").encode()).hexdigest()
                      for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
            for name, expected in nodes.items():
                self.assertEqual(actual[name], expected, (filename, name))

    def test_aggregation_cli_writes_only_to_new_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "synthetic.json"; source.write_text(json.dumps(fixture()))
            command = [sys.executable, str(ROOT / "scripts/summarize_evaluations.py"),
                       "--run", "synthetic", str(source), "--output-dir", str(root / "summary")]
            subprocess.run(command, check=True, capture_output=True)
            self.assertTrue((root / "summary/per-task.csv").is_file())
            repeated = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)


HAS_METRICS = all(importlib.util.find_spec(name) is not None for name in ["numpy", "scipy"])


@unittest.skipUnless(HAS_METRICS, "Install NumPy/SciPy to execute grounding metrics")
class GroundingMetricTests(unittest.TestCase):
    def test_identity_change_and_a_missing_object_are_distinct(self):
        import numpy as np
        from experiments.robot.libero.grounding_metrics import measure, summarize
        boxes = np.array([[0.5, 0.5, 0.5, 0.5, 1.0], [0.1, 0.1, 0.1, 0.1, 0.0]])
        masks = np.zeros((2, 64, 64)); masks[0, 16:48, 16:48] = 1
        segmentation = np.zeros((64, 64)); segmentation[16:48, 16:48] = 10
        annotation = {"object": [10, [0.25, 0.25, 0.5, 0.5]]}
        counts, assignments = measure(boxes, masks, annotation, segmentation, {"object": dict(slot=1)})
        self.assertEqual(assignments["object"]["slot"], 0)
        self.assertEqual(summarize(counts)["tracking_switch_rate"], 1.0)
        boxes[:, 4] = 0
        missed, _ = measure(boxes, masks, annotation, segmentation, assignments)
        self.assertEqual(missed["false_negatives"], 1)
        self.assertEqual(missed["tracking_transitions"], 0)
        self.assertIsNone(summarize(missed)["tracking_switch_rate"])

    def test_empty_predictions_and_ground_truth(self):
        import numpy as np
        from experiments.robot.libero.grounding_metrics import measure, summarize
        counts, assignment = measure(np.zeros((2, 5)), np.zeros((2, 64, 64)), {}, np.zeros((64, 64)), {})
        self.assertEqual(assignment, {})
        self.assertEqual(summarize(counts)["recall"], 0)


HAS_ROUTING = all(importlib.util.find_spec(name) is not None for name in ["numpy", "torch"])


@unittest.skipUnless(HAS_ROUTING, "Install PyTorch/NumPy to execute tensor-routing checks")
class RoutingTests(unittest.TestCase):
    def test_inverse_routing_padding_overlap_and_rng_parity(self):
        import numpy as np
        import torch
        source = ROOT / "experiments/robot/libero/eval_slotssm_official_random_assignment.py"
        tree = ast.parse(source.read_text())
        reorder = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "reorder_slots")
        adapter = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RandomAssignmentAdapter"))
        adapter.name = "RoutingHarness"; adapter.bases = []
        adapter.body = [n for n in adapter.body if isinstance(n, ast.FunctionDef) and n.name in {"route_inputs", "restore_outputs"}]
        namespace = dict(torch=torch, np=np, hashlib=hashlib, json=json)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[reorder, adapter], type_ignores=[])), str(source), "exec"), namespace)
        instance = namespace["RoutingHarness"]()
        instance.model = SimpleNamespace(evaluation_horizon=32)
        instance.recorder = SimpleNamespace(agentview_boxes=[{}])
        instance.task = SimpleNamespace(name="synthetic_task")
        instance.demo_key = "demo_1"; instance.permutation_cache = {}
        instance.randomization_seed = 73017; instance.routing_checked = False
        values = torch.arange(32 * 16 * 2).reshape(1, 32, 16, 2)
        rng = torch.random.get_rng_state().clone()
        routed = instance.route_inputs(None, (values,))[0]
        restored = instance.restore_outputs(None, None, (routed, [], [routed]))
        self.assertTrue(torch.equal(restored[0], values))
        self.assertTrue(torch.equal(restored[2][0], values))
        self.assertTrue(torch.equal(instance.routing_indices[:, :1].expand_as(instance.routing_indices), instance.routing_indices))
        instance.recorder.agentview_boxes = [{}] * 32
        instance.route_inputs(None, (values,)); previous = instance.routing_indices.clone()
        instance.recorder.agentview_boxes.append({})
        instance.route_inputs(None, (values,))
        self.assertTrue(torch.equal(previous[:, 1:], instance.routing_indices[:, :-1]))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(instance.routing_checked)


if __name__ == "__main__":
    unittest.main()
