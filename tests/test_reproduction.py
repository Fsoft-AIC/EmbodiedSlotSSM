"""CPU checks for artifact selection, unchanged official scoring, and training source."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.robot.libero.slotssm_eval_config import apply_policy_manifest, verify_upstream_source
from experiments.robot.libero.eval_slotssm_official import compile_official_main


def frozen_ast_sha(node):
    # Python 3.12 adds empty PEP 695 fields; retain the original Python 3.10
    # fingerprint rather than changing the inherited computation baseline.
    return hashlib.sha256(ast.dump(node).replace(", type_params=[]", "").encode()).hexdigest()


class ReproductionTests(unittest.TestCase):
    def test_official_main_preserves_every_node_except_history_length(self):
        source = (ROOT / "experiments/robot/libero/eval_libero_mem_reference.py").read_text()
        parsed = ast.parse(source)
        original = next(n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        captured = {}
        import builtins
        from unittest.mock import patch
        real_compile = builtins.compile
        def capture(tree, filename, mode, *args, **kwargs):
            if isinstance(tree, ast.Module) and len(tree.body) == 1:
                captured["main"] = tree.body[0]
            return real_compile(tree, filename, mode, *args, **kwargs)
        with patch("builtins.compile", side_effect=capture):
            compile_official_main(source, "official-reference", {"GenerateConfig": object})
        for node in ast.walk(original):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "horizon":
                self.assertEqual(node.value.value, 8)
                node.value = ast.Attribute(value=ast.Name(id="model", ctx=ast.Load()), attr="evaluation_horizon", ctx=ast.Load())
        self.assertEqual(ast.dump(original), ast.dump(captured["main"]))

    def test_policy_loading_functions_match_evaluated_source(self):
        expected_hashes = {'import_module_from_path': '426271c24b01c70b9e033a0bf5707275a71bf3aa44691da215847931cc29d453',
         'load_policy': 'c59e16f6a2d3b0c6aec283700af3c42ed6df0c71928164f5d56de2aff6e7048f'}
        source = (ROOT / "experiments/robot/libero/slotssm_policy.py").read_text()
        functions = {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
        for name, expected in expected_hashes.items():
            self.assertEqual(hashlib.sha256(functions[name].encode()).hexdigest(), expected)

    def test_training_functions_match_source_before_cleanup(self):
        expected_hashes = {'training/train_slots.py': '69773787c60336be6ac2a84d7056548613ac340fef8ca93eb64e4f08f4de414f',
         'training/train_dynamics.py': 'afa0f3d6f5a01e9494346d6bcf18512a951360900001402949780ade209518c9',
         'training/train_actions.py': '667d955e57ac73962c2cca8174e68bcffea7a30f99415b5a64164e9a46557f00'}
        for name, expected in expected_hashes.items():
            tree = ast.parse((ROOT / name).read_text())
            if isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
                tree.body.pop(0)
            self.assertEqual(frozen_ast_sha(tree), expected, name)

    def test_policy_adapter_preserves_evaluated_computation(self):
        expected_hash = 'e467e57bd5e9b6371c2e415f5e0d31a56407f27394d95c5c401cd3690121d088'
        tree = ast.parse((ROOT / "experiments/robot/libero/eval_slotssm_official.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OfficialPolicyAdapter")
        self.assertEqual(frozen_ast_sha(node), expected_hash)

    def test_model_files_match_recorded_hashes(self):
        expected_hashes = {'experiments/robot/libero/slotssm_state_binder.py': '13e44d2001aad2e30a25c318a9f004ee94da59e977ca665edeb3d5e2ff9df795',
         'prismatic/extern/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
         'prismatic/extern/hf/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
         'prismatic/extern/hf/configuration_prismatic.py': '21082377819de4abf1791b6afb45143833f1ca595aadab4ec9df45d7e41197df',
         'prismatic/extern/hf/modeling_prismatic.py': 'a629e759678900f3b9cf64eb9282c829b14dea40b2bac5ffa785814ac9bd9a09',
         'prismatic/extern/hf/processing_prismatic.py': '2474a5c3fdd4ff15234924636dc0ead6419c89f49699193be47dbb87510a5425',
         'prismatic/losses/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
         'prismatic/losses/training_losses.py': 'e3c2c061cd60aa5bc36bc13927805b4bb0a9ed94c9eaa494a3913118abe9cc75',
         'prismatic/models/action_heads.py': '1532be63fe531fa1991d9ea6079d295674a49ef98ceb42b0317863a02c9ec741',
         'prismatic/models/addons/__init__.py': '4505d695d6ac42a721cb07d28a1f3c154d3ac811d06109fc8e09f09c03c5dae5',
         'prismatic/models/addons/attention.py': '14598d77995c622c0761e8a55769bf541996f6804539f76de7895add860eee5e',
         'prismatic/models/addons/multimodal_transformer.py': '60a4818e7eae6472b0ff84055dbff2b6ba5a385d8ab6fcbf7316d3a10402030c',
         'prismatic/models/addons/relational_module.py': '35e5036e834fca16d0e5e76aab1fa3e8aa1707c9437c51a4c838ae1454dc8756',
         'prismatic/models/addons/slot_attention.py': '8c7f742072cf1c0e2b75fe41355ffbac635fcf9291497d82c6906e70d74cf7b7',
         'prismatic/models/addons/vision_transformer.py': 'e92675db33d1c417b9583f8fbe803ed497fedcc38b75f22e73f837b71f8192ed',
         'prismatic/models/history_action_training.py': 'ccc178727f9d477239819d555557dfa17ce07580023ca30e8b47163a460dedf9',
         'prismatic/models/history_correspondence.py': 'd5e24c2d11ceed11afaa880c1fd3c0705bc3da81bcffea5d6f12fcecec6e5b35',
         'prismatic/models/named_object_memory.py': 'd76939d8767ebbe052d8fba0aaa23feae4cb46ab181850e88b2ea1e6beae1c2b',
         'prismatic/models/object_association.py': 'd92b4383fb50ef6bfdc91853e2ead15bb179f8da9bc91a578431b985370154cf',
         'prismatic/models/slotssm_recurrent.py': '368301edf57c2bb2e71ad1cc558be92268e2659c222fe046ad722444bdc995a5'}
        for name, expected in expected_hashes.items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected, name)

    def test_relative_policy_paths_and_corrupt_checkpoint_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "weights"
            manifest = json.loads((ROOT / "configs/no-subgoal.json").read_text())
            for entry in manifest["files"]:
                path = checkpoint / entry["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(entry["path"].encode())
                entry.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            config = root / "policy.json"
            config.write_text(json.dumps(manifest))
            args = SimpleNamespace(policy_manifest=config, checkpoint_dir=checkpoint, base_model=root / "foundation", policy_phase="neutral")
            resolved = apply_policy_manifest(args)
            self.assertEqual(resolved.adapter_dir, checkpoint / "adapter")
            self.assertEqual(resolved.subgoal_conditioning, "neutral")
            new_manifest = root / "new-run-policy.json"
            subprocess.run([sys.executable, str(ROOT / "scripts/create_policy_manifest.py"),
                            "--adapter-dir", str(checkpoint / "adapter"),
                            "--stage2-checkpoint", str(resolved.stage2_checkpoint),
                            "--interaction-cache", str(resolved.interaction_cache),
                            "--phase", "neutral", "--output", str(new_manifest)],
                           check=True, capture_output=True, text=True)
            new_args = SimpleNamespace(policy_manifest=new_manifest, checkpoint_dir=checkpoint,
                                       base_model=root / "foundation", policy_phase="neutral")
            self.assertEqual(apply_policy_manifest(new_args).stage3_checkpoint, resolved.stage3_checkpoint)
            resolved.stage3_checkpoint.write_bytes(b"wrong checkpoint")
            with self.assertRaisesRegex(ValueError, "Artifact differs"):
                apply_policy_manifest(args)

    def test_changed_official_source_is_rejected_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Official source differs"):
                verify_upstream_source(Path(directory))

    def test_help_requires_only_python(self):
        result = subprocess.run([sys.executable, "-S", str(ROOT / "experiments/robot/libero/eval_slotssm_official.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--checkpoint_dir", result.stdout)


if __name__ == "__main__":
    unittest.main()
