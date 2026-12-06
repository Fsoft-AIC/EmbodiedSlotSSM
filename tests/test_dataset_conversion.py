"""Exercise training data conversion and held-out split selection on a tiny fixture."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA_DEPS = all(importlib.util.find_spec(name) is not None
                    for name in ["tensorflow_datasets", "h5py", "numpy"])


@unittest.skipUnless(HAS_DATA_DEPS, "Install the recorded training dependencies to test RLDS conversion")
class DatasetConversionTests(unittest.TestCase):
    def test_training_episode_encodes_and_heldout_episode_is_excluded(self):
        import h5py
        import numpy as np
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        sys.path.insert(0, str(ROOT / "datasets"))
        from LIBERO_Mem.LIBERO_Mem_dataset_builder import _generate_examples, LIBEROMem
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "KITCHEN_TEST_demo.hdf5"
            with h5py.File(path, "w") as handle:
                for number in [1, 101]:
                    group = handle.create_group(f"data/demo_{number}")
                    group.create_dataset("actions", data=np.zeros((1, 7), dtype=np.float32))
                    obs = group.create_group("obs")
                    shapes = {"ee_states": (1, 6), "gripper_states": (1, 2), "joint_states": (1, 7),
                              "agentview_rgb": (1, 256, 256, 3), "eye_in_hand_rgb": (1, 256, 256, 3),
                              "agentview_depth": (1, 256, 256), "eye_in_hand_depth": (1, 256, 256),
                              "agentview_seg": (1, 256, 256), "eye_in_hand_seg": (1, 256, 256)}
                    for name, shape in shapes.items():
                        dtype = np.float32 if name in ["ee_states", "gripper_states", "joint_states"] else np.uint8
                        obs.create_dataset(name, data=np.zeros(shape, dtype=dtype))
            example = dict(exo_boxes=[{}], ego_boxes=[{}], task_nouns=["bowl"], task_description="place bowl")
            (root / "metainfo.json").write_text(json.dumps({"KITCHEN_TEST": {"demo_1": example, "demo_101": example}}))
            rows = list(_generate_examples([str(path)], "train"))
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0][0].endswith("_1"))
            self.assertEqual(rows[0][1]["steps"][0]["observation"]["state"].shape, (8,))
            builder = LIBEROMem(data_dir=str(root / "tfds"))
            builder.info.features.encode_example(rows[0][1])
            with patch.dict(os.environ, {"LIBERO_MEM_HDF5_DIR": str(root)}):
                builder.download_and_prepare()
            self.assertEqual(builder.info.splits["train"].num_examples, 1)


if __name__ == "__main__":
    unittest.main()
