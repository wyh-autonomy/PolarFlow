import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from polarflow import load_planner, planning_noise
from polarflow.controls import ControlSpace
from polarflow.navtest import read_predictions
from polarflow.predict_navtest import save_predictions


class InferenceTests(unittest.TestCase):
    def test_noise_follows_scene_tokens(self):
        before = torch.random.get_rng_state()
        first, second = planning_noise(["a", "b"])
        self.assertTrue(torch.equal(first, planning_noise("a")[0]))
        self.assertTrue(torch.equal(second, planning_noise(["b", "a"])[0]))
        self.assertFalse(torch.equal(first, second))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_straight_path(self):
        space = ControlSpace()
        controls, speeds = space.project_physical(torch.zeros(1, 40, 2), torch.tensor([4.0]))
        poses = space.integrate(controls, speeds)[:, 4::5]
        self.assertEqual(poses.shape, (1, 8, 3))
        torch.testing.assert_close(poses[0, :, 0], speeds[0, 0] * torch.arange(1, 9) * 0.5)
        self.assertEqual(torch.count_nonzero(poses[..., 1:]).item(), 0)

    def test_checkpoint_identity(self):
        header = {"format": "polarflow-planner-v1", "backbone": "dino", "stage": "rl", "model": {}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "planner.pt"
            torch.save(header, path)
            with self.assertRaisesRegex(ValueError, "Expected stage"):
                load_planner(path, stage="sft")
            with self.assertRaisesRegex(ValueError, "Expected backbone"):
                load_planner(path, backbone="vjepa")
            torch.save(dict(header, extra=True), path)
            with self.assertRaisesRegex(ValueError, "standalone"):
                load_planner(path)

    def test_scene_order_and_coverage(self):
        poses = np.arange(48, dtype=np.float32).reshape(2, 8, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poses.npz"
            with self.assertRaises(ValueError):
                save_predictions(path, ["a", "a"], poses, ["a", "b"])
            save_predictions(path, ["b", "a"], poses, ["a", "b"])
            restored = read_predictions(path, ["b", "a"])
            np.testing.assert_array_equal(restored["a"], poses[1])
            np.testing.assert_array_equal(restored["b"], poses[0])

    def test_invalid_poses(self):
        poses = np.full((1, 8, 3), np.nan, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poses.npz"
            np.savez(path, navtest_poses=poses)
            with self.assertRaisesRegex(ValueError, "finite"):
                read_predictions(path, ["a"])


if __name__ == "__main__":
    unittest.main()
