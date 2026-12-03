import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from config import Config
from train import (
    _apply_overrides,
    _planned_training_steps,
    _prune_checkpoints,
    save_checkpoint,
)


class FakeStateful:
    def state_dict(self):
        return {}


class CheckpointTests(unittest.TestCase):
    def test_max_steps_limits_large_dataset_run(self):
        self.assertEqual(_planned_training_steps(1_000, 3, 100), (3_000, 100))
        self.assertEqual(_planned_training_steps(1_000, 3, 0), (3_000, 3_000))
        self.assertEqual(_planned_training_steps(100, 1, 500), (100, 100))

    def test_device_override_targets_train_config(self):
        config = Config()
        _apply_overrides(config, {"device": "cpu"})
        self.assertEqual(config.train.device, "cpu")
        self.assertEqual(config.generate.device, "directml")

    def test_only_latest_checkpoints_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            for step in (1, 2, 3):
                path = Path(directory) / f"step_{step:06d}_loss_1.0000.pt"
                path.write_bytes(b"checkpoint")
                path.touch()
            _prune_checkpoints(directory, keep_checkpoints=2)
            remaining = sorted(path.name for path in Path(directory).glob("step_*.pt"))
            self.assertEqual(
                remaining,
                [
                    "step_000002_loss_1.0000.pt",
                    "step_000003_loss_1.0000.pt",
                ],
            )

    def test_pruning_preserves_latest_hardlink_target(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for step in (1, 2, 3):
                path = Path(directory) / f"step_{step:06d}_loss_1.0000.pt"
                path.write_bytes(b"checkpoint")
                paths.append(path)
            latest = Path(directory) / "latest.pt"
            os.link(paths[0], latest)

            _prune_checkpoints(
                directory,
                keep_checkpoints=2,
                protected=paths[0],
            )

            remaining = set(Path(directory).glob("step_*.pt"))
            self.assertEqual(remaining, {paths[0], paths[2]})
            self.assertTrue(latest.samefile(paths[0]))

    def test_checkpoint_is_published_only_after_successful_save(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config()
            config.train.output_dir = directory

            def failing_save(_checkpoint, temporary_path):
                Path(temporary_path).write_bytes(b"partial")
                raise OSError("simulated disk failure")

            with mock.patch("train.torch.save", side_effect=failing_save):
                with self.assertRaisesRegex(OSError, "simulated disk failure"):
                    save_checkpoint(
                        FakeStateful(), FakeStateful(), 1, 1.0, config
                    )

            self.assertEqual(list(Path(directory).glob("step_*.pt")), [])
            self.assertEqual(list(Path(directory).glob("step_*.pt.tmp")), [])
            self.assertFalse((Path(directory) / "latest.pt").exists())

    def test_old_checkpoints_are_pruned_before_new_write(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for step in (1, 2, 3):
                path = Path(directory) / f"step_{step:06d}_loss_1.0000.pt"
                path.write_bytes(b"old-checkpoint")
                paths.append(path)
            os.link(paths[-1], Path(directory) / "latest.pt")

            config = Config()
            config.train.output_dir = directory
            config.train.keep_checkpoints = 2

            def successful_save(_checkpoint, temporary_path):
                remaining = list(Path(directory).glob("step_*.pt"))
                self.assertEqual(remaining, [paths[-1]])
                Path(temporary_path).write_bytes(b"new-checkpoint")

            with mock.patch("train.torch.save", side_effect=successful_save):
                saved = save_checkpoint(
                    FakeStateful(), FakeStateful(), 4, 0.5, config
                )

            checkpoints = set(Path(directory).glob("step_*.pt"))
            self.assertEqual(checkpoints, {paths[-1], Path(saved)})
            self.assertTrue((Path(directory) / "latest.pt").samefile(saved))

    def test_save_stops_early_when_free_space_is_insufficient(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "step_000001_loss_1.0000.pt"
            existing.write_bytes(b"known-good-checkpoint")
            os.link(existing, Path(directory) / "latest.pt")

            config = Config()
            config.train.output_dir = directory

            with (
                mock.patch(
                    "train.shutil.disk_usage",
                    return_value=SimpleNamespace(free=0),
                ),
                mock.patch("train.torch.save") as torch_save,
            ):
                with self.assertRaisesRegex(OSError, "Not enough disk space"):
                    save_checkpoint(
                        FakeStateful(), FakeStateful(), 2, 0.5, config
                    )

            torch_save.assert_not_called()
            self.assertTrue(existing.exists())


if __name__ == "__main__":
    unittest.main()
