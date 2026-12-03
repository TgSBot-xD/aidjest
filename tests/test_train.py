import tempfile
import unittest
from pathlib import Path

from config import Config
from train import _apply_overrides
from train import _prune_checkpoints


class CheckpointTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
