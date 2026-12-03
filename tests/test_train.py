import tempfile
import unittest
from pathlib import Path

from train import _prune_checkpoints


class CheckpointTests(unittest.TestCase):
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
