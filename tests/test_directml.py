import unittest
import warnings

import torch
import torch.nn.functional as F

from config import ModelConfig
from model.model import Transformer
from optim import DMLAdamW

try:
    import torch_directml
except ImportError:
    torch_directml = None


@unittest.skipIf(torch_directml is None, "torch-directml is not installed")
class DirectMLIntegrationTests(unittest.TestCase):
    def test_forward_backward_checkpoint_and_optimizer_without_cpu_fallback(self):
        device = torch_directml.device()
        model = Transformer(
            ModelConfig(
                vocab_size=32,
                d_model=16,
                n_heads=2,
                n_layers=2,
                max_seq_len=8,
                ff_mult=2,
                dropout=0.0,
                rope=True,
            )
        )
        expected_parameter_count = model.count_parameters()
        model.to(device)
        optimizer = DMLAdamW(
            model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1
        )
        input_ids = torch.randint(0, 32, (1, 8)).to(device)
        targets = torch.randint(0, 32, (1, 8)).to(device)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            logits = model(input_ids, use_checkpoint=True)
            loss = F.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0, foreach=False
            )
            optimizer.step()
            model.eval()
            with torch.no_grad():
                eval_logits = model(input_ids)

        fallback_warnings = [
            str(warning.message)
            for warning in caught
            if "fall back to run on the CPU" in str(warning.message)
        ]
        self.assertEqual(fallback_warnings, [])
        self.assertEqual(logits.device.type, "privateuseone")
        self.assertEqual(eval_logits.device.type, "privateuseone")
        self.assertIs(model.lm_head.weight, model.wte.weight)
        self.assertEqual(model.count_parameters(), expected_parameter_count)


if __name__ == "__main__":
    unittest.main()
