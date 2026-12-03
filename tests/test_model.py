import unittest

import torch

from config import ModelConfig
from model.model import Transformer


def tiny_config(rope: bool) -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        d_model=16,
        n_heads=2,
        n_layers=2,
        max_seq_len=8,
        ff_mult=2,
        dropout=0.0,
        rope=rope,
    )


class ModelTests(unittest.TestCase):
    def test_weight_tying_survives_parameter_replacement(self):
        model = Transformer(tiny_config(rope=True))
        expected_parameters = model.count_parameters()

        # Moving CPU tensors to meta forces Parameter replacement, reproducing
        # the alias-breaking behavior seen with DirectML without requiring it.
        model.to("meta")

        self.assertIs(model.lm_head.weight, model.wte.weight)
        self.assertEqual(model.count_parameters(), expected_parameters)

    def test_forward_and_backward_with_rope_and_checkpoint(self):
        model = Transformer(tiny_config(rope=True)).train()
        input_ids = torch.randint(0, 32, (2, 8))
        logits = model(input_ids, use_checkpoint=True)
        self.assertEqual(logits.shape, (2, 8, 32))
        logits.mean().backward()
        self.assertIsNotNone(model.wte.weight.grad)

    def test_learned_positions_when_rope_is_disabled(self):
        model = Transformer(tiny_config(rope=False)).eval()
        self.assertIsNotNone(model.wpe)
        logits = model(torch.randint(0, 32, (1, 8)))
        self.assertEqual(logits.shape, (1, 8, 32))

    def test_context_limit_is_enforced(self):
        model = Transformer(tiny_config(rope=True))
        with self.assertRaisesRegex(ValueError, "exceeds max_seq_len"):
            model(torch.randint(0, 32, (1, 9)))


if __name__ == "__main__":
    unittest.main()
