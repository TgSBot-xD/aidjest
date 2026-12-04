import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from config import GenerateConfig
from generate import _resolve_device, generate


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(max_seq_len=4)
        self.seen_lengths = []

    def forward(self, input_ids):
        self.seen_lengths.append(input_ids.shape[1])
        logits = torch.full((1, input_ids.shape[1], 10), -100.0)
        logits[..., 7] = 100.0
        return logits


class FakeTokenizer:
    bos_id = 0
    eos_id = 9

    def encode(self, _prompt):
        return [1, 2, 3, 4, 5, 6]

    def decode(self, tokens):
        return ",".join(str(token) for token in tokens)


class GenerateTests(unittest.TestCase):
    def test_top_p_maps_sorted_position_back_to_token_id(self):
        model = FakeModel()
        output = generate(
            model,
            FakeTokenizer(),
            "prompt",
            GenerateConfig(max_new_tokens=2, top_p=0.1),
        )
        self.assertEqual(output, "1,2,3,4,5,6,7,7")
        self.assertTrue(all(length <= 4 for length in model.seen_lengths))

    def test_invalid_sampling_parameters_are_rejected(self):
        model = FakeModel()
        with self.assertRaises(ValueError):
            generate(model, FakeTokenizer(), "x", GenerateConfig(temperature=0))

    @patch("generate.torch.cuda.is_available", return_value=True)
    def test_auto_device_prefers_cuda(self, _is_available):
        self.assertEqual(_resolve_device("auto"), torch.device("cuda"))

    @patch("generate._directml_device", return_value=torch.device("cpu"))
    @patch("generate.torch.cuda.is_available", return_value=False)
    def test_auto_device_uses_directml_after_cuda(
        self, _is_available, directml_device
    ):
        self.assertEqual(_resolve_device("auto"), torch.device("cpu"))
        directml_device.assert_called_once_with()

    @patch("generate.torch.cuda.is_available", return_value=False)
    def test_unavailable_cuda_falls_back_to_cpu(self, _is_available):
        self.assertEqual(_resolve_device("cuda"), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
