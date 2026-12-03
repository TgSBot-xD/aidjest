import unittest

import torch

from optim import DMLAdamW


class DMLAdamWTests(unittest.TestCase):
    def test_matches_torch_adamw_without_foreach(self):
        initial = torch.tensor([1.5, -0.5, 0.25], dtype=torch.float64)
        expected_parameter = torch.nn.Parameter(initial.clone())
        actual_parameter = torch.nn.Parameter(initial.clone())

        kwargs = {
            "lr": 3e-4,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weight_decay": 0.1,
        }
        expected_optimizer = torch.optim.AdamW(
            [expected_parameter], foreach=False, **kwargs
        )
        actual_optimizer = DMLAdamW([actual_parameter], **kwargs)

        for gradient_values in (
            [0.1, -0.2, 0.3],
            [-0.4, 0.2, 0.05],
            [0.01, 0.02, -0.03],
        ):
            gradient = torch.tensor(gradient_values, dtype=torch.float64)
            expected_parameter.grad = gradient.clone()
            actual_parameter.grad = gradient.clone()
            expected_optimizer.step()
            actual_optimizer.step()

        torch.testing.assert_close(
            actual_parameter,
            expected_parameter,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_rejects_sparse_gradients(self):
        parameter = torch.nn.Parameter(torch.ones(3))
        parameter.grad = torch.sparse_coo_tensor(
            indices=torch.tensor([[0, 2]]),
            values=torch.tensor([1.0, 1.0]),
            size=(3,),
        )
        with self.assertRaisesRegex(RuntimeError, "sparse gradients"):
            DMLAdamW([parameter]).step()


if __name__ == "__main__":
    unittest.main()
