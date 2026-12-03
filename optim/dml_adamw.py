"""AdamW implementation using operations supported natively by DirectML.

PyTorch's stock AdamW updates the first moment with ``aten::lerp``. The
DirectML backend falls back to CPU for that operator. This implementation uses
the mathematically equivalent ``mul_`` + ``add_`` update instead.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import torch
from torch.optim import Optimizer


class DMLAdamW(Optimizer):
    """A minimal decoupled AdamW optimizer without ``lerp`` or foreach ops."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("DMLAdamW does not support sparse gradients")
                if torch.is_complex(parameter):
                    raise RuntimeError("DMLAdamW does not support complex parameters")

                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )

                state["step"] += 1
                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                # Decoupled weight decay.
                parameter.mul_(1.0 - lr * weight_decay)

                # Equivalent to exp_avg.lerp_(gradient, 1 - beta1), without
                # DirectML's aten::lerp CPU fallback.
                exp_avg.mul_(beta1)
                exp_avg.add_(gradient, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2)
                exp_avg_sq.addcmul_(gradient, gradient, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1**step
                bias_correction2_sqrt = math.sqrt(1.0 - beta2**step)
                denominator = exp_avg_sq.sqrt()
                denominator.div_(bias_correction2_sqrt)
                denominator.add_(eps)
                parameter.addcdiv_(
                    exp_avg,
                    denominator,
                    value=-(lr / bias_correction1),
                )

        return loss
