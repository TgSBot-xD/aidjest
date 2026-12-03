"""Decoder-only Transformer модель (~114M параметров)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.float()
        normalized = x_float * torch.rsqrt(
            x_float.pow(2).mean(-1, keepdim=True) + self.eps
        )
        return (normalized * self.weight.float()).to(dtype=input_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE)."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even attention head dimension")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Apply RoPE to (batch, heads, seq_len, head_dim)."""
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        cos = freqs.cos().to(dtype=x.dtype)[None, None, :, :]
        sin = freqs.sin().to(dtype=x.dtype)[None, None, :, :]

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos
        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_k = config.d_model // config.n_heads

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.rope = (
            RotaryEmbedding(self.d_k, config.max_seq_len) if config.rope else None
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        if self.rope is not None:
            q = self.rope(q, seq_len)
            k = self.rope(k, seq_len)

        if q.device.type == "privateuseone":
            # torch-directml does not provide PyTorch's fused SDPA kernels. The
            # explicit path uses operators verified on the DirectML backend.
            scores = (q @ k.transpose(-2, -1)) * (self.d_k**-0.5)
            causal_mask = torch.triu(
                torch.ones(
                    seq_len,
                    seq_len,
                    device=x.device,
                    dtype=torch.bool,
                ),
                diagonal=1,
            )
            scores = scores.masked_fill(
                causal_mask[None, None, :, :], float("-inf")
            )
            probabilities = torch.softmax(scores, dim=-1)
            probabilities = self.dropout(probabilities)
            out = probabilities @ v
        else:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=True,
            )
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.o_proj(out)


class FeedForward(nn.Module):
    """GELU feed-forward network."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        d_ff = config.ff_mult * config.d_model
        self.c_fc = nn.Linear(config.d_model, d_ff, bias=False)
        self.c_proj = nn.Linear(d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.gelu(x, approximate="tanh")
        x = self.dropout(x)
        return self.c_proj(x)


class Block(nn.Module):
    """Pre-norm Transformer block."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = Attention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class Transformer(nn.Module):
    """Decoder-only Transformer for causal language modeling."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.wpe = (
            None
            if config.rope
            else nn.Embedding(config.max_seq_len, config.d_model)
        )
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.ln_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.c_proj.weight, mean=0.0, std=residual_std)

        # Tie only after initialization so the shared tensor is not initialized twice.
        self.tie_weights()

    def tie_weights(self) -> None:
        """Share token embedding and output projection parameters."""
        self.lm_head.weight = self.wte.weight

    def _apply(self, fn, recurse: bool = True):
        """Preserve weight tying when a backend replaces Parameter objects.

        DirectML creates new Parameter objects while moving a module to
        ``privateuseone``. Without re-tying, ``wte`` and ``lm_head`` become two
        independent 50,257 x 512 matrices and consume extra VRAM.
        """
        module = super()._apply(fn, recurse=recurse)
        self.tie_weights()
        return module

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(
        self, input_ids: torch.Tensor, use_checkpoint: bool = False
    ) -> torch.Tensor:
        """Return logits shaped (batch, seq_len, vocab_size)."""
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len "
                f"{self.config.max_seq_len}"
            )

        x = self.wte(input_ids)
        if self.wpe is not None:
            positions = torch.arange(seq_len, device=input_ids.device)
            x = x + self.wpe(positions)[None, :, :]

        for block in self.blocks:
            if use_checkpoint and self.training:
                if x.device.type == "privateuseone" and self.config.dropout > 0:
                    raise RuntimeError(
                        "DirectML activation checkpointing requires dropout=0 "
                        "because its RNG state cannot be restored by PyTorch"
                    )
                x = checkpoint(
                    block,
                    x,
                    use_reentrant=False,
                    preserve_rng_state=x.device.type != "privateuseone",
                )
            else:
                x = block(x)

        return self.lm_head(self.ln_f(x))

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @classmethod
    def from_config(cls, config: ModelConfig) -> "Transformer":
        return cls(config)
