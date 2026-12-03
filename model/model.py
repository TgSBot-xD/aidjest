"""Decoder-only Transformer модель (~100M параметров)."""

import math
import torch
import torch.nn as nn

from config import ModelConfig


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (GPT-3 style)."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE)."""

    def __init__(self, d_model: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inv_freq
        inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor, seq_len: int):
        """
        x: (batch, seq_len, d_model)
        Returns rotary embeddings applied to x.
        """
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, d_model//2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, d_model)

        # Apply rotary embedding
        cos = emb.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, d_model)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        x_rotated = torch.cat([-x_odd, x_even], dim=-1)

        return x * cos + x_rotated * sin


class Attention(nn.Module):
    """Multi-head self-attention with RoPE."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_k = config.d_model // config.n_heads

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self.rope = RotaryEmbedding(self.d_k, config.max_seq_len)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, use_checkpoint: bool = False):
        B, T, D = x.shape

        # Project Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape for multi-head: (B, T, nh, d_k) -> (B, nh, T, d_k)
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # Apply RoPE
        q = self.rope(q, T)
        k = self.rope(k, T)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.d_k)
        scores = (q @ k.transpose(-2, -1)) * scale
        # Causal mask
        causal = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        out = self.o_proj(out)
        return out


class FeedForward(nn.Module):
    """GELU activation FFN."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        d_ff = config.ff_mult * config.d_model
        self.c_fc = nn.Linear(config.d_model, d_ff, bias=False)
        self.c_proj = nn.Linear(d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = torch.nn.functional.gelu(x, approximate="tanh")
        x = self.dropout(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    """Transformer block: attention + FFN with residual + RMSNorm."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = Attention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), use_checkpoint)
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class Transformer(nn.Module):
    """Decoder-only Transformer for text-to-text."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token & position embeddings
        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        # No positional embedding if using RoPE

        # Transformer blocks
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])

        # Final norm + head
        self.ln_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie weights
        self.wte.weight = self.lm_head.weight

        # Init weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm) or isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor:
        """
        input_ids: (batch, seq_len) — token IDs
        Returns: (batch, seq_len, vocab_size) — logits
        """
        B, T = input_ids.shape

        # Token embeddings
        x = self.wte(input_ids)  # (B, T, d_model)

        # Transformer blocks
        for block in self.blocks:
            x = block(x, use_checkpoint=use_checkpoint)

        # Final norm + logits
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_config(cls, config: ModelConfig) -> "Transformer":
        return cls(config)
