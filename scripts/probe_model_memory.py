"""Run one real optimizer step to check whether a model batch fits in VRAM."""

import argparse
import pathlib
import sys

_project_root = str(pathlib.Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
from torch.optim import AdamW

from config import Config
from model.model import Transformer
from train import _resolve_amp_dtype, train_step


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe CUDA training memory")
    parser.add_argument("--d_model", type=int, required=True)
    parser.add_argument("--n_heads", type=int, required=True)
    parser.add_argument("--n_layers", type=int, required=True)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--max_reserved_fraction", type=float, default=0.9)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA is unavailable", file=sys.stderr)
        return 2
    if not 0.0 < args.max_reserved_fraction <= 1.0:
        raise ValueError("max_reserved_fraction must satisfy 0 < value <= 1")

    cfg = Config()
    cfg.model.d_model = args.d_model
    cfg.model.n_heads = args.n_heads
    cfg.model.n_layers = args.n_layers
    cfg.model.max_seq_len = args.seq_len
    cfg.train.seq_len = args.seq_len
    cfg.train.batch_size = args.batch_size
    cfg.train.precision = args.precision

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        model = Transformer(cfg.model).to(device)
        optimizer = AdamW(
            model.parameters(),
            lr=2e-4,
            weight_decay=cfg.train.weight_decay,
            betas=(0.9, 0.95),
        )
        amp_dtype = _resolve_amp_dtype(device, cfg.train.precision)
        batch = torch.randint(
            0,
            cfg.model.vocab_size,
            (args.batch_size, args.seq_len + 1),
            dtype=torch.long,
        )
        loss, token_count, step_applied = train_step(
            model,
            batch,
            cfg,
            optimizer,
            scaler=None,
            device=device,
            amp_dtype=amp_dtype,
        )
        if not step_applied:
            raise RuntimeError("optimizer step was not applied")
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        total = torch.cuda.get_device_properties(device).total_memory
        reserved_fraction = peak_reserved / total
        print(
            f"Probe succeeded: params={cfg.n_params:,}, batch={args.batch_size}, "
            f"tokens={token_count:,}, loss={loss:.4f}, "
            f"peak_allocated={peak_allocated / 1024**3:.2f} GiB, "
            f"peak_reserved={peak_reserved / 1024**3:.2f} GiB "
            f"({reserved_fraction:.1%} of VRAM)"
        )
        if reserved_fraction > args.max_reserved_fraction:
            print(
                "Probe fits but leaves too little VRAM headroom; "
                "trying a smaller batch.",
                file=sys.stderr,
            )
            return 3
        return 0
    except torch.OutOfMemoryError as exc:
        print(f"CUDA OOM for batch_size={args.batch_size}: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        message = str(exc)
        print(
            f"CUDA probe failed before a memory result for "
            f"batch_size={args.batch_size}: {message}",
            file=sys.stderr,
        )
        if "operation not supported" in message.lower():
            print(
                "The CUDA driver rejected an allocator operation. "
                "Do not enable expandable_segments on this vGPU.",
                file=sys.stderr,
            )
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
