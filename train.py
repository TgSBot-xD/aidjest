"""Скрипт обучения модели с нуля."""

import contextlib
import os
import time

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader


@contextlib.contextmanager
def _dummy_context():
    """No-op context manager for CPU fallback."""
    yield


from config import Config
from data.dataset import load_dataset, load_tokenizer
from model.model import Transformer


def get_lr_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    """Linear warmup + cosine decay."""
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))

    return LambdaLR(optimizer, lr_lambda)


def train_step(
    model, batch, config: Config, optimizer, scaler, max_grad_norm: float = 1.0
):
    """Один шаг обучения. Возвращает loss."""
    batch = torch.as_tensor(batch).contiguous()
    input_ids = batch[:, :-1].contiguous().to(config.train.device)
    targets = batch[:, 1:].contiguous().to(config.train.device)

    # Forward
    prec = config.train.precision
    if prec == "bf16" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    elif prec == "fp16" and torch.cuda.is_fp16_supported():
        amp_dtype = torch.float16
    else:
        amp_dtype = None

    if amp_dtype is not None:
        autocast_ctx = torch.autocast("cuda", dtype=amp_dtype)
    else:
        autocast_ctx = _dummy_context()

    with autocast_ctx:
        logits = model(input_ids, use_checkpoint=True)
        loss = F.cross_entropy(
            logits.reshape(-1, config.model.vocab_size),
            targets.view(-1),
        )

    # Backward
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    return loss.item()


def evaluate(model, val_loader, config: Config):
    """Валидация. Возвращает средний loss."""
    model.eval()
    total_loss = 0.0
    steps = 0

    prec = config.train.precision
    if prec == "bf16" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    elif prec == "fp16" and torch.cuda.is_fp16_supported():
        amp_dtype = torch.float16
    else:
        amp_dtype = None

    if amp_dtype is not None:
        autocast_ctx = torch.autocast("cuda", dtype=amp_dtype)
    else:
        autocast_ctx = _dummy_context()

    with torch.no_grad():
        for batch in val_loader:
            batch = torch.as_tensor(batch).contiguous()
            input_ids = batch[:, :-1].contiguous().to(config.train.device)
            targets = batch[:, 1:].contiguous().to(config.train.device)

            with autocast_ctx:
                logits = model(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, config.model.vocab_size),
                    targets.view(-1),
                )

            total_loss += loss.item()
            steps += 1

    model.train()
    return total_loss / max(steps, 1)


def save_checkpoint(model, optimizer, step, loss, config: Config):
    """Сохранить чекпоинт."""
    os.makedirs(config.train.output_dir, exist_ok=True)
    path = os.path.join(config.train.output_dir, f"step_{step:06d}_loss_{loss:.4f}.pt")

    checkpoint = {
        "step": step,
        "loss": loss,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
    }
    torch.save(checkpoint, path)

    # Keep only latest
    latest = os.path.join(config.train.output_dir, "latest.pt")
    if os.path.exists(latest):
        os.remove(latest)
    os.symlink(os.path.basename(path), latest)

    return path


def main(cfg: Config = None, **kwargs):
    """Основной цикл обучения."""
    if cfg is None:
        cfg = Config()
    # Override config with kwargs
    for k, v in kwargs.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
        elif hasattr(cfg.model, k):
            setattr(cfg.model, k, v)
        elif hasattr(cfg.train, k):
            setattr(cfg.train, k, v)
        elif hasattr(cfg.data, k):
            setattr(cfg.data, k, v)
        elif hasattr(cfg.generate, k):
            setattr(cfg.generate, k, v)
    torch.manual_seed(cfg.train.seed)
    torch.cuda.manual_seed(cfg.train.seed)

    device = cfg.train.device
    # Auto-detect device if CUDA unavailable
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        cfg.train.device = device
        print("  Warning: CUDA not available, using CPU")
    print(f"Device: {device}")
    print(f"Model params: {cfg.n_params_cached:,}")
    print(f"Vocab size: {cfg.model.vocab_size}")
    print(f"Batch size: {cfg.train.batch_size}")
    print(f"Seq len: {cfg.train.seq_len}")
    print(f"Precision: {cfg.train.precision}")

    # Prepare data
    print("\n[1/4] Loading data...")
    tokenizer = load_tokenizer()
    print(f"  Tokenizer vocab: {tokenizer.vocab_size}")

    train_ds, val_ds = load_dataset(cfg.data, cfg.train.seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=device == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device == "cuda",
    )

    # Build model
    print("\n[2/4] Building model...")
    model = Transformer(cfg.model).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_trainable:,}")

    # VRAM check
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_mem / 1024**3
        print(f"  GPU VRAM: {vram:.1f} GB")
    else:
        print("  GPU: not available (CPU mode)")

    # Optimizer
    print("\n[3/4] Setting up optimizer...")
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )

    total_steps = len(train_loader) * cfg.train.epochs
    scheduler = get_lr_scheduler(optimizer, total_steps, cfg.train.warmup_ratio)

    # Mixed precision
    use_amp = torch.cuda.is_available() and cfg.train.precision == "fp16"
    if device == "cpu":
        use_amp = False
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    # Training loop
    print("\n[4/4] Training...")
    print(
        f"  Steps: {len(train_loader)} per epoch × {cfg.train.epochs} epochs = {total_steps} total"
    )
    print(f"  Warmup: {cfg.train.warmup_ratio:.1%}")
    print("-" * 60)

    model.train()
    global_step = 0
    start_time = time.time()

    for epoch in range(cfg.train.epochs):
        epoch_loss = 0.0
        epoch_steps = 0

        for batch_idx, batch in enumerate(train_loader):
            loss = train_step(model, batch, cfg, optimizer, scaler)
            scheduler.step()

            epoch_loss += loss
            epoch_steps += 1
            global_step += 1

            # Logging
            if global_step % cfg.train.logging_steps == 0:
                elapsed = time.time() - start_time
                tokens_per_sec = (
                    cfg.train.batch_size * cfg.train.seq_len * global_step
                ) / elapsed
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"  Step {global_step:6d} | "
                    f"Loss: {loss:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"tok/s: {tokens_per_sec:.0f} | "
                    f"Time: {elapsed / 60:.1f}m"
                )

            # Validation + save
            if global_step % cfg.train.save_steps == 0:
                val_loss = evaluate(model, val_loader, cfg)
                print(f"  ✓ Val loss: {val_loss:.4f}")
                ckpt_path = save_checkpoint(
                    model, optimizer, global_step, val_loss, cfg
                )
                print(f"  ✓ Saved: {ckpt_path}")

        avg_loss = epoch_loss / max(epoch_steps, 1)
        print(
            f"\n  Epoch {epoch + 1}/{cfg.train.epochs} done. Avg loss: {avg_loss:.4f}\n"
        )

    # Final save
    final_loss = evaluate(model, val_loader, cfg)
    save_checkpoint(model, optimizer, global_step, final_loss, cfg)
    print(f"\n✓ Training complete. Final val loss: {final_loss:.4f}")
    print(f"  Checkpoints: {cfg.train.output_dir}/")


if __name__ == "__main__":
    from fire import Fire

    Fire(main)
