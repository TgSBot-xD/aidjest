"""Скрипт обучения модели с нуля."""

import contextlib
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from config import Config
from data.dataset import load_dataset, load_tokenizer
from model.model import Transformer
from optim import DMLAdamW
from runtime import resolve_device


def _apply_overrides(cfg: Config, overrides: dict) -> None:
    # Training-specific names such as device must win over the same name in
    # GenerateConfig when Fire passes flat CLI arguments.
    sections = (cfg.train, cfg.model, cfg.data, cfg.generate)
    for key, value in overrides.items():
        for section in sections:
            if hasattr(section, key):
                setattr(section, key, value)
                break
        else:
            raise ValueError(f"Unknown configuration option: {key}")


def _resolve_amp_dtype(device: torch.device, precision: str):
    precision = precision.lower()
    if precision not in {"bf16", "fp16", "fp32"}:
        raise ValueError("precision must be one of: bf16, fp16, fp32")
    if device.type == "privateuseone" and precision != "fp32":
        raise ValueError("DirectML training currently requires precision=fp32")
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The selected CUDA device does not support BF16")
        return torch.bfloat16
    # CUDA devices supported by the required PyTorch versions can execute FP16.
    return torch.float16


def _autocast_context(device: torch.device, amp_dtype):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def get_lr_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    """Linear warmup followed by cosine decay."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must satisfy 0 <= warmup_ratio < 1")
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


def _planned_training_steps(
    steps_per_epoch: int, epochs: int, max_steps: int
) -> tuple[int, int]:
    """Return available and requested optimizer-step counts."""
    available_steps = steps_per_epoch * epochs
    planned_steps = (
        min(available_steps, max_steps) if max_steps > 0 else available_steps
    )
    return available_steps, planned_steps


def train_step(
    model,
    batch,
    config: Config,
    optimizer,
    scaler,
    device: torch.device,
    amp_dtype,
) -> tuple[float, int, bool]:
    """Выполнить один optimizer step и вернуть loss, tokens, step_applied."""
    batch = torch.as_tensor(batch).contiguous()
    non_blocking = device.type == "cuda"
    input_ids = batch[:, :-1].to(device, non_blocking=non_blocking)
    targets = batch[:, 1:].to(device, non_blocking=non_blocking)

    with _autocast_context(device, amp_dtype):
        logits = model(input_ids, use_checkpoint=True)
        loss = F.cross_entropy(
            logits.reshape(-1, config.model.vocab_size),
            targets.reshape(-1),
        )

    step_applied = True
    if scaler is not None:
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if config.train.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.train.max_grad_norm, foreach=False
            )
        scaler.step(optimizer)
        scaler.update()
        step_applied = scaler.get_scale() >= scale_before
    else:
        loss.backward()
        if config.train.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.train.max_grad_norm, foreach=False
            )
        optimizer.step()

    optimizer.zero_grad(set_to_none=True)
    return loss.item(), targets.numel(), step_applied


def evaluate(
    model,
    val_loader,
    config: Config,
    device: torch.device,
    amp_dtype,
    max_batches: int | None = None,
) -> float:
    """Посчитать средний token loss на полном или ограниченном наборе батчей."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    # DirectML operators may update tensor version counters during forward.
    # no_grad disables autograd without creating inference tensors that reject
    # those updates.
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if max_batches is not None and max_batches > 0 and batch_idx >= max_batches:
                break
            batch = torch.as_tensor(batch).contiguous()
            non_blocking = device.type == "cuda"
            input_ids = batch[:, :-1].to(device, non_blocking=non_blocking)
            targets = batch[:, 1:].to(device, non_blocking=non_blocking)

            with _autocast_context(device, amp_dtype):
                logits = model(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, config.model.vocab_size),
                    targets.reshape(-1),
                )

            token_count = targets.numel()
            total_loss += loss.item() * token_count
            total_tokens += token_count

    if was_training:
        model.train()
    if total_tokens == 0:
        raise ValueError("Validation loader produced no tokens")
    return total_loss / total_tokens


def _checkpoint_files(output_dir: str) -> list[Path]:
    """Return completed checkpoints ordered from oldest to newest."""
    return sorted(
        Path(output_dir).glob("step_*.pt"),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
    )


def _latest_checkpoint_target(
    output_dir: str, checkpoints: list[Path]
) -> Path | None:
    """Find the step file referenced by latest.pt, including hard links."""
    latest = Path(output_dir) / "latest.pt"
    if not latest.exists():
        return None
    for checkpoint in checkpoints:
        try:
            if latest.samefile(checkpoint):
                return checkpoint
        except OSError:
            continue
    return None


def _remove_temporary_checkpoints(output_dir: str) -> None:
    """Remove files left by an interrupted atomic checkpoint write."""
    for temporary in Path(output_dir).glob("step_*.pt.tmp"):
        temporary.unlink(missing_ok=True)


def _prune_checkpoints(
    output_dir: str,
    keep_checkpoints: int,
    protected: Path | None = None,
) -> None:
    if keep_checkpoints < 1:
        raise ValueError("keep_checkpoints must be at least 1")
    checkpoints = _checkpoint_files(output_dir)
    retained: list[Path] = []
    if protected in checkpoints:
        retained.append(protected)
    for checkpoint in reversed(checkpoints):
        if checkpoint not in retained:
            retained.append(checkpoint)
        if len(retained) >= keep_checkpoints:
            break

    retained_set = set(retained)
    for old_checkpoint in checkpoints:
        if old_checkpoint not in retained_set:
            old_checkpoint.unlink()


def _ensure_checkpoint_space(output_dir: str, expected_bytes: int | None) -> None:
    """Fail before serialization when the previous checkpoint cannot fit."""
    if expected_bytes is None:
        return
    safety_margin = max(64 * 1024**2, expected_bytes // 10)
    required_bytes = expected_bytes + safety_margin
    free_bytes = shutil.disk_usage(output_dir).free
    if free_bytes < required_bytes:
        required_gib = required_bytes / 1024**3
        free_gib = free_bytes / 1024**3
        raise OSError(
            f"Not enough disk space for an atomic checkpoint: "
            f"need about {required_gib:.2f} GiB, have {free_gib:.2f} GiB. "
            "Delete old step_*.pt files, but keep latest.pt."
        )


def _prepare_checkpoint_directory(output_dir: str, keep_checkpoints: int) -> None:
    """Clean interrupted writes and enforce retention before training starts."""
    os.makedirs(output_dir, exist_ok=True)
    _remove_temporary_checkpoints(output_dir)
    checkpoints = _checkpoint_files(output_dir)
    protected = _latest_checkpoint_target(output_dir, checkpoints)
    _prune_checkpoints(output_dir, keep_checkpoints, protected=protected)


def save_checkpoint(model, optimizer, step: int, loss: float, config: Config) -> str:
    """Atomically save a checkpoint while retaining the last known-good file."""
    os.makedirs(config.train.output_dir, exist_ok=True)
    _remove_temporary_checkpoints(config.train.output_dir)

    existing = _checkpoint_files(config.train.output_dir)
    previous = _latest_checkpoint_target(config.train.output_dir, existing)
    if previous is None and existing:
        previous = existing[-1]
    expected_bytes = previous.stat().st_size if previous is not None else None

    # Free old checkpoints before writing the new one. Always preserve at least
    # one previous file so a failed save cannot destroy the last recovery point.
    previous_to_keep = max(1, config.train.keep_checkpoints - 1)
    _prune_checkpoints(
        config.train.output_dir,
        previous_to_keep,
        protected=previous,
    )
    _ensure_checkpoint_space(config.train.output_dir, expected_bytes)

    filename = f"step_{step:06d}_loss_{loss:.4f}.pt"
    path = os.path.join(config.train.output_dir, filename)
    temporary_path = f"{path}.tmp"
    checkpoint = {
        "step": step,
        "loss": loss,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
    }
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    except BaseException:
        Path(temporary_path).unlink(missing_ok=True)
        raise

    latest = os.path.join(config.train.output_dir, "latest.pt")
    temporary_latest = f"{latest}.tmp"
    if os.path.lexists(temporary_latest):
        os.remove(temporary_latest)
    try:
        try:
            # A hard link is supported on NTFS without administrator privileges
            # and does not duplicate the large checkpoint payload.
            os.link(path, temporary_latest)
        except OSError:
            # Some filesystems do not support hard links. Copying is slower but
            # keeps latest.pt portable and avoids Windows symlink permissions.
            shutil.copy2(path, temporary_latest)
        os.replace(temporary_latest, latest)
    except BaseException:
        Path(temporary_latest).unlink(missing_ok=True)
        raise

    _prune_checkpoints(config.train.output_dir, config.train.keep_checkpoints)
    return path


def _validate_config(cfg: Config) -> None:
    if cfg.train.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if cfg.train.epochs <= 0:
        raise ValueError("epochs must be positive")
    if cfg.train.max_steps < 0:
        raise ValueError("max_steps cannot be negative")
    if cfg.train.seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if cfg.train.seq_len > cfg.model.max_seq_len:
        raise ValueError("seq_len cannot exceed model.max_seq_len")
    if cfg.train.logging_steps <= 0 or cfg.train.save_steps <= 0:
        raise ValueError("logging_steps and save_steps must be positive")
    if cfg.train.validation_batches < 0:
        raise ValueError("validation_batches cannot be negative")
    if cfg.train.keep_checkpoints < 1:
        raise ValueError("keep_checkpoints must be at least 1")
    if cfg.train.lr <= 0:
        raise ValueError("lr must be positive")
    if not 0.0 <= cfg.model.dropout < 1.0:
        raise ValueError("dropout must satisfy 0 <= dropout < 1")


def main(cfg: Config = None, **kwargs):
    """Основной цикл обучения."""
    if cfg is None:
        cfg = Config()
    _apply_overrides(cfg, kwargs)
    _validate_config(cfg)
    _prepare_checkpoint_directory(
        cfg.train.output_dir,
        cfg.train.keep_checkpoints,
    )

    torch.manual_seed(cfg.train.seed)
    device, backend = resolve_device(cfg.train.device)
    if backend == "directml" and cfg.model.dropout != 0.0:
        raise ValueError(
            "DirectML training with activation checkpointing requires dropout=0"
        )
    if backend == "cuda":
        torch.cuda.manual_seed_all(cfg.train.seed)

    amp_dtype = _resolve_amp_dtype(device, cfg.train.precision)
    print(f"Device: {device} ({backend})")
    print(f"Configured model params: {cfg.n_params:,}")
    print(f"Vocab size: {cfg.model.vocab_size}")
    print(f"Batch size: {cfg.train.batch_size}")
    print(f"Seq len: {cfg.train.seq_len}")
    print(f"Precision: {cfg.train.precision}")

    print("\n[1/4] Loading data...")
    tokenizer = load_tokenizer()
    if tokenizer.vocab_size != cfg.model.vocab_size:
        raise ValueError(
            f"Tokenizer vocab ({tokenizer.vocab_size}) does not match model vocab "
            f"({cfg.model.vocab_size})"
        )
    print(f"  Tokenizer vocab: {tokenizer.vocab_size}")
    train_ds, val_ds = load_dataset(cfg.data, cfg.train.seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=backend == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=backend == "cuda",
    )

    print("\n[2/4] Building model...")
    model = Transformer(cfg.model).to(device)
    n_trainable = model.count_parameters()
    print(f"  Parameters: {n_trainable:,}")
    if n_trainable != cfg.n_params:
        raise RuntimeError(
            f"Parameter count mismatch: config={cfg.n_params}, model={n_trainable}"
        )
    if backend == "cuda":
        vram = torch.cuda.get_device_properties(device).total_memory / 1024**3
        print(f"  GPU VRAM: {vram:.1f} GB")
        torch.cuda.reset_peak_memory_stats(device)
    elif backend == "directml":
        print("  GPU backend: DirectML (VRAM telemetry is unavailable)")
    else:
        print("  GPU: not available (CPU mode)")

    print("\n[3/4] Setting up optimizer...")
    optimizer_class = DMLAdamW if backend == "directml" else AdamW
    optimizer_kwargs = {
        "lr": cfg.train.lr,
        "weight_decay": cfg.train.weight_decay,
        "betas": (0.9, 0.95),
    }
    if optimizer_class is AdamW:
        optimizer_kwargs["foreach"] = False
    optimizer = optimizer_class(model.parameters(), **optimizer_kwargs)
    optimizer.zero_grad(set_to_none=True)
    available_steps, total_steps = _planned_training_steps(
        len(train_loader),
        cfg.train.epochs,
        cfg.train.max_steps,
    )
    scheduler = get_lr_scheduler(optimizer, total_steps, cfg.train.warmup_ratio)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if backend == "cuda" and amp_dtype == torch.float16
        else None
    )

    print("\n[4/4] Training...")
    print(
        f"  Steps available: {len(train_loader)} per epoch × "
        f"{cfg.train.epochs} epochs = {available_steps}"
    )
    print(f"  Steps planned: {total_steps}")
    print(f"  Warmup: {cfg.train.warmup_ratio:.1%}")
    print(f"  Periodic validation batches: {cfg.train.validation_batches or 'all'}")
    print(f"  Checkpoints retained: {cfg.train.keep_checkpoints}")
    print("-" * 60)

    model.train()
    global_step = 0
    processed_tokens = 0
    last_checkpoint_step = -1
    last_checkpoint_loss: float | None = None
    start_time = time.time()

    stop_training = False
    for epoch in range(cfg.train.epochs):
        epoch_loss_sum = 0.0
        epoch_tokens = 0

        for batch in train_loader:
            loss, token_count, step_applied = train_step(
                model,
                batch,
                cfg,
                optimizer,
                scaler,
                device,
                amp_dtype,
            )
            processed_tokens += token_count
            epoch_loss_sum += loss * token_count
            epoch_tokens += token_count

            if not step_applied:
                continue
            scheduler.step()
            global_step += 1

            if global_step % cfg.train.logging_steps == 0:
                elapsed = time.time() - start_time
                lr = optimizer.param_groups[0]["lr"]
                message = (
                    f"  Step {global_step:6d} | Loss: {loss:.4f} | "
                    f"LR: {float(lr):.2e} | tok/s: {processed_tokens / elapsed:.0f} | "
                    f"Time: {elapsed / 60:.1f}m"
                )
                if backend == "cuda":
                    peak = torch.cuda.max_memory_allocated(device) / 1024**3
                    message += f" | VRAM peak: {peak:.2f} GiB"
                print(message)

            if global_step % cfg.train.save_steps == 0:
                val_loss = evaluate(
                    model,
                    val_loader,
                    cfg,
                    device,
                    amp_dtype,
                    max_batches=cfg.train.validation_batches,
                )
                print(f"  ✓ Val loss ({cfg.train.validation_batches or 'all'} batches): {val_loss:.4f}")
                checkpoint_path = save_checkpoint(
                    model, optimizer, global_step, val_loss, cfg
                )
                last_checkpoint_step = global_step
                last_checkpoint_loss = val_loss
                print(f"  ✓ Saved: {checkpoint_path}")

            if global_step >= total_steps:
                stop_training = True
                break

        avg_loss = epoch_loss_sum / max(epoch_tokens, 1)
        print(
            f"\n  Epoch {epoch + 1}/{cfg.train.epochs} done. "
            f"Avg loss: {avg_loss:.4f}\n"
        )
        if stop_training:
            break

    final_batches = cfg.train.validation_batches if cfg.train.max_steps > 0 else None
    if (
        global_step == last_checkpoint_step
        and last_checkpoint_loss is not None
        and cfg.train.max_steps > 0
    ):
        final_loss = last_checkpoint_loss
    else:
        final_loss = evaluate(
            model,
            val_loader,
            cfg,
            device,
            amp_dtype,
            max_batches=final_batches,
        )
        save_checkpoint(model, optimizer, global_step, final_loss, cfg)

    validation_scope = (
        f"{final_batches} batches" if final_batches else "full validation set"
    )
    print(
        f"\n✓ Training complete. Final val loss "
        f"({validation_scope}): {final_loss:.4f}"
    )
    print(f"  Checkpoints: {cfg.train.output_dir}/")


if __name__ == "__main__":
    from fire import Fire

    Fire(main)
