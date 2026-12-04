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


def _apply_overrides(cfg: Config, overrides: dict) -> None:
    sections = (cfg.model, cfg.train, cfg.data, cfg.generate)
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
    """Return available steps and steps planned for this invocation."""
    available_steps = steps_per_epoch * epochs
    planned_steps = (
        min(available_steps, max_steps) if max_steps > 0 else available_steps
    )
    return available_steps, planned_steps


def _load_resume_checkpoint(path: str) -> dict:
    """Load a trusted project checkpoint and validate required fields."""
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Resume checkpoint must contain a dictionary")
    missing = {"step", "model_state"} - checkpoint.keys()
    if missing:
        raise ValueError(
            "Resume checkpoint is missing required fields: "
            + ", ".join(sorted(missing))
        )
    if not isinstance(checkpoint["step"], int) or checkpoint["step"] < 0:
        raise ValueError("Resume checkpoint step must be a non-negative integer")
    return checkpoint


def _publish_checkpoint_alias(
    checkpoint_path: str | Path,
    alias_path: str | Path,
    *,
    symbolic: bool,
) -> None:
    """Atomically publish a symlink or hard-link/copy checkpoint alias."""
    checkpoint_path = Path(checkpoint_path).resolve(strict=True)
    alias_path = Path(alias_path)
    temporary_alias = Path(f"{alias_path}.tmp")
    temporary_alias.unlink(missing_ok=True)

    try:
        if symbolic:
            temporary_alias.symlink_to(os.path.relpath(checkpoint_path, alias_path.parent))
        else:
            try:
                os.link(checkpoint_path, temporary_alias)
            except OSError:
                shutil.copy2(checkpoint_path, temporary_alias)
        os.replace(temporary_alias, alias_path)
    except BaseException:
        temporary_alias.unlink(missing_ok=True)
        raise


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
    input_ids = batch[:, :-1].to(device, non_blocking=True)
    targets = batch[:, 1:].to(device, non_blocking=True)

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
                model.parameters(), config.train.max_grad_norm
            )
        scaler.step(optimizer)
        scaler.update()
        step_applied = scaler.get_scale() >= scale_before
    else:
        loss.backward()
        if config.train.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.train.max_grad_norm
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

    with torch.inference_mode():
        for batch_idx, batch in enumerate(val_loader):
            if max_batches is not None and max_batches > 0 and batch_idx >= max_batches:
                break
            batch = torch.as_tensor(batch).contiguous()
            input_ids = batch[:, :-1].to(device, non_blocking=True)
            targets = batch[:, 1:].to(device, non_blocking=True)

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
    for alias_name in ("latest.pt.tmp", "best.pt.tmp"):
        (Path(output_dir) / alias_name).unlink(missing_ok=True)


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
            "Delete old step_*.pt files, but keep the target of latest.pt."
        )


def _prepare_checkpoint_directory(output_dir: str, keep_checkpoints: int) -> None:
    """Clean interrupted writes and enforce retention before training starts."""
    os.makedirs(output_dir, exist_ok=True)
    _remove_temporary_checkpoints(output_dir)
    checkpoints = _checkpoint_files(output_dir)
    protected = _latest_checkpoint_target(output_dir, checkpoints)
    _prune_checkpoints(output_dir, keep_checkpoints, protected=protected)


def save_checkpoint(
    model,
    optimizer,
    step: int,
    loss: float,
    config: Config,
    training_state: dict | None = None,
) -> str:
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
    if training_state is not None:
        checkpoint["training_state"] = training_state
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    except BaseException:
        Path(temporary_path).unlink(missing_ok=True)
        raise

    latest = os.path.join(config.train.output_dir, "latest.pt")
    _publish_checkpoint_alias(path, latest, symbolic=True)

    _prune_checkpoints(config.train.output_dir, config.train.keep_checkpoints)
    return path


def _validate_config(cfg: Config) -> None:
    if cfg.train.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if cfg.train.epochs <= 0:
        raise ValueError("epochs must be positive")
    if cfg.train.max_steps < 0:
        raise ValueError("max_steps cannot be negative")
    if cfg.train.max_time_hours < 0:
        raise ValueError("max_time_hours cannot be negative")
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
    if cfg.train.early_stopping_patience < 0:
        raise ValueError("early_stopping_patience cannot be negative")
    if cfg.train.early_stopping_min_delta < 0:
        raise ValueError("early_stopping_min_delta cannot be negative")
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

    resume_checkpoint = None
    resume_path = None
    resume_step = 0
    if cfg.train.resume_from:
        resume_path = Path(cfg.train.resume_from).expanduser().resolve(strict=True)
        resume_checkpoint = _load_resume_checkpoint(str(resume_path))
        resume_step = int(resume_checkpoint["step"])
        saved_config = resume_checkpoint.get("config")
        if isinstance(saved_config, Config) and saved_config.model != cfg.model:
            raise ValueError(
                "Resume checkpoint architecture does not match the current "
                "model configuration"
            )

    _prepare_checkpoint_directory(
        cfg.train.output_dir,
        cfg.train.keep_checkpoints,
    )

    torch.manual_seed(cfg.train.seed)
    device = torch.device(cfg.train.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
        cfg.train.device = "cpu"
        print("  Warning: CUDA not available, using CPU")
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.train.seed)

    amp_dtype = _resolve_amp_dtype(device, cfg.train.precision)
    print(f"Device: {device}")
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
        num_workers=4,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    print("\n[2/4] Building model...")
    model = Transformer(cfg.model).to(device)
    n_trainable = model.count_parameters()
    print(f"  Parameters: {n_trainable:,}")
    if n_trainable != cfg.n_params:
        raise RuntimeError(
            f"Parameter count mismatch: config={cfg.n_params}, model={n_trainable}"
        )
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"], strict=True)
        print(
            f"  Resumed model weights from step "
            f"{resume_step:,}: {resume_path}"
        )
    if device.type == "cuda":
        vram = torch.cuda.get_device_properties(device).total_memory / 1024**3
        print(f"  GPU VRAM: {vram:.1f} GB")
        torch.cuda.reset_peak_memory_stats(device)
    else:
        print("  GPU: not available (CPU mode)")

    print("\n[3/4] Setting up optimizer...")
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=(0.9, 0.95),
    )
    if resume_checkpoint is not None and "optimizer_state" in resume_checkpoint:
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        # A resumed invocation is a new continuation phase with its own
        # warmup/cosine schedule. Preserve Adam moments, but reset its LR.
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = cfg.train.lr
            parameter_group["initial_lr"] = cfg.train.lr
            parameter_group["weight_decay"] = cfg.train.weight_decay
        print("  Resumed optimizer moments; starting a new LR schedule")
    elif resume_checkpoint is not None:
        print("  Warning: checkpoint has no optimizer_state; using a fresh optimizer")
    optimizer.zero_grad(set_to_none=True)
    available_steps, total_steps = _planned_training_steps(
        len(train_loader),
        cfg.train.epochs,
        cfg.train.max_steps,
    )
    scheduler = get_lr_scheduler(optimizer, total_steps, cfg.train.warmup_ratio)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if device.type == "cuda" and amp_dtype == torch.float16
        else None
    )
    # Model and optimizer now own the restored values. Release the large CPU
    # checkpoint dictionary before DataLoader workers and training begin.
    resume_checkpoint = None

    print("\n[4/4] Training...")
    print(
        f"  Steps available: {len(train_loader)} per epoch × "
        f"{cfg.train.epochs} epochs = {available_steps}"
    )
    print(f"  Steps planned this run: {total_steps}")
    if cfg.train.max_time_hours > 0:
        print(f"  Time limit: {cfg.train.max_time_hours:.2f} hours")
    print(f"  Warmup: {cfg.train.warmup_ratio:.1%}")
    print(f"  Periodic validation batches: {cfg.train.validation_batches or 'all'}")
    print(f"  Checkpoints retained: {cfg.train.keep_checkpoints}")
    if cfg.train.early_stopping_patience > 0:
        print(
            "  Early stopping: "
            f"{cfg.train.early_stopping_patience} validations without "
            f"an improvement of {cfg.train.early_stopping_min_delta:g}"
        )
    print("-" * 60)

    global_step = resume_step
    best_val_loss = math.inf
    best_path = Path(cfg.train.output_dir) / "best.pt"
    if resume_path is not None:
        baseline_loss = evaluate(
            model,
            val_loader,
            cfg,
            device,
            amp_dtype,
            max_batches=cfg.train.validation_batches,
        )
        if not math.isfinite(baseline_loss):
            raise RuntimeError("Resume baseline validation loss is not finite")
        best_val_loss = baseline_loss
        _publish_checkpoint_alias(resume_path, best_path, symbolic=False)
        print(
            f"  Resume baseline val loss "
            f"({cfg.train.validation_batches or 'all'} batches): "
            f"{baseline_loss:.4f}"
        )
        print(f"  Initial best checkpoint: {best_path}")

    model.train()
    run_step = 0
    processed_tokens = 0
    validations_without_improvement = 0
    last_checkpoint_step = -1
    last_checkpoint_loss: float | None = None
    stop_reason = "completed all planned steps"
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
            run_step += 1

            if run_step % cfg.train.logging_steps == 0:
                elapsed = time.time() - start_time
                lr = optimizer.param_groups[0]["lr"]
                message = (
                    f"  Step {global_step:6d} (+{run_step:6d}) | "
                    f"Loss: {loss:.4f} | "
                    f"LR: {float(lr):.2e} | tok/s: {processed_tokens / elapsed:.0f} | "
                    f"Time: {elapsed / 60:.1f}m"
                )
                if device.type == "cuda":
                    peak = torch.cuda.max_memory_allocated(device) / 1024**3
                    message += f" | VRAM peak: {peak:.2f} GiB"
                print(message)

            if run_step % cfg.train.save_steps == 0:
                val_loss = evaluate(
                    model,
                    val_loader,
                    cfg,
                    device,
                    amp_dtype,
                    max_batches=cfg.train.validation_batches,
                )
                if not math.isfinite(val_loss):
                    raise RuntimeError("Validation loss is not finite")
                print(f"  ✓ Val loss ({cfg.train.validation_batches or 'all'} batches): {val_loss:.4f}")
                improved = (
                    val_loss
                    < best_val_loss - cfg.train.early_stopping_min_delta
                )
                next_best_loss = val_loss if improved else best_val_loss
                checkpoint_path = save_checkpoint(
                    model,
                    optimizer,
                    global_step,
                    val_loss,
                    cfg,
                    training_state={
                        "run_step": run_step,
                        "best_val_loss": next_best_loss,
                    },
                )
                print(f"  ✓ Saved: {checkpoint_path}")
                last_checkpoint_step = global_step
                last_checkpoint_loss = val_loss

                if improved:
                    best_val_loss = val_loss
                    validations_without_improvement = 0
                    _publish_checkpoint_alias(
                        checkpoint_path,
                        best_path,
                        symbolic=False,
                    )
                    print(f"  ✓ New best checkpoint: {best_path}")
                else:
                    validations_without_improvement += 1
                    print(
                        "  No validation improvement "
                        f"({validations_without_improvement}/"
                        f"{cfg.train.early_stopping_patience or 'disabled'})"
                    )

                if (
                    cfg.train.early_stopping_patience > 0
                    and validations_without_improvement
                    >= cfg.train.early_stopping_patience
                ):
                    stop_reason = "early stopping"
                    stop_training = True

            if not stop_training and run_step >= total_steps:
                stop_reason = "completed all planned steps"
                stop_training = True
            if (
                not stop_training
                and cfg.train.max_time_hours > 0
                and time.time() - start_time
                >= cfg.train.max_time_hours * 3600
            ):
                stop_reason = "time limit reached"
                stop_training = True

            if stop_training:
                break

        avg_loss = epoch_loss_sum / max(epoch_tokens, 1)
        print(
            f"\n  Epoch segment {epoch + 1}/{cfg.train.epochs} done. "
            f"Avg loss: {avg_loss:.4f}\n"
        )
        if stop_training:
            break

    bounded_run = (
        cfg.train.resume_from
        or cfg.train.max_steps > 0
        or cfg.train.max_time_hours > 0
        or cfg.train.early_stopping_patience > 0
    )
    final_batches = cfg.train.validation_batches if bounded_run else None
    if global_step == last_checkpoint_step and last_checkpoint_loss is not None:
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
        if not math.isfinite(final_loss):
            raise RuntimeError("Final validation loss is not finite")
        improved = (
            final_loss < best_val_loss - cfg.train.early_stopping_min_delta
        )
        next_best_loss = final_loss if improved else best_val_loss
        final_checkpoint = save_checkpoint(
            model,
            optimizer,
            global_step,
            final_loss,
            cfg,
            training_state={
                "run_step": run_step,
                "best_val_loss": next_best_loss,
            },
        )
        if improved:
            best_val_loss = final_loss
            _publish_checkpoint_alias(
                final_checkpoint,
                best_path,
                symbolic=False,
            )

    validation_scope = (
        f"{final_batches} batches" if final_batches else "full validation set"
    )
    print(f"\n✓ Training stopped: {stop_reason}")
    print(f"  Added optimizer steps: {run_step:,}")
    print(f"  Final global step: {global_step:,}")
    print(f"  Final val loss ({validation_scope}): {final_loss:.4f}")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Best checkpoint: {best_path}")
    print(f"  Checkpoints: {cfg.train.output_dir}/")


if __name__ == "__main__":
    from fire import Fire

    Fire(main)

