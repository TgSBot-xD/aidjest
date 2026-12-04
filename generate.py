"""Генерация текста из обученной модели."""

import torch

from config import Config, GenerateConfig
from data.dataset import load_tokenizer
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


def _directml_device() -> torch.device:
    """Return the DirectML device after registering its PyTorch backend."""
    try:
        import torch_directml
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "DirectML is unavailable. Install a torch-directml version compatible "
            "with the installed PyTorch build."
        ) from exc
    return torch_directml.device()


def _resolve_device(requested: str) -> torch.device:
    """Resolve auto/CUDA/DirectML/CPU without importing DirectML on Linux."""
    requested = requested.strip().lower()
    if not requested:
        raise ValueError("device cannot be empty")

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        try:
            return _directml_device()
        except RuntimeError:
            return torch.device("cpu")

    if requested == "directml":
        return _directml_device()

    if requested.startswith("privateuseone"):
        # Importing torch_directml registers operators for this private backend.
        _directml_device()
        return torch.device(requested)

    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("  Warning: CUDA not available, using CPU")
        return torch.device("cpu")
    return torch.device(requested)


@torch.no_grad()
def generate(model, tokenizer, prompt: str, config: GenerateConfig) -> str:
    """Сгенерировать текст, используя не более model.max_seq_len токенов контекста."""
    if config.max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    if config.temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0.0 < config.top_p <= 1.0:
        raise ValueError("top_p must satisfy 0 < top_p <= 1")

    device = next(model.parameters()).device
    prompt_tokens = tokenizer.encode(prompt)
    context_tokens = prompt_tokens[-model.config.max_seq_len :]
    if not context_tokens:
        context_tokens = [tokenizer.bos_id]

    input_ids = torch.tensor([context_tokens], dtype=torch.long, device=device)
    generated: list[int] = []

    for _ in range(config.max_new_tokens):
        model_input = input_ids[:, -model.config.max_seq_len :]
        logits = model(model_input)[:, -1, :] / config.temperature

        # DirectML does not implement every sorting/sampling operator. Moving one
        # vocabulary-sized row keeps the Transformer on the GPU while making
        # nucleus sampling portable and deterministic with respect to the backend.
        sampling_logits = (
            logits.float().cpu()
            if device.type == "privateuseone"
            else logits
        )

        sorted_logits, sorted_indices = torch.sort(
            sampling_logits, descending=True
        )
        cumulative_probs = torch.cumsum(
            torch.softmax(sorted_logits, dim=-1), dim=-1
        )
        sorted_indices_to_remove = cumulative_probs >= config.top_p
        sorted_indices_to_remove[..., 1:] = (
            sorted_indices_to_remove[..., :-1].clone()
        )
        sorted_indices_to_remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(
            sorted_indices_to_remove, float("-inf")
        )

        next_sorted_index = torch.multinomial(
            torch.softmax(sorted_logits, dim=-1), 1
        )
        next_token = sorted_indices.gather(-1, next_sorted_index).item()
        generated.append(next_token)
        input_ids = torch.cat(
            [
                input_ids,
                torch.tensor([[next_token]], dtype=torch.long, device=device),
            ],
            dim=1,
        )
        if next_token == tokenizer.eos_id:
            break

    return tokenizer.decode(prompt_tokens + generated)


def main(cfg: Config = None, **kwargs):
    if cfg is None:
        cfg = Config()
    _apply_overrides(cfg, kwargs)

    device = _resolve_device(cfg.generate.device)
    cfg.generate.device = str(device)

    print(f"Loading checkpoint: {cfg.generate.checkpoint}")
    checkpoint = torch.load(
        cfg.generate.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    if "model_state" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_state")

    saved_config = checkpoint.get("config")
    model_config = saved_config.model if isinstance(saved_config, Config) else cfg.model
    if not isinstance(saved_config, Config):
        print("  Warning: checkpoint has no compatible config; using current defaults")

    model = Transformer(model_config)
    # load_state_dict performs safe dtype conversion while copying into parameters.
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device)
    # torch-directml/PyTorch 2.4 may replace Parameters during .to(), breaking
    # embedding/output weight sharing and duplicating the vocabulary matrix.
    model.tie_weights()
    model.eval()

    tokenizer = load_tokenizer()
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab ({tokenizer.vocab_size}) does not match model vocab "
            f"({model.config.vocab_size})"
        )

    print(f"\nModel: {model.count_parameters():,} parameters")
    backend = "directml" if device.type == "privateuseone" else device.type
    print(f"Device: {device} ({backend})")
    print(f"Checkpoint: {cfg.generate.checkpoint}")
    print(f"Prompt: {cfg.generate.prompt}")
    print("-" * 60)

    output = generate(model, tokenizer, cfg.generate.prompt, cfg.generate)
    print(f"\nResult:\n{output}")


if __name__ == "__main__":
    from fire import Fire

    Fire(main)
