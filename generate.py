"""Генерация текста из обученной модели."""

import torch

from config import Config, GenerateConfig
from data.dataset import load_tokenizer
from model.model import Transformer
from runtime import resolve_device


def _apply_overrides(cfg: Config, overrides: dict) -> None:
    # Generation-specific names such as device must win over TrainConfig.
    sections = (cfg.generate, cfg.model, cfg.data, cfg.train)
    for key, value in overrides.items():
        for section in sections:
            if hasattr(section, key):
                setattr(section, key, value)
                break
        else:
            raise ValueError(f"Unknown configuration option: {key}")


@torch.inference_mode()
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

    running_context = list(context_tokens)
    generated: list[int] = []

    for _ in range(config.max_new_tokens):
        model_input = torch.tensor(
            [running_context[-model.config.max_seq_len :]],
            dtype=torch.long,
            device=device,
        )
        # Sorting and multinomial sampling are deliberately performed on CPU.
        # DirectML only runs the expensive model forward pass; this avoids
        # backend gaps in sampling operators at negligible transfer cost.
        logits = model(model_input)[:, -1, :].float().cpu()
        logits = logits / config.temperature

        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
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
        running_context.append(next_token)
        if next_token == tokenizer.eos_id:
            break

    return tokenizer.decode(prompt_tokens + generated)


def main(cfg: Config = None, **kwargs):
    if cfg is None:
        cfg = Config()
    _apply_overrides(cfg, kwargs)

    device, backend = resolve_device(cfg.generate.device)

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
    model.eval()

    tokenizer = load_tokenizer()
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab ({tokenizer.vocab_size}) does not match model vocab "
            f"({model.config.vocab_size})"
        )

    print(f"\nModel: {model.count_parameters():,} parameters")
    print(f"Device: {device} ({backend})")
    print(f"Checkpoint: {cfg.generate.checkpoint}")
    print(f"Prompt: {cfg.generate.prompt}")
    print("-" * 60)

    output = generate(model, tokenizer, cfg.generate.prompt, cfg.generate)
    print(f"\nResult:\n{output}")


if __name__ == "__main__":
    from fire import Fire

    Fire(main)
