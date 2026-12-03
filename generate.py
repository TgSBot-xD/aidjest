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

    input_ids = torch.tensor([context_tokens], dtype=torch.long, device=device)
    generated: list[int] = []

    for _ in range(config.max_new_tokens):
        model_input = input_ids[:, -model.config.max_seq_len :]
        logits = model(model_input)[:, -1, :] / config.temperature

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

    device_string = cfg.generate.device
    if device_string.startswith("cuda") and not torch.cuda.is_available():
        device_string = "cpu"
        cfg.generate.device = device_string
        print("  Warning: CUDA not available, using CPU")
    device = torch.device(device_string)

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
    print(f"Checkpoint: {cfg.generate.checkpoint}")
    print(f"Prompt: {cfg.generate.prompt}")
    print("-" * 60)

    output = generate(model, tokenizer, cfg.generate.prompt, cfg.generate)
    print(f"\nResult:\n{output}")


if __name__ == "__main__":
    from fire import Fire

    Fire(main)
