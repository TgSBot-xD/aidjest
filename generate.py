"""Генерация текста из обученной модели."""

import torch
from config import Config, GenerateConfig
from data.dataset import load_tokenizer
from model.model import Transformer


@torch.no_grad()
def generate(model, tokenizer, prompt: str, config: GenerateConfig) -> str:
    """Сгенерировать текст из prompt."""
    device = config.device

    # Tokenize prompt
    tokens = tokenizer.encode(prompt)
    if len(tokens) > config.max_new_tokens:
        tokens = tokens[-config.max_new_tokens:]

    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)

    # Generate
    generated = []
    for _ in range(config.max_new_tokens):
        # Get logits
        logits = model(input_ids)
        logits = logits[:, -1, :] / config.temperature  # (1, vocab)

        # Top-p sampling
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

        # Mask: remove tokens where cumulative >= top_p, but always keep the top token
        sorted_indices_to_remove = cumulative_probs >= config.top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        sorted_logits = sorted_logits.masked_fill(sorted_indices_to_remove, float("-inf"))

        # Sample
        probs = torch.softmax(sorted_logits, dim=-1)
        next_token = torch.multinomial(probs, 1)

        next_token = next_token.item()
        generated.append(next_token)

        # Append and continue
        input_ids = torch.cat([input_ids, torch.tensor([[next_token]], device=device)], dim=1)

    result = tokenizer.decode(tokens + generated)
    return result


def main(cfg: Config = None, **kwargs):
    if cfg is None:
        cfg = Config()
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
    # Auto-detect device
    device_str = cfg.generate.device
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
        cfg.generate.device = device_str
        print(f"  Warning: CUDA not available, using {device_str}")
    device = torch.device(device_str)

    # Load model
    print(f"Loading checkpoint: {cfg.generate.checkpoint}")
    checkpoint = torch.load(cfg.generate.checkpoint, map_location="cpu", weights_only=False)

    model = Transformer(cfg.model)

    # Auto-convert checkpoint dtype to match model (handles fp16→fp32, etc.)
    state_dict = checkpoint["model_state"]
    model_state = model.state_dict()
    # Filter keys that exist in both and have matching shapes
    converted = {}
    for k, v in state_dict.items():
        if k in model_state and v.shape == model_state[k].shape:
            converted[k] = model_state[k] if model_state[k].dtype != v.dtype else v
        else:
            converted[k] = v
    model.load_state_dict(converted, strict=False)
    model.to(device)
    model.eval()

    tokenizer = load_tokenizer()

    print(f"\nModel: {cfg.n_params_cached:,} parameters")
    print(f"Checkpoint: {cfg.generate.checkpoint}")
    print(f"Prompt: {cfg.generate.prompt}")
    print("-" * 60)

    output = generate(model, tokenizer, cfg.generate.prompt, cfg.generate)
    print(f"\nResult:\n{output}")


if __name__ == "__main__":
    from fire import Fire
    Fire(main)
