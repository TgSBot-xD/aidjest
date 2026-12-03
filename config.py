"""Конфигурация проекта."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Параметры архитектуры модели."""
    vocab_size: int = 50_257        # Размер словаря BPE (gpt2 tokenizer)
    d_model: int = 512              # Hidden size
    n_heads: int = 8                # Количество attention heads
    n_layers: int = 28              # Количество слоёв
    max_seq_len: int = 512          # Максимальная длина последовательности
    ff_mult: int = 4                # multiplier для FFN (d_ff = mult * d_model)
    dropout: float = 0.1            # Dropout rate
    rope: bool = True               # Rotary positional embeddings


@dataclass
class DataConfig:
    """Настройки датасета."""
    data_dir: str = "data"          # Каталог с токенизированными данными
    train_file: str = "train.bin"   # Имя файла обучающей выборки
    val_file: str = "val.bin"      # Имя файла валидационной выборки
    pad_id: int = 0                 # ID токена для padding


@dataclass
class TrainConfig:
    """Настройки обучения."""
    output_dir: str = "checkpoints"  # Каталог для чекпоинтов
    batch_size: int = 16            # Batch size на GPU
    seq_len: int = 512              # Длина последовательности
    epochs: int = 3                 # Количество эпох
    lr: float = 3e-3                # Начальная learning rate
    warmup_ratio: float = 0.1       # Пропорция warmup
    weight_decay: float = 0.1       # Weight decay
    max_grad_norm: float = 1.0      # Clip gradient norm
    logging_steps: int = 50         # Логирование каждые N шагов
    save_steps: int = 500           # Сохранять чекпоинт каждые N шагов
    device: str = "cuda"            # device (cuda = CUDA)
    precision: str = "bf16"         # bf16 / fp16 / fp32 (bf16 рекомендуется для Ada)
    seed: int = 42                  # Random seed


@dataclass
class GenerateConfig:
    """Настройки генерации."""
    checkpoint: str = "checkpoints/latest.pt"
    prompt: str = "Hello"
    max_new_tokens: int = 100
    temperature: float = 0.8
    top_p: float = 0.9
    device: str = "cuda"


@dataclass
class Config:
    """Общий конфиг."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    generate: GenerateConfig = field(default_factory=GenerateConfig)

    @property
    def n_params(self) -> int:
        """Общее количество параметров."""
        m = self.model
        # Embedding + self-attention + FFN + layer norm biases
        # Embedding: vocab * d_model * 2 (wte + wpe, если не rope)
        # Attention: 4 * d_model^2 (q,k,v + o_proj)
        # FFN: 2 * ff_mult * d_model^2
        # Biases: 4 * d_model
        embed = 2 * m.vocab_size * m.d_model  # wte + wpe
        attn = 4 * m.d_model * m.d_model
        ffn = 2 * m.ff_mult * m.d_model * m.d_model
        biases = 4 * m.d_model
        per_layer = attn + ffn + biases
        return embed + per_layer * m.n_layers

    def __post_init__(self):
        if self.model.rope:
            # Без wpe при rotary
            self.__dict__["_n_params_cached"] = (
                self.model.vocab_size * self.model.d_model  # wte only
                + (4 * self.model.d_model**2 + 2 * self.model.ff_mult * self.model.d_model**2 + 4 * self.model.d_model)
                * self.model.n_layers
            )

    @property
    def n_params_cached(self) -> int:
        return getattr(self, "_n_params_cached", self.n_params)
