"""Конфигурация проекта."""

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Параметры архитектуры модели."""

    vocab_size: int = 50_257
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 28
    max_seq_len: int = 512
    ff_mult: int = 4
    dropout: float = 0.1
    rope: bool = True


@dataclass
class DataConfig:
    """Настройки датасета."""

    data_dir: str = "data"
    train_file: str = "train.bin"
    val_file: str = "val.bin"
    pad_id: int = 0


@dataclass
class TrainConfig:
    """Настройки обучения."""

    output_dir: str = "checkpoints"
    resume_from: str = ""
    batch_size: int = 8
    seq_len: int = 512
    epochs: int = 3
    max_steps: int = 0
    max_time_hours: float = 0.0
    lr: float = 3e-4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    logging_steps: int = 50
    save_steps: int = 500
    validation_batches: int = 50
    keep_checkpoints: int = 2
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    device: str = "cuda"
    precision: str = "bf16"
    seed: int = 42


@dataclass
class GenerateConfig:
    """Настройки генерации."""

    checkpoint: str = "checkpoints/latest.pt"
    prompt: str = "Hello"
    max_new_tokens: int = 100
    temperature: float = 0.8
    top_p: float = 0.9
    device: str = "auto"


@dataclass
class Config:
    """Общий конфиг."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    generate: GenerateConfig = field(default_factory=GenerateConfig)

    @property
    def n_params(self) -> int:
        """Точное число параметров для текущей конфигурации."""
        m = self.model
        token_embedding = m.vocab_size * m.d_model
        position_embedding = 0 if m.rope else m.max_seq_len * m.d_model
        attention = 4 * m.d_model**2
        feed_forward = 2 * m.ff_mult * m.d_model**2
        norms = 2 * m.d_model
        final_norm = m.d_model
        return (
            token_embedding
            + position_embedding
            + m.n_layers * (attention + feed_forward + norms)
            + final_norm
        )

    @property
    def n_params_cached(self) -> int:
        """Обратная совместимость со старым именем свойства."""
        return self.n_params
