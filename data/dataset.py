"""Токенизатор и загрузка данных."""

import os
import struct

import numpy as np
import tiktoken

from config import DataConfig


class BytePairTokenizer:
    """Byte-Level BPE токенизатор на основе tiktoken."""

    def __init__(self):
        # p50k_base — GPT-2 BPE, 50256 токенов, но мы используем только первые 32768
        # Остальные будут OOV и будут разбиты на bytes
        self.enc = tiktoken.get_encoding("gpt2")

    def encode(self, text: str) -> list[int]:
        """Токенизировать текст."""
        return self.enc.encode(text)

    def decode(self, tokens: list[int]) -> str:
        """Декодировать токены в текст."""
        return self.enc.decode(tokens)

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    @property
    def bos_id(self) -> int:
        return (
            self.enc.encoder["<|begin_of_text|>"]
            if "<|begin_of_text|>" in self.enc.encoder
            else 50256
        )

    @property
    def eos_id(self) -> int:
        return (
            self.enc.encoder["<|end_of_text|>"]
            if "<|end_of_text|>" in self.enc.encoder
            else 50256
        )


def load_tokenizer() -> BytePairTokenizer:
    """Загрузить или инициализировать токенизатор."""
    return BytePairTokenizer()


class BinDataset:
    """Загрузка бинарных данных (token IDs как uint16)."""

    def __init__(self, data_dir: str, filename: str, config: DataConfig):
        self.path = os.path.join(data_dir, filename)
        self.config = config
        self.data = None
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Data file not found: {self.path}")
        with open(self.path, "rb") as f:
            # Формат: [4 bytes: magic 'BINT'] [4 bytes: num_tokens as uint32] [N*2 bytes: token IDs as uint16]
            magic = f.read(4)
            if magic != b"BINT":
                raise ValueError(f"Invalid binary data format in {self.path}")
            num_tokens = struct.unpack(">I", f.read(4))[0]
            self.data = np.frombuffer(f.read(), dtype=np.uint16)
        print(f"  Loaded {len(self.data)} tokens from {self.path}")

    def __len__(self):
        return len(self.data)


class ChunkedDataset:
    """Dataset, который режет данные на чанки длины seq_len.
    При каждом обращении перемешивает данные и режет заново.
    """

    def __init__(self, dataset: BinDataset, seq_len: int, pad_id: int = 0):
        self.dataset = dataset
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.tokens = dataset.data
        self.num_chunks = len(self.tokens) // seq_len

    def __len__(self):
        return self.num_chunks

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len
        chunk = np.ascontiguousarray(self.tokens[start:end].astype(np.int64))
        return chunk


def save_binary_dataset(tokens: np.ndarray, output_path: str):
    """Сохранить токены в бинарный формат."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(b"BINT")
        f.write(struct.pack(">I", len(tokens)))
        tokens.astype(np.uint16).tofile(f)
    print(f"  Saved {len(tokens)} tokens -> {output_path}")


def load_dataset(config: DataConfig, seq_len: int = 512):
    """Загрузить train/val датасеты."""
    train_ds = BinDataset(config.data_dir, config.train_file, config)
    val_ds = BinDataset(config.data_dir, config.val_file, config)

    train = ChunkedDataset(train_ds, seq_len, config.pad_id)
    val = ChunkedDataset(val_ds, seq_len, config.pad_id)

    print(f"  Train: {len(train)} chunks ({len(train) * seq_len} tokens)")
    print(f"  Val:   {len(val)} chunks ({len(val) * seq_len} tokens)")

    return train, val
