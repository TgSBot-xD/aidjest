"""Токенизатор и загрузка данных."""

import os
import struct

import numpy as np

from config import DataConfig


class BytePairTokenizer:
    """Byte-Level BPE токенизатор GPT-2 на основе tiktoken."""

    def __init__(self):
        import tiktoken

        self.enc = tiktoken.get_encoding("gpt2")

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self.enc.decode(tokens)

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    @property
    def bos_id(self) -> int:
        # GPT-2 uses the same special token for BOS and EOS.
        return self.enc.eot_token

    @property
    def eos_id(self) -> int:
        return self.enc.eot_token


def load_tokenizer() -> BytePairTokenizer:
    return BytePairTokenizer()


class BinDataset:
    """Загрузка бинарных token IDs в формате little-endian uint16."""

    def __init__(self, data_dir: str, filename: str, config: DataConfig):
        self.path = os.path.join(data_dir, filename)
        self.config = config
        self.data: np.ndarray
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Data file not found: {self.path}")

        with open(self.path, "rb") as file:
            header = file.read(8)
            if len(header) != 8 or header[:4] != b"BINT":
                raise ValueError(f"Invalid binary data format in {self.path}")
            num_tokens = struct.unpack(">I", header[4:])[0]
            payload = file.read()

        expected_bytes = num_tokens * np.dtype("<u2").itemsize
        if len(payload) != expected_bytes:
            raise ValueError(
                f"Corrupted data file {self.path}: header declares {num_tokens} "
                f"tokens ({expected_bytes} bytes), found {len(payload)} bytes"
            )
        self.data = np.frombuffer(payload, dtype="<u2")
        print(f"  Loaded {len(self.data)} tokens from {self.path}")

    def __len__(self) -> int:
        return len(self.data)


class ChunkedDataset:
    """Непересекающиеся входы длины seq_len с одним следующим target-токеном."""

    def __init__(self, dataset: BinDataset, seq_len: int, pad_id: int = 0):
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        self.dataset = dataset
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.tokens = dataset.data
        self.num_chunks = max(0, (len(self.tokens) - 1) // seq_len)

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> np.ndarray:
        if idx < 0:
            idx += self.num_chunks
        if idx < 0 or idx >= self.num_chunks:
            raise IndexError(idx)
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        return np.ascontiguousarray(self.tokens[start:end], dtype=np.int64)


def save_binary_dataset(tokens: np.ndarray, output_path: str) -> None:
    """Сохранить одномерный массив token IDs в проверяемый бинарный формат."""
    tokens = np.asarray(tokens)
    if tokens.ndim != 1:
        raise ValueError("tokens must be a one-dimensional array")
    if tokens.size > 0 and (tokens.min() < 0 or tokens.max() > np.iinfo(np.uint16).max):
        raise ValueError("token IDs must fit into uint16")
    if tokens.size > np.iinfo(np.uint32).max:
        raise ValueError("dataset is too large for the BINT header")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as file:
        file.write(b"BINT")
        file.write(struct.pack(">I", tokens.size))
        tokens.astype("<u2", copy=False).tofile(file)
    print(f"  Saved {tokens.size} tokens -> {output_path}")


def load_dataset(config: DataConfig, seq_len: int = 512):
    """Загрузить train/val датасеты и проверить, что они не пусты."""
    train = ChunkedDataset(
        BinDataset(config.data_dir, config.train_file, config),
        seq_len,
        config.pad_id,
    )
    val = ChunkedDataset(
        BinDataset(config.data_dir, config.val_file, config),
        seq_len,
        config.pad_id,
    )
    if len(train) == 0 or len(val) == 0:
        raise ValueError(
            f"Dataset must contain at least seq_len + 1 tokens per split; "
            f"got train={len(train)}, val={len(val)} chunks"
        )

    print(f"  Train: {len(train)} chunks ({len(train) * seq_len} input tokens)")
    print(f"  Val:   {len(val)} chunks ({len(val) * seq_len} input tokens)")
    return train, val
