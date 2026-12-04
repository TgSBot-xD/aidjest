import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.prepare_large_dataset import (
    AtomicBintWriter,
    sha256_file,
    validate_prepared_dataset,
)
from scripts.transfer_large_dataset import pack_dataset, unpack_dataset


def make_prepared_dataset(directory: Path) -> None:
    train_path = directory / "train.bin"
    val_path = directory / "val.bin"
    train_tokens = np.ones(1_000_001, dtype=np.uint16)
    val_tokens = np.full(513, 2, dtype=np.uint16)
    with AtomicBintWriter(train_path) as writer:
        writer.write(train_tokens, max_tokens=len(train_tokens))
    with AtomicBintWriter(val_path) as writer:
        writer.write(val_tokens, max_tokens=len(val_tokens))
    manifest = {
        "format_version": 2,
        "requested": {
            "repo": "roneneldan/TinyStories",
            "prefix_train": {"tokens": 100},
        },
        "train_tokens": len(train_tokens),
        "val_tokens": len(val_tokens),
        "train_sha256": sha256_file(train_path),
        "val_sha256": sha256_file(val_path),
        "tokenizer": "gpt2",
        "document_separator_token": 50_256,
    }
    (directory / "dataset.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


class LargeDatasetTransferTests(unittest.TestCase):
    def test_pack_unpack_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            packed = root / "packed"
            restored = root / "restored"
            source.mkdir()
            make_prepared_dataset(source)

            pack_dataset(source, packed, part_size_bytes=1024**2)
            unpack_dataset(packed, restored)

            manifest = validate_prepared_dataset(restored)
            self.assertEqual(manifest["train_tokens"], 1_000_001)
            for filename in ("train.bin", "val.bin", "dataset.json"):
                self.assertEqual(
                    (source / filename).read_bytes(),
                    (restored / filename).read_bytes(),
                )

    def test_corrupted_part_is_rejected_without_publishing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            packed = root / "packed"
            restored = root / "restored"
            source.mkdir()
            make_prepared_dataset(source)
            pack_dataset(source, packed, part_size_bytes=1024**2)

            first_part = packed / "train.bin.part000"
            payload = bytearray(first_part.read_bytes())
            payload[0] ^= 0xFF
            first_part.write_bytes(payload)

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                unpack_dataset(packed, restored)
            self.assertFalse((restored / "train.bin").exists())


if __name__ == "__main__":
    unittest.main()
