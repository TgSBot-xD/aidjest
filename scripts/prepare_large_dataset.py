"""Stream a larger mixed corpus into the project's BINT token format."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import struct
import sys
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np


MAGIC = b"BINT"
HEADER_SIZE = 8
MAX_BINT_TOKENS = np.iinfo(np.uint32).max


class AtomicBintWriter:
    """Write a BINT dataset and publish it only after successful completion."""

    def __init__(self, output_path: str | pathlib.Path):
        self.output_path = pathlib.Path(output_path)
        self.temporary_path = pathlib.Path(f"{self.output_path}.tmp")
        self.file = None
        self.count = 0

    def __enter__(self) -> "AtomicBintWriter":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary_path.unlink(missing_ok=True)
        self.file = self.temporary_path.open("wb+")
        self.file.write(MAGIC)
        self.file.write(struct.pack(">I", 0))
        return self

    def write(self, tokens: Iterable[int], max_tokens: int) -> int:
        if self.file is None:
            raise RuntimeError("writer is not open")
        remaining = max_tokens - self.count
        if remaining <= 0:
            return 0
        array = np.asarray(list(tokens), dtype=np.int64)
        if array.ndim != 1:
            raise ValueError("tokens must be one-dimensional")
        if array.size == 0:
            return 0
        array = array[:remaining]
        if array.min() < 0 or array.max() > np.iinfo(np.uint16).max:
            raise ValueError("token IDs must fit into uint16")
        array.astype("<u2", copy=False).tofile(self.file)
        self.count += int(array.size)
        return int(array.size)

    def copy_bint(self, source_path: str | pathlib.Path, max_tokens: int) -> int:
        """Copy validated little-endian uint16 tokens without loading them all."""
        if self.file is None:
            raise RuntimeError("writer is not open")
        source_path = pathlib.Path(source_path)
        with source_path.open("rb") as source:
            header = source.read(HEADER_SIZE)
            if len(header) != HEADER_SIZE or header[:4] != MAGIC:
                raise ValueError(f"Invalid BINT header: {source_path}")
            source_count = struct.unpack(">I", header[4:])[0]
            expected_size = HEADER_SIZE + source_count * 2
            actual_size = source_path.stat().st_size
            if actual_size != expected_size:
                raise ValueError(
                    f"Corrupted BINT file {source_path}: expected "
                    f"{expected_size} bytes, found {actual_size}"
                )

            tokens_to_copy = min(source_count, max(0, max_tokens - self.count))
            bytes_remaining = tokens_to_copy * 2
            while bytes_remaining:
                chunk = source.read(min(bytes_remaining, 8 * 1024**2))
                if not chunk:
                    raise ValueError(f"Unexpected EOF in {source_path}")
                self.file.write(chunk)
                bytes_remaining -= len(chunk)
            self.count += tokens_to_copy
            return tokens_to_copy

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self.file is None:
            return
        try:
            if exc_type is None:
                if self.count > MAX_BINT_TOKENS:
                    raise ValueError("BINT token count exceeds uint32 capacity")
                self.file.seek(4)
                self.file.write(struct.pack(">I", self.count))
                self.file.flush()
                os.fsync(self.file.fileno())
                self.file.close()
                os.replace(self.temporary_path, self.output_path)
            else:
                self.file.close()
                self.temporary_path.unlink(missing_ok=True)
        except BaseException:
            if not self.file.closed:
                self.file.close()
            self.temporary_path.unlink(missing_ok=True)
            raise


def bint_token_count(path: str | pathlib.Path) -> int:
    """Validate a BINT file and return its declared token count."""
    path = pathlib.Path(path)
    with path.open("rb") as file:
        header = file.read(HEADER_SIZE)
    if len(header) != HEADER_SIZE or header[:4] != MAGIC:
        raise ValueError(f"Invalid BINT header: {path}")
    count = struct.unpack(">I", header[4:])[0]
    expected_size = HEADER_SIZE + count * 2
    if path.stat().st_size != expected_size:
        raise ValueError(f"Corrupted BINT payload: {path}")
    return count


def sha256_file(path: str | pathlib.Path) -> str:
    """Return a streaming SHA-256 digest without loading the file into memory."""
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as file:
        while chunk := file.read(8 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prepared_dataset(
    data_dir: str | pathlib.Path, *, verify_hashes: bool = True
) -> dict[str, Any]:
    """Validate a transferred large dataset and return its manifest."""
    data_dir = pathlib.Path(data_dir)
    manifest_path = data_dir / "dataset.json"
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 2:
        raise ValueError("Unsupported or missing dataset manifest format_version")
    if manifest.get("tokenizer") != "gpt2":
        raise ValueError("Prepared dataset must use the gpt2 tokenizer")
    requested = manifest.get("requested")
    if not isinstance(requested, dict):
        raise ValueError("Dataset manifest is missing requested settings")
    if requested.get("repo") != "roneneldan/TinyStories":
        raise ValueError("Prepared dataset is not based on roneneldan/TinyStories")

    train_count = bint_token_count(train_path)
    val_count = bint_token_count(val_path)
    if manifest.get("train_tokens") != train_count:
        raise ValueError("train.bin token count does not match dataset.json")
    if manifest.get("val_tokens") != val_count:
        raise ValueError("val.bin token count does not match dataset.json")
    if train_count < 1_000_000 or val_count < 513:
        raise ValueError("Prepared dataset is unexpectedly small")
    prefix = requested.get("prefix_train")
    if not isinstance(prefix, dict) or not isinstance(prefix.get("tokens"), int):
        raise ValueError("Dataset manifest is missing the WikiText prefix metadata")
    if train_count <= prefix["tokens"]:
        raise ValueError("Prepared train split does not contain streamed TinyStories")

    if verify_hashes:
        expected_train_hash = manifest.get("train_sha256")
        expected_val_hash = manifest.get("val_sha256")
        if not isinstance(expected_train_hash, str) or not isinstance(
            expected_val_hash, str
        ):
            raise ValueError("Dataset manifest is missing SHA-256 checksums")
        if sha256_file(train_path) != expected_train_hash:
            raise ValueError("train.bin SHA-256 mismatch")
        if sha256_file(val_path) != expected_val_hash:
            raise ValueError("val.bin SHA-256 mismatch")
    return manifest


def _text_batches(
    records: Iterable[dict[str, Any]], text_field: str, batch_size: int
) -> Iterator[list[str]]:
    batch: list[str] = []
    for record in records:
        text = record.get(text_field)
        if not isinstance(text, str) or not text.strip():
            continue
        batch.append(text)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def write_streamed_split(
    records: Iterable[dict[str, Any]],
    output_path: str | pathlib.Path,
    encoder,
    eos_id: int,
    max_tokens: int,
    *,
    prefix_bint: str | pathlib.Path | None = None,
    text_field: str = "text",
    encode_batch_size: int = 128,
    encode_threads: int = 4,
    progress_tokens: int = 10_000_000,
) -> int:
    """Tokenize records incrementally, optionally prefixed by an existing BINT."""
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least 2")
    if encode_batch_size <= 0 or encode_threads <= 0:
        raise ValueError("encoding batch size and thread count must be positive")

    next_progress = progress_tokens
    with AtomicBintWriter(output_path) as writer:
        if prefix_bint is not None:
            copied = writer.copy_bint(prefix_bint, max_tokens)
            print(f"  Copied {copied:,} prefix tokens from {prefix_bint}")
            if writer.count < max_tokens:
                writer.write([eos_id], max_tokens)

        for texts in _text_batches(records, text_field, encode_batch_size):
            encoded_documents = encoder.encode_batch(
                texts,
                num_threads=encode_threads,
            )
            for document_tokens in encoded_documents:
                writer.write(document_tokens, max_tokens)
                if writer.count < max_tokens:
                    writer.write([eos_id], max_tokens)
                if writer.count >= next_progress:
                    print(f"  Tokenized {writer.count:,}/{max_tokens:,} tokens")
                    next_progress = (
                        writer.count // progress_tokens + 1
                    ) * progress_tokens
                if writer.count >= max_tokens:
                    break
            if writer.count >= max_tokens:
                break
        final_count = writer.count
    print(f"  Saved {final_count:,} tokens -> {output_path}")
    return final_count


def _prefix_signature(path: pathlib.Path) -> dict[str, int | str]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "tokens": bint_token_count(path),
    }


def _write_json_atomic(path: pathlib.Path, payload: dict[str, Any]) -> None:
    temporary_path = pathlib.Path(f"{path}.tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a mixed WikiText + streamed TinyStories BINT dataset"
    )
    parser.add_argument("--output", default="data-large")
    parser.add_argument("--repo", default="roneneldan/TinyStories")
    parser.add_argument("--config", default="")
    parser.add_argument("--train_split", default="train")
    parser.add_argument("--val_split", default="validation")
    parser.add_argument("--text_field", default="text")
    parser.add_argument("--prefix_train", default="data/train.bin")
    parser.add_argument(
        "--prefix_val",
        default="",
        help="Optional BINT prefix for validation; empty keeps validation in-domain",
    )
    parser.add_argument("--max_train_tokens", type=int, default=700_000_000)
    parser.add_argument("--max_val_tokens", type=int, default=25_000_000)
    parser.add_argument("--encode_batch_size", type=int, default=128)
    parser.add_argument("--encode_threads", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    project_root = pathlib.Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    prefix_train = pathlib.Path(args.prefix_train).resolve(strict=True)
    prefix_val = (
        pathlib.Path(args.prefix_val).resolve(strict=True)
        if args.prefix_val
        else None
    )
    output_dir = pathlib.Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"
    manifest_path = output_dir / "dataset.json"

    requested = {
        "repo": args.repo,
        "config": args.config,
        "train_split": args.train_split,
        "val_split": args.val_split,
        "text_field": args.text_field,
        "max_train_tokens": args.max_train_tokens,
        "max_val_tokens": args.max_val_tokens,
        "prefix_train": _prefix_signature(prefix_train),
        "prefix_val": _prefix_signature(prefix_val) if prefix_val else None,
    }
    reusable_files_exist = (
        manifest_path.is_file() and train_path.is_file() and val_path.is_file()
    )
    if not args.force and reusable_files_exist:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("requested") == requested:
            train_count = bint_token_count(train_path)
            val_count = bint_token_count(val_path)
            counts_match = (
                existing.get("train_tokens") == train_count
                and existing.get("val_tokens") == val_count
            )
            if counts_match:
                if existing.get("format_version") != 2:
                    existing.update(
                        {
                            "format_version": 2,
                            "train_sha256": sha256_file(train_path),
                            "val_sha256": sha256_file(val_path),
                        }
                    )
                    _write_json_atomic(manifest_path, existing)
                validate_prepared_dataset(output_dir)
                print(
                    f"Dataset already prepared: train={train_count:,}, "
                    f"val={val_count:,}"
                )
                return

    from datasets import load_dataset
    from data.dataset import load_tokenizer

    dataset_kwargs = {
        "path": args.repo,
        "streaming": True,
    }
    if args.config:
        dataset_kwargs["name"] = args.config

    print(f"Loading streaming dataset: {args.repo}")
    validation_records = load_dataset(
        **dataset_kwargs,
        split=args.val_split,
    )
    train_records = load_dataset(
        **dataset_kwargs,
        split=args.train_split,
    )
    tokenizer = load_tokenizer()

    print("\nPreparing validation split first...")
    val_count = write_streamed_split(
        validation_records,
        val_path,
        tokenizer.enc,
        tokenizer.eos_id,
        args.max_val_tokens,
        prefix_bint=prefix_val,
        text_field=args.text_field,
        encode_batch_size=args.encode_batch_size,
        encode_threads=args.encode_threads,
    )
    print("\nPreparing training split...")
    train_count = write_streamed_split(
        train_records,
        train_path,
        tokenizer.enc,
        tokenizer.eos_id,
        args.max_train_tokens,
        prefix_bint=prefix_train,
        text_field=args.text_field,
        encode_batch_size=args.encode_batch_size,
        encode_threads=args.encode_threads,
    )
    if train_count <= val_count:
        raise ValueError("training split must be larger than validation split")

    manifest = {
        "format_version": 2,
        "requested": requested,
        "train_tokens": train_count,
        "val_tokens": val_count,
        "train_sha256": sha256_file(train_path),
        "val_sha256": sha256_file(val_path),
        "tokenizer": "gpt2",
        "document_separator_token": tokenizer.eos_id,
    }
    _write_json_atomic(manifest_path, manifest)
    print(f"\nDataset ready: {manifest_path}")


if __name__ == "__main__":
    main()
