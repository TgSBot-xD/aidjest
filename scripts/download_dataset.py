"""Скачивание и токенизация датасета."""

import argparse
import os
import pathlib
import sys

import numpy as np

_project_root = str(pathlib.Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from data.dataset import load_tokenizer, save_binary_dataset


DATASETS = {
    "wikitext_103": {
        "hf_repo": "Salesforce/wikitext",
        "hf_config": "wikitext-103-v1",
        "description": "Wikipedia, полный набор",
    },
    "wikitext_2": {
        "hf_repo": "Salesforce/wikitext",
        "hf_config": "wikitext-2-v1",
        "description": "Wikipedia, быстрый старт",
    },
}


def _human_size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def download_from_hf(hf_repo: str, hf_config: str, output_dir: str) -> str:
    """Скачать train split из Hugging Face и сохранить как текстовый файл."""
    from datasets import load_dataset

    cache_dir = os.path.join(output_dir, ".hf_cache")
    os.makedirs(cache_dir, exist_ok=True)
    print(f"  Loading from HuggingFace: {hf_repo} ({hf_config})")
    dataset = load_dataset(
        hf_repo,
        name=hf_config,
        split="train",
        cache_dir=cache_dir,
    )

    text_path = os.path.join(output_dir, "train_raw.txt")
    with open(text_path, "w", encoding="utf-8") as file:
        first_document = True
        for example in dataset:
            text = example.get("text", "")
            if not text:
                continue
            if not first_document:
                file.write("\n\n")
            file.write(text)
            first_document = False

    print(
        f"  Saved raw text: {text_path} "
        f"({_human_size(os.path.getsize(text_path))})"
    )
    return text_path


def tokenize_file(input_path: str, output_dir: str) -> None:
    """Токенизировать файл и сохранить последовательные train/val splits."""
    print(f"\n  Tokenizing: {input_path}")
    tokenizer = load_tokenizer()
    with open(input_path, encoding="utf-8") as file:
        text = file.read()

    tokens = np.asarray(tokenizer.encode(text), dtype=np.int64)
    if tokens.size < 2:
        raise ValueError("Input text produced fewer than two tokens")

    split = min(tokens.size - 1, max(1, int(tokens.size * 0.9)))
    train_tokens = tokens[:split]
    val_tokens = tokens[split:]
    save_binary_dataset(train_tokens, os.path.join(output_dir, "train.bin"))
    save_binary_dataset(val_tokens, os.path.join(output_dir, "val.bin"))
    print(f"  Train: {len(train_tokens):,} tokens")
    print(f"  Val:   {len(val_tokens):,} tokens")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and tokenize dataset")
    parser.add_argument(
        "--dataset",
        default="wikitext_2",
        help="wikitext_103, wikitext_2, or a path to a text file",
    )
    parser.add_argument("--output", default="data", help="Output directory")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    if os.path.isfile(args.dataset):
        print(f"\nUsing local file: {args.dataset}")
        tokenize_file(args.dataset, args.output)
        return

    if args.dataset not in DATASETS:
        parser.error(
            f"Unknown dataset {args.dataset!r}. Available: "
            f"{', '.join(DATASETS)}; or provide a path to a text file"
        )

    dataset = DATASETS[args.dataset]
    print(f"\nDataset: {dataset['description']}")
    print(
        f"HuggingFace: {dataset['hf_repo']} "
        f"({dataset['hf_config']})"
    )
    raw_text_path = download_from_hf(
        dataset["hf_repo"], dataset["hf_config"], args.output
    )
    tokenize_file(raw_text_path, args.output)
    print(f"\n✓ Done. Data saved to: {args.output}/")


if __name__ == "__main__":
    main()
