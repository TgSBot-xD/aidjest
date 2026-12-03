"""Скачивание и токенизация датасета."""

import argparse
import os
import pathlib
import sys

import numpy as np

# Add project root to path (Windows/WSL-safe)
_project_root = str(pathlib.Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from data.dataset import load_tokenizer, save_binary_dataset

DATASETS = {
    "wikitext_103": {
        "hf_repo": "Salesforce/wikitext",
        "hf_config": "wikitext-103-v1",
        "name": "wikitext-103-v1",
        "description": "Wikipedia 103M tokens",
    },
    "wikitext_2": {
        "hf_repo": "Salesforce/wikitext",
        "hf_config": "wikitext-2-v1",
        "name": "wikitext-2-v1",
        "description": "Wikipedia 2M tokens (быстрый старт)",
    },
}


def _human_size(nbytes: int) -> str:
    """Человеко-читаемый размер файла."""
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def download_from_hf(hf_repo: str, hf_config: str, output_dir: str):
    """Скачать train split из HuggingFace и сохранить как текстовый файл."""
    from datasets import load_dataset

    cache_dir = os.path.join(output_dir, ".hf_cache")
    os.makedirs(cache_dir, exist_ok=True)

    print(f"  Loading from HuggingFace: {hf_repo} ({hf_config})")
    ds = load_dataset(hf_repo, name=hf_config, split="train", cache_dir=cache_dir)

    # Save as a single text file (one article per entry, separated by newlines)
    text_path = os.path.join(output_dir, "train_raw.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            text = example.get("text", "")
            if text:
                f.write(text)
                if i < len(ds) - 1:
                    f.write("\n\n")

    print(f"  Saved raw text: {text_path} ({_human_size(os.path.getsize(text_path))})")
    return text_path


def tokenize_file(input_path: str, output_dir: str, prefix: str = "train"):
    """Токенизировать текстовый файл и сохранить как бинарный."""
    print(f"\n  Tokenizing: {input_path}")
    tokenizer = load_tokenizer()

    with open(input_path, encoding="utf-8") as f:
        text = f.read()

    tokens = tokenizer.encode(text)
    tokens = np.array(tokens, dtype=np.uint16)

    # Split 90/10 train/val
    split = int(len(tokens) * 0.9)
    train_tokens = tokens[:split]
    val_tokens = tokens[split:]

    save_binary_dataset(train_tokens, os.path.join(output_dir, f"{prefix}_train.bin"))
    save_binary_dataset(val_tokens, os.path.join(output_dir, f"{prefix}_val.bin"))

    print(f"  Train: {len(train_tokens):,} tokens")
    print(f"  Val:   {len(val_tokens):,} tokens")


def main():
    parser = argparse.ArgumentParser(description="Download and tokenize dataset")
    parser.add_argument(
        "--dataset",
        type=str,
        default="wikitext_2",
        help="Dataset name (wikitext_103, wikitext_2) or path to text file",
    )
    parser.add_argument("--output", type=str, default="data", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Check if it's a file path
    if os.path.isfile(args.dataset):
        print(f"\nUsing local file: {args.dataset}")
        tokenize_file(args.dataset, args.output, prefix="custom")
        return

    # Check if it's a known dataset
    if args.dataset not in DATASETS:
        print(f"Unknown dataset: {args.dataset}")
        print(f"Available: {list(DATASETS.keys())}")
        print("Or provide a path to a .txt file")
        sys.exit(1)

    ds = DATASETS[args.dataset]
    print(f"\nDataset: {ds['description']}")
    print(f"HuggingFace: {ds['hf_repo']} ({ds['hf_config']})")

    # Download raw text from HuggingFace
    raw_text_path = download_from_hf(ds["hf_repo"], ds["hf_config"], args.output)

    # Tokenize
    tokenize_file(raw_text_path, args.output, prefix=ds["name"])
    print(f"\n✓ Done. Data saved to: {args.output}/")


if __name__ == "__main__":
    main()
