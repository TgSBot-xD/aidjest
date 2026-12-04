"""Validate a locally prepared dataset after transferring it to the VDS."""

import argparse

try:
    from .prepare_large_dataset import validate_prepared_dataset
except ImportError:
    from prepare_large_dataset import validate_prepared_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate prepared BINT data")
    parser.add_argument("--data_dir", default="data-large")
    parser.add_argument(
        "--skip_hashes",
        action="store_true",
        help="Only validate structure and counts; not recommended after transfer",
    )
    args = parser.parse_args()

    manifest = validate_prepared_dataset(
        args.data_dir,
        verify_hashes=not args.skip_hashes,
    )
    print(
        "Prepared dataset is valid: "
        f"train={manifest['train_tokens']:,}, "
        f"val={manifest['val_tokens']:,}, tokenizer={manifest['tokenizer']}"
    )


if __name__ == "__main__":
    main()
