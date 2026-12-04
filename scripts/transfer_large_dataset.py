"""Split a prepared dataset for upload and reconstruct it with hash checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
from typing import Any

try:
    from .prepare_large_dataset import validate_prepared_dataset
except ImportError:
    from prepare_large_dataset import validate_prepared_dataset


TRANSFER_FORMAT_VERSION = 1
DATASET_FILES = ("train.bin", "val.bin", "dataset.json")
COPY_BUFFER_SIZE = 8 * 1024**2


def _write_json_atomic(path: pathlib.Path, payload: dict[str, Any]) -> None:
    temporary_path = pathlib.Path(f"{path}.tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def pack_dataset(
    source_dir: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    part_size_bytes: int,
) -> pathlib.Path:
    """Split the three prepared files into independently checksummed parts."""
    if part_size_bytes < 1024**2:
        raise ValueError("part size must be at least 1 MiB")
    source_dir = pathlib.Path(source_dir)
    output_dir = pathlib.Path(output_dir)
    validate_prepared_dataset(source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Transfer output directory is not empty: {output_dir}")

    file_entries = []
    for filename in DATASET_FILES:
        source_path = source_dir / filename
        whole_digest = hashlib.sha256()
        parts = []
        total_size = 0
        with source_path.open("rb") as source:
            part_index = 0
            while True:
                first_chunk = source.read(min(COPY_BUFFER_SIZE, part_size_bytes))
                if not first_chunk:
                    break
                part_name = f"{filename}.part{part_index:03d}"
                part_path = output_dir / part_name
                part_digest = hashlib.sha256()
                part_size = 0
                with part_path.open("xb") as part:
                    chunk = first_chunk
                    while chunk:
                        part.write(chunk)
                        part_digest.update(chunk)
                        whole_digest.update(chunk)
                        part_size += len(chunk)
                        total_size += len(chunk)
                        remaining = part_size_bytes - part_size
                        if remaining <= 0:
                            break
                        chunk = source.read(min(COPY_BUFFER_SIZE, remaining))
                parts.append(
                    {
                        "name": part_name,
                        "size": part_size,
                        "sha256": part_digest.hexdigest(),
                    }
                )
                part_index += 1
        file_entries.append(
            {
                "name": filename,
                "size": total_size,
                "sha256": whole_digest.hexdigest(),
                "parts": parts,
            }
        )
        print(f"Packed {filename}: {total_size:,} bytes in {len(parts)} part(s)")

    manifest_path = output_dir / "transfer.json"
    _write_json_atomic(
        manifest_path,
        {
            "format_version": TRANSFER_FORMAT_VERSION,
            "part_size_bytes": part_size_bytes,
            "files": file_entries,
        },
    )
    return manifest_path


def _validate_transfer_name(name: Any) -> str:
    if not isinstance(name, str) or pathlib.PurePath(name).name != name:
        raise ValueError(f"Unsafe transfer file name: {name!r}")
    return name


def unpack_dataset(
    source_dir: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    *,
    force: bool = False,
) -> None:
    """Verify all parts and atomically publish reconstructed dataset files."""
    source_dir = pathlib.Path(source_dir)
    output_dir = pathlib.Path(output_dir)
    transfer_path = source_dir / "transfer.json"
    transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
    if transfer.get("format_version") != TRANSFER_FORMAT_VERSION:
        raise ValueError("Unsupported transfer manifest format_version")
    entries = transfer.get("files")
    if not isinstance(entries, list):
        raise ValueError("Transfer manifest files must be a list")
    if not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("Every transfer file entry must be an object")
    entry_names = {_validate_transfer_name(entry.get("name")) for entry in entries}
    if entry_names != set(DATASET_FILES):
        raise ValueError("Transfer manifest must contain exactly the dataset files")

    output_dir.mkdir(parents=True, exist_ok=True)
    if not force:
        existing = [name for name in DATASET_FILES if (output_dir / name).exists()]
        if existing:
            raise FileExistsError(
                "Output dataset files already exist; pass --force to replace: "
                + ", ".join(existing)
            )

    # Publish dataset.json last so an interrupted reconstruction is not reusable.
    entries.sort(key=lambda entry: entry.get("name") == "dataset.json")
    for entry in entries:
        filename = _validate_transfer_name(entry.get("name"))
        expected_size = entry.get("size")
        expected_hash = entry.get("sha256")
        parts = entry.get("parts")
        if not isinstance(expected_size, int) or expected_size < 0:
            raise ValueError(f"Invalid size for {filename}")
        if not isinstance(expected_hash, str) or not isinstance(parts, list):
            raise ValueError(f"Invalid hashes or parts for {filename}")

        output_path = output_dir / filename
        temporary_path = pathlib.Path(f"{output_path}.tmp")
        temporary_path.unlink(missing_ok=True)
        whole_digest = hashlib.sha256()
        written = 0
        try:
            with temporary_path.open("xb") as output:
                for part_index, part_entry in enumerate(parts):
                    if not isinstance(part_entry, dict):
                        raise ValueError(f"Invalid transfer part for {filename}")
                    expected_part_name = f"{filename}.part{part_index:03d}"
                    part_name = _validate_transfer_name(part_entry.get("name"))
                    if part_name != expected_part_name:
                        raise ValueError(
                            f"Expected transfer part {expected_part_name}, "
                            f"found {part_name}"
                        )
                    part_path = source_dir / part_name
                    part_digest = hashlib.sha256()
                    part_size = 0
                    with part_path.open("rb") as part:
                        while chunk := part.read(COPY_BUFFER_SIZE):
                            output.write(chunk)
                            part_digest.update(chunk)
                            whole_digest.update(chunk)
                            part_size += len(chunk)
                            written += len(chunk)
                    if part_size != part_entry.get("size"):
                        raise ValueError(f"Size mismatch for transfer part {part_name}")
                    if part_digest.hexdigest() != part_entry.get("sha256"):
                        raise ValueError(f"SHA-256 mismatch for transfer part {part_name}")
            if written != expected_size:
                raise ValueError(f"Size mismatch for reconstructed {filename}")
            if whole_digest.hexdigest() != expected_hash:
                raise ValueError(f"SHA-256 mismatch for reconstructed {filename}")
            os.replace(temporary_path, output_path)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
        print(f"Reconstructed {filename}: {written:,} bytes")

    validate_prepared_dataset(output_dir)
    print("Transferred dataset is complete and valid")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack or unpack prepared dataset")
    subparsers = parser.add_subparsers(dest="command", required=True)

    pack_parser = subparsers.add_parser("pack", help="Split files for upload")
    pack_parser.add_argument("--source", default="data-large")
    pack_parser.add_argument("--output", default="dataset-upload")
    pack_parser.add_argument("--part_size_mb", type=int, default=400)

    unpack_parser = subparsers.add_parser("unpack", help="Reconstruct uploaded files")
    unpack_parser.add_argument("--source", default="dataset-upload")
    unpack_parser.add_argument("--output", default="data-large")
    unpack_parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.command == "pack":
        manifest_path = pack_dataset(
            args.source,
            args.output,
            args.part_size_mb * 1024**2,
        )
        print(f"Upload every file in {manifest_path.parent}")
    else:
        unpack_dataset(args.source, args.output, force=args.force)


if __name__ == "__main__":
    main()
