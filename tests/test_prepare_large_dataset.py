import struct
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_large_dataset import (
    AtomicBintWriter,
    bint_token_count,
    write_streamed_split,
)


class FakeEncoder:
    def encode_batch(self, texts, num_threads):
        del num_threads
        return [[len(word) for word in text.split()] for text in texts]


def read_tokens(path: Path) -> list[int]:
    payload = path.read_bytes()
    count = struct.unpack(">I", payload[4:8])[0]
    return list(struct.unpack(f"<{count}H", payload[8:]))


class LargeDatasetPreparationTests(unittest.TestCase):
    def test_atomic_writer_publishes_valid_bint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.bin"
            with AtomicBintWriter(path) as writer:
                writer.write([1, 2, 3], max_tokens=10)

            self.assertEqual(bint_token_count(path), 3)
            self.assertEqual(read_tokens(path), [1, 2, 3])

    def test_failure_does_not_publish_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.bin"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with AtomicBintWriter(path) as writer:
                    writer.write([1, 2, 3], max_tokens=10)
                    raise RuntimeError("interrupted")

            self.assertFalse(path.exists())
            self.assertFalse(Path(f"{path}.tmp").exists())

    def test_streaming_mix_adds_separator_and_honors_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "prefix.bin"
            output = Path(directory) / "mixed.bin"
            with AtomicBintWriter(prefix) as writer:
                writer.write([10, 11], max_tokens=10)

            records = [
                {"text": "aa bbb"},
                {"text": "cccc ddddd"},
            ]
            count = write_streamed_split(
                records,
                output,
                FakeEncoder(),
                eos_id=99,
                max_tokens=8,
                prefix_bint=prefix,
                encode_batch_size=2,
                progress_tokens=100,
            )

            self.assertEqual(count, 8)
            self.assertEqual(read_tokens(output), [10, 11, 99, 2, 3, 99, 4, 5])

    def test_stream_without_prefix_is_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "validation.bin"
            count = write_streamed_split(
                [{"text": "aa bbb"}],
                output,
                FakeEncoder(),
                eos_id=99,
                max_tokens=10,
                progress_tokens=100,
            )

            self.assertEqual(count, 3)
            self.assertEqual(read_tokens(output), [2, 3, 99])


if __name__ == "__main__":
    unittest.main()
