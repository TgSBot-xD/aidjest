import os
import struct
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from config import DataConfig
from data.dataset import BinDataset, ChunkedDataset, save_binary_dataset


class DatasetTests(unittest.TestCase):
    def test_binary_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "tokens.bin")
            expected = np.array([0, 1, 50_256], dtype=np.int64)
            save_binary_dataset(expected, path)
            actual = BinDataset(directory, "tokens.bin", DataConfig()).data
            np.testing.assert_array_equal(actual, expected)

    def test_corrupted_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "tokens.bin")
            with open(path, "wb") as file:
                file.write(b"BINT")
                file.write(struct.pack(">I", 2))
                file.write(struct.pack("<H", 1))
            with self.assertRaisesRegex(ValueError, "Corrupted data file"):
                BinDataset(directory, "tokens.bin", DataConfig())

    def test_chunks_include_next_token_target(self):
        dataset = SimpleNamespace(data=np.arange(10, dtype=np.uint16))
        chunks = ChunkedDataset(dataset, seq_len=4)
        self.assertEqual(len(chunks), 2)
        np.testing.assert_array_equal(chunks[0], np.arange(5))
        np.testing.assert_array_equal(chunks[1], np.arange(4, 9))


if __name__ == "__main__":
    unittest.main()
