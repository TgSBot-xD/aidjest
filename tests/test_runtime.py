import unittest

from runtime import resolve_device


class RuntimeTests(unittest.TestCase):
    def test_cpu_device_is_resolved_without_optional_backend(self):
        device, backend = resolve_device("cpu")
        self.assertEqual(device.type, "cpu")
        self.assertEqual(backend, "cpu")

    def test_unknown_device_is_rejected(self):
        with self.assertRaises((ValueError, RuntimeError)):
            resolve_device("not-a-device")


if __name__ == "__main__":
    unittest.main()
