"""Offline controls. No downloads or CUDA calls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import gpu
import projection as p


class ProjectionTests(unittest.TestCase):
    def test_input_bytes(self):
        data, scales = p.activations()
        self.assertEqual(len(data), 9 * 8192)
        self.assertEqual(sum(x != 0 for x in data), 20)
        self.assertFalse(any(data[:8192]))
        self.assertEqual(data[5 * 8192 + 2047], 0xB8)
        self.assertEqual(scales[5 * 256 + 63:5 * 256 + 65], bytes([128, 126]))

    def test_float8(self):
        self.assertEqual(p.e4m3(1), 2**-9)
        self.assertEqual(p.e4m3(8), 2**-6)
        self.assertEqual(p.e4m3(0x38), 1)
        self.assertEqual(p.e4m3(0xFE), -448)
        for invalid in (-1, 0x7F, 0xFF, 256):
            with self.assertRaises(ValueError):
                p.e4m3(invalid)

    def test_rounding(self):
        self.assertEqual(p.bf16(1 + 2**-8), 0x3F80)
        self.assertEqual(p.bf16(1 + 3 * 2**-8), 0x3F82)
        self.assertEqual(p.bf16(-1 - 3 * 2**-8), 0xBF82)
        self.assertEqual(p.f32(1 + 2**-24), 1)

    def test_one_bit_is_visible(self):
        original = bytes(gpu.OUTPUT)
        self.assertEqual(p.compare(original, original), 0)
        self.assertEqual(p.compare(original, original[:-1] + b"\x80"), 1)
        with self.assertRaises(ValueError):
            p.compare(original, original[:-2])

    def test_tail_and_nonfinite(self):
        data = bytes(gpu.OUTPUT) + gpu.PADDING
        self.assertEqual(gpu.validate_output(data), bytes(gpu.OUTPUT))
        for altered in (data[:-1] + b"\x00", b"\x80\x7f" + data[2:], b"\xff\xff" + data[2:]):
            with self.assertRaises(ValueError):
                gpu.validate_output(altered)

    def test_unexpected_library(self):
        with tempfile.TemporaryDirectory() as directory, patch("gpu.ct.CDLL") as load:
            path = Path(directory) / "different.so"
            path.write_bytes(b"unexpected")
            with self.assertRaises(ValueError):
                gpu.project(path, b"", b"", b"", b"")
            with self.assertRaises(ValueError):
                p.check_digest("lib", path.read_bytes())
            load.assert_not_called()

    def test_ranges(self):
        with patch("projection.urlopen") as opening:
            for interval in ((0, 0), (-1, 10), (0, p.TOTAL_BYTES)):
                with self.assertRaises(ValueError):
                    p.byte_range(*interval)
            opening.assert_not_called()
            response = MagicMock(status=200, url=p.URL)
            opening.return_value.__enter__.return_value = response
            with self.assertRaises(ValueError):
                p.byte_range(0, 8)
            response.read.assert_not_called()
            response.status = 206
            response.getheader.return_value = f"bytes 0-7/{p.TOTAL_BYTES}"
            response.read.return_value = bytes(7)
            with self.assertRaises(ValueError):
                p.byte_range(0, 8)
            response.read.return_value = bytes(8)
            self.assertEqual(p.byte_range(0, 8), bytes(8))


if __name__ == "__main__":
    unittest.main()
