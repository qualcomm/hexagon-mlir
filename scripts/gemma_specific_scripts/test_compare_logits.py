"""Active-position comparison must exclude padded logits."""
import contextlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import compare_logits


class CompareLogitsTest(unittest.TestCase):
    def test_count_and_validation(self):
        mask = compare_logits.active_token_mask(2, 4, count=2)
        np.testing.assert_array_equal(mask, [[0, 0, 1, 1], [0, 0, 1, 1]])
        self.assertIsNone(compare_logits.active_token_mask(1, 4))
        for count in (0, 5):
            with self.assertRaises(ValueError):
                compare_logits.active_token_mask(1, 4, count=count)

    def test_invalid_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.npy"
            for values in ([0, 0, 0, 0], [1, 2, 0, 0], [1, 0]):
                np.save(path, values)
                with self.assertRaises(ValueError):
                    compare_logits.active_token_mask(1, 4, mask_path=path)

    def test_masked_cli_and_last_active_position(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            ref = np.array([[[1, 0], [0, 1], [1, 1], [1, 0]]], dtype=np.float32)
            new = ref.copy()
            new[0, 0] *= -1
            new[0, 3] *= -1
            ref.tofile(directory / "ref.raw")
            with (directory / "dsp.raw").open("wb") as stream:
                stream.write(struct.pack("=Iq3q", 2, 3, 1, 4, 2))
                stream.write(new.tobytes())
            np.save(directory / "mask.npy", [[0, 1, 1, 0]])
            argv = ["compare_logits.py", str(directory / "ref.raw"),
                    str(directory / "dsp.raw"), "--seq-len", "4", "--top-k", "1",
                    "--attention-mask", str(directory / "mask.npy")]
            output = io.StringIO()
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
                compare_logits.main()
            text = output.getvalue()
            self.assertIn("last-token logits (position 2)", text)
            self.assertIn("active-token cosine similarity: 1.00000000", text)
            self.assertIn("Active-position summary", text)
            self.assertNotIn("Full-sequence summary", text)

    def test_cosine_flattens_and_uses_fp64(self):
        values = np.full((2, 3), 1e20, dtype=np.float32)
        self.assertAlmostEqual(compare_logits.cosine_similarity(values, values), 1)


if __name__ == "__main__":
    unittest.main()
