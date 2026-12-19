"""Exercise checkpoint identity and continuation using a real BrainWeb observation."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from desn.brainweb import load_volume, slice_pair
from desn.experiment import fit


@unittest.skipUnless(Path("data/brainweb/T1.rawb.gz").is_file(), "run python -m desn fetch first")
class FitTest(unittest.TestCase):
    def test_restart_matches_uninterrupted_fit(self):
        _, noisy = slice_pair(load_volume("data/brainweb", "T1"), 29)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "restart"

            def run(target, count, seed=42):
                return fit(noisy, target, count, seed, "desn", "linear")

            run(folder, 1)
            with self.assertRaisesRegex(ValueError, "Different run"):
                run(folder, 2, seed=7)
            resumed = run(folder, 2)
            direct = run(root / "direct", 2)
            np.testing.assert_allclose(resumed, direct, atol=2e-5, rtol=1e-5)
            (folder / "config.json").rename(root / "moved.json")
            with self.assertRaisesRegex(ValueError, "config.json"):
                run(folder, 3)
