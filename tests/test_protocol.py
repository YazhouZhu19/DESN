import argparse
import csv
import gzip
from pathlib import Path
import tempfile
import unittest

import numpy as np

from desn.__main__ import _plan
from desn.brainweb import (
    MODALITIES, SHA256, SHAPE, SIGMA, SLICES, canvas, crop, fetch, load_volume, noise_field, slice_pair,
)
from desn.experiment import BETAS, LR, STEPS
from desn.objective import WEIGHT


class ProtocolTests(unittest.TestCase):
    def test_experiment_grid(self):
        self.assertEqual((STEPS, LR, BETAS, WEIGHT, SIGMA), (50000, 1e-5, (.9, .999), .1, 15))
        self.assertEqual(SLICES, (9, 29, 49, 79))
        benchmark = _plan(argparse.Namespace(command="benchmark"))
        ablate = _plan(argparse.Namespace(command="ablate"))
        self.assertEqual(benchmark, [(m, i, "desn") for m in ("T1", "T2", "PD") for i in range(1, 5)])
        self.assertEqual(ablate, [(m, 2, v) for m in MODALITIES for v in ("mse", "mse-ssim", "desn")])

    def test_reject_substitute_even_at_expected_size(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "T1.rawb.gz"
            with gzip.open(path, "wb") as f:
                f.write(bytes(int(np.prod(SHAPE))))
            with self.assertRaisesRegex(ValueError, "Unexpected BrainWeb"):
                fetch(root, "T1")
            with self.assertRaises(ValueError):
                load_volume(root, "FLAIR")

    def test_inferred_noise_orientation(self):
        sample = noise_field()
        np.testing.assert_allclose(sample[:4, 0], [1.16495351, .62683908, .07508015, .35160690])
        self.assertAlmostEqual(sample[0, 1], -.97358455433)
        self.assertAlmostEqual(sample[-1, -1], 1.36986813432)
        self.assertAlmostEqual(sample.std(), 1.004625496)

    def test_y_orientation_noise_and_field_of_view(self):
        # A constant array with a marker is a unit-test fixture only.
        volume = np.full(SHAPE, 128, dtype=np.uint8)
        volume[29, 0, 7] = 255
        clean, noisy = slice_pair(volume, 29)
        self.assertEqual(clean[-1, 7], 1.0)
        self.assertAlmostEqual(float(clean[0, 7]), 128 / 255)
        self.assertAlmostEqual(float((noisy - clean).std() * 255), 15.0, delta=.15)
        np.testing.assert_array_equal(noisy, slice_pair(volume, 29)[1])
        self.assertEqual(canvas(noisy).shape, (1, 256, 256, 1))
        np.testing.assert_array_equal(crop(canvas(noisy)), noisy)
        with self.assertRaises(ValueError):
            slice_pair(volume, 30)

    def test_published_table_layout(self):
        with (Path(__file__).resolve().parents[1] / "docs/published.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 60)
        for m in MODALITIES:
            for method in ("NLM", "BM3D", "DIP", "DESN"):
                group = [r for r in rows if r["modality"] == m and r["method"] == method]
                self.assertEqual([r["slice"] for r in group], ["1", "2", "3", "4", "Average"])
                for metric in ("psnr", "ssim", "ie", "ag"):
                    mean = np.mean([float(r[metric]) for r in group[:4]])
                    self.assertAlmostEqual(mean, float(group[-1][metric]), delta=.0001)

    @unittest.skipUnless(Path("data/brainweb/T1.rawb.gz").is_file(), "run python -m desn fetch first")
    def test_local_brainweb(self):
        for modality in SHA256:
            volume = load_volume("data/brainweb", modality)
            for z in SLICES:
                clean, noisy = slice_pair(volume, z)
                self.assertTrue((clean != noisy).any())
                np.testing.assert_array_equal(np.rint(clean * 255), volume[z, ::-1, :])
