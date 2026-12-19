"""Check the inferred BrainWeb indices against the published PDF, Figs. 6–11.

The PDF panels are only used for matching. No images are saved or used for fitting.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desn.brainweb import MODALITIES, SLICES, load_volume, slice_pair


# (Figure, one-based PDF page, first column (a) XObject number).
# Figs. 9–11 have four consecutive rows. Figs. 6–8 include the red ROI border.
PANELS = {
    "T1": ((6, 8, 8), (9, 9, 38)),
    "T2": ((7, 8, 18), (10, 10, 62)),
    "PD": ((8, 9, 28), (11, 11, 86)),
}
FLIPS = {"none": (1, 1), "ud": (-1, 1), "lr": (1, -1), "both": (-1, -1)}


def normalize(images):
    """Center and normalize each plane so a dot product gives Pearson r."""
    planes = images.astype(np.float64).reshape(len(images), -1)
    planes -= planes.mean(axis=1, keepdims=True)
    return planes / np.maximum(np.linalg.norm(planes, axis=1, keepdims=True), 1e-12)


def residual_correlation(images, first, offset, volume, z):
    """Compare panel (b) minus (a) with the independently simulated residual."""
    clean, noisy = slice_pair(volume, z)
    size = clean.shape[::-1]
    keep = np.ones(clean.shape, dtype=bool)
    panels = []
    for idx in (first, first + offset):
        image = images[f"/Im{idx}"].image
        rgb = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BICUBIC))
        keep &= np.ptp(rgb, axis=-1) <= 12  # exclude colored ROI outlines
        gray = image.convert("L").resize(size, Image.Resampling.BICUBIC)
        panels.append(np.asarray(gray, dtype=float))
    return np.corrcoef((panels[1] - panels[0])[keep], (noisy - clean)[keep])[0, 1]


def check(pdf, data, modality):
    volume = load_volume(data, modality)
    _, height, width = volume.shape
    planes = normalize(volume)
    panels, labels = [], []
    for figure, page, first in PANELS[modality]:
        for row, z in enumerate((29,) if figure < 9 else SLICES):
            name = f"/Im{first + row}"
            try:
                image = pdf.pages[page - 1].images[name].image
            except KeyError:
                sys.exit(f"Missing {name} on page {page}. Use the original published PDF.")
            sample = image.convert("L").resize((width, height), Image.Resampling.BILINEAR)
            panels.append(np.asarray(sample))
            noise_r = residual_correlation(
                pdf.pages[page - 1].images, first + row, 2 if figure < 9 else 4, volume, z
            )
            labels.append((figure, row + 1, z, noise_r))

    # Flipping the panel is equivalent to flipping every candidate slice.
    refs = np.stack(panels)
    scores = np.stack(
        [normalize(refs[:, ::dy, ::dx]) @ planes.T for dy, dx in FLIPS.values()], axis=1
    )
    orientations = tuple(FLIPS)
    passed = True
    for (figure, row, expected, noise_r), candidates in zip(labels, scores):
        best, second = np.argsort(candidates.ravel())[-2:][::-1]
        flip, z = divmod(int(best), len(volume))
        alt_flip, alt_z = divmod(int(second), len(volume))
        r, alt_r = candidates.flat[best], candidates.flat[second]
        orientation = orientations[flip]
        match = z == expected and orientation == "ud" and r > alt_r and r > 0.98
        passed &= bool(match)
        print(f"{modality} {figure:>3} {row:>3} {z:>3} {orientation:>4} {r:.6f} "
              f"{alt_z:>4} {orientations[alt_flip]:>5} {alt_r:.6f} {r-alt_r:.6f} "
              f"{noise_r:>9.6f} {'OK' if match else 'FAIL'}")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="14-page published DESN article")
    parser.add_argument("--data", type=Path, default=Path("data/brainweb"))
    args = parser.parse_args()
    pdf = PdfReader(str(args.pdf))
    if len(pdf.pages) != 14:
        parser.error("Expected the published version, pp. 97–110.")
    print("MR fig row   z flip        r altZ  flip2       r2    delta   noise_r slice")
    results = [check(pdf, args.data, modality) for modality in MODALITIES]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
