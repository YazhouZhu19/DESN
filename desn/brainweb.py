"""Strict BrainWeb input handling for the DESN experiment, Figs. 9–11."""

import gzip
import hashlib
import math
from pathlib import Path
import shutil
import tempfile
import urllib.parse
import urllib.request

import numpy as np

MODALITIES = ("T1", "T2", "PD")
# Inferred by matching the panels, not specified as volume indices in the text.
SLICES = (9, 29, 49, 79)
SHAPE = (181, 217, 181)  # z, y, x in the unsigned-byte export
SIGMA = 15.0
SHA256 = {
    "T1": "2f729426296a1ac37148e8dac3e2cdbed98e97c50e32a9458c844146b1036983",
    "T2": "526ccce63e4add37223b7912dfe3a428c79d104af9cb1f126e9f1638494f0d80",
    "PD": "c14a2edbec951e36d6de52fbc749f287cec3e32421957dd3edc5e334fb51d42d",
}
# Center the 217 x 181 field on the 256 x 256 canvas of Fig. 1.
PAD = ((19, 20), (37, 38))


def source_url(modality):
    if modality not in MODALITIES:
        raise ValueError("Expected T1, T2 or PD")
    query = urllib.parse.urlencode({
        "do_download_alias": modality + " ICBM normal 1mm pn0 rf0",
        "format_value": "raw_byte",
        "zip_value": "gnuzip",
        "download_for_real": "[Start download!]",
    })
    return "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?" + query


def _verified(path, modality):
    # Hash the raw bytes: gzip headers may change across downloads.
    with gzip.open(path, "rb") as stream:
        raw = stream.read(int(np.prod(SHAPE)) + 1)
    if hashlib.sha256(raw).hexdigest() != SHA256[modality]:
        raise ValueError("Unexpected BrainWeb data in %s. Check the modality and export." % path)
    return np.frombuffer(raw, np.uint8).reshape(SHAPE)


def load_volume(root, modality):
    if modality not in MODALITIES:
        raise ValueError("Expected T1, T2 or PD")
    return _verified(Path(root) / (modality + ".rawb.gz"), modality)


def fetch(root, modality):
    """Verify existing data or download and verify before installing the file."""
    url = source_url(modality)
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    path = root / (modality + ".rawb.gz")
    if path.exists():
        _verified(path, modality)
        return path
    with tempfile.TemporaryDirectory(dir=str(root)) as work:
        partial = Path(work) / "download.gz"
        with urllib.request.urlopen(url, timeout=600) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        _verified(partial, modality)
        partial.replace(path)
    return path


def noise_field():
    """Candidate common noise pattern inferred from Fig. 9–11 residuals.

    Park–Miller uniforms, polar normal transform (first component only)
    and column-major filling. This is a reconstruction, not a stated seed.
    """
    state = 1144108930
    modulus = 2147483647

    def draw():
        nonlocal state
        state = (16807 * state) % modulus
        return 2 * (state / modulus) - 1

    def normals():
        while True:
            a, b = draw(), draw()
            radius2 = a * a + b * b
            if 0 < radius2 < 1:
                yield a * math.sqrt(-2 * math.log(radius2) / radius2)

    size = SHAPE[1] * SHAPE[2]
    return np.fromiter(normals(), np.float64, count=size).reshape(SHAPE[1:], order="F")


def slice_pair(volume, z):
    """Return the clean evaluation reference and simulated noisy target, both native size."""
    if volume.shape != SHAPE or volume.dtype != np.uint8 or z not in SLICES:
        raise ValueError("Expected a BrainWeb byte volume and a matched axial slice")
    clean = volume[z, ::-1, :].astype(np.float32)
    noisy = np.clip(clean + SIGMA * noise_field(), 0, 255).astype(np.float32)
    return clean / 255.0, noisy / 255.0


def canvas(noisy):
    if noisy.shape != SHAPE[1:]:
        raise ValueError("Expected a 217 x 181 noisy image")
    return np.pad(noisy, PAD, mode="constant")[None, :, :, None]


def crop(output):
    if output.shape != (1, 256, 256, 1):
        raise ValueError("Expected one 256 x 256 DESN output")
    (top, bottom), (left, right) = PAD
    return output[0, top:-bottom, left:-right, 0]
