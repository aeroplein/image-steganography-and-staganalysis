import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from embed import embed_lsb
from lsb_detectors import sample_pairs, sequential_weighted_stego, weighted_stego


def smooth_photo(seed=0):
    """Smooth gradient plus mild sensor noise: an easy, natural-like cover."""
    y, x = np.mgrid[0:512, 0:512]
    noise = np.random.default_rng(seed).normal(0, 1.5, x.shape)
    return np.clip(60 + x / 5 + y / 7 + noise, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("detector", [weighted_stego, sample_pairs])
@pytest.mark.parametrize("payload", [0.0, 0.2, 0.4])
def test_detector_estimates_the_lsb_payload(detector, payload):
    image = smooth_photo()
    if payload:
        image = embed_lsb(image, payload, seed=1)
    assert detector(image) == pytest.approx(payload, abs=0.06)


@pytest.mark.parametrize("detector", [weighted_stego, sample_pairs])
def test_detector_handles_a_flat_image(detector):
    assert np.isfinite(detector(np.full((64, 64), 128, np.uint8)))


@pytest.mark.parametrize("length", [0, 2_000, 20_000, 100_000])
def test_sequential_ws_finds_the_message_length(length):
    stego = smooth_photo().ravel().copy()
    bits = np.random.default_rng(3).integers(0, 2, length, dtype=np.uint8)
    stego[:length] = (stego[:length] & 0xFE) | bits
    estimate = sequential_weighted_stego(stego.reshape(512, 512))
    assert estimate == pytest.approx(length, abs=300)
