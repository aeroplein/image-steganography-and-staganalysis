import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data import load_tiles
from embed import embed_hugo, embed_lsb
from evaluate import evaluate, swap_pairs
from features import spam686


def textured(seed=0):
    return np.random.default_rng(seed).integers(20, 236, (256, 256)).astype(np.uint8)


@pytest.mark.parametrize("alpha", [0.1, 0.4])
def test_lsb_replacement_touches_only_lsb_at_expected_rate(alpha):
    cover = textured()
    original = cover.copy()
    stego = embed_lsb(cover, alpha, seed=1)
    assert np.array_equal(cover, original)
    assert np.array_equal(stego >> 1, cover >> 1)
    assert np.mean(stego != cover) == pytest.approx(alpha / 2, abs=0.01)
    assert np.array_equal(stego, embed_lsb(cover, alpha, seed=1))
    assert not np.array_equal(stego, embed_lsb(cover, alpha, seed=2))


def test_hugo_is_plus_minus_one_and_grows_with_payload():
    cover = textured()
    low, high = embed_hugo(cover, 0.1, seed=1), embed_hugo(cover, 0.4, seed=1)
    assert np.abs(high.astype(int) - cover).max() == 1
    assert 0 < np.mean(low != cover) < np.mean(high != cover)
    assert np.array_equal(high, embed_hugo(cover, 0.4, seed=1))


def test_tiles_are_grayscale_256_and_keep_their_source(tmp_path):
    from PIL import Image
    Image.fromarray(np.zeros((512, 768, 3), np.uint8)).save(tmp_path / "a_clean.tiff")
    Image.fromarray(np.zeros((256, 256), np.uint8)).save(tmp_path / "b_clean.tiff")
    tiles, sources = load_tiles(str(tmp_path))
    assert [t.shape for t in tiles] == [(256, 256)] * 7
    assert sources == ["a"] * 6 + ["b"]


def test_spam_has_686_features_and_uses_the_residual_direction():
    assert spam686(textured()).shape == (686,)
    # Horizontal stripes and their transpose must give the same features: that
    # only holds if every transition follows the direction of its own residual.
    stripes = np.tile(np.array([[10], [11]], np.uint8), (128, 256))
    np.testing.assert_allclose(spam686(stripes), spam686(stripes.T))


def test_evaluate_finds_signal_and_control_does_not():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 3)
    cover = rng.normal(size=(120, 5))
    stego = cover + 3.0
    good = evaluate(cover, stego, groups, "lda", repeats=2)
    assert good["auc"] > 0.95 and good["p_e"] < 0.1
    assert good["ci_low"] <= good["auc"] <= good["ci_high"] + 1e-9
    stego = cover + rng.normal(size=cover.shape) * 0.01 + 3.0
    null = evaluate(*swap_pairs(cover, stego, seed=0), groups, "lda", repeats=2)
    assert 0.3 < null["auc"] < 0.7
