import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(__file__))

from boss_data import prepare, split
from srnet import SRNet
from train_srnet import augment, main, p_error


def fake_boss(folder, count=40):
    from PIL import Image
    folder.mkdir()
    rng = np.random.default_rng(0)
    for i in range(1, count + 1):
        Image.fromarray(rng.integers(20, 236, (64, 64)).astype(np.uint8)).save(folder / f"{i}.pgm")
    return str(folder)


def test_split_is_disjoint_fixed_and_follows_the_usual_proportions():
    train, val, test = split(10000, seed=0)
    assert (len(train), len(val), len(test)) == (4000, 1000, 5000)
    assert len(set(train) | set(val) | set(test)) == 10000
    assert np.array_equal(split(10000, seed=0)[2], test)


def test_prepare_resizes_embeds_and_reuses_its_cache(tmp_path):
    source = fake_boss(tmp_path / "boss", 6)
    cover, stego = prepare(source, str(tmp_path / "cache"), alpha=0.4, size=32, workers=1)
    assert cover.shape == stego.shape == (6, 32, 32)
    assert np.abs(cover.astype(int) - stego).max() == 1
    assert np.array_equal(prepare(source, str(tmp_path / "cache"), 0.4, 32, 1)[1], stego)


def test_prepare_reads_a_zip_without_unpacking_and_later_needs_no_images(tmp_path):
    import zipfile
    source = fake_boss(tmp_path / "boss", 4)
    archive = str(tmp_path / "BOSSbase.zip")
    with zipfile.ZipFile(archive, "w") as z:
        for i in range(1, 5):
            z.write(os.path.join(source, f"{i}.pgm"), f"BOSSbase_1.01/{i}.pgm")
    cache = str(tmp_path / "cache")
    cover, _ = prepare(archive, cache, 0.4, 32, 1)
    assert np.array_equal(cover, prepare(source, str(tmp_path / "other"), 0.4, 32, 1)[0])
    assert not list(tmp_path.glob("**/BOSSbase_1.01"))

    # another payload reuses the cached covers: no images needed any more
    os.remove(archive)
    again, stego = prepare(None, cache, 1.0, 32, 1)
    assert np.array_equal(again, cover)
    assert not np.array_equal(stego, cover)


def test_augmentation_treats_cover_and_stego_of_a_pair_identically():
    cover = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 1, 4, 4)
    a, b = augment(cover, cover + 1000, torch.Generator().manual_seed(0))
    assert torch.equal(b - a, torch.full_like(a, 1000))
    assert not torch.equal(a, cover)


def test_network_returns_two_logits_per_image_and_keeps_full_resolution_early():
    model = SRNet()
    assert model(torch.zeros(2, 1, 64, 64)).shape == (2, 2)
    assert model.noise(torch.zeros(2, 1, 64, 64)).shape[-2:] == (64, 64)


def test_p_error_is_zero_for_separable_and_half_for_identical_scores():
    assert p_error(np.array([0.1, 0.2]), np.array([0.8, 0.9])) == 0
    assert p_error(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.5


def test_training_runs_end_to_end_and_resumes(tmp_path):
    source = fake_boss(tmp_path / "boss", 20)
    args = ["--boss-dir", source, "--work", str(tmp_path / "work"), "--size", "32",
            "--device", "cpu", "--batch-pairs", "2", "--workers", "1"]
    first = main(args + ["--epochs", "1"])
    assert 0 <= first["p_e"] <= 0.5 and 0 <= first["auc"] <= 1
    assert main(args + ["--epochs", "2"])["epochs_done"] == 2


def test_parallel_workers_can_read_the_same_zip(tmp_path):
    import zipfile
    source = fake_boss(tmp_path / "boss", 200)
    archive = str(tmp_path / "BOSSbase.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for i in range(1, 201):
            z.write(os.path.join(source, f"{i}.pgm"), f"{i}.pgm")
    cover, _ = prepare(archive, str(tmp_path / "cache"), 0.4, 64, workers=4)
    assert cover.shape == (200, 64, 64)


def test_embedding_workers_do_not_load_torch():
    # Windows starts each worker by re-running the main script like this; torch
    # there means one copy of the CUDA libraries per CPU core (WinError 1455).
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_srnet.py")
    code = ("import runpy, sys\n"
            f"runpy.run_path({script!r}, run_name='__mp_main__')\n"
            "import boss_data\n"
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
