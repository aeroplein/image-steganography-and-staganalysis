"""BOSSbase 1.01: download, resize, embed HUGO once and cache the arrays."""
import glob
import os
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from conseal import hugo
from PIL import Image

URL = "https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip"


def download(work):
    """Fetch and unpack BOSSbase into work/boss unless it is already there."""
    folder = os.path.join(work, "boss")
    if glob.glob(os.path.join(folder, "**", "*.pgm"), recursive=True):
        return folder
    os.makedirs(folder, exist_ok=True)
    archive = os.path.join(work, "BOSSbase_1.01.zip")
    if not os.path.exists(archive):
        print(f"downloading {URL} (about 1.7 GB) ...", flush=True)
        urllib.request.urlretrieve(URL, archive + ".part")
        os.replace(archive + ".part", archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(folder)
    return folder


def _one(job):
    path, alpha, size, seed = job
    image = Image.open(path).convert("L")
    if image.size != (size, size):
        image = image.resize((size, size), Image.BICUBIC)
    cover = np.asarray(image, dtype=np.uint8)
    return cover, hugo.simulate_single_channel(cover, alpha, seed=seed)


def prepare(source, cache, alpha, size=256, workers=None):
    """Return (cover, stego) uint8 arrays of shape (n, size, size)."""
    paths = sorted(glob.glob(os.path.join(source, "**", "*.pgm"), recursive=True),
                   key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    if not paths:
        raise FileNotFoundError(f"no .pgm images under {source}")
    os.makedirs(cache, exist_ok=True)
    name = os.path.join(cache, f"hugo_{alpha}_{size}_{len(paths)}.npz")
    if not os.path.exists(name):
        print(f"embedding HUGO {alpha} bpp into {len(paths)} images ...", flush=True)
        jobs = [(p, alpha, size, i + 1) for i, p in enumerate(paths)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(_one, jobs, chunksize=16))
        cover, stego = (np.stack(side) for side in zip(*pairs))
        np.savez(name + ".part.npz", cover=cover, stego=stego)
        os.replace(name + ".part.npz", name)
    data = np.load(name)
    return data["cover"], data["stego"]


def split(count, seed=0):
    """40% train, 10% validation, 50% test, by image."""
    order = np.random.default_rng(seed).permutation(count)
    a, b = int(0.4 * count), int(0.5 * count)
    return order[:a], order[a:b], order[b:]
