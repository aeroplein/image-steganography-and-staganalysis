"""BOSSbase 1.01: download, resize, embed HUGO once and cache the arrays."""
import functools
import glob
import io
import os
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from conseal import hugo
from PIL import Image

URL = "https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip"


def download(work):
    """Fetch the BOSSbase zip into work/ unless it is already there."""
    os.makedirs(work, exist_ok=True)
    archive = os.path.join(work, "BOSSbase_1.01.zip")
    if not os.path.exists(archive):
        print(f"downloading {URL} (about 1.7 GB) ...", flush=True)
        urllib.request.urlretrieve(URL, archive + ".part")
        os.replace(archive + ".part", archive)
    return archive


@functools.lru_cache(maxsize=None)
def _archive(path):  # one handle per worker process
    return zipfile.ZipFile(path)


def _names(source):
    """The .pgm files of a folder or a zip, in numeric order."""
    if os.path.isdir(source):
        names = glob.glob(os.path.join(source, "**", "*.pgm"), recursive=True)
    else:
        # not through _archive: an open handle must never be inherited by workers
        with zipfile.ZipFile(source) as z:
            names = [n for n in z.namelist() if n.endswith(".pgm")]
    return sorted(names, key=lambda n: int(os.path.splitext(os.path.basename(n))[0]))


def _cover(source, name, size):
    """Read one image (straight from the zip, nothing is unpacked) and resize."""
    handle = name if os.path.isdir(source) else io.BytesIO(_archive(source).read(name))
    image = Image.open(handle).convert("L")
    if image.size != (size, size):
        image = image.resize((size, size), Image.BICUBIC)
    return np.asarray(image, dtype=np.uint8)


def _one(job):
    source, item, alpha, size, seed = job
    cover = item if source is None else _cover(source, item, size)
    return cover, hugo.simulate_single_channel(cover, alpha, seed=seed)


def cached_covers(cache, size):
    """Covers saved by an earlier run at this size, or None."""
    found = sorted(glob.glob(os.path.join(cache, f"hugo_*_{size}.npz")))
    return np.load(found[0])["cover"] if found else None


def prepare(source, cache, alpha, size=256, workers=None):
    """Return (cover, stego) uint8 arrays of shape (n, size, size).

    source is a folder of .pgm files or the BOSSbase zip. It may be None when
    an earlier run has already cached the covers.
    """
    os.makedirs(cache, exist_ok=True)
    name = os.path.join(cache, f"hugo_{alpha}_{size}.npz")
    if not os.path.exists(name):
        items = cached_covers(cache, size)
        if items is not None:
            source = None
        else:
            items = _names(source)
            if not items:
                raise FileNotFoundError(f"no .pgm images in {source}")
        print(f"embedding HUGO {alpha} bpp into {len(items)} images ...", flush=True)
        jobs = [(source, item, alpha, size, i + 1) for i, item in enumerate(items)]
        # filled as results arrive, so the images are not held in memory twice
        cover = np.empty((len(items), size, size), dtype=np.uint8)
        stego = np.empty_like(cover)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, pair in enumerate(pool.map(_one, jobs, chunksize=16)):
                cover[i], stego[i] = pair
        np.savez(name + ".part.npz", cover=cover, stego=stego)
        os.replace(name + ".part.npz", name)
    data = np.load(name)
    return data["cover"], data["stego"]


def split(count, seed=0):
    """40% train, 10% validation, 50% test, by image."""
    order = np.random.default_rng(seed).permutation(count)
    a, b = int(0.4 * count), int(0.5 * count)
    return order[:a], order[a:b], order[b:]
