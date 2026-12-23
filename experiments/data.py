"""Cover images: every source becomes non-overlapping 256x256 grayscale tiles."""
import glob
import os

import numpy as np
from PIL import Image

TILE = 256


def load_tiles(cover_dir):
    """Return (tiles, sources); sources[i] names the image tile i was cut from."""
    tiles, sources = [], []
    for path in sorted(glob.glob(os.path.join(cover_dir, "*_clean.tiff"))):
        name = os.path.basename(path)[: -len("_clean.tiff")]
        gray = np.array(Image.open(path).convert("L"))
        for top in range(0, gray.shape[0] - TILE + 1, TILE):
            for left in range(0, gray.shape[1] - TILE + 1, TILE):
                tiles.append(gray[top:top + TILE, left:left + TILE].copy())
                sources.append(name)
    return tiles, sources
