"""LSB detection with the targeted detectors: python experiments/run_lsb.py"""
import csv
import glob
import os
import sys
import zlib

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data import load_tiles
from embed import embed_lsb
from lsb_detectors import sample_pairs, weighted_stego

COVERS = os.path.join(HERE, "..", "dataset", "Balanced_Dataset", "Clean_Images")
THRESHOLD = 0.05  # "stego" when the estimated payload exceeds this; fixed, not tuned


def main():
    tiles, names = load_tiles(COVERS)
    full = [np.array(Image.open(p).convert("L"))
            for p in sorted(glob.glob(os.path.join(COVERS, "*_clean.tiff")))]
    rows = []
    for unit, images in (("full image", full), ("256x256 tile", tiles)):
        for detector in (weighted_stego, sample_pairs):
            clean = np.array([detector(i) for i in images])
            for alpha in (0.05, 0.1, 0.2, 0.4, 1.0):
                stego = np.array([
                    detector(embed_lsb(img, alpha, zlib.crc32(f"{unit}/{n}".encode())))
                    for n, img in enumerate(images)])
                labels = np.repeat([0, 1], len(images))
                rows.append({
                    "unit": unit, "detector": detector.__name__, "bpp": alpha,
                    "n": len(images),
                    "auc": round(roc_auc_score(labels, np.r_[clean, stego]), 4),
                    "false_alarm": round(float(np.mean(clean > THRESHOLD)), 4),
                    "detected": round(float(np.mean(stego > THRESHOLD)), 4)})
                print(rows[-1])
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "lsb_detectors.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
