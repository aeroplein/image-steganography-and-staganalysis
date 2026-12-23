"""Run the whole experiment: python experiments/run.py"""
import csv
import os
import sys
import zlib

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

from data import load_tiles
from embed import embed_hugo, embed_lsb
from evaluate import evaluate, swap_pairs
from features import spam686
from src.feature_extractor import FeatureExtractor  # existing code, unchanged

COVERS = os.path.join(ROOT, "dataset", "Balanced_Dataset", "Clean_Images")
PAYLOADS = [0.1, 0.2, 0.4]
METHODS = {"LSB": embed_lsb, "HUGO": embed_hugo}


def both_features(image):
    repo = np.nan_to_num(FeatureExtractor().extract_features(image).astype(np.float64))
    return {"spam686": spam686(image), "repo364": repo}


def one_tile(tile, seed):
    out = {("cover", 0.0): both_features(tile)}
    changes = {}
    for method, embed in METHODS.items():
        for alpha in PAYLOADS:
            stego = embed(tile, alpha, seed)
            out[(method, alpha)] = both_features(stego)
            changes[(method, alpha)] = float(np.mean(stego != tile))
    # Positive control: a signal so strong the pipeline has no excuse to miss it.
    out[("LSB", 1.0)] = both_features(embed_lsb(tile, 1.0, seed))
    changes[("LSB", 1.0)] = float(np.mean(embed_lsb(tile, 1.0, seed) != tile))
    return out, changes


def main():
    tiles, sources = load_tiles(COVERS)
    groups = np.array(sources)
    print(f"{len(set(sources))} source images, {len(tiles)} tiles", flush=True)

    seeds = [zlib.crc32(f"{name}/{i}".encode()) for i, name in enumerate(sources)]
    results = Parallel(n_jobs=-1)(delayed(one_tile)(t, s) for t, s in zip(tiles, seeds))

    def matrix(key, feature_set):
        return np.array([features[key][feature_set] for features, _ in results])

    rows = []
    for feature_set in ("spam686", "repo364"):
        cover = matrix(("cover", 0.0), feature_set)
        for classifier in ("lda", "rf"):
            cells = [(m, a) for m in METHODS for a in PAYLOADS]
            cells += [("positive_control", 1.0), ("negative_control", 0.4)]
            for method, alpha in cells:
                if method == "negative_control":
                    pair = swap_pairs(cover, matrix(("LSB", alpha), feature_set), seed=0)
                    changed = float("nan")
                else:
                    key = ("LSB" if method == "positive_control" else method, alpha)
                    pair = cover, matrix(key, feature_set)
                    changed = float(np.mean([c[key] for _, c in results]))
                row = {"features": feature_set, "classifier": classifier,
                       "method": method, "bpp": alpha, "changed_pixels": changed,
                       **evaluate(*pair, groups, classifier)}
                rows.append(row)
                print({k: round(v, 3) if isinstance(v, float) else v
                       for k, v in row.items()}, flush=True)

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v
                          for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
