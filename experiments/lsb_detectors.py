"""Detectors built for LSB replacement. Both estimate the payload in bpp.

LSB replacement only ever moves an even value up and an odd value down. Both
estimators measure that asymmetry, so they need no training.
"""
import cv2
import numpy as np

_PREDICTOR = np.array([[-1, 2, -1], [2, 0, 2], [-1, 2, -1]]) / 4
_NEIGHBOURS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]) / 8


def weighted_stego(gray):
    """Weighted stego-image estimator (Fridrich & Goljan 2004; Ker & Boehme 2008).

    Compares each pixel with a prediction from its neighbours, trusting smooth
    areas more than textured ones.
    """
    image = gray.astype(np.float64)
    predicted = cv2.filter2D(image, -1, _PREDICTOR)
    mean = cv2.filter2D(image, -1, _NEIGHBOURS)
    variance = np.maximum(cv2.filter2D(image * image, -1, _NEIGHBOURS) - mean * mean, 0)

    inner = (slice(1, -1), slice(1, -1))
    weights = 1 / (5 + variance[inner])
    weights /= weights.sum()
    flipped = (gray[inner] ^ 1).astype(np.float64)
    residual = (image[inner] - flipped) * (image[inner] - predicted[inner])
    return float(2 * np.sum(weights * residual))


def sample_pairs(gray):
    """Sample Pairs Analysis (Dumitrescu, Wu, Wang 2003) over adjacent pixels."""
    a = gray.astype(np.int32)
    u = np.concatenate([a[:, :-1].ravel(), a[:-1, :].ravel()])
    v = np.concatenate([a[:, 1:].ravel(), a[1:, :].ravel()])
    even = v % 2 == 0
    x = np.sum((even & (u < v)) | (~even & (u > v)))
    y = np.sum((even & (u > v)) | (~even & (u < v)))
    same_value = np.sum(u == v)
    same_pair = np.sum((u >> 1 == v >> 1) & (u != v))

    qa = (same_pair + same_value) / 2
    qb = 2 * x - len(u)
    qc = y - x
    if qa == 0:
        return 0.0 if qb == 0 else float(-qc / qb)
    root = np.sqrt(max(float(qb) ** 2 - 4 * qa * float(qc), 0))
    return float(min((-qb + root) / (2 * qa), (-qb - root) / (2 * qa), key=abs))
