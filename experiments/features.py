"""Second-order SPAM features, T=3, 686 dimensions (Pevny, Bas, Fridrich 2010)."""
import numpy as np

T = 3
B = 2 * T + 1


def _transitions(d0, d1, d2):
    """P(d2 | d1, d0) over triples whose differences all lie in [-T, T]."""
    keep = (np.abs(d0) <= T) & (np.abs(d1) <= T) & (np.abs(d2) <= T)
    index = ((d0[keep] + T) * B + (d1[keep] + T)) * B + (d2[keep] + T)
    counts = np.bincount(index, minlength=B ** 3).reshape(B, B, B).astype(np.float64)
    totals = counts.sum(axis=2, keepdims=True)
    return (counts / np.maximum(totals, 1)).ravel()


def _straight(image):
    d = image[:, :-1] - image[:, 1:]
    return _transitions(d[:, :-2], d[:, 1:-1], d[:, 2:])


def _diagonal(image):
    d = image[:-1, :-1] - image[1:, 1:]
    return _transitions(d[:-2, :-2], d[1:-1, 1:-1], d[2:, 2:])


def spam686(gray):
    image = gray.astype(np.int16)
    straight = [image, image[:, ::-1], image.T, image.T[:, ::-1]]
    diagonal = [image, image[:, ::-1], image[::-1, :], image[::-1, ::-1]]
    return np.concatenate([
        np.mean([_straight(view) for view in straight], axis=0),
        np.mean([_diagonal(view) for view in diagonal], axis=0),
    ])
