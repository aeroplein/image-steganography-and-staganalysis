"""The two embedding methods, both on one grayscale channel at a given bpp."""
import numpy as np
from conseal import hugo


def embed_lsb(cover, alpha, seed):
    """LSB replacement: alpha*N random positions receive random message bits."""
    rng = np.random.default_rng(seed)
    stego = cover.copy().ravel()
    n_bits = int(round(alpha * stego.size))
    positions = rng.choice(stego.size, size=n_bits, replace=False)
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    stego[positions] = (stego[positions] & 0xFE) | bits
    return stego.reshape(cover.shape)


def embed_hugo(cover, alpha, seed):
    """HUGO embedding simulator (+-1 changes) from the conseal library."""
    return hugo.simulate_single_channel(cover, alpha, seed=seed)
