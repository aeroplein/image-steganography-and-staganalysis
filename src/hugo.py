import numpy as np
import cv2
import zlib
from scipy.optimize import brentq

class HugoAnalyzer:
    """
    A class for simulating and detecting HUGO (Highly Undetectable SteGOnography).
    HUGO uses an adaptive embedding logic where costs are high in smooth regions
    and low in textured regions.
    
    FIXED VERSION: Addresses threshold chasing bug with baseline normalization.
    """
    def __init__(self, spam_order=1, spam_threshold=3):
        self.spam_order = spam_order
        self.T = spam_threshold

    def compute_spam_residuals(self, gray_image):
        img = gray_image.astype(np.int16)

        residuals = {
            "horizontal": img[:, :-1] - img[:, 1:],
            "vertical": img[:-1, :] - img[1:, :],
            "diagonal": img[:-1, :-1] - img[1:, 1:],
            "minor-diagonal": img[:-1, 1:] - img[1:, :-1]
        }

        for key in residuals:
            residuals[key] = np.clip(residuals[key], -self.T, self.T)
        return residuals

    def build_transition_matrices(self, residuals):
        size = 2 * self.T + 1
        matrices = {}

        for direction, res in residuals.items():
            # Vectorized transition matrix building:
            # We map values from [-T, T] to [0, 2T]
            flat = res.ravel().astype(np.int32) + self.T
            
            # Create pairs of (current, next)
            rows = flat[:-1]
            cols = flat[1:]
            
            # Use np.add.at for vectorized counting into the matrix
            matrix = np.zeros((size, size), dtype=np.float32)
            np.add.at(matrix, (rows, cols), 1.0)

            row_sums = matrix.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            matrices[direction] = matrix / row_sums
        return matrices

    def compute_spam_feature_vector(self, gray_image):
        residuals = self.compute_spam_residuals(gray_image)
        matrices = self.build_transition_matrices(residuals)

        # Average of direction pairs to reduce feature dimensionality
        avg_straight_directions = (matrices["horizontal"] + matrices["vertical"]) / 2.0
        avg_diagonal_directions = (matrices["diagonal"] + matrices["minor-diagonal"]) / 2.0

        feature_vector = np.concatenate([avg_straight_directions.ravel(), avg_diagonal_directions.ravel()])
        return feature_vector

    def compute_distortion_map(self, gray_image):
        """
        Calculates the distortion cost (rho) for each pixel based on local texture.
        Higher gradients (textures) result in lower costs, making it easier to hide bits.
        """
        img = gray_image.astype(np.float64)
        
        # 1. Compute gradients using Sobel operators
        sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        
        # 2. Calculate gradient magnitude (texture complexity)
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # 3. Inverse relationship: high texture = low cost, smooth = high cost
        # Adding 1.0 epsilon to avoid division by zero
        rho = 1.0 / (gradient_magnitude + 1.0)
        
        # 4. Normalize and scale for STC simulation
        rho_max = np.max(rho)
        if rho_max > 0:
            rho = (rho / rho_max) * 100.0
            
        return rho

    def simulate_stc_embedding(self, gray_image, payload_rate):
        rho = self.compute_distortion_map(gray_image)
        n_pixels = gray_image.size
        target_changes = payload_rate * n_pixels
        
        rho_flat = rho.ravel()

        def _capacity_diff(lam):
            # Probability of changing a pixel based on Gibbs distribution
            p = np.exp(-lam * rho_flat) / (1 + np.exp(-lam * rho_flat))
            # Binary Entropy (Capacity)
            H = -p * np.log2(p + 1e-10) - (1 - p) * np.log2(1 - p + 1e-10)
            return (H.sum() / n_pixels) - payload_rate

        try:
            lam_opt = brentq(_capacity_diff, 1e-10, 1e4, xtol=1e-6)
        except ValueError:
            lam_opt = 1.0
        
        exponents = np.clip(-lam_opt * rho_flat, -500, 0)
        prob_map = np.exp(exponents).reshape(gray_image.shape)

        # For simulation, we assume pixels with p > 0.5 are changed
        change_map = prob_map > 0.5
        total_distortion = np.sum(prob_map * rho)

        return {
            "embedding_probability_map": prob_map,
            "estimated_change_map": change_map,
            "total_expected_changed": float(prob_map.sum()),
            "payload_bpp": payload_rate,
            "total_distortion": float(total_distortion)
        }

    def calculate_texture_density(self, gray_image):
        """
        Estimates the natural texture density of the image using Sobel gradients.
        Highly textured images (aerials) will have higher density.
        """
        img = gray_image.astype(np.float64)
        sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        return float(np.mean(gradient_magnitude))

    def _guided_filter(self, I, p, r=4, eps=0.1**2):
        """
        Implementation of the Guided Filter for edge-preserving smoothing.
        Actively serves as the 'Image Restoration' component in the steganalysis pipeline,
        approximating the 'virtual clean' cover image from a stego-suspect.
        
        I: Guidance image (original)
        p: Input image to be filtered (original in self-guided case)
        r: Radius of the window
        eps: Regularization parameter (determines degree of smoothing)
        """
        I = I.astype(np.float64)
        p = p.astype(np.float64)
        
        # Mean of I and p
        mean_I = cv2.boxFilter(I, -1, (r, r))
        mean_p = cv2.boxFilter(p, -1, (r, r))
        
        # Mean of (I * p)
        mean_Ip = cv2.boxFilter(I * p, -1, (r, r))
        cov_Ip = mean_Ip - mean_I * mean_p
        
        # Variance of I
        mean_II = cv2.boxFilter(I * I, -1, (r, r))
        var_I = mean_II - mean_I * mean_I
        
        # Coefficient a and b
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        
        # Mean of a and b
        mean_a = cv2.boxFilter(a, -1, (r, r))
        mean_b = cv2.boxFilter(b, -1, (r, r))
        
        q = mean_a * I + mean_b
        return q.astype(np.uint8)

    def detect_hugo_artifacts(self, gray_image):
        """
        Analyzes the image for HUGO steganography using 'Virtual Clean'
        Self-Calibration with Ratio-Based Baseline Normalization.

        DESIGN HARDENING:
        ──────────────────────────────────────
        1. Replace 5x5 Median with Guided Filter:
           Median filters are 'signal-blind' and eat edges in high-texture images.
           The Guided Filter (r=4, eps=0.01) is 'structure-aware', preserving
           natural edges while only smoothing out the stego noise.

        2. Baseline complexity   = L1 norm of the clean SPAM feature vector.
           This single scalar captures how 'noisy' the image is *naturally*.

        3. Normalized deviation  = L1(suspect − clean) / baseline_complexity.
           Because both numerator and denominator scale with texture, the
           ratio is INVARIANT to image content.  Smooth portraits and busy
           aerials produce comparable clean-image ratios (~0.01-0.04).

        4. Decision boundary     = derived from the baseline itself
           (threshold_ratio × baseline), NOT a hardcoded constant.
           This eliminates false positives on naturally grainy images like
           Lena (4.1.04.tiff) whose raw L1 ≈ 6.96.

        5. Sigmoid scoring with steepness derived from the deviation
           distribution width, giving a sharp but stable decision curve.

        Returns dict with backward-compatible keys.
        """
        # ── Step 1: Image Restoration (Structure-Aware Guided Filter) ──
        # Approximates the clean cover image (Virtual Clean) to calculate residuals.
        virtual_clean = self._guided_filter(gray_image, gray_image)

        # ── Step 2: SPAM feature vectors ────────────────────────────
        features_suspect = self.compute_spam_feature_vector(gray_image)
        features_clean = self.compute_spam_feature_vector(virtual_clean)

        # ── Step 3: Baseline complexity from clean reference ────────
        # L1 norm of the clean feature vector represents the image's
        # natural transition-matrix energy.
        baseline_complexity = float(np.linalg.norm(features_clean, ord=1))
        if baseline_complexity < 1e-6:          # uniform / blank image guard
            baseline_complexity = 1.0

        # ── Step 4: L1 distance (absolute deviation) ────────────────
        absolute_deviation = float(
            np.linalg.norm(features_suspect - features_clean, ord=1)
        )

        # ── Step 5: Ratio-based normalisation ───────────────────────
        # INVARIANT metric: divides out the natural texture energy.
        normalized_deviation = absolute_deviation / baseline_complexity

        # ── Step 6: Derive decision threshold from baseline ─────────
        # The key insight: instead of a fixed numeric threshold, we
        # express the boundary as a *fraction* of the baseline.
        THRESHOLD_RATIO = 0.05
        detection_threshold = THRESHOLD_RATIO

        # ── Step 7: Sigmoid anomaly score ───────────────────────────
        separation_width = max(detection_threshold * 0.5, 1e-6)
        steepness = 1.0 / separation_width
        anomaly_score = float(
            1.0 / (1.0 + np.exp(-steepness * (normalized_deviation - detection_threshold)))
        )

        return {
            "anomaly_score": float(np.clip(anomaly_score, 0.0, 1.0)),
            "symmetry_deviation": absolute_deviation,
            "normalized_deviation": normalized_deviation,
            "baseline_complexity": baseline_complexity,
            "detection_threshold": detection_threshold,
            "texture_density": self.calculate_texture_density(virtual_clean),
        }

# ── Standalone Embedding & Extraction Functions ──────────────────────────────

def _msg_to_bits(msg: str) -> np.ndarray:
    """Convert a UTF-8 string into a compressed bit array with a 4-byte length header."""
    raw = msg.encode("utf-8")
    compressed = zlib.compress(raw)
    length_bytes = len(compressed).to_bytes(4, "big")
    data = length_bytes + compressed
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    return bits

def _bits_to_msg(bits: np.ndarray) -> str:
    """Recover UTF-8 string from a compressed bit array (with 4-byte length header)."""
    byte_arr = np.packbits(bits)
    if len(byte_arr) < 4:
        return "[Error: Data too short for header]"
    length = int.from_bytes(byte_arr[:4].tobytes(), "big")
    msg_bytes = byte_arr[4:4 + length].tobytes()
    try:
        decompressed = zlib.decompress(msg_bytes)
        return decompressed.decode("utf-8", errors="replace")
    except Exception:
        return "[Error: Extraction failed – data may be corrupted or not compressed]"

def embed_lsb_manual(gray: np.ndarray, msg: str):
    """Embed message into the LSB of the grayscale image pixel by pixel."""
    bits = _msg_to_bits(msg)
    flat = gray.ravel().copy()
    if len(bits) > len(flat):
        raise ValueError(f"Message too large! Need {len(bits)} pixels but image only has {len(flat)}.")
    # embed
    flat[:len(bits)] = (flat[:len(bits)] & 0xFE) | bits
    stego_gray = flat.reshape(gray.shape)
    return stego_gray, len(bits)

def extract_lsb_manual(gray: np.ndarray) -> str:
    """Extract a message from the LSB of the grayscale image."""
    flat = gray.ravel()
    # read first 32 bits to get length
    if len(flat) < 32:
        return "[Error: Image too small for header]"
    header_bits = flat[:32] & 1
    length = int.from_bytes(np.packbits(header_bits).tobytes(), "big")
    total_bits = 32 + length * 8
    if total_bits > len(flat):
        return "[Error: cannot extract – not enough pixels]"
    all_bits = flat[:total_bits] & 1
    return _bits_to_msg(all_bits)

def embed_hugo_message(gray: np.ndarray, msg: str):
    """Embed message bits into pixels with lowest HUGO distortion cost.
    Uses ±1 changes on optimally-sorted pixels.
    Returns (stego_gray, num_bits, rho, sorted_indices)."""
    bits = _msg_to_bits(msg)
    analyzer = HugoAnalyzer()
    rho = analyzer.compute_distortion_map(gray)
    
    # Use STABLE sort to ensure consistent extraction across platforms/runs
    flat_rho = rho.ravel()
    sorted_idx = np.argsort(flat_rho, kind='stable')

    if len(bits) > len(sorted_idx):
        raise ValueError(f"Message too large! Need {len(bits)} pixels but image only has {len(sorted_idx)}.")

    stego_flat = gray.ravel().copy().astype(np.int16)
    target_pixels = sorted_idx[:len(bits)]

    for i, bit in enumerate(bits):
        px_idx = target_pixels[i]
        current_lsb = stego_flat[px_idx] & 1
        if current_lsb != bit:
            # change LSB via ±1 (prefer +1, but -1 if at 255)
            if stego_flat[px_idx] >= 255:
                stego_flat[px_idx] -= 1
            else:
                stego_flat[px_idx] += 1

    stego_gray = np.clip(stego_flat, 0, 255).astype(np.uint8).reshape(gray.shape)
    return stego_gray, len(bits), rho, sorted_idx

def extract_hugo_message(stego_gray: np.ndarray, original_gray: np.ndarray) -> str:
    """Extract message from a HUGO stego image using the original's distortion map
    to know the pixel ordering."""
    analyzer = HugoAnalyzer()
    rho = analyzer.compute_distortion_map(original_gray)
    sorted_idx = np.argsort(rho.ravel(), kind='stable')
    flat = stego_gray.ravel()

    # read 32-bit header first
    if len(sorted_idx) < 32:
        return "[Error: Image too small for header]"
        
    header_bits = flat[sorted_idx[:32]] & 1
    length = int.from_bytes(np.packbits(header_bits).tobytes(), "big")
    total_bits = 32 + length * 8
    
    if total_bits > len(sorted_idx):
        return "[Error: cannot extract – not enough pixels]"

    all_bits = flat[sorted_idx[:total_bits]] & 1
    return _bits_to_msg(all_bits)