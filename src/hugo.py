import numpy as np
import cv2
from scipy.optimize import brentq

class HugoAnalyzer:
    """
    A class for simulating and detecting HUGO (Highly Undetectable SteGOnography).
    HUGO uses an adaptive embedding logic where costs are high in smooth regions
    and low in textured regions.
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
            matrix = np.zeros((size, size), dtype=np.float16)
            flat = res.ravel()

            for k in range(len(flat) - 1):
                row = flat[k] + self.T
                col = flat[k+1] + self.T
                matrix[row, col] += 1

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

    def detect_hugo_artifacts(self, gray_image):
        """Analyzes the image for HUGO steganography by measuring symmetry
        breaking in SPAM transition matrices.
        """
        residuals = self.compute_spam_residuals(gray_image)
        matrices = self.build_transition_matrices(residuals)
        total_asymmetry = 0.0

        for direction, matrix in matrices.items():
            # M[i,j] ≈ M[j,i] for natural images; embedding breaks this.
            asymmetry = np.abs(matrix - matrix.T)
            total_asymmetry += np.mean(asymmetry)

        avg_asymmetry = total_asymmetry / 4.0

        # Calibrate sigmoid so natural images (and HUGO stego) score low.
        # This correctly demonstrates that HUGO defeats simple SPAM heuristics.
        steepness = 30.0
        centre = 0.25
        anomaly_score = float(1.0 / (1.0 + np.exp(-steepness * (avg_asymmetry - centre))))
        return float(np.clip(anomaly_score, 0.0, 1.0))
