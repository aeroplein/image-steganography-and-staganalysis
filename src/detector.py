import cv2
import os
import joblib
import numpy as np
from .spatial import SpatialAnalyzer
from .hugo import HugoAnalyzer
from .image_processor import ImageProcessor 

class SteganalysisDetector:
    """
    Main controller class for image steganalysis.

    The ML model is the PRIMARY decision maker (89% test accuracy).
    Heuristic analyses (χ², HUGO SPAM) are kept as supplementary evidence.
    
    Verdict logic:
      - ML confidence ≥ 70% → STEGO_DETECTED (high probability)
      - ML confidence < 70% → CLEAN_IMAGE
    """

    def __init__(self):
        self.spatial_analyzer = SpatialAnalyzer()
        self.hugo_analyzer = HugoAnalyzer()
        self.image_processor = ImageProcessor()
        
        # Load ML model if available
        self.ml_model = None
        self.model_path = os.path.join(os.path.dirname(__file__), "models", "stego_model.joblib")
        if os.path.exists(self.model_path):
            try:
                self.ml_model = joblib.load(self.model_path)
            except:
                self.ml_model = None

    def run_detection(self, image_path):
        """Loads an image and performs steganalysis."""
        if not os.path.exists(image_path):
            return {"status": "error", "message": f"File not found: {image_path}"}
        
        try:
            # Read as RGB to preserve individual channel LSB data
            image_rgb = self.image_processor.read_image(image_path)
            return self.run_detection_from_array(image_rgb)
        except Exception as e:
            return {"status": "error", "message": str(e)}

    @staticmethod
    def _derive_chunk_configs(n_pixels):
        """
        Derive multi-scale chunk configurations from the image size.
        """
        configs = []
        for divisor, overlap, weight in [(128, 0.25, 1.2),
                                          (32,  0.15, 1.0),
                                          (8,   0.10, 0.8)]:
            cs = max(256, n_pixels // divisor)
            configs.append((cs, overlap, weight))
        return configs

    def _analyze_single_scale(self, channel_flat, chunk_size, overlap_ratio, weight):
        """Helper to analyze a single scale and return its 95th percentile score."""
        step_size = max(1, int(chunk_size * (1.0 - overlap_ratio)))
        window_scores = []

        min_variance = np.sqrt(chunk_size) / 16.0
        min_valid_pairs = max(10, chunk_size // 256)

        for start in range(0, len(channel_flat) - chunk_size + 1, step_size):
            chunk = channel_flat[start : start + chunk_size]
            if np.std(chunk) < min_variance:
                continue

            h_c = np.bincount(chunk, minlength=256)
            valid_pairs = np.count_nonzero(h_c[0::2] + h_c[1::2])
            if valid_pairs < min_valid_pairs:
                continue

            score = self.spatial_analyzer.detect_lsb_anomalies(h_c)
            window_scores.append(score)

        if not window_scores:
            return 0.0
        
        p95 = float(np.percentile(window_scores, 95))
        return p95 * weight

    def _analyze_chunks_multiscale(self, channel_flat, chunk_configs):
        """Analyzes all scales and returns (max_score, list_of_individual_scores)."""
        scale_scores = []
        for cs, ov, wt in chunk_configs:
            score = self._analyze_single_scale(channel_flat, cs, ov, wt)
            scale_scores.append(score)
        
        max_score = max(scale_scores) if scale_scores else 0.0
        return max_score, scale_scores

    def run_detection_from_array(self, image: np.ndarray, include_ml=True):
        """
        Performs steganalysis on a numpy array (RGB or Grayscale).

        The ML model probability is the PRIMARY decision maker.
        Heuristic scores are supplementary evidence only.
        """
        is_rgb = len(image.shape) == 3 and image.shape[2] == 3

        # Derive chunk configs from the image's own pixel count
        n_pixels_per_channel = image.shape[0] * image.shape[1]
        chunk_configs = self._derive_chunk_configs(n_pixels_per_channel)

        score_global_lsb = 0.0
        score_multiscale_lsb = 0.0
        lsb_scales = [0.0, 0.0, 0.0]

        if is_rgb:
            for ch in range(3):
                channel = image[:, :, ch]

                # Global analysis
                h_g = self.spatial_analyzer.calculate_histogram(channel)
                s_g = self.spatial_analyzer.detect_lsb_anomalies(h_g)
                score_global_lsb = max(score_global_lsb, s_g)

                # Multi-scale chunk analysis
                s_ms, s_list = self._analyze_chunks_multiscale(
                    channel.ravel(), chunk_configs
                )
                score_multiscale_lsb = max(score_multiscale_lsb, s_ms)
                for i in range(len(s_list)):
                    lsb_scales[i] = max(lsb_scales[i], s_list[i])

            image_gray = self.image_processor.to_grayscale(image)
        else:
            image_gray = image

            h_g = self.spatial_analyzer.calculate_histogram(image_gray)
            score_global_lsb = self.spatial_analyzer.detect_lsb_anomalies(h_g)

            s_ms, lsb_scales = self._analyze_chunks_multiscale(
                image_gray.ravel(), chunk_configs
            )
            score_multiscale_lsb = s_ms

        # ── Texture-region analysis ──────────────────────────────
        texture_mask = self.image_processor.generate_texture_mask(
            image_gray, threshold=15.0
        )
        texture_pixels = image_gray[texture_mask]
        texture_coverage = (
            float(texture_mask.sum()) / texture_mask.size
            if texture_mask.size > 0
            else 0.0
        )

        if len(texture_pixels) > 1000:
            hist_texture = np.bincount(texture_pixels.ravel(), minlength=256)
            score_texture_lsb = self.spatial_analyzer.detect_lsb_anomalies(
                hist_texture
            )
        else:
            score_texture_lsb = 0.0

        # ── HUGO SPAM analysis (HARDENED: RGB Consensus) ──────────
        if is_rgb:
            # Coincidence Test: Check deviation across all channels
            hugo_results = [self.hugo_analyzer.detect_hugo_artifacts(image[:, :, c]) for c in range(3)]
            
            # The Green channel is the primary target
            g_result = hugo_results[1]
            hugo_result = g_result # For metadata compatibility
            
            # Consensus: If all 3 channels show high deviation, it's likely natural sensor noise.
            # If G is significantly higher than the average of R/B, it's targeted steganography.
            r_dev = hugo_results[0]["normalized_deviation"]
            g_dev = hugo_results[1]["normalized_deviation"]
            b_dev = hugo_results[2]["normalized_deviation"]
            
            rb_avg = (r_dev + b_dev) / 2.0
            
            # Hardening Adjustment:
            # If deviation is uniform across RGB, we reduce suspicion.
            if abs(g_dev - rb_avg) < 0.005:
                consensus_multiplier = 0.5 # Likely natural noise
            else:
                consensus_multiplier = 1.0 # Targeted signal
                
            # Dynamic Thresholding: Adjust boundary based on texture coverage
            # High-texture images need a higher threshold to avoid structural leakage.
            dynamic_hugo_threshold = 0.05 + (texture_coverage * 0.1)
            
            # Sigmoid adjustment with dynamic threshold
            separation = dynamic_hugo_threshold * 0.5
            score_hugo = 1.0 / (1.0 + np.exp(-(1.0/separation) * (g_dev - dynamic_hugo_threshold)))
            score_hugo *= consensus_multiplier
        else:
            hugo_result = self.hugo_analyzer.detect_hugo_artifacts(image_gray)
            score_hugo = float(hugo_result["anomaly_score"])
            dynamic_hugo_threshold = 0.05

        # ── ML Inference (PRIMARY decision maker) ────────────────
        ml_confidence = 0.0
        ml_verdict = "N/A (Model Missing)"
        
        if include_ml and self.ml_model:
            try:
                from .feature_extractor import FeatureExtractor
                fe = FeatureExtractor()
                features = fe.extract_features(image).reshape(1, -1)
                features = np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
                
                probs = self.ml_model.predict_proba(features)[0]
                ml_confidence = float(probs[1])  # Probability of Stego
                ml_verdict = "STEGO_DETECTED" if ml_confidence >= 0.70 else "CLEAN_IMAGE"
            except Exception:
                pass

        # ── Final verdict: ML-driven ─────────────────────────────
        # ML model is the primary decision maker
        if self.ml_model and include_ml:
            final_score = ml_confidence
            verdict = ml_verdict
        else:
            # Fallback to heuristics if no ML model
            final_score = max(score_global_lsb, score_texture_lsb, 
                            score_multiscale_lsb, score_hugo)
            verdict = "STEGO_DETECTED" if final_score >= 0.70 else "CLEAN_IMAGE"

        multiscale_rounded = round(score_multiscale_lsb, 4)

        return {
            "status": "success",
            "scores": {
                "global_lsb": round(score_global_lsb, 4),
                "texture_lsb": round(score_texture_lsb, 4),
                "multiscale_lsb": multiscale_rounded,
                "chunk_lsb": multiscale_rounded,
                "hugo_anomaly": round(float(score_hugo), 4),
                "ml_confidence": round(ml_confidence, 4)
            },
            "stego_probability": round(final_score * 100, 2),
            "final_suspicion_score": f"{round(final_score * 100, 2)}%",
            "final_suspicion_score_float": final_score,
            "verdict": verdict,
            "ml_verdict": ml_verdict,
            "metadata": {
                "texture_coverage": texture_coverage,
                "hugo_l1_distance": hugo_result.get("symmetry_deviation", 0.0),
                "hugo_normalized_dev": hugo_result.get("normalized_deviation", 0.0),
                "hugo_baseline": hugo_result.get("baseline_complexity", 1.0),
                "hugo_dynamic_threshold": dynamic_hugo_threshold,
                "lsb_scales": lsb_scales,
                "ml_trained": self.ml_model is not None
            },
        }
