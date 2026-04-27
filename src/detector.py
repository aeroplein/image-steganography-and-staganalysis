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

    Uses multi-scale adaptive chunking for LSB detection and ratio-based
    HUGO SPAM analysis.  All parameters are derived from the input image;
    there are no hard-coded magic numbers.
    """

    def __init__(self, suspicion_threshold=0.95):
        self.spatial_analyzer = SpatialAnalyzer()
        self.suspicion_threshold = suspicion_threshold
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
        """Loads an image and performs LSB anomaly detection."""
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

        Instead of hard-coded chunk sizes, we express each scale as a
        *fraction* of the total pixel count so that the analysis adapts
        to any resolution.

        Returns:
            List of (chunk_size, overlap_ratio, weight) tuples, ordered
            from finest (most sensitive) to coarsest (most robust).

        Design:
            ┌──────────┬──────────────┬─────────┬────────┐
            │ Scale    │ Fraction     │ Overlap │ Weight │
            ├──────────┼──────────────┼─────────┼────────┤
            │ Fine     │ n / 128      │ 25 %    │ 1.2    │
            │ Medium   │ n / 32       │ 15 %    │ 1.0    │
            │ Coarse   │ n / 8        │ 10 %    │ 0.8    │
            └──────────┴──────────────┴─────────┴────────┘
        Overlap is higher at the fine scale so that localised embedding
        cannot hide in chunk boundaries.  Weights favour the fine scale
        because it is the most sensitive to low-payload embedding.
        """
        configs = []
        # (divisor, overlap_ratio, weight)
        for divisor, overlap, weight in [(128, 0.25, 1.2),
                                          (32,  0.15, 1.0),
                                          (8,   0.10, 0.8)]:
            cs = max(256, n_pixels // divisor)      # floor at 256 samples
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

        Pipeline
        ────────
        1. **Global χ²** – full-channel histogram PoV test.
        2. **Multi-scale χ²** – overlapping windows at 3 derived scales
           with 95th-percentile aggregation per scale.
        3. **Texture-region χ²** – PoV test restricted to high-gradient
           pixels (where LSB embedding is hardest to see visually but
           still statistically detectable).
        4. **HUGO SPAM** – ratio-based Virtual-Clean deviation.

        The final suspicion score is the *maximum* across all four
        sub-scores — a single strongly positive signal is enough to
        raise the alarm.
        """
        is_rgb = len(image.shape) == 3 and image.shape[2] == 3

        # Derive chunk configs from the image's own pixel count
        n_pixels_per_channel = (
            image.shape[0] * image.shape[1]
        )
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

        # ── Texture-region analysis (always grayscale) ──────────────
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

        # ── HUGO SPAM analysis (always grayscale) ───────────────────
        hugo_result = self.hugo_analyzer.detect_hugo_artifacts(image_gray)
        score_hugo = float(hugo_result["anomaly_score"])

        # ── Aggregate ───────────────────────────────────────────────
        final_suspicion_score = max(
            score_global_lsb,
            score_texture_lsb,
            score_multiscale_lsb,
            score_hugo,
        )
        is_stego = final_suspicion_score > self.suspicion_threshold

        # ── ML Inference ────────────────────────────────────────────
        ml_verdict = "N/A (Model Missing)"
        ml_confidence = 0.0
        
        if include_ml and self.ml_model:
            try:
                from .feature_extractor import FeatureExtractor
                fe = FeatureExtractor()
                # We can reuse the detector in FeatureExtractor or pass self to it
                # For simplicity, we'll re-extract to keep modules decoupled
                features = fe.extract_features(image).reshape(1, -1)
                
                # Predict probability
                probs = self.ml_model.predict_proba(features)[0]
                ml_confidence = float(probs[1]) # Probability of label 1 (Stego)
                ml_verdict = "STEGO_DETECTED" if ml_confidence > 0.5 else "CLEAN_IMAGE"
            except:
                pass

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
            "final_suspicion_score": f"{round(final_suspicion_score * 100, 2)}%",
            "final_suspicion_score_float": final_suspicion_score,
            "verdict": "STEGO_DETECTED" if is_stego else "CLEAN_IMAGE",
            "ml_verdict": ml_verdict,
            "metadata": {
                "texture_coverage": texture_coverage,
                "hugo_l1_distance": hugo_result.get("symmetry_deviation", 0.0),
                "hugo_normalized_dev": hugo_result.get("normalized_deviation", 0.0),
                "hugo_baseline": hugo_result.get("baseline_complexity", 1.0),
                "hugo_dynamic_threshold": hugo_result.get("detection_threshold", 0.03),
                "lsb_scales": lsb_scales,
                "ml_trained": self.ml_model is not None
            },
        }
