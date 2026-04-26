import cv2
import os
from spatial import SpatialAnalyzer
import numpy as np
from hugo import HugoAnalyzer
from image_processor import ImageProcessor 

class SteganalysisDetector:
    """Main controller class for image steganalysis.
    """

    def __init__(self, suspicion_threshold=0.95):
        self.spatial_analyzer=SpatialAnalyzer()
        self.suspicion_threshold=suspicion_threshold
        self.hugo_analyzer=HugoAnalyzer()
        self.image_processor=ImageProcessor()

    def run_detection(self, image_path):
        """Loads an image and performs LSB anomaly detection."""
        if not os.path.exists(image_path):
            return {"status": "error", "message":f"File not found: {image_path}"}
        
        try:
            # Read as RGB to preserve individual channel LSB data
            image_rgb = self.image_processor.read_image(image_path)
            return self.run_detection_from_array(image_rgb)
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def run_detection_from_array(self, image: np.ndarray):
        """Performs steganalysis on numpy array (handles RGB or Grayscale)."""
        
        # Check if RGB
        is_rgb = len(image.shape) == 3 and image.shape[2] == 3
        
        # We will track max scores for Global and Chunk LSB across channels if RGB
        score_global_lsb = 0.0
        score_chunk_lsb = 0.0
        
        if is_rgb:
            # Process each channel (R, G, B) for LSB metrics
            for i in range(3):
                channel = image[:, :, i]
                
                # Global Analysis
                h_g = self.spatial_analyzer.calculate_histogram(channel)
                s_g = self.spatial_analyzer.detect_lsb_anomalies(h_g)
                score_global_lsb = max(score_global_lsb, s_g)
                
                # Chunk Analysis
                channel_flat = channel.flatten()
                chunk_size = 65536
                for j in range(0, len(channel_flat), chunk_size):
                    chunk = channel_flat[j:j+chunk_size]
                    if len(chunk) < 10000 or np.std(chunk) < 5.0:
                        continue
                    h_c = np.bincount(chunk, minlength=256)
                    v_p = sum(1 for k in range(128) if h_c[2*k] + h_c[2*k+1] > 0)
                    if v_p >= 20:
                        s_c = self.spatial_analyzer.detect_lsb_anomalies(h_c)
                        score_chunk_lsb = max(score_chunk_lsb, s_c)
            
            # Use Grayscale version for HUGO and Texture
            image_gray = self.image_processor.to_grayscale(image)
        else:
            image_gray = image
            # Global Analysis
            h_g = self.spatial_analyzer.calculate_histogram(image_gray)
            score_global_lsb = self.spatial_analyzer.detect_lsb_anomalies(h_g)
            
            # Chunk Analysis
            flat_img = image_gray.flatten()
            chunk_size = 65536
            for i in range(0, len(flat_img), chunk_size):
                chunk = flat_img[i:i+chunk_size]
                if len(chunk) < 10000 or np.std(chunk) < 5.0:
                    continue
                h_c = np.bincount(chunk, minlength=256)
                v_p = sum(1 for j in range(128) if h_c[2*j] + h_c[2*j+1] > 0)
                if v_p >= 20:
                    s_c = self.spatial_analyzer.detect_lsb_anomalies(h_c)
                    score_chunk_lsb = max(score_chunk_lsb, s_c)

        # Texture Analysis (Always Grayscale)
        texture_mask = self.image_processor.generate_texture_mask(image_gray, threshold=15.0)
        texture_pixels = image_gray[texture_mask]
        texture_coverage = float(texture_mask.sum()) / texture_mask.size if texture_mask.size > 0 else 0.0

        if len(texture_pixels) > 1000:
            hist_texture = np.bincount(texture_pixels.flatten(), minlength=256)
            score_texture_lsb = self.spatial_analyzer.detect_lsb_anomalies(hist_texture)
        else:
            score_texture_lsb = 0.0
            
        # HUGO Analysis (Always Grayscale)
        score_hugo = self.hugo_analyzer.detect_hugo_artifacts(image_gray)
        
        # Final Suspicion calculation using max scores
        final_suspicion_score = max(score_global_lsb, score_texture_lsb, score_chunk_lsb, score_hugo)
        is_stego = final_suspicion_score > self.suspicion_threshold

        return {
            "status": "success",
            "scores": {
                "global_lsb": round(score_global_lsb, 4),
                "texture_lsb": round(score_texture_lsb, 4),
                "chunk_lsb": round(score_chunk_lsb, 4),
                "hugo_anomaly": round(float(score_hugo), 4)
            },
            "final_suspicion_score": f"{round(final_suspicion_score * 100, 2)}%",
            "final_suspicion_score_float": final_suspicion_score,
            "verdict": "STEGO_DETECTED" if is_stego else "CLEAN_IMAGE",
            "metadata": {
                "resolution": f"{image_gray.shape[1]}x{image_gray.shape[0]}",
                "threshold_used": self.suspicion_threshold,
                "texture_coverage": texture_coverage,
                "input_mode": "RGB" if is_rgb else "Grayscale"
            },
        }
