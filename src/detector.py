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
        """Loads an image and performs LSB anomaly detection.
            p_value interpretation
            close to 1.0 pixel pairs are suspiciously uniform means likely stego
            close to 0.0 natural distribution likely clean
        """
        if not os.path.exists(image_path):
            return {"status": "error", "message":f"File not found: {image_path}"}
        
        image=cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            return {"status": "error", "message":"Failed to decode image."}
        

        histogram_global=self.spatial_analyzer.calculate_histogram(image)
        score_global_lsb=self.spatial_analyzer.detect_lsb_anomalies(histogram_global)

        texture_mask=self.image_processor.generate_texture_mask(image, threshold=15.0)
        texture_pixels=image[texture_mask]

        if len(texture_pixels)>1000:
            hist_texture=np.bincount(texture_pixels.flatten(), minlength=256)
            score_texture_lsb=self.spatial_analyzer.detect_lsb_anomalies(hist_texture)
        else:
            score_texture_lsb=0.0
        
        score_hugo=self.hugo_analyzer.detect_hugo_artifacts(image)
        final_suspicion_score=max(score_global_lsb, score_texture_lsb, score_hugo)
        is_stego=final_suspicion_score>self.suspicion_threshold

        return {
            "status": "success",
            "scores": {
                "global_lsb": round(score_global_lsb, 4),
                "texture_lsb": round(score_texture_lsb, 4),
                "hugo_anomaly": round(float(score_hugo), 4)
            },
            "final_suspicion_score": f"{round(final_suspicion_score * 100, 2)}%",
            "verdict": "STEGO_DETECTED" if is_stego else "CLEAN_IMAGE",
            "metadata": {
                "resolution": f"{image.shape[1]}x{image.shape[0]}",
                "threshold_used": self.suspicion_threshold,
            },
        }
