import cv2
import os
from spatial import SpatialAnalyzer

class SteganalysisDetector:
    """Main controller class for image steganalysis.
    """

    def __init__(self, suspicion_threshold=0.95):
        self.analyzer=SpatialAnalyzer()
        self.suspicion_threshold=suspicion_threshold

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
        
        histogram = self.analyzer.calculate_histogram(image)

        p_value = self.analyzer.detect_lsb_anomalies(histogram)

        is_stego =p_value > self.suspicion_threshold

        return {
            "status": "success",
            "chi_square_p_value": round(p_value, 4),
            "suspicion_score": f"{round(p_value * 100, 2)}%",
            "verdict": "STEGO_DETECTED" if is_stego else "CLEAN_IMAGE",
            "metadata": {
                "resolution": f"{image.shape[1]}x{image.shape[0]}",
                "threshold_used": self.suspicion_threshold,
            },
        }
