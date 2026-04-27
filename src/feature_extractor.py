import numpy as np
import cv2
from .detector import SteganalysisDetector

class FeatureExtractor:
    """
    Constructs the feature vector for Machine Learning.
    - Optimized: Retrieves all features from detector's results in ONE pass.
    """
    def __init__(self):
        self.detector = SteganalysisDetector()

    def extract_features(self, image):
        # 1. Basic Image Processing
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # 2. Extract RICH SPAM features (Transitions)
        # This gives us ~100 high-order statistical features
        spam_features = self.detector.hugo_analyzer.compute_spam_feature_vector(gray)
        
        # 3. Add LSB Statistics (Global + Multi-scale)
        results = self.detector.run_detection_from_array(image, include_ml=False)
        meta = results["metadata"]
        lsb_features = [results["scores"]["global_lsb"]] + meta.get("lsb_scales", [0.0, 0.0, 0.0])
        
        # 4. Add HUGO Metadata
        hugo_meta = [
            meta.get("hugo_normalized_dev", 0.0),
            meta.get("hugo_baseline", 1.0)
        ]

        # Combine into one Rich Feature Vector (~105 dimensions)
        return np.concatenate([spam_features, lsb_features, hugo_meta]).astype(np.float32)

