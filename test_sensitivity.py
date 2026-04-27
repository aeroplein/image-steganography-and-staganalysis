import sys
import os

# Add the project root to sys.path so we can find 'src'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib
from PIL import Image
from stepic import encode
from src.hugo import HugoAnalyzer
from src.feature_extractor import FeatureExtractor

def test_sensitivity():
    # 1. Load the trained model
    model_path = "src/models/stego_model.joblib"
    if not os.path.exists(model_path):
        print("🛑 Error: Model not found. Please run train_model.py first.")
        return
    
    print("🧠 Loading trained model...")
    pipeline = joblib.load(model_path)
    extractor = FeatureExtractor()
    hugo = HugoAnalyzer()

    # 2. Pick a test image (using one from the Clean folder)
    test_img_path = "dataset/Clean_Images/aerials/7.1.01.tiff" # Common test image
    if not os.path.exists(test_img_path):
        # Fallback to any file in Clean_Images
        import glob
        files = glob.glob("dataset/Clean_Images/**/*.tiff", recursive=True)
        if not files:
            print("🛑 Error: No test image found.")
            return
        test_img_path = files[0]
    
    print(f"🖼️ Testing sensitivity on: {test_img_path}")
    pil_img = Image.open(test_img_path).convert('RGB')
    img_array = np.array(pil_img)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    payload_rates = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    hugo_confidences = []
    lsb_confidences = []

    print("\n📈 Analyzing HUGO and LSB sensitivity...")

    for rate in payload_rates:
        # --- Test HUGO ---
        # Simulate embedding at this rate
        hugo_stego = img_array.copy()
        result = hugo.simulate_stc_embedding(gray, rate)
        hugo_stego[:, :, 1] ^= result["estimated_change_map"].astype(np.uint8)
        
        features = extractor.extract_features(hugo_stego)
        # Get probability for class 2 (HUGO)
        probs = pipeline.predict_proba([features])[0]
        hugo_confidences.append(probs[2])
        
        # --- Test LSB ---
        # Stepic doesn't have a 'rate', so we'll approximate with message length
        msg_len = int(rate * img_array.size / 8) # bits to bytes
        lsb_payload = b"X" * msg_len
        try:
            lsb_stego_pil = encode(pil_img, lsb_payload)
            lsb_stego = np.array(lsb_stego_pil)
            features = extractor.extract_features(lsb_stego)
            probs = pipeline.predict_proba([features])[0]
            lsb_confidences.append(probs[1]) # Prob for class 1 (LSB)
        except:
            lsb_confidences.append(0)

        print(f"Payload {rate*100:>2.0f}% | HUGO Score: {hugo_confidences[-1]:.2f} | LSB Score: {lsb_confidences[-1]:.2f}")

    # 3. Plot the results
    plt.figure(figsize=(10, 6))
    plt.plot(payload_rates, hugo_confidences, 'ro-', label='HUGO Detection Confidence')
    plt.plot(payload_rates, lsb_confidences, 'bo-', label='LSB Detection Confidence')
    plt.axhline(y=0.5, color='gray', linestyle='--', label='Decision Threshold')
    plt.xlabel('Payload Rate (bpp)')
    plt.ylabel('Model Confidence (Probability)')
    plt.title('Steganalysis Model Sensitivity Analysis')
    plt.legend()
    plt.grid(True)
    
    output_plot = "sensitivity_test.png"
    plt.savefig(output_plot)
    print(f"\n✅ Sensitivity graph saved to: {output_plot}")

if __name__ == "__main__":
    test_sensitivity()
