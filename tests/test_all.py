import os
import sys
import cv2
import numpy as np
import joblib
import zlib
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import chi2

# Ensure we can import from src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from image_processor import ImageProcessor
from spatial import SpatialAnalyzer
from hugo import HugoAnalyzer
from detector import SteganalysisDetector
from feature_extractor import FeatureExtractor
from stepic import encode

# --- 1. Utility Functions (from final_test.py & app_test.py) ---
def _msg_to_bits(msg: str) -> np.ndarray:
    raw = msg.encode("utf-8")
    compressed = zlib.compress(raw)
    length_bytes = len(compressed).to_bytes(4, "big")
    data = length_bytes + compressed
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    return bits

def embed_lsb_manual(gray: np.ndarray, msg: str):
    bits = _msg_to_bits(msg)
    flat = gray.ravel().copy()
    if len(bits) > len(flat):
        raise ValueError(f"Too large: {len(bits)} bits for {len(flat)} pixels")
    flat[:len(bits)] = (flat[:len(bits)] & 0xFE) | bits
    return flat.reshape(gray.shape), len(bits)

def embed_hugo_message(gray: np.ndarray, msg: str, hugo_analyzer):
    raw = msg.encode("utf-8")
    length_bytes = len(raw).to_bytes(4, "big")
    data = length_bytes + raw
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    
    rho = hugo_analyzer.compute_distortion_map(gray)
    sorted_idx = np.argsort(rho.ravel())
    if len(bits) > len(sorted_idx):
        raise ValueError("Too large")
    stego_flat = gray.ravel().copy().astype(np.int16)
    target_pixels = sorted_idx[:len(bits)]
    for i, bit in enumerate(bits):
        px_idx = target_pixels[i]
        current_lsb = stego_flat[px_idx] & 1
        if current_lsb != bit:
            if stego_flat[px_idx] >= 255:
                stego_flat[px_idx] -= 1
            else:
                stego_flat[px_idx] += 1
    return np.clip(stego_flat, 0, 255).astype(np.uint8).reshape(gray.shape)

# --- 2. Testing Logic ---

def test_image_processor():
    print("\n--- Testing Image Processor ---")
    processor = ImageProcessor()
    # Find any clean image to test
    import glob
    files = glob.glob("../dataset/Clean_Images/**/*.tiff", recursive=True)
    if not files:
        print("No test image found for processor test.")
        return
    test_image_path = files[0]

    try:
        rgb_image = processor.read_image(test_image_path)
        assert len(rgb_image.shape) == 3, "RGB image must have 3 dimensions!"
        print("✅ TEST PASSED: Image successfully read as 3-channel RGB NumPy array.")
        
        gray_image = processor.to_grayscale(rgb_image)
        assert len(gray_image.shape) == 2, "Grayscale image must have exactly 2 dimensions!"
        print("✅ TEST PASSED: Image successfully converted to 2D Grayscale.")
    except Exception as e:
        print(f"❌ TEST FAILED: {e}")

def test_full_pipeline():
    print("\n--- Testing Full Detection Pipeline ---")
    import glob
    files = glob.glob("../dataset/Clean_Images/**/*.tiff", recursive=True)
    if not files: return
    img_path = files[0]
    
    original_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    ha = HugoAnalyzer()
    detector = SteganalysisDetector(suspicion_threshold=0.5)

    print("\n[Clean Image]")
    res_clean = detector.run_detection(img_path)
    print(f"Verdict: {res_clean['verdict']} | Score: {res_clean['final_suspicion_score']}")

    print("\n[LSB Stego (Random Bits)]")
    bits = np.random.randint(0, 2, original_gray.size)
    flat = (original_gray.ravel().copy() & 0xFE) | bits
    stego_lsb = flat.reshape(original_gray.shape)
    cv2.imwrite("temp_lsb.png", stego_lsb)
    res_lsb = detector.run_detection("temp_lsb.png")
    print(f"Verdict: {res_lsb['verdict']} | Score: {res_lsb['final_suspicion_score']}")

    print("\n[HUGO Stego (50% Payload)]")
    msg_len = int(original_gray.size * 0.5 // 8) - 4
    secret_msg = os.urandom(msg_len).hex()[:msg_len]
    stego_hugo = embed_hugo_message(original_gray, secret_msg, ha)
    cv2.imwrite("temp_hugo.png", stego_hugo)
    res_hugo = detector.run_detection("temp_hugo.png")
    print(f"Verdict: {res_hugo['verdict']} | Score: {res_hugo['final_suspicion_score']}")

    for f in ["temp_lsb.png", "temp_hugo.png"]:
        if os.path.exists(f): os.remove(f)

def test_sensitivity():
    print("\n--- Testing Model Sensitivity ---")
    model_path = "../src/models/stego_model.joblib"
    if not os.path.exists(model_path):
        print("🛑 Model not found. Please run train_model.py first.")
        return
    
    pipeline = joblib.load(model_path)
    extractor = FeatureExtractor()
    hugo = HugoAnalyzer()

    import glob
    files = glob.glob("../dataset/Clean_Images/**/*.tiff", recursive=True)
    if not files: return
    test_img_path = files[0]
    
    pil_img = Image.open(test_img_path).convert('RGB')
    img_array = np.array(pil_img)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    payload_rates = [0.1, 0.3, 0.5]
    for rate in payload_rates:
        # HUGO
        hugo_stego = img_array.copy()
        result = hugo.simulate_stc_embedding(gray, rate)
        hugo_stego[:, :, 1] ^= result["estimated_change_map"].astype(np.uint8)
        features = extractor.extract_features(hugo_stego)
        hugo_score = pipeline.predict_proba([features])[0][2]
        
        # LSB
        msg_len = int(rate * img_array.size / 8)
        lsb_payload = b"X" * msg_len
        try:
            lsb_stego = np.array(encode(pil_img, lsb_payload))
            features = extractor.extract_features(lsb_stego)
            lsb_score = pipeline.predict_proba([features])[0][1]
        except:
            lsb_score = 0
            
        print(f"Payload {rate*100:>2.0f}% | HUGO Score: {hugo_score:.2f} | LSB Score: {lsb_score:.2f}")

if __name__ == '__main__':
    # Execute all tests
    test_image_processor()
    test_full_pipeline()
    test_sensitivity()
