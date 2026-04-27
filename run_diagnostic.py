import os
import cv2
import numpy as np
from src.feature_extractor import FeatureExtractor
from src.image_processor import ImageProcessor

def run_diagnostic():
    extractor = FeatureExtractor()
    processor = ImageProcessor()
    
    dataset_path = "dataset"
    categories = {"Clean_Images": 0, "Stego_Images": 1}
    
    data_by_label = {0: [], 1: []}
    nans_found = 0
    
    print("🚀 Running FULL Dataset Diagnostic (checking every image)...")
    
    for category, label in categories.items():
        dir_path = os.path.join(dataset_path, category)
        if not os.path.exists(dir_path): continue
        
        print(f"📂 Scanning {category}...")
        for root, _, files in os.walk(dir_path):
            for filename in files:
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp')):
                    img_path = os.path.join(root, filename)
                    img = processor.read_image(img_path)
                    if img is not None:
                        features = extractor.extract_features(img)
                        # Check for NaNs
                        if np.isnan(features).any() or np.isinf(features).any():
                            nans_found += 1
                        else:
                            data_by_label[label].append(features)

    if not data_by_label[0] or not data_by_label[1]:
        print("🛑 Error: Missing data for one of the classes.")
        return

    feature_names = [
        "global_lsb", "lsb_s2", "lsb_s4", "lsb_s8", 
        "hugo_l1_dist", "hugo_norm_dev", "hugo_baseline",
        "tex_lsb", "tex_coverage"
    ]
    
    c_f = np.array(data_by_label[0])
    s_f = np.array(data_by_label[1])
    
    print(f"\n✅ Total images processed: {len(c_f) + len(s_f)}")
    print(f"⚠️ NaN/Inf features found: {nans_found}")

    print("\n📊 Global Feature Means (Clean vs Stego):")
    print(f"{'Feature':<15} | {'Clean':<10} | {'Stego':<10} | {'Diff %':<10}")
    print("-" * 55)
    
    for i, name in enumerate(feature_names):
        c_mean = np.mean(c_f[:, i])
        s_mean = np.mean(s_f[:, i])
        diff = ((s_mean - c_mean) / (c_mean + 1e-9)) * 100
        print(f"{name:<15} | {c_mean:<10.4f} | {s_mean:<10.4f} | {diff:<10.2f}%")

    print("\n🧐 Diagnosis:")
    if abs(np.mean(c_f[:, 6]) - np.mean(s_f[:, 6])) > 0.01:
        print("-> ALERT: Huge difference in HUGO Baseline (Complexity).")
        print("   This means your Stego images are systematically smoother than Clean images.")
        print("   Are they compressed differently?")
    
    if nans_found > 0:
        print(f"-> ALERT: Found {nans_found} images with invalid features. This will break the model.")

if __name__ == "__main__":
    run_diagnostic()
