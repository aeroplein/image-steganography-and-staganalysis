import sys
import os

# Add the project root to sys.path so we can find 'src'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import cv2
import numpy as np
from PIL import Image
from stepic import encode
import random
from src.hugo import HugoAnalyzer

# --- CONFIGURATION ---
SOURCE_DIR = "dataset/Clean_Images"
BASE_DIR = "dataset/Balanced_Dataset"
CLEAN_DIR = os.path.join(BASE_DIR, "Clean_Images")
LSB_DIR   = os.path.join(BASE_DIR, "Stego_LSB")
HUGO_DIR  = os.path.join(BASE_DIR, "Stego_HUGO")

# Ensure folders exist
for d in [CLEAN_DIR, LSB_DIR, HUGO_DIR]:
    if not os.path.exists(d):
        os.makedirs(d)

hugo_analyzer = HugoAnalyzer()

def embed_hugo_real(img_array, payload_rate=0.2):
    """Actually modifies pixels based on HUGO simulation."""
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    result = hugo_analyzer.simulate_stc_embedding(gray, payload_rate)
    change_map = result["estimated_change_map"]
    
    stego_array = img_array.copy()
    # Modify the Green channel LSB
    stego_array[:, :, 1] ^= change_map.astype(np.uint8)
    return stego_array

def generate_balanced_data():
    print("Starting Triple-Folder Dataset Generation...")
    
    files = []
    for root, _, filenames in os.walk(SOURCE_DIR):
        for f in filenames:
            if f.lower().endswith(('.png', '.tiff', '.tif', '.bmp', '.jpg', '.jpeg')):
                files.append(os.path.join(root, f))
    
    print(f"Found {len(files)} source images.")
    
    count = 0
    for path in files:
        name = os.path.basename(path)
        base_name, ext = os.path.splitext(name)
        
        try:
            # 1. Load Original
            pil_img = Image.open(path).convert('RGB')
            img_array = np.array(pil_img)
            
            # 2. Save CLEAN version (Re-saved as Uncompressed TIFF)
            clean_name = f"{base_name}_clean.tiff"
            pil_img.save(os.path.join(CLEAN_DIR, clean_name), compression=None)
            
            # 3. Create LSB version
            # Using a large 10KB message for a strong 'optimally long' signal
            lsb_payload = b"OPTIMAL_PAYLOAD_DATA_" * 500 
            stego_lsb_img = encode(pil_img, lsb_payload)
            lsb_name = f"{base_name}_lsb.tiff"
            stego_lsb_img.save(os.path.join(LSB_DIR, lsb_name), compression=None)
            
            # 4. Create HUGO version
            # Using 0.4 payload rate for a very strong adaptive signal
            stego_hugo_array = embed_hugo_real(img_array, payload_rate=0.4)
            stego_hugo_img = Image.fromarray(stego_hugo_array)
            hugo_name = f"{base_name}_hugo.tiff"
            stego_hugo_img.save(os.path.join(HUGO_DIR, hugo_name), compression=None)
            
            count += 1
            print(f"\rProgress: {count}/{len(files)} images processed (Clean, LSB, and HUGO created for each)", end='')
            
        except Exception as e:
            print(f"\nError processing {name}: {e}")

    print(f"\n\nBalanced dataset ready in {BASE_DIR}")
    print(f"Folders: Clean_Images, Stego_LSB, Stego_HUGO ({count} images each)")

if __name__ == "__main__":
    generate_balanced_data()
