import numpy as np
import cv2
from PIL import Image
import stepic
import os
import matplotlib.pyplot as plt

def get_test_image():
    # Try to find a standard test image in your dataset
    path = "dataset/Clean_Images/aerials/7.1.01.tiff"
    if os.path.exists(path):
        return path
    
    # Check if we can find any file in Clean_Images
    import glob
    files = glob.glob("dataset/Clean_Images/**/*.tiff", recursive=True)
    if files:
        return files[0]

    # Fallback/Default creation if not found
    print("[!] Sample image not found, creating a dummy gradient image.")
    dummy = np.zeros((512, 512, 3), dtype=np.uint8)
    for i in range(512):
        for j in range(512):
            dummy[i, j, 0] = (i + j) % 256
            dummy[i, j, 1] = (i * 2) % 256
            dummy[i, j, 2] = (j * 2) % 256
    cv2.imwrite("dummy_test.png", dummy)
    return "dummy_test.png"

def demonstrate_fragility():
    img_path = get_test_image()
    print(f"[IMAGE] Using image: {img_path}")
    
    original_pil = Image.open(img_path).convert('RGB')
    secret_data = b"SECRET_MESSAGE_STAX_2024_FRAGILITY_TEST"
    
    print(f"[EMBED] Embedding secret: '{secret_data.decode()}'")
    stego_pil = stepic.encode(original_pil, secret_data)
    stego_np = np.array(stego_pil)
    
    # 1. No Transformation
    try:
        extracted_orig = stepic.decode(stego_pil)
        print(f"[OK] Extraction (Original): {extracted_orig[:40]}")
    except Exception as e:
        print(f"[ERROR] Initial extraction failed: {e}")
        return

    # 2. Geometric Attack: Subtle Rotation (0.1 degrees - extremely subtle)
    # Even 0.1 degrees will trigger interpolation on almost every pixel
    rows, cols = stego_np.shape[:2]
    M = cv2.getRotationMatrix2D((cols/2, rows/2), 0.1, 1)
    # Using INTER_LINEAR (Bilinear Interpolation)
    rotated_np = cv2.warpAffine(stego_np, M, (cols, rows), flags=cv2.INTER_LINEAR)
    rotated_pil = Image.fromarray(rotated_np)
    
    print("[ROTATE] Applying 0.1 degree rotation (Bilinear Interpolation)...")
    try:
        extracted_rotated = stepic.decode(rotated_pil)
        # Often stepic will fail with error or return random bytes
        res_rot = f"Extracted: {extracted_rotated[:40]}" if extracted_rotated else "No data found"
    except Exception as e:
        res_rot = f"FAILED: Data Corrupted ({type(e).__name__})"

    # 3. Geometric Attack: Rescaling (99% -> 100%)
    print("[SCALE] Rescaling to 99% and back to 100%...")
    rescaled_np = cv2.resize(stego_np, (int(cols*0.99), int(rows*0.99)), interpolation=cv2.INTER_LINEAR)
    rescaled_np = cv2.resize(rescaled_np, (cols, rows), interpolation=cv2.INTER_LINEAR)
    rescaled_pil = Image.fromarray(rescaled_np)
    
    try:
        extracted_rescaled = stepic.decode(rescaled_pil)
        res_scale = f"Extracted: {extracted_rescaled[:40]}" if extracted_rescaled else "No data found"
    except Exception as e:
        res_scale = f"FAILED: Data Corrupted ({type(e).__name__})"

    print("\n" + "="*60)
    print("GEOMETRIC FRAGILITY ANALYSIS")
    print("="*60)
    print(f"Original Message:  {secret_data.decode()}")
    print(f"After Rotation:    {repr(res_rot)}")
    print(f"After Rescaling:   {repr(res_scale)}")
    print("="*60)
    
    # Visual comparison of LSBs
    stego_lsb = stego_np & 1
    rotated_lsb = rotated_np & 1
    
    # Calculate how many LSBs changed
    changed_bits = np.sum(stego_lsb != rotated_lsb)
    total_bits = stego_lsb.size
    error_rate = (changed_bits / total_bits) * 100
    
    print(f"[STATS] LSB Bit Change Rate after rotation: {error_rate:.2f}%")
    print("[INFO] (Even a 1% change usually destroys the steganographic chain)")

    # Visualize
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title("Stego Image (LSB)")
    # Show LSBs of Green channel for better visibility
    plt.imshow(stego_lsb[:,:,1], cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("Rotated Image (LSB)")
    plt.imshow(rotated_lsb[:,:,1], cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title("Corruption Map (XOR)")
    # Show where bits changed
    corruption = (stego_lsb[:,:,1] != rotated_lsb[:,:,1])
    plt.imshow(corruption, cmap='hot')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig("fragility_analysis.png")
    print("\n[OK] Visualization saved as 'fragility_analysis.png'")

if __name__ == "__main__":
    demonstrate_fragility()
