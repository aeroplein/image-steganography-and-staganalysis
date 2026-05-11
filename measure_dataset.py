import os
import numpy as np
from src.image_processor import ImageProcessor

def measure_dataset_fidelity():
    processor = ImageProcessor()
    dataset_path = "dataset/Balanced_Dataset"
    
    clean_dir = os.path.join(dataset_path, "Clean_Images")
    lsb_dir = os.path.join(dataset_path, "Stego_LSB")
    hugo_dir = os.path.join(dataset_path, "Stego_HUGO")
    
    # Results containers
    lsb_metrics = {"mse": [], "psnr": []}
    hugo_metrics = {"mse": [], "psnr": []}
    
    print("🔍 Scanning dataset for fidelity analysis...")
    
    # Get all clean files
    clean_files = [f for f in os.listdir(clean_dir) if f.endswith(".tiff")]
    total = len(clean_files)
    
    for i, f in enumerate(clean_files):
        base_name = f.replace("_clean.tiff", "")
        clean_path = os.path.join(clean_dir, f)
        
        # Load Clean image
        try:
            img_clean = processor.read_image(clean_path)
            # We focus on the Green channel as that's where the embedding happens
            green_clean = img_clean[:, :, 1]
        except Exception as e:
            print(f"Error reading {f}: {e}")
            continue

        # Check LSB pair
        lsb_file = f"{base_name}_lsb.tiff"
        lsb_path = os.path.join(lsb_dir, lsb_file)
        if os.path.exists(lsb_path):
            img_lsb = processor.read_image(lsb_path)
            mse, psnr = processor.calculate_fidelity_metrics(green_clean, img_lsb[:, :, 1])
            lsb_metrics["mse"].append(mse)
            lsb_metrics["psnr"].append(psnr)

        # Check HUGO pair
        hugo_file = f"{base_name}_hugo.tiff"
        hugo_path = os.path.join(hugo_dir, hugo_file)
        if os.path.exists(hugo_path):
            img_hugo = processor.read_image(hugo_path)
            mse, psnr = processor.calculate_fidelity_metrics(green_clean, img_hugo[:, :, 1])
            hugo_metrics["mse"].append(mse)
            hugo_metrics["psnr"].append(psnr)
            
        if (i + 1) % 50 == 0 or i == total - 1:
            print(f"   Progress: {i+1}/{total} images analyzed...")

    # Calculate final averages
    print("\n" + "="*40)
    print("📊 DATASET FIDELITY REPORT")
    print("="*40)
    
    if lsb_metrics["mse"]:
        avg_mse_lsb = np.mean(lsb_metrics["mse"])
        avg_psnr_lsb = np.mean(lsb_metrics["psnr"])
        print(f"🔹 LSB Steganography (Classic):")
        print(f"   - Average MSE:  {avg_mse_lsb:.6f}")
        print(f"   - Average PSNR: {avg_psnr_lsb:.2f} dB")
    
    print("-" * 40)
    
    if hugo_metrics["mse"]:
        avg_mse_hugo = np.mean(hugo_metrics["mse"])
        avg_psnr_hugo = np.mean(hugo_metrics["psnr"])
        print(f"🔹 HUGO Steganography (Adaptive):")
        print(f"   - Average MSE:  {avg_mse_hugo:.6f}")
        print(f"   - Average PSNR: {avg_psnr_hugo:.2f} dB")
        
    print("="*40)
    print("Interpretation:")
    print("- Higher PSNR (>50dB) means the embedding is mathematically 'Stealthy'.")
    print("- HUGO should have higher PSNR and lower MSE compared to LSB.")

if __name__ == "__main__":
    measure_dataset_fidelity()
