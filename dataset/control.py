import os
from PIL import Image
from stepic import decode

# Folder to check
stego_klasor = "Stego_Images"

print(f"Reading hidden messages in '{stego_klasor}'...\n")

if not os.path.exists(stego_klasor):
    print("ERROR: Stego_Images folder not found!")
    exit()

count = 0
for dosya in os.listdir(stego_klasor):
    # Check only image files
    if dosya.lower().endswith(('.png', '.tiff', '.tif')):
        tam_yol = os.path.join(stego_klasor, dosya)
        
        try:
            with Image.open(tam_yol) as img:
                # Decode message
                gizli_mesaj = decode(img)
                
                print(f"File: {dosya}")
                print(f"Found Message: {gizli_mesaj}")
                print("-" * 40)
                count += 1
                
        except Exception as e:
            print(f"Error ({dosya}): {e}")

print(f"\nProcess complete. Total {count} files checked.")