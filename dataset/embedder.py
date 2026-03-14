import os
import random
from PIL import Image
from stepic import encode
import string
import random

# FOLDER PATHS 
temiz_klasor = "dataset/Clean_Images"
stego_klasor = "dataset/Stego_Images"

# If stego folder doesn't exist create it, if exists clean it (for a fresh start)
if not os.path.exists(stego_klasor):
    os.makedirs(stego_klasor)
else:
    for dosya in os.listdir(stego_klasor):
        dosya_yolu = os.path.join(stego_klasor, dosya)
        if os.path.isfile(dosya_yolu):
            os.remove(dosya_yolu)

def generate_payload(size_in_kb):
    """Generated a random text payload of the given size in KB."""
    num_chars=int(size_in_kb*1024)
    random_text=''.join(random.choices(string.ascii_letters+string.digits+" ", k=num_chars))
    return random_text.encode('utf-8')


messages=[
    generate_payload(5), #5kb
    generate_payload(30), #30kb
    generate_payload(80) #80kb
]
print(f"Payloads generated. Sizes: {[len(m) for m in messages]} bytes.")
print("Embedding process started...")

# Scan files in clean folder
dosyalar = []
for root, dirs, files in os.walk(temiz_klasor):
    for f in files:
        if f.endswith('.tiff') or f.endswith('.png'):
            dosyalar.append(os.path.join(root, f))

# Shuffle list so it doesn't always pick the same (first) images
random.shuffle(dosyalar)

# Process first 20 (or however many you want)
count = 0
for tam_yol in dosyalar[:50]:
    dosya_adi = os.path.basename(tam_yol) # Get name before try block for error reporting
    
    try:
        # Open image
        with Image.open(tam_yol) as img:
            # Convert to RGB for Stepic (prevents CMYK or Grayscale errors)
            img = img.convert('RGB')
            
            # Which message to embed? (Cycles through messages)
            msg_index = count % len(messages)
            mesaj = messages[msg_index]
            mesaj_tipi = ["low density-5kb", "medium density-30kb", "high density-80kb"][msg_index]
            
            # EMBED DATA (LSB Method)
            stego_img = encode(img, mesaj)
            
            # SAVE (Split filename and extension correctly)
            ad, uzanti = os.path.splitext(dosya_adi)
            yeni_ad = f"{ad}_stego{uzanti}"
            
            # Save TIFF files without compression to prevent data corruption
            # PNG files do not accept the compression parameter
            if uzanti.lower() in ['.tiff', '.tif']:
                stego_img.save(os.path.join(stego_klasor, yeni_ad), compression=None)
            else:
                stego_img.save(os.path.join(stego_klasor, yeni_ad))
            
            count += 1
            print(f"{count}: {mesaj_tipi} data embedded into {dosya_adi}.")
                    
    except Exception as e:
        print(f"Error occurred ({dosya_adi}): {e}")

print(f"\nProcess complete! {count} stego images ready.")