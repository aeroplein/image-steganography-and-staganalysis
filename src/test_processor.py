import numpy as np
from image_processor import ImageProcessor

### python src/test_processor.py

def test_image_processor():
    processor = ImageProcessor()
    test_image_path = r"C:\Users\musta\OneDrive\Masaüstü\Image Processing Proje\image-staganalysis\dataset\Clean_Images\misc\4.2.03.tiff" # Clean images dosyasından herhangi bi görselin file pathini koyabiliriz

    """Burayı değişelim relative file path koyalım absolute olmasın proje dosyasındaki root klasörden yola çıkarak olsun."""
    print("--- Starting Tests ---\n")

    # 1-  Normal Read & Type Validation
    try:
        rgb_image = processor.read_image(test_image_path)
        assert isinstance(rgb_image, np.ndarray), "Image should be a NumPy array!"
        assert len(rgb_image.shape) == 3, "RGB image must have 3 dimensions (H, W, C)!"
        assert rgb_image.shape[2] == 3, "RGB image must have 3 channels!"
        print(" TEST 1 PASSED: Image successfully read as 3-channel RGB NumPy array.")
    except Exception as e:
        print(f" TEST 1 FAILED: {e}")
        return # Stops testing if we can't even read the image

    # 2- Grayscale Conversion & Dimension Validation
    try:
        gray_image = processor.to_grayscale(rgb_image)
        assert isinstance(gray_image, np.ndarray), "Grayscale image should be a NumPy array!"
        assert len(gray_image.shape) == 2, "Grayscale image must have exactly 2 dimensions (H, W)!"
        print(" TEST 2 PASSED: Image successfully converted to 2D Grayscale.")
    except Exception as e:
        print(f" TEST 2 FAILED: {e}")

    # 3- Already Grayscale Check Logic
    try:
        gray_again = processor.to_grayscale(gray_image)
        assert gray_again.shape == gray_image.shape, "Grayscale image shape shouldn't change!"
        print(" TEST 3 PASSED: Grayscale logic successfully ignored an already grayscale image.")
    except Exception as e:
        print(f" TEST 3 FAILED: {e}")

    # 4- File Not Found Exception Check
    try:
        fake_path = r"C:\fake_folder\non_existent_image.png"
        processor.read_image(fake_path)
        print(" TEST 4 FAILED: Should have raised FileNotFoundError but didn't!")
    except FileNotFoundError:
        print(" TEST 4 PASSED: Successfully caught FileNotFoundError for missing file.")
    except Exception as e:
        print(f" TEST 4 FAILED: Caught wrong exception instead of FileNotFoundError: {e}")

    print("\n ALL TESTS ARE COMPLETED!")

if __name__ == "__main__":
    test_image_processor()