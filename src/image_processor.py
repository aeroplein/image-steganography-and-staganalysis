import os
import cv2
import numpy as np

class ImageProcessor:
    """
    A class for essential image processing tasks in a steganography 
    and steganalysis workflow using OpenCV and NumPy.
    """

    def read_image(self, filepath):
        """
        Reads an image from the specified filepath, converts it from BGR to RGB,
        and returns it as a NumPy matrix.

        Args:
            filepath (str): The path to the image file.

        Returns:
            np.ndarray: The image represented as an RGB NumPy array.

        Raises:
            FileNotFoundError: If the specified file does not exist.
            ValueError: If the image cannot be read or decoded by OpenCV.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"The file at {filepath} does not exist.")
        
        # Reads the image using NumPy and OpenCV
        image_data = np.fromfile(filepath, dtype=np.uint8)
        image_bgr = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        
        if image_bgr is None:
            raise ValueError(f"Failed to read the image at {filepath}. It might be corrupted or in an unsupported format.")
            
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        return image_rgb

    def to_grayscale(self, image_matrix):
        """
        Converts an RGB image matrix to grayscale.

        Args:
            image_matrix (np.ndarray): The image matrix to convert.

        Returns:
            np.ndarray: The grayscale image matrix.
            
        Raises:
            ValueError: If the input has an unsupported shape.
        """
        if len(image_matrix.shape) == 3 and image_matrix.shape[2] == 3:
            # Grayscale conversion acts as a low-pass filter and destroys stego signals.
            # We return the Green channel instead, which is heavily used by our stego algorithms.
            return image_matrix[:, :, 1]
        # If the image has exactly 2 dimensions, it is already grayscale
        elif len(image_matrix.shape) == 2:
            return image_matrix
        else:
            raise ValueError("Unsupported image shape. Expected a 3-channel RGB image or a 2D grayscale image.")

    def compute_texture_map(self, gray_image) -> np.ndarray:
        """
            TODO: Doctstring yaz.
        """
        if len(gray_image.shape) != 2:
            raise ValueError("Input must be a 2D grayscale image.")
        sobel_x= cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)

        magnitude=np.sqrt(sobel_x**2+sobel_y**2)
        return magnitude.astype(np.float32)

    def generate_texture_mask(self, gray_image, threshold=15.0):
        """
        TODO: generate docstring
        """
        texture_map= self.compute_texture_map(gray_image)
        return texture_map>=threshold

    def calculate_smoothing_residuals(self, image_matrix):
        """
        Calculates the mean and standard deviation of |Image - GaussianBlurred|.
        This 2-D feature captures high-frequency 'stego grit' introduced by modifications.
        """
        # Ensure the image is in float32 for accurate difference calculation
        img_float = image_matrix.astype(np.float32)
        blurred = cv2.GaussianBlur(img_float, (5, 5), 0)
        
        residual = np.abs(img_float - blurred)
        return float(np.mean(residual)), float(np.std(residual))

    def calculate_fidelity_metrics(self, original, stego):
        """
        Calculates Mean Squared Error (MSE) and Peak Signal-to-Noise Ratio (PSNR).
        These metrics measure the visual impact of embedding. 
        Higher PSNR (usually > 50 dB) indicates the change is invisible to the human eye.
        """
        mse = np.mean((original.astype(np.float64) - stego.astype(np.float64))**2)
        if mse == 0:
            return 0.0, 100.0  # Perfectly identical
        
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        return float(mse), float(psnr)