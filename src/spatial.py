import numpy as np
from scipy.stats import chisquare

class SpatialAnalyzer:
    """Class for performing Least Significant Bit (LSB) analysis
    in the spacial domain.
    """
    def extract_bit_planes(self, image_matrix):
        """Extracts the 0th bits (LSB) by taking mod(2) of the matrix.
        The reason for this is that the mod operation determines the remainder
        and that determines whether the lsb is even or not because there is two option
        even for 0 and odd for 1. What is being changed in the lsb attack is that 
        if the pixel has a value 155, by changin the lsb, making it 154 or 156.
        All in all, we measure the frequency of these lsb and try to catch a pattern here.
        """
        return image_matrix%2
    
    def calculate_histogram(self, image_matrix):
        """Calculates pixel distributions ranging from 0-255, 
        therefore 256 bins."""
        hist, _ = np.histogram(image_matrix.ravel(), minlength=256)
        return hist
    
    def detect_lsb_anomalies(self, histogram_data):
        """Searches for LSB attacks using the Pairs of Values (PoV).
        Returns an anomaly score (p-value) between 0.0 and 1.0 using
        the Chi-Square test.
        If our p-value is close to 1.0, this indicates a high prob of
        steganography. Close to 0.0 is considered clean.
        """

        chi_square_stats=0.0
        valid_pairs=0

        for i in range(128):
            
            even_observed = histogram_data[2*i]
            odd_observed = histogram_data[2*i+1]
            pair_total=even_observed+odd_observed

            if pair_total==0:
                continue

            valid_pairs+=1

            # buradan yarın devam edicem atlanan çiftleri saymayacağız ve beklenen frekansa bakacağız.

