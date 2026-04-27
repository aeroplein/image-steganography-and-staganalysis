import numpy as np
from scipy.stats import chi2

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
        hist = np.bincount(image_matrix.ravel(), minlength=256)
        return hist
    
    def detect_lsb_anomalies(self, histogram_data):
        """Searches for LSB attacks using the Pairs of Values (PoV).
        Returns a suspicion score between 0.0 and 1.0.

        Score interpretation:
          close to 1.0 → high suspicion of LSB steganography
          close to 0.0 → natural distribution, likely clean

        How it works:
          LSB embedding equalises the frequencies of value pairs (2k, 2k+1),
          producing a large chi-square statistic.  A large statistic gives a
          very small p-value, so we return (1 − p_value) as the suspicion score.
        """
        chi_square_stats = 0.0
        valid_pairs = 0

        for i in range(128):
            even_observed = histogram_data[2 * i]
            odd_observed  = histogram_data[2 * i + 1]
            pair_total = even_observed + odd_observed

            # skip value pairs with insufficient data to ensure Chi-Square validity
            if pair_total < 5:
                continue

            valid_pairs += 1

            # Expected count if LSB were perfectly equalised
            expected = pair_total / 2.0
            chi_square_stats += ((even_observed - expected) ** 2) / expected
            chi_square_stats += ((odd_observed  - expected) ** 2) / expected

        # not enough data → assume clean
        if valid_pairs < 2:
            return 0.0

        degrees_of_freedom = valid_pairs - 1
        
        # Calculate p-value: probability that observed pairs fit the equalised model
        p_value = chi2.sf(chi_square_stats, degrees_of_freedom)
        
        # Square root scaling to make low-payload embedding more visible in UI
        suspicion = np.sqrt(p_value)
        return float(suspicion)

    def calculate_lsb_entropy(self, image_matrix):
        """
        Quantifies the randomness of the 0th bit plane; steganography pushes this toward 1.0.
        Returns the Shannon entropy (1-D feature).
        """
        lsb_plane = image_matrix & 1
        p1 = np.mean(lsb_plane)
        p0 = 1.0 - p1
        
        if p0 == 0 or p1 == 0:
            return 0.0
            
        entropy = - (p0 * np.log2(p0) + p1 * np.log2(p1))
        return float(entropy)


