import numpy as np
from scipy.optimize import brentq

class HugoAnalyzer:
    """
    TODO: write docstring.
    """
    def __init__(self, spam_order=1, spam_threshold=3):
        self.spam_order=spam_order
        self.T=spam_threshold

    def compute_spam_residuals(self, gray_image):
        img=gray_image.astype(np.int16)

        residuals={
            "horizontal": img[:, :-1]-img[:, 1:],
            "vertical": img[:-1, :]-img[1:, :],
            "diagonal": img[:-1, :-1]-img[1:, 1:],
            "minor-diagonal": img[:-1, 1:]-img[1:, :-1]
        }

        for key in residuals:
            residuals[key]= np.clip(resiudals[key], -self.T, self.T)
        return residuals