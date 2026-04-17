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
            residuals[key]= np.clip(residuals[key], -self.T, self.T)
        return residuals


    def build_transition_matrices(self, residuals):
        size = 2*self.T+1
        matrices={}

        for direction, res in residuals.items():
            matrix=np.zeros((size,size),dtype=np.float16)
            flat=res.ravel()

            for k in range(len(flat)-1):
                row=flat[k]+self.T
                col=flat[k+1]+self.T
                matrix[row, col]+=1

            row_sums=matrix.sum(axis=1, keepdims=True)
            row_sums[row_sums==0]=1
            matrices[direction]=matrix/row_sums
        return matrices

    def compute_spam_feature_vector(self, gray_image):
        residuals=self.compute_spam_residuals(gray_image)
        matrices=self.build_transition_matrices(residuals)

        #this gives the avg of direction pairs.
        avg_straight_directions=(matrices["horizontal"]+matrices["vertical"])/2.0
        avg_diagonal_directions=(matrices["diagonal"]+matrices["minor-diagonal"])/2.0

        feature_vector=np.concatenate([avg_straight_directions.ravel(), avg_diagonal_directions.ravel()])
        return feature_vector

    def compute_distortion_map(self, gray_image):
        img=gray_image.astype(np.float64)
        rows, cols=img.shape
        rho=np.zeros_like(img, dtype=np.float64)

        for di in range(-1, 2):
            for dj in range(-1, 2):
                if di==0 and dj==0:
                    continue
                r_start=max(0, -di)
                r_end=rows-max(0,di)
                c_start=max(0, -dj)
                c_end=cols-max(0, dj)

                neighbor=img[r_start+di: r_end+di, c_start+dj:c_end+dj]
                center=img[r_start:r_end, c_start:c_end]

                diff_original=np.abs(center-neighbor)

                diff_plus=np.abs((center+1)-neighbor)
                diff_minus=np.abs((center-1)-neighbor)

                cost_plus=np.abs(diff_plus-diff_original)
                cost_minus=np.abs(diff_minus-diff_original)
                cost=np.minimum(cost_plus, cost_minus)
                rho[r_start:r_end, c_start:c_end]+=cost

        rho[rho==0]=1e-10
        return rho


        
