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

    def simulate_stc_embedding(self, gray_image, payload_rate):
        rho=self.compute_distortion_map(gray_image)
        n_pixels=gray_image.size
        # payload rate: resmin toplam kapasitesine oranla ne kadar
        #  veri gizlemek istediğimizi belirten yüzdelik oran
        target_changes=payload_rate*n_pixels
        
        rho_flat = rho.ravel()

        def _capacity_diff(lam):
            # the probability of changing pixel
            p=np.exp(-lam*rho_flat)/(1+np.exp(-lam*rho_flat))
            # H: Binary Entropy (Capacity)
            H=-p*np.log2(p+1e-10)-(1-p)*np.log2(1-p+1e-10)
            # Difference between average capacity and target payload rate
            return (H.sum()/n_pixels)-payload_rate
            

        try:
            lam_opt=brentq(_capacity_diff, 1e-10, 1e4, xtol=1e-6)
        except ValueError:
            lam_opt=1.0
        
        exponents=np.clip(-lam_opt*rho_flat, -500, 0)
        prob_map=np.exp(exponents).reshape(gray_image.shape)

        change_map=prob_map>0.5
        total_distortion=np.sum(prob_map*rho)

        return {
            "embedding_probability_map": prob_map,
            "estimated_change_map": change_map,
            "total_expected_changed": float(prob_map.sum()),
            "payload_bpp":payload_rate,
            "total_distortion":float(total_distortion)
        }

    def detect_hugo_artifacts(self,  gray_image):
        """Analyzes the img for HUGO steganography by measuring the 
        symmetry breaking in spam transition matrices. Returns anomaly score
        between 0.0 and 1.0"""

        residuals=self.compute_spam_residuals(gray_image)
        matrices=self.build_transition_matrices(residuals)
        total_asymmetry=0.0

        #  in natural images, transition matrices are generally symmetric:
        # M[i,j]=M[j,i]
        # when data is hidden this eq. is disrupted
        for direction, matrix in matrices.items():
            # finding the difference between the matrix and its transpose
            asymmetry = np.abs(matrix-matrix.T)
            # add the avg asymm to the total
            total_asymmetry+=np.mean(asymmetry)
        
        avg_asymmetry=total_asymmetry/4.0
        # normalize the score between 0 and 1 mix-max or heuristic apprch
        anomaly_score = np.clip(avg_asymmetry*20.0, 0.0, 1.0)
        return anomaly_score
