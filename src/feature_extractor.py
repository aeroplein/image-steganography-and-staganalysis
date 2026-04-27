import numpy as np
import cv2
from .hugo import HugoAnalyzer
from .spatial import SpatialAnalyzer
from .image_processor import ImageProcessor

class FeatureExtractor:
    """
    Constructs a rich feature vector for steganalysis ML.
    
    FAST version — avoids the heavy run_detection_from_array() pipeline.
    
    Strategy: Focus on GREEN channel (where stego is embedded) and use
    cross-channel relationships as discriminative features.
    
    Feature groups:
      1. Green-channel SPAM                     → 98 dims
      2. Green - Red difference SPAM            → 98 dims
      3. Green - Blue difference SPAM           → 98 dims
      4. PAH green + PAH red (comparison)       → 24 dims
      5. SRM residual stats (green + red)       → 12 dims
      6. Bit-plane stats (green + red)          → 12 dims
      7. Histogram CF green                     → 12 dims
      8. Per-channel LSB chi-square             → 3 dims
      9. Cross-channel LSB correlation          → 4 dims
      10. LSB entropy + smoothing residuals     → 3 dims
    Total: ~364 dims
    """
    def __init__(self):
        self.hugo_analyzer = HugoAnalyzer()
        self.spatial_analyzer = SpatialAnalyzer()
        self.image_processor = ImageProcessor()
        self._srm_kernels = self._build_srm_kernels()

    @staticmethod
    def _build_srm_kernels():
        """3 high-pass filter kernels inspired by SRM."""
        k1 = np.array([[ 0,  0,  0],
                        [ 0, -1,  1],
                        [ 0,  0,  0]], dtype=np.float64)
        k2 = np.array([[ 0,  1,  0],
                        [ 1, -4,  1],
                        [ 0,  1,  0]], dtype=np.float64)
        k3 = np.array([[-1,  2, -1],
                        [ 2, -4,  2],
                        [-1,  2, -1]], dtype=np.float64)
        return [k1, k2, k3]

    def _compute_srm_stats(self, channel):
        """SRM residual statistics → 6 features per channel."""
        features = []
        ch = channel.astype(np.float64)
        for k in self._srm_kernels:
            r = cv2.filter2D(ch, cv2.CV_64F, k)
            features.append(float(np.mean(np.abs(r))))
            features.append(float(np.std(r)))
        return features

    @staticmethod
    def _compute_pah(channel):
        """Pixel Adjacency Histogram → 12 features."""
        lsb = channel & 1
        # Horizontal
        h_code = lsb[:, :-1].ravel() * 2 + lsb[:, 1:].ravel()
        h = np.bincount(h_code, minlength=4).astype(np.float64)
        ht = h.sum()
        if ht > 0: h /= ht
        # Vertical
        v_code = lsb[:-1, :].ravel() * 2 + lsb[1:, :].ravel()
        v = np.bincount(v_code, minlength=4).astype(np.float64)
        vt = v.sum()
        if vt > 0: v /= vt
        return list(h) + list(v) + [
            h[0]+h[3]-h[1]-h[2],
            v[0]+v[3]-v[1]-v[2],
            h[0]-h[3],
            v[0]-v[3],
        ]

    @staticmethod
    def _compute_bitplane_stats(channel):
        """Bit-plane entropy + run-length ratio for bits 0,1,2 → 6 features."""
        features = []
        for bit in range(3):
            flat = ((channel >> bit) & 1).ravel()
            p1 = np.mean(flat)
            p0 = 1.0 - p1
            ent = -(p0*np.log2(p0+1e-12) + p1*np.log2(p1+1e-12)) if (p0 > 0 and p1 > 0) else 0.0
            trans = np.sum(flat[:-1] != flat[1:])
            run = 1.0 - trans / max(len(flat)-1, 1)
            features.extend([float(ent), float(run)])
        return features

    @staticmethod
    def _compute_hist_cf(channel, n=12):
        """Histogram Characteristic Function magnitudes → n features."""
        hist = np.bincount(channel.ravel(), minlength=256).astype(np.float64)
        t = hist.sum()
        if t > 0: hist /= t
        cf = np.fft.fft(hist)
        return list(np.abs(cf[1:n+1]))

    def _compute_lsb_chi2(self, channel):
        """Quick global chi-square LSB score → 1 feature."""
        h = np.bincount(channel.ravel(), minlength=256)
        return self.spatial_analyzer.detect_lsb_anomalies(h)

    @staticmethod
    def _compute_cross_channel_lsb_correlation(ch1, ch2):
        """
        Cross-channel LSB correlation features.
        In clean images, LSB patterns between channels are correlated.
        Stego embedding breaks this correlation in the modified channel.
        Returns 4 features.
        """
        lsb1 = (ch1 & 1).ravel().astype(np.float64)
        lsb2 = (ch2 & 1).ravel().astype(np.float64)
        
        # XOR rate: fraction of pixels where LSBs differ
        xor_rate = np.mean(lsb1 != lsb2)
        
        # Correlation coefficient
        m1, m2 = np.mean(lsb1), np.mean(lsb2)
        s1, s2 = np.std(lsb1), np.std(lsb2)
        if s1 > 0 and s2 > 0:
            corr = np.mean((lsb1 - m1) * (lsb2 - m2)) / (s1 * s2)
        else:
            corr = 0.0
        
        return [float(xor_rate), float(corr)]

    def extract_features(self, image):
        """Extract rich feature vector — fast path."""
        if len(image.shape) == 3:
            g = image[:, :, 1]
            r = image[:, :, 0]
            b = image[:, :, 2]
            is_color = True
        else:
            g = r = b = image
            is_color = False

        # 1) Green-channel SPAM (98) — primary stego signal
        spam_g = self.hugo_analyzer.compute_spam_feature_vector(g)

        # 2-3) Cross-channel difference SPAM (98 + 98)
        # These capture HOW the green channel deviates from red/blue
        # In stego images, these differences are altered
        if is_color:
            diff_gr = np.clip(g.astype(np.int16) - r.astype(np.int16) + 128, 0, 255).astype(np.uint8)
            diff_gb = np.clip(g.astype(np.int16) - b.astype(np.int16) + 128, 0, 255).astype(np.uint8)
        else:
            diff_gr = g
            diff_gb = g
        spam_gr = self.hugo_analyzer.compute_spam_feature_vector(diff_gr)
        spam_gb = self.hugo_analyzer.compute_spam_feature_vector(diff_gb)

        # 4) PAH on green AND red (for comparison) (12 + 12 = 24)
        pah_g = self._compute_pah(g)
        pah_r = self._compute_pah(r)

        # 5) SRM residual stats on green AND red (6 + 6 = 12)
        srm_g = self._compute_srm_stats(g)
        srm_r = self._compute_srm_stats(r)

        # 6) Bit-plane stats on green AND red (6 + 6 = 12)
        bps_g = self._compute_bitplane_stats(g)
        bps_r = self._compute_bitplane_stats(r)

        # 7) Histogram CF on green (12)
        cf = self._compute_hist_cf(g)

        # 8) Per-channel LSB chi-square (3)
        chi = [self._compute_lsb_chi2(g),
               self._compute_lsb_chi2(r),
               self._compute_lsb_chi2(b)]

        # 9) Cross-channel LSB correlation (G-R, G-B) (4)
        xcorr_gr = self._compute_cross_channel_lsb_correlation(g, r)
        xcorr_gb = self._compute_cross_channel_lsb_correlation(g, b)

        # 10) LSB entropy + smoothing residuals (3)
        ent = [self.spatial_analyzer.calculate_lsb_entropy(g)]
        sm_mean, sm_std = self.image_processor.calculate_smoothing_residuals(g)
        smooth = [sm_mean, sm_std]

        return np.concatenate([
            spam_g,      # 98
            spam_gr,     # 98
            spam_gb,     # 98
            pah_g,       # 12
            pah_r,       # 12
            srm_g,       # 6
            srm_r,       # 6
            bps_g,       # 6
            bps_r,       # 6
            cf,          # 12
            chi,         # 3
            xcorr_gr,    # 2
            xcorr_gb,    # 2
            ent,         # 1
            smooth,      # 2
        ]).astype(np.float32)  # total: 364
