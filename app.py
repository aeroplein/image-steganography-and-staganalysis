import streamlit as st
from PIL import Image
import numpy as np 
import tempfile
import os
import io
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import sys
import cv2
from stepic import encode as stepic_encode, decode as stepic_decode

# Ensure src is in python path to import SteganalysisDetector
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from detector import SteganalysisDetector
from hugo import HugoAnalyzer
from spatial import SpatialAnalyzer
from image_processor import ImageProcessor

# ───────────────────────── page config ─────────────────────────
st.set_page_config("StegoDetector", page_icon="🔐", layout="wide", initial_sidebar_state="expanded")

# ───────────────────────── custom CSS ──────────────────────────
st.markdown("""
<style>
    /* ── sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
    [data-testid="stSidebar"] .stRadio label:hover { color: #a78bfa !important; }

    /* ── metric cards ── */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e1e2f 0%, #2a2a40 100%);
        border: 1px solid #3a3a5c;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 20px rgba(0,0,0,.35);
    }
    div[data-testid="stMetric"] label { color: #a78bfa !important; font-weight: 600; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #f1f1f1 !important; }

    /* ── verdict badges ── */
    .verdict-clean {
        background: linear-gradient(135deg, #064e3b 0%, #065f46 100%);
        border: 1px solid #10b981;
        border-radius: 10px; padding: 12px 24px;
        text-align: center; font-weight: 700; font-size: 1.15rem;
        color: #6ee7b7;
        box-shadow: 0 0 18px rgba(16,185,129,.25);
    }
    .verdict-stego {
        background: linear-gradient(135deg, #7f1d1d 0%, #991b1b 100%);
        border: 1px solid #ef4444;
        border-radius: 10px; padding: 12px 24px;
        text-align: center; font-weight: 700; font-size: 1.15rem;
        color: #fca5a5;
        box-shadow: 0 0 18px rgba(239,68,68,.25);
    }

    /* ── section headers ── */
    .section-header {
        background: linear-gradient(90deg, #a78bfa22 0%, transparent 100%);
        border-left: 4px solid #a78bfa;
        padding: 8px 16px;
        margin: 24px 0 12px 0;
        border-radius: 0 8px 8px 0;
        font-size: 1.1rem; font-weight: 600; color: #c4b5fd;
    }
</style>
""", unsafe_allow_html=True)

# ───────────────────────── sidebar nav ─────────────────────────
st.sidebar.title("🔐 StegoDetector")
st.sidebar.markdown("---")

# --- Konfigürasyon (Sidebar) ---
page = st.sidebar.radio(
    "Navigate",
    ["🔍 LSB & DCT Analysis", "🕵️ HUGO Steganography", "💬 Message Embedding"],
    index=0,
)
st.sidebar.markdown("---")
threshold = st.sidebar.slider("Şüphe Eşik Değeri (Suspicion Threshold)", min_value=0.0, max_value=1.0, value=0.95, step=0.01)
st.sidebar.markdown("---")
st.sidebar.caption("Deep Learning – Steganalysis Project")


# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE 1 – LSB & DCT Analysis  (teammate's pulled code)      ║
# ╚══════════════════════════════════════════════════════════════╝
if page == "🔍 LSB & DCT Analysis":
    st.title("StegoDetector: LSB and DCT Anomaly Analysis")

    uploaded_file = st.file_uploader("Upload the images to analyze-png or jpg", type=["png", "jpg", "jpeg"], key="lsb_uploader")

    if uploaded_file is not None:
        # görseli ram'e yüklüyoruz böyle
        image = Image.open(uploaded_file)
        
        # görselin rgb modda olduğundan emin oluyoruz burada
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # visualizer func için
        image_matrix = np.array(image)

        # --- Görsel Yükleme ve Hazırlık (Geçici Dosya) ---
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_file:
            image.save(temp_file.name)
            temp_path = temp_file.name

        with st.spinner("Analiz ediliyor... (Analyzing...)"):
            # --- Analiz Motorunu Çalıştırma ---
            detector = SteganalysisDetector(suspicion_threshold=threshold)
            result = detector.run_detection(temp_path)

        # Geçici dosyayı temizle
        if os.path.exists(temp_path):
            os.remove(temp_path)

        st.divider()

        # --- Nihai Karar (Verdict) Ekranı ---
        if result["status"] == "success":
            st.subheader("Analiz Sonucu (Analysis Result)")
            if result["verdict"] == "STEGO_DETECTED":
                st.error(f"🚨 ŞÜPHELİ (STEGO) - Risk Skoru: {result['final_suspicion_score']}")
            else:
                st.success(f"✅ TEMİZ (CLEAN) - Risk Skoru: {result['final_suspicion_score']}")

            # --- Detaylı Skor Tablosu ---
            st.markdown("#### Detaylı Skorlar (Detailed Scores)")
            m1, m2, m3 = st.columns(3)
            scores = result["scores"]
            m1.metric("Global LSB Riski", f"{scores.get('global_lsb', 0)*100:.1f}%")
            m2.metric("Dokulu Alan LSB Riski", f"{scores.get('texture_lsb', 0)*100:.1f}%")
            m3.metric("HUGO Anomali Skoru", f"{scores.get('hugo_anomaly', 0)*100:.1f}%")
        else:
            st.error(f"Analiz sırasında hata oluştu: {result.get('message', 'Bilinmeyen Hata')}")

        st.divider()
        st.subheader("Görsel Kanıt Sunumu (Visual Evidence)")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Orijinal Görsel**")
            st.image(image, use_container_width=True)
        
        with col2:
            st.markdown("**LSB Bit Düzlemi (Bit Plane)**")
            # LSB 0. bit görüntüleme
            gray_image = image.convert('L')
            gray_matrix = np.array(gray_image)
            lsb_plane = (gray_matrix & 1) * 255
            st.image(lsb_plane, use_container_width=True, clamp=True)
            st.caption("Eğer pikseller şifreli veri içeriyorsa rastgele/karıncalı bir desen oluşur.")

        with col3:
            st.markdown("**Renk Dağılımı (Histogram)**")
            # Histogram Pairs of Values için çizim
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.hist(gray_matrix.flatten(), bins=256, range=[0, 256], color='teal', alpha=0.7)
            ax.set_title("Piksel Değerleri Histogramı")
            ax.set_xlabel("Piksel Değeri")
            ax.set_ylabel("Frekans")
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
            st.caption("LSB steganografisi komşu piksel değerlerinin (ör. 2x ve 2x+1) frekanslarını birbirine yaklaştırır.")


# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE 2 – HUGO Steganography (Embed → Detect → Compare)     ║
# ╚══════════════════════════════════════════════════════════════╝
elif page == "🕵️ HUGO Steganography":
    st.title("🕵️ HUGO Steganography – Live Demo")
    st.markdown(
        "Upload a **clean** image → embed a hidden payload with HUGO simulation "
        "→ detect steganography on both images → compare performance."
    )

    # ── helpers ──────────────────────────────────────────────────
    hugo = HugoAnalyzer()
    spatial = SpatialAnalyzer()
    processor = ImageProcessor()

    def pil_to_gray(pil_img: Image.Image) -> np.ndarray:
        """Convert a PIL image to a uint8 grayscale numpy array."""
        rgb = np.array(pil_img.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    def hugo_embed(gray: np.ndarray, payload_rate: float):
        """
        Run HUGO STC-simulation embedding.
        Returns (stego_gray, embed_results_dict).
        """
        result = hugo.simulate_stc_embedding(gray, payload_rate)
        prob_map = result["embedding_probability_map"]

        # stochastic pixel flipping guided by the probability map
        rng = np.random.default_rng(42)
        flip_mask = rng.random(gray.shape) < prob_map

        stego = gray.copy().astype(np.int16)
        # randomly +1 or -1
        direction = rng.choice([-1, 1], size=gray.shape)
        stego[flip_mask] += direction[flip_mask]
        stego = np.clip(stego, 0, 255).astype(np.uint8)

        return stego, result

    def run_full_detection(gray: np.ndarray) -> dict:
        """Run all three detectors and return a results dict."""
        # 1. Global chi-square
        hist = spatial.calculate_histogram(gray)
        p_global = spatial.detect_lsb_anomalies(hist)

        # 2. Texture-masked chi-square
        texture_mask = processor.generate_texture_mask(gray, threshold=15.0)
        texture_coverage = float(texture_mask.sum()) / texture_mask.size
        texture_pixels = gray[texture_mask]
        if len(texture_pixels) > 1000:
            hist_tex = np.bincount(texture_pixels.flatten(), minlength=256)
            p_texture = spatial.detect_lsb_anomalies(hist_tex)
        else:
            p_texture = 0.0

        # 3. HUGO artifact detection (SPAM symmetry)
        p_hugo = float(hugo.detect_hugo_artifacts(gray))

        # hybrid decision
        scores = {"Global χ²": p_global, "Texture χ²": p_texture, "HUGO SPAM": p_hugo}
        dominant = max(scores, key=scores.get)
        p_final = scores[dominant]

        return {
            "p_global": p_global,
            "p_texture": p_texture,
            "p_hugo": p_hugo,
            "p_final": p_final,
            "dominant": dominant,
            "texture_coverage": texture_coverage,
            "is_stego": p_final > threshold,
        }

    def _plot_distortion(rho: np.ndarray):
        """Return a matplotlib figure of the HUGO distortion map."""
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(np.log10(rho + 1e-10), cmap="inferno")
        ax.set_title("HUGO Distortion Map (log₁₀ ρ)", fontsize=10, color="#c4b5fd")
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.82)
        fig.patch.set_facecolor("#1e1e2f")
        ax.title.set_color("#e0e0e0")
        return fig

    def _plot_prob_map(prob: np.ndarray):
        """Return a matplotlib figure of the embedding probability map."""
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(prob, cmap="magma", vmin=0, vmax=1)
        ax.set_title("Embedding Probability Map", fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.82)
        fig.patch.set_facecolor("#1e1e2f")
        ax.title.set_color("#e0e0e0")
        return fig

    def _plot_diff(clean: np.ndarray, stego: np.ndarray):
        """Amplified pixel-difference heatmap."""
        diff = np.abs(clean.astype(np.int16) - stego.astype(np.int16)).astype(np.uint8)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(diff * 50, cmap="hot")  # amplify for visibility
        ax.set_title("Pixel Difference (×50)", fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.82)
        fig.patch.set_facecolor("#1e1e2f")
        ax.title.set_color("#e0e0e0")
        return fig

    def _verdict_badge(is_stego: bool, label: str):
        cls = "verdict-stego" if is_stego else "verdict-clean"
        icon = "🚨 STEGO DETECTED" if is_stego else "✅ CLEAN IMAGE"
        st.markdown(f'<div class="{cls}">{label}: {icon}</div>', unsafe_allow_html=True)

    # ── Step 1: Upload ───────────────────────────────────────────
    st.markdown('<div class="section-header">📤 Step 1 – Upload a Clean Image</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Choose a PNG or JPEG image",
        type=["png", "jpg", "jpeg"],
        key="hugo_uploader",
    )

    if uploaded is not None:
        pil_img = Image.open(uploaded)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        gray_clean = pil_to_gray(pil_img)

        # ── Step 2: Configure & Embed ────────────────────────────
        st.markdown('<div class="section-header">⚙️ Step 2 – Configure HUGO Embedding</div>', unsafe_allow_html=True)

        col_cfg1, col_cfg2 = st.columns([1, 2])
        with col_cfg1:
            payload_rate = st.slider(
                "Payload rate (bpp)",
                min_value=0.05,
                max_value=0.80,
                value=0.40,
                step=0.05,
                help="Bits per pixel to embed. Higher = more data but easier to detect.",
            )
        with col_cfg2:
            st.info(
                f"**Image size:** {gray_clean.shape[1]}×{gray_clean.shape[0]} px  \n"
                f"**Total pixels:** {gray_clean.size:,}  \n"
                f"**Target payload:** {payload_rate} bpp → ~{int(payload_rate * gray_clean.size):,} bits"
            )

        if st.button("🔒 Embed with HUGO", type="primary", use_container_width=True):
            with st.spinner("Computing HUGO distortion map & STC embedding …"):
                stego_gray, embed_result = hugo_embed(gray_clean, payload_rate)
                rho = hugo.compute_distortion_map(gray_clean)

            # store in session
            st.session_state["stego_gray"] = stego_gray
            st.session_state["embed_result"] = embed_result
            st.session_state["gray_clean"] = gray_clean
            st.session_state["rho"] = rho
            st.session_state["pil_img"] = pil_img

        # ── Step 3: Show Embedding Results ───────────────────────
        if "stego_gray" in st.session_state:
            stego_gray = st.session_state["stego_gray"]
            embed_result = st.session_state["embed_result"]
            gray_clean = st.session_state["gray_clean"]
            rho = st.session_state["rho"]
            pil_img = st.session_state["pil_img"]

            st.markdown('<div class="section-header">📊 Step 3 – Embedding Results</div>', unsafe_allow_html=True)

            # metrics row
            em1, em2, em3, em4 = st.columns(4)
            em1.metric("Payload Rate", f"{embed_result['payload_bpp']:.2f} bpp")
            em2.metric("Expected Changes", f"{embed_result['total_expected_changed']:,.0f}")
            em3.metric("Total Distortion", f"{embed_result['total_distortion']:,.1f}")
            actual_changes = int(np.sum(gray_clean != stego_gray))
            em4.metric("Actual Flipped Pixels", f"{actual_changes:,}")

            # visual comparison
            st.markdown("#### 🖼️ Visual Comparison")
            vc1, vc2, vc3 = st.columns(3)
            with vc1:
                st.markdown("**Original (Clean)**")
                st.image(pil_img, use_container_width=True)
            with vc2:
                st.markdown("**Stego Image**")
                st.image(stego_gray, use_container_width=True, clamp=True)
            with vc3:
                st.markdown("**Pixel Difference (×50)**")
                st.pyplot(_plot_diff(gray_clean, stego_gray), use_container_width=True)

            # HUGO maps
            st.markdown("#### 🗺️ HUGO Analysis Maps")
            hm1, hm2 = st.columns(2)
            with hm1:
                st.pyplot(_plot_distortion(rho), use_container_width=True)
            with hm2:
                st.pyplot(_plot_prob_map(embed_result["embedding_probability_map"]), use_container_width=True)

            # ── Step 4: Detection ────────────────────────────────
            st.markdown('<div class="section-header">🔎 Step 4 – Detection & Performance</div>', unsafe_allow_html=True)

            if st.button("🔍 Run Detection on Both Images", type="primary", use_container_width=True):
                with st.spinner("Analyzing clean image …"):
                    res_clean = run_full_detection(gray_clean)
                with st.spinner("Analyzing stego image …"):
                    res_stego = run_full_detection(stego_gray)

                st.session_state["res_clean"] = res_clean
                st.session_state["res_stego"] = res_stego

            if "res_clean" in st.session_state:
                res_clean = st.session_state["res_clean"]
                res_stego = st.session_state["res_stego"]

                det1, det2 = st.columns(2)

                # ── Clean Image Results ──
                with det1:
                    st.markdown("##### 🟢 Clean Image")
                    _verdict_badge(res_clean["is_stego"], "Verdict")
                    st.markdown("")
                    dc1, dc2, dc3 = st.columns(3)
                    dc1.metric("Global χ²", f"{res_clean['p_global']:.4f}")
                    dc2.metric("Texture χ²", f"{res_clean['p_texture']:.4f}")
                    dc3.metric("HUGO SPAM", f"{res_clean['p_hugo']:.4f}")
                    st.metric("Hybrid Score", f"{res_clean['p_final']*100:.2f}%")
                    st.caption(f"Dominant analysis: **{res_clean['dominant']}** · Texture coverage: {res_clean['texture_coverage']*100:.1f}%")

                # ── Stego Image Results ──
                with det2:
                    st.markdown("##### 🔴 Stego Image")
                    _verdict_badge(res_stego["is_stego"], "Verdict")
                    st.markdown("")
                    ds1, ds2, ds3 = st.columns(3)
                    ds1.metric("Global χ²", f"{res_stego['p_global']:.4f}")
                    ds2.metric("Texture χ²", f"{res_stego['p_texture']:.4f}")
                    ds3.metric("HUGO SPAM", f"{res_stego['p_hugo']:.4f}")
                    st.metric("Hybrid Score", f"{res_stego['p_final']*100:.2f}%")
                    st.caption(f"Dominant analysis: **{res_stego['dominant']}** · Texture coverage: {res_stego['texture_coverage']*100:.1f}%")

                # ── Performance Summary ──
                st.markdown('<div class="section-header">📈 Performance Summary</div>', unsafe_allow_html=True)

                # Classification correctness
                clean_correct = not res_clean["is_stego"]   # should be clean
                stego_correct = res_stego["is_stego"]       # should be stego

                perf1, perf2, perf3, perf4 = st.columns(4)
                perf1.metric(
                    "Clean → Classified",
                    "✅ Correct" if clean_correct else "❌ False Positive",
                )
                perf2.metric(
                    "Stego → Classified",
                    "✅ Correct" if stego_correct else "❌ False Negative",
                )
                perf3.metric(
                    "Score Delta",
                    f"{(res_stego['p_final'] - res_clean['p_final'])*100:+.2f}%",
                )
                perf4.metric(
                    "HUGO Score Δ",
                    f"{(res_stego['p_hugo'] - res_clean['p_hugo'])*100:+.2f}%",
                )

                # bar chart comparison
                st.markdown("#### Score Comparison")
                fig_bar, ax_bar = plt.subplots(figsize=(8, 3.5))
                labels = ["Global χ²", "Texture χ²", "HUGO SPAM", "Hybrid"]
                clean_vals = [res_clean["p_global"], res_clean["p_texture"], res_clean["p_hugo"], res_clean["p_final"]]
                stego_vals = [res_stego["p_global"], res_stego["p_texture"], res_stego["p_hugo"], res_stego["p_final"]]

                x = np.arange(len(labels))
                w = 0.35
                bars1 = ax_bar.bar(x - w/2, clean_vals, w, label="Clean", color="#6ee7b7", edgecolor="#064e3b")
                bars2 = ax_bar.bar(x + w/2, stego_vals, w, label="Stego", color="#fca5a5", edgecolor="#7f1d1d")
                ax_bar.axhline(threshold, color="#facc15", ls="--", lw=1, label=f"Threshold ({threshold})")
                ax_bar.set_xticks(x)
                ax_bar.set_xticklabels(labels, color="#e0e0e0")
                ax_bar.set_ylim(0, 1.05)
                ax_bar.set_ylabel("Score", color="#e0e0e0")
                ax_bar.legend(loc="upper left", fontsize=8)
                ax_bar.tick_params(colors="#e0e0e0")
                fig_bar.patch.set_facecolor("#1e1e2f")
                ax_bar.set_facecolor("#1e1e2f")
                for spine in ax_bar.spines.values():
                    spine.set_color("#3a3a5c")
                st.pyplot(fig_bar, use_container_width=True)


# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE 3 – Message Embedding (LSB & HUGO live)               ║
# ╚══════════════════════════════════════════════════════════════╝
elif page == "💬 Message Embedding":
    st.title("💬 Live Message Embedding")
    st.markdown(
        "Upload an image, type a **secret message**, choose **LSB** or **HUGO** "
        "embedding, then download the stego image and run detection."
    )

    # ── shared helpers ───────────────────────────────────────────
    hugo_analyzer = HugoAnalyzer()
    spatial_analyzer = SpatialAnalyzer()
    img_processor = ImageProcessor()

    def _msg_to_bits(msg: str) -> np.ndarray:
        """Convert a UTF-8 string to a numpy array of bits (0/1)."""
        raw = msg.encode("utf-8")
        # prepend 4-byte length header so we can extract later
        length_bytes = len(raw).to_bytes(4, "big")
        data = length_bytes + raw
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        return bits

    def _bits_to_msg(bits: np.ndarray) -> str:
        """Recover UTF-8 string from a bit array (with 4-byte length header)."""
        byte_arr = np.packbits(bits)
        length = int.from_bytes(byte_arr[:4].tobytes(), "big")
        msg_bytes = byte_arr[4:4 + length].tobytes()
        return msg_bytes.decode("utf-8", errors="replace")

    def embed_lsb_manual(img_array: np.ndarray, msg: str):
        """Embed message into the LSB of the first channel (R) pixel by pixel.
        Returns (stego_array, num_bits_embedded)."""
        bits = _msg_to_bits(msg)
        flat = img_array[:, :, 0].ravel().copy()  # work on R channel
        if len(bits) > len(flat):
            raise ValueError(
                f"Message too large! Need {len(bits)} pixels but image only has {len(flat)}.")
        # embed
        flat[:len(bits)] = (flat[:len(bits)] & 0xFE) | bits
        stego = img_array.copy()
        stego[:, :, 0] = flat.reshape(img_array.shape[:2])
        return stego, len(bits)

    def extract_lsb_manual(img_array: np.ndarray) -> str:
        """Extract a message from the LSB of the R channel."""
        flat = img_array[:, :, 0].ravel()
        # read first 32 bits to get length
        header_bits = flat[:32] & 1
        length = int.from_bytes(np.packbits(header_bits).tobytes(), "big")
        total_bits = 32 + length * 8
        if total_bits > len(flat):
            return "[Error: cannot extract – not enough pixels]"
        all_bits = flat[:total_bits] & 1
        return _bits_to_msg(all_bits)

    def embed_hugo_message(gray: np.ndarray, msg: str):
        """Embed message bits into pixels with lowest HUGO distortion cost.
        Uses ±1 changes on optimally-sorted pixels.
        Returns (stego_gray, num_bits, rho, sorted_indices)."""
        bits = _msg_to_bits(msg)
        rho = hugo_analyzer.compute_distortion_map(gray)
        # sort pixels by cost (ascending = cheapest first)
        flat_rho = rho.ravel()
        sorted_idx = np.argsort(flat_rho)

        if len(bits) > len(sorted_idx):
            raise ValueError(
                f"Message too large! Need {len(bits)} pixels but image only has {len(sorted_idx)}.")

        stego_flat = gray.ravel().copy().astype(np.int16)
        target_pixels = sorted_idx[:len(bits)]

        for i, bit in enumerate(bits):
            px_idx = target_pixels[i]
            current_lsb = stego_flat[px_idx] & 1
            if current_lsb != bit:
                # change LSB via ±1 (prefer +1, but -1 if at 255)
                if stego_flat[px_idx] >= 255:
                    stego_flat[px_idx] -= 1
                else:
                    stego_flat[px_idx] += 1

        stego_gray = np.clip(stego_flat, 0, 255).astype(np.uint8).reshape(gray.shape)
        return stego_gray, len(bits), rho, sorted_idx

    def extract_hugo_message(stego_gray: np.ndarray, original_gray: np.ndarray) -> str:
        """Extract message from a HUGO stego image using the original's distortion map
        to know the pixel ordering."""
        rho = hugo_analyzer.compute_distortion_map(original_gray)
        sorted_idx = np.argsort(rho.ravel())
        flat = stego_gray.ravel()

        # read 32-bit header first
        header_bits = flat[sorted_idx[:32]] & 1
        length = int.from_bytes(np.packbits(header_bits).tobytes(), "big")
        total_bits = 32 + length * 8
        if total_bits > len(sorted_idx):
            return "[Error: cannot extract – not enough pixels]"

        all_bits = flat[sorted_idx[:total_bits]] & 1
        return _bits_to_msg(all_bits)

    def _run_detection_simple(gray: np.ndarray) -> dict:
        """Lightweight detection for the embedding page."""
        hist = spatial_analyzer.calculate_histogram(gray)
        p_global = spatial_analyzer.detect_lsb_anomalies(hist)
        p_hugo = float(hugo_analyzer.detect_hugo_artifacts(gray))
        p_final = max(p_global, p_hugo)
        return {
            "p_global": p_global,
            "p_hugo": p_hugo,
            "p_final": p_final,
            "is_stego": p_final > threshold,
        }

    def _verdict_badge_embed(is_stego: bool, label: str):
        cls = "verdict-stego" if is_stego else "verdict-clean"
        icon = "🚨 STEGO DETECTED" if is_stego else "✅ CLEAN IMAGE"
        st.markdown(f'<div class="{cls}">{label}: {icon}</div>', unsafe_allow_html=True)

    # ── Step 1: Upload ───────────────────────────────────────────
    st.markdown('<div class="section-header">📤 Step 1 – Upload an Image</div>', unsafe_allow_html=True)

    uploaded_embed = st.file_uploader(
        "Choose a PNG or JPEG image",
        type=["png", "jpg", "jpeg"],
        key="embed_uploader",
    )

    if uploaded_embed is not None:
        pil_embed = Image.open(uploaded_embed)
        if pil_embed.mode != "RGB":
            pil_embed = pil_embed.convert("RGB")

        embed_array = np.array(pil_embed)
        embed_gray = cv2.cvtColor(embed_array, cv2.COLOR_RGB2GRAY)

        st.image(pil_embed, caption=f"Uploaded: {embed_array.shape[1]}×{embed_array.shape[0]} px", width=350)

        # ── Step 2: Message & Method ─────────────────────────────
        st.markdown('<div class="section-header">✍️ Step 2 – Type Your Secret Message</div>', unsafe_allow_html=True)

        # ── Preset long texts (~4000 words each) ──
        _PRESET_TEXTS = {
            "Custom (type your own)": "",
            "📡 Cybersecurity & Cryptography (~4k words)": (
                "In the ever-evolving landscape of cybersecurity, steganography represents one of the most "
                "fascinating and technically challenging domains of information hiding. Unlike cryptography, which "
                "makes a message unreadable but visible, steganography conceals the very existence of the message "
                "itself. The word steganography derives from the Greek words steganos meaning covered and graphein "
                "meaning writing. Throughout history, hidden communication has played a crucial role in military "
                "operations, intelligence gathering, and diplomatic correspondence. Ancient Greeks shaved the heads "
                "of slaves and tattooed messages on their scalps, waiting for hair to regrow before sending them as "
                "messengers. During World War II, the German military used microdot technology to shrink photographs "
                "to the size of a period, embedding them in seemingly innocent letters. Today, digital steganography "
                "has evolved into a sophisticated discipline that leverages the redundancy inherent in digital media "
                "files. Images, audio files, video streams, and even network protocols can serve as carriers for "
                "hidden information. The most common approach is Least Significant Bit substitution, where the least "
                "significant bits of pixel values are replaced with message bits. Since the human visual system cannot "
                "perceive changes of plus or minus one intensity level, this method produces stego images that appear "
                "identical to the originals. However, LSB substitution introduces statistical artifacts that can be "
                "detected by sophisticated steganalysis techniques. The chi-square attack, proposed by Westfeld and "
                "Pfitzmann, exploits the fact that LSB embedding equalizes the frequencies of pairs of values that "
                "differ only in the least significant bit. This creates a distinctive statistical fingerprint that "
                "can be identified even when only a small portion of the image has been modified. More advanced "
                "embedding methods like HUGO, WOW, and S-UNIWARD attempt to minimize the statistical detectability "
                "of the embedding process by assigning higher costs to pixels whose modification would create "
                "detectable artifacts. HUGO, which stands for Highly Undetectable Steganography, uses the SPAM "
                "feature model to compute distortion costs based on the impact of pixel modifications on the "
                "co-occurrence statistics of image residuals. The algorithm identifies textured regions where small "
                "pixel changes are naturally masked by the complexity of the surrounding area. Smooth regions, where "
                "any modification would be immediately apparent, receive high distortion costs. The embedding process "
                "then uses Syndrome Trellis Codes to minimize the total distortion while embedding the desired "
                "payload. The security of steganographic systems is evaluated using the concept of undetectability, "
                "which measures the statistical distance between the distributions of cover and stego images. A "
                "perfectly secure steganographic system would produce stego images that are statistically "
                "indistinguishable from natural images. In practice, this is impossible for non-zero payloads, but "
                "modern embedding methods come remarkably close for moderate payload rates. The field of steganalysis "
                "has also advanced significantly, with machine learning approaches achieving impressive detection "
                "rates. Feature-based classifiers extract hundreds or thousands of statistical features from images "
                "and train support vector machines or ensemble classifiers to distinguish between cover and stego "
                "images. Deep learning approaches have recently shown even better performance, using convolutional "
                "neural networks that learn to extract relevant features directly from pixel data. The Rich Model "
                "feature set, which includes thousands of co-occurrence features from multiple image residuals, has "
                "become the standard benchmark for steganalysis research. The arms race between steganographers and "
                "steganalysts continues to drive innovation in both fields. As embedding methods become more "
                "sophisticated, steganalysis techniques must evolve to keep pace. The development of content-adaptive "
                "steganography, which tailors the embedding process to the specific characteristics of each cover "
                "image, has made detection significantly more challenging. Meanwhile, advances in deep learning and "
                "adversarial machine learning are opening new avenues for both attack and defense. The practical "
                "applications of steganography extend beyond covert communication. Digital watermarking, a closely "
                "related discipline, uses similar techniques to embed ownership information or copy control signals "
                "in media files. Forensic watermarking can trace the source of leaked documents by embedding unique "
                "identifiers in each copy distributed to different recipients. In the medical field, patient "
                "information can be embedded directly in diagnostic images, ensuring that the data always travels "
                "with the image. The intersection of steganography with network security has given rise to network "
                "steganography, where hidden channels are created within network protocols. Covert timing channels "
                "manipulate the timing of packet transmissions to encode information, while storage channels modify "
                "unused or optional fields in protocol headers. These techniques can bypass traditional security "
                "measures like firewalls and intrusion detection systems, making them a significant concern for "
                "network security professionals. The mathematical foundations of steganography are deeply connected "
                "to information theory, particularly the concepts of entropy and channel capacity. The embedding "
                "capacity of a steganographic system is limited by the amount of redundancy in the cover medium and "
                "the desired level of security. Shannon's noisy channel coding theorem provides theoretical bounds "
                "on the maximum payload that can be embedded while maintaining a given level of undetectability. "
                "Rate-distortion theory offers a framework for optimizing the trade-off between embedding capacity "
                "and statistical detectability. The implementation of secure steganographic systems requires careful "
                "attention to numerous details beyond the core embedding algorithm. The source of randomness used "
                "for key generation and embedding decisions must be cryptographically secure. The cover image "
                "selection process must avoid introducing patterns that could reveal the use of steganography. The "
                "format of the stego image must preserve the embedded data through any processing that might occur "
                "during transmission, such as compression or format conversion. These practical considerations often "
                "determine the real-world security of a steganographic system more than the theoretical properties "
                "of the embedding algorithm itself. "
            ) * 3,
            "🌊 Marine Biology & Ocean Science (~4k words)": (
                "The world's oceans cover approximately seventy-one percent of Earth's surface and contain "
                "ninety-seven percent of its water. These vast bodies of water harbor an extraordinary diversity of "
                "life forms, from microscopic phytoplankton that produce half the world's oxygen to the blue whale, "
                "the largest animal ever to have lived on Earth. Marine biology, the scientific study of organisms "
                "in the ocean, encompasses a remarkably broad range of disciplines including ecology, physiology, "
                "genetics, biochemistry, and conservation science. The ocean is divided into several distinct zones "
                "based on depth and distance from shore, each supporting unique communities of organisms adapted to "
                "the specific conditions found there. The intertidal zone, where land meets sea, is one of the most "
                "dynamic environments on Earth. Organisms here must withstand regular exposure to air, dramatic "
                "temperature fluctuations, intense wave action, and predation from both marine and terrestrial "
                "predators. Despite these challenges, intertidal communities are remarkably diverse, featuring "
                "colorful sea anemones, hardy barnacles, nimble crabs, and resilient seaweeds. The pelagic zone, "
                "the open ocean, is further divided into the epipelagic, mesopelagic, bathypelagic, abyssopelagic, "
                "and hadopelagic zones. The epipelagic zone, extending from the surface to about two hundred meters, "
                "receives enough sunlight to support photosynthesis and consequently harbors the highest "
                "concentration of marine life. Phytoplankton, the microscopic algae that form the base of most "
                "marine food webs, thrive in this sunlit layer. These tiny organisms are responsible for roughly "
                "half of all photosynthetic activity on Earth, producing enormous quantities of oxygen while "
                "absorbing carbon dioxide from the atmosphere. Coral reefs, often called the rainforests of the sea, "
                "are among the most biodiverse ecosystems on the planet. Although they cover less than one percent "
                "of the ocean floor, coral reefs support approximately twenty-five percent of all known marine "
                "species. The foundation of a coral reef is built by tiny animals called coral polyps, which secrete "
                "calcium carbonate skeletons that accumulate over thousands of years to form massive reef structures. "
                "These reefs provide critical habitat for thousands of species of fish, invertebrates, and algae. "
                "The symbiotic relationship between coral polyps and zooxanthellae, photosynthetic algae that live "
                "within coral tissue, is essential for reef health. The algae provide the coral with nutrients "
                "produced through photosynthesis, while the coral provides the algae with a protected environment "
                "and access to sunlight. Rising ocean temperatures caused by climate change threaten this delicate "
                "partnership through a process known as coral bleaching, in which stressed corals expel their "
                "zooxanthellae, turning white and often dying if conditions do not improve. The deep sea, below "
                "one thousand meters, is a realm of perpetual darkness, crushing pressure, and near-freezing "
                "temperatures. Despite these extreme conditions, deep-sea ecosystems are surprisingly rich and "
                "diverse. Hydrothermal vents, first discovered in 1977 along the Galapagos Rift, support thriving "
                "communities of organisms that derive energy from chemosynthesis rather than photosynthesis. Giant "
                "tube worms, ghostly white crabs, and dense clusters of mussels and clams cluster around these "
                "underwater hot springs, sustained by bacteria that oxidize hydrogen sulfide and other chemicals "
                "released from the Earth's interior. Cold seeps, where methane and other hydrocarbons leak from "
                "the seafloor, support similar chemosynthetic communities. These deep-sea ecosystems have "
                "revolutionized our understanding of life on Earth, demonstrating that complex communities can "
                "thrive without sunlight and suggesting that similar environments could support life on other "
                "planets or moons. Marine mammals represent some of the most charismatic and well-studied organisms "
                "in the ocean. Whales, dolphins, seals, sea lions, and manatees have all evolved from terrestrial "
                "ancestors to become superbly adapted to life in water. Cetaceans, the group that includes whales "
                "and dolphins, are particularly remarkable for their intelligence, complex social behaviors, and "
                "sophisticated communication systems. Humpback whales produce elaborate songs that can last for "
                "hours and travel thousands of kilometers through the ocean. Dolphins use a sophisticated system "
                "of clicks, whistles, and body language to communicate with one another. Orcas, or killer whales, "
                "live in stable family groups called pods and pass cultural traditions, including distinctive "
                "hunting techniques and vocal dialects, from generation to generation. The conservation of marine "
                "ecosystems has become increasingly urgent as human activities continue to degrade ocean health. "
                "Overfishing has depleted fish populations worldwide, with some species reduced to a fraction of "
                "their historical abundance. Plastic pollution has become ubiquitous in the marine environment, "
                "with microplastics found in organisms from the deepest ocean trenches to Arctic sea ice. Ocean "
                "acidification, caused by the absorption of excess atmospheric carbon dioxide, threatens the ability "
                "of shell-forming organisms to build their protective structures. Marine protected areas, "
                "sustainable fishing practices, and international agreements to reduce pollution offer hope for "
                "the future of ocean ecosystems, but the scale of the challenges requires unprecedented global "
                "cooperation and commitment. "
            ) * 3,
            "🚀 Space Exploration & Astrophysics (~4k words)": (
                "The exploration of space represents one of humanity's greatest scientific and technological "
                "achievements. From the first artificial satellite Sputnik launched by the Soviet Union in 1957 to "
                "the ongoing missions to Mars and beyond, space exploration has expanded our understanding of the "
                "universe and our place within it. The Space Race between the United States and the Soviet Union "
                "during the Cold War era drove rapid advances in rocket technology, materials science, and "
                "telecommunications. The Apollo program, which landed twelve astronauts on the Moon between 1969 "
                "and 1972, remains the most ambitious crewed spaceflight program ever undertaken. The development "
                "of the Space Shuttle, which flew 135 missions between 1981 and 2011, demonstrated the feasibility "
                "of reusable spacecraft and enabled the construction of the International Space Station, a "
                "permanently crewed laboratory orbiting Earth at an altitude of approximately four hundred "
                "kilometers. The ISS, a collaborative project involving space agencies from the United States, "
                "Russia, Europe, Japan, and Canada, has been continuously occupied since November 2000 and has "
                "hosted more than two hundred and fifty crew members from nineteen countries. Research conducted "
                "aboard the ISS spans a wide range of disciplines including biology, physics, materials science, "
                "and Earth observation. Experiments in microgravity have yielded insights into fundamental physical "
                "processes, protein crystallization, and the effects of long-duration spaceflight on the human body. "
                "Robotic exploration of the solar system has been equally transformative. The Voyager 1 and 2 "
                "spacecraft, launched in 1977, have traveled beyond the heliopause, the boundary where the solar "
                "wind meets the interstellar medium, becoming the first human-made objects to enter interstellar "
                "space. The Mars rovers Spirit, Opportunity, and Curiosity have explored the Martian surface for "
                "years, discovering evidence of ancient water and conditions that might have supported microbial "
                "life. The Perseverance rover, which landed on Mars in February 2021, is collecting rock and soil "
                "samples for eventual return to Earth and carries the Ingenuity helicopter, the first aircraft to "
                "achieve powered flight on another planet. The Cassini-Huygens mission spent thirteen years "
                "studying Saturn and its moons, revealing the geysers of Enceladus, the methane lakes of Titan, "
                "and the intricate structure of Saturn's rings. The New Horizons spacecraft provided the first "
                "close-up images of Pluto in 2015, revealing a surprisingly complex and geologically active world. "
                "The James Webb Space Telescope, launched in December 2021, represents a quantum leap in space-based "
                "astronomy. With its six-point-five-meter primary mirror and suite of infrared instruments, JWST "
                "can observe the universe with unprecedented sensitivity and resolution. The telescope has already "
                "captured stunning images of distant galaxies, stellar nurseries, and exoplanet atmospheres. Its "
                "observations are expected to revolutionize our understanding of galaxy formation, stellar "
                "evolution, and the potential for life beyond Earth. The discovery of exoplanets, planets orbiting "
                "stars other than our Sun, has been one of the most exciting developments in modern astronomy. "
                "The Kepler Space Telescope, which operated from 2009 to 2018, discovered more than two thousand "
                "confirmed exoplanets by detecting the tiny dips in stellar brightness caused when a planet "
                "transits in front of its host star. The TESS mission, launched in 2018, continues this survey "
                "with a focus on nearby bright stars. To date, astronomers have confirmed the existence of more "
                "than five thousand exoplanets, ranging from hot Jupiters that orbit their stars in mere days to "
                "potentially habitable rocky worlds in the temperate zones of their stellar systems. The search "
                "for biosignatures in exoplanet atmospheres, using spectroscopic observations from telescopes like "
                "JWST, represents one of the most promising avenues for detecting extraterrestrial life. Dark "
                "matter and dark energy, which together constitute approximately ninety-five percent of the total "
                "mass-energy content of the universe, remain among the greatest mysteries in physics. Dark matter, "
                "which interacts with ordinary matter only through gravity, is thought to form a cosmic web of "
                "filaments and halos that provides the scaffolding for galaxy formation. Dark energy, a mysterious "
                "force that is accelerating the expansion of the universe, was discovered through observations of "
                "distant supernovae in 1998. Understanding the nature of dark matter and dark energy is a primary "
                "goal of contemporary cosmology and particle physics. Experiments at the Large Hadron Collider, "
                "underground dark matter detectors, and space-based observatories are all contributing to this "
                "effort. The future of space exploration holds extraordinary promise. Plans for crewed missions to "
                "Mars are being developed by both government agencies and private companies. The Artemis program "
                "aims to establish a sustainable human presence on the Moon as a stepping stone for Mars exploration. "
                "Commercial spaceflight companies are making access to space more affordable and routine. Advanced "
                "propulsion concepts, including nuclear thermal rockets and solar sails, could dramatically reduce "
                "travel times to distant destinations. The search for life beyond Earth, whether in the subsurface "
                "oceans of Europa and Enceladus or in the atmospheres of distant exoplanets, continues to inspire "
                "scientists and the public alike. "
            ) * 3,
            "🎵 Music Theory & Composition (~4k words)": (
                "Music theory is the academic discipline that studies the practices and possibilities of music. "
                "It encompasses the analysis of musical elements such as pitch, rhythm, harmony, melody, form, "
                "texture, and timbre. From the ancient Greek philosopher Pythagoras, who discovered the mathematical "
                "ratios underlying musical intervals, to modern computational approaches that use algorithms to "
                "analyze and generate music, the theoretical study of music has evolved dramatically over millennia. "
                "The Western tonal system, which has dominated European and American music since the Baroque period, "
                "is built upon a twelve-note chromatic scale derived from the harmonic series. The seven notes of "
                "the major scale, along with their associated chords and harmonic progressions, form the foundation "
                "of most Western music. The concept of tonality, the organization of music around a central pitch "
                "called the tonic, gives music a sense of direction and resolution that listeners find deeply "
                "satisfying. Harmony, the simultaneous sounding of two or more notes, is one of the most complex "
                "and expressive elements of Western music. The study of harmony involves understanding how chords "
                "are constructed from intervals, how they function within a key, and how they can be connected in "
                "progressions that create tension and resolution. The most fundamental harmonic progression in "
                "Western music is the authentic cadence, in which the dominant chord resolves to the tonic. This "
                "progression, built on the strongest harmonic relationship in the tonal system, provides the sense "
                "of closure that marks the end of phrases, sections, and entire compositions. More complex "
                "progressions, involving secondary dominants, borrowed chords, and chromatic mediants, create the "
                "rich harmonic language that characterizes the music of composers like Beethoven, Chopin, and Wagner. "
                "Counterpoint, the art of combining independent melodic lines, reached its highest development in "
                "the Baroque period, particularly in the works of Johann Sebastian Bach. The fugue, a contrapuntal "
                "composition in which a theme called the subject is introduced in one voice and then imitated by "
                "other voices in succession, represents one of the most intellectually demanding and aesthetically "
                "rewarding forms in all of music. Bach's Well-Tempered Clavier, a collection of forty-eight "
                "preludes and fugues in all major and minor keys, is considered the definitive masterwork of "
                "contrapuntal writing. Rhythm, the organization of music in time, is perhaps the most immediately "
                "perceptible element of music. The meter of a piece, whether duple, triple, or more complex, "
                "establishes a framework of strong and weak beats that guides the listener's perception of musical "
                "time. Syncopation, the deliberate displacement of rhythmic accents from strong to weak beats, "
                "creates a sense of forward motion and excitement that is characteristic of jazz, funk, and many "
                "other genres. Polyrhythm, the simultaneous use of two or more conflicting rhythmic patterns, is "
                "a defining feature of West African music and its diaspora traditions, including Afro-Cuban music "
                "and Brazilian samba. Musical form, the large-scale organization of a composition, provides the "
                "structural framework that gives a piece coherence and shape. Sonata form, the most important "
                "large-scale form in Classical and Romantic music, consists of an exposition that presents two "
                "contrasting themes in different keys, a development section that elaborates and transforms this "
                "material, and a recapitulation that restates both themes in the home key. This form, which "
                "embodies the dialectical process of conflict and resolution, has been used by countless composers "
                "from Haydn and Mozart to Brahms and Mahler. Other important forms include the rondo, the theme "
                "and variations, the binary and ternary forms, and the through-composed form. The twentieth century "
                "witnessed a radical transformation of musical language. Composers like Arnold Schoenberg, Alban "
                "Berg, and Anton Webern developed atonality and serialism, systems that abandoned traditional "
                "tonality in favor of new organizing principles. Schoenberg's twelve-tone method, in which all "
                "twelve notes of the chromatic scale are arranged in a specific order called a tone row and "
                "manipulated through transposition, inversion, and retrograde, provided a systematic approach to "
                "composing atonal music. Later composers like Pierre Boulez and Karlheinz Stockhausen extended "
                "serial principles to rhythm, dynamics, and timbre, creating total serialism. Meanwhile, composers "
                "like John Cage explored indeterminacy and chance operations, challenging fundamental assumptions "
                "about the nature of musical composition. Minimalism, pioneered by Steve Reich, Philip Glass, and "
                "Terry Riley, returned to tonal harmony and steady pulse while emphasizing gradual process and "
                "repetition. Electronic music, made possible by advances in technology, opened entirely new "
                "dimensions of sonic exploration. The development of synthesizers, samplers, and digital audio "
                "workstations has democratized music production, enabling anyone with a computer to create "
                "professional-quality recordings. "
            ) * 3,
            "🍳 Culinary Arts & Food Science (~4k words)": (
                "The culinary arts represent a fascinating intersection of science, creativity, and cultural "
                "tradition. Cooking, at its most fundamental level, is the application of heat and other forms of "
                "energy to food in order to transform its texture, flavor, and nutritional properties. The Maillard "
                "reaction, named after French chemist Louis-Camille Maillard who first described it in 1912, is "
                "perhaps the single most important chemical process in cooking. This complex cascade of reactions "
                "between amino acids and reducing sugars produces hundreds of different flavor and aroma compounds, "
                "creating the characteristic brown color and rich taste of grilled meat, toasted bread, roasted "
                "coffee, and dark beer. Understanding the Maillard reaction is essential for any serious cook, as "
                "it explains why high heat and dry surfaces are necessary for proper browning. Caramelization, a "
                "related but distinct process, occurs when sugars are heated above their melting point, producing "
                "complex flavors ranging from buttery and nutty to bitter and smoky. The science of fermentation "
                "has been central to human civilization for thousands of years. Bread, cheese, wine, beer, yogurt, "
                "soy sauce, kimchi, and countless other foods depend on the metabolic activities of microorganisms, "
                "primarily yeasts and bacteria, to develop their characteristic flavors and textures. In bread "
                "making, yeast converts sugars into carbon dioxide and ethanol, causing the dough to rise and "
                "developing complex flavors through the production of organic acids and aromatic compounds. Lactic "
                "acid bacteria play a crucial role in the production of fermented dairy products, converting lactose "
                "into lactic acid, which gives yogurt and cheese their tangy flavor and acts as a natural "
                "preservative. The art of cheesemaking involves a remarkable range of techniques, from the simple "
                "acid coagulation used to make fresh cheeses like ricotta to the complex aging processes that "
                "transform milk into intensely flavored varieties like Parmigiano-Reggiano, aged for a minimum "
                "of twelve months and often for two years or more. The concept of umami, the fifth basic taste "
                "alongside sweet, sour, salty, and bitter, has transformed our understanding of flavor. Identified "
                "by Japanese chemist Kikunae Ikeda in 1908, umami is the savory, mouth-coating taste produced by "
                "glutamic acid and certain nucleotides. Foods rich in umami include aged cheeses, fermented soy "
                "products, mushrooms, tomatoes, and cured meats. The strategic use of umami-rich ingredients can "
                "dramatically enhance the flavor of a dish without adding fat or salt. Molecular gastronomy, a "
                "movement that applies scientific principles and techniques to cooking, has revolutionized haute "
                "cuisine since the late twentieth century. Pioneers like Ferran Adria, Heston Blumenthal, and "
                "Grant Achatz have used techniques such as spherification, gelification, emulsification, and "
                "sous vide cooking to create dishes that challenge conventional expectations about food. "
                "Spherification, which uses sodium alginate and calcium chloride to create spheres of liquid "
                "encased in a thin gel membrane, has been used to produce caviar-like pearls of everything from "
                "olive oil to mango juice. Sous vide cooking, in which food is sealed in vacuum bags and cooked "
                "in precisely temperature-controlled water baths, enables levels of precision and consistency that "
                "are impossible with traditional cooking methods. A steak cooked sous vide at exactly fifty-four "
                "degrees Celsius will be perfectly medium-rare from edge to edge, with none of the gray overcooked "
                "band that characterizes conventionally prepared meat. The science of flavor pairing, which "
                "identifies complementary ingredients based on shared volatile organic compounds, has led to "
                "surprising and delicious combinations like chocolate and blue cheese, strawberry and coriander, "
                "and white chocolate and caviar. Baking, often described as the most precise of the culinary arts, "
                "relies heavily on exact measurements and chemical reactions. The interplay of flour proteins, "
                "particularly glutenin and gliadin, which combine to form gluten when hydrated and kneaded, is "
                "fundamental to the texture of baked goods. The ratio of these proteins varies among different types "
                "of flour, which is why bread flour with its higher protein content produces chewy, structured "
                "loaves while cake flour with lower protein content yields tender, delicate crumbs. Leavening "
                "agents, whether biological like yeast or chemical like baking powder and baking soda, produce the "
                "gas bubbles that give baked goods their light, airy texture. The balance between structure and "
                "tenderness, between crisp crust and soft interior, between sweet and savory, is what distinguishes "
                "great baking from merely adequate results. The cultural dimensions of food are equally fascinating. "
                "Every cuisine in the world reflects the history, geography, climate, and values of the culture "
                "that created it. The spice trade routes that connected Asia, Africa, and Europe for millennia "
                "shaped the political and economic history of nations. The Columbian Exchange, the transfer of "
                "plants, animals, and diseases between the Old and New Worlds following Columbus's voyages, "
                "transformed cuisines on every continent. Tomatoes, potatoes, corn, and chili peppers, all "
                "originally from the Americas, became essential ingredients in Italian, Indian, Chinese, and "
                "countless other cuisines. "
            ) * 3,
        }

        preset_choice = st.selectbox(
            "Choose a preset message or write your own",
            list(_PRESET_TEXTS.keys()),
            index=0,
            key="preset_choice",
        )

        # When preset changes, update the text area content
        if "prev_preset" not in st.session_state:
            st.session_state["prev_preset"] = preset_choice
        if st.session_state["prev_preset"] != preset_choice:
            st.session_state["prev_preset"] = preset_choice
            if _PRESET_TEXTS[preset_choice]:
                st.session_state["secret_msg"] = _PRESET_TEXTS[preset_choice]

        default_text = _PRESET_TEXTS[preset_choice]

        secret_msg = st.text_area(
            "Secret message",
            value=default_text if (default_text and "secret_msg" not in st.session_state) else None,
            placeholder="Type your hidden message here…",
            height=150,
            key="secret_msg",
        )

        method = st.radio(
            "Embedding method",
            ["LSB (Classic)", "HUGO (Distortion-Optimized)"],
            horizontal=True,
            key="embed_method",
        )

        if secret_msg:
            msg_bits = len(_msg_to_bits(secret_msg))
            capacity = embed_gray.size
            st.caption(
                f"Message size: **{len(secret_msg.encode('utf-8'))} bytes** "
                f"({msg_bits} bits) · Image capacity: **{capacity:,}** pixels "
                f"· Usage: **{msg_bits/capacity*100:.2f}%**"
            )

        # ── Step 3: Embed ────────────────────────────────────────
        st.markdown('<div class="section-header">🔒 Step 3 – Embed & Download</div>', unsafe_allow_html=True)

        if st.button("🔒 Embed Message", type="primary", use_container_width=True, disabled=not secret_msg):
            if not secret_msg:
                st.warning("Please type a message first.")
            else:
                try:
                    if method == "LSB (Classic)":
                        with st.spinner("Embedding with LSB …"):
                            stego_arr, n_bits = embed_lsb_manual(embed_array, secret_msg)
                            stego_pil = Image.fromarray(stego_arr)
                            stego_gray_result = cv2.cvtColor(stego_arr, cv2.COLOR_RGB2GRAY)

                        st.session_state["emb_stego_pil"] = stego_pil
                        st.session_state["emb_stego_gray"] = stego_gray_result
                        st.session_state["emb_n_bits"] = n_bits
                        st.session_state["emb_method"] = "LSB"
                        st.session_state["emb_original_gray"] = embed_gray
                        st.session_state["emb_original_pil"] = pil_embed
                        st.session_state["emb_original_arr"] = embed_array
                        st.session_state["emb_msg"] = secret_msg

                    else:  # HUGO
                        with st.spinner("Computing HUGO distortion map & embedding …"):
                            stego_g, n_bits, rho, _ = embed_hugo_message(embed_gray, secret_msg)
                            stego_pil = Image.fromarray(stego_g)

                        st.session_state["emb_stego_pil"] = stego_pil
                        st.session_state["emb_stego_gray"] = stego_g
                        st.session_state["emb_n_bits"] = n_bits
                        st.session_state["emb_method"] = "HUGO"
                        st.session_state["emb_rho"] = rho
                        st.session_state["emb_original_gray"] = embed_gray
                        st.session_state["emb_original_pil"] = pil_embed
                        st.session_state["emb_original_arr"] = embed_array
                        st.session_state["emb_msg"] = secret_msg

                except ValueError as e:
                    st.error(str(e))

        # ── Step 4: Results ──────────────────────────────────────
        if "emb_stego_pil" in st.session_state:
            stego_pil = st.session_state["emb_stego_pil"]
            stego_gray_res = st.session_state["emb_stego_gray"]
            n_bits = st.session_state["emb_n_bits"]
            emb_method = st.session_state["emb_method"]
            orig_gray = st.session_state["emb_original_gray"]
            orig_pil = st.session_state["emb_original_pil"]
            orig_arr = st.session_state["emb_original_arr"]
            original_msg = st.session_state["emb_msg"]

            st.markdown('<div class="section-header">📊 Step 4 – Results</div>', unsafe_allow_html=True)

            # metrics
            rm1, rm2, rm3 = st.columns(3)
            rm1.metric("Method", emb_method)
            rm2.metric("Bits Embedded", f"{n_bits:,}")
            changed_px = int(np.sum(orig_gray != stego_gray_res))
            rm3.metric("Pixels Changed", f"{changed_px:,}")

            # side-by-side images
            ic1, ic2 = st.columns(2)
            with ic1:
                st.markdown("**Original**")
                st.image(orig_pil, use_container_width=True)
            with ic2:
                st.markdown("**Stego Image**")
                st.image(stego_pil, use_container_width=True)

            # pixel diff
            diff = np.abs(orig_gray.astype(np.int16) - stego_gray_res.astype(np.int16)).astype(np.uint8)
            fig_d, ax_d = plt.subplots(figsize=(7, 3))
            im_d = ax_d.imshow(diff * 80, cmap="hot")
            ax_d.set_title("Pixel Difference (×80)", fontsize=10)
            ax_d.axis("off")
            fig_d.colorbar(im_d, ax=ax_d, shrink=0.6)
            fig_d.patch.set_facecolor("#1e1e2f")
            ax_d.title.set_color("#e0e0e0")
            st.pyplot(fig_d, use_container_width=True)

            # download button
            buf = io.BytesIO()
            stego_pil.save(buf, format="PNG")
            st.download_button(
                "⬇️ Download Stego Image",
                data=buf.getvalue(),
                file_name=f"stego_{emb_method.lower()}.png",
                mime="image/png",
                use_container_width=True,
            )

            # ── Step 5: Extract message back ─────────────────────
            st.markdown('<div class="section-header">🔓 Step 5 – Extract & Verify Message</div>', unsafe_allow_html=True)

            if st.button("🔓 Extract Hidden Message", use_container_width=True):
                with st.spinner("Extracting …"):
                    if emb_method == "LSB":
                        if "emb_original_arr" in st.session_state:
                            extracted = extract_lsb_manual(
                                np.array(stego_pil) if stego_pil.mode == "RGB"
                                else np.array(stego_pil.convert("RGB"))
                            )
                        else:
                            extracted = "[Cannot extract – original data missing]"
                    else:  # HUGO
                        extracted = extract_hugo_message(stego_gray_res, orig_gray)

                st.session_state["emb_extracted"] = extracted

            if "emb_extracted" in st.session_state:
                extracted = st.session_state["emb_extracted"]
                match = extracted.strip() == original_msg.strip()

                ex1, ex2 = st.columns(2)
                with ex1:
                    st.markdown("**Original Message**")
                    st.code(original_msg, language=None)
                with ex2:
                    st.markdown("**Extracted Message**")
                    st.code(extracted, language=None)

                if match:
                    st.success("✅ **Perfect match!** Message was embedded and recovered without loss.")
                else:
                    st.warning("⚠️ Message mismatch – some data may have been lost.")

            # ── Step 6: Detection ────────────────────────────────
            st.markdown('<div class="section-header">🔎 Step 6 – Detection</div>', unsafe_allow_html=True)

            if st.button("🔍 Run Detection", type="primary", use_container_width=True, key="detect_embed"):
                with st.spinner("Running detection …"):
                    det_clean = _run_detection_simple(orig_gray)
                    det_stego = _run_detection_simple(stego_gray_res)
                st.session_state["emb_det_clean"] = det_clean
                st.session_state["emb_det_stego"] = det_stego

            if "emb_det_clean" in st.session_state:
                det_clean = st.session_state["emb_det_clean"]
                det_stego = st.session_state["emb_det_stego"]

                dd1, dd2 = st.columns(2)
                with dd1:
                    st.markdown("##### 🟢 Original")
                    _verdict_badge_embed(det_clean["is_stego"], "Verdict")
                    st.markdown("")
                    ddc1, ddc2 = st.columns(2)
                    ddc1.metric("Global χ²", f"{det_clean['p_global']:.4f}")
                    ddc2.metric("HUGO SPAM", f"{det_clean['p_hugo']:.4f}")
                    st.metric("Final Score", f"{det_clean['p_final']*100:.2f}%")

                with dd2:
                    st.markdown("##### 🔴 Stego")
                    _verdict_badge_embed(det_stego["is_stego"], "Verdict")
                    st.markdown("")
                    dds1, dds2 = st.columns(2)
                    dds1.metric("Global χ²", f"{det_stego['p_global']:.4f}")
                    dds2.metric("HUGO SPAM", f"{det_stego['p_hugo']:.4f}")
                    st.metric("Final Score", f"{det_stego['p_final']*100:.2f}%")

                # quick bar chart
                fig_b, ax_b = plt.subplots(figsize=(6, 3))
                labels_b = ["Global χ²", "HUGO SPAM", "Final"]
                c_vals = [det_clean["p_global"], det_clean["p_hugo"], det_clean["p_final"]]
                s_vals = [det_stego["p_global"], det_stego["p_hugo"], det_stego["p_final"]]
                xb = np.arange(len(labels_b))
                wb = 0.35
                ax_b.bar(xb - wb/2, c_vals, wb, label="Clean", color="#6ee7b7", edgecolor="#064e3b")
                ax_b.bar(xb + wb/2, s_vals, wb, label="Stego", color="#fca5a5", edgecolor="#7f1d1d")
                ax_b.axhline(threshold, color="#facc15", ls="--", lw=1, label=f"Threshold ({threshold})")
                ax_b.set_xticks(xb)
                ax_b.set_xticklabels(labels_b, color="#e0e0e0")
                ax_b.set_ylim(0, 1.05)
                ax_b.set_ylabel("Score", color="#e0e0e0")
                ax_b.legend(fontsize=8)
                ax_b.tick_params(colors="#e0e0e0")
                fig_b.patch.set_facecolor("#1e1e2f")
                ax_b.set_facecolor("#1e1e2f")
                for sp in ax_b.spines.values():
                    sp.set_color("#3a3a5c")
                st.pyplot(fig_b, use_container_width=True)