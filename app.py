import streamlit as st
from PIL import Image
import numpy as np 
import tempfile
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import sys
import cv2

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
    ["🔍 LSB & DCT Analysis", "🕵️ HUGO Steganography"],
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