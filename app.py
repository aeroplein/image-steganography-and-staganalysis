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
import streamlit.components.v1 as components

from src.detector import SteganalysisDetector
from src.hugo import HugoAnalyzer
from src.spatial import SpatialAnalyzer
from src.image_processor import ImageProcessor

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

# ───────────────────────── global helpers ──────────────────────
def _plot_heatmap(data: np.ndarray, title: str, cmap: str = "inferno", log_scale: bool = False):
    """Shared helper to plot a heatmap (distortion or texture)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    plot_data = np.log10(data + 1e-10) if log_scale else data
    im = ax.imshow(plot_data, cmap=cmap)
    ax.set_title(title, fontsize=10, color="#c4b5fd")
    ax.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.82)
    fig.patch.set_facecolor("#1e1e2f")
    ax.title.set_color("#e0e0e0")
    return fig

def _plot_distortion(rho: np.ndarray):
    return _plot_heatmap(rho, "HUGO Distortion Map (log₁₀ ρ)", cmap="inferno", log_scale=True)

def _plot_prob_map(prob: np.ndarray):
    return _plot_heatmap(prob, "Embedding Probability Map", cmap="magma")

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

def calculate_psnr_mse(original, restored):
    """Calculates MSE and PSNR between original and restored images."""
    mse = np.mean((original.astype(np.float32) - restored.astype(np.float32)) ** 2)
    if mse == 0:
        return 0.0, 100.0
    psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    return float(mse), float(psnr)


# ───────────────────────── sidebar nav ─────────────────────────
st.sidebar.title("🔐 StegoDetector")
st.sidebar.markdown("---")

# --- Konfigürasyon (Sidebar) ---
page = st.sidebar.radio(
    "Navigate",
    ["🔍 LSB & DCT Analysis", "🕵️ HUGO Steganography", "💬 Message Embedding", "🎓 Academic Diagnostic", "🤖 Model Training"],
    index=0,
)
st.sidebar.markdown("---")
st.sidebar.caption("Deep Learning – Steganalysis Project")


# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE 1 – LSB & DCT Analysis  (teammate's pulled code)      ║
# ╚══════════════════════════════════════════════════════════════╝
if page == "🔍 LSB & DCT Analysis":
    st.title("StegoDetector: LSB and DCT Anomaly Analysis")

    uploaded_file = st.file_uploader("Upload the images to analyze", type=["png", "jpg", "jpeg", "tiff", "tif"], key="lsb_uploader")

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
            detector = SteganalysisDetector()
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
            m1, m2, m3, m4 = st.columns(4)
            scores = result["scores"]
            m1.metric("Global χ² Score", f"{scores.get('global_lsb', 0)*100:.1f}%")
            m2.metric("Multi-scale χ²", f"{scores.get('multiscale_lsb', 0)*100:.1f}%")
            m3.metric("HUGO SPAM Skoru", f"{scores.get('hugo_anomaly', 0)*100:.1f}%")
            m4.metric("ML Güven Skoru", f"{scores.get('ml_confidence', 0)*100:.1f}%")

            # --- ML Verdict Section ---
            if result.get("metadata", {}).get("ml_trained", False):
                st.markdown(f"**🤖 ML Kararı (ML Verdict):** `{result.get('ml_verdict', 'N/A')}`")
            else:
                st.warning("⚠️ ML Modeli Yüklü Değil (ML Model Not Loaded) - Heuristics only.")

            # --- HUGO Natural Deviation Info ---
            metadata = result.get("metadata", {})
            l1_dist = metadata.get("hugo_l1_distance", 0.0)
            dyn_thresh = metadata.get("hugo_dynamic_threshold", 0.5)
            st.info(f"ℹ️ **HUGO Analysis Info:** L1 Distance (Deviation): `{l1_dist:.4f}` | "
                    f"Dynamic Threshold: `{dyn_thresh:.4f}`")
        else:
            st.error(f"Analiz sırasında hata oluştu: {result.get('message', 'Bilinmeyen Hata')}")

        st.divider()
        st.subheader("Görsel Kanıt Sunumu (Visual Evidence)")
        
        # Convert to grayscale for visualizations
        gray_image = image.convert('L')
        gray_matrix = np.array(gray_image)

        # Helper for LSB heatmap
        hugo_temp = HugoAnalyzer()
        texture_map = hugo_temp.compute_distortion_map(gray_matrix)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown("**Orijinal Görsel**")
            st.image(image, use_container_width=True)
        
        with col2:
            st.markdown("**Anomali Potansiyel Haritası**", help="Kırmızı bölgeler istatistiksel sapmaya en açık (pürüzsüz) alanları gösterir.")
            st.pyplot(_plot_heatmap(texture_map, "Risk Heatmap", cmap="inferno", log_scale=True))

        with col3:
            st.markdown("**LSB Bit Düzlemi (Bit Plane)**")
            lsb_plane = (gray_matrix & 1) * 255
            st.image(lsb_plane, use_container_width=True, clamp=True)
            st.caption("Rastgele karıncalanma gizli veri işaretidir.")

        with col4:
            st.markdown("**Histogram Dağılımı**")
            fig_hist, ax_h = plt.subplots(figsize=(5, 4))
            ax_h.hist(gray_matrix.flatten(), bins=256, range=[0, 256], color='teal', alpha=0.7)
            ax_h.set_title("Frekans Analizi", fontsize=10, color="#e0e0e0")
            fig_hist.patch.set_facecolor("#1e1e2f")
            ax_h.set_facecolor("#1e1e2f")
            ax_h.tick_params(colors="#e0e0e0")
            st.pyplot(fig_hist)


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

    def hugo_embed(rgb_array: np.ndarray, payload_rate: float):
        """
        Run HUGO STC-simulation embedding on the Green channel.
        Returns (stego_rgb, embed_results_dict).
        """
        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
        result = hugo.simulate_stc_embedding(gray, payload_rate)
        prob_map = result["embedding_probability_map"]

        # stochastic pixel flipping guided by the probability map
        rng = np.random.default_rng(42)
        flip_mask = rng.random(gray.shape) < prob_map

        stego_rgb = rgb_array.copy()
        green = stego_rgb[:, :, 1].astype(np.int16)
        # randomly +1 or -1
        direction = rng.choice([-1, 1], size=green.shape)
        green[flip_mask] += direction[flip_mask]
        stego_rgb[:, :, 1] = np.clip(green, 0, 255).astype(np.uint8)

        return stego_rgb, result

    def run_full_detection(image: np.ndarray) -> dict:
        """Run all detectors and return a results dict."""
        detector = SteganalysisDetector()
        res = detector.run_detection_from_array(image)
        
        scores = res["scores"]
        p_global = scores["global_lsb"]
        p_texture = scores["texture_lsb"]
        p_chunk = scores.get("multiscale_lsb", 0.0)
        p_hugo = scores["hugo_anomaly"]
        
        p_final = res.get("final_suspicion_score_float", 0.0)
        
        # Determine dominant method
        score_map = {"Global χ²": p_global, "Texture χ²": p_texture, "Multi-scale χ²": p_chunk, "HUGO SPAM": p_hugo}
        dominant = max(score_map, key=score_map.get)
        
        # Handle missing metadata with safe defaults
        metadata = res.get("metadata", {})
        
        return {
            "p_global": p_global,
            "p_texture": p_texture,
            "p_chunk": p_chunk,
            "p_hugo": p_hugo,
            "p_final": p_final,
            "p_ml": scores.get("ml_confidence", 0.0),
            "ml_verdict": res.get("ml_verdict", "N/A"),
            "ml_trained": metadata.get("ml_trained", False),
            "dominant": dominant,
            "texture_coverage": metadata.get("texture_coverage", 0.0),
            "hugo_l1": metadata.get("hugo_l1_distance", 0.0),
            "hugo_thresh": metadata.get("hugo_dynamic_threshold", 0.5),
            "is_stego": res["verdict"] == "STEGO_DETECTED",
        }



    # ── Step 1: Upload ───────────────────────────────────────────
    st.markdown('<div class="section-header">📤 Step 1 – Upload a Clean Image</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Choose an image (PNG, JPEG, TIFF)",
        type=["png", "jpg", "jpeg", "tiff", "tif"],
        key="hugo_uploader",
    )

    if uploaded is not None:
        pil_img = Image.open(uploaded)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        rgb_clean = np.array(pil_img)
        gray_clean = cv2.cvtColor(rgb_clean, cv2.COLOR_RGB2GRAY)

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
                stego_rgb, embed_result = hugo_embed(rgb_clean, payload_rate)
                rho = hugo.compute_distortion_map(gray_clean)

            # store in session
            st.session_state["stego_rgb"] = stego_rgb
            st.session_state["embed_result"] = embed_result
            st.session_state["rgb_clean"] = rgb_clean
            st.session_state["gray_clean"] = gray_clean
            st.session_state["rho"] = rho
            st.session_state["pil_img"] = pil_img

        # ── Step 3: Show Embedding Results ───────────────────────
        if "stego_rgb" in st.session_state:
            stego_rgb = st.session_state["stego_rgb"]
            embed_result = st.session_state["embed_result"]
            rgb_clean = st.session_state["rgb_clean"]
            gray_clean = st.session_state["gray_clean"]
            rho = st.session_state["rho"]
            pil_img = st.session_state["pil_img"]

            st.markdown('<div class="section-header">📊 Step 3 – Embedding Results</div>', unsafe_allow_html=True)

            # metrics row
            em1, em2, em3, em4 = st.columns(4)
            em1.metric("Payload Rate", f"{embed_result['payload_bpp']:.2f} bpp")
            em2.metric("Expected Changes", f"{embed_result['total_expected_changed']:,.0f}")
            em3.metric("Total Distortion", f"{embed_result['total_distortion']:,.1f}")
            actual_changes = int(np.sum(rgb_clean[:,:,1] != stego_rgb[:,:,1]))
            em4.metric("Actual Flipped Pixels", f"{actual_changes:,}")

            # visual comparison
            st.markdown("#### 🖼️ Visual Comparison")
            vc1, vc2, vc3 = st.columns(3)
            with vc1:
                st.markdown("**Original (Clean)**")
                st.image(pil_img, use_container_width=True)
            with vc2:
                st.markdown("**Stego Image**")
                st.image(stego_rgb, use_container_width=True, clamp=True)
            with vc3:
                st.markdown("**Pixel Difference (×50)**")
                st.pyplot(_plot_diff(rgb_clean[:,:,1], stego_rgb[:,:,1]), use_container_width=True)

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
                    res_clean = run_full_detection(rgb_clean)
                with st.spinner("Analyzing stego image …"):
                    res_stego = run_full_detection(stego_rgb)

                st.session_state["res_clean"] = res_clean
                st.session_state["res_stego"] = res_stego

            if "res_clean" in st.session_state:
                res_clean = st.session_state["res_clean"]
                res_stego = st.session_state["res_stego"]

                det1, det2 = st.columns(2)

                # ── Clean Image Results ──
                with det1:
                    st.markdown("##### 🟢 Clean Image")
                    _verdict_badge(res_clean["is_stego"], "Heuristic Verdict")
                    st.markdown(f"**🤖 ML Verdict:** `{res_clean['ml_verdict']}` ({res_clean['p_ml']*100:.1f}%)")
                    st.markdown("")
                    dc1, dc2, dc3, dc4 = st.columns(4)
                    dc1.metric("Global χ²", f"{res_clean['p_global']:.4f}")
                    dc2.metric("Multi-scale", f"{res_clean['p_chunk']:.4f}")
                    dc3.metric("HUGO SPAM", f"{res_clean['p_hugo']:.4f}")
                    dc4.metric("ML Score", f"{res_clean['p_ml']:.4f}")
                    st.metric("Hybrid Score", f"{res_clean['p_final']*100:.2f}%")
                    st.info(f"L1 Deviation: `{res_clean['hugo_l1']:.4f}` | Threshold: `{res_clean['hugo_thresh']:.4f}`")
                    st.caption(f"Dominant analysis: **{res_clean['dominant']}** · Texture coverage: {res_clean['texture_coverage']*100:.1f}%")

                # ── Stego Image Results ──
                with det2:
                    st.markdown("##### 🔴 Stego Image")
                    _verdict_badge(res_stego["is_stego"], "Heuristic Verdict")
                    st.markdown(f"**🤖 ML Verdict:** `{res_stego['ml_verdict']}` ({res_stego['p_ml']*100:.1f}%)")
                    st.markdown("")
                    ds1, ds2, ds3, ds4 = st.columns(4)
                    ds1.metric("Global χ²", f"{res_stego['p_global']:.4f}")
                    ds2.metric("Multi-scale", f"{res_stego['p_chunk']:.4f}")
                    ds3.metric("HUGO SPAM", f"{res_stego['p_hugo']:.4f}")
                    ds4.metric("ML Score", f"{res_stego['p_ml']:.4f}")
                    st.metric("Hybrid Score", f"{res_stego['p_final']*100:.2f}%")
                    st.info(f"L1 Deviation: `{res_stego['hugo_l1']:.4f}` | Threshold: `{res_stego['hugo_thresh']:.4f}`")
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
                labels = ["Global χ²", "Texture χ²", "Chunk χ²", "HUGO SPAM", "Hybrid"]
                clean_vals = [res_clean["p_global"], res_clean["p_texture"], res_clean["p_chunk"], res_clean["p_hugo"], res_clean["p_final"]]
                stego_vals = [res_stego["p_global"], res_stego["p_texture"], res_stego["p_chunk"], res_stego["p_hugo"], res_stego["p_final"]]

                x = np.arange(len(labels))
                w = 0.35
                bars1 = ax_bar.bar(x - w/2, clean_vals, w, label="Clean", color="#6ee7b7", edgecolor="#064e3b")
                bars2 = ax_bar.bar(x + w/2, stego_vals, w, label="Stego", color="#fca5a5", edgecolor="#7f1d1d")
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

    import zlib

    def _msg_to_bits(msg: str) -> np.ndarray:
        """Convert a UTF-8 string into a compressed bit array with a 4-byte length header."""
        raw = msg.encode("utf-8")
        compressed = zlib.compress(raw)
        length_bytes = len(compressed).to_bytes(4, "big")
        data = length_bytes + compressed
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        return bits

    def _bits_to_msg(bits: np.ndarray) -> str:
        """Recover UTF-8 string from a compressed bit array (with 4-byte length header)."""
        byte_arr = np.packbits(bits)
        length = int.from_bytes(byte_arr[:4].tobytes(), "big")
        msg_bytes = byte_arr[4:4 + length].tobytes()
        try:
            decompressed = zlib.decompress(msg_bytes)
            return decompressed.decode("utf-8", errors="replace")
        except Exception:
            return "[Error: Extraction failed – data may be corrupted or not compressed]"

    def embed_lsb_manual(gray: np.ndarray, msg: str):
        """Embed message into the LSB of the grayscale image pixel by pixel.
        Returns (stego_gray, num_bits_embedded)."""
        bits = _msg_to_bits(msg)
        flat = gray.ravel().copy()
        if len(bits) > len(flat):
            raise ValueError(
                f"Message too large! Need {len(bits)} pixels but image only has {len(flat)}.")
        # embed
        flat[:len(bits)] = (flat[:len(bits)] & 0xFE) | bits
        stego_gray = flat.reshape(gray.shape)
        return stego_gray, len(bits)

    def extract_lsb_manual(gray: np.ndarray) -> str:
        """Extract a message from the LSB of the grayscale image."""
        flat = gray.ravel()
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

    def _run_detection_simple(image: np.ndarray) -> dict:
        """Lightweight detection for the embedding page."""
        detector = SteganalysisDetector()
        res = detector.run_detection_from_array(image)
        scores = res["scores"]
        
        return {
            "p_global": scores["global_lsb"],
            "p_texture": scores["texture_lsb"],
            "p_chunk": scores["chunk_lsb"],
            "p_hugo": scores["hugo_anomaly"],
            "p_final": res["final_suspicion_score_float"],
            "texture_coverage": res["metadata"].get("texture_coverage", 0.0),
            "is_stego": res["verdict"] == "STEGO_DETECTED",
        }


    # ── Step 1: Upload ───────────────────────────────────────────
    st.markdown('<div class="section-header">📤 Step 1 – Upload an Image</div>', unsafe_allow_html=True)

    uploaded_embed = st.file_uploader(
        "Choose an image (PNG, JPEG, TIFF)",
        type=["png", "jpg", "jpeg", "tiff", "tif"],
        key="embed_uploader",
    )

    if uploaded_embed is not None:
        pil_embed = Image.open(uploaded_embed)
        if pil_embed.mode != "RGB":
            pil_embed = pil_embed.convert("RGB")

        embed_array = np.array(pil_embed)
        # We extract the Green channel for embedding to simulate realistic steganography
        # and preserve cross-channel ML features.
        embed_green = embed_array[:, :, 1].copy()

        st.image(pil_embed, caption=f"Uploaded: {embed_array.shape[1]}×{embed_array.shape[0]} px", width=350)

        # ── Step 2: Message & Method ─────────────────────────────
        st.markdown('<div class="section-header">✍️ Step 2 – Type Your Secret Message</div>', unsafe_allow_html=True)

        # ── Preset long texts – imported from src/preset_texts.py ──
        from preset_texts import PRESET_TEXTS as _PRESET_TEXTS  # noqa: E402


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
            capacity = embed_green.size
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
                            stego_g_result, n_bits = embed_lsb_manual(embed_green, secret_msg)
                            
                            stego_rgb = embed_array.copy()
                            stego_rgb[:, :, 1] = stego_g_result
                            stego_pil = Image.fromarray(stego_rgb)

                        st.session_state["emb_stego_pil"] = stego_pil
                        st.session_state["emb_stego_green"] = stego_g_result
                        st.session_state["emb_stego_rgb"] = stego_rgb
                        st.session_state["emb_n_bits"] = n_bits
                        st.session_state["emb_method"] = "LSB"
                        st.session_state["emb_original_green"] = embed_green
                        st.session_state["emb_original_pil"] = pil_embed
                        st.session_state["emb_original_arr"] = embed_array
                        st.session_state["emb_msg"] = secret_msg

                    else:  # HUGO
                        with st.spinner("Computing HUGO distortion map & embedding …"):
                            stego_g, n_bits, rho, _ = embed_hugo_message(embed_green, secret_msg)
                            
                            stego_rgb = embed_array.copy()
                            stego_rgb[:, :, 1] = stego_g
                            stego_pil = Image.fromarray(stego_rgb)

                        st.session_state["emb_stego_pil"] = stego_pil
                        st.session_state["emb_stego_green"] = stego_g
                        st.session_state["emb_stego_rgb"] = stego_rgb
                        st.session_state["emb_n_bits"] = n_bits
                        st.session_state["emb_method"] = "HUGO"
                        st.session_state["emb_rho"] = rho
                        st.session_state["emb_original_green"] = embed_green
                        st.session_state["emb_original_pil"] = pil_embed
                        st.session_state["emb_original_arr"] = embed_array
                        st.session_state["emb_msg"] = secret_msg

                except ValueError as e:
                    st.error(str(e))

        # ── Step 4: Results ──────────────────────────────────────
        if "emb_stego_pil" in st.session_state:
            stego_pil = st.session_state["emb_stego_pil"]
            stego_g_res = st.session_state["emb_stego_green"]
            stego_rgb_res = st.session_state["emb_stego_rgb"]
            n_bits = st.session_state["emb_n_bits"]
            emb_method = st.session_state["emb_method"]
            orig_green = st.session_state["emb_original_green"]
            orig_pil = st.session_state["emb_original_pil"]
            orig_arr = st.session_state["emb_original_arr"]
            original_msg = st.session_state["emb_msg"]

            st.markdown('<div class="section-header">📊 Step 4 – Results</div>', unsafe_allow_html=True)

            # metrics
            rm1, rm2, rm3 = st.columns(3)
            rm1.metric("Method", emb_method)
            rm2.metric("Bits Embedded", f"{n_bits:,}")
            changed_px = int(np.sum(orig_green != stego_g_res))
            rm3.metric("Pixels Changed", f"{changed_px:,}")

            # side-by-side images
            ic1, ic2 = st.columns(2)
            with ic1:
                st.markdown("**Original**")
                st.image(orig_pil, use_container_width=True)
            with ic2:
                st.markdown("**Stego Image**")
                st.image(stego_pil, use_container_width=True)

            # Embedding Map
            st.markdown("#### 🗺️ Embedding Map")
            ec1, ec2 = st.columns(2)
            with ec1:
                if emb_method == "LSB":

                    mask = np.zeros_like(orig_green, dtype=np.float32)
                    mask.ravel()[:n_bits] = 1.0
                    st.pyplot(_plot_heatmap(mask, "Sequential Bit Distribution", cmap="magma"), use_container_width=True)
                else: # HUGO
                    # Show where bits were actually placed (estimated change map or probability map)
                    hugo_temp = HugoAnalyzer()
                    rho = hugo_temp.compute_distortion_map(orig_green)
                    st.pyplot(_plot_heatmap(rho, "HUGO Adaptive Cost Map", cmap="inferno", log_scale=True), use_container_width=True)
            
            with ec2:
                # Amplified pixel difference (Green channel)
                diff = np.abs(orig_green.astype(np.int16) - stego_g_res.astype(np.int16)).astype(np.uint8)
                fig_d, ax_d = plt.subplots(figsize=(7, 3))
                im_d = ax_d.imshow(diff * 80, cmap="hot")
                ax_d.set_title("Amplified Difference (×80)", fontsize=10)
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
                        if "emb_original_green" in st.session_state:
                            extracted = extract_lsb_manual(stego_g_res)
                        else:
                            extracted = "[Cannot extract – original data missing]"
                    else:  # HUGO
                        extracted = extract_hugo_message(stego_g_res, orig_green)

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
                    det_clean = _run_detection_simple(orig_arr)
                    det_stego = _run_detection_simple(stego_rgb_res)
                st.session_state["emb_det_clean"] = det_clean
                st.session_state["emb_det_stego"] = det_stego

            if "emb_det_clean" in st.session_state:
                det_clean = st.session_state["emb_det_clean"]
                det_stego = st.session_state["emb_det_stego"]

                dd1, dd2 = st.columns(2)
                with dd1:
                    st.markdown("##### 🟢 Original")
                    _verdict_badge(det_clean["is_stego"], "Verdict")
                    st.markdown("")
                    ddc1, ddc2, ddc3 = st.columns(3)
                    ddc1.metric("Global χ²", f"{det_clean['p_global']:.4f}")
                    ddc2.metric("Chunk χ²", f"{det_clean['p_chunk']:.4f}")
                    ddc3.metric("HUGO SPAM", f"{det_clean['p_hugo']:.4f}")
                    st.metric("Final Score", f"{det_clean['p_final']*100:.2f}%")

                with dd2:
                    st.markdown("##### 🔴 Stego")
                    _verdict_badge(det_stego["is_stego"], "Verdict")
                    st.markdown("")
                    dds1, dds2, dds3 = st.columns(3)
                    dds1.metric("Global χ²", f"{det_stego['p_global']:.4f}")
                    dds2.metric("Chunk χ²", f"{det_stego['p_chunk']:.4f}")
                    dds3.metric("HUGO SPAM", f"{det_stego['p_hugo']:.4f}")
                    st.metric("Final Score", f"{det_stego['p_final']*100:.2f}%")

                # quick bar chart
                fig_b, ax_b = plt.subplots(figsize=(6, 3))
                labels_b = ["Global χ²", "Chunk χ²", "HUGO SPAM", "Final"]
                c_vals = [det_clean["p_global"], det_clean["p_chunk"], det_clean["p_hugo"], det_clean["p_final"]]
                s_vals = [det_stego["p_global"], det_stego["p_chunk"], det_stego["p_hugo"], det_stego["p_final"]]
                xb = np.arange(len(labels_b))
                wb = 0.35
                ax_b.bar(xb - wb/2, c_vals, wb, label="Clean", color="#6ee7b7", edgecolor="#064e3b")
                ax_b.bar(xb + wb/2, s_vals, wb, label="Stego", color="#fca5a5", edgecolor="#7f1d1d")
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

# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE 4 – Academic Diagnostic (DIP Requirements)            ║
# ╚══════════════════════════════════════════════════════════════╝
elif page == "🎓 Academic Diagnostic":
    st.title("🎓 Academic Diagnostic - Digital Image Processing")
    st.markdown(
        "This module provides scientific evidence for steganographic analysis using "
        "Image Restoration (Denoising) and Residual Mapping techniques."
    )

    uploaded_academic = st.file_uploader(
        "Upload an image for academic diagnostic analysis",
        type=["png", "jpg", "jpeg", "tiff", "tif"],
        key="academic_uploader"
    )

    if uploaded_academic:
        img = Image.open(uploaded_academic).convert("RGB")
        img_np = np.array(img)

        with st.spinner("Processing diagnostic modules..."):
            # Module 1: Image Restoration (Denoising)
            # Applying a 5x5 Median Filter as requested
            restored_np = cv2.medianBlur(img_np, 5)

            # Module 2: Image Enhancement (Residual Mapping)
            # 1. Calculate absolute difference (residual)
            residual_np = cv2.absdiff(img_np, restored_np)
            
            # 2. Convert to grayscale for enhancement
            residual_gray = cv2.cvtColor(residual_np, cv2.COLOR_RGB2GRAY)
            
            # 3. Apply CLAHE for visual enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced_residual = clahe.apply(residual_gray)

            # Module 3: Metrics Calculation
            mse, psnr = calculate_psnr_mse(img_np, restored_np)

        # UI Layout: Metrics
        st.markdown('<div class="section-header">📊 Diagnostic Metrics</div>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("Mean Squared Error (MSE)", f"{mse:.4f}")
        m2.metric("Peak Signal-to-Noise Ratio (PSNR)", f"{psnr:.2f} dB")

        # UI Layout: Image Comparison
        st.markdown('<div class="section-header">🖼️ Visual Evidence Comparison</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Original Image**")
            st.image(img, use_container_width=True)
            st.caption("Input image for analysis")

        with col2:
            st.markdown("**Restored Image**")
            st.image(restored_np, use_container_width=True)
            st.caption("Median Filter (5×5) applied")

        with col3:
            st.markdown("**Enhanced Residual Map**")
            st.image(enhanced_residual, use_container_width=True, clamp=True)
            st.caption("AbsDiff + CLAHE Enhancement")

        st.info(
            "💡 **Note:** The Enhanced Residual Map highlights high-frequency noise that is normally "
            "invisible. In a stego image, this map often reveals structured patterns or 'grit' "
            "introduced by the embedding process."
        )

# ╔══════════════════════════════════════════════════════════════╗
# ║  PAGE 5 – Model Training Dashboard                          ║
# ╚══════════════════════════════════════════════════════════════╝
elif page == "🤖 Model Training":
    st.title("🤖 ML Model Retraining Dashboard")
    st.markdown(
        "Use this panel to retrain the Gradient Boosting model on the `dataset/Balanced_Dataset` folder. "
        "This is required whenever the Feature Extractor architecture is updated (e.g., to the 105-D advanced vector)."
    )
    
    st.warning(
        "⚠️ **Requirement:** Make sure you have already generated the dataset using `dataset/generate_balanced_dataset.py`. "
        "The folder `dataset/Balanced_Dataset` must exist and contain the Clean, LSB, and HUGO subdirectories."
    )
    
    if st.button("🚀 Start Model Training", type="primary", use_container_width=True):
        with st.spinner("Training ML Model... Please wait, this may take a few minutes depending on dataset size."):
            import io
            from contextlib import redirect_stdout
            from train_model import train_stego_detector
            
            # Capture stdout to show in UI
            f = io.StringIO()
            success = False
            
            with redirect_stdout(f):
                try:
                    train_stego_detector()
                    success = True
                except Exception as e:
                    print(f"\n❌ Error during training: {e}")
            
            if success:
                st.success("✅ Model training completed successfully!")
            else:
                st.error("❌ Model training failed. Check the logs below.")
                
            st.code(f.getvalue(), language="text")