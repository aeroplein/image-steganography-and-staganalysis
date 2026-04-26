import streamlit as st
from PIL import Image
import numpy as np 
import tempfile
import os
import matplotlib.pyplot as plt
import sys

# Ensure src is in python path to import SteganalysisDetector
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from detector import SteganalysisDetector

st.set_page_config("StegoDetector", layout="wide")

# --- Konfigürasyon (Sidebar) ---
st.sidebar.header("Ayarlar (Configuration)")
threshold = st.sidebar.slider("Şüphe Eşik Değeri (Suspicion Threshold)", min_value=0.0, max_value=1.0, value=0.95, step=0.01)

st.title("StegoDetector: LSB and DCT Anomaly Analysis")

uploaded_file = st.file_uploader("Upload the images to analyze-png or jpg", type=["png", "jpg", "jpeg"])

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