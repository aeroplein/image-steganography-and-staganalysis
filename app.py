import streamlit as st
from PIL import Image
import numpy as np 

st.set_page_config("StegoDetector", layout="wide")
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

    st.subheader("Visual Analysis")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("Original image")
        st.image(image, use_container_width=True)
    
    with col2:
        st.markdown("LSB Bit Space")
        st.info("plot_bit_planes function is gonna be connected here.")
        
        # st.pyplot(visualizer.plot_bit_planes(image_matrix))

    with col3:
        st.markdown("DCT Heatmap (Frequency)")
        st.info("DCT analysis to be implemented.")

    st.divider()

# kalan kısım backendden sonra devam edilecek.