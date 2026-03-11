import streamlit as st
from PIL import Image
import numpy as np # Generally needed for matrix manipulation later

st.set_page_config("StegoDetector", layout="wide")
st.title("StegoDetector: LSB and DCT Anomaly Analysis")

uploaded_file = st.file_uploader("Upload the images to analyze-png or jpg", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Open the image
    image = Image.open(uploaded_file)
    
    # Suggestion: Convert to RGB to ensure 3 channels (R,G,B) 
    # This prevents errors if you upload a PNG with transparency (4 channels)
    # or a Grayscale image (1 channel) when your visualizer expects 3.
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Prepare matrix for your future visualizer functions
    image_matrix = np.array(image)

    st.subheader("Visual Analysis")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("Original image")
        st.image(image, use_container_width=True)
    
    with col2:
        st.markdown("LSB Bit Space")
        st.info("plot_bit_planes function is gonna be connected here.")
        # Uncomment when visualizer is ready
        # st.pyplot(visualizer.plot_bit_planes(image_matrix))

    with col3:
        st.markdown("DCT Heatmap (Frequency)")
        st.info("DCT analysis to be implemented.")

    st.divider()
