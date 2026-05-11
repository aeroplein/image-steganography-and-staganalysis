# StegoDetector: Advanced Steganalysis Framework

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Abstract

**StegoDetector** is a high-performance steganography detection framework designed for the forensic analysis of digital images. It implements a hybrid methodology that integrates classical statistical steganalysis (Chi-Square attacks) with modern machine learning techniques (Ensemble Voting Classifiers). The system is specifically optimized for detecting both simple Least Significant Bit (LSB) embedding and sophisticated, content-adaptive steganography like **HUGO** (Highly Undetectable steGO). By utilizing a 364-dimensional rich feature vector and explainable AI (XAI) diagnostic tools, StegoDetector provides a robust solution for quantifying carrier integrity and identifying hidden adversarial payloads.

---

## 🔬 Mathematical Foundations

### 1. HUGO Distortion Modeling
HUGO minimizes the probability of detection by concentrating embedding changes in high-texture or noisy regions. The framework models the cost of changing pixel $x_i$ to $y_i$ as:

$$D(X, Y) = \sum_{i=1}^n \rho_i |x_i - y_i|$$

Where $\rho_i$ is the distortion penalty calculated via the weighted L1 distance in the SPAM feature space. StegoDetector simulates this by calculating local variance and edge density to approximate the $\rho$ (cost) map.

### 2. SPAM (Subtractive Pixel Adjacency Matrix)
To capture higher-order dependencies, we compute residuals $R_{i,j} = X_{i,j} - X_{i,j+1}$ and model them as a Markov chain. The transition probability matrix $M$ serves as a discriminative feature:

$$M_{u,v} = \Pr(R_{i,j+1} = v \mid R_{i,j} = u), \quad u,v \in \{-T, \dots, T\}$$

Our implementation uses a threshold $T=4$, resulting in a 169-dimensional vector per residual direction.

### 3. LSB Statistical Chi-Square Attack
Based on the theory of **Pairs of Values (PoVs)**, LSB embedding tends to equalize the frequencies of adjacent pixel values ($2k$ and $2k+1$). We evaluate the statistical significance using:

$$\chi^2 = \sum_{i=1}^k \frac{(h_{2i} - e_i)^2}{e_i}$$

where $h_{2i}$ is the observed frequency and $e_i$ is the expected frequency $(h_{2i} + h_{2i+1})/2$.

### 4. Image Restoration via Guided Filtering
To approximate the original cover image ($I_{cover}$), we apply an edge-preserving **Guided Filter**. The filter assumes a local linear model between the guidance image $G$ and the output $q$:

$$q_i = a_k G_i + b_k, \quad \forall i \in \omega_k$$

The residuals $r = I_{stego} - q$ are then subjected to CLAHE enhancement to reveal the high-frequency "stego-grit."

---

## 🛠 Technical Architecture

### Feature Engineering Pipeline
The framework extracts a **364-dimensional feature vector** categorized into:
*   **Spatial Domain**: LSB entropy, Pixel Adjacency Histograms (PAH), and SRM (Steganalysis Rich Model) residuals.
*   **Frequency Domain**: Histogram Characteristic Function (HCF) magnitudes via 2D-FFT.
*   **Cross-Channel**: LSB correlation between RGB channels to detect desynchronization caused by single-channel embedding.

### Detection Model
*   **Architecture**: Ensemble Voting Classifier ($RF \oplus GBT$).
*   **Preprocessing**: Standard Scaling + PCA (98% variance retention) to reduce dimensionality while preserving HUGO-sensitive nuances.
*   **Training Strategy**: GroupKFold cross-validation to prevent base-image leakage and synthetic augmentation for class balancing.

---

## 📊 Forensic Diagnostic Tools

StegoDetector offers a suite of visualization tools for deep-dive forensics:
*   **Residual Power Spectrum**: 2D-FFT of the high-pass filtered residuals to identify periodic artifacts.
*   **Distortion Heatmaps**: Visualizing the HUGO cost maps to predict where data is most likely hidden.
*   **Bit-Plane Slicing**: Direct visualization of the LSB plane to identify non-random patterns.

---

## 🚀 Setup & Execution

### Prerequisites
*   Python 3.8+
*   Dependencies listed in `requirements.txt`

### Installation
```bash
git clone https://github.com/your-repo/steganalysis.git
cd steganalysis
pip install -r requirements.txt
```

### Running the Dashboard
The interactive Streamlit dashboard allows for live embedding and detection:
```bash
streamlit run app.py
```

### Model Training
To retrain the ensemble model with your own dataset:
```bash
python train_model_final.py
```

---

## 📁 Project Structure

```text
├── src/
│   ├── detector.py          # Hybrid detection engine logic
│   ├── feature_extractor.py # 364-dim feature vector construction
│   ├── hugo.py             # HUGO simulation & distortion mapping
│   ├── image_processor.py   # Guided Filter & restoration logic
│   └── models/              # Serialized joblib models
├── app.py                   # Streamlit UI & Visualizations
├── train_model_final.py     # Production training pipeline
└── dataset/                 # Balanced training sets
```

---

## 📄 License
This project is licensed under the MIT License. See `LICENSE` for details.

## 🤝 Acknowledgments
This work was developed as part of a Image Processing course project, drawing inspiration from the **SPAM** (Pevny et al.) and **HUGO** (Pevny et al.) seminal papers in digital image forensics.
