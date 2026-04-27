import os
import cv2
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from src.feature_extractor import FeatureExtractor
from src.image_processor import ImageProcessor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report

def train_stego_detector():
    """
    Trains a robust Binary classifier (Clean vs Stego).
    Ensures that all versions of a base image stay together to prevent leakage.
    """
    extractor = FeatureExtractor()
    processor = ImageProcessor()
    
    dataset_path = "dataset/Balanced_Dataset"
    
    # We'll group by base image name to ensure strict separation
    base_images = {} # {base_name: {'clean': path, 'lsb': path, 'hugo': path}}
    
    print("🚀 Scanning balanced dataset...")
    clean_dir = os.path.join(dataset_path, "Clean_Images")
    lsb_dir = os.path.join(dataset_path, "Stego_LSB")
    hugo_dir = os.path.join(dataset_path, "Stego_HUGO")
    
    for f in os.listdir(clean_dir):
        if f.endswith(".tiff"):
            base = f.replace("_clean.tiff", "")
            base_images[base] = {'clean': os.path.join(clean_dir, f)}
            
    for f in os.listdir(lsb_dir):
        if f.endswith(".tiff"):
            base = f.replace("_lsb.tiff", "")
            if base in base_images: base_images[base]['lsb'] = os.path.join(lsb_dir, f)

    for f in os.listdir(hugo_dir):
        if f.endswith(".tiff"):
            base = f.replace("_hugo.tiff", "")
            if base in base_images: base_images[base]['hugo'] = os.path.join(hugo_dir, f)

    base_names = list(base_images.keys())
    print(f"📦 Found {len(base_names)} unique base images.")

    # Split BASE NAMES to ensure no leakage
    train_bases, test_bases = train_test_split(base_names, test_size=0.2, random_state=42)
    
    def prepare_data(names_list, augment=False):
        X, y = [], []
        total = len(names_list)
        for i, name in enumerate(names_list):
            print(f"\r   Progress: {i+1}/{total} base images processed...", end="")
            # Add Clean
            img = processor.read_image(base_images[name]['clean'])
            X.append(extractor.extract_features(img))
            y.append(0)
            if augment:
                X.append(extractor.extract_features(cv2.flip(img, 1)))
                y.append(0)

            # Add LSB
            img = processor.read_image(base_images[name]['lsb'])
            X.append(extractor.extract_features(img))
            y.append(1)
            
            # Add HUGO
            img = processor.read_image(base_images[name]['hugo'])
            X.append(extractor.extract_features(img))
            y.append(1)
        print() # New line after progress
        return np.array(X), np.array(y)


    print("\n🔨 Preparing Training Set (with augmentation)...")
    X_train, y_train = prepare_data(train_bases, augment=True)
    
    print("🔍 Preparing Test Set (pure originals)...")
    X_test, y_test = prepare_data(test_bases, augment=False)

    print(f"📈 Train size: {len(X_train)} | Test size: {len(X_test)}")

    # Pipeline
    print("\n🧠 Training Gradient Boosting Classifier...")
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('gb', GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42))
    ])
    model.fit(X_train, y_train)
    
    # Evaluate
    print("\n✅ Classification Report (Strict Binary Test):")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    joblib.dump(model, "src/models/stego_model.joblib")
    print(f"\n💾 Model saved to: src/models/stego_model.joblib")

if __name__ == "__main__":
    train_stego_detector()
