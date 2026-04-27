import os
import sys
import cv2
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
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
    
    print("Scanning balanced dataset...", flush=True)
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
    print(f"Found {len(base_names)} unique base images.", flush=True)

    # Split BASE NAMES to ensure no leakage
    train_bases, test_bases = train_test_split(base_names, test_size=0.2, random_state=42)
    
    def prepare_data(names_list, augment=False):
        X, y = [], []
        total = len(names_list)
        for i, name in enumerate(names_list):
            if (i+1) % 10 == 0 or i == 0 or i == total-1:
                print(f"   Progress: {i+1}/{total} base images processed...", flush=True)
            
            # ── Clean image ──
            img = processor.read_image(base_images[name]['clean'])
            X.append(extractor.extract_features(img))
            y.append(0)
            
            if augment:
                # Augment clean with horizontal flip (1 clean original + 1 clean aug = 2 clean)
                X.append(extractor.extract_features(cv2.flip(img, 1)))
                y.append(0)

            # ── LSB stego ──
            if 'lsb' in base_images[name]:
                img_lsb = processor.read_image(base_images[name]['lsb'])
                X.append(extractor.extract_features(img_lsb))
                y.append(1)

            # ── HUGO stego ──
            if 'hugo' in base_images[name]:
                img_hugo = processor.read_image(base_images[name]['hugo'])
                X.append(extractor.extract_features(img_hugo))
                y.append(1)
            
        return np.array(X), np.array(y)

    print("\nPreparing Training Set (with augmentation)...", flush=True)
    X_train, y_train = prepare_data(train_bases, augment=True)
    
    print("Preparing Test Set (pure originals)...", flush=True)
    X_test, y_test = prepare_data(test_bases, augment=False)

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}", flush=True)
    print(f"Feature dimensions: {X_train.shape[1]}", flush=True)
    
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"Train class distribution: {dict(zip(unique, counts))}", flush=True)

    # Handle NaN/Inf values
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=1e6, neginf=-1e6)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=1e6, neginf=-1e6)

    # ═══════════════════════════════════════════════════════
    # Model: Pipeline(Scaler + VotingClassifier(RF + GBT))
    # class_weight='balanced' handles remaining class imbalance
    # ═══════════════════════════════════════════════════════
    print("\nTraining Model (RF + GBT Ensemble with balanced weights)...", flush=True)
    
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('ensemble', VotingClassifier(
            estimators=[
                ('rf', RandomForestClassifier(
                    n_estimators=500,
                    max_depth=None,
                    min_samples_leaf=2,
                    max_features='sqrt',
                    class_weight='balanced',
                    random_state=42,
                    n_jobs=-1
                )),
                ('gb', GradientBoostingClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=5,
                    subsample=0.8,
                    min_samples_leaf=3,
                    random_state=42
                ))
            ],
            voting='soft'
        ))
    ])
    
    # Cross-validation
    print("Cross-Validation (5-fold)...", flush=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})", flush=True)
    print(f"CV Fold scores: {[round(s, 4) for s in cv_scores]}", flush=True)
    
    # Train final model
    model.fit(X_train, y_train)
    
    # Evaluate
    print("\nClassification Report (Strict Binary Test):", flush=True)
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred), flush=True)
    
    accuracy = np.mean(y_pred == y_test)
    print(f"\n>>> TEST ACCURACY: {accuracy:.4f} <<<", flush=True)
    
    os.makedirs("src/models", exist_ok=True)
    joblib.dump(model, "src/models/stego_model.joblib")
    print(f"Model saved to: src/models/stego_model.joblib", flush=True)
    
    return accuracy

if __name__ == "__main__":
    train_stego_detector()
