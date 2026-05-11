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
from sklearn.model_selection import train_test_split, cross_val_score, GroupKFold
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report

def train_stego_detector():
    """
    Trains a robust Binary classifier (Clean vs Stego).
    Ensures that all versions of a base image stay together to prevent leakage.
    Tuned for higher Clean Recall (lower False Positives).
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
        X, y, groups = [], [], []
        total = len(names_list)
        for i, name in enumerate(names_list):
            if (i+1) % 10 == 0 or i == 0 or i == total-1:
                print(f"   Progress: {i+1}/{total} base images processed...", flush=True)
            
            # ── Clean image ──
            img = processor.read_image(base_images[name]['clean'])
            X.append(extractor.extract_features(img))
            y.append(0)
            groups.append(name)
            
            if augment:
                # Augment clean with horizontal flip (1 clean original + 1 clean aug = 2 clean)
                X.append(extractor.extract_features(cv2.flip(img, 1)))
                y.append(0)
                groups.append(name)

            # ── LSB stego ──
            if 'lsb' in base_images[name]:
                img_lsb = processor.read_image(base_images[name]['lsb'])
                X.append(extractor.extract_features(img_lsb))
                y.append(1)
                groups.append(name)

            # ── HUGO stego ──
            if 'hugo' in base_images[name]:
                img_hugo = processor.read_image(base_images[name]['hugo'])
                X.append(extractor.extract_features(img_hugo))
                y.append(1)
                groups.append(name)
            
        return np.array(X), np.array(y), np.array(groups)

    print("\nPreparing Training Set (with augmentation)...", flush=True)
    X_train, y_train, train_groups = prepare_data(train_bases, augment=True)
    
    print("Preparing Test Set (pure originals)...", flush=True)
    X_test, y_test, test_groups = prepare_data(test_bases, augment=False)

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}", flush=True)
    print(f"Feature dimensions: {X_train.shape[1]}", flush=True)
    
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"Train class distribution: {dict(zip(unique, counts))}", flush=True)

    # Handle NaN/Inf values
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=1e6, neginf=-1e6)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=1e6, neginf=-1e6)

    # ═══════════════════════════════════════════════════════
    # Model: Pipeline(Scaler + VotingClassifier(RF + GBT))
    # class_weight favoring Clean images (Class 0)
    # ═══════════════════════════════════════════════════════
    print("\nTraining Model (Tuned for High Clean Recall)...", flush=True)
    
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.98, random_state=42)), # Keep more detail for HUGO
        ('ensemble', VotingClassifier(
            estimators=[
                ('rf', RandomForestClassifier(
                    n_estimators=300,
                    max_depth=9,  # Deeper to catch specific patterns
                    min_samples_leaf=3, 
                    max_features='sqrt',
                    class_weight='balanced', 
                    random_state=42,
                    n_jobs=-1
                )),
                ('gb', GradientBoostingClassifier(
                    n_estimators=300, # More trees
                    learning_rate=0.05,
                    max_depth=5, # Deeper trees for non-linear HUGO features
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
    cv = GroupKFold(n_splits=5)
    cv_scores = cross_val_score(model, X_train, y_train, groups=train_groups, cv=cv, scoring='accuracy')
    print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})", flush=True)
    print(f"CV Fold scores: {[round(s, 4) for s in cv_scores]}", flush=True)
    
    # Train final model
    model.fit(X_train, y_train)
    
    # Final Test Set Evaluation
    print("\n" + "="*40)
    print("DETAILED PERFORMANCE BREAKDOWN")
    print("="*40)
    
    y_pred = model.predict(X_test)
    
    # Separate indexes for LSB and HUGO (since they were added in order in prepare_data)
    # X_test has: [Clean (0:16), LSB (16:32), HUGO (32:48)]
    n_test = len(test_bases)
    clean_idx = range(0, n_test)
    lsb_idx = range(n_test, 2*n_test)
    hugo_idx = range(2*n_test, 3*n_test)
    
    clean_acc = np.mean(y_pred[clean_idx] == 0)
    lsb_acc = np.mean(y_pred[lsb_idx] == 1)
    hugo_acc = np.mean(y_pred[hugo_idx] == 1)
    
    print(f"Clean Image Recall: {clean_acc:.4f}")
    print(f"LSB Detection Rate: {lsb_acc:.4f}")
    print(f"HUGO Detection Rate: {hugo_acc:.4f}")
    print("-" * 40)
    
    accuracy = np.mean(y_pred == y_test)
    pe = 1 - accuracy
    print(f"OVERALL TEST ACCURACY: {accuracy:.4f}")
    print(f"AVERAGE ERROR PROBABILITY (PE): {pe:.4f}")
    print("="*40)
    print(classification_report(y_test, y_pred))
    
    os.makedirs("src/models", exist_ok=True)
    joblib.dump(model, "src/models/stego_model.joblib")
    print(f"Model saved to: src/models/stego_model.joblib", flush=True)
    
    return accuracy

if __name__ == "__main__":
    train_stego_detector()
