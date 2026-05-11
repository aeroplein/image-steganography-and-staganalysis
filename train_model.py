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
    Trains the baseline ensemble model.
    Note: Uses StratifiedKFold (Baseline version).
    """
    extractor = FeatureExtractor()
    processor = ImageProcessor()
    
    dataset_path = "dataset/Balanced_Dataset"
    
    base_images = {} 
    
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

    train_bases, test_bases = train_test_split(base_names, test_size=0.2, random_state=42)
    
    def prepare_data(names_list, augment=False):
        X, y = [], []
        total = len(names_list)
        for i, name in enumerate(names_list):
            if (i+1) % 10 == 0 or i == 0 or i == total-1:
                print(f"   Progress: {i+1}/{total} base images processed...", flush=True)
            
            img = processor.read_image(base_images[name]['clean'])
            X.append(extractor.extract_features(img))
            y.append(0)
            
            if augment:
                X.append(extractor.extract_features(cv2.flip(img, 1)))
                y.append(0)

            if 'lsb' in base_images[name]:
                img_lsb = processor.read_image(base_images[name]['lsb'])
                X.append(extractor.extract_features(img_lsb))
                y.append(1)

            if 'hugo' in base_images[name]:
                img_hugo = processor.read_image(base_images[name]['hugo'])
                X.append(extractor.extract_features(img_hugo))
                y.append(1)
            
        return np.array(X), np.array(y)

    print("\nPreparing Training Set...", flush=True)
    X_train, y_train = prepare_data(train_bases, augment=True)
    
    print("Preparing Test Set...", flush=True)
    X_test, y_test = prepare_data(test_bases, augment=False)

    X_train = np.nan_to_num(X_train)
    X_test = np.nan_to_num(X_test)

    print("\nTraining Baseline Ensemble...", flush=True)
    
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
    
    print("Cross-Validation...", flush=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    print(f"CV Accuracy: {cv_scores.mean():.4f}")
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    pe = 1 - accuracy
    
    print("\n" + "="*40)
    print("FINAL MODEL PERFORMANCE")
    print("="*40)
    print(f"TEST ACCURACY: {accuracy:.4f}")
    print(f"AVERAGE ERROR PROBABILITY (PE): {pe:.4f}")
    print("-" * 40)
    print("CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred))
    print("="*40)
    
    os.makedirs("src/models", exist_ok=True)
    joblib.dump(model, "src/models/stego_model.joblib")
    print(f"Model saved and ready for app demo!")
    
    return accuracy

if __name__ == "__main__":
    train_stego_detector()
