import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_wine, fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report

def create_directories():
    """Create models directory if it doesn't exist."""
    os.makedirs("models", exist_ok=True)
    print("[*] Created 'models/' directory (or already exists)")

def train_wine_models():
    """Train and evaluate 4 models on the Wine dataset."""
    print("\n" + "="*50)
    print(" TRAINING WINE (NUMERICAL) MODELS ")
    print("="*50)
    
    # Load dataset
    wine = load_wine()
    X, y = wine.data, wine.target
    feature_names = wine.feature_names
    class_names = wine.target_names
    
    print(f"[*] Loaded Wine Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(class_names)} classes.")
    print(f"[*] Classes: {list(class_names)}")
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Preprocessing: standard scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler
    joblib.dump(scaler, "models/wine_scaler.pkl")
    print("[*] Saved StandardScaler to 'models/wine_scaler.pkl'")
    
    # Define models
    models = {
        "svm": SVC(probability=True, random_state=42),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=5)
    }
    
    # Train and evaluate each model
    results = {}
    for name, model in models.items():
        print(f"\n[+] Training {name.upper()}...")
        model.fit(X_train_scaled, y_train)
        
        # Predict
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        
        print(f"    -> Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        print("    -> Classification Report:")
        report = classification_report(y_test, preds, target_names=class_names, output_dict=False)
        print("\n".join(["        " + line for line in report.split("\n")]))
        
        # Save model
        joblib.dump(model, f"models/wine_{name}.pkl")
        print(f"[*] Serialized model to 'models/wine_{name}.pkl'")
        
    print("\n" + "-"*30)
    print(" Wine Model Training Summary ")
    print("-"*30)
    for name, acc in results.items():
        print(f"{name.upper():<20} : {acc*100:.2f}%")
        
    return results

def train_news_models():
    """Train and evaluate 4 models on the News (fetch_20newsgroups) dataset."""
    print("\n" + "="*50)
    print(" TRAINING NEWS (TEXT) MODELS ")
    print("="*50)
    
    # Select categories to fetch
    # Map newsgroups categories to readable labels
    # sci.space -> Technology
    # talk.politics.misc -> Politics
    # rec.sport.hockey -> Sports
    # comp.graphics -> Computers
    categories = ['sci.space', 'talk.politics.misc', 'rec.sport.hockey', 'comp.graphics']
    label_mapping = {
        'sci.space': 'Technology',
        'talk.politics.misc': 'Politics',
        'rec.sport.hockey': 'Sports',
        'comp.graphics': 'Computers'
    }
    
    print(f"[*] Fetching 20 Newsgroups dataset for categories: {categories}...")
    # Fetch all data (train + test split will be done manually to ensure consisten evaluation)
    news_data = fetch_20newsgroups(subset='all', categories=categories, random_state=42)
    
    X, y = news_data.data, news_data.target
    target_names = [label_mapping[cat] for cat in news_data.target_names]
    
    print(f"[*] Loaded News Dataset: {len(X)} samples, {len(target_names)} classes.")
    print(f"[*] Dynamic mapping: {dict(zip(news_data.target_names, target_names))}")
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # TF-IDF Vectorization
    print("[*] Preprocessing text using TfidfVectorizer...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', min_df=2)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Save the vectorizer
    joblib.dump(vectorizer, "models/news_vectorizer.pkl")
    # Save targets and mapping for inference
    metadata = {
        "target_names": target_names,
        "original_categories": news_data.target_names,
        "label_mapping": label_mapping
    }
    joblib.dump(metadata, "models/news_metadata.pkl")
    print("[*] Saved TfidfVectorizer and Metadata to 'models/'")
    
    # Define models
    # Note: SVM (LinearSVC) does not have predict_proba. We wrap it in CalibratedClassifierCV
    models = {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "svm": CalibratedClassifierCV(LinearSVC(random_state=42), method='sigmoid'),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    # Train and evaluate each model
    results = {}
    for name, model in models.items():
        print(f"\n[+] Training {name.upper()}...")
        model.fit(X_train_tfidf, y_train)
        
        # Predict
        preds = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        
        print(f"    -> Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        print("    -> Classification Report:")
        report = classification_report(y_test, preds, target_names=target_names, output_dict=False)
        print("\n".join(["        " + line for line in report.split("\n")]))
        
        # Save model
        joblib.dump(model, f"models/news_{name}.pkl")
        print(f"[*] Serialized model to 'models/news_{name}.pkl'")
        
    print("\n" + "-"*30)
    print(" News Model Training Summary ")
    print("-"*30)
    for name, acc in results.items():
        print(f"{name.upper():<20} : {acc*100:.2f}%")
        
    return results

if __name__ == "__main__":
    create_directories()
    
    wine_acc = train_wine_models()
    news_acc = train_news_models()
    
    print("\n" + "="*50)
    print(" ALL MODELS TRAINED SUCCESSFULLY! ")
    print("="*50)
    print("Ready to run Streamlit app!")
