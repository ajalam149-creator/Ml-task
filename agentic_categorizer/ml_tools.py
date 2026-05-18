import os
import joblib
import numpy as np

# Try to import streamlit for resource caching, fallback if running standalone
try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

def cache_resource_decorator(func):
    """Conditional decorator to use st.cache_resource if streamlit is running."""
    if HAS_STREAMLIT:
        return st.cache_resource(func)
    return func

@cache_resource_decorator
def load_wine_resources():
    """Load and cache Wine scaler and all trained models.
    
    Returns:
        dict: Scaler, models, and metadata.
    """
    models_dir = "models"
    resources = {}
    
    # Load Scaler
    scaler_path = os.path.join(models_dir, "wine_scaler.pkl")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found at {scaler_path}. Run train_classifiers.py first!")
    resources["scaler"] = joblib.load(scaler_path)
    
    # Load Models
    wine_models = ["svm", "logistic_regression", "random_forest", "knn"]
    resources["models"] = {}
    for name in wine_models:
        model_path = os.path.join(models_dir, f"wine_{name}.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model {name} not found at {model_path}. Run train_classifiers.py first!")
        resources["models"][name] = joblib.load(model_path)
        
    # Feature & Target names
    resources["class_names"] = ["class_0", "class_1", "class_2"]
    resources["feature_names"] = [
        "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
        "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
        "color_intensity", "hue", "od280/od315_of_diluted_wines", "proline"
    ]
    return resources

@cache_resource_decorator
def load_news_resources():
    """Load and cache News TfidfVectorizer, metadata, and all trained models.
    
    Returns:
        dict: Vectorizer, models, and metadata.
    """
    models_dir = "models"
    resources = {}
    
    # Load Vectorizer
    vectorizer_path = os.path.join(models_dir, "news_vectorizer.pkl")
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f"Vectorizer not found at {vectorizer_path}. Run train_classifiers.py first!")
    resources["vectorizer"] = joblib.load(vectorizer_path)
    
    # Load Metadata
    metadata_path = os.path.join(models_dir, "news_metadata.pkl")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata not found at {metadata_path}. Run train_classifiers.py first!")
    resources["metadata"] = joblib.load(metadata_path)
    
    # Load Models
    news_models = ["naive_bayes", "logistic_regression", "svm", "random_forest"]
    resources["models"] = {}
    for name in news_models:
        model_path = os.path.join(models_dir, f"news_{name}.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model {name} not found at {model_path}. Run train_classifiers.py first!")
        resources["models"][name] = joblib.load(model_path)
        
    return resources

def predict_wine(features, model_name, resources):
    """Predict Wine class using the selected model.
    
    Args:
        features (list or np.ndarray): 13 numeric features.
        model_name (str): One of 'svm', 'logistic_regression', 'random_forest', 'knn'.
        resources (dict): Loaded Wine resources.
        
    Returns:
        dict: Prediction results including class label, confidence, and all probas.
    """
    scaler = resources["scaler"]
    model = resources["models"][model_name]
    class_names = resources["class_names"]
    
    # Convert and scale input
    feats_arr = np.array(features).reshape(1, -1)
    feats_scaled = scaler.transform(feats_arr)
    
    # Run prediction
    pred_idx = int(model.predict(feats_scaled)[0])
    
    # Obtain confidence score (probabilities)
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(feats_scaled)[0]
    else:
        # Fallback if somehow probability is not available
        probas = np.zeros(len(class_names))
        probas[pred_idx] = 1.0
        
    confidence = float(probas[pred_idx])
    
    return {
        "class_index": pred_idx,
        "class_label": class_names[pred_idx],
        "confidence": confidence,
        "probabilities": {class_names[i]: float(probas[i]) for i in range(len(class_names))}
    }

def predict_news(text, model_name, resources):
    """Predict News category using the selected model.
    
    Args:
        text (str): Input text string.
        model_name (str): One of 'naive_bayes', 'logistic_regression', 'svm', 'random_forest'.
        resources (dict): Loaded News resources.
        
    Returns:
        dict: Prediction results including class label, confidence, and all probas.
    """
    vectorizer = resources["vectorizer"]
    model = resources["models"][model_name]
    metadata = resources["metadata"]
    target_names = metadata["target_names"]
    
    # Transform text to TF-IDF vector
    text_tfidf = vectorizer.transform([text])
    
    # Run prediction
    pred_idx = int(model.predict(text_tfidf)[0])
    
    # Obtain confidence score (probabilities)
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(text_tfidf)[0]
    else:
        # Fallback if somehow probability is not available
        probas = np.zeros(len(target_names))
        probas[pred_idx] = 1.0
        
    confidence = float(probas[pred_idx])
    
    return {
        "class_index": pred_idx,
        "class_label": target_names[pred_idx],
        "confidence": confidence,
        "probabilities": {target_names[i]: float(probas[i]) for i in range(len(target_names))}
    }
