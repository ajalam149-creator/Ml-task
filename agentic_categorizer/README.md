# Agentic Multi-Model Categorization System

An advanced Machine Learning and Rule-Based ReAct Agent system designed for the **COMSATS University Islamabad (Spring 2026)** curriculum. 

This system automatically detects input type (text vs. numerical) and uses a custom-coded ReAct-style agent (Reasoning and Acting) to select the optimal model based on structural properties of the input. It then returns step-by-step reasoning logs, a primary prediction, and a comparative performance matrix across all candidate classifiers.

---

## 🛠️ Project Structure
```
agentic_categorizer/
├── app.py                  # Streamlit Web Interface (Technical dark aesthetic)
├── agent.py                # ReAct agent logic (deterministic rules & execution trace)
├── ml_tools.py             # Inference wrappers & model loading (st.cache_resource)
├── train_classifiers.py    # Offline model training & serialization script
├── models/                 # Auto-created serialized models, scales, & vectorizers (.pkl)
├── requirements.txt        # Pinned packages
├── .env.example            # Environment sample
└── README.md               # User guide (This file)
```

---

## 🔬 Agent Reasoning Engine

The system uses a rule-based agent behaving as a **ReAct loop** (Thought $\rightarrow$ Action $\rightarrow$ Observation $\rightarrow$ Final Answer) to select the most suitable machine learning model.

### A. Numerical (UCI Wine) Selection Rules
- **High Variance or Extreme Values** (e.g., standard deviation of scaled input $> 1.3$, or raw Proline $> 1000$, Magnesium $> 120$):
  - **Selected Model**: **Random Forest** ("handles noisy non-linear data via ensemble voting")
- **Dense Clusters / Proximity-Based** (e.g., low dispersion with scaled standard deviation $< 0.6$):
  - **Selected Model**: **KNN** ("proximity-based, works well with tight clusters")
- **Linearly Separable / Moderate Dispersion** (e.g., standard deviation between $0.6$ and $1.0$):
  - **Selected Model**: **SVM** ("maximizes margin between classes")
- **Interpretable / Balanced Dispersion** (fallback / moderate values):
  - **Selected Model**: **Logistic Regression** ("probability-calibrated, interpretable")

### B. Text (20 Newsgroups) Selection Rules
- **Short Text & Word Frequency Focus** (word count $< 50$):
  - **Selected Model**: **Naive Bayes** ("optimal for TF-IDF token distributions")
- **Moderate Length & Probabilistic Needs** (word count between $50$ and $150$):
  - **Selected Model**: **Logistic Regression** ("calibrated probabilities for text")
- **Complex Patterns & High-Dimensional Text** (word count $\ge 150$):
  - **Selected Model**: **SVM (LinearSVC)** ("maximum margin for high-dimensional text")

---

## 🚀 Setup & Execution Guide

### 1. Installation
Ensure you have Python 3.10+ installed. In your terminal, navigate to the project directory and run:
```bash
pip install -r requirements.txt
```

### 2. Train the Classifiers
Before launching the application, you must train the machine learning classifiers. The script loads the datasets, fits the preprocessors, trains 8 classifiers, and serializes everything to the `models/` directory:
```bash
python train_classifiers.py
```
*Expected output: Full training details, class accuracies, and a confirmation that all models were saved successfully.*

### 3. Run the Streamlit Dashboard
Launch the visual web interface with:
```bash
streamlit run app.py
```
Your browser will automatically open to `http://localhost:8501`.

---

## 📊 Summary of Serialized Artifacts
Once trained, the `models/` directory will contain:
- `wine_scaler.pkl`: The StandardScaler fitted on the Wine dataset.
- `news_vectorizer.pkl`: The TfidfVectorizer fitted on the News text corpus.
- `news_metadata.pkl`: Classification mappings and category labels.
- `wine_svm.pkl`, `wine_logistic_regression.pkl`, `wine_random_forest.pkl`, `wine_knn.pkl`
- `news_naive_bayes.pkl`, `news_logistic_regression.pkl`, `news_svm.pkl`, `news_random_forest.pkl`
