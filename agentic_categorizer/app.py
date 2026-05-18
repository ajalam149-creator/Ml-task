import os
import sys
import subprocess
import streamlit as st
import pandas as pd
import numpy as np

# Set Streamlit Page Configuration for a technical dark aesthetic
st.set_page_config(
    page_title="Agentic Multi-Model Categorization",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Technical/Dark-Theme aesthetic
st.markdown("""
<style>
    /* Dark Theme Core Adjustments */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    /* Headers & Text */
    h1, h2, h3, .stMarkdown {
        color: #ffffff !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22 !important;
        border-right: 1px solid #30363d;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #30363d !important;
    }
    
    /* Glowing model indicators */
    .model-badge {
        display: inline-flex;
        align-items: center;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85em;
        font-weight: 600;
        margin: 4px 2px;
    }
    .badge-loaded {
        background-color: rgba(35, 134, 54, 0.15);
        color: #56d364;
        border: 1px solid rgba(46, 160, 67, 0.4);
    }
    .badge-missing {
        background-color: rgba(248, 81, 73, 0.15);
        color: #ff7b72;
        border: 1px solid rgba(248, 81, 73, 0.4);
    }
    
    /* Custom Retro-Agent Terminal styling */
    .terminal-box {
        background-color: #090c10;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 20px;
        font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
        font-size: 0.9em;
        line-height: 1.6;
        color: #e6edf3;
        box-shadow: 0 4px 12px rgba(0,0,0,0.5);
        margin: 15px 0;
        overflow-x: auto;
    }
    .terminal-thought {
        color: #bc8cff;
        font-weight: bold;
    }
    .terminal-action {
        color: #58a6ff;
        font-weight: bold;
    }
    .terminal-observation {
        color: #56d364;
        font-weight: bold;
    }
    .terminal-final {
        color: #ffdf5d;
        font-weight: bold;
    }
    .terminal-cursor {
        display: inline-block;
        width: 8px;
        height: 15px;
        background-color: #56d364;
        animation: blink 1s step-end infinite;
        vertical-align: middle;
        margin-left: 4px;
    }
    @keyframes blink {
        50% { opacity: 0; }
    }
    
    /* Premium visual cards for results */
    .result-card {
        background: linear-gradient(135deg, #1f242c 0%, #161b22 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 6px 16px rgba(0,0,0,0.3);
        margin-top: 10px;
    }
    
    /* Glowing Prediction Badge */
    .pred-badge {
        font-size: 1.5em;
        font-weight: 700;
        padding: 8px 20px;
        border-radius: 8px;
        display: inline-block;
        text-align: center;
        letter-spacing: 0.5px;
        box-shadow: 0 0 15px rgba(0,0,0,0.2);
    }
    
    /* Tabs custom border */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        white-space: pre-wrap;
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px 8px 0px 0px;
        color: #8b949e;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f242c !important;
        border-bottom: 2px solid #58a6ff !important;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check if models are trained and present
def check_model_files():
    model_paths = {
        "wine_scaler": "models/wine_scaler.pkl",
        "wine_svm": "models/wine_svm.pkl",
        "wine_logistic_regression": "models/wine_logistic_regression.pkl",
        "wine_random_forest": "models/wine_random_forest.pkl",
        "wine_knn": "models/wine_knn.pkl",
        "news_vectorizer": "models/news_vectorizer.pkl",
        "news_naive_bayes": "models/news_naive_bayes.pkl",
        "news_logistic_regression": "models/news_logistic_regression.pkl",
        "news_svm": "models/news_svm.pkl",
        "news_random_forest": "models/news_random_forest.pkl"
    }
    status = {}
    all_exists = True
    for key, path in model_paths.items():
        exists = os.path.exists(path)
        status[key] = exists
        if not exists:
            all_exists = False
    return all_exists, status

# Import our custom logic, if trained. Let it fail gracefully inside app.
all_trained, file_status = check_model_files()

# Load agent inside session state so it's initialized only once
if "agent" not in st.session_state:
    if all_trained:
        try:
            from agent import RuleBasedReActAgent
            st.session_state.agent = RuleBasedReActAgent()
        except Exception as e:
            st.session_state.agent = None
            st.session_state.agent_err = str(e)
    else:
        st.session_state.agent = None

# Side navigation and metadata branding
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=70)
    st.markdown("### **COMSATS University Islamabad**")
    st.markdown("<p style='font-size: 0.85em; color: #8b949e; margin-top: -10px;'>Spring 2026 Semester Project</p>", unsafe_allow_html=True)
    st.markdown("## Agentic Multi-Model Categorization System")
    
    st.markdown("---")
    
    # Model serialization health indicators
    st.markdown("### **Model Status Registry**")
    
    def render_registry_item(name, exists):
        icon = "✓" if exists else "✗"
        badge_class = "badge-loaded" if exists else "badge-missing"
        label = "Loaded" if exists else "Missing"
        st.markdown(f"<div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;'><span style='font-size: 0.9em;'>{name}</span><span class='model-badge {badge_class}'>{icon} {label}</span></div>", unsafe_allow_html=True)
    
    st.markdown("<p style='font-size: 0.8em; color: #8b949e; text-transform: uppercase; font-weight: bold;'>Wine Classifiers</p>", unsafe_allow_html=True)
    render_registry_item("Wine Scaler", file_status["wine_scaler"])
    render_registry_item("SVM (Numerical)", file_status["wine_svm"])
    render_registry_item("Logistic Reg. (Numerical)", file_status["wine_logistic_regression"])
    render_registry_item("Random Forest (Numerical)", file_status["wine_random_forest"])
    render_registry_item("KNN (Numerical)", file_status["wine_knn"])
    
    st.markdown("<br><p style='font-size: 0.8em; color: #8b949e; text-transform: uppercase; font-weight: bold;'>News Classifiers</p>", unsafe_allow_html=True)
    render_registry_item("TF-IDF Vectorizer", file_status["news_vectorizer"])
    render_registry_item("Naive Bayes (Text)", file_status["news_naive_bayes"])
    render_registry_item("Logistic Reg. (Text)", file_status["news_logistic_regression"])
    render_registry_item("Linear SVM (Text)", file_status["news_svm"])
    render_registry_item("Random Forest (Text)", file_status["news_random_forest"])
    
    st.markdown("---")
    
    # Dataset factsheets
    st.markdown("### **Dataset Factsheets**")
    with st.expander("🍇 UCI Wine Dataset Details"):
        st.markdown("""
        - **Source**: `sklearn.datasets.load_wine()`
        - **Dimensionality**: 13 Numerical Features
        - **Targets**: 3 Classes (`class_0`, `class_1`, `class_2`)
        - **Purpose**: Chemical analysis of wines grown in Italy.
        """)
        
    with st.expander("📰 20 Newsgroups Details"):
        st.markdown("""
        - **Source**: `sklearn.datasets.fetch_20newsgroups()`
        - **Categories**: 4 (Mapped as follows)
          - `sci.space` $\rightarrow$ **Technology**
          - `talk.politics.misc` $\rightarrow$ **Politics**
          - `rec.sport.hockey` $\rightarrow$ **Sports**
          - `comp.graphics` $\rightarrow$ **Computers**
        - **Purpose**: Text categorization over message boards.
        """)

# Header Banner
st.markdown("<h1 style='text-align: center; margin-bottom: 5px;'>🤖 Agentic Multi-Model Categorization Console</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #8b949e; font-size: 1.1em; margin-bottom: 25px;'>COMSATS University Islamabad | Advanced Machine Learning Lab</p>", unsafe_allow_html=True)

# Training Trigger if models are missing
if not all_trained:
    st.warning("⚠️ Critical models are missing. You must train the classifiers before running inference.")
    if st.button("🚀 Train and Serialize All Models Now", use_container_width=True):
        with st.spinner("Training all 8 models on Wine and News datasets... This will take a few seconds."):
            try:
                # Run train_classifiers.py
                result = subprocess.run(["python", "train_classifiers.py"], capture_output=True, text=True, check=True)
                st.success("🎉 All models successfully trained and serialized to 'models/'!")
                # Re-verify and reload
                all_trained, file_status = check_model_files()
                from agent import RuleBasedReActAgent
                st.session_state.agent = RuleBasedReActAgent()
                st.rerun()
            except Exception as e:
                st.error(f"Error during model training: {e}")
                if 'result' in locals():
                    st.text_area("Training Logs:", result.stderr + "\n" + result.stdout, height=200)
    st.stop()

# Helper function to format the terminal logs
def format_terminal_text(log_text):
    lines = log_text.split("\n")
    formatted = []
    for line in lines:
        if line.startswith("Thought:"):
            formatted.append(f"<span class='terminal-thought'>Thought:</span> {line[8:]}")
        elif line.startswith("Action:"):
            formatted.append(f"<span class='terminal-action'>Action:</span> {line[7:]}")
        elif line.startswith("Observation:"):
            formatted.append(f"<span class='terminal-observation'>Observation:</span> {line[12:]}")
        elif line.startswith("Final Answer:"):
            formatted.append(f"<span class='terminal-final'>Final Answer:</span> {line[13:]}")
        else:
            formatted.append(line)
    return "<div class='terminal-box'>" + "<br>".join(formatted) + "<span class='terminal-cursor'></span></div>"

# Helper for badges styling based on result labels
def get_badge_html(label):
    color_map = {
        # News
        "Technology": {"bg": "rgba(156, 39, 176, 0.15)", "text": "#e040fb", "border": "rgba(224, 64, 251, 0.4)"},
        "Politics": {"bg": "rgba(230, 74, 25, 0.15)", "text": "#ff6e40", "border": "rgba(255, 110, 64, 0.4)"},
        "Sports": {"bg": "rgba(0, 131, 143, 0.15)", "text": "#00e5ff", "border": "rgba(0, 229, 255, 0.4)"},
        "Computers": {"bg": "rgba(46, 125, 50, 0.15)", "text": "#69f0ae", "border": "rgba(105, 240, 174, 0.4)"},
        # Wine
        "class_0": {"bg": "rgba(211, 47, 47, 0.15)", "text": "#ff5252", "border": "rgba(255, 82, 82, 0.4)"},
        "class_1": {"bg": "rgba(251, 192, 45, 0.15)", "text": "#ffd740", "border": "rgba(255, 215, 64, 0.4)"},
        "class_2": {"bg": "rgba(245, 124, 0, 0.15)", "text": "#ffab40", "border": "rgba(255, 171, 64, 0.4)"}
    }
    
    cfg = color_map.get(label, {"bg": "rgba(88, 166, 255, 0.15)", "text": "#58a6ff", "border": "rgba(88, 166, 255, 0.4)"})
    return f"""
    <div class='pred-badge' style='background-color: {cfg["bg"]}; color: {cfg["text"]}; border: 1px solid {cfg["border"]};'>
        {label}
    </div>
    """

# Create Tabs for Inputs
tab_text, tab_numerical = st.tabs(["📝 TEXT INPUT CLASSIFIER", "🍇 NUMERICAL INPUT CLASSIFIER"])

# Track submissions
run_inference = False
inference_input = None

with tab_text:
    st.markdown("### **Input Text Document**")
    st.write("Enter custom text to categorize it into one of four fields: *Technology, Politics, Sports, or Computers*.")
    
    # Try buttons
    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    text_example = ""
    
    with col_t1:
        if st.button("💡 Try: Sports Example", use_container_width=True):
            text_example = "The playoff game went into overtime after a dramatic third-period goal by the visiting team. The goaltender made a spectacular glove save in the final seconds of regulation, keeping their Stanley Cup hopes alive before the star winger clinched the victory in sudden death."
    with col_t2:
        if st.button("💡 Try: Politics Example", use_container_width=True):
            text_example = "The congressional committee convened a special hearing today to debate the new foreign policy bill. Lawmakers from both parties raised complex concerns regarding international trade agreements, budget allocations, and national security provisions."
    with col_t3:
        if st.button("💡 Try: Tech Example", use_container_width=True):
            text_example = "NASA's latest Martian rover completed an autonomous traverse across the Jezero Crater yesterday. Using integrated spectroscopic instruments and deep-space communication transceivers, it sent high-resolution geological scans directly back to the flight control station."
    with col_t4:
        if st.button("💡 Try: Computers Example", use_container_width=True):
            text_example = "I am developing an optimized pixel shader inside OpenGL to render realistic fluid simulations in real time. The algorithm implements fluid dynamics Navier-Stokes equations, utilizing double-buffered framebuffers for texture mapping."

    user_text = st.text_area("Write or paste document content:", value=text_example, height=180, key="text_area_input", placeholder="Enter your text here...")
    
    if st.button("🧠 Analyze Text Document with Agent", type="primary", use_container_width=True):
        if not user_text.strip():
            st.error("Please enter some text first!")
        else:
            inference_input = user_text
            run_inference = True

with tab_numerical:
    st.markdown("### **Input Wine Chemical Statistics**")
    st.write("Adjust the chemical sliders to configure the 13 wine properties. The agent will run predictions against the 3 classes.")
    
    # Example buttons for Wine Classes
    col_w0, col_w1, col_w2 = st.columns(3)
    # Wine statistics bounds and averages
    # Class 0: High Alcohol, High Proline, High Flavanoids
    # Class 1: Lower Alcohol, Lower Proline, High Hue
    # Class 2: High Malic, High Color, Low Flavanoids
    wine_default = [13.0, 2.3, 2.36, 19.5, 99.0, 2.29, 2.03, 0.36, 1.59, 5.0, 0.96, 2.6, 746.0]
    
    if col_w0.button("🍷 Set Example: Class 0 Characteristics", use_container_width=True):
        wine_default = [13.75, 1.73, 2.41, 16.0, 89.0, 2.6, 2.76, 0.29, 1.81, 5.6, 1.15, 2.9, 1320.0]
    if col_w1.button("🍷 Set Example: Class 1 Characteristics", use_container_width=True):
        wine_default = [12.29, 1.41, 1.98, 16.0, 85.0, 2.55, 2.5, 0.29, 1.77, 2.9, 1.23, 2.74, 428.0]
    if col_w2.button("🍷 Set Example: Class 2 Characteristics", use_container_width=True):
        wine_default = [13.15, 3.43, 2.4, 21.3, 108.0, 1.62, 0.67, 0.49, 0.97, 7.1, 0.63, 1.62, 560.0]

    # Create 3-column layout for chemical sliders to remain exceptionally compact and highly responsive
    col_f1, col_f2, col_f3 = st.columns(3)
    
    with col_f1:
        f_alcohol = st.slider("Alcohol", 11.0, 15.0, wine_default[0], step=0.01, help="Alcohol content by volume")
        f_malic_acid = st.slider("Malic Acid", 0.7, 5.8, wine_default[1], step=0.01)
        f_ash = st.slider("Ash", 1.3, 3.3, wine_default[2], step=0.01)
        f_alcalinity = st.slider("Alcalinity of Ash", 10.0, 30.0, wine_default[3], step=0.1)
        
    with col_f2:
        f_magnesium = st.slider("Magnesium", 70.0, 165.0, wine_default[4], step=1.0)
        f_phenols = st.slider("Total Phenols", 0.9, 4.0, wine_default[5], step=0.01)
        f_flavanoids = st.slider("Flavanoids", 0.3, 5.1, wine_default[6], step=0.01)
        f_nonflavanoid = st.slider("Nonflavanoid Phenols", 0.1, 0.7, wine_default[7], step=0.01)
        f_proanthocyanins = st.slider("Proanthocyanins", 0.4, 3.6, wine_default[8], step=0.01)
        
    with col_f3:
        f_color_intensity = st.slider("Color Intensity", 1.2, 13.0, wine_default[9], step=0.01)
        f_hue = st.slider("Hue", 0.4, 1.8, wine_default[10], step=0.01)
        f_od280 = st.slider("OD280/OD315 of Diluted Wines", 1.2, 4.0, wine_default[11], step=0.01)
        f_proline = st.slider("Proline", 270.0, 1680.0, wine_default[12], step=10.0, help="Proline content (mg/L)")

    wine_features = [
        f_alcohol, f_malic_acid, f_ash, f_alcalinity, f_magnesium,
        f_phenols, f_flavanoids, f_nonflavanoid, f_proanthocyanins,
        f_color_intensity, f_hue, f_od280, f_proline
    ]
    
    if st.button("🧠 Analyze Wine Properties with Agent", type="primary", use_container_width=True):
        inference_input = wine_features
        run_inference = True

# INFERENCE EXECUTION & PRESENTATION
if run_inference and st.session_state.agent is not None:
    st.markdown("---")
    
    # 1. Animated Spinner for ReAct Reasoning
    with st.spinner("🤖 Agent is reasoning... Executing ReAct loop rules..."):
        # Run agent
        result = st.session_state.agent.run(inference_input)
        
    if "error" in result:
        st.error(result["error"])
    else:
        # Display main results block
        st.markdown(f"### ⚙️ **Agent ReAct Telemetry & Reasoning Output**")
        
        # 2. Agent Reasoning Block (terminal format)
        st.markdown(format_terminal_text(result["reasoning_log"]), unsafe_allow_html=True)
        
        # Layout results split
        col_res1, col_res2 = st.columns([1, 1.2])
        
        with col_res1:
            st.markdown("<div class='result-card'>", unsafe_allow_html=True)
            st.markdown("<h3 style='margin-top: 0px;'>✨ Primary Category Verdict</h3>", unsafe_allow_html=True)
            
            # Prediction Badge
            st.markdown(get_badge_html(result["prediction"]), unsafe_allow_html=True)
            st.write("")
            
            # Confidence progress meter
            confidence_pct = result["confidence"] * 100
            st.markdown(f"**Confidence Level**: `{confidence_pct:.2f}%`")
            st.progress(result["confidence"])
            
            # Dataset indicator card
            st.markdown(f"""
            <div style='margin-top: 15px; padding: 10px; background-color: #0d1117; border-radius: 6px; border: 1px solid #30363d; font-size: 0.9em;'>
                <strong>Source Dataset</strong>: {result["dataset_indicator"]}
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # 3. Why this model explanation
            st.markdown("<br>", unsafe_allow_html=True)
            st.info(f"🧬 **Why this model? ({result['selected_model_name']})**\n\n{result['why_explanation']}")
            
        with col_res2:
            st.markdown("<div class='result-card'>", unsafe_allow_html=True)
            st.markdown("<h3 style='margin-top: 0px;'>📊 Unified Model Matrix Summary</h3>", unsafe_allow_html=True)
            st.write("Predictions and confidence distributions across all trained models for this specific input:")
            
            # Create a nice dataframe to display predictions and highlight selected one
            table_data = []
            for pred in result["all_predictions"]:
                indicator = "👈 Agent Choice" if pred["is_selected"] else ""
                table_data.append({
                    "Model": pred["model_name"] + (" ★" if pred["is_selected"] else ""),
                    "Predicted Class": pred["prediction"],
                    "Confidence": f"{pred['confidence']*100:.2f}%",
                    "Status": "Selected" if pred["is_selected"] else "Evaluated"
                })
                
            df = pd.DataFrame(table_data)
            st.table(df)
            
            # Expand to see raw probability matrices for all categories
            with st.expander("🔍 View Raw Probability Distribution Vectors"):
                for idx, pred in enumerate(result["all_predictions"]):
                    st.write(f"**{pred['model_name']}** Probability Weights:")
                    
                    # Create columns for probabilities
                    probas = pred["probabilities"]
                    cols = st.columns(len(probas))
                    for i, (label, val) in enumerate(probas.items()):
                        with cols[i]:
                            st.metric(label, f"{val*100:.1f}%")
                            
            st.markdown("</div>", unsafe_allow_html=True)
            
elif run_inference and st.session_state.agent is None:
    st.error("Agent failed to initialize. Please check model registries or run training script.")
