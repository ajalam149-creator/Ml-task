import numpy as np
import ml_tools

class RuleBasedReActAgent:
    """A rule-based ReAct (Reasoning and Acting) Agent that automatically
    detects input type, determines the optimal model based on data properties,
    and runs predictions with step-by-step reasoning logs.
    """
    def __init__(self):
        self.wine_resources = None
        self.news_resources = None
        self.load_resources()
        
    def load_resources(self):
        """Pre-load model resources to verify they exist."""
        try:
            self.wine_resources = ml_tools.load_wine_resources()
            self.news_resources = ml_tools.load_news_resources()
            self.resources_loaded = True
        except Exception as e:
            self.resources_loaded = False
            print(f"[!] Warning: Could not load models yet: {e}. (Run train_classifiers.py first)")

    def auto_detect_input_type(self, input_data):
        """Auto-detect if input is numerical (wine features) or text (news text)."""
        if isinstance(input_data, str):
            # Check if it looks like a list of comma-separated numbers
            parts = [p.strip() for p in input_data.split(',')]
            if len(parts) == 13:
                try:
                    [float(x) for x in parts]
                    return "numerical"
                except ValueError:
                    pass
            return "text"
        
        elif isinstance(input_data, (list, np.ndarray)):
            return "numerical"
        
        elif isinstance(input_data, dict):
            return "numerical"
            
        return "text"

    def run(self, input_data):
        """Execute the ReAct loop on the input data.
        
        Returns:
            dict: {
                "input_type": "text" or "numerical",
                "selected_model": str,
                "reasoning_log": str,
                "prediction": str,
                "confidence": float,
                "all_predictions": list of dicts,
                "reasoning_summary": str
            }
        """
        # Ensure resources are loaded
        if not self.wine_resources or not self.news_resources:
            self.load_resources()
            if not self.wine_resources or not self.news_resources:
                return {
                    "error": "Models are not trained. Please run 'python train_classifiers.py' first!"
                }

        input_type = self.auto_detect_input_type(input_data)
        
        if input_type == "numerical":
            return self._process_numerical(input_data)
        else:
            return self._process_text(input_data)

    def _process_numerical(self, features):
        """Process 13 features of Wine dataset using ReAct reasoning."""
        # Clean input
        if isinstance(features, str):
            features = [float(x.strip()) for x in features.split(',')]
        elif isinstance(features, dict):
            # Sort keys if they represent wine feature names
            ordered_keys = self.wine_resources["feature_names"]
            features = [float(features[k]) for k in ordered_keys]
        else:
            features = [float(x) for x in features]
            
        features_arr = np.array(features)
        
        # We compute mean and std of features relative to the scaler parameters to understand dispersion
        scaler = self.wine_resources["scaler"]
        scaled_features = scaler.transform(features_arr.reshape(1, -1))[0]
        feature_std = float(np.std(scaled_features))
        
        # Extract features for rule checks
        magnesium = features[4]  # magnesium is the 5th feature (index 4)
        proline = features[12]   # proline is the 13th feature (index 12)
        
        # Step-by-step logs
        logs = []
        logs.append("Thought: Input detected as NUMERICAL data with 13 features (Wine Dataset). I need to analyze feature properties (dispersion, range, outliers) to select the optimal classifier.")
        
        # Analyze and print observations
        logs.append(f"Action: Compute statistics of the scaled input vector. (Raw Proline: {proline:.1f}, Raw Magnesium: {magnesium:.1f})")
        logs.append(f"Observation: Standard deviation of scaled features = {feature_std:.3f}. Outlier indicators: Proline = {proline:.1f} (High: >1000), Magnesium = {magnesium:.1f} (High: >120).")
        
        # Select Model based on rules
        if feature_std > 1.3 or proline > 1000 or magnesium > 120:
            selected_model = "random_forest"
            model_reasoning = "handles noisy non-linear data via ensemble voting"
            why_explanation = "The input displays high variance and extreme values (such as Proline or Magnesium), suggesting non-linear boundaries. Random Forest uses bootstrap aggregation (bagging) and randomized feature subsets, making it extremely resilient to outliers and non-linear patterns."
            logs.append(f"Thought: High variance/extreme values detected (std of scaled features = {feature_std:.2f} > 1.3, or magnesium/proline are outliers). A standard linear classifier might struggle or overfit. I will select the Random Forest model which handles noisy non-linear data via ensemble voting.")
        
        elif feature_std < 0.6:
            selected_model = "knn"
            model_reasoning = "proximity-based, works well with tight clusters"
            why_explanation = "The scaled input shows very low dispersion (std < 0.6), indicating feature values are highly compact and clustered close to typical class centroids. KNN is proximity-based, and thrives in classifying dense, tightly grouped clusters using local similarity."
            logs.append(f"Thought: Low feature variance/dispersion detected (std = {feature_std:.2f} < 0.6), meaning features reside close to typical cluster centers. I will select the KNN model as it is proximity-based and works well with tight clusters.")
        
        elif 0.6 <= feature_std <= 1.0:
            selected_model = "svm"
            model_reasoning = "maximizes margin between classes"
            why_explanation = "The features have a balanced, moderate variance with clean standard bounds, which is ideal for maximum-margin geometric split. Support Vector Machine (SVM) is optimal here as it projects data to find the hyperplanes that maximize the margin between classes."
            logs.append(f"Thought: Standard feature dispersion detected (std = {feature_std:.2f} is moderate). This indicates a highly structured geometric space where decision boundaries are well-defined. I will select the SVM model because it maximizes the margin between classes.")
        
        else:
            selected_model = "logistic_regression"
            model_reasoning = "probability-calibrated, interpretable"
            why_explanation = "The features show standard balanced characteristics where linear log-odds modeling is stable and highly explainable. Logistic Regression is selected because it is probability-calibrated and highly interpretable, offering clean linear odds for balanced datasets."
            logs.append(f"Thought: Features display balanced, standard properties. For statistical verification and ease of explanation, I will select the Logistic Regression model, which is probability-calibrated and highly interpretable.")

        # Act: Execute predictions on ALL models to build the summary comparison table
        logs.append(f"Action: Call 'ml_tools' toolset to evaluate the scaled input on ALL models. Primary tool: {selected_model}_wine_tool.")
        
        all_preds = []
        primary_pred = None
        
        # Run inference on all 4 models
        wine_models = ["svm", "logistic_regression", "random_forest", "knn"]
        model_display_names = {
            "svm": "SVM Classifier",
            "logistic_regression": "Logistic Regression",
            "random_forest": "Random Forest",
            "knn": "K-Nearest Neighbors"
        }
        
        for name in wine_models:
            pred_res = ml_tools.predict_wine(features, name, self.wine_resources)
            is_selected = (name == selected_model)
            
            model_res = {
                "model_key": name,
                "model_name": model_display_names[name],
                "prediction": pred_res["class_label"],
                "confidence": pred_res["confidence"],
                "probabilities": pred_res["probabilities"],
                "is_selected": is_selected
            }
            all_preds.append(model_res)
            
            if is_selected:
                primary_pred = pred_res
                
        logs.append(f"Observation: Primary model {selected_model} predicted {primary_pred['class_label']} with {primary_pred['confidence']*100:.1f}% confidence.")
        
        # Compile all predictions in the logs for ReAct visibility
        pred_logs = ", ".join([f"{m['model_name']}: {m['prediction']} ({m['confidence']*100:.1f}%)" for m in all_preds])
        logs.append(f"Observation: All model predictions: {pred_logs}")
        
        # Final Answer
        logs.append(f"Final Answer: The wine is categorized as {primary_pred['class_label']}. Selected Model: {selected_model.upper()} because it {model_reasoning}.")
        
        return {
            "input_type": "numerical",
            "selected_model": selected_model,
            "selected_model_name": model_display_names[selected_model],
            "reasoning_log": "\n".join(logs),
            "prediction": primary_pred["class_label"],
            "confidence": primary_pred["confidence"],
            "all_predictions": all_preds,
            "reasoning_summary": model_reasoning,
            "why_explanation": why_explanation,
            "dataset_indicator": "UCI Wine Dataset (13 Numerical Features)"
        }

    def _process_text(self, text):
        """Process Text query of fetch_20newsgroups using ReAct reasoning."""
        # Calculate text characteristics
        words = text.split()
        word_count = len(words)
        unique_words = len(set(words))
        lexical_diversity = unique_words / word_count if word_count > 0 else 0.0
        
        logs = []
        logs.append("Thought: Input detected as TEXT. I need to analyze word count, term density, and structural characteristics to choose the optimal text classifier.")
        
        logs.append(f"Action: Compute text attributes. (Word Count: {word_count}, Unique Words: {unique_words}, Lexical Diversity: {lexical_diversity:.3f})")
        logs.append(f"Observation: Document length is {word_count} words. Lexical density is {lexical_diversity:.2%}.")
        
        # Apply deterministic text selection rules
        if word_count < 50:
            selected_model = "naive_bayes"
            model_reasoning = "optimal for TF-IDF token distributions"
            why_explanation = "The input text is short (under 50 words). For short text snippets, document vectors are extremely sparse. Naive Bayes (MultinomialNB) computes class probabilities independently based on word occurrences. It is optimal for TF-IDF token distributions because its strong independence assumption acts as a regularizer, preventing overfitting on short inputs."
            logs.append(f"Thought: The input is a short text ({word_count} words < 50). Word frequency and count statistics will dominate the signal. I will select the Naive Bayes model because it is optimal for sparse TF-IDF token distributions in short texts.")
            
        elif 50 <= word_count < 150:
            selected_model = "logistic_regression"
            model_reasoning = "calibrated probabilities for text"
            why_explanation = "The input has a moderate length (between 50 and 150 words). This provides enough context for a dense linear fit of word weights. Logistic Regression is selected because it provides calibrated, highly interpretable probabilities for text classification by modeling the log-odds directly, avoiding the naive independence assumption while remaining fast."
            logs.append(f"Thought: The text has a moderate length ({word_count} words). This provides a balanced set of terms suitable for standard linear odds. I will select Logistic Regression to get calibrated probabilities and interpretable word weights.")
            
        else:
            selected_model = "svm"
            model_reasoning = "maximum margin for high-dimensional text"
            why_explanation = "The text is long and complex (150+ words), resulting in an extremely high-dimensional feature space. Linear Support Vector Machines (LinearSVC) are mathematically designed to find the optimal separating hyperplane with the maximum margin in high-dimensional spaces. SVMs are highly robust to the curse of dimensionality and achieve superb boundary separation on long articles."
            logs.append(f"Thought: The text is long and complex ({word_count} words >= 150), leading to a highly dimensional TF-IDF space. I will select the SVM (LinearSVC) model to find the optimal separating boundary, as it maximizes the margin for high-dimensional text.")

        # Act: Execute predictions on ALL models
        logs.append(f"Action: Call 'ml_tools' toolset to evaluate the text on ALL models. Primary tool: {selected_model}_news_tool.")
        
        all_preds = []
        primary_pred = None
        
        news_models = ["naive_bayes", "logistic_regression", "svm", "random_forest"]
        model_display_names = {
            "naive_bayes": "Multinomial Naive Bayes",
            "logistic_regression": "Logistic Regression",
            "svm": "Linear SVM (SVC)",
            "random_forest": "Random Forest Classifier"
        }
        
        for name in news_models:
            pred_res = ml_tools.predict_news(text, name, self.news_resources)
            is_selected = (name == selected_model)
            
            model_res = {
                "model_key": name,
                "model_name": model_display_names[name],
                "prediction": pred_res["class_label"],
                "confidence": pred_res["confidence"],
                "probabilities": pred_res["probabilities"],
                "is_selected": is_selected
            }
            all_preds.append(model_res)
            
            if is_selected:
                primary_pred = pred_res
                
        logs.append(f"Observation: Primary model {selected_model} predicted '{primary_pred['class_label']}' with {primary_pred['confidence']*100:.1f}% confidence.")
        
        pred_logs = ", ".join([f"{m['model_name']}: {m['prediction']} ({m['confidence']*100:.1f}%)" for m in all_preds])
        logs.append(f"Observation: All model predictions: {pred_logs}")
        
        # Final Answer
        logs.append(f"Final Answer: The text belongs to category '{primary_pred['class_label']}'. Selected Model: {selected_model.upper()} because it is the {model_reasoning}.")
        
        return {
            "input_type": "text",
            "selected_model": selected_model,
            "selected_model_name": model_display_names[selected_model],
            "reasoning_log": "\n".join(logs),
            "prediction": primary_pred["class_label"],
            "confidence": primary_pred["confidence"],
            "all_predictions": all_preds,
            "reasoning_summary": model_reasoning,
            "why_explanation": why_explanation,
            "dataset_indicator": "20 Newsgroups Text Dataset (4 Balanced Categories)"
        }
