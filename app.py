import os
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load model evaluation metrics
with open(os.path.join(BASE_DIR, "model_results.json"), "r") as f:
    MODEL_DATA = json.load(f)

# Slug mapping to saved models
MODEL_SLUGS = {
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Hist Gradient Boosting",
    "gradient_boosting": "Gradient Boosting",
    "extra_trees": "Extra Trees",
    "logistic_regression": "Logistic Regression",
    "svm": "Support Vector Machine",
    "knn": "K-Nearest Neighbors",
    "naive_bayes": "Naive Bayes",
    "decision_tree": "Decision Tree",
    "mlp": "Neural Network (MLP)"
}

LOADED_MODELS = {}

def train_model_on_the_fly(slug="random_forest"):
    """Fallback: train pipeline directly from CSV if pickled model is incompatible with runtime sklearn version."""
    df = pd.read_csv(os.path.join(BASE_DIR, "heart_disease_uci.csv"))
    df['target'] = (df['num'] > 0).astype(int)
    feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    X = df[feature_cols].copy()
    y = df['target'].copy()
    X['sex'] = X['sex'].astype(str)
    X['fbs'] = X['fbs'].astype(str)
    X['exang'] = X['exang'].astype(str)

    numeric_features = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']
    categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), numeric_features),
            ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical_features)
        ]
    )

    clf_map = {
        "random_forest": RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=120, max_depth=5, learning_rate=0.07, random_state=42),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42),
        "extra_trees": ExtraTreesClassifier(n_estimators=150, max_depth=6, random_state=42),
        "logistic_regression": LogisticRegression(max_iter=1000, C=0.8, random_state=42),
        "svm": SVC(probability=True, kernel='rbf', C=1.0, random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=7),
        "naive_bayes": GaussianNB(),
        "decision_tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "mlp": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800, random_state=42)
    }
    clf = clf_map.get(slug, clf_map["random_forest"])
    pipe = Pipeline([('preprocessor', preprocessor), ('classifier', clf)])
    pipe.fit(X, y)
    return pipe

def get_model(slug="random_forest"):
    if slug not in LOADED_MODELS:
        model_path = os.path.join(BASE_DIR, "saved_models", f"{slug}.joblib")
        try:
            if os.path.exists(model_path):
                LOADED_MODELS[slug] = joblib.load(model_path)
            else:
                LOADED_MODELS[slug] = joblib.load(os.path.join(BASE_DIR, "best_model_pipeline.joblib"))
        except Exception:
            LOADED_MODELS[slug] = train_model_on_the_fly(slug)
    return LOADED_MODELS[slug]

@app.route("/")
def home():
    best_model_info = next((m for m in MODEL_DATA["models"] if m["name"] == MODEL_DATA["best_model"]), MODEL_DATA["models"][0])
    return render_template(
        "index.html",
        best_model=MODEL_DATA["best_model"],
        best_model_info=best_model_info,
        model_slugs=MODEL_SLUGS,
        dataset_stats=MODEL_DATA["dataset_stats"]
    )

@app.route("/models")
def models_page():
    return render_template(
        "models.html",
        models=MODEL_DATA["models"],
        best_model=MODEL_DATA["best_model"],
        dataset_stats=MODEL_DATA["dataset_stats"]
    )

@app.route("/dataset")
def dataset_page():
    df = pd.read_csv(os.path.join(BASE_DIR, "heart_disease_uci.csv"))
    sample_data = df.head(15).replace({np.nan: "-"}).to_dict(orient="records")
    return render_template(
        "dataset.html",
        sample_data=sample_data,
        dataset_stats=MODEL_DATA["dataset_stats"],
        total_rows=len(df),
        columns=list(df.columns)
    )

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        model_slug = data.get("model", "random_forest")
        model = get_model(model_slug)
        model_display_name = MODEL_SLUGS.get(model_slug, model_slug.upper())

        # Extract features
        features = {
            "age": float(data.get("age", 50)),
            "sex": str(data.get("sex", "Male")),
            "cp": str(data.get("cp", "typical angina")),
            "trestbps": float(data.get("trestbps", 120)),
            "chol": float(data.get("chol", 200)),
            "fbs": str(data.get("fbs", "False")),
            "restecg": str(data.get("restecg", "normal")),
            "thalch": float(data.get("thalch", 150)),
            "exang": str(data.get("exang", "False")),
            "oldpeak": float(data.get("oldpeak", 0.0)),
            "slope": str(data.get("slope", "upsloping")),
            "ca": float(data.get("ca", 0.0)),
            "thal": str(data.get("thal", "normal"))
        }

        input_df = pd.DataFrame([features])
        
        # Predict (with automatic fallback if pickled SimpleImputer mismatches runtime sklearn)
        try:
            prediction = int(model.predict(input_df)[0])
        except Exception:
            model = train_model_on_the_fly(model_slug)
            LOADED_MODELS[model_slug] = model
            prediction = int(model.predict(input_df)[0])
        
        probability = 0.5
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_df)[0]
            probability = float(proba[1])
        else:
            probability = 1.0 if prediction == 1 else 0.0

        risk_percent = round(probability * 100, 1)

        # Risk categories and recommendations
        if risk_percent < 30:
            risk_level = "Low Risk"
            verdict = "Negative (No Heart Disease Detected)"
            risk_color = "#00e699" # Emerald neon
            severity_desc = "Vitals are within typical healthy cardiovascular ranges."
        elif risk_percent < 65:
            risk_level = "Moderate Risk"
            verdict = "Borderline / Early Signs Detected"
            risk_color = "#ffb703" # Amber
            severity_desc = "Certain indicators suggest elevated cardiovascular stress. Clinical follow-up recommended."
        else:
            risk_level = "High Risk"
            verdict = "Positive (Heart Disease Indicators Present)"
            risk_color = "#ff3366" # Neon Crimson
            severity_desc = "Multiple significant clinical markers indicate coronary heart disease risk."

        # Risk factors breakdown
        key_factors = []
        if features["age"] > 55:
            key_factors.append(f"Age ({int(features['age'])}) is an elevated risk bracket.")
        if features["trestbps"] >= 140:
            key_factors.append(f"Resting BP ({int(features['trestbps'])} mmHg) indicates Hypertension.")
        if features["chol"] >= 240:
            key_factors.append(f"Cholesterol ({int(features['chol'])} mg/dl) is high (Hypercholesterolemia).")
        if features["exang"] == "True":
            key_factors.append("Exercise-induced angina detected during physical exertion.")
        if features["oldpeak"] >= 2.0:
            key_factors.append(f"ST depression ({features['oldpeak']}) indicates significant myocardial ischemia.")
        if features["ca"] > 0:
            key_factors.append(f"Fluoroscopy shows {int(features['ca'])} colored major vessels.")
        if features["thal"] in ["fixed defect", "reversable defect"]:
            key_factors.append(f"Thallium stress test indicates {features['thal']}.")
        if features["cp"] == "asymptomatic":
            key_factors.append("Asymptomatic chest pain is strongly correlated with silent ischemia.")
        
        if not key_factors:
            key_factors.append("No critical clinical risk alarms identified in primary vitals.")

        return jsonify({
            "success": True,
            "prediction": prediction,
            "verdict": verdict,
            "risk_percent": risk_percent,
            "risk_level": risk_level,
            "risk_color": risk_color,
            "severity_desc": severity_desc,
            "key_factors": key_factors,
            "model_used": model_display_name,
            "is_best": (model_display_name == MODEL_DATA["best_model"])
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route("/api/models")
def api_models():
    return jsonify(MODEL_DATA)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
