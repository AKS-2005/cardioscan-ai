# 🫀 CardioScan AI - Heart Disease Detection System

A complete end-to-end Machine Learning web application for coronary heart disease risk assessment trained on the **UCI Heart Disease Dataset** (via Kaggle). Built with a sleek modern **Deep Black / Dark Mode** design, full model comparison suite, and live interactive predictions using the best evaluated model (**XGBoost Classifier - 87.5% Accuracy**).

---

## 🚀 Features

1. **Machine Learning Pipeline (10 Supervised Classifiers)**:
   - Evaluated 10 state-of-the-art algorithms:
     - **XGBoost Classifier** (Best Model: **87.50% Accuracy**, **89.10% F1-Score**, **91.32% ROC-AUC**)
     - **Random Forest** (86.41% Accuracy, 92.79% ROC-AUC)
     - **Naive Bayes** (86.41% Accuracy, 87.80% F1)
     - **Support Vector Machine (SVC)** (85.33% Accuracy)
     - **LightGBM** (84.78% Accuracy)
     - **Gradient Boosting** (84.24% Accuracy)
     - **Logistic Regression** (83.15% Accuracy)
     - **K-Nearest Neighbors** (82.61% Accuracy)
     - **Decision Tree** (82.61% Accuracy)
     - **Neural Network (MLP)** (80.43% Accuracy)
   - Robust preprocessing with median imputation for numeric vitals and one-hot encoding for categorical clinical features.
   - 5-Fold Stratified Cross Validation.

2. **Frontend with Deep Black Aesthetics**:
   - Ultra-modern dark color scheme: Pitch black (`#060709`), obsidian cards (`#11131a`), neon emerald (`#00e699`), ruby crimson (`#ff3366`), and cyber blue accents.
   - Clean, responsive UI with zero clutter.

3. **Interactive Predictor Page (`/`)**:
   - Dynamic clinical biomarkers input form (Age, Sex, Chest Pain Type, Resting BP, Cholesterol, ECG, Max Heart Rate, ST Depression, Slope, Vessels, Thalassemia).
   - **1-Click Presets**: "Healthy Profile", "Moderate Risk", and "High Risk Profile" for instantaneous testing.
   - Real-time animated risk gauge meter with percentage score, clinical diagnostic verdict, and automatic factor breakdown.
   - Model switcher dropdown allowing instant comparison against any of the 10 models.

4. **Model Comparison & Performance Page (`/models`)**:
   - Leaderboard table displaying Accuracy, Precision, Recall/Sensitivity, F1-Score, ROC-AUC, and 5-Fold Cross Validation.
   - Interactive Chart.js visualizations (Accuracy Bar Chart and Multi-Metric Precision vs Recall vs F1 Chart).
   - Confusion Matrix for the best model (True Positives, True Negatives, Type I & Type II errors).
   - Medical diagnostic interpretations of ML metrics.

5. **Dataset Explorer (`/dataset`)**:
   - Complete feature definitions, clinical reference ranges, and live preview of the dataset.

---

## 🏃 How to Run

### Option 1: Direct Double-Click
Double-click `run.bat` in the workspace folder.

### Option 2: Terminal / Command Line
```bash
python app.py
```
Open your browser and navigate to:
**`http://127.0.0.1:5000/`**

---

## 📁 Project Structure

```
PRJ-0/
├── app.py                     # Flask web server & prediction API
├── heart_disease_uci.csv      # UCI Heart Disease dataset (920 records)
├── train_models.py            # Model training & benchmark suite
├── save_all_models.py         # Trains & serializes all 10 pipelines
├── model_results.json         # Evaluated metrics, confusion matrices, CV scores
├── best_model_pipeline.joblib # Serialized best model (XGBoost)
├── saved_models/              # All 10 trained joblib models
├── run.bat                    # One-click launcher script
├── test_app.py                # Automated endpoint test suite
├── static/
│   ├── css/style.css          # Deep black theme stylesheet
│   └── js/app.js              # Interactive UI, AJAX predictions, presets
└── templates/
    ├── base.html              # Base dark theme template & navigation
    ├── index.html             # Heart disease prediction page
    ├── models.html            # Model comparison leaderboard & charts
    └── dataset.html           # Dataset exploration & dictionary
```
