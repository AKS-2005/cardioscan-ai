import pandas as pd
import numpy as np
import json
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report 

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

def train_and_evaluate():
    print("Loading dataset...")
    df = pd.read_csv("heart_disease_uci.csv")
    
    # Target: num (0 is no disease, 1, 2, 3, 4 indicate heart disease)
    # Binary classification target: 0 -> 0, 1..4 -> 1
    df['target'] = (df['num'] > 0).astype(int)
    
    # Feature columns (excluding id, dataset, num, target)
    feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    X = df[feature_cols].copy()
    y = df['target'].copy()

    # Normalize boolean or string representations
    X['sex'] = X['sex'].astype(str)
    X['fbs'] = X['fbs'].astype(str)
    X['exang'] = X['exang'].astype(str)
    
    numeric_features = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']
    categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']

    # Preprocessors
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, eval_metric='logloss', random_state=42),
        "LightGBM": LGBMClassifier(n_estimators=100, max_depth=5, learning_rate=0.08, verbose=-1, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=0.8, random_state=42),
        "Support Vector Machine": SVC(probability=True, kernel='rbf', C=1.0, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800, random_state=42)
    }

    results = []
    best_model_name = None
    best_score = -1
    best_pipeline = None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
        # Fit pipeline
        pipeline.fit(X_train, y_train)
        
        # Predictions
        y_pred = pipeline.predict(X_test)
        if hasattr(pipeline, "predict_proba"):
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_proba)
        else:
            auc = accuracy_score(y_test, y_pred)
            
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()

        # 5-fold CV accuracy
        cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        model_stat = {
            "name": name,
            "accuracy": round(float(acc) * 100, 2),
            "precision": round(float(prec) * 100, 2),
            "recall": round(float(rec) * 100, 2),
            "f1": round(float(f1) * 100, 2),
            "auc": round(float(auc) * 100, 2),
            "cv_accuracy_mean": round(cv_mean * 100, 2),
            "cv_accuracy_std": round(cv_std * 100, 2),
            "confusion_matrix": cm,
            "params": str(clf)
        }
        results.append(model_stat)
        print(f"[{name}] Acc: {model_stat['accuracy']}%, F1: {model_stat['f1']}%, AUC: {model_stat['auc']}%, 5-Fold CV: {model_stat['cv_accuracy_mean']}%")

        # Choose best model primarily based on test accuracy & F1 score
        composite_score = (acc * 0.5) + (f1 * 0.3) + (auc * 0.2)
        if composite_score > best_score:
            best_score = composite_score
            best_model_name = name
            best_pipeline = pipeline

    # Sort results by accuracy descending
    results.sort(key=lambda x: (x['accuracy'], x['f1'], x['auc']), reverse=True)

    print(f"\n>>> BEST MODEL: {best_model_name} (Composite: {round(best_score*100, 2)}%)")

    # Save the best model pipeline
    joblib.dump(best_pipeline, "best_model_pipeline.joblib")
    
    # Save all models info
    output_data = {
        "best_model": best_model_name,
        "models": results,
        "features": {
            "numeric": numeric_features,
            "categorical": categorical_features,
            "all": feature_cols
        },
        "dataset_stats": {
            "total_records": len(df),
            "features_count": len(feature_cols),
            "healthy_count": int((y == 0).sum()),
            "disease_count": int((y == 1).sum()),
            "disease_percentage": round(float((y == 1).mean()) * 100, 1),
            "num_distribution": df['num'].value_counts().to_dict()
        }
    }
    
    with open("model_results.json", "w") as f:
        json.dump(output_data, f, indent=2)
    print("Saved best_model_pipeline.joblib and model_results.json successfully!")

if __name__ == "__main__":
    train_and_evaluate()
