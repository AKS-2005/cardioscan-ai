import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier, 
    HistGradientBoostingClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

os.makedirs("saved_models", exist_ok=True)

df = pd.read_csv("heart_disease_uci.csv")
df['target'] = (df['num'] > 0).astype(int)

feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
X = df[feature_cols].copy()
y = df['target'].copy()

X['sex'] = X['sex'].astype(str)
X['fbs'] = X['fbs'].astype(str)
X['exang'] = X['exang'].astype(str)

numeric_features = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']
categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']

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

models = {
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

# Remove old models if present
for old in ["xgboost.joblib", "lightgbm.joblib"]:
    p = os.path.join("saved_models", old)
    if os.path.exists(p):
        os.remove(p)

for slug, clf in models.items():
    pipe = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    pipe.fit(X, y)
    joblib.dump(pipe, f"saved_models/{slug}.joblib")
    print(f"Saved saved_models/{slug}.joblib")

print("All models trained and saved!")
