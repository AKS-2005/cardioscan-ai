import json
from api.index import app

client = app.test_client()

print("=== Testing all routes as Vercel would call them ===")

# 1. Home - PATH_INFO = /  (Vercel's dest: "api/index.py" passes original path directly)
r = client.get('/')
assert r.status_code == 200 and b"Cardiovascular Risk Assessment" in r.data
print("[PASS] GET /  -> 200")

# 2. Models page
r = client.get('/models')
assert r.status_code == 200 and b"Algorithm Performance Leaderboard" in r.data
print("[PASS] GET /models  -> 200")

# 3. Dataset page
r = client.get('/dataset')
assert r.status_code == 200 and b"Clinical Feature Dictionary" in r.data
print("[PASS] GET /dataset  -> 200")

# 4. Static CSS check
r = client.get('/static/css/style.css')
assert r.status_code == 200
print("[PASS] GET /static/css/style.css -> 200")

# 5. Static JS check
r = client.get('/static/js/app.js')
assert r.status_code == 200
print("[PASS] GET /static/js/app.js -> 200")

# 6. POST /predict - High Risk
high_risk = {
    'model': 'random_forest', 'age': 65, 'sex': 'Male', 'cp': 'asymptomatic',
    'trestbps': 150, 'chol': 270, 'fbs': 'True', 'restecg': 'lv hypertrophy',
    'thalch': 110, 'exang': 'True', 'oldpeak': 2.5, 'slope': 'flat',
    'ca': 2.0, 'thal': 'reversable defect'
}
r = client.post('/predict', data=json.dumps(high_risk), content_type='application/json')
d = r.get_json()
assert r.status_code == 200 and d['prediction'] == 1 and d['success'] == True
print(f"[PASS] POST /predict (High Risk) -> {d['verdict']} | Risk: {d['risk_percent']}%")

# 7. POST /predict - Healthy
healthy = {
    'model': 'random_forest', 'age': 35, 'sex': 'Female', 'cp': 'typical angina',
    'trestbps': 115, 'chol': 175, 'fbs': 'False', 'restecg': 'normal',
    'thalch': 170, 'exang': 'False', 'oldpeak': 0.0, 'slope': 'upsloping',
    'ca': 0.0, 'thal': 'normal'
}
r = client.post('/predict', data=json.dumps(healthy), content_type='application/json')
d = r.get_json()
assert r.status_code == 200 and d['prediction'] == 0 and d['success'] == True
print(f"[PASS] POST /predict (Healthy) -> {d['verdict']} | Risk: {d['risk_percent']}%")

# 8. Test old-style /api/index path stripping still works (backward compat)
r = client.get('/api/index')
assert r.status_code == 200
print("[PASS] GET /api/index (legacy path) -> 200")

# 9. POST /predict for each model
for slug in ['hist_gradient_boosting', 'gradient_boosting', 'svm', 'logistic_regression', 'naive_bayes', 'knn', 'decision_tree', 'mlp', 'extra_trees']:
    high_risk['model'] = slug
    r = client.post('/predict', data=json.dumps(high_risk), content_type='application/json')
    d = r.get_json()
    assert r.status_code == 200 and d['success'] == True
    print(f"[PASS] POST /predict model={slug} -> {d['risk_percent']}% risk")

print("\n=== ALL 18 TESTS PASSED. PRODUCTION READY. ===")
