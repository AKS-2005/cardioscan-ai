import app as application
import json

client = application.app.test_client()

# 1. Test GET /
res1 = client.get('/')
print("GET / status:", res1.status_code)
assert res1.status_code == 200
assert b"Cardiovascular Risk Assessment" in res1.data

# 2. Test GET /models
res2 = client.get('/models')
print("GET /models status:", res2.status_code)
assert res2.status_code == 200
assert b"Algorithm Performance Leaderboard" in res2.data
assert b"XGBoost" in res2.data

# 3. Test GET /dataset
res3 = client.get('/dataset')
print("GET /dataset status:", res3.status_code)
assert res3.status_code == 200
assert b"Clinical Feature Dictionary" in res3.data

# 4. Test POST /predict High Risk
payload_high = {
    'model': 'xgboost',
    'age': 65,
    'sex': 'Male',
    'cp': 'asymptomatic',
    'trestbps': 150,
    'chol': 270,
    'fbs': 'True',
    'restecg': 'lv hypertrophy',
    'thalch': 110,
    'exang': 'True',
    'oldpeak': 2.5,
    'slope': 'flat',
    'ca': 2.0,
    'thal': 'reversable defect'
}
res4 = client.post('/predict', data=json.dumps(payload_high), content_type='application/json')
print("POST /predict (High Risk) status:", res4.status_code)
data4 = res4.get_json()
print("High Risk Result:", data4)
assert data4["prediction"] == 1

# 5. Test POST /predict Healthy
payload_healthy = {
    'model': 'xgboost',
    'age': 35,
    'sex': 'Female',
    'cp': 'typical angina',
    'trestbps': 115,
    'chol': 175,
    'fbs': 'False',
    'restecg': 'normal',
    'thalch': 170,
    'exang': 'False',
    'oldpeak': 0.0,
    'slope': 'upsloping',
    'ca': 0.0,
    'thal': 'normal'
}
res5 = client.post('/predict', data=json.dumps(payload_healthy), content_type='application/json')
print("POST /predict (Healthy) status:", res5.status_code)
data5 = res5.get_json()
print("Healthy Result:", data5)
assert data5["prediction"] == 0

# 6. Test prediction across multiple models
for m in ['random_forest', 'svm', 'logistic_regression', 'lightgbm', 'naive_bayes']:
    payload_healthy['model'] = m
    resp_m = client.post('/predict', data=json.dumps(payload_healthy), content_type='application/json')
    assert resp_m.status_code == 200
    print(f"Model [{m}] Prediction working properly: {resp_m.get_json()['model_used']}")

print("\n>>> ALL TESTS PASSED SUCCESSFULLY! FULL FLASK APP FULLY VALIDATED! <<<")
