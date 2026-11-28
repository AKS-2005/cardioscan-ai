import app as application
import json

client = application.app.test_client()

# 1. Test GET /
res1 = client.get('/')
print("GET / status:", res1.status_code)
assert res1.status_code == 200

# 2. Test GET /models
res2 = client.get('/models')
print("GET /models status:", res2.status_code)
assert res2.status_code == 200

# 3. Test POST /predict High Risk
payload_high = {
    'model': 'random_forest',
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
print("High Risk Result:", data4['verdict'], "| Risk:", data4['risk_percent'], "%")
assert data4["prediction"] == 1

# 4. Test POST /predict Healthy
payload_healthy = {
    'model': 'random_forest',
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
print("Healthy Result:", data5['verdict'], "| Risk:", data5['risk_percent'], "%")
assert data5["prediction"] == 0

print("All tests passed!")
