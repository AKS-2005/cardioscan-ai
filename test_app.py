import json
from api.index import app

client = app.test_client()

# 1. Test GET /
res1 = client.get('/')
print("GET / status:", res1.status_code)
assert res1.status_code == 200

# 2. Test GET /api/index (Vercel rewrite scenario)
res_api = client.get('/api/index')
print("GET /api/index status:", res_api.status_code)
assert res_api.status_code == 200

# 3. Test GET /models
res2 = client.get('/models')
print("GET /models status:", res2.status_code)
assert res2.status_code == 200

# 4. Test GET /api/index with X-Vercel-Original-Path: /models
res_vmodels = client.get('/api/index', headers={'X-Vercel-Original-Path': '/models'})
print("GET /api/index with X-Vercel-Original-Path: /models status:", res_vmodels.status_code)
assert res_vmodels.status_code == 200
assert b'Algorithm Performance Leaderboard' in res_vmodels.data

# 5. Test POST /predict High Risk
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

# 6. Test POST /predict Healthy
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

print("ALL TESTS PASSED WITH VERCEL ROUTING MIDDLEWARE!")
