import json
from api.index import app

client = app.test_client()

# 1. Test /api/index/ -> home
r_home = client.get('/api/index/')
print("r_home status:", r_home.status_code)
assert r_home.status_code == 200
assert b"Cardiovascular Risk Assessment" in r_home.data

# 2. Test /api/index/models -> models
r_models = client.get('/api/index/models')
print("r_models status:", r_models.status_code)
assert r_models.status_code == 200
assert b"Algorithm Performance Leaderboard" in r_models.data

# 3. Test /api/index/dataset -> dataset
r_dataset = client.get('/api/index/dataset')
print("r_dataset status:", r_dataset.status_code)
assert r_dataset.status_code == 200
assert b"Clinical Feature Dictionary" in r_dataset.data

# 4. Test /api/index/predict -> POST prediction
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
r_predict = client.post('/api/index/predict', data=json.dumps(payload_high), content_type='application/json')
print("r_predict status:", r_predict.status_code)
assert r_predict.status_code == 200
data = r_predict.get_json()
print("Prediction verdict:", data['verdict'])
assert data['prediction'] == 1

print("ALL VERCEL PATH REWRITE TESTS PASSED 100%!")
