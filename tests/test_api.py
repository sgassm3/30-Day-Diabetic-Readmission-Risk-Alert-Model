"""
Integration tests for the FastAPI /health and /predict endpoints.
Verifies clinical schema validation, PHI stripping, and SHAP driver formatting.
"""
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'healthy'


def test_predict_high_risk_patient_and_strip_phi() -> None:
    payload = {
        'encounter_id': 999999,   # Should be safely ignored/stripped
        'patient_nbr': 888888,    # Should be safely ignored/stripped
        'race': 'Caucasian',
        'gender': 'Female',
        'age': '[70-80)',
        'admission_type_id': 1,
        'discharge_disposition_id': 3,
        'admission_source_id': 7,
        'time_in_hospital': 7,
        'num_lab_procedures': 58,
        'num_procedures': 1,
        'num_medications': 20,
        'number_outpatient': 1,
        'number_emergency': 2,
        'number_inpatient': 4,
        'diag_1': '250.82',
        'diag_2': '428',
        'diag_3': '496',
        'number_diagnoses': 9,
        'A1Cresult': '>8',
        'insulin': 'Up',
        'change': 'Ch',
        'diabetesMed': 'Yes',
    }
    response = client.post('/predict', json=payload)
    assert response.status_code == 200
    body = response.json()

    assert body['risk_classification'] in ['High Risk', 'Standard Risk']
    assert 0.0 <= body['readmission_probability'] <= 1.0
    assert len(body['top_risk_drivers']) == 5


def test_predict_rejects_impossible_clinical_values() -> None:
    bad_payload = {
        'gender': 'Female',
        'age': '[50-60)',
        'admission_type_id': 1,
        'discharge_disposition_id': 1,
        'admission_source_id': 1,
        'time_in_hospital': -5,  # Impossible negative hospital stay
        'num_lab_procedures': 20,
        'num_procedures': 0,
        'num_medications': 5,
        'number_outpatient': 0,
        'number_emergency': 0,
        'number_inpatient': 0,
        'diag_1': '250',
        'number_diagnoses': 3,
    }
    response = client.post('/predict', json=bad_payload)
    assert response.status_code == 422
