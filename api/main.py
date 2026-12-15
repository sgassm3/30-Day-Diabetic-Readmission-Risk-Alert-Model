"""
FastAPI clinical decision-support service for 30-day diabetic hospital readmission risk.
"""
import json
from pathlib import Path
from typing import Any
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import PatientDischargeRequest, PredictionResponse
from src.optimize import explain_patient_prediction
from src.preprocessing import clean_raw_dataframe

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / 'models' / 'readmission_pipeline.joblib'
METADATA_PATH = PROJECT_ROOT / 'models' / 'model_metadata.json'

app = FastAPI(
    title='30-Day Diabetic Readmission Risk API',
    description='Clinical decision-support endpoint returning readmission risk alerts and SHAP drivers.',
    version='1.0.0',
)


def load_artifacts() -> tuple[Any, float]:
    if not MODEL_PATH.exists():
        raise RuntimeError(f'Model artifact not found at {MODEL_PATH}. Run python -m src.optimize first.')
    pipeline = joblib.load(MODEL_PATH)
    threshold = 0.50
    if METADATA_PATH.exists():
        with open(METADATA_PATH, 'r') as f:
            meta = json.load(f)
            threshold = float(meta.get('default_decision_threshold', 0.50))
    return pipeline, threshold

@app.get('/')
def root() -> dict[str, str]:
    return {
        'service': '30-Day Diabetic Readmission Risk API',
        'version': '1.0.0',
        'docs': '/docs',
        'health': '/health',
        'predict': '/predict',
    }
@app.get('/health')
def health_check() -> dict[str, str | bool]:
    return {'status': 'healthy', 'model_loaded': MODEL_PATH.exists()}


@app.post('/predict', response_model=PredictionResponse)
def predict_readmission(patient: PatientDischargeRequest) -> PredictionResponse:
    try:
        pipeline, threshold = load_artifacts()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    # Convert validated request back using original column aliases (e.g., glyburide-metformin)
    raw_record = patient.model_dump(by_alias=True)
    raw_df = pd.DataFrame([raw_record])

    # Apply the exact stateless cleanup (ICD-9 grouping, missing value standardization)
    cleaned_df = clean_raw_dataframe(raw_df)

    prob = float(pipeline.predict_proba(cleaned_df)[0, 1])
    risk_label = 'High Risk' if prob >= threshold else 'Standard Risk'
    drivers = explain_patient_prediction(pipeline, cleaned_df, top_n=5)

    return PredictionResponse(
        risk_classification=risk_label,
        readmission_probability=round(prob, 4),
        decision_threshold=threshold,
        top_risk_drivers=drivers,
    )
