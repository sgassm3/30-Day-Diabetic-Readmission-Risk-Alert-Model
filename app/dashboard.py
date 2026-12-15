"""
Lightweight Streamlit dashboard simulating the EHR Discharge Risk Alert screen.
Allows care coordinators to test patient profiles, inspect SHAP drivers,
and submit single-click feedback on unexpected risk scores.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any
import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimize import explain_patient_prediction
from src.preprocessing import clean_raw_dataframe

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / 'models' / 'readmission_pipeline.joblib'
METADATA_PATH = PROJECT_ROOT / 'models' / 'model_metadata.json'
FEEDBACK_LOG = PROJECT_ROOT / 'outputs' / 'clinician_feedback.jsonl'

st.set_page_config(page_title='30-Day Readmission Risk Support', layout='wide')


@st.cache_resource
def load_model() -> tuple[Any, float]:
    pipeline = joblib.load(MODEL_PATH)
    threshold = 0.50
    if METADATA_PATH.exists():
        with open(METADATA_PATH, 'r') as f:
            threshold = float(json.load(f).get('default_decision_threshold', 0.50))
    return pipeline, threshold


st.title('30-Day Hospital Readmission Risk Prevention System')
st.caption('Clinical Decision-Support Prototype — Diabetic Inpatient Discharge Screening')

if not MODEL_PATH.exists():
    st.error('Model artifact missing. Run `python -m src.optimize` first.')
    st.stop()

pipeline, default_thresh = load_model()

# Sidebar controls for clinician simulation
st.sidebar.header('Patient Discharge Profile')
preset = st.sidebar.selectbox(
    'Load Test Case Preset (Section A5l)',
    ['High-Risk Profile (Patient A)', 'Standard-Risk Profile (Patient B)', 'Custom Entry'],
)

if preset == 'High-Risk Profile (Patient A)':
    defaults = {'age': '[70-80)', 'gender': 'Female', 'los': 7, 'inpatient': 4, 'emergency': 2,
                'meds': 20, 'labs': 55, 'diagnoses': 9, 'discharge_id': 3, 'diag_1': '250.82',
                'a1c': '>8', 'insulin': 'Up', 'change': 'Ch'}
elif preset == 'Standard-Risk Profile (Patient B)':
    defaults = {'age': '[40-50)', 'gender': 'Male', 'los': 2, 'inpatient': 0, 'emergency': 0,
                'meds': 7, 'labs': 22, 'diagnoses': 4, 'discharge_id': 1, 'diag_1': '250.00',
                'a1c': 'Norm', 'insulin': 'Steady', 'change': 'No'}
else:
    defaults = {'age': '[60-70)', 'gender': 'Female', 'los': 4, 'inpatient': 1, 'emergency': 0,
                'meds': 12, 'labs': 40, 'diagnoses': 6, 'discharge_id': 1, 'diag_1': '414',
                'a1c': 'None', 'insulin': 'No', 'change': 'No'}

age = st.sidebar.selectbox('Age Bracket', ['[30-40)', '[40-50)', '[50-60)', '[60-70)', '[70-80)', '[80-90)'],
                           index=['[30-40)', '[40-50)', '[50-60)', '[60-70)', '[70-80)', '[80-90)'].index(defaults['age']))
gender = st.sidebar.selectbox('Gender', ['Female', 'Male'], index=['Female', 'Male'].index(defaults['gender']))
los = st.sidebar.slider('Length of Stay (Days)', 1, 14, defaults['los'])
inpatient = st.sidebar.number_input('Prior Inpatient Visits (Past Year)', 0, 20, defaults['inpatient'])
emergency = st.sidebar.number_input('Prior Emergency Visits (Past Year)', 0, 20, defaults['emergency'])
meds = st.sidebar.slider('Active Medications Count', 1, 50, defaults['meds'])
labs = st.sidebar.slider('Lab Procedures Count', 1, 120, defaults['labs'])
diagnoses = st.sidebar.slider('Total Diagnoses', 1, 16, defaults['diagnoses'])
discharge_id = st.sidebar.selectbox('Discharge Disposition ID (1=Home, 3=SNF)', [1, 3, 6, 18],
                                    index=[1, 3, 6, 18].index(defaults['discharge_id']))
diag_1 = st.sidebar.text_input('Primary ICD-9 Code', defaults['diag_1'])
a1c = st.sidebar.selectbox('HbA1c Result', ['None', 'Norm', '>7', '>8'],
                           index=['None', 'Norm', '>7', '>8'].index(defaults['a1c']))
insulin = st.sidebar.selectbox('Insulin Regimen', ['No', 'Steady', 'Up', 'Down'],
                               index=['No', 'Steady', 'Up', 'Down'].index(defaults['insulin']))
change = st.sidebar.selectbox('Medication Changed During Stay', ['No', 'Ch'],
                              index=['No', 'Ch'].index(defaults['change']))

threshold = st.sidebar.slider('Alert Decision Threshold', 0.30, 0.70, float(default_thresh), 0.05)

# Assemble full feature row matching training schema
patient_record = {
    'race': 'Caucasian', 'gender': gender, 'age': age,
    'admission_type_id': 1, 'discharge_disposition_id': discharge_id, 'admission_source_id': 7,
    'time_in_hospital': los, 'num_lab_procedures': labs, 'num_procedures': 1,
    'num_medications': meds, 'number_outpatient': 0, 'number_emergency': emergency,
    'number_inpatient': inpatient, 'diag_1': diag_1, 'diag_2': '428', 'diag_3': '?',
    'number_diagnoses': diagnoses, 'max_glu_serum': 'None', 'A1Cresult': a1c,
    'metformin': 'No', 'repaglinide': 'No', 'nateglinide': 'No', 'chlorpropamide': 'No',
    'glimepiride': 'No', 'acetohexamide': 'No', 'glipizide': 'No', 'glyburide': 'No',
    'tolbutamide': 'No', 'pioglitazone': 'No', 'rosiglitazone': 'No', 'acarbose': 'No',
    'miglitol': 'No', 'troglitazone': 'No', 'tolazamide': 'No', 'insulin': insulin,
    'glyburide-metformin': 'No', 'glipizide-metformin': 'No',
    'glimepiride-pioglitazone': 'No', 'metformin-rosiglitazone': 'No',
    'metformin-pioglitazone': 'No', 'change': change, 'diabetesMed': 'Yes',
}

cleaned_df = clean_raw_dataframe(pd.DataFrame([patient_record]))
prob = float(pipeline.predict_proba(cleaned_df)[0, 1])
is_high_risk = prob >= threshold
drivers = explain_patient_prediction(pipeline, cleaned_df, top_n=5)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader('EHR Discharge Alert Summary')
    if is_high_risk:
        st.error(f'HIGH RISK FOR 30-DAY READMISSION (Score: {prob:.1%})')
        st.markdown('**Recommended Care Coordination Actions:**\n'
                    '- Schedule 72-hour post-discharge primary care follow-up\n'
                    '- Complete pharmacist insulin/medication reconciliation\n'
                    '- Arrange home-health check-in prior to discharge')
    else:
        st.success(f'STANDARD RISK (Score: {prob:.1%})')
        st.markdown('Proceed with standard diabetic discharge instructions.')

with col2:
    st.subheader('Top Contributing Clinical Drivers (SHAP)')
    drivers_df = pd.DataFrame(drivers)
    st.dataframe(drivers_df, width='stretch', hide_index=True)

st.divider()
st.subheader('Clinician Feedback (Quality Monitoring)')
feedback_note = st.text_input('Optional note on alert accuracy or workflow fit:')
if st.button('Flag Unexpected Score / Submit Feedback'):
    FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'predicted_probability': round(prob, 4),
        'classification': 'High Risk' if is_high_risk else 'Standard Risk',
        'clinician_note': feedback_note or 'Flagged for QA review',
    }
    with open(FEEDBACK_LOG, 'a') as f:
        f.write(json.dumps(entry) + '\n')
    st.toast('Feedback logged for Quality Assurance review.')
