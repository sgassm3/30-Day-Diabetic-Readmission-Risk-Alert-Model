"""
Unit and integration tests for clinical data preprocessing and pipeline inference.
Verifies ICD-9 grouping, HIPAA de-identification, schema resilience, and SHAP output.
"""
import time
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.optimize import explain_patient_prediction
from src.preprocessing import build_feature_pipeline, clean_raw_dataframe, map_icd9_to_category


def _make_sample_raw_df() -> pd.DataFrame:
    """Creates a tiny synthetic batch of diabetic patient records matching the UCI schema."""
    return pd.DataFrame([
        {
            'encounter_id': 1001,
            'patient_nbr': 55501,
            'race': 'Caucasian',
            'gender': 'Female',
            'age': '[70-80)',
            'weight': '?',
            'admission_type_id': 1,
            'discharge_disposition_id': 3,
            'admission_source_id': 7,
            'time_in_hospital': 6,
            'payer_code': 'MC',
            'medical_specialty': '?',
            'num_lab_procedures': 52,
            'num_procedures': 1,
            'num_medications': 18,
            'number_outpatient': 0,
            'number_emergency': 2,
            'number_inpatient': 4,
            'diag_1': '250.82',
            'diag_2': '428',
            'diag_3': '496',
            'number_diagnoses': 9,
            'max_glu_serum': 'None',
            'A1Cresult': '>8',
            'metformin': 'No',
            'repaglinide': 'No',
            'nateglinide': 'No',
            'chlorpropamide': 'No',
            'glimepiride': 'No',
            'acetohexamide': 'No',
            'glipizide': 'No',
            'glyburide': 'No',
            'tolbutamide': 'No',
            'pioglitazone': 'No',
            'rosiglitazone': 'No',
            'acarbose': 'No',
            'miglitol': 'No',
            'troglitazone': 'No',
            'tolazamide': 'No',
            'examide': 'No',
            'citoglipton': 'No',
            'insulin': 'Up',
            'glyburide-metformin': 'No',
            'glipizide-metformin': 'No',
            'glimepiride-pioglitazone': 'No',
            'metformin-rosiglitazone': 'No',
            'metformin-pioglitazone': 'No',
            'change': 'Ch',
            'diabetesMed': 'Yes',
            'readmitted': '<30',
        },
        {
            'encounter_id': 1002,
            'patient_nbr': 55502,
            'race': '?',
            'gender': 'Male',
            'age': '[40-50)',
            'weight': '?',
            'admission_type_id': 3,
            'discharge_disposition_id': 1,
            'admission_source_id': 1,
            'time_in_hospital': 2,
            'payer_code': '?',
            'medical_specialty': 'InternalMedicine',
            'num_lab_procedures': 25,
            'num_procedures': 0,
            'num_medications': 8,
            'number_outpatient': 0,
            'number_emergency': 0,
            'number_inpatient': 0,
            'diag_1': 'V45',
            'diag_2': '560',
            'diag_3': '?',
            'number_diagnoses': 4,
            'max_glu_serum': 'None',
            'A1Cresult': 'Norm',
            'metformin': 'Steady',
            'repaglinide': 'No',
            'nateglinide': 'No',
            'chlorpropamide': 'No',
            'glimepiride': 'No',
            'acetohexamide': 'No',
            'glipizide': 'No',
            'glyburide': 'No',
            'tolbutamide': 'No',
            'pioglitazone': 'No',
            'rosiglitazone': 'No',
            'acarbose': 'No',
            'miglitol': 'No',
            'troglitazone': 'No',
            'tolazamide': 'No',
            'examide': 'No',
            'citoglipton': 'No',
            'insulin': 'No',
            'glyburide-metformin': 'No',
            'glipizide-metformin': 'No',
            'glimepiride-pioglitazone': 'No',
            'metformin-rosiglitazone': 'No',
            'metformin-pioglitazone': 'No',
            'change': 'No',
            'diabetesMed': 'Yes',
            'readmitted': 'NO',
        },
    ])


@pytest.mark.parametrize(
    'code,expected',
    [
        ('250', 'Diabetes'),
        ('250.82', 'Diabetes'),
        ('414', 'Circulatory'),
        ('785', 'Circulatory'),
        ('486', 'Respiratory'),
        ('540', 'Digestive'),
        ('599', 'Genitourinary'),
        ('820', 'Injury'),
        ('715', 'Musculoskeletal'),
        ('174', 'Neoplasms'),
        ('V58', 'Other'),
        ('E880', 'Other'),
        ('?', 'Missing'),
        (np.nan, 'Missing'),
        ('invalid_code', 'Other'),
    ],
)
def test_map_icd9_to_category(code: object, expected: str) -> None:
    assert map_icd9_to_category(code) == expected


def test_clean_raw_dataframe_strips_hipaa_ids_and_formats_target() -> None:
    raw_df = _make_sample_raw_df()
    cleaned = clean_raw_dataframe(raw_df)

    # HIPAA identifiers and >39% missing columns must be removed
    for col in ['encounter_id', 'patient_nbr', 'weight', 'payer_code', 'medical_specialty']:
        assert col not in cleaned.columns

    # Missing race '?' should be imputed as 'Unknown'
    assert 'Unknown' in cleaned['race'].values

    # Binary target should map '<30' -> 1 and 'NO' -> 0
    assert cleaned['readmitted_binary'].tolist() == [1, 0]


def test_clean_raw_dataframe_drops_invalid_gender() -> None:
    raw_df = _make_sample_raw_df()
    raw_df.loc[0, 'gender'] = 'Unknown/Invalid'
    cleaned = clean_raw_dataframe(raw_df)
    assert len(cleaned) == 1


def test_pipeline_fit_predict_and_shap_explanation() -> None:
    # Replicate rows to give HistGradientBoosting enough samples to fit cleanly
    raw_df = pd.concat([_make_sample_raw_df()] * 15, ignore_index=True)
    cleaned = clean_raw_dataframe(raw_df)

    y = cleaned['readmitted_binary']
    x = cleaned.drop(columns=['readmitted_binary'])

    pipeline = Pipeline([
        ('preprocessor', build_feature_pipeline(x)),
        ('classifier', HistGradientBoostingClassifier(max_iter=10, min_samples_leaf=2, random_state=42)),
    ])
    pipeline.fit(x, y)

    # Verify inference runs well under the 2.0-second clinical latency requirement
    start = time.perf_counter()
    proba = pipeline.predict_proba(x.iloc[[0]])[0, 1]
    drivers = explain_patient_prediction(pipeline, x.iloc[[0]], top_n=3)
    elapsed = time.perf_counter() - start

    assert 0.0 <= proba <= 1.0
    assert len(drivers) == 3
    assert {'feature', 'impact', 'direction'}.issubset(drivers[0].keys())
    assert elapsed < 2.0
