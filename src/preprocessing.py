"""
Data preprocessing and feature pipeline for 30-day hospital readmission risk.
- Cleans raw UCI diabetic encounter records without leaking test statistics
- Groups ICD-9 diagnosis codes into broad clinical categories
- Builds a reusable scikit-learn ColumnTransformer for scaling and encoding
"""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DROP_COLS = [
    'encounter_id',
    'patient_nbr',
    'weight',
    'payer_code',
    'medical_specialty',
    'examide',
    'citoglipton',
]


def map_icd9_to_category(code: Any) -> str:
    # Combines individual doctor diagnosis codes into broad clinical groups
    if pd.isna(code) or str(code).strip() == '?':
        return 'Missing'

    code_str = str(code).strip()
    if code_str.startswith(('V', 'E')):
        return 'Other'

    try:
        val = float(code_str)
    except ValueError:
        return 'Other'

    if 390 <= val <= 459 or val == 785:
        return 'Circulatory'
    if 460 <= val <= 519 or val == 786:
        return 'Respiratory'
    if 520 <= val <= 579 or val == 787:
        return 'Digestive'
    if int(val) == 250:
        return 'Diabetes'
    if 800 <= val <= 999:
        return 'Injury'
    if 710 <= val <= 739:
        return 'Musculoskeletal'
    if 580 <= val <= 629 or val == 788:
        return 'Genitourinary'
    if 140 <= val <= 239:
        return 'Neoplasms'
    return 'Other'


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Performs stateless row and column cleanup before train/test splitting."""
    df = df.copy()
    df = df.replace('?', np.nan)

    # Drop identifiers, columns with >39% missing values, and single-value columns
    existing_drops = [col for col in DROP_COLS if col in df.columns]
    df = df.drop(columns=existing_drops)

    if 'race' in df.columns:
        df['race'] = df['race'].fillna('Unknown')

    if 'gender' in df.columns:
        df = df[df['gender'] != 'Unknown/Invalid']

    # Group granular ICD-9 codes into 9 clinical categories
    for col_name in ['diag_1', 'diag_2', 'diag_3']:
        if col_name in df.columns:
            df[f'{col_name}_category'] = df[col_name].apply(map_icd9_to_category)
            df = df.drop(columns=[col_name])

    # Convert target column 'readmitted' into binary 1 (<30 days) or 0
    if 'readmitted' in df.columns:
        df['readmitted_binary'] = (df['readmitted'] == '<30').astype(int)
        df = df.drop(columns=['readmitted'])

    return df


def build_feature_pipeline(x_train: pd.DataFrame) -> ColumnTransformer:
    """Creates an unfitted ColumnTransformer based on training column types."""
    numerical_cols = x_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = x_train.select_dtypes(exclude=['int64', 'float64']).columns.tolist()

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols),
    ])

    return preprocessor


def prepare_and_save_cleaned_data(raw_data_path: Path, cleaned_output_path: Path) -> None:
    print(f"Loading raw dataset from {raw_data_path}")
    raw_df = pd.read_csv(raw_data_path)
    print(f"Initial shape: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")

    cleaned_df = clean_raw_dataframe(raw_df)

    total_readmissions = cleaned_df['readmitted_binary'].sum()
    readmission_pct = (total_readmissions / len(cleaned_df)) * 100
    print(f"Target distribution: {total_readmissions} readmitted patients ({readmission_pct:.2f}%)")

    cleaned_output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_output_path, index=False)
    print(f"Cleaned dataset saved to {cleaned_output_path}")
    print(f"Final rows: {cleaned_df.shape[0]}, Final columns: {cleaned_df.shape[1]}")


if __name__ == '__main__':
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / 'data' / 'raw' / 'diabetic_data.csv'
    cleaned_path = project_root / 'data' / 'processed' / 'cleaned_diabetic_data.csv'
    prepare_and_save_cleaned_data(raw_path, cleaned_path)