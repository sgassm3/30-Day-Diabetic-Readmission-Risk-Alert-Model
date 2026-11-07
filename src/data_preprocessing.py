"""
Task 1: Hospital 30-day readmission project
Part B1: Data Preprocessing
- Handles missing values and special characters ('?')
- Eliminates columns and identifiers with a lot of missing data
- Groups ICD-9 diagnosis codes into clinical categories
- Scales numerical features and one-hot encodes categorical features
"""
import numpy as np
import pandas as pd
from pathlib import Path
from pandas.io.xml import preprocess_data


def map_icd9_to_category(code):
    # Combines individual doctor diagnosis codes into standard health groups so the data is easier for the model to learn.
    if pd.isna(code) or code == '?':
        return 'Missing'

    code_str = str(code).strip()

    # Codes starting with V or E are for accidents or extra doctor notes, so group them as 'Other'
    if code_str.startswith(('V', 'E')):
        return 'Other'

    # convert code for classification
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
    if 500 <= val <= 629 or val == 788:
        return 'Genitourinary'
    if 140 <= val <= 239:
        return 'Neoplasms'
    return 'Other'

def proprocessing_data(raw_data_path, output_data_path):
    print(f'Loading raw dataset from {raw_data_path}')
    df = pd.read_csv(raw_data_path)
    print(f"Initial shape: {df.shape[0]} raws, {df.shape[1]} columns")

    # Replacing '?' characters
    df.replace('?', np.nan, inplace=True)


if __name__ == '__main__':
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / 'data' / 'raw' / "diabetic_dat.csv"
    processed_path = project_root / 'data' / 'processed' /
    preprocess_data((raw_path, processed_path))


