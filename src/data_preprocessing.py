"""
Task 2: Hospital 30-day readmission project
Part B1: Data Preprocessing
- Handles missing values and special characters ('?')
- Eliminates columns and identifiers with a lot of missing data
- Groups ICD-9 diagnosis codes into clinical categories
- Scales numerical features and one-hot encodes categorical features
- Export now cleaned preprocessed data into data directory
"""
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
from pathlib import Path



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

def preprocessing_data(raw_data_path, output_data_path):
    print(f'Loading raw dataset from {raw_data_path}')
    df = pd.read_csv(raw_data_path)
    print(f"Initial shape: {df.shape[0]} rows, {df.shape[1]} columns")

    # Replacing '?' characters
    df.replace('?', np.nan, inplace=True)

    # Dropping unused administrative identifiers and columns with more than 40% missing data
    drop_cols = [
        'encounter_id',
        'patient_nbr',
        'weight',
        'payer_code',
        'medical_specialty',
    ]
    for col in drop_cols:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    # Handle missing demographic values
    df['race'] = df['race'].fillna('Unknown')

    # Dropping rows where gender is invalid
    df = df[df['gender'] != 'Unknown/Invalid']

    # Simplify diagnosis code into broad categories
    diagnosis_columns = ['diag_1', 'diag_2', 'diag_3']
    for col_name in diagnosis_columns:
        new_column_name = col_name + '_category'
        df[new_column_name] = df[col_name].apply(map_icd9_to_category)

    # Remove the original raw diagnosis code columns now that there are categories
    for col_name in diagnosis_columns:
        if col_name in df.columns:
            df.drop(columns=col_name, inplace=True)

    # Convert target column 'readmitted' into 1 or 0 for classification
    # Where 1 is readmitted within 30 days and 0 is anything else
    df['readmitted_binary'] = 0
    df.loc[df['readmitted'] == '<30', 'readmitted_binary'] = 1

    # Calculate and print the percentage of readmitted patients
    total_readmissions = df['readmitted_binary'].sum()
    total_patients = len(df)
    readmission_pct = (total_readmissions / total_patients) * 100
    print(f"Target distribution: {total_readmissions} readmitted patients ({readmission_pct:.2f}%)")

    # Drop the original text target column
    df.drop(columns='readmitted', inplace=True)

    # Separate the features (x) from the target columns (y)
    y = df['readmitted_binary']
    x = df.drop(columns='readmitted_binary')

    # Find which columns are numerical and which are text categories
    numerical_cols = []
    categorical_cols = []

    for col in x.columns:
        if x[col].dtype in ['int64', 'float64']:
            numerical_cols.append(col)
        else:
            categorical_cols.append(col)

    print(f"Number of numerical features: {len(numerical_cols)}")
    print(f"Number of categorical features: {len(categorical_cols)}")

    # Scale the numerical features so large numbers don't overpower small numbers
    scaler = StandardScaler()
    scaled_numbers_array = scaler.fit_transform(x[numerical_cols])
    x_num = pd.DataFrame(scaled_numbers_array, columns=numerical_cols, index=x.index)

    # One-Hot encode test categories into separate 1s and 0s
    x_cat = pd.get_dummies(x[categorical_cols], drop_first=True, dtype=int)

    # Put the scaled numbers, encoded text columns, and target column back together
    df_preprocessed = pd.concat([x_num, x_cat, y], axis=1)

    # Export the clean dataset to a new CSV file
    output_data_path.parent.mkdir(parents=True, exist_ok=True)
    df_preprocessed.to_csv(output_data_path, index=False)
    print(f"Preprocessed dataset saved to {output_data_path}")
    print(f"Final rows: {df_preprocessed.shape[0]}, Final columns: {df_preprocessed.shape[1]}")


if __name__ == '__main__':
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / 'data' / 'raw' / "diabetic_data.csv"
    processed_path = project_root / 'data' / 'processed' / 'preprocessed_diabetic_data.csv'
    preprocessing_data(raw_path, processed_path)


