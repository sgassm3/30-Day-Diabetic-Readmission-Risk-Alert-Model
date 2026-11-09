"""
Task 1: Hospital 30-day readmission project
Parts B5 & B6: Model Optimization
-B5: Apply 5-fold Cross-Validation on the training set to evaluate score consistency
-B6: Use RandomizedSearchCV to optimize hyperparameters of the top performing HHistGradientBoosting model
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def run_model_optimization(data_path, models_dir, outputs_dir):
    # Load preprocessed dataset
    df = pd.read_csv(data_path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")

    # Separate the features (x) from the target (y)
    y = df['readmitted_binary']
    x = df.drop(columns=['readmitted_binary'])

    # Split into 80% training data and 20% test data
    # stratify=y ensures both sets have the same exact ratio of readmitted patients
    # random_state=42 ensures the split is reproducible everytime
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    processed_data_path = project_root / 'data' / 'processed' / 'preprocessed_diabetic_data.csv'
    models_folder = project_root / 'models'
    outputs_folder = project_root / 'outputs'

    run_model_optimization(processed_data_path, models_folder, outputs_folder)