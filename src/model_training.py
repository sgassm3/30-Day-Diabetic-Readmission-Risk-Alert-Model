"""
Task 1: Hospital 30-day readmission project
Parts B2, B3, and B4: Model Building, Training, and Evaluation
- Loads the preprocessed dataset from B1.
- Splits into training (80%) and testing (20%) sets while preserving class balance.
- Builds and trains three distinct classification algorithms:
    1. Logistic Regression (Baseline)
    2. Random Forest Classifier
    3. Histogram-based Gradient Boosting Classifier
"""
from pathlib import Path

import pandas as pd


def run_model_training_and_evaluation(data_path, models_dir, outputs_dir):
    # Load preprocessed data created in Part B1
    df = pd.read_csv(data_path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")

    # Separate the features (x) from the target (y)
    y = df['readmitted_binary']
    x = df.drop(columns=['readmitted_binary'])


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    processed_data_path = project_root / 'data' / 'processed' / 'preprocessed_data.csv'

    run_model_training_and_evaluation(data_path, models_dir, outputs_dir)

