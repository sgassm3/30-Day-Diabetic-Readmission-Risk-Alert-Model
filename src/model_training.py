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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def run_model_training_and_evaluation(data_path, models_dir, outputs_dir):
    # Load preprocessed data created in Part B1
    df = pd.read_csv(data_path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")

    # Separate the features (x) from the target (y)
    y = df['readmitted_binary']
    x = df.drop(columns=['readmitted_binary'])

    # Build the AI/ML algorithms
    # class_weights='balanced' so the models pay equal attention to the rare readmissions
    # max_deph=10 to train quickly on processor without eating ram
    models = {
        'Logistic Regression (Baseline)': LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        ),
        'Random Forest Classifier': RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ),
        'Histogram-based Gradient Boosting Classifier': GradientBoostingClassifier(
            class_weight='balanced',
            random_state=42,
        )
    }

    # Make sure output directories exist
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    processed_data_path = project_root / 'data' / 'processed' / 'preprocessed_data.csv'

    run_model_training_and_evaluation(data_path, models_dir, outputs_dir)

