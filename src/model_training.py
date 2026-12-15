"""
Task 2: Hospital 30-day readmission project
Parts B2, B3, and B4: Model Building, Training, and Evaluation
- Loads the preprocessed dataset from B1.
- Splits into training (80%) and testing (20%) sets while preserving class balance.
- Builds and trains three distinct classification algorithms:
    1. Logistic Regression (Baseline)
    2. Random Forest Classifier
    3. Histogram-based Gradient Boosting Classifier
"""
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, accuracy_score, recall_score, roc_auc_score, f1_score, \
    ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split


def run_model_training_and_evaluation(data_path: Path, models_dir: Path, outputs_dir: Path) -> None:
    # Load preprocessed data created in Part B1
    df = pd.read_csv(data_path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")

    # Separate the features (x) from the target (y)
    y = df['readmitted_binary']
    x = df.drop(columns=['readmitted_binary'])

    # Split into 80% training data and 20% test data
    # stratify=y ensures both sets have the same exact ratio of readmitted patients
    # random_state=42 ensures the split is reproducible everytime
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)

    print(f"Training set: {x_train.shape[0]} rows")
    print(f"Testing set: {x_test.shape[0]} rows")

    # Part B2 Build the AI/ML algorithms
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
        'Histogram-based Gradient Boosting Classifier': HistGradientBoostingClassifier(
            class_weight='balanced',
            random_state=42,
        )
    }

    # Make sure output directories exist
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Part B3 and B4 Train each model and evaluate performance
    results_records = []

    print("\n--- Training and Evaluating Models ---")

    for model_name, model in models.items():
        print(f"\nTraining model: {model_name}")

        # Part B3 Train the model on the 80% training data
        model.fit(x_train, y_train)

        # Part B4 Generate predictions on the 20% test data
        y_pred = model.predict(x_test)

        # Get probability scores for calculating ROC-AUC
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(x_test)[:, 1]
        else:
            y_proba = y_pred

        # Evaluation metrics calculation
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc = roc_auc_score(y_test, y_proba)

        print(f"Accuracy: {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC AUC: {roc:.4f}")

        # Save metrics to our records list
        results_records.append({
            'Model': model_name,
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1 Score': round(f1, 4),
            'ROC AUC': round(roc, 4)
        })

        # Save trained model
        clean_file_name = model_name.lower().replace(' ','_').replace('(', '').replace(')', '')
        model_save_path = models_dir / f"{clean_file_name}.joblib"
        joblib.dump(model, model_save_path)
        print(f"Saved trained model to {model_save_path}")

        # Generate and save s confusion matrix plot for the model
        ConfusionMatrixDisplay.from_estimator(
            model,
            x_test,
            y_test,
            display_labels=['No (<30)', 'Yes (<30)'],
            cmap='Blues',
        )
        plt.title(f'Confusion Matrix for {model_name}')
        cm_path = outputs_dir / f"confusion_matrix_{clean_file_name}.png"
        plt.tight_layout()
        plt.savefig(cm_path)
        plt.close()

    # Save a comparison summary table for reporting
    results_df = pd.DataFrame(results_records)
    summary_path = outputs_dir / "evaluation_metrics.txt"

    with open(summary_path, 'w') as f:
        f.write("Hospital 30-Day Readmission Project - Evaluation Summary\n")
        f.write("=" * 80 + "\n\n")
        f.write(results_df.to_string(index=False))
        f.write("\n\n" + "=" * 80 + "\n")

    print(f"\nAll models trained and evaluated")
    print(f"Evaluation report saved to {summary_path}")
    print(f"Confusion matrix saved to {outputs_dir}")



if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    processed_data_path = project_root / 'data' / 'processed' / 'preprocessed_diabetic_data.csv'
    models_folder = project_root / 'models'
    outputs_folder = project_root / 'outputs'

    run_model_training_and_evaluation(processed_data_path, models_folder, outputs_folder)