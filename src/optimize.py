"""
Model Optimization, Clinical Threshold Analysis, and SHAP Explainability
- Splits cleaned data BEFORE fitting scalers/encoders to prevent data leakage
- Tunes HistGradientBoostingClassifier inside an end-to-end scikit-learn Pipeline
- Analyzes Precision-Recall threshold trade-offs to manage nurse alert fatigue
- Computes global and per-patient SHAP feature attributions
- Saves the complete preprocessing + model pipeline and metadata JSON
"""
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import build_feature_pipeline, clean_raw_dataframe


def get_clean_feature_names(preprocessor: Any) -> list[str]:
    """Strips ColumnTransformer prefixes (num__, cat__) for readable clinical charts."""
    raw_names = preprocessor.get_feature_names_out()
    return [name.split('__', 1)[-1] for name in raw_names]


def explain_patient_prediction(
    pipeline: Pipeline, patient_df: pd.DataFrame, top_n: int = 5
) -> list[dict[str, str | float]]:
    """
    Returns a plain-English list of the top SHAP drivers for a single patient row.
    Designed to be called directly by the FastAPI endpoint or Streamlit dashboard.
    """
    preprocessor = pipeline.named_steps['preprocessor']
    classifier = pipeline.named_steps['classifier']

    transformed_row = preprocessor.transform(patient_df)
    feature_names = get_clean_feature_names(preprocessor)

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed_row)

    # Handle binary SHAP output formats across shap versions
    if isinstance(shap_values, list):
        patient_shap = shap_values[1][0]
    elif shap_values.ndim == 3:
        patient_shap = shap_values[0, :, 1]
    else:
        patient_shap = shap_values[0]

    impacts = pd.DataFrame({
        'feature': feature_names,
        'shap_impact': patient_shap,
        'abs_impact': np.abs(patient_shap),
    }).sort_values(by='abs_impact', ascending=False)

    top_drivers = []
    for _, row in impacts.head(top_n).iterrows():
        direction = 'increases risk' if row['shap_impact'] > 0 else 'lowers risk'
        top_drivers.append({
            'feature': row['feature'],
            'impact': round(float(row['shap_impact']), 4),
            'direction': direction,
        })

    return top_drivers


def plot_threshold_tradeoff(
    y_test: pd.Series, y_proba: np.ndarray, outputs_dir: Path
) -> list[dict[str, float]]:
    """Plots Precision-Recall curve and saves threshold trade-off metrics."""
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    plt.figure(figsize=(9, 6))
    plt.plot(recalls, precisions, color='#1f77b4', linewidth=2, label=f'PR Curve (AP = {pr_auc:.4f})')

    # Mark common clinical alert thresholds so staff can compare sensitivity vs alert volume
    threshold_rows = []
    for thresh in [0.40, 0.45, 0.50, 0.55, 0.60]:
        preds_at_t = (y_proba >= thresh).astype(int)
        rec_t = recall_score(y_test, preds_at_t, zero_division=0)
        prec_t = precision_score(y_test, preds_at_t, zero_division=0)
        flag_rate = preds_at_t.mean() * 100
        threshold_rows.append({
            'threshold': thresh,
            'recall': round(float(rec_t), 4),
            'precision': round(float(prec_t), 4),
            'flagged_patients_pct': round(float(flag_rate), 2),
        })
        plt.scatter(rec_t, prec_t, s=60, zorder=5)
        plt.annotate(f't={thresh:.2f}', (rec_t, prec_t), textcoords='offset points', xytext=(6, 6))

    plt.title('Clinical Alert Threshold Trade-Off: Recall vs. Precision', fontsize=13, fontweight='bold')
    plt.xlabel('Recall / Sensitivity (% of Readmissions Caught)', fontsize=11)
    plt.ylabel('Precision (% of Alerts That Readmit)', fontsize=11)
    plt.legend(loc='upper right')
    plt.grid(alpha=0.3)
    plt.tight_layout()

    pr_plot_path = outputs_dir / 'precision_recall_tradeoff.png'
    plt.savefig(pr_plot_path, dpi=300)
    plt.close()
    print(f"Precision-Recall threshold plot saved to {pr_plot_path}")

    return threshold_rows


def generate_global_shap_summary(
    best_pipeline: Pipeline, x_test: pd.DataFrame, outputs_dir: Path
) -> pd.Series:
    """Computes SHAP values on a test sample and saves a summary plot + top 10 list."""
    print("\n--- Computing SHAP Global Feature Attributions ---")
    preprocessor = best_pipeline.named_steps['preprocessor']
    classifier = best_pipeline.named_steps['classifier']

    # Sample up to 1,500 test patients so SHAP runs quickly while staying representative
    x_sample = x_test.sample(n=min(1500, len(x_test)), random_state=42)
    x_transformed = preprocessor.transform(x_sample)
    feature_names = get_clean_feature_names(preprocessor)
    x_transformed_df = pd.DataFrame(x_transformed, columns=feature_names)

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(x_transformed_df)

    if isinstance(shap_values, list):
        shap_vals_positive = shap_values[1]
    elif shap_values.ndim == 3:
        shap_vals_positive = shap_values[:, :, 1]
    else:
        shap_vals_positive = shap_values

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals_positive, x_transformed_df, max_display=10, show=False)
    plt.title('Top 10 Clinical Drivers of 30-Day Readmission (SHAP)', fontsize=12, fontweight='bold')
    plt.tight_layout()

    shap_plot_path = outputs_dir / 'shap_summary.png'
    plt.savefig(shap_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"SHAP summary plot saved to {shap_plot_path}")

    mean_abs_shap = np.abs(shap_vals_positive).mean(axis=0)
    top_10_shap = pd.Series(mean_abs_shap, index=feature_names).sort_values(ascending=False).head(10)
    return top_10_shap


def run_optimization(raw_data_path: Path, models_dir: Path, outputs_dir: Path) -> None:
    # 1. Load and clean raw data (stateless cleanup only)
    raw_df = pd.read_csv(raw_data_path)
    df = clean_raw_dataframe(raw_df)
    print(f"Cleaned dataset ready: {df.shape[0]} rows, {df.shape[1]} columns")

    y = df['readmitted_binary']
    x = df.drop(columns=['readmitted_binary'])

    # 2. Split BEFORE fitting any scaler or encoder
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = build_feature_pipeline(x_train)
    base_classifier = HistGradientBoostingClassifier(class_weight='balanced', random_state=42)

    full_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', base_classifier),
    ])

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n--- 5-Fold Cross-Validation (Leak-Free Pipeline) ---")
    cv_scores = cross_val_score(full_pipeline, x_train, y_train, cv=cv_strategy, scoring='roc_auc', n_jobs=-1)
    print(f"Fold ROC-AUC scores: {[round(float(s), 4) for s in cv_scores]}")
    print(f"Mean CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # 3. Hyperparameter Optimization (note 'classifier__' prefix for Pipeline steps)
    print("\n--- Running RandomizedSearchCV ---")
    random_param_dist = {
        'classifier__learning_rate': [0.03, 0.05, 0.08, 0.1],
        'classifier__max_iter': [100, 150, 200],
        'classifier__max_leaf_nodes': [15, 31, 63],
        'classifier__min_samples_leaf': [20, 50, 100],
        'classifier__l2_regularization': [0.0, 0.5, 1.0, 2.0],
    }

    random_search = RandomizedSearchCV(
        estimator=full_pipeline,
        param_distributions=random_param_dist,
        n_iter=8,
        scoring='roc_auc',
        cv=cv_strategy,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    random_search.fit(x_train, y_train)
    best_rand = random_search.best_params_

    print("\n--- Running GridSearchCV ---")
    grid_param_space = {
        'classifier__learning_rate': [
            max(0.01, round(best_rand['classifier__learning_rate'] - 0.02, 2)),
            best_rand['classifier__learning_rate'],
            round(best_rand['classifier__learning_rate'] + 0.02, 2),
        ],
        'classifier__max_iter': [best_rand['classifier__max_iter']],
        'classifier__max_leaf_nodes': [best_rand['classifier__max_leaf_nodes']],
        'classifier__min_samples_leaf': [best_rand['classifier__min_samples_leaf']],
        'classifier__l2_regularization': [
            best_rand['classifier__l2_regularization'],
            best_rand['classifier__l2_regularization'] + 0.5,
        ],
    }

    grid_search = GridSearchCV(
        estimator=full_pipeline,
        param_grid=grid_param_space,
        scoring='roc_auc',
        cv=cv_strategy,
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(x_train, y_train)
    best_pipeline = grid_search.best_estimator_

    # 4. Evaluate on Held-Out Test Set
    y_pred = best_pipeline.predict(x_test)
    y_proba = best_pipeline.predict_proba(x_test)[:, 1]

    metrics = {
        'accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
        'precision': round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        'recall': round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        'f1_score': round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        'roc_auc': round(float(roc_auc_score(y_test, y_proba)), 4),
    }

    print("\n--- Final Held-Out Test Metrics ---")
    for k, v in metrics.items():
        print(f"\t{k}: {v}")

    # 5. Threshold Trade-Offs & SHAP Explanations
    outputs_dir.mkdir(parents=True, exist_ok=True)
    threshold_table = plot_threshold_tradeoff(y_test, y_proba, outputs_dir)
    top_10_shap = generate_global_shap_summary(best_pipeline, x_test, outputs_dir)

    print("\nTop 10 Features by Mean |SHAP| Impact:")
    for rank, (feat, score) in enumerate(top_10_shap.items(), start=1):
        print(f"\t{rank:>2}. {feat:>35} (Mean |SHAP|: {score:.5f})")

    # Verify single-patient explanation helper works on first test patient
    sample_drivers = explain_patient_prediction(best_pipeline, x_test.iloc[[0]], top_n=5)
    print("\nSample Single-Patient Top 5 Drivers:", sample_drivers)

    # 6. Save Complete Pipeline Artifact & Metadata JSON
    models_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = models_dir / 'readmission_pipeline.joblib'
    joblib.dump(best_pipeline, pipeline_path)
    print(f"\nSaved complete preprocessing + model pipeline to {pipeline_path}")

    metadata = {
        'model_name': 'HistGradientBoostingClassifier_Pipeline',
        'trained_at_utc': datetime.now(timezone.utc).isoformat(),
        'expected_raw_features': x.columns.tolist(),
        'best_params': grid_search.best_params_,
        'cv_roc_auc_mean': round(float(cv_scores.mean()), 4),
        'test_metrics': metrics,
        'default_decision_threshold': 0.50,
        'threshold_tradeoff_analysis': threshold_table,
    }
    metadata_path = models_dir / 'model_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata to {metadata_path}")


if __name__ == '__main__':
    project_root = Path(__file__).resolve().parent.parent
    raw_csv = project_root / 'data' / 'raw' / 'diabetic_data.csv'
    models_folder = project_root / 'models'
    outputs_folder = project_root / 'outputs'

    run_optimization(raw_csv, models_folder, outputs_folder)
