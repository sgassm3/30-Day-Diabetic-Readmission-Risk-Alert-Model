"""
Task 2: Hospital 30-day readmission project
Parts B5 & B6: Model Optimization
-B5: Apply 5-fold Cross-Validation on the training set to evaluate score consistency
-B6: Use RandomizedSearchCV and GridSearchCV to optimize hyperparameters of the top performing HistGradientBoosting model
- Calculates, displays, and plots the Top 10 most influential features
- Evaluate the final optimized model on the held-out test split
- Compare default vs. optimized model performance
- Save the nest model artifact
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import  HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV, GridSearchCV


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

    # Part B5 start Cross Validation
    print("\n--- Apply Cross-Validation ---")

    # StratifiedKFold ensures the ~11% readmission ratio is identical in all 5 folds
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Baseline HistGradientBoosting model for cross-validation comparison
    base_model = HistGradientBoostingClassifier(
        class_weight='balanced',
        random_state=42
    )

    # Evaluate consistency using ROC-AUC scoring across all 5 folds
    cv_scores = cross_val_score(
        base_model,
        x_train,
        y_train,
        cv=cv_strategy,
        scoring='roc_auc',
        n_jobs=-1
    )

    print(f"Cross-Validation ROC-AUC scores for each fold: {[round(s, 4) for s in cv_scores]}")
    print(f"Mean CV ROC-AUC score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Part B6 start Hyperparameter tuning
    print("\n--- Hyperparameter Optimization ---")

    # First do RandomizedSearchCV
    print("\n Running RandomizedSearchCV across a wide hyperparameter space")
    random_param_distribution = {
        'learning_rate': [0.03, 0.05, 0.08, 0.1],
        'max_iter': [100, 150, 200],
        'max_leaf_nodes': [15, 31, 63],
        'min_samples_leaf': [20, 50, 100],
        'l2_regularization': [0.0, 0.5, 1.0, 2.0]
    }

    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=random_param_distribution,
        n_iter=8,
        scoring='roc_auc',
        cv=cv_strategy,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    random_search.fit(x_train, y_train)
    best_random_params = random_search.best_params_
    print(f"RandomizedSearchCV Best ROC-AUC Score: {random_search.best_score_:.4f}")
    print(f"RandomizedSearchCV Best Setting: {best_random_params}")

    # Now implementing GridSearchCV
    print(f"\n Running GridSearchCV to fine-tune the best settings")

    # Build a targeted grid centered closely around what RandomizedSearchCV found
    grid_param_space = {
        'learning_rate': [
            max(0.01, round(best_random_params['learning_rate'] - 0.02, 2)),
            best_random_params['learning_rate'],
            round(best_random_params['learning_rate'] + 0.02, 2),
        ],
        'max_iter': [best_random_params['max_iter']],
        'max_leaf_nodes': [best_random_params['max_leaf_nodes']],
        'min_samples_leaf': [best_random_params['min_samples_leaf']],
        'l2_regularization': [best_random_params['l2_regularization'], best_random_params['l2_regularization'] + 0.5]
    }

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=grid_param_space,
        scoring='roc_auc',
        cv=cv_strategy,
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(x_train, y_train)

    print(f"GridSearchCV Best ROC-AUC Score: {grid_search.best_score_:.4f}")
    print("Final Optimal Hyperparameters:")
    for param_name, param_value in grid_search.best_params_.items():
        print(f"\t{param_name}: {param_value}")

    # Evaluate the Final Optimized Model on the Held-Out Test Set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(x_test)
    y_proba = best_model.predict_proba(x_test)[:, 1]

    opt_acc = accuracy_score(y_test, y_pred)
    opt_prec = precision_score(y_test, y_pred, zero_division=0)
    opt_rec = recall_score(y_test, y_pred, zero_division=0)
    opt_f1 = f1_score(y_test, y_pred, zero_division=0)
    opt_roc = roc_auc_score(y_test, y_proba)

    print("\n--- Final Optimized Model Evaluation ---")
    print(f"\tAccuracy: {opt_acc:.4f}")
    print(f"\tPrecision: {opt_prec:.4f}")
    print(f"\tRecall: {opt_rec:.4f}")
    print(f"\tF1 Score: {opt_f1:.4f}")
    print(f"\tROC-AUC: {opt_roc:.4f}")

    # Top 10 Most Influential Features
    print("\n--- Calculating Top 10 Most Influential Features ---")
    perm_importance = permutation_importance(
        best_model,
        x_test,
        y_test,
        scoring='roc_auc',
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    feature_importances = pd.Series(perm_importance.importances_mean, index=x.columns)
    top_10_features = feature_importances.sort_values(ascending=False).head(10)
    print("\nTop 10 Features Contributing to 30-Day Readmission Predictions:")
    for rank, (feat, score) in enumerate(top_10_features.items(), start=1):
        print(f"\t{rank:>2}. {feat:>35} (Score Impact: {score:+.5f})")

    # Plot and save Top 10 Features bar chart
    outputs_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    top_10_features.sort_values(ascending=True).plot(kind='barh', color="#1f77b4")
    plt.title('Top 10 Most Influential Features by ROC-AUC')
    plt.xlabel('Mean Drop in Test ROC-AUC')
    plt.ylabel('Feature')
    plt.tight_layout()
    top10_plot_path = outputs_dir / 'top_10_feature_importance.png'
    plt.savefig(top10_plot_path)
    plt.close()
    print(f"\nTop 10 Feature Importances saved to {top10_plot_path}")

    # Save the Best Optimized Model Artifact
    models_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = models_dir / 'best_optimized_model.joblib'
    joblib.dump(best_model, best_model_path)
    print(f"\nOptimized model artifact saved to {best_model_path}")

    # Export Optimization Summary Text File
    optimization_summary_file = outputs_dir / 'optimization_results.txt'
    with open(optimization_summary_file, 'w') as f:
        f.write("Hospital 30-Day Readmission Project - Optimization Report\n")
        f.write("=" * 80 + "\n\n")
        f.write("Part B5: 5-Fold Cross-Validation\n")
        f.write(f"Fold ROC-AUC Scores: {[round(float(s), 4) for s in cv_scores]}\n")
        f.write(f"Mean CV ROC-AUC Scores: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})\n\n")
        f.write("Part B6: Hyperparameter Tuning\n")
        f.write(f"RandomizedSearchCV Best CV ROC-AUC Score: {random_search.best_score_:.4f}\n")
        f.write(f"RandomizedSearchCV Best Params: {random_search.best_params_}\n")
        f.write(f"GridSearchCV Final Best CV ROC-AUC Score: {grid_search.best_score_:.4f}\n")
        f.write(f"Final Optimal hyperparameters: {grid_search.best_params_}\n\n")
        f.write(f"Final Held-Out Test Metrics:\n")
        f.write(f"\tAccuracy: {opt_acc:.4f}\n")
        f.write(f"\tPrecision: {opt_prec:.4f}\n")
        f.write(f"\tRecall: {opt_rec:.4f}\n")
        f.write(f"\tF1 Score: {opt_f1:.4f}\n")
        f.write(f"\tROC-AUC: {opt_roc:.4f}\n\n")
        f.write("Top 10 Most Influential Features\n")
        f.write("-" * 80 + "\n")
        for rank, (feat, score) in enumerate(top_10_features.items(), start=1):
            f.write(f"\t {rank:>2}. {feat:>35} (Score Impact: {score:+.5f})\n")
        f.write("-" * 80 + "\n")

    print(f"Optimization report saved to {optimization_summary_file}")

    # For fun Multi-Model ROC Curves Comparison Plot
    plt.figure(figsize=(9, 7))

    # Load previously trained models to compare on the same test set
    baseline_lr = joblib.load(models_dir / 'logistic_regression_baseline.joblib')
    rf_model = joblib.load(models_dir / 'random_forest_classifier.joblib')

    models_to_plot = {
        'Logistic Regression (Baseline)': (baseline_lr, '#d62728'),
        'Random Forest ': (rf_model, '#2ca02c'),
        'HistGradientBoosting (Optimized)': (best_model, '#1f77b4')
    }

    for name, (mdl, color) in models_to_plot.items():
        probs = mdl.predict_proba(x_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {score:.4f})", color=color, linewidth=2)

    # Plot diagonal 50/50 baseline
    plt.plot([0, 1], [0, 1], 'k--', label='Chance / Random Guess (AUC = 0.5)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Recall / Sensitivity)', fontsize=12)
    plt.title('ROC Curve Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    roc_plot_path = outputs_dir / 'roc_curves_comparison.png'
    plt.savefig(roc_plot_path, dpi=300)
    plt.close()
    print(f"\nROC Curves Comparison saved to {roc_plot_path}")




if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    processed_data_path = project_root / 'data' / 'processed' / 'preprocessed_diabetic_data.csv'
    models_folder = project_root / 'models'
    outputs_folder = project_root / 'outputs'

    run_model_optimization(processed_data_path, models_folder, outputs_folder)