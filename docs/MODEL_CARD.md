# Model Card: 30-Day Diabetic Hospital Readmission Risk Model

## Model Details
* **Project / Domain:** Clinical AI & ML Engineering — 30-Day Diabetic Readmission Risk Prediction
* **Model Architecture:** `scikit-learn` `Pipeline` / `ColumnTransformer` preprocessing paired with `HistGradientBoostingClassifier` (`HistGradientBoostingClassifier_Pipeline`)
* **Key Hyperparameters (`best_params`):**
  * `l2_regularization`: `2.0`
  * `learning_rate`: `0.08`
  * `max_iter`: `150`
  * `max_leaf_nodes`: `31`
  * `min_samples_leaf`: `100`
* **Explainability:** SHAP (`shap`) feature attributions surfaced per prediction (`top_risk_drivers`) and globally in offline evaluation (`outputs/shap_summary.png`)
* **Serving & UI:** FastAPI REST microservice (`api/main.py`) with Pydantic schema validation and Streamlit clinician dashboard (`app/dashboard.py`)
* **Version & Status:** `v1.0.0` (trained `2026-12-09T06:56:58.738179+00:00`) — Portfolio / Decision-Support Prototype (not cleared as a standalone medical device)

## Intended Use
* **Primary Use Case:** Estimate 30-day readmission risk (`<30` days vs. non-`<30` days) at hospital discharge for patients with diabetes to help care-coordination teams prioritize follow-up outreach, medication reconciliation, and discharge planning.
* **Intended Users:** AI/ML engineering reviewers evaluating end-to-end ML systems, and clinical/care-coordination stakeholders exploring risk drivers in a sandbox or staging environment.
* **Out-of-Scope Uses:**
  * Autonomous clinical decision-making, admission/discharge holds, or treatment changes without licensed clinician oversight.
  * Real-world production deployment on live Protected Health Information (PHI) without formal HIPAA Business Associate Agreements (BAAs), security hardening, institutional governance, and prospective clinical validation.

## Training Data & Preprocessing
* **Source Dataset:** UCI Diabetes 130-US hospitals dataset (`1999–2008` encounter records). After `clean_raw_dataframe`, the dataset contains **101,763 encounters** and **43 columns** (`42` raw features + `readmitted_binary`), with a positive `<30`-day readmission rate of **11.16%** (`~0.1116`).
* **Privacy & High-Missingness Column Removal:** Drops direct/indirect identifiers and high-missingness or single-value columns (`encounter_id`, `patient_nbr`, `weight`, `payer_code`, `medical_specialty`, `examide`, `citoglipton`) prior to feature modeling.
* **Target & Feature Engineering:**
  * Maps `readmitted == '<30'` to binary `1` (`<30` days) and all other values to `0` (`readmitted_binary`).
  * Normalizes `'?'` tokens to `NaN`, imputes missing `race` as `'Unknown'`, filters invalid `gender` (`'Unknown/Invalid'`), and groups granular ICD-9 diagnosis codes (`diag_1`, `diag_2`, `diag_3`) into broad clinical categories (`Circulatory`, `Respiratory`, `Digestive`, `Diabetes`, `Injury`, `Musculoskeletal`, `Genitourinary`, `Neoplasms`, `Other`, `Missing`).
  * Applies median imputation + `StandardScaler` to numeric features and most-frequent imputation + `OneHotEncoder(handle_unknown='ignore')` to categorical features inside a `ColumnTransformer` using explicit DataFrame operations (`Pandas4Warning`-safe).

## Evaluation, Thresholding & Explainability
* **Cross-Validation & Held-Out Test Metrics (`HistGradientBoostingClassifier_Pipeline`):**
  * **CV ROC-AUC Mean:** `0.6682`
  * **Test ROC-AUC:** `0.6871`
  * **Test Accuracy:** `0.6570`
  * **Test Precision:** `0.1849`
  * **Test Recall:** `0.6085`
  * **Test F1 Score:** `0.2836`
  * **Default Decision Threshold:** `0.50`
* **Threshold Trade-Off Analysis:**

| Threshold | Recall | Precision | Flagged Patients (%) |
| :--- | :--- | :--- | :--- |
| `0.40` | `0.8428` | `0.1448` | `64.95%` |
| `0.45` | `0.7406` | `0.1618` | `51.07%` |
| `0.50` | `0.6085` | `0.1849` | `36.72%` |
| `0.55` | `0.4606` | `0.2100` | `24.47%` |
| `0.60` | `0.3399` | `0.2394` | `15.85%` |

* **Explainability:** Returns top per-patient SHAP feature impacts (`feature`, `impact`, `direction`) from `/predict` and in the Streamlit dashboard; global summary and evaluation plots are saved under `outputs/` (including `outputs/shap_summary.png` and `outputs/precision_recall_tradeoff.png`). In offline optimization analysis, utilization and discharge features such as `number_inpatient`, `discharge_disposition_id`, `number_emergency`, `time_in_hospital`, and `number_diagnoses` ranked among the top influential drivers.

## Ethical Considerations, Limitations & Risks
* **Class Imbalance & Precision Trade-Off:** Because `<30`-day readmissions represent ~`11.16%` of encounters, lower thresholds (`0.40–0.45`) raise recall (`0.74–0.84`) at the expense of lower precision (`0.14–0.16`) and flagging `51–65%` of discharges, whereas higher thresholds (`0.55–0.60`) reduce alert volume (`15.9–24.5%`) while missing more readmissions.
* **Historical & Demographic Bias:** Retrospective encounter data from `1999–2008` reflects historical care patterns, coding practices, and potential disparities across race, age, payer, and hospital settings.
* **Encounter vs. Patient Level:** Because encounters are evaluated rather than longitudinal patient episodes unless grouped, repeated visits for the same individual can introduce correlation if splits are not grouped by patient.
* **Data & Concept Drift:** Clinical coding, diabetes therapies, and hospital readmission workflows evolve over time; periodic retraining, calibration monitoring, and clinical governance are required before any real-world deployment.