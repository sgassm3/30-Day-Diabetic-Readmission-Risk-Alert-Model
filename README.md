# 30-Day Diabetic Readmission Risk Prediction

End-to-end clinical machine learning system for predicting **30-day hospital readmission risk** in diabetic encounters, built with a leak-safe `scikit-learn` pipeline, SHAP risk explanations, a validated **FastAPI** inference service, a **Streamlit** clinician dashboard, automated **`pytest`** testing, and **GitHub Actions** CI.

> **Disclaimer:** Built for portfolio and educational demonstration using historical encounter data. Not intended for standalone clinical diagnosis or unverified medical decision-making.

---

## Key Features & Engineering Highlights

- **Leak-Safe Preprocessing (`src/preprocessing.py`):** Drops identifier, high-missingness, and single-value columns (`encounter_id`, `patient_nbr`, `weight`, `payer_code`, `medical_specialty`, `examide`, `citoglipton`), maps ICD-9 codes into clinical categories, handles missing/invalid values without `inplace=True` (`Pandas4Warning`-safe), and encapsulates numeric imputation/scaling and categorical one-hot encoding inside a `ColumnTransformer`.
- **Threshold Tuning & SHAP Explainability (`src/optimize.py`):** Supports configurable decision thresholds for balancing readmission recall against alert fatigue and surfaces per-patient SHAP feature attributions (`top_risk_drivers`).
- **Validated REST API (`api/main.py`):** Exposes `/health` and `/predict` with Pydantic schema validation, returning readmission probability, risk classification, active threshold, and ranked SHAP drivers.
- **Interactive Clinician Dashboard (`app/dashboard.py`):** Lets users switch patient profiles, tune the alert decision threshold, review care-coordination actions, and inspect SHAP drivers.
- **Automated Verification & CI (`tests/`, `pyproject.toml`, `.github/workflows/ci.yml`):** Covers unit and API integration tests via `pytest`, root path resolution via `pyproject.toml`, dependency installation from `requirements.txt`, and automated checks in GitHub Actions.

---

## Project Structure

```text
├── api/
│   └── main.py                 # FastAPI service (/health, /predict) & Pydantic schemas
├── app/
│   └── dashboard.py            # Streamlit clinician dashboard & SHAP driver view
├── docs/
│   ├── MODEL_CARD.md           # Model card, intended use, evaluation & limitations
│   └── images/                 # Screenshots for README documentation
├── models/                     # Saved pipeline & model artifacts
├── outputs/                    # Generated evaluation & SHAP visualizations
├── src/
│   ├── preprocessing.py        # ICD-9 grouping, column filtering & ColumnTransformer
│   └── optimize.py             # Training, threshold evaluation & SHAP helpers
├── tests/
│   ├── test_preprocessing.py   # Preprocessing, ICD-9 & pipeline/SHAP tests
│   └── test_api.py             # FastAPI endpoint, schema & validation tests
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions workflow
├── pyproject.toml              # Pytest & project configuration
└── requirements.txt            # Project dependencies
```

---

## Quickstart

### 1. Activate Environment & Install Dependencies
```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run Automated Tests
```powershell
pytest -v
```

### 3. Start the FastAPI Service
```powershell
uvicorn api.main:app --reload
```
* **Swagger UI:** `http://127.0.0.1:8000/docs`
* **Health Check:** `http://127.0.0.1:8000/health`

### 4. Launch the Streamlit Dashboard
```powershell
streamlit run app/dashboard.py
```
* **Dashboard UI:** `http://localhost:8501`

---

## Walkthrough & Visuals

### Automated Test Suite (`pytest`)
Verifies ICD-9 clinical grouping, identifier/high-missingness column removal, gender filtering, `ColumnTransformer` + SHAP execution, `/health`, `/predict`, and invalid-input rejection.

![Pytest Results](docs/pytest_results.png)

### FastAPI Inference & SHAP Drivers (`/docs`)
Demonstrates `POST /predict` returning `readmission_probability`, `risk_classification`, `decision_threshold`, and ranked SHAP `top_risk_drivers`.

![FastAPI Predict Endpoint](docs/FastAPI_predict.png)

### Streamlit Clinician Dashboard
Shows risk status, threshold controls, care-coordination steps, and top contributing SHAP features.

![Streamlit Dashboard High Risk Patient Example](docs/Patient_A_High_Risk.png)
![Streamlit Dashboard Standard Risk Patient Example](docs/Patient_B_Standard_Risk.png)

---

## Documentation
* **[Model Card (`docs/MODEL_CARD.md`)](docs/MODEL_CARD.md):** Model architecture, data preprocessing, evaluation metrics, intended use, and clinical/ethical limitations.