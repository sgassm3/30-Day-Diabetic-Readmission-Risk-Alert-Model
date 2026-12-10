"""
Pydantic request and response schemas for the 30-Day Readmission Risk API.
Enforces clinical range checks and ignores/strips direct HIPAA identifiers.
"""
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class PatientDischargeRequest(BaseModel):
    # Ignore extra EHR fields (such as encounter_id or patient_nbr) so PHI is never processed
    model_config = ConfigDict(extra='ignore')

    race: str = Field(default='Unknown', description='Patient demographic race category')
    gender: str = Field(..., pattern='^(Male|Female)$', description='Biological sex (Male or Female)')
    age: str = Field(..., description='Age bracket, e.g., [70-80)')
    admission_type_id: int = Field(..., ge=1, le=8)
    discharge_disposition_id: int = Field(..., ge=1, le=30)
    admission_source_id: int = Field(..., ge=1, le=26)
    time_in_hospital: int = Field(..., ge=1, le=14, description='Inpatient length of stay in days')
    num_lab_procedures: int = Field(..., ge=0, le=150)
    num_procedures: int = Field(..., ge=0, le=10)
    num_medications: int = Field(..., ge=0, le=100)
    number_outpatient: int = Field(..., ge=0, le=50)
    number_emergency: int = Field(..., ge=0, le=50)
    number_inpatient: int = Field(..., ge=0, le=50)
    diag_1: str = Field(..., description='Primary ICD-9 diagnosis code')
    diag_2: Optional[str] = Field(default='?', description='Secondary ICD-9 diagnosis code')
    diag_3: Optional[str] = Field(default='?', description='Additional ICD-9 diagnosis code')
    number_diagnoses: int = Field(..., ge=1, le=16)
    max_glu_serum: str = Field(default='None')
    A1Cresult: str = Field(default='None')
    metformin: str = Field(default='No')
    repaglinide: str = Field(default='No')
    nateglinide: str = Field(default='No')
    chlorpropamide: str = Field(default='No')
    glimepiride: str = Field(default='No')
    acetohexamide: str = Field(default='No')
    glipizide: str = Field(default='No')
    glyburide: str = Field(default='No')
    tolbutamide: str = Field(default='No')
    pioglitazone: str = Field(default='No')
    rosiglitazone: str = Field(default='No')
    acarbose: str = Field(default='No')
    miglitol: str = Field(default='No')
    troglitazone: str = Field(default='No')
    tolazamide: str = Field(default='No')
    insulin: str = Field(default='No')
    glyburide_metformin: str = Field(default='No', alias='glyburide-metformin')
    glipizide_metformin: str = Field(default='No', alias='glipizide-metformin')
    glimepiride_pioglitazone: str = Field(default='No', alias='glimepiride-pioglitazone')
    metformin_rosiglitazone: str = Field(default='No', alias='metformin-rosiglitazone')
    metformin_pioglitazone: str = Field(default='No', alias='metformin-pioglitazone')
    change: str = Field(default='No', description='Indicates if diabetic medications were changed (Ch or No)')
    diabetesMed: str = Field(default='Yes', description='Indicates if any diabetic medication was prescribed')


class RiskDriver(BaseModel):
    feature: str
    impact: float
    direction: str


class PredictionResponse(BaseModel):
    risk_classification: str
    readmission_probability: float
    decision_threshold: float
    top_risk_drivers: List[RiskDriver]