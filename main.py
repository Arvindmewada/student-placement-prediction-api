
from pathlib import Path
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "placement_model.joblib"

saved = joblib.load(MODEL_PATH)
model = saved["model"]
FEATURES = saved["features"]

app = FastAPI(title="Student Placement Prediction API")

class StudentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cgpa: float = Field(ge=0, le=10)
    aptitude_score: float = Field(ge=0, le=100)
    coding_score: float = Field(ge=0, le=100)
    projects: int = Field(ge=0, le=100)
    internships: int = Field(ge=0, le=50)
    communication_score: float = Field(ge=0, le=100)

@app.get("/")
def home():
    return {"message": "Student Placement Prediction API is running"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}

@app.post("/predict")
def predict(student: StudentInput):
    row = pd.DataFrame(
        [student.model_dump()],
        columns=FEATURES
    )

    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0][1])

    return {
        "model_type": "synthetic_demo",
        "predicted_class": prediction,
        "predicted_label": (
            "Placed" if prediction == 1 else "Not placed"
        ),
        "demo_probability": round(probability, 4),
        "warning": (
            "Demonstration only. This model uses synthetic data "
            "and must not be used for actual placement decisions."
        )
    }
