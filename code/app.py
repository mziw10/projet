"""
app.py — API FastAPI pour la Prédiction de Revenu
Module Python pour Data Science 2
Dataset : Adult Income (UCI)
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional, List
import pandas as pd
import joblib
import os
import io

# -------------------------------------------------------
# Configuration de l'application
# -------------------------------------------------------

app = FastAPI(
    title="API Adult Income — Prédiction de Revenu",
    description=(
        "API REST pour prédire si le revenu annuel d'un individu "
        "dépasse 50 000 $/an, basée sur le dataset UCI Adult Income."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS — permettre les requêtes depuis le frontend React
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite React dev
        "http://localhost:3000",   # Create React App
        "http://localhost:80",     # Docker frontend
        "http://localhost",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# -------------------------------------------------------
# Chargement du modèle
# -------------------------------------------------------

MODEL_PATH = os.getenv("MODEL_PATH", "data/best_model_pipeline.pkl")
model = None

try:
    model = joblib.load(MODEL_PATH)
    print(f"✅ Modèle chargé depuis : {MODEL_PATH}")
except FileNotFoundError:
    print(f"⚠️  Modèle non trouvé : {MODEL_PATH}")
    print("   Exécutez d'abord : python code/modeling.py")


# -------------------------------------------------------
# Schémas Pydantic
# -------------------------------------------------------

class IndividualData(BaseModel):
    """Données d'un individu pour la prédiction."""

    age:            int   = Field(..., ge=17,  le=100,
                                   description="Âge (17–100 ans)")
    workclass:      str   = Field("Private",
                                   description="Secteur d'activité")
    education_num:  int   = Field(..., ge=1,   le=16,
                                   description="Niveau d'études (1–16)")
    marital_status: str   = Field("Never-married",
                                   description="Situation matrimoniale")
    occupation:     str   = Field("Other-service",
                                   description="Profession")
    relationship:   str   = Field("Not-in-family",
                                   description="Rôle familial")
    race:           str   = Field("White",    description="Origine")
    sex:            str   = Field("Male",     description="Sexe (Male/Female)")
    capital_gain:   float = Field(0.0,        ge=0, description="Gains en capital ($)")
    capital_loss:   float = Field(0.0,        ge=0, description="Pertes en capital ($)")
    hours_per_week: int   = Field(..., ge=1,  le=99,
                                   description="Heures travaillées par semaine")
    native_country: str   = Field("United-States", description="Pays d'origine")

    @validator("sex")
    def validate_sex(cls, v):
        if v not in ["Male", "Female"]:
            raise ValueError("sex doit être 'Male' ou 'Female'")
        return v

    class Config:
        schema_extra = {
            "example": {
                "age": 39,
                "workclass": "State-gov",
                "education_num": 13,
                "marital_status": "Never-married",
                "occupation": "Adm-clerical",
                "relationship": "Not-in-family",
                "race": "White",
                "sex": "Male",
                "capital_gain": 2174,
                "capital_loss": 0,
                "hours_per_week": 40,
                "native_country": "United-States"
            }
        }


class PredictionResult(BaseModel):
    """Résultat de prédiction pour un individu."""
    prediction:  int
    label:       str
    probability: float
    confidence:  str


class BatchResult(BaseModel):
    """Résultat de prédiction batch."""
    total:      int
    above_50k:  int
    below_50k:  int
    rate_above: str
    predictions: List[dict]


# -------------------------------------------------------
# Helper : conversion vers DataFrame modèle
# -------------------------------------------------------

def individual_to_df(data: IndividualData) -> pd.DataFrame:
    """Convertit les données Pydantic en DataFrame attendu par le pipeline."""
    return pd.DataFrame([{
        "age":            data.age,
        "workclass":      data.workclass,
        "education-num":  data.education_num,
        "marital-status": data.marital_status,
        "occupation":     data.occupation,
        "relationship":   data.relationship,
        "race":           data.race,
        "sex":            data.sex,
        "capital-gain":   data.capital_gain,
        "capital-loss":   data.capital_loss,
        "hours-per-week": data.hours_per_week,
        "native-country": data.native_country
    }])


# -------------------------------------------------------
# Endpoints
# -------------------------------------------------------

@app.get("/", tags=["Info"])
def root():
    """Page d'accueil de l'API."""
    return {
        "api":      "Adult Income Prediction API",
        "version":  "2.0.0",
        "docs":     "/docs",
        "health":   "/health",
        "predict":  "POST /predict",
        "batch":    "POST /predict_batch",
        "features": "GET /features"
    }


@app.get("/health", tags=["Info"])
def health_check():
    """Vérification de l'état de l'API et du modèle."""
    return {
        "status":       "ok" if model else "degraded",
        "model_loaded": model is not None,
        "model_path":   MODEL_PATH,
        "model_type":   type(model).__name__ if model else None
    }


@app.get("/features", tags=["Info"])
def get_features():
    """Retourne la liste et la description de toutes les features attendues."""
    return {
        "features": [
            {"name": "age",            "type": "int",    "range": "17–100",
             "description": "Âge de l'individu"},
            {"name": "workclass",      "type": "string",
             "values": ["Private", "Self-emp-not-inc", "Self-emp-inc",
                        "Federal-gov", "Local-gov", "State-gov"],
             "description": "Secteur d'activité"},
            {"name": "education_num",  "type": "int",    "range": "1–16",
             "description": "Niveau d'études (1=Preschool, 16=Doctorate)"},
            {"name": "marital_status", "type": "string",
             "values": ["Married-civ-spouse", "Never-married", "Divorced",
                        "Separated", "Widowed"],
             "description": "Situation matrimoniale"},
            {"name": "occupation",     "type": "string",
             "description": "Catégorie professionnelle"},
            {"name": "relationship",   "type": "string",
             "values": ["Husband", "Wife", "Not-in-family",
                        "Own-child", "Unmarried", "Other-relative"]},
            {"name": "race",           "type": "string",
             "values": ["White", "Black", "Asian-Pac-Islander",
                        "Amer-Indian-Eskimo", "Other"]},
            {"name": "sex",            "type": "string",   "values": ["Male", "Female"]},
            {"name": "capital_gain",   "type": "float",   "range": "0+",
             "description": "Gains en capital ($)"},
            {"name": "capital_loss",   "type": "float",   "range": "0+",
             "description": "Pertes en capital ($)"},
            {"name": "hours_per_week", "type": "int",     "range": "1–99",
             "description": "Heures travaillées par semaine"},
            {"name": "native_country", "type": "string",
             "description": "Pays d'origine"}
        ],
        "target": {
            "name": "income",
            "values": {0: "<=50K", 1: ">50K"},
            "description": "Revenu annuel > 50 000 $/an"
        }
    }


@app.post("/predict", response_model=PredictionResult, tags=["Prédiction"])
def predict_income(data: IndividualData):
    """
    Prédit si le revenu d'un individu dépasse 50K$/an.

    Retourne la prédiction, le label et la probabilité.
    """
    if not model:
        raise HTTPException(
            status_code=503,
            detail="Modèle non disponible. Exécutez code/modeling.py d'abord."
        )

    try:
        input_df    = individual_to_df(data)
        prediction  = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        return PredictionResult(
            prediction  = prediction,
            label       = ">50K" if prediction == 1 else "<=50K",
            probability = round(probability, 4),
            confidence  = f"{probability * 100:.1f}%"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")


@app.post("/predict_batch", response_model=BatchResult, tags=["Prédiction"])
async def predict_batch(file: UploadFile = File(...)):
    """
    Prédiction sur un fichier CSV contenant plusieurs individus.

    Le CSV doit contenir les colonnes : age, workclass, education-num,
    marital-status, occupation, relationship, race, sex,
    capital-gain, capital-loss, hours-per-week, native-country
    """
    if not model:
        raise HTTPException(status_code=503, detail="Modèle non disponible.")

    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Fichier CSV requis.")

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de lecture CSV : {e}")

    required_cols = [
        "age", "workclass", "education-num", "marital-status",
        "occupation", "relationship", "race", "sex",
        "capital-gain", "capital-loss", "hours-per-week", "native-country"
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Colonnes manquantes dans le CSV : {missing}"
        )

    try:
        df["prediction"]  = model.predict(df[required_cols])
        df["probability"] = model.predict_proba(df[required_cols])[:, 1].round(4)
        df["label"]       = df["prediction"].map({1: ">50K", 0: "<=50K"})
        df["confidence"]  = (df["probability"] * 100).round(1).astype(str) + "%"
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")

    n_above = int((df["prediction"] == 1).sum())
    n_total = len(df)

    return BatchResult(
        total       = n_total,
        above_50k   = n_above,
        below_50k   = n_total - n_above,
        rate_above  = f"{n_above / n_total * 100:.1f}%",
        predictions = df[["prediction", "label",
                           "probability", "confidence"]].to_dict(orient="records")
    )


# -------------------------------------------------------
# Lancement direct
# -------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
