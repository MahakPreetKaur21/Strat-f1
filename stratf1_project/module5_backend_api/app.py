from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
import os

from module1_data_collection.data_fetcher import fetch_data
from module2_preprocessing.preprocess import preprocess_data
from module3_eda.eda_analysis import run_eda
from module4_ml_model.train_model import train_model
from module6_strategy_logic.strategy import recommend_pit_stop

app = FastAPI(
    title="Strat-F1 API",
    description="AI-Based Tyre Degradation & Pit Stop Strategy Prediction System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Request Schemas ──────────────────────────────────────────────────────────

class FetchRequest(BaseModel):
    year: int
    gp: str
    session_type: str = "R"

class PredictRequest(BaseModel):
    LapNumber: int
    TireAge: int
    TrackTemp: float
    AirTemp: float
    Compound: str  # "SOFT", "MEDIUM", "HARD"

class StrategyRequest(BaseModel):
    # User sirf ye 4 cheezein dega — baaki auto load hoga!
    current_lap: int
    current_compound: str   # "SOFT", "MEDIUM", "HARD"
    tyre_age: int
    total_laps: int


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {"message": "Strat-F1 API is running!"}


@app.post("/fetch", tags=["Data Collection"])
def fetch(req: FetchRequest):
    """Fetch raw lap + weather data from FastF1."""
    return fetch_data(req.year, req.gp, req.session_type)


@app.post("/preprocess", tags=["Preprocessing"])
def preprocess():
    """Clean and preprocess raw lap data."""
    return preprocess_data()


@app.post("/eda", tags=["EDA"])
def eda():
    """Run EDA and generate all 6 graphs."""
    return run_eda()


@app.post("/train", tags=["ML Model"])
def train():
    """Train Random Forest model on processed data."""
    return train_model()


@app.post("/predict", tags=["Prediction"])
def predict(req: PredictRequest):
    """Predict lap time for given tyre & track conditions."""

    model_path = "model/model.pkl"
    columns_path = "model/columns.pkl"

    if not os.path.exists(model_path):
        return {"error": "Model not trained yet. Run /train first."}

    model = joblib.load(model_path)
    columns = joblib.load(columns_path)

    input_data = {
        "LapNumber": [req.LapNumber],
        "TireAge": [req.TireAge],
        "TrackTemp": [req.TrackTemp],
        "AirTemp": [req.AirTemp],
        "Compound_SOFT": [1 if req.Compound == "SOFT" else 0],
        "Compound_MEDIUM": [1 if req.Compound == "MEDIUM" else 0],
        "Compound_HARD": [1 if req.Compound == "HARD" else 0],
    }

    input_df = pd.DataFrame(input_data)

    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[columns]

    prediction = model.predict(input_df)[0]

    return {
        "predicted_lap_time_seconds": round(float(prediction), 3),
        "compound": req.Compound,
        "tyre_age": req.TireAge,
        "lap_number": req.LapNumber
    }


@app.post("/strategy", tags=["Strategy"])
def strategy(req: StrategyRequest):
    """Recommend optimal pit stop window and next tyre compound.
    Track temp & air temp auto-loaded from real race weather data!"""
    return recommend_pit_stop(
        current_lap=req.current_lap,
        current_compound=req.current_compound,
        tyre_age=req.tyre_age,
        total_laps=req.total_laps
    )