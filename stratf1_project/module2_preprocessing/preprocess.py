import pandas as pd
import os

RAW_FILE = "data/raw_laps.csv"
WEATHER_FILE = "data/weather.csv"
PROCESSED_FILE = "data/processed_laps.csv"

def preprocess_data():
    if not os.path.exists(RAW_FILE):
        return {"error": "Run data collection first"}

    df = pd.read_csv(RAW_FILE)

    # Convert LapTime to seconds
    df["LapTime"] = pd.to_timedelta(df["LapTime"])
    df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()

    # Remove abnormal laps (Safety Car, etc.)
    df = df[df["TrackStatus"].astype(str) == "1"]

    # Clean Compound column
    df["Compound"] = df["Compound"].astype(str).str.upper()
    df = df[df["Compound"].isin(["SOFT", "MEDIUM", "HARD"])]

    # Feature Engineering
    df["TireAge"] = df["TyreLife"].astype(int)

    # Real Weather Integration
    if os.path.exists(WEATHER_FILE):
        weather_df = pd.read_csv(WEATHER_FILE)
        df["TrackTemp"] = weather_df["TrackTemp"].mean()
        df["AirTemp"] = weather_df["AirTemp"].mean()
    else:
        df["TrackTemp"] = 35
        df["AirTemp"] = 25

    final_df = df[[
        "LapNumber",
        "TireAge",
        "TrackTemp",
        "AirTemp",
        "Compound",
        "LapTimeSeconds"
    ]]

    os.makedirs("data", exist_ok=True)
    final_df.to_csv(PROCESSED_FILE, index=False)

    return {
        "message": "Preprocessing completed successfully",
        "rows": len(final_df)
    }
