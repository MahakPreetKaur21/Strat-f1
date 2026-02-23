import fastf1
import pandas as pd
import os

CACHE_DIR = "cache"
DATA_DIR = "data"
RAW_FILE = os.path.join(DATA_DIR, "raw_laps.csv")
WEATHER_FILE = os.path.join(DATA_DIR, "weather.csv")

def fetch_data(year: int, gp: str, session_type: str = "R"):
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    fastf1.Cache.enable_cache(CACHE_DIR)

    session = fastf1.get_session(year, gp, session_type)
    session.load()

    # Lap Data
    laps = session.laps
    df_laps = laps[[
        "Driver",
        "LapNumber",
        "LapTime",
        "Compound",
        "TyreLife",
        "TrackStatus"
    ]].copy()

    df_laps = df_laps.dropna(subset=["LapTime", "Compound", "TyreLife"])
    df_laps.to_csv(RAW_FILE, index=False)

    # Weather Data
    weather = session.weather_data
    weather.to_csv(WEATHER_FILE, index=False)

    return {
        "message": "Data & Weather fetched successfully",
        "laps_rows": len(df_laps),
        "weather_rows": len(weather)
    }
