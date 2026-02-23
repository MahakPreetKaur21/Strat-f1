import pandas as pd
import joblib
import os

MODEL_PATH = "model/model.pkl"
COLUMNS_PATH = "model/columns.pkl"
WEATHER_FILE = "data/weather.csv"

COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]


def get_weather_from_data():
    """Auto load real track & air temp from fetched weather data."""
    if os.path.exists(WEATHER_FILE):
        weather_df = pd.read_csv(WEATHER_FILE)
        track_temp = round(float(weather_df["TrackTemp"].mean()), 2)
        air_temp = round(float(weather_df["AirTemp"].mean()), 2)
        print(f"   Weather loaded   : TrackTemp={track_temp}°C, AirTemp={air_temp}°C")
        return track_temp, air_temp
    else:
        print("   Weather file not found — using defaults (35°C / 25°C)")
        return 35.0, 25.0


def build_input(lap_number, tyre_age, track_temp, air_temp, compound):
    """Build a single input row for prediction."""
    return {
        "LapNumber": lap_number,
        "TireAge": tyre_age,
        "TrackTemp": track_temp,
        "AirTemp": air_temp,
        "Compound_SOFT": 1 if compound == "SOFT" else 0,
        "Compound_MEDIUM": 1 if compound == "MEDIUM" else 0,
        "Compound_HARD": 1 if compound == "HARD" else 0,
    }


def predict_lap_time(model, columns, lap_number, tyre_age, track_temp, air_temp, compound):
    """Predict lap time for given inputs."""
    input_data = build_input(lap_number, tyre_age, track_temp, air_temp, compound)
    input_df = pd.DataFrame([input_data])

    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[columns]

    return round(float(model.predict(input_df)[0]), 3)


def recommend_pit_stop(
    current_lap: int,
    current_compound: str,
    tyre_age: int,
    total_laps: int,
    degradation_threshold: float = 1.0
):
    """
    Core strategy logic:
    - Auto loads real track & air temp from weather.csv
    - Simulates remaining laps on current compound
    - Detects when degradation crosses threshold
    - Recommends best compound for next stint
    User only needs: current_lap, current_compound, tyre_age, total_laps
    """

    if not os.path.exists(MODEL_PATH):
        return {"error": "Model not found. Run /train first."}

    model = joblib.load(MODEL_PATH)
    columns = joblib.load(COLUMNS_PATH)

    # ── Auto load real weather data ───────────────────────────────────────────
    track_temp, air_temp = get_weather_from_data()

    # ── Step 1: Simulate remaining laps on current compound ───────────────────
    lap_times = []
    age = tyre_age

    for lap in range(current_lap, total_laps + 1):
        lap_time = predict_lap_time(model, columns, lap, age, track_temp, air_temp, current_compound)
        lap_times.append({"lap": lap, "tyre_age": age, "lap_time": lap_time})
        age += 1

    df_sim = pd.DataFrame(lap_times)
    df_sim["degradation"] = df_sim["lap_time"].diff().fillna(0)

    # ── Step 2: Find pit window ───────────────────────────────────────────────
    pit_laps = df_sim[df_sim["degradation"] >= degradation_threshold]

    if pit_laps.empty:
        pit_window_start = total_laps
        pit_window_end = total_laps
    else:
        pit_window_start = int(pit_laps["lap"].min())
        pit_window_end = min(pit_window_start + 3, total_laps)

    # ── Step 3: Find best next compound ──────────────────────────────────────
    remaining_laps = total_laps - pit_window_start

    compound_scores = {}
    for compound in COMPOUNDS:
        if compound == current_compound:
            continue
        total_time = sum([
            predict_lap_time(model, columns, pit_window_start + i, i + 1,
                             track_temp, air_temp, compound)
            for i in range(remaining_laps)
        ])
        compound_scores[compound] = round(total_time, 3)

    best_compound = min(compound_scores, key=compound_scores.get)

    print(f"\n   Current Compound : {current_compound} (Age: {tyre_age} laps)")
    print(f"   Pit Window       : Lap {pit_window_start} - {pit_window_end}")
    print(f"   Best Next Tyre   : {best_compound}")
    print(f"   Compound Scores  : {compound_scores}")

    return {
        "current_compound": current_compound,
        "tyre_age": tyre_age,
        "track_temp_used": track_temp,
        "air_temp_used": air_temp,
        "pit_window": {
            "start_lap": pit_window_start,
            "end_lap": pit_window_end
        },
        "recommended_compound": best_compound,
        "compound_time_estimates": compound_scores,
        "message": f"Pit between Lap {pit_window_start}-{pit_window_end}, switch to {best_compound}"
    }