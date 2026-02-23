import pandas as pd
import joblib
import os
import math
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA_FILE = "data/processed_laps.csv"
MODEL_DIR = "model"

def train_model():
    if not os.path.exists(DATA_FILE):
        return {"error": "Run /preprocess first"}

    df = pd.read_csv(DATA_FILE)

    # One-hot encode Compound (SOFT, MEDIUM, HARD)
    df = pd.get_dummies(df, columns=["Compound"])

    X = df.drop(columns=["LapTimeSeconds"])
    y = df["LapTimeSeconds"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = math.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Save model + column order (scaler removed — not needed for RF)
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, "model.pkl"))
    joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, "columns.pkl"))

    print(f"\n✅ Model Trained Successfully!")
    print(f"   MSE   : {mse:.4f}")
    print(f"   RMSE  : {rmse:.4f}")
    print(f"   R2    : {r2:.4f}")

    return {
        "message": "Model trained successfully",
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2_Score": float(r2)
    }
