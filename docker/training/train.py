import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# SageMaker sets these automatically
MODEL_DIR = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
INPUT_DIR = os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")

def train():
    print("Starting training...")

    # Load data or use sample
    data_file = os.path.join(INPUT_DIR, "processed_data.csv")
    if os.path.exists(data_file):
        df = pd.read_csv(data_file)
        print(f"Loaded {len(df)} rows")
    else:
        print("No data found — using sample data")
        df = pd.DataFrame({
            "account_id": range(200),
            "recency":    np.random.randint(1, 365, 200),
            "frequency":  np.random.randint(1, 50, 200),
            "value":      np.random.uniform(10, 1000, 200),
        })

    # Features and target
    X = df[["recency", "frequency"]]
    y = df["value"]

    # Train model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    model.fit(X, y)

    # Metrics
    preds = model.predict(X)
    rmse  = np.sqrt(mean_squared_error(y, preds))
    print(f"Training complete. RMSE: {rmse:.4f}")

    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "model.joblib")
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train()