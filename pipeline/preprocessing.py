import os
import boto3
import pandas as pd
import numpy as np

def main():
    print("Starting preprocessing step...")

    # SageMaker sets these automatically
    input_dir  = os.environ.get("SM_CHANNEL_TRAINING",
                                "/opt/ml/processing/input")
    output_dir = os.environ.get("SM_OUTPUT_DATA_DIR",
                                "/opt/ml/processing/output")

    os.makedirs(output_dir, exist_ok=True)

    # Try to read input data — fall back to sample if not found
    input_file = os.path.join(input_dir, "sample_transactions.csv")
    if os.path.exists(input_file):
        df = pd.read_csv(input_file)
        print(f"Loaded {len(df)} rows from {input_file}")
    else:
        print("No input file found — generating sample data")
        df = pd.DataFrame({
            "account_id": range(200),
            "recency":    np.random.randint(1, 365, 200),
            "frequency":  np.random.randint(1, 50,  200),
            "value":      np.random.uniform(10, 1000, 200),
        })

    # Basic feature engineering
    df["recency_log"]   = np.log1p(df["recency"])
    df["frequency_log"] = np.log1p(df["frequency"])
    df["value_log"]     = np.log1p(df["value"])

    # Save processed data
    output_file = os.path.join(output_dir, "processed_data.csv")
    df.to_csv(output_file, index=False)
    print(f"Saved {len(df)} rows to {output_file}")
    print("Preprocessing complete.")

if __name__ == "__main__":
    main()