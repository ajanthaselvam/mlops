import os
import json
import flask
import joblib
import numpy as np
import pandas as pd

app = flask.Flask(__name__)
model = None
MODEL_PATH = "/opt/ml/model/model.joblib"

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully")
    else:
        print(f"Model not found at {MODEL_PATH}")

@app.route("/ping", methods=["GET"])
def ping():
    status = 200 if model is not None else 404
    return flask.Response(response="OK", status=status)

@app.route("/invocations", methods=["POST"])
def predict():
    data = flask.request.get_json()
    
    records = data.get("data", [])
    df = pd.DataFrame(records)
    
    features = ["recency", "frequency"]
    X = df[features]
    predictions = model.predict(X)
    
    result = []
    for i, row in df.iterrows():
        result.append({
            "account_id": row.get("account_id"),
            "ltv_prediction": round(float(predictions[i]), 4),
            "has_prediction": True
        })
    
    return flask.Response(
        response=json.dumps(result),
        status=200,
        mimetype="application/json"
    )

if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=8080)