import os
import json
import boto3
import pandas as pd
import numpy as np
from scipy import stats

# ── Environment variables set by Lambda ──────────────────────
FUNCTION_TYPE = os.environ.get("FUNCTION_TYPE", "batch-monitor")
S3_BUCKET     = os.environ.get("MONITOR_BUCKET", "mlops-dev-model-monitor")
BASELINE_KEY  = os.environ.get("BASELINE_KEY", "baseline/baseline_statistics.json")
REPORT_PREFIX = os.environ.get("REPORT_PREFIX", "reports/hourly")

s3 = boto3.client("s3")

def load_json_from_s3(bucket, key):
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(obj["Body"].read())
    except Exception as e:
        print(f"Could not load {key}: {e}")
        return None

def save_json_to_s3(bucket, key, data):
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(data, indent=2),
        ContentType="application/json"
    )
    print(f"Saved report to s3://{bucket}/{key}")

def calculate_drift(baseline_stats, current_data, column):
    """KS test to detect data drift"""
    try:
        baseline_mean = baseline_stats.get(column, {}).get("mean", 0)
        baseline_std  = baseline_stats.get(column, {}).get("std", 1)
        baseline_sample = np.random.normal(baseline_mean, baseline_std, 100)
        current_sample  = current_data[column].dropna().values
        ks_stat, p_value = stats.ks_2samp(baseline_sample, current_sample)
        drift_detected = p_value < 0.05
        return {"ks_statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_value), 4),
                "drift_detected": drift_detected}
    except Exception as e:
        return {"error": str(e), "drift_detected": False}

def run_batch_monitor(event):
    print("Running batch monitoring...")
    baseline = load_json_from_s3(S3_BUCKET, BASELINE_KEY)
    if not baseline:
        return {"status": "error", "message": "Baseline not found"}

    # Load latest batch predictions
    try:
        prefix = "production/batch-monitoring/batch-output/"
        response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
        files = sorted(
            [obj["Key"] for obj in response.get("Contents", [])
             if obj["Key"].endswith(".json")],
            reverse=True
        )
        if not files:
            return {"status": "no_data", "message": "No prediction files found"}

        latest = load_json_from_s3(S3_BUCKET, files[0])
        df = pd.DataFrame(latest if isinstance(latest, list) else [latest])
    except Exception as e:
        return {"status": "error", "message": str(e)}

    # Calculate metrics
    total        = len(df)
    valid        = df["ltv_prediction"].notna().sum() if "ltv_prediction" in df.columns else 0
    quality      = round(float(valid / total * 100), 2) if total > 0 else 0
    drift_result = calculate_drift(baseline, df, "ltv_prediction") if "ltv_prediction" in df.columns else {}

    report = {
        "status":          "success",
        "total_records":   total,
        "valid_records":   int(valid),
        "data_quality":    quality,
        "quality_pass":    quality >= 80.0,
        "drift":           drift_result,
        "violations":      [] if quality >= 80.0 else ["DataQualityBelowThreshold"]
    }

    # Save report to S3
    from datetime import datetime
    timestamp  = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_key = f"{REPORT_PREFIX}/batch_monitoring_{timestamp}.json"
    save_json_to_s3(S3_BUCKET, report_key, report)
    return report

def run_batch_publisher(event):
    print("Running batch metrics publisher...")
    cloudwatch = boto3.client("cloudwatch")
    try:
        prefix   = f"{REPORT_PREFIX}/"
        response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
        files    = sorted(
            [obj["Key"] for obj in response.get("Contents", [])
             if "batch_monitoring" in obj["Key"]],
            reverse=True
        )
        if not files:
            return {"status": "no_reports"}

        report = load_json_from_s3(S3_BUCKET, files[0])
        if not report:
            return {"status": "error"}

        metrics = [
            {"name": "DataQualityScore", "value": report.get("data_quality", 0)},
            {"name": "TotalViolations",  "value": len(report.get("violations", []))},
            {"name": "DriftDetected",    "value": 1 if report.get("drift", {}).get("drift_detected") else 0},
        ]
        for m in metrics:
            cloudwatch.put_metric_data(
                Namespace="LTV/BatchMonitoringProd",
                MetricData=[{
                    "MetricName": m["name"],
                    "Value":      m["value"],
                    "Unit":       "None"
                }]
            )
            print(f"Published {m['name']}: {m['value']}")
        return {"status": "success", "metrics_published": len(metrics)}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def run_endpoint_monitor(event):
    print("Running endpoint monitoring...")
    baseline = load_json_from_s3(S3_BUCKET, BASELINE_KEY)
    if not baseline:
        return {"status": "error", "message": "Baseline not found"}
    try:
        prefix   = "production/endpoint-monitoring/datacapture/"
        response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
        files    = sorted(
            [obj["Key"] for obj in response.get("Contents", [])],
            reverse=True
        )[:10]
        if not files:
            return {"status": "no_data"}

        records = []
        for f in files:
            data = load_json_from_s3(S3_BUCKET, f)
            if data:
                records.extend(data if isinstance(data, list) else [data])

        df           = pd.DataFrame(records)
        total        = len(df)
        valid        = df["ltv_prediction"].notna().sum() if "ltv_prediction" in df.columns else 0
        quality      = round(float(valid / total * 100), 2) if total > 0 else 0
        drift_result = calculate_drift(baseline, df, "ltv_prediction") if "ltv_prediction" in df.columns else {}

        report = {
            "status":        "success",
            "total_records": total,
            "data_quality":  quality,
            "quality_pass":  quality >= 80.0,
            "drift":         drift_result,
            "violations":    [] if quality >= 80.0 else ["DataQualityBelowThreshold"]
        }
        from datetime import datetime
        timestamp  = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        report_key = f"production/endpoint-monitoring/reports/endpoint_{timestamp}.json"
        save_json_to_s3(S3_BUCKET, report_key, report)
        return report
    except Exception as e:
        return {"status": "error", "message": str(e)}

def run_endpoint_publisher(event):
    print("Running endpoint metrics publisher...")
    cloudwatch = boto3.client("cloudwatch")
    try:
        prefix   = "production/endpoint-monitoring/reports/"
        response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
        files    = sorted(
            [obj["Key"] for obj in response.get("Contents", [])],
            reverse=True
        )
        if not files:
            return {"status": "no_reports"}

        report = load_json_from_s3(S3_BUCKET, files[0])
        if not report:
            return {"status": "error"}

        metrics = [
            {"name": "DataQualityScore", "value": report.get("data_quality", 0)},
            {"name": "TotalViolations",  "value": len(report.get("violations", []))},
            {"name": "DriftDetected",    "value": 1 if report.get("drift", {}).get("drift_detected") else 0},
        ]
        for m in metrics:
            cloudwatch.put_metric_data(
                Namespace="LTV/RealtimeMonitoringProd",
                MetricData=[{
                    "MetricName": m["name"],
                    "Value":      m["value"],
                    "Unit":       "None"
                }]
            )
            print(f"Published {m['name']}: {m['value']}")
        return {"status": "success", "metrics_published": len(metrics)}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def handler(event, context):
    """Lambda entry point — FUNCTION_TYPE env var decides which logic runs"""
    handlers = {
        "batch-monitor":    run_batch_monitor,
        "batch-publisher":  run_batch_publisher,
        "endpoint-monitor": run_endpoint_monitor,
        "endpoint-publisher": run_endpoint_publisher,
    }
    fn = handlers.get(FUNCTION_TYPE)
    if not fn:
        return {"status": "error", "message": f"Unknown FUNCTION_TYPE: {FUNCTION_TYPE}"}
    return fn(event)

if __name__ == "__main__":
    print(f"Running locally as: {FUNCTION_TYPE}")
    print(handler({}, {}))