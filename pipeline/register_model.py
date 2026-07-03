import os
import boto3
import json
from datetime import datetime

# ── Environment variables ──────────────────────────────────
AWS_REGION         = os.environ.get("AWS_REGION", "us-east-1")
SAGEMAKER_ROLE_ARN = os.environ.get("SAGEMAKER_ROLE_ARN", "")
INFERENCE_IMAGE    = os.environ.get("INFERENCE_IMAGE", "")
MODEL_S3_URI       = os.environ.get("MODEL_S3_URI", "")
MODEL_NAME_PREFIX  = os.environ.get("MODEL_NAME_PREFIX", "ltv-model-dev")

sm = boto3.client("sagemaker", region_name=AWS_REGION)

def register_sagemaker_model(model_name):
    print(f"Registering SageMaker model: {model_name}")

    # Delete existing model if exists
    try:
        sm.delete_model(ModelName=model_name)
        print(f"Deleted existing model: {model_name}")
    except:
        pass

    # Create SageMaker model
    response = sm.create_model(
        ModelName        = model_name,
        ExecutionRoleArn = SAGEMAKER_ROLE_ARN,
        PrimaryContainer = {
            "Image":        INFERENCE_IMAGE,
            "ModelDataUrl": MODEL_S3_URI,
        }
    )
    print(f"SageMaker model created: {model_name}")
    return response["ModelArn"]

def main():
    print("Starting model registration — no MLflow for now")
    print(f"MODEL_S3_URI:    {MODEL_S3_URI}")
    print(f"INFERENCE_IMAGE: {INFERENCE_IMAGE}")

    # Build model name with timestamp
    timestamp  = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    model_name = f"{MODEL_NAME_PREFIX}-{timestamp}"

    # Register in SageMaker only
    model_arn = register_sagemaker_model(model_name)
    print(f"Model ARN: {model_arn}")

    # Save model info for deploy step
    output_dir = "/opt/ml/processing/output"
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "model_info.json"), "w") as f:
        json.dump({
            "model_name": model_name,
            "model_arn":  model_arn,
            "model_s3":   MODEL_S3_URI,
        }, f)

    print(f"Registration complete: {model_name}")

if __name__ == "__main__":
    main()