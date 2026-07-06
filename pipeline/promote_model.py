import os
import boto3
import json
import time
from datetime import datetime

# ── Config from environment variables ─────────────────────
AWS_REGION        = os.environ.get("AWS_REGION", "us-east-1")
AWS_ACCOUNT_ID    = os.environ.get("AWS_ACCOUNT_ID", "877969058937")
MODEL_PACKAGE_ARN = os.environ.get("MODEL_PACKAGE_ARN", "")
DEPLOY_TO_ENDPOINT = os.environ.get("DEPLOY_TO_ENDPOINT", "false").lower() == "true"

# ── Resource names ─────────────────────────────────────────
DEV_ARTIFACT_BUCKET  = f"aj-mlops-dev-model-artifacts-{AWS_ACCOUNT_ID}-us-east-1-an"
PROD_ARTIFACT_BUCKET = f"aj-mlops-prod-model-artifacts-{AWS_ACCOUNT_ID}-us-east-1"
PROD_ECR_REPO        = f"aj-mlops-prod-sagemaker-pipeline-inf"
DEV_ECR_REPO         = f"aj-mlops-dev-sagemaker-pipeline-inf-manual"
PROD_MODEL_REGISTRY  = "aj-mlops-prod-model-registry"
PROD_ENDPOINT_NAME   = "ltv-model-endpoint-prod"
ROLE_ARN             = f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/AmazonSageMaker-ExecutionRole-mlops-aj"

# ── AWS clients ────────────────────────────────────────────
s3        = boto3.client("s3",        region_name=AWS_REGION)
sm        = boto3.client("sagemaker", region_name=AWS_REGION)
ecr       = boto3.client("ecr",       region_name=AWS_REGION)

def get_model_details(model_package_arn):
    """Get model details from Dev SageMaker registry"""
    print(f"Getting model details for: {model_package_arn}")
    response = sm.describe_model_package(
        ModelPackageName=model_package_arn
    )
    containers = response["InferenceSpecification"]["Containers"]
    model_data_url = containers[0]["ModelDataUrl"]
    image_uri      = containers[0]["Image"]
    print(f"Model S3 URI:  {model_data_url}")
    print(f"Inference image: {image_uri}")
    return model_data_url, image_uri

def copy_model_artifact(model_s3_uri):
    """Copy model.tar.gz from Dev S3 to Prod S3"""
    print("\n--- Step 1: Copying model artifact to Prod S3 ---")

    # Parse S3 URI
    # s3://bucket/key
    parts      = model_s3_uri.replace("s3://", "").split("/", 1)
    src_bucket = parts[0]
    src_key    = parts[1]

    # Destination key keeps same path structure
    dest_key = src_key.replace("dev", "prod")

    s3.copy_object(
        CopySource = {"Bucket": src_bucket, "Key": src_key},
        Bucket     = PROD_ARTIFACT_BUCKET,
        Key        = dest_key,
    )

    prod_model_uri = f"s3://{PROD_ARTIFACT_BUCKET}/{dest_key}"
    print(f"Copied to: {prod_model_uri}")
    return prod_model_uri

def copy_ecr_image(dev_image_uri):
    """Copy inference image from Dev ECR to Prod ECR"""
    print("\n--- Step 2: Copying inference image to Prod ECR ---")

    # Get image tag from URI
    # 877969058937.dkr.ecr.us-east-1.amazonaws.com/repo:tag
    tag = dev_image_uri.split(":")[-1] if ":" in dev_image_uri else "latest"

    ecr_base    = f"{AWS_ACCOUNT_ID}.dkr.ecr.{AWS_REGION}.amazonaws.com"
    prod_image  = f"{ecr_base}/{PROD_ECR_REPO}:{tag}"

    # Get image manifest from Dev
    try:
        manifest_response = ecr.batch_get_image(
            repositoryName = DEV_ECR_REPO,
            imageIds       = [{"imageTag": tag}],
        )

        if not manifest_response["images"]:
            print(f"Image not found in Dev ECR — using dev image URI directly")
            return dev_image_uri

        manifest = manifest_response["images"][0]["imageManifest"]

        # Put image in Prod ECR
        ecr.put_image(
            repositoryName = PROD_ECR_REPO,
            imageManifest  = manifest,
            imageTag       = tag,
        )
        print(f"Copied image to: {prod_image}")
        return prod_image

    except Exception as e:
        print(f"ECR copy warning: {e}")
        print("Using Dev image URI for Prod registration")
        return dev_image_uri

def register_in_prod_registry(prod_model_uri, prod_image_uri):
    """Register model in Prod SageMaker Model Registry"""
    print("\n--- Step 3: Registering in Prod SageMaker registry ---")

    timestamp  = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    model_name = f"ltv-model-prod-{timestamp}"

    response = sm.create_model_package(
        ModelPackageGroupName  = PROD_MODEL_REGISTRY,
        ModelPackageDescription = f"Promoted from Dev at {timestamp}",
        InferenceSpecification = {
            "Containers": [{
                "Image":        prod_image_uri,
                "ModelDataUrl": prod_model_uri,
            }],
            "SupportedContentTypes":    ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"],
        },
        ModelApprovalStatus = "Approved",
    )

    prod_arn = response["ModelPackageArn"]
    print(f"Registered in Prod registry: {prod_arn}")
    return prod_arn

def deploy_prod_endpoint(prod_model_uri, prod_image_uri):
    """Deploy model to Prod endpoint"""
    print("\n--- Step 4: Deploying Prod endpoint ---")

    timestamp   = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    model_name  = f"ltv-prod-model-{timestamp}"
    config_name = f"{PROD_ENDPOINT_NAME}-config-{timestamp}"

    # Create SageMaker model
    sm.create_model(
        ModelName        = model_name,
        ExecutionRoleArn = ROLE_ARN,
        PrimaryContainer = {
            "Image":        prod_image_uri,
            "ModelDataUrl": prod_model_uri,
        }
    )

    # Create endpoint config
    sm.create_endpoint_config(
        EndpointConfigName = config_name,
        ProductionVariants = [{
            "VariantName":          "primary",
            "ModelName":            model_name,
            "InstanceType":         "ml.t3.medium",
            "InitialInstanceCount": 1,
        }]
    )

    # Create or update endpoint
    try:
        sm.describe_endpoint(EndpointName=PROD_ENDPOINT_NAME)
        sm.update_endpoint(
            EndpointName       = PROD_ENDPOINT_NAME,
            EndpointConfigName = config_name,
        )
        print(f"Updated existing endpoint: {PROD_ENDPOINT_NAME}")
    except:
        sm.create_endpoint(
            EndpointName       = PROD_ENDPOINT_NAME,
            EndpointConfigName = config_name,
        )
        print(f"Created new endpoint: {PROD_ENDPOINT_NAME}")

def main():
    print("=" * 60)
    print("MLOps Model Promotion — Dev to Prod")
    print("=" * 60)

    if not MODEL_PACKAGE_ARN:
        print("ERROR: MODEL_PACKAGE_ARN not set")
        print("Set it as environment variable or GitHub Actions input")
        return

    # Get model details from Dev registry
    model_s3_uri, dev_image_uri = get_model_details(MODEL_PACKAGE_ARN)

    # Step 1 — Copy model artifact
    prod_model_uri = copy_model_artifact(model_s3_uri)

    # Step 2 — Copy ECR image
    prod_image_uri = copy_ecr_image(dev_image_uri)

    # Step 3 — Register in Prod registry
    prod_arn = register_in_prod_registry(prod_model_uri, prod_image_uri)

    # Step 4 — Deploy endpoint (optional)
    if DEPLOY_TO_ENDPOINT:
        deploy_prod_endpoint(prod_model_uri, prod_image_uri)
    else:
        print("\nSkipping endpoint deployment (DEPLOY_TO_ENDPOINT=false)")

    print("\n" + "=" * 60)
    print(" Promotion complete!")
    print(f"Prod Model ARN: {prod_arn}")
    print("=" * 60)

if __name__ == "__main__":
    main()