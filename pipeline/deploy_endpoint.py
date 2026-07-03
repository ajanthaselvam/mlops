import os
import boto3
import json

AWS_REGION      = os.environ.get("AWS_REGION", "us-east-1")
ENDPOINT_NAME   = os.environ.get("ENDPOINT_NAME", "ltv-model-endpoint-dev")
INSTANCE_TYPE   = os.environ.get("INSTANCE_TYPE", "ml.m5.large")

sm = boto3.client("sagemaker", region_name=AWS_REGION)

def get_model_name():
    """Read model name saved by register step"""
    info_file = "/opt/ml/processing/input/model_info.json"
    if os.path.exists(info_file):
        with open(info_file) as f:
            return json.load(f).get("model_name", "")
    return os.environ.get("MODEL_NAME", "")

def endpoint_exists(name):
    try:
        sm.describe_endpoint(EndpointName=name)
        return True
    except:
        return False

def deploy():
    print("Starting endpoint deployment...")
    model_name = get_model_name()

    if not model_name:
        print("No model name found — check register step output")
        return

    # Create endpoint config
    config_name = f"{ENDPOINT_NAME}-config"
    try:
        sm.delete_endpoint_config(EndpointConfigName=config_name)
    except:
        pass

    sm.create_endpoint_config(
        EndpointConfigName = config_name,
        ProductionVariants = [{
            "VariantName":         "primary",
            "ModelName":           model_name,
            "InstanceType":        INSTANCE_TYPE,
            "InitialInstanceCount": 1,
        }]
    )
    print(f"Created endpoint config: {config_name}")

    # Create or update endpoint
    if endpoint_exists(ENDPOINT_NAME):
        sm.update_endpoint(
            EndpointName       = ENDPOINT_NAME,
            EndpointConfigName = config_name,
        )
        print(f"Updated existing endpoint: {ENDPOINT_NAME}")
    else:
        sm.create_endpoint(
            EndpointName       = ENDPOINT_NAME,
            EndpointConfigName = config_name,
        )
        print(f"Created new endpoint: {ENDPOINT_NAME}")

    print("Deployment triggered — endpoint status will show InService in ~5 min")

if __name__ == "__main__":
    deploy()