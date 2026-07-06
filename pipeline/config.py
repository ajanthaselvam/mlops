# ── AWS Account ────────────────────────────────────────────
AWS_ACCOUNT_ID  = "XXXXXXXX"
AWS_REGION      = "us-east-1"

# ── IAM ────────────────────────────────────────────────────
SAGEMAKER_ROLE_ARN = "arn:aws:iam::{AWS_ACCOUNT_ID}:role/AmazonSageMaker-ExecutionRole-mlops-aj"

# ── S3 Buckets ─────────────────────────────────────────────
ARTIFACT_BUCKET    = "aj-mlops-dev-model-artifacts-{AWS_ACCOUNT_ID}-us-east-1-an"
MONITOR_BUCKET     = "aj-mlops-dev-model-artifacts-{AWS_ACCOUNT_ID}-us-east-1-an"
BATCH_BUCKET       = "aj-mlops-dev-model-monitor-{AWS_ACCOUNT_ID}-us-east-1-an"
DATA_BUCKET        = "aj-mlops-dev-snowflake-data-copy-{AWS_ACCOUNT_ID}-us-east-1-an"

# ── Production resources (same account, different names) ───
PROD_ARTIFACT_BUCKET  = "aj-mlops-prod-model-artifacts-{AWS_ACCOUNT_ID}-us-east-1"
PROD_BATCH_BUCKET     = "aj-mlops-prod-batch-transform-pred-{AWS_ACCOUNT_ID}-us-east-1"
PROD_CAPTURE_BUCKET   = "aj-mlops-prod-data-capture-{AWS_ACCOUNT_ID}-us-east-1"
PROD_ECR_REPO         = "aj-mlops-prod-sagemaker-pipeline-inf"
PROD_MODEL_REGISTRY   = "aj-mlops-prod-model-registry"
PROD_ENDPOINT_NAME    = "ltv-model-endpoint-prod"


# ── ECR Images ─────────────────────────────────────────────
# ── ECR Images ─────────────────────────────────────────────
ECR_BASE        = f"{AWS_ACCOUNT_ID}.dkr.ecr.{AWS_REGION}.amazonaws.com"
TRAINING_IMAGE  = f"{ECR_BASE}/aj-mlops-dev-sagemaker-pipeline-manual:latest"
INFERENCE_IMAGE = f"{ECR_BASE}/aj-mlops-dev-sagemaker-pipeline-inf-manual:latest"

# ── SageMaker ──────────────────────────────────────────────
PIPELINE_NAME      = "mlops-dev-pipeline"
ENDPOINT_NAME      = "ltv-model-endpoint-dev"
MODEL_PACKAGE_GROUP = "mlops-dev-model-registry"

# ── MLflow — fill in later ─────────────────────────────────
MLFLOW_TRACKING_URI  = ""   # add your URL here in Module 4
MLFLOW_EXPERIMENT    = "LTV-Training"
MLFLOW_MODEL_NAME    = "LTV-Model-Dev"