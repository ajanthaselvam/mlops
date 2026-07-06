import boto3
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionEquals
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.parameters import ParameterInteger
from sagemaker.processing import ScriptProcessor, ProcessingInput, ProcessingOutput
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput
import config

# ── Session setup ──────────────────────────────────────────
session        = PipelineSession()
boto_session   = boto3.Session(region_name=config.AWS_REGION)
sm_client      = boto3.client("sagemaker", region_name=config.AWS_REGION)

# ── Pipeline parameter ─────────────────────────────────────
# Set to 1 to deploy endpoint, 0 to stop after registration
deployment_flag = ParameterInteger(
    name          = "DeploymentFlag",
    default_value = 1
)

# ── STEP 1: Preprocessing ──────────────────────────────────
preprocessor = ScriptProcessor(
    image_uri         = config.TRAINING_IMAGE,
    command           = ["python3"],
    instance_type     = "ml.t3.medium",
    instance_count    = 1,
    role              = config.SAGEMAKER_ROLE_ARN,
    sagemaker_session = session,
    base_job_name     = "preprocessing",
)

step_preprocess = ProcessingStep(
    name      = "Preprocessing",
    processor = preprocessor,
    code      = "preprocessing.py",
    outputs   = [
        ProcessingOutput(
            output_name = "processed",
            source      = "/opt/ml/processing/output",
            destination = f"s3://{config.ARTIFACT_BUCKET}/pipeline/preprocessing/output",
        )
    ],
)

# ── STEP 2: Model Training ─────────────────────────────────
estimator = Estimator(
    image_uri          = config.TRAINING_IMAGE,
    role               = config.SAGEMAKER_ROLE_ARN,
    instance_type      = "ml.m5.large",
    instance_count     = 1,
    output_path        = f"s3://{config.ARTIFACT_BUCKET}/pipeline/output",
    sagemaker_session  = session,
    environment        = {
        "MLFLOW_TRACKING_URI":   config.MLFLOW_TRACKING_URI,
        "MLFLOW_EXPERIMENT_NAME": config.MLFLOW_EXPERIMENT,
        "AWS_REGION":            config.AWS_REGION,
    },
)

step_train = TrainingStep(
    name      = "TrainHRDModel",
    estimator = estimator,
    inputs    = {
        "training": TrainingInput(
            s3_data = f"s3://{config.ARTIFACT_BUCKET}/pipeline/preprocessing/output",
        )
    },
    depends_on = [step_preprocess],
)

# ── STEP 3: Register Model ─────────────────────────────────
register_processor = ScriptProcessor(
    image_uri         = config.TRAINING_IMAGE,
    command           = ["python3"],
    instance_type     = "ml.t3.medium",
    instance_count    = 1,
    role              = config.SAGEMAKER_ROLE_ARN,
    sagemaker_session = session,
    env               = {
        "AWS_REGION":          config.AWS_REGION,
        "AWS_ACCOUNT_ID":      config.AWS_ACCOUNT_ID,
        "SAGEMAKER_ROLE_ARN":  config.SAGEMAKER_ROLE_ARN,
        "INFERENCE_IMAGE":     config.INFERENCE_IMAGE,
        "MODEL_S3_URI":        step_train.properties.ModelArtifacts.S3ModelArtifacts,
        "MODEL_NAME_PREFIX":   "ltv-model-dev",
    },
)

step_register = ProcessingStep(
    name      = "RegisterModelMLflowWithSagemaker",
    processor = register_processor,
    code      = "register_model.py",
    outputs   = [
        ProcessingOutput(
            output_name = "model_info",
            source      = "/opt/ml/processing/output",
            destination = f"s3://{config.ARTIFACT_BUCKET}/pipeline/model_info",
        )
    ],
    depends_on = [step_train],
)

# ── STEP 4: Condition ──────────────────────────────────────
# ── STEP 5: Deploy Endpoint ────────────────────────────────
deploy_processor = ScriptProcessor(
    image_uri         = config.TRAINING_IMAGE,
    command           = ["python3"],
    instance_type     = "ml.t3.medium",
    instance_count    = 1,
    role              = config.SAGEMAKER_ROLE_ARN,
    sagemaker_session = session,
    env               = {
        "AWS_REGION":    config.AWS_REGION,
        "ENDPOINT_NAME": config.ENDPOINT_NAME,
        "INSTANCE_TYPE": "ml.m5.large",
    },
)

step_deploy = ProcessingStep(
    name      = "DeployModelEndpoint",
    processor = deploy_processor,
    code      = "deploy_endpoint.py",
    inputs    = [
        ProcessingInput(
            source           = f"s3://{config.ARTIFACT_BUCKET}/pipeline/model_info",
            destination      = "/opt/ml/processing/input",
            input_name       = "model_info",
        )
    ],
    depends_on = [step_register],
)

# Condition — only deploy if DeploymentFlag == 1
step_condition = ConditionStep(
    name       = "ConditionalDeployment",
    conditions = [ConditionEquals(
        left  = deployment_flag,
        right = 1,
    )],
    if_steps   = [step_deploy],
    else_steps = [],
)

# ── BUILD AND UPSERT PIPELINE ──────────────────────────────
pipeline = Pipeline(
    name       = config.PIPELINE_NAME,
    parameters = [deployment_flag],
    steps      = [
        step_preprocess,
        step_train,
        step_register,
        step_condition,
    ],
    sagemaker_session = session,
)

if __name__ == "__main__":
    print("Creating/updating pipeline...")
    pipeline.upsert(role_arn=config.SAGEMAKER_ROLE_ARN)
    print(f"Pipeline '{config.PIPELINE_NAME}' is ready!")
    print("Go to SageMaker AI → Pipelines to see it.")