import os
import sagemaker
from sagemaker.pytorch import PyTorch

BUCKET = "isic-milk10k-aries-2026"
PROJECT = "isic-milk10k-aws"

role = sagemaker.get_execution_role()

data_uri = f"s3://{BUCKET}/processed/sagemaker_dataset/"
output_uri = f"s3://{BUCKET}/models/sagemaker-output/"

estimator = PyTorch(
    entry_point="sagemaker_train.py",
    source_dir=".",
    role=role,
    framework_version="2.1.0",
    py_version="py310",
    instance_count=1,
    instance_type="ml.g5.xlarge",
    volume_size=80,
    max_run=6 * 60 * 60,
    output_path=output_uri,
    hyperparameters={
        "train-config": "configs/train_gpu_fold0.yaml",
        "fold": 0,
    },
    environment={
        "WANDB_PROJECT": PROJECT,
        "WANDB_ENTITY": os.environ.get("WANDB_ENTITY", ""),
        "WANDB_API_KEY": os.environ.get("WANDB_API_KEY", ""),
        "USE_WANDB": "true",
        "UPLOAD_S3": "true",
        "USE_PRETRAINED": "true",
    },
)

estimator.fit({"data": data_uri})
