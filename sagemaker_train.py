import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from isic_milk10k.training.train_fold import main


def append_flag_from_env(env_name, flag_name):
    value = os.environ.get(env_name, "").lower()
    if value in ["1", "true", "yes", "y"]:
        if flag_name not in sys.argv:
            sys.argv.append(flag_name)


if __name__ == "__main__":
    data_root = os.environ.get("SM_CHANNEL_DATA", "/opt/ml/input/data/data")

    if "--data-root" not in sys.argv:
        sys.argv.extend(["--data-root", data_root])

    if "--manifest" not in sys.argv:
        sys.argv.extend(["--manifest", f"{data_root}/manifests/train_features_manifest.csv"])

    if "--schema" not in sys.argv:
        sys.argv.extend(["--schema", f"{data_root}/manifests/metadata_schema.json"])

    if "--paths" not in sys.argv:
        sys.argv.extend(["--paths", "configs/paths.yaml"])

    append_flag_from_env("USE_WANDB", "--use-wandb")
    append_flag_from_env("UPLOAD_S3", "--upload-s3")
    append_flag_from_env("USE_PRETRAINED", "--pretrained")

    main()
