import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from isic_milk10k.data.build_feature_manifests import main


if __name__ == "__main__":
    main()
