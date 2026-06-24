import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from isic_milk10k.constants import CLASS_NAMES


def load_metadata_schema(path):
    with open(path, "r") as f:
        return json.load(f)


def safe_string(value):
    if pd.isna(value):
        return "__MISSING__"
    value = str(value)
    if value == "" or value.lower() == "nan":
        return "__MISSING__"
    return value


def encode_metadata_row(row, schema):
    values = []

    for col, stats in schema["numeric_stats"].items():
        raw = row[col] if col in row.index else np.nan
        val = pd.to_numeric(raw, errors="coerce")

        if pd.isna(val):
            val = stats["median"]

        val = (float(val) - float(stats["mean"])) / float(stats["std"])
        values.append(val)

    for col, vocab in schema["categorical_vocabs"].items():
        raw = row[col] if col in row.index else "__MISSING__"
        raw = safe_string(raw)

        if raw not in vocab:
            raw = "__OTHER__"

        one_hot = [0.0] * len(vocab)
        one_hot[vocab.index(raw)] = 1.0
        values.extend(one_hot)

    return np.asarray(values, dtype=np.float32)


def resolve_image_path(path_value, data_root=None):
    path = Path(str(path_value))

    if path.is_absolute() and path.exists():
        return path

    if data_root is not None:
        candidate = Path(data_root) / path
        if candidate.exists():
            return candidate

    if path.exists():
        return path

    raise FileNotFoundError(f"Image not found: {path_value} | data_root={data_root}")


def load_rgb(path_value, data_root=None):
    path = resolve_image_path(path_value, data_root=data_root)
    return np.asarray(Image.open(path).convert("RGB"))


class Milk10kDataset(Dataset):
    def __init__(
        self,
        manifest_path,
        metadata_schema_path,
        image_size=384,
        transforms=None,
        require_targets=True,
        data_root=None,
    ):
        self.manifest_path = manifest_path
        self.df = pd.read_csv(manifest_path)
        self.schema = load_metadata_schema(metadata_schema_path)
        self.transforms = transforms
        self.image_size = image_size
        self.require_targets = require_targets
        self.class_names = CLASS_NAMES
        self.metadata_dim = int(self.schema["metadata_dim"])
        self.data_root = data_root

    def __len__(self):
        return len(self.df)

    def _transform_image(self, image):
        if self.transforms is None:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            return image

        return self.transforms(image=image)["image"]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        clinical = load_rgb(row["clinical_image_path"], data_root=self.data_root)
        dermoscopy = load_rgb(row["dermoscopy_image_path"], data_root=self.data_root)

        clinical = self._transform_image(clinical)
        dermoscopy = self._transform_image(dermoscopy)

        metadata = encode_metadata_row(row, self.schema)
        metadata = torch.tensor(metadata, dtype=torch.float32)

        if all(c in row.index for c in self.class_names):
            target_values = []
            for class_name in self.class_names:
                value = row[class_name]
                if pd.isna(value):
                    value = 0.0
                target_values.append(float(value))
            targets = np.asarray(target_values, dtype=np.float32)
        else:
            targets = np.zeros(len(self.class_names), dtype=np.float32)

        targets = torch.tensor(targets, dtype=torch.float32)

        mask_values = []
        for class_name in self.class_names:
            mask_col = f"mask_{class_name}"
            if mask_col in self.df.columns:
                value = row.get(mask_col, 0.0)
                if pd.isna(value):
                    value = 0.0
                mask_values.append(float(value))
            else:
                mask_values.append(1.0 if self.require_targets else 0.0)

        target_masks = torch.tensor(
            np.asarray(mask_values, dtype=np.float32),
            dtype=torch.float32,
        )

        return {
            "lesion": str(row["lesion"]),
            "clinical_image": clinical,
            "dermoscopy_image": dermoscopy,
            "metadata": metadata,
            "targets": targets,
            "target_masks": target_masks,
        }
