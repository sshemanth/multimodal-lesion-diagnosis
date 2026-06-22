import csv
import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

sys.path.insert(0, "/app/src")

from isic_milk10k.constants import CLASS_NAMES
from isic_milk10k.models.fusion_model import DualImageMetadataModel


IMAGE_DIR = Path("/images")
ASSET_DIR = Path("/app/assets")

TRAIN_CONFIG_PATH = ASSET_DIR / "train_config.yaml"
SCHEMA_PATH = ASSET_DIR / "metadata_schema.json"
CHECKPOINT_DIR = ASSET_DIR / "checkpoints" / "gcp_l4_effb0_384_30ep_dual_image_metadata"


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def default_metadata_vector(schema):
    values = []

    for _, stats in schema.get("numeric_stats", {}).items():
        median = float(stats.get("median", 0.0))
        mean = float(stats.get("mean", 0.0))
        std = float(stats.get("std", 1.0))
        if std == 0:
            std = 1.0
        values.append((median - mean) / std)

    for _, vocab in schema.get("categorical_vocabs", {}).items():
        one_hot = [0.0] * len(vocab)
        if "__MISSING__" in vocab:
            one_hot[vocab.index("__MISSING__")] = 1.0
        elif "__OTHER__" in vocab:
            one_hot[vocab.index("__OTHER__")] = 1.0
        elif len(vocab) > 0:
            one_hot[0] = 1.0
        values.extend(one_hot)

    arr = np.asarray(values, dtype=np.float32)

    expected_dim = int(schema.get("metadata_dim", len(arr)))
    if len(arr) != expected_dim:
        log(f"WARNING: metadata vector dim {len(arr)} != schema metadata_dim {expected_dim}")
        arr = np.zeros(expected_dim, dtype=np.float32)

    return arr


def image_id_from_path(path):
    return path.stem


def lesion_id_from_name(name):
    match = re.search(r"IL_\d+", name)
    if match:
        return match.group(0)

    # Fallback: remove common clinical/derm tokens.
    stem = Path(name).stem
    stem = re.sub(r"(?i)(clinical|clinic|closeup|close_up|dermoscopy|derm|dermatoscopy|dermatoscopic)", "", stem)
    stem = re.sub(r"[_\-]+$", "", stem)
    stem = re.sub(r"^[_\-]+", "", stem)
    return stem


def infer_image_type(path):
    text = str(path).lower()

    if any(tok in text for tok in ["clinical", "clinic", "closeup", "close_up"]):
        return "clinical"

    if any(tok in text for tok in ["dermoscopy", "derm", "dermatoscopy", "dermatoscopic"]):
        return "dermoscopy"

    return "unknown"


def discover_pairs(image_dir):
    paths = sorted(
        list(image_dir.rglob("*.jpg"))
        + list(image_dir.rglob("*.jpeg"))
        + list(image_dir.rglob("*.JPG"))
        + list(image_dir.rglob("*.JPEG"))
    )

    if len(paths) == 0:
        raise RuntimeError(f"No JPEG images found under {image_dir}")

    groups = {}

    for path in paths:
        lesion = lesion_id_from_name(path.name)
        kind = infer_image_type(path)
        groups.setdefault(lesion, {"clinical": [], "dermoscopy": [], "unknown": []})
        groups[lesion][kind].append(path)

    pairs = []

    for lesion, item in sorted(groups.items()):
        clinical = item["clinical"]
        dermoscopy = item["dermoscopy"]
        unknown = item["unknown"]

        if len(clinical) >= 1 and len(dermoscopy) >= 1:
            clinical_path = sorted(clinical)[0]
            dermoscopy_path = sorted(dermoscopy)[0]
        elif len(unknown) >= 2:
            # Last-resort fallback for flat directories with two images per lesion.
            chosen = sorted(unknown)
            clinical_path = chosen[0]
            dermoscopy_path = chosen[1]
            log(f"WARNING: image type unknown for lesion {lesion}; using sorted pair.")
        elif len(unknown) == 1:
            # Single-image fallback. Duplicates image into both branches.
            clinical_path = unknown[0]
            dermoscopy_path = unknown[0]
            log(f"WARNING: only one image found for lesion {lesion}; duplicating it.")
        elif len(clinical) == 1 and len(dermoscopy) == 0:
            clinical_path = clinical[0]
            dermoscopy_path = clinical[0]
            log(f"WARNING: only clinical image found for lesion {lesion}; duplicating it.")
        elif len(dermoscopy) == 1 and len(clinical) == 0:
            clinical_path = dermoscopy[0]
            dermoscopy_path = dermoscopy[0]
            log(f"WARNING: only dermoscopy image found for lesion {lesion}; duplicating it.")
        else:
            log(f"WARNING: skipping lesion {lesion}; could not form pair.")
            continue

        pairs.append(
            {
                "lesion": lesion,
                "clinical_path": clinical_path,
                "dermoscopy_path": dermoscopy_path,
            }
        )

    if len(pairs) == 0:
        raise RuntimeError("No usable lesion image pairs were discovered.")

    return pairs


class Milk10kDockerDataset(Dataset):
    def __init__(self, pairs, image_size, metadata_vector):
        self.pairs = pairs
        self.metadata_vector = metadata_vector

        self.tfms = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self):
        return len(self.pairs)

    def load_image(self, path):
        image = Image.open(path).convert("RGB")
        return self.tfms(image)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        return {
            "lesion": item["lesion"],
            "clinical_image": self.load_image(item["clinical_path"]),
            "dermoscopy_image": self.load_image(item["dermoscopy_path"]),
            "metadata": torch.tensor(self.metadata_vector, dtype=torch.float32),
        }


def build_model(train_cfg, metadata_dim, device):
    model_cfg = train_cfg["model"]
    data_cfg = train_cfg["data"]

    kwargs = {
        "num_classes": int(data_cfg.get("num_classes", len(CLASS_NAMES))),
        "metadata_dim": int(metadata_dim),
        "metadata_hidden_dim": int(model_cfg.get("metadata_hidden_dim", 128)),
        "dropout": float(model_cfg.get("dropout", 0.3)),
        "pretrained": False,
    }

    sig = inspect.signature(DualImageMetadataModel)
    params = sig.parameters

    if "backbone_name" in params:
        kwargs["backbone_name"] = model_cfg["backbone"]
    elif "backbone" in params:
        kwargs["backbone"] = model_cfg["backbone"]

    try:
        model = DualImageMetadataModel(**kwargs)
    except TypeError:
        model = DualImageMetadataModel(
            model_cfg["backbone"],
            kwargs["num_classes"],
            kwargs["metadata_dim"],
            kwargs["metadata_hidden_dim"],
            kwargs["dropout"],
            False,
        )

    return model.to(device)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict", "model"]:
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def strip_module_prefix(state_dict):
    out = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        out[key] = value
    return out


def load_model(checkpoint_path, train_cfg, metadata_dim, device):
    model = build_model(train_cfg, metadata_dim, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = strip_module_prefix(extract_state_dict(checkpoint))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def model_forward(model, clinical, dermoscopy, metadata):
    logits = model(clinical, dermoscopy, metadata)
    if isinstance(logits, dict):
        logits = logits["logits"]
    return logits


def predict_model(model, loader, device, tta=4):
    probs_all = []
    lesions_all = []

    with torch.no_grad():
        for batch in loader:
            clinical = batch["clinical_image"].to(device, non_blocking=True)
            dermoscopy = batch["dermoscopy_image"].to(device, non_blocking=True)
            metadata = batch["metadata"].to(device, non_blocking=True)

            variants = [(clinical, dermoscopy)]

            if tta >= 2:
                variants.append((torch.flip(clinical, dims=[3]), torch.flip(dermoscopy, dims=[3])))
            if tta >= 3:
                variants.append((torch.flip(clinical, dims=[2]), torch.flip(dermoscopy, dims=[2])))
            if tta >= 4:
                variants.append((torch.flip(clinical, dims=[2, 3]), torch.flip(dermoscopy, dims=[2, 3])))

            probs_tta = []
            for clinical_i, dermoscopy_i in variants:
                logits = model_forward(model, clinical_i, dermoscopy_i, metadata)
                probs_tta.append(torch.sigmoid(logits).cpu().numpy())

            probs = np.mean(probs_tta, axis=0)
            probs_all.append(probs)
            lesions_all.extend(batch["lesion"])

    return lesions_all, np.concatenate(probs_all, axis=0)


def main():
    train_cfg = load_yaml(TRAIN_CONFIG_PATH)
    schema = load_json(SCHEMA_PATH)

    image_size = int(train_cfg["data"]["image_size"])
    metadata_vector = default_metadata_vector(schema)
    metadata_dim = len(metadata_vector)

    pairs = discover_pairs(IMAGE_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("Device:", device)
    log("Discovered lesions:", len(pairs))
    log("Metadata dim:", metadata_dim)

    dataset = Milk10kDockerDataset(
        pairs=pairs,
        image_size=image_size,
        metadata_vector=metadata_vector,
    )

    # Single-process loading avoids Docker /dev/shm bus errors in challenge runners.
    loader = DataLoader(
        dataset,
        batch_size=8 if device.type == "cuda" else 2,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    checkpoints = sorted(CHECKPOINT_DIR.glob("fold_*/best.pt"))
    if len(checkpoints) == 0:
        raise RuntimeError(f"No checkpoints found under {CHECKPOINT_DIR}")

    log("Checkpoints:", len(checkpoints))
    for ckpt in checkpoints:
        log(" -", ckpt)

    ensemble_probs = []
    lesion_order = None

    for ckpt in checkpoints:
        model = load_model(ckpt, train_cfg, metadata_dim, device)
        lesions, probs = predict_model(model, loader, device, tta=4)

        if lesion_order is None:
            lesion_order = lesions
        elif lesion_order != lesions:
            raise RuntimeError("Lesion ordering changed between checkpoints.")

        ensemble_probs.append(probs)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_probs = np.mean(ensemble_probs, axis=0)
    final_probs = np.clip(final_probs, 0.0, 1.0)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["lesion_id"] + CLASS_NAMES)

    for lesion, row in zip(lesion_order, final_probs):
        writer.writerow([lesion] + [f"{float(x):.8f}" for x in row])


if __name__ == "__main__":
    main()
