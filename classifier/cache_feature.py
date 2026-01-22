import os
import torch
import numpy as np
from tqdm.auto import tqdm
from torchvision import transforms
from torchvision.models import (
    swin_t,
    swin_s,
    swin_b,
    Swin_T_Weights,
    Swin_S_Weights,
    Swin_B_Weights,
)
from datasets import load_dataset


# --- Config ---
DATASET_DIR = "/workspace/datasets/fivecam/parquet_files"
OUTPUT_DIR = "/workspace/datasets/fivecam/cache_classifier"  
RESOLUTION = 512
GAMMA_ENCODING = True
MODEL_NAME = "swin_b"
WEIGHTS_PATH = "/workspace/flux/classifier/ckpt/best_model.pth"  
# --------------
if RESOLUTION != 1024:
    OUTPUT_DIR = OUTPUT_DIR + f"_{RESOLUTION}"


MODEL_REGISTRY = {
    "swin_t": (swin_t, Swin_T_Weights.DEFAULT),
    "swin_s": (swin_s, Swin_S_Weights.DEFAULT),
    "swin_b": (swin_b, Swin_B_Weights.DEFAULT),
}


def sanitize_filename(name):
    return name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")


def gamma_encode(tensor):
    tensor = (tensor + 1) / 2
    tensor = torch.pow(tensor + 1e-6, 1 / 2.2).clamp(0, 1)
    tensor = (tensor - 0.5) * 2.0
    return tensor


def extract_features(model, images: torch.Tensor) -> torch.Tensor:
    x = model.features(images)
    x = model.norm(x)
    x = model.permute(x)
    x = model.avgpool(x)
    x = model.flatten(x)
    return x


def load_weights(model, weights_path: str) -> None:
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    model_state = model.state_dict()
    filtered = {}
    for key, value in state.items():
        if key in model_state and model_state[key].shape == value.shape:
            filtered[key] = value

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if missing or unexpected:
        print(f"Loaded weights with missing={len(missing)} unexpected={len(unexpected)}")


def cache():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading dataset from {DATASET_DIR}...")

    try:
        dataset = load_dataset("parquet", data_dir=DATASET_DIR)
    except Exception:
        data_files = {
            "train": os.path.join(DATASET_DIR, "train-*.parquet"),
            "test": os.path.join(DATASET_DIR, "test-*.parquet"),
        }
        dataset = load_dataset("parquet", data_files=data_files)

    #Set Model
    model_fn, default_weights = MODEL_REGISTRY[MODEL_NAME]
    model = model_fn(weights=None if WEIGHTS_PATH else default_weights)
    if WEIGHTS_PATH:
        load_weights(model, WEIGHTS_PATH)
    model = model.to(device)
    model.eval()

    #Data Transformation
    transform_pipeline = transforms.Compose(
        [
            transforms.Resize((RESOLUTION, RESOLUTION), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    # Cache per-image feature tensors split-by-split for downstream training.
    for split in dataset.keys():
        print(f"\nProcessing {split} split...")
        for i, item in enumerate(tqdm(dataset[split])):
            try:
                raw_device = item.get("raw_device", "unknown_camera")
                device_folder_name = sanitize_filename(raw_device)

                save_dir = os.path.join(OUTPUT_DIR, device_folder_name, split)
                os.makedirs(save_dir, exist_ok=True)

                file_id = f"{split}_{i:05d}"
                save_path = os.path.join(save_dir, f"{file_id}.pt")
                if os.path.exists(save_path):
                    continue

                xyz_pil = item["raw_image"]
                xyz_tensor = transform_pipeline(xyz_pil).unsqueeze(0).to(device)

                if GAMMA_ENCODING:
                    xyz_tensor = gamma_encode(xyz_tensor)

                with torch.no_grad():
                    feats = extract_features(model, xyz_tensor).squeeze(0)

                torch.save(
                    {
                        "condition": feats.cpu().float(),
                        "filename": file_id,
                        "device": raw_device,
                        "meta": {
                            "model": MODEL_NAME,
                            "resolution": RESOLUTION,
                            "gamma_encoding": GAMMA_ENCODING,
                            "feature_dim": int(feats.numel()),
                            "weights_path": WEIGHTS_PATH,
                        },
                    },
                    save_path,
                )

            except Exception as e:
                print(f"Skipping {i}: {e}")
                continue


if __name__ == "__main__":
    cache()
