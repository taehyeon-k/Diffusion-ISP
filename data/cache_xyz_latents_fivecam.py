import os
import torch
import numpy as np
from tqdm.auto import tqdm
from diffusers import AutoencoderKL
from torchvision import transforms
from datasets import load_dataset


# --- Config ---
DATASET_DIR = "/workspace/datasets/fivecam/parquet_files"
OUTPUT_DIR = "/workspace/datasets/fivecam/cache_data" # 폴더명 변경
RESOLUTION = 512 
gamma_encoding = True
# --------------
if RESOLUTION != 1024:
    OUTPUT_DIR = OUTPUT_DIR + f"_{RESOLUTION}"


def sanitize_filename(name):
    return name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")

def cache():
    device = "cuda"
    print(f"📂 Loading dataset from {DATASET_DIR}...")
    
    try:
        dataset = load_dataset("parquet", data_dir=DATASET_DIR)
    except Exception:
        data_files = {
            "train": os.path.join(DATASET_DIR, "train-*.parquet"),
            "test": os.path.join(DATASET_DIR, "test-*.parquet")
        }
        dataset = load_dataset("parquet", data_files=data_files)

    # ★ Flux Dev VAE Load
    vae = AutoencoderKL.from_pretrained(
        "black-forest-labs/FLUX.1-Kontext-dev", 
        subfolder="vae", 
        torch_dtype=torch.bfloat16
    ).to(device)
    vae.enable_tiling()
    vae.eval()

    # FLUX VAE는 shift_factor / scaling_factor를 사용 (안전 처리)
    scaling = float(getattr(vae.config, "scaling_factor", 1.0))
    shift = float(getattr(vae.config, "shift_factor", 0.0))
    
    transform_pipeline = transforms.Compose([
        transforms.Resize((RESOLUTION, RESOLUTION), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(), 
        transforms.Normalize([0.5], [0.5]) 
    ])

    def gamma_encode(tensor):
        tensor = (tensor + 1) / 2 
        tensor = torch.pow(tensor + 1e-6, 1/2.2).clamp(0, 1)
        tensor = (tensor - 0.5) * 2.0
        return tensor

    for split in dataset.keys():
        print(f"\n🚀 Processing {split} split...")
        for i, item in enumerate(tqdm(dataset[split])):
            try:
                raw_device = item.get('raw_device', 'unknown_camera')
                device_folder_name = sanitize_filename(raw_device)
                
                save_dir = os.path.join(OUTPUT_DIR, device_folder_name, split)
                os.makedirs(save_dir, exist_ok=True)
                
                file_id = f"{split}_{i:05d}"
                save_path = os.path.join(save_dir, f"{file_id}.pt")
                if os.path.exists(save_path): continue

                xyz_pil = item['raw_image']
                rgb_pil = item['rgb_image']
                
                xyz_tensor = transform_pipeline(xyz_pil).unsqueeze(0).to(device, dtype=torch.bfloat16)
                rgb_tensor = transform_pipeline(rgb_pil).unsqueeze(0).to(device, dtype=torch.bfloat16)

                if gamma_encoding:
                    xyz_tensor = gamma_encode(xyz_tensor)
                
                with torch.no_grad():
                    lat_xyz = vae.encode(xyz_tensor).latent_dist.mode()
                    lat_srgb = vae.encode(rgb_tensor).latent_dist.mode()

                    lat_xyz = (lat_xyz - shift) * scaling
                    lat_srgb = (lat_srgb - shift) * scaling
                
                torch.save({
                    "condition": lat_xyz.cpu().float().squeeze(0),
                    "target": lat_srgb.cpu().float().squeeze(0),
                    "filename": file_id,
                    "device": raw_device,
                    "meta": {
                        "model": "black-forest-labs/FLUX.1-Kontext-dev",
                        "resolution": RESOLUTION,
                        "scaling_factor": scaling,
                        "shift_factor": shift,
                        "gamma_encoding": gamma_encoding,
                    },
                }, save_path)
                
            except Exception as e:
                print(f"Skipping {i}: {e}")
                continue

if __name__ == "__main__":
    cache()