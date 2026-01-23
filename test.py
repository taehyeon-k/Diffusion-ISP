import argparse
import os
from pathlib import Path

import torch
import torchvision.transforms as T
from torchvision.utils import make_grid, save_image
from PIL import Image
import numpy as np
import yaml
from sklearn.preprocessing import LabelEncoder

from diffusers import AutoencoderKL
from peft import set_peft_model_state_dict
from torchmetrics.functional import structural_similarity_index_measure as ssim_fn

from model.model import Flux_ISP
from utils.utils import psnr_batch, deltaE2000_batch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=str, required=True, help="Directory with config.yaml and LoRA checkpoint .pth")
    parser.add_argument("--src_dir", type=str, required=True, help="Directory with source XYZ images")
    parser.add_argument("--tgt_dir", type=str, help="Optional directory with target RGB images")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--cond_image", type=str, help="Optional condition image path")
    parser.add_argument("--cond_dir", type=str, help="Optional directory with condition images")
    parser.add_argument("--isp_name", type=str, help="ISP name for multi-ISP models (matches cache_data folder name)")
    parser.add_argument("--out_dir", type=str, default="/workspace/flux/test/output")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    return parser.parse_args()


def load_config(ckpt_dir):
    config_path = Path(ckpt_dir) / "config.yaml"
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg.get("model", {})
    dtype_str = model_cfg.get("dtype", cfg.get("dtype", "bf16"))
    return {
        "base_model": model_cfg.get("base_model", "black-forest-labs/FLUX.1-Kontext-dev"),
        "resolution": int(model_cfg.get("resolution", 512)),
        "timesteps":int(model_cfg.get("timesteps", 250)),
        "lora_rank": int(model_cfg.get("lora_rank", 32)),
        "n_isp": int(model_cfg.get("n_isp", 5)),
        "isp_emb_dim": int(model_cfg.get("isp_emb_dim", 768)),
        "dtype": dtype_str,
        "ckpt_name": cfg.get("ckpt_name", "ckpt.pth"),
        "root_dir": cfg.get("root_dir"),
        "chosen_isps": cfg.get("chosen_isps", []),
    }


def find_ckpt_path(ckpt_dir, ckpt_name):
    ckpt_dir = Path(ckpt_dir)
    preferred = ckpt_dir / ckpt_name
    if preferred.exists():
        return preferred
    ckpts = sorted(ckpt_dir.glob("*.pth"))
    if len(ckpts) == 1:
        return ckpts[0]
    if len(ckpts) == 0:
        raise FileNotFoundError(f"No .pth checkpoint found in {ckpt_dir}")
    raise RuntimeError(f"Multiple .pth checkpoints found in {ckpt_dir}. Please keep one.")


def get_isp_id(cfg, isp_name):
    if not cfg.get("root_dir"):
        raise RuntimeError("root_dir not found in config.yaml; cannot resolve isp_name.")
    root = Path(cfg["root_dir"])
    isp_names = sorted([p.name for p in root.iterdir() if p.is_dir()])
    le = LabelEncoder()
    le.fit(isp_names)
    
    cfg_chosen_isps = list(cfg.get("chosen_isps", []))
    
    if isp_name is None:
        if len(cfg_chosen_isps) == 1:
            isp_name = cfg_chosen_isps[0]
        else:
            raise RuntimeError("Multi ISP Model found. Provide --isp_name.")
                
    if isp_name not in isp_names:
        raise RuntimeError(f"Unknown isp_name '{isp_name}'. Available: {isp_names}")

    return int(le.transform([isp_name])[0])


def get_dtype(dtype_str):
    if dtype_str in ("bf16", "bfloat16"):
        return torch.bfloat16
    if dtype_str in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def load_image(path, resolution):
    img = Image.open(path).convert("RGB")
    if resolution:
        img = img.resize((resolution, resolution), Image.BILINEAR)
    return img


def gamma_encode(tensor):
    tensor = (tensor + 1) / 2
    tensor = torch.pow(tensor + 1e-6, 1 / 2.2).clamp(0, 1)
    tensor = (tensor - 0.5) * 2.0
    return tensor


def encode_image(vae, img, device, dtype, scaling, shift, apply_gamma=True):
    tf = T.Compose([
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])
    pixel = tf(img).unsqueeze(0).to(device=device, dtype=dtype)
    if apply_gamma:
        pixel = gamma_encode(pixel)
    with torch.no_grad():
        latents = vae.encode(pixel).latent_dist.mode()
    latents = (latents - shift) * scaling
    return latents


def decode_latents(vae, latents, scaling, shift, dtype):
    latents = latents.to(dtype) / scaling + shift
    with torch.no_grad():
        imgs = (vae.decode(latents).sample / 2 + 0.5).clamp(0, 1)
    return imgs


def iter_src_images(src_dir):
    for p in sorted(Path(src_dir).iterdir()):
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            yield p


def main():
    args = parse_args()
    cfg = load_config(args.ckpt_dir)
    ckpt_path = find_ckpt_path(args.ckpt_dir, cfg["ckpt_name"])
    dtype = get_dtype(cfg["dtype"])
    isp_id = get_isp_id(cfg, args.isp_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    use_cond = bool(args.cond_image or args.cond_dir)

    #set model
    model = Flux_ISP(
        base_model=cfg["base_model"],
        resolution=cfg["resolution"],
        include_cond=use_cond,
        n_isp = cfg["n_isp"],
        isp_emb_dim= cfg["isp_emb_dim"],
        weight_dtype=dtype,
        timesteps=cfg["timesteps"],
        device=device,
    ).to(device)

    model.setup_lora(rank=cfg["lora_rank"])
    model.eval()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    set_peft_model_state_dict(model.transformer, ckpt["lora"])

    vae = AutoencoderKL.from_pretrained(
        cfg["base_model"],
        subfolder="vae",
        torch_dtype=dtype,
    ).to(device)
    vae.eval()

    scaling = float(getattr(vae.config, "scaling_factor", 1.0))
    shift = float(getattr(vae.config, "shift_factor", 0.0))

    #Metrics save
    psnr = []
    ssim = []
    de2000 = []
    #Test run
    for src_path in iter_src_images(args.src_dir):
        src_img = load_image(str(src_path), cfg["resolution"])
        #Extract Source Latent
        src_latent = encode_image(vae, src_img, device, dtype, scaling, shift, apply_gamma=True)
        isp_id_t = torch.tensor([isp_id], device=device, dtype=torch.long)
        cond_latent = None
        cond_path = None
        tgt_img = None
        tgt_imgs = None
        if args.cond_image:
            cond_path = Path(args.cond_image)
        elif args.cond_dir:
            candidate = Path(args.cond_dir) / src_path.name
            if candidate.exists():
                cond_path = candidate
        if args.tgt_dir:
            tgt_candidate = Path(args.tgt_dir) / src_path.name
            if tgt_candidate.exists():
                tgt_img = load_image(str(tgt_candidate), cfg["resolution"])
                tgt_latent = encode_image(vae, tgt_img, device, dtype, scaling, shift, apply_gamma=False)
                tgt_imgs = decode_latents(vae, tgt_latent, scaling, shift, dtype)
        if cond_path is not None:
            cond_img = load_image(str(cond_path), cfg["resolution"])
            cond_latent = encode_image(vae, cond_img, device, dtype, scaling, shift, apply_gamma=False)

        has_prompt = bool(args.prompt.strip())
        has_cond = cond_latent is not None

        with torch.no_grad():
            pred_cond_latents = None
            if has_prompt or has_cond:
                model.setup_prompt(args.prompt, batch_size=1)
                pred_cond_latents = model.generate(
                    src_latent,
                    cond=cond_latent,
                    prompt=args.prompt,
                    steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    is_val=True,
                    isp_id=isp_id_t,
                )

            model.setup_prompt("", batch_size=1)
            pred_base_latents = model.generate(
                src_latent,
                cond=None,
                prompt="",
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                is_val=True,
                isp_id=isp_id_t,
            )

        pred_base_imgs = decode_latents(vae, pred_base_latents, scaling, shift, dtype)
        if pred_cond_latents is not None:
            pred_cond_imgs = decode_latents(vae, pred_cond_latents, scaling, shift, dtype)
            
        if tgt_imgs is not None:
            psnr_val = psnr_batch(pred_base_imgs, tgt_imgs, data_range=1.0).mean().item()
            ssim_val = ssim_fn(pred_base_imgs, tgt_imgs, data_range=1.0).mean().item()
            de2000_val = deltaE2000_batch(pred_base_imgs, tgt_imgs).item()
            
            psnr.append(psnr_val)
            ssim.append(ssim_val)
            de2000.append(de2000_val)
            print(f"{src_path.name} | PSNR: {psnr_val:.3f} SSIM: {ssim_val:.3f} DeltaE2000: {de2000_val:.3f}")
        
        
        grid_imgs = [T.ToTensor()(src_img)]
        if tgt_imgs is not None:
            grid_imgs.append(tgt_imgs[0].detach().cpu())
        grid_imgs.append(pred_base_imgs[0].detach().cpu())
        if pred_cond_latents is not None:
            grid_imgs.append(pred_cond_imgs[0].detach().cpu())
        grid = make_grid(grid_imgs, nrow=len(grid_imgs))
        grid_out = os.path.join(args.out_dir, f"grid_{src_path.stem}.png")
        save_image(grid, grid_out)

    if tgt_imgs is not None:
        print("----------------Result Summary----------------")
        print(f"PSNR: {np.mean(psnr):.3f} SSIM: {np.mean(ssim):.3f} DeltaE2000: {np.mean(de2000):.3f}")
if __name__ == "__main__":
    main()
