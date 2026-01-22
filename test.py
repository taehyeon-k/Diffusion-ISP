import argparse
import os
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image
import yaml

from diffusers import AutoencoderKL
from peft import set_peft_model_state_dict

from model.model import Flux_ISP


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="configuration path .yaml")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to LoRA checkpoint .pth")
    parser.add_argument("--src_dir", type=str, required=True, help="Directory with source XYZ images")
    parser.add_argument("--tgt_dir", type=str, help="Optional directory with target RGB images")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--cond_image", type=str, help="Optional condition image path")
    parser.add_argument("--cond_dir", type=str, help="Optional directory with condition images")
    parser.add_argument("--out_dir", type=str, default="/workspace/flux/test/output")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg.get("model", {})
    dtype_str = model_cfg.get("dtype", cfg.get("dtype", "bf16"))
    return {
        "base_model": model_cfg.get("base_model", "black-forest-labs/FLUX.1-Kontext-dev"),
        "resolution": int(model_cfg.get("resolution", 512)),
        "lora_rank": int(model_cfg.get("lora_rank", 16)),
        "dtype": dtype_str,
    }


def get_dtype(dtype_str):
    if dtype_str in ("bf16", "bfloat16"):
        return torch.bfloat16
    if dtype_str in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def load_image(path, resolution):
    img = Image.open(path).convert("RGB")
    if resolution:
        img = img.resize((resolution, resolution), Image.BICUBIC)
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
    cfg = load_config(args.config)
    dtype = get_dtype(cfg["dtype"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    use_cond = bool(args.cond_image or args.cond_dir)

    #set model
    model = Flux_ISP(
        base_model=cfg["base_model"],
        resolution=cfg["resolution"],
        include_cond=use_cond,
        weight_dtype=dtype,
        timesteps=250,
        device=device,
    ).to(device)

    model.setup_lora(rank=cfg["lora_rank"])

    ckpt = torch.load(args.ckpt, map_location="cpu")
    set_peft_model_state_dict(model.transformer, ckpt["lora"])

    vae = AutoencoderKL.from_pretrained(
        cfg["base_model"],
        subfolder="vae",
        torch_dtype=dtype,
    ).to(device)
    vae.eval()

    scaling = float(getattr(vae.config, "scaling_factor", 1.0))
    shift = float(getattr(vae.config, "shift_factor", 0.0))

    #Test run
    for src_path in iter_src_images(args.src_dir):
        src_img = load_image(str(src_path), cfg["resolution"])
        #Extract Source Latent
        src_latent = encode_image(vae, src_img, device, dtype, scaling, shift, apply_gamma=True)
        cond_latent = None
        cond_path = None
        tgt_img = None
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
        if cond_path is not None:
            cond_img = load_image(str(cond_path), cfg["resolution"])
            cond_latent = encode_image(vae, cond_img, device, dtype, scaling, shift, apply_gamma=True)

        has_prompt = bool(args.prompt.strip())
        has_cond = cond_latent is not None

        with torch.no_grad():
            pred_base_latents = None
            if has_prompt or has_cond:
                model.setup_prompt("", batch_size=1)
                pred_base_latents = model.generate(
                    src_latent,
                    cond=None,
                    prompt="",
                    steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    is_val=True,
                )

            model.setup_prompt(args.prompt, batch_size=1)
            pred_latents = model.generate(
                src_latent,
                cond=cond_latent,
                prompt=args.prompt,
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                is_val=True,
            )

        pred_imgs = decode_latents(vae, pred_latents, scaling, shift, dtype)
        pred_base_imgs = None
        if pred_base_latents is not None:
            pred_base_imgs = decode_latents(vae, pred_base_latents, scaling, shift, dtype)
        from torchvision.utils import make_grid, save_image
        grid_imgs = [T.ToTensor()(src_img)]
        if tgt_img is not None:
            grid_imgs.append(T.ToTensor()(tgt_img))
        if pred_base_imgs is not None:
            grid_imgs.append(pred_base_imgs[0].detach().cpu())
        grid_imgs.append(pred_imgs[0].detach().cpu())
        grid = make_grid(grid_imgs, nrow=len(grid_imgs))
        grid_out = os.path.join(args.out_dir, f"grid_{src_path.stem}.png")
        save_image(grid, grid_out)


if __name__ == "__main__":
    main()
