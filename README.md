# Diffusion ISP: Flux + LoRA (Direct Bridging)
Toward next-generation ISP using a Flux-based diffusion model

## Project Overview
This folder contains the training entrypoint, model and data utilities, classifier scripts (optional). The code is implemented for Direct Bridging method with Flux + LoRA. 

## File Structure
```text
flux/
  ├── run.py                              # Main training entrypoint
  ├── test.py                             # Evaluation / inference entrypoint
  ├── configs/
  │     └── config.yaml                   # Training configuration
  ├── trainer/
  │     └── trainer.py                    # Main Training loop
  ├── model/
  │     ├── model.py                      # Model definition
  │     └── model_utils.py                # Model helper utilities
  ├── data/
  │     ├── data.py                       # Data pipeline helpers
  │     ├── dataset.py                    # Dataset definitions
  │     └── cache_xyz_latents_fivecam.py  # Cache VAE encoded latent
  ├── utils/
  │     ├── utils.py                      # General utilities
  │     └── transfer_loss.py              # Loss function
  └── classifier/
        ├── train_classifier.py           # Train camera classifier
        └── cache_feature.py              # Cache classifier features
```

## How to Run
1) Cache VAE-encoded latents for the fivecam dataset. Update Config inside `data/cache_xyz_latents_fivecam.py`, then run:
```bash
python data/cache_xyz_latents_fivecam.py
```
2) Update `configs/config.yaml` with your paths and settings.
3) Start training:
```bash
python run.py --config configs/config.yaml
```
4) Run Inference (if needed):
```bash
python test.py --ckpt_dir /path/to/ckpt_dir --src_dir /path/to/xyz_images/
```

## test.py Notes
- `--ckpt_dir` should point to a checkpoint folder that contains `config.yaml` and a `.pth` checkpoint.
- `--src_dir` should contain XYZ (raw) input images. The script will process each file in this directory.
- If you provide `--tgt_dir`, the target RGB image must have the same filename as its corresponding source image in `--src_dir`.
- If a matching target is available, PSNR/SSIM/DeltaE2000 are printed per file and a mean summary is reported at the end.
- Outputs are saved as grid images in `--out_dir`.
- Grid layout:
  - If no condition image is provided: 3 columns (XYZ, RGB target, output w/o cond + prompt).
  - If a condition image is provided: 4 columns (XYZ, RGB target, output w/o cond + prompt, output w/ cond + prompt).
