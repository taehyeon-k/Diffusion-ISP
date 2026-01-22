# Diffusion ISP: Flux + LoRA (Direct Bridging)
Toward next-generation ISP using a Flux-based diffusion model with training, evaluation, and classifier utilities.

## Project Overview
This folder contains the training entrypoint, model and data utilities, classifier scripts, and output folders
for checkpoints, logs, and validation images.

## File Structure
```text
flux/
  run.py                          # Main training entrypoint
  test.py                         # Evaluation / inference entrypoint
  configs/
    config.yaml                   # Training configuration
  trainer/
    trainer.py                    # Main Training loop
  model/
    model.py                      # Model definition
    model_utils.py                # Model helper utilities
  data/
    data.py                       # Data pipeline helpers
    dataset.py                    # Dataset definitions
    cache_xyz_latents_fivecam.py  #Cache VAE encoded Latent
  utils/
    utils.py                      # General utilities
    transfer_loss.py              # Loss function
  classifier/
    train_classifier.py           # Train camera classifier
    cache_feature.py              # Cache classifier features
```

## How to Run
1) Update `flux/configs/config.yaml` with your paths and settings.
2) Start training:
```bash
python flux/run.py --config flux/configs/config.yaml
```
3) Run evaluation (if needed):
```bash
python flux/test.py
```
