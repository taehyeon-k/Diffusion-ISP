import argparse
import yaml
import os
import warnings
import json

from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration

from utils.utils import set_seed
from trainer.trainer import Trainer

class AttrDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

def to_attrdict(obj):
    if isinstance(obj, dict):
        return AttrDict({k: to_attrdict(v) for k, v in obj.items()})
    elif isinstance(obj, list):
        return [to_attrdict(v) for v in obj]
    else:
        return obj
        
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument( "--config",
                        type=str,
                        required=True,
                        help="Path to config yaml file",
                    )
    
    parser.add_argument("--resume", 
                        action="store_true", 
                        help="resume training from checkpoint")

    

    args = parser.parse_args()
        
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    cfg = AttrDict(to_attrdict(cfg))
    
    # Ensure output directories exist before training starts.
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    os.makedirs(cfg.val_images_save_dir, exist_ok=True)
    os.makedirs(cfg.out_dir, exist_ok=True)
    
    #Set Accelerator
    acc_config = ProjectConfiguration(project_dir=cfg.out_dir, 
                                      logging_dir=os.path.join(cfg.out_dir, "logs"))
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        mixed_precision=cfg.dtype, # Flux는 bf16 필수
        log_with="wandb",
        project_config=acc_config,
    )
    
    #Init Accelerator and store config
    accelerator.init_trackers(cfg.wandb_project, config=cfg, init_kwargs={"wandb": {"name": cfg.wandb_name}})
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f: 
        json.dump(cfg, f, indent=4)

    #Set seed
    set_seed(cfg.random_seed)

    #Train
    trainer = Trainer(accelerator)
    trainer.train(cfg, resume=args.resume)
    
                
if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    main()
