import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image, make_grid

from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
from transformers import get_cosine_schedule_with_warmup

from termcolor import colored
import wandb
import os
import shutil
import time
from datetime import timedelta
import numpy as np

from diffusers import AutoencoderKL
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from data.data import get_data
from model.model import Flux_ISP
from utils.transfer_loss import Transfer_Loss
from utils.utils import psnr_batch, deltaE2000_batch


class Trainer:
    def __init__(self, accelerator):
        self.accelerator = accelerator
        self.device = accelerator.device
        self.dtype = torch.bfloat16 
        
        self.best_val_loss = np.inf
        self.global_step = 0
    
    def set_vae(self, base_model):
        """
        Set VAE for decoding image
        
        :param base_model: Model Path
        """
        vae = AutoencoderKL.from_pretrained(base_model, 
                                            subfolder="vae", 
                                            torch_dtype=self.dtype)
        
        vae.enable_slicing(); vae.enable_tiling(); vae.requires_grad_(False)
        vae.eval()
        
        self.vae_config = {"scaling": float(getattr(vae.config, "scaling_factor", 1.0)),
                            "shift": float(getattr(vae.config, "shift_factor", 0.0))}

        return vae
    
    def decode_to_img(self,latent):
        """
        Decode Latent to Image
        """
        latent = latent.to(self.dtype) / self.vae_config["scaling"] + self.vae_config["shift"]
        imgs = (self.vae.decode(latent).sample / 2 + 0.5).clamp(0, 1).cpu()
        return imgs
        
    def set_data(self, args):
        """
        Set dataset and dataloader
        """
        train_dataset, self.train_loader = get_data(flag = "train",
                                                    root_dir = args.root_dir,
                                                    chosen_isps = args.chosen_isps,
                                                    batch_size = args.batch_size, 
                                                    num_workers=args.num_workers,
                                                )

        val_dataset,self.val_loader = get_data(flag = "test", #Give 'test' flag for validation
                                                root_dir = args.root_dir,
                                                chosen_isps = args.chosen_isps,
                                                batch_size = args.batch_size, 
                                                num_workers=args.num_workers,
                                                )

        print(colored(f'Train Dataset: {len(train_dataset)} - Val Dataset: {len(val_dataset)}','blue'))
        
    def set_model(self, model_config, batch_size):
        """
        Loader model and set LoRA
        
        :param model_config: cfg for model
        :param batch_size: training batch_size used for prompt cache setup
        """
        self.model = Flux_ISP(base_model = model_config.base_model,
                            resolution = model_config.resolution,
                            include_cond = model_config.include_cond,
                            n_isp = model_config.n_isp,
                            isp_emb_dim= model_config.isp_emb_dim,
                            weight_dtype = self.dtype,
                            timesteps = model_config.timesteps,
                            device = self.device,
                            )
        self.model.to(self.device)
        
        #set lora
        self.model.setup_lora(rank = model_config.lora_rank)
        
        #set prompt cache
        self.model.setup_prompt(prompt = model_config.prompt, batch_size= batch_size)
        
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total params: {total:,}")
        print(f"Trainable params: {trainable:,}")
        print(f"Trainable ratio: {trainable / total:.2%}")
        
        #log params
        self.accelerator.log({"params/total": total, "params/trainable": trainable}, step=0)
    
                    
    def set_optim_scheduler(self, lr,weight_decay, total_steps, warmup_ratio):
        """
        Set optimizer and scheudler
        optimizer: AdamW
        scheduler: Cosine
        """
        #Only lora params
        trainable_params = list(filter(lambda p: p.requires_grad, self.model.parameters()))
        
        #set optimizer
        self.optimizer = optim.AdamW(trainable_params,
                                     lr = lr,
                                     weight_decay = weight_decay)
        
        #set scheduler
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer,
                                                        num_warmup_steps= total_steps * warmup_ratio,
                                                        num_training_steps=total_steps)
            
    def set_criterion(self):
        """
        Loss function 
        """
        self.critetion = Transfer_Loss()
    
    def load_ckpt(self, path):
        """
        Loading checkpoint of previous training
        
        :param path: path for checkpoints
        """
        ckpt = torch.load(path, map_location = 'cpu')
        model = self.accelerator.unwrap_model(self.model)
        set_peft_model_state_dict(model.transformer, ckpt["lora"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        if self.scheduler and "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get('epoch', 0) + 1
        self.best_val_loss = ckpt.get('best_val_loss', np.inf)
            
        return start_epoch
    
    def save_ckpt(self, epoch, ckpt_path, ckpt_src_path,cfg_path):
        """
        Saving checkpoint
        
        :param epoch: current epoch
        :param ckpt_path: checkpoint path
        :param ckpt_src_path: checkpoint_src path
        :param cfg_path: config path.
        """
        model = self.accelerator.unwrap_model(self.model)
        lora_state = get_peft_model_state_dict(model.transformer)
        ckpt = {'lora': lora_state,
                'optimizer': self.optimizer.state_dict(),
                'epoch': epoch,
                'best_val_loss': self.best_val_loss,
                }
        if self.scheduler is not None:
            ckpt['scheduler'] = self.scheduler.state_dict()

        shutil.copy(ckpt_src_path, cfg_path)
        torch.save(ckpt, ckpt_path)
        
    def wandb_log_val(self, step, val_loss, psnr, ssim, de2000, val_images_save_dir):
        """
        For logging validation in wandb 
        
        :param step: current step
        :param val_loss: val loss
        :param psnr: psnr
        :param ssim: ssim
        :param de2000: delta e 2000
        :param val_images_save_dir: val images saved dir
        """
        #Log metrics
        log_dict = {}
        log_dict[f"val/loss"] = val_loss
        log_dict[f"val/psnr"] = psnr
        log_dict[f"val/ssim"] = ssim
        log_dict[f"val/de2000"] = de2000
                
        self.accelerator.log(log_dict, step = int(step))
        
        # val grid images log
        grids_dir = os.path.join(val_images_save_dir, "grids")
        if os.path.isdir(grids_dir):
            for isp_name in sorted(os.listdir(grids_dir)):
                isp_dir = os.path.join(grids_dir, isp_name)
                if not os.path.isdir(isp_dir):
                    continue
                grid_files = sorted([os.path.join(isp_dir, f) for f in os.listdir(isp_dir) if f.lower().endswith(".png")])
                if grid_files:
                    self.accelerator.log({f"val/grids/{isp_name}": [wandb.Image(p) for p in grid_files]}, step=int(step))
                        
                                                
    
    def train_one_epoch(self):
        """
        Training one epoch
        
        """
        
        self.model.train()
        train_loss = 0
        train_iter = len(self.train_loader)
        
        for batch in self.train_loader:
            #load data to device
            src = batch['src'].to(self.device, non_blocking=True)
            tgt = batch['tgt'].to(self.device, non_blocking=True)
            isp_id = batch['isp_id'].to(self.device, non_blocking=True)
                        
            self.optimizer.zero_grad()
            
            with self.accelerator.accumulate(self.model):
                with self.accelerator.autocast():
                    pred_v, target_v = self.model(src, tgt, cond = None, isp_id = isp_id)
            
                    loss = self.critetion(pred_v.float(), target_v.float())
                
                self.accelerator.backward(loss)
                if self.accelerator.sync_gradients:
                    self.optimizer.step()
                    self.scheduler.step()
                    self.global_step += 1
                                
            train_loss += loss.item()
                
            #wandb log
            if self.accelerator.sync_gradients:
                self.accelerator.log(
                    {
                        "train/loss_iter": loss.item(),
                        "lr": self.optimizer.param_groups[0]["lr"],
                    },
                    step=self.global_step,
                )
                                                                        
        return train_loss / train_iter
    
    def val(self, val_images_save_dir, prompt):
        """
        Run Validation
        
        :param val_images_save_dir: validation images saved dir
        :param prompt: prompt for validation
        """
        self.model.eval()
        
        val_loss = 0
        val_psnr = 0
        val_ssim = 0
        val_de2000 = 0
        val_iter = len(self.val_loader)
        
        #Image Grid
        max_rows_per_isp = 4
        isp_rows = {}
        
        #Load Vae to device
        self.vae.to(self.device)
        self.vae.eval()
        
        with torch.no_grad():
            for batch in self.val_loader:
                #Load data to device
                src = batch['src'].to(self.device, non_blocking=True).to(self.dtype)
                tgt = batch['tgt'].to(self.device, non_blocking=True).to(self.dtype)
                isp_id = batch['isp_id'].to(self.device, non_blocking=True)
            
                pred_v, target_v = self.model(src, tgt, cond = None, isp_id = isp_id)
                pred_latents = self.model.generate(src, None, prompt, isp_id = isp_id)
                
                #decode to imge
                src_imgs = self.decode_to_img(src)
                tgt_imgs = self.decode_to_img(tgt)
                pred_imgs = self.decode_to_img(pred_latents)
                
                loss = self.critetion(pred_v.float(), target_v.float())
                
                val_loss += loss.item()
            
                #PSNR            
                psnr_vals = psnr_batch(pred_imgs, tgt_imgs, data_range=1.0).mean()
                #SSIM
                ssim_vals = ssim_fn(pred_imgs, tgt_imgs, data_range=1.0).mean()
                #Delta E2000
                de2000_vals = deltaE2000_batch(pred_imgs, tgt_imgs)
                
                val_psnr += psnr_vals.item()
                val_ssim += ssim_vals.item()
                val_de2000 += de2000_vals.item()

                #Save images (src, tgt, pred)
                B = pred_imgs.size(0)
                for i in range(B):
                    isp_idx = int(isp_id[i].item())
                    if isp_idx not in isp_rows:
                        isp_rows[isp_idx] = []
                    if len(isp_rows[isp_idx]) >= max_rows_per_isp * 3:
                        continue

                    isp_rows[isp_idx].extend([
                        src_imgs[i].clamp(0, 1),
                        tgt_imgs[i].clamp(0, 1),
                        pred_imgs[i].clamp(0, 1),
                    ])
                                            
            psnr_mean  = val_psnr / val_iter
            ssim_mean = val_ssim / val_iter
            de2000_mean = val_de2000 / val_iter     
        
        #Detach Vae
        self.vae.to("cpu")
        torch.cuda.empty_cache()
        
        #Make images into grid
        grids_dir = os.path.join(val_images_save_dir, "grids")
        os.makedirs(grids_dir, exist_ok=True)
        for isp_idx, imgs in isp_rows.items():
            if not imgs:
                continue
            grid = make_grid(imgs, nrow=3)
            isp_dir = os.path.join(grids_dir, f"isp_{isp_idx}")
            os.makedirs(isp_dir, exist_ok=True)
            grid_name = f"val_grid.png"
            save_image(grid, os.path.join(isp_dir, grid_name))

        return val_loss / val_iter, \
               psnr_mean, ssim_mean, de2000_mean
                
    
    def train(self, args, resume = False):
        """
        Main train code
        
        :param args: configuration
        :param resume: Whether to resume training from previous checkpoints
        """
        #set training prequesite
        self.set_data(args)
        self.set_model(args.model, args.batch_size)
        self.vae = self.set_vae(args.model.base_model)
        
        total_steps = (args.num_epochs * len(self.train_loader)) // args.gradient_accumulation_steps
        self.set_optim_scheduler(args.lr, 
                                 args.weight_decay, 
                                 total_steps,
                                 args.warmup_ratio,
                                 )
        
        self.set_criterion()
        
        #prepare for accelerator
        self.model, self.optimizer, self.train_loader, self.val_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader, self.scheduler
        ) 
        
        #Resume from previous run is True
        if(resume):
            start_epoch = self.load_ckpt(os.path.join(args.ckpt_dir, args.ckpt_name))
        else:
            start_epoch = 1
        
        total_time = time.time()
        
        for epoch in range(start_epoch, args.num_epochs + 1):
            start_time = time.time()
            current_lr = self.optimizer.param_groups[0]['lr']
            print(colored(f'Epoch: {epoch}/{args.num_epochs} --- LR: {current_lr:.5f}','yellow'))
            
            #Train one epoch
            loss = self.train_one_epoch()
            print(colored(f"Train Loss: {loss:.4f}","red"))
            
            #validation
            if (epoch > args.val_start and epoch % args.val_interval_epochs == 0):
                #run validation
                val_loss, psnr, ssim, de2000 = self.val(args.val_images_save_dir, prompt = args.model.prompt)
                print(colored(f"Val loss: {val_loss:.4f} ", 'red'))
                print(colored(f"PSNR: {psnr:.3f} - SSIM: {ssim:.3f} - Deta E2000: {de2000:.3f}", "red"))
                
                #log val in wandb
                self.wandb_log_val(self.global_step, val_loss, psnr, ssim, de2000, val_images_save_dir = args.val_images_save_dir)
                
                #Save ckpt if best
                if(val_loss < self.best_val_loss):
                    self.best_val_loss = val_loss
                    self.save_ckpt(epoch, 
                                    os.path.join(args.ckpt_dir, args.ckpt_name), 
                                    args.src_cfg_path,
                                    os.path.join(args.ckpt_dir, args.cfg_name))
            
            print(f'Epoch Time: {timedelta(seconds = int(time.time()-start_time))}, Total Time: {timedelta(seconds = int(time.time()-total_time))}')
            
        self.accelerator.end_training()
