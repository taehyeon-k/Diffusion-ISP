import torch
import torch.nn as nn

from diffusers import FluxTransformer2DModel, AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxKontextPipeline
from transformers import CLIPTokenizer, CLIPTextModel, T5EncoderModel, T5TokenizerFast

from peft import LoraConfig

from model.model_utils import pack_latents, unpack_latents, make_kontext_img_ids, encode_prompt_kontext


class Flux_ISP(nn.Module):
    def __init__(self,base_model = "black-forest-labs/FLUX.1-Kontext-dev",
                      resolution = 512,
                      include_cond = None, 
                      n_isp = 5,
                      isp_emb_dim = 768,
                      weight_dtype = torch.bfloat16,
                      timesteps = 1000,
                      device = "cuda",
                      ):
        super().__init__()
        self.weight_dtype = weight_dtype
        self.timesteps = timesteps
        self.device = device
        self.isp_embed = None
        self.isp_proj = None
        
        #multi ISP setting
        if n_isp > 1: 
            pooled_dim = 768
            self.isp_embed = nn.Embedding(n_isp, isp_emb_dim)
            self.isp_proj = nn.Sequential(
                nn.Linear(isp_emb_dim, 2 * pooled_dim),
                nn.SiLU(),
                nn.Linear(2 * pooled_dim, pooled_dim),
            )
        #Load Model
        self.transformer = FluxTransformer2DModel.from_pretrained(base_model,
                                                                  subfolder="transformer", 
                                                                  torch_dtype=weight_dtype)
        
        #Text Encoders
        tokenizer = CLIPTokenizer.from_pretrained(base_model, 
                                                       subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(base_model, 
                                                          subfolder="text_encoder", 
                                                          torch_dtype=weight_dtype)
        tokenizer_2 = T5TokenizerFast.from_pretrained(base_model, 
                                                           subfolder="tokenizer_2")
        text_encoder_2 = T5EncoderModel.from_pretrained(base_model, 
                                                            subfolder="text_encoder_2", 
                                                            torch_dtype=weight_dtype)

        text_encoder.requires_grad_(False)
        text_encoder_2.requires_grad_(False)
        
        self.text_encoders = [text_encoder,
                              text_encoder_2]
        
        self.tokenizers = [tokenizer,
                          tokenizer_2]
        
        #Scheduler
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base_model, 
                                                                         subfolder="scheduler")

        #img_ids
        self.img_ids = make_kontext_img_ids(resolution // 8, 
                                            resolution // 8, 
                                            include_cond,
                                            device, 
                                            weight_dtype)


    def _apply_isp_embedding(self, pooled, isp_id):
        if self.isp_embed is None or isp_id is None:
            return pooled        
        if isp_id.dim() == 2:
            isp_id = isp_id.squeeze(1)
        if isp_id.shape[0] != pooled.shape[0]:
            raise ValueError("isp_id must match batch size.")
        
        if self.isp_emb is not None:
            isp_emb = self.isp_embed(isp_id)
            isp_proj = self.isp_proj(isp_emb).to(dtype=pooled.dtype)
            return pooled + isp_proj
        else:
            return pooled

    def setup_lora(self, rank = 8):
        """
        Activate LoRA for the transformer
        
        :param rank: rank for LoRA
        """
        self.transformer.requires_grad_(False)
        
        lora_config = LoraConfig(r=rank, lora_alpha= rank, 
                                 init_lora_weights="gaussian", 
                                 target_modules=["to_k", "to_q", "to_v", "to_out.0"] # Apply to attention
                                )
        self.transformer.add_adapter(lora_config)
        
    def setup_prompt(self, prompt, batch_size):
        """
        Generate prompt cache
        
        :param prompt: Prompt for text encoder
        :param batch_size: Training batch size
        """
        tokenizer, tokenizer_2 = self.tokenizers[0],self.tokenizers[1]
        text_encoder, text_encoder_2 = self.text_encoders[0],self.text_encoders[1]
        
        text_encoder = text_encoder.to(self.device).eval()
        text_encoder_2 = text_encoder_2.to(self.device).eval()
        
        PROMPT_B = max(batch_size, 2)
        pooled_cache, prompt_cache, txt_ids_cache = encode_prompt_kontext(
            prompt, PROMPT_B, self.device, self.weight_dtype,
            tokenizer, text_encoder, tokenizer_2, text_encoder_2
        )
        self.prompts = (pooled_cache, prompt_cache, txt_ids_cache)
        
        text_encoder.to("cpu")
        text_encoder_2.to("cpu")
        torch.cuda.empty_cache()

    def forward(self, src, tgt, cond, isp_id=None):
        """
        Forward pass
        
        :param src: Source image (XYZ) latent
        :param tgt: Target image (RGB) latent
        """
        B = src.shape[0]
        H, W = src.shape[-2], src.shape[-1]
        
        #Sampling Timestep (Uniform)
        idx = torch.randint(0, self.timesteps, (B,), device=src.device)
        t = (idx.float() + 0.5) / self.timesteps

        #Flow Matching Interpolation: x_t = (1-t)x_0 + t * x_1
        t_broad = t.view(B, 1, 1, 1).to(dtype=self.weight_dtype)
        xt = (1 - t_broad) * tgt + t_broad * src
        target_v = src - tgt 
        
        # ✅ pack: (B,16,H,W)->(B,L,64)s
        packed_xt  = pack_latents(xt,  B, 16, H, W)
        packed_target = pack_latents(target_v, B, 16, H, W)
        
        # ✅ Kontext: sequence concat -> (B,2L,64)
        if cond is not None:
            packed_cond  = pack_latents(cond,   B, 16, H, W)
            hidden_states = torch.cat([packed_xt, packed_cond], dim=1)
        else:
            hidden_states = packed_xt
            
        #Unpack prompt cache
        pooled_cache, prompt_cache, txt_ids_cache = self.prompts
        
        #Apply ISP embeddings
        pooled_cache = self._apply_isp_embedding(pooled_cache[:B], isp_id)
        #Forward Step
        out = self.transformer(
                        hidden_states=hidden_states,
                        timestep=t,  # ✅ training은 0~1 그대로
                        guidance=torch.ones(B, device=src.device, dtype=self.weight_dtype),
                        pooled_projections=pooled_cache,
                        encoder_hidden_states=prompt_cache[:B],
                        txt_ids=txt_ids_cache,   # (seq,3)
                        img_ids=self.img_ids,         # (2L,3)
                        return_dict=False,
                    )[0]  # (B,2L,64)
        pred = out[:, :packed_xt.shape[1]]
        
        return pred, packed_target
    
    @torch.no_grad()
    def generate(self, src, cond = None, prompt = "",steps=20, guidance_scale=1.0, is_val = True, isp_id=None, isp_feat = None):
        """
        Runs Inference: Turns XYZ Latent (src) -> RGB Latent (tgt)
        
        :param src: Source image (XYZ) latent
        :param prompt: Text description
        :param steps: Inference step for ODE Solver
        :param guidance_scale: guidance scale
        """
        B = src.shape[0]
        H, W = src.shape[-2], src.shape[-1]
        
        img_ids = make_kontext_img_ids(H, W,
                                       cond is not None,
                                       src.device, 
                                       self.weight_dtype)
        
        
        # Start at Source (XYZ) which corresponds to t=1.0
        x = src.clone()
        dt = 1.0 / steps  # Step size
        
        # Set Prompt only if inference, not validation
        if not is_val:
            self.setup_prompt(prompt, B)
            
        pooled, prompt_embeds, txt_ids = self.prompts
        
        #Apply ISP embeddings
        pooled = self._apply_isp_embedding(pooled[:B], isp_id).to(self.weight_dtype)
        
        
        # 2. Sampling Loop (Euler)
        # We go backwards: t starts at 1.0 and goes to 0.0
        for i in range(steps):
            t_val = 1.0 - (i / steps)
            
            # Create timestep vector
            t_vec = torch.full((B,), t_val, device=self.device, dtype=self.weight_dtype)
            
            # Pack Inputs
            packed_x = pack_latents(x, B, 16, H, W)
            
            # Concatenate (Input + Context)
            if cond is not None:
                packed_cond = pack_latents(cond, B, 16, H, W)
                hidden_states = torch.cat([packed_x, packed_cond], dim=1)
            else:
                hidden_states = packed_x
            # Model Prediction
            out = self.transformer(
                hidden_states=hidden_states,
                timestep=t_vec,
                guidance=torch.full((B,), guidance_scale, device=self.device, dtype=self.weight_dtype),
                pooled_projections=pooled,
                encoder_hidden_states=prompt_embeds[:B],
                txt_ids=txt_ids,
                img_ids=img_ids,
                return_dict=False
            )[0]
            
            # Extract Velocity
            packed_v = out[:, :packed_x.shape[1]]
            v = unpack_latents(packed_v, H, W, 16)
            
            # 3. Euler Step (Backwards)
            # Since v points from Target -> Source, we subtract v to go to Target.
            x = x - dt * v
            
        return x
        
    
        
