import torch

def pack_latents(latents, batch_size, channels, height, width):
    """ (B, C, H, W) -> (B, L, C*4) """
    latents = latents.view(batch_size, channels, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), channels * 4)
    return latents


def unpack_latents(latents, height, width, channels):
    """ (B, L, C*4) -> (B, C, H, W) """
    batch_size = latents.shape[0]
    latents = latents.view(batch_size, height // 2, width // 2, channels, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    latents = latents.reshape(batch_size, channels, height, width)
    return latents


def make_kontext_img_ids(latent_h, latent_w, include_cond, device, dtype):
    # latent_h, latent_w: (B,16,H,W)의 H,W (즉 VAE latent 공간)
    gh, gw = latent_h // 2, latent_w // 2  # pack_latents의 grid
    y, x = torch.meshgrid(
        torch.arange(gh, device=device),
        torch.arange(gw, device=device),
        indexing="ij"
    )

    latent_ids = torch.zeros(gh, gw, 3, device=device, dtype=dtype)
    latent_ids[..., 1] = y
    latent_ids[..., 2] = x
    
    latent_ids = latent_ids.reshape(-1, 3)
    
    if not include_cond:
        return latent_ids
    
    image_ids = latent_ids.clone()
    image_ids[..., 0] = 1  # ✅ image 토큰 표시
    image_ids  = image_ids.reshape(-1, 3)

    # ✅ (2L, 3)
    return torch.cat([latent_ids, image_ids], dim=0).to(dtype=dtype)

@torch.no_grad()
def encode_prompt_kontext(prompt, batch_size, device, dtype,
                          tokenizer, text_encoder,
                          tokenizer_2, text_encoder_2,
                          max_length_t5=512):
    # CLIP pooled (B,768)
    clip_in = tokenizer(
        [prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    clip_out = text_encoder(**clip_in, return_dict=True)
    pooled = clip_out.pooler_output.to(dtype=dtype)              # (1,768)

    # T5 embeds (B,seq,4096)
    t5_in = tokenizer_2(
        [prompt],
        padding="max_length",
        max_length=max_length_t5,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    t5_out = text_encoder_2(**t5_in, return_dict=True)
    prompt_embeds = t5_out.last_hidden_state.to(dtype=dtype)     # (1,seq,4096)

    pooled = pooled.repeat(batch_size, 1)
    prompt_embeds = prompt_embeds.repeat(batch_size, 1, 1)

    # txt_ids: (seq,3)
    txt_ids = torch.zeros(prompt_embeds.shape[1], 3, device=device, dtype=dtype)
    return pooled, prompt_embeds, txt_ids