import torch
import torch.nn.functional as F
import numpy as np
import random
import os

from skimage.color import rgb2lab, deltaE_ciede2000


def set_seed(seed):
    """
    set seed    
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  

    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    
def psnr_batch(x, y, data_range=1.0):
    """
    x, y: (N, C, H, W) in [0, data_range]
    returns: (N,) PSNR per image
    """
    mse = F.mse_loss(x, y, reduction='none')
    mse = mse.view(mse.size(0), -1).mean(dim=1)  # (N,)
    psnr = 10 * torch.log10((data_range ** 2) / (mse + 1e-8))
    return psnr

def deltaE2000_batch(pred_imgs, tgt_imgs):
    """
    comput ΔE2000
    pred_imgs, tgt_imgs: [B,3,H,W] in [0,1]
    returns: scalar tensor
    """

    pred = pred_imgs.detach().clamp(0, 1).float()
    tgt  = tgt_imgs.detach().clamp(0, 1).float()

    # CPU conversion for skimage
    pred_np = pred.permute(0, 2, 3, 1).cpu().numpy()  # [B,h,w,3]
    tgt_np  = tgt.permute(0, 2, 3, 1).cpu().numpy()

    pred_lab = rgb2lab(pred_np)
    tgt_lab  = rgb2lab(tgt_np)

    de = deltaE_ciede2000(pred_lab, tgt_lab)  # [B,h,w]
    de_mean = de.reshape(de.shape[0], -1).mean(axis=1).mean()
    return pred_imgs.new_tensor(float(de_mean))