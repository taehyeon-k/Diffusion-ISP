import torch
import torch.nn as nn
import torch.nn.functional as F

class Transfer_Loss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def flow_loss(self, pred_v, target_v):
        return F.mse_loss(pred_v, target_v)
    
    def forward(self, pred_v, target_v):
        flow_loss = self.flow_loss(pred_v, target_v)
        
        return flow_loss
        
        
        