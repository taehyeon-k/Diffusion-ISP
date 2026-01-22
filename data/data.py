import os
import numpy as np
from PIL import Image

from torch.utils.data import DataLoader
import torchvision.transforms as T
from data.dataset import ISPDataset


def get_data(flag,
            root_dir,
            chosen_isps,
            batch_size, 
            num_workers=4,
            ):

    #Load Dataset
    dataset = ISPDataset(root_dir= root_dir,
                         flag= flag,
                         chosen_isps= chosen_isps,
                          )
    
    #Load DataLoader
    dataloader = DataLoader(dataset,
                            batch_size=batch_size,
                            shuffle=True if flag=='train' else False,
                            num_workers=num_workers,
                            pin_memory=True,
                            persistent_workers=(True and num_workers > 0),
                            drop_last=True if flag=='train' else False,
                        )
    return dataset, dataloader