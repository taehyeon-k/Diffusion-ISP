from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import LabelEncoder

class ISPDataset(Dataset):
    """
    Loads samples from:
      root/ispX/split/*.pt
    """

    def __init__(self, root_dir, flag, chosen_isps):
        self.root = Path(root_dir)
        # isp folder names
        isp_names = sorted([p.name for p in self.root.iterdir() if p.is_dir()])
        self.le = LabelEncoder()
        self.le.fit(isp_names)

        self.files = []
        if len(chosen_isps) == 0:    
            chosen_isps = isp_names
            
        for isp in chosen_isps:
            split_dir = self.root / isp / flag
            if not split_dir.exists():
                continue
            for pt in sorted(split_dir.glob("*.pt")):
                self.files.append(pt)

        if len(self.files) == 0:
            raise RuntimeError(f"No .pt files found in {self.root}/*/{flag}/*.pt")
       
    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.files[idx]
        obj = torch.load(path, map_location="cpu")
        
        src_latent = obj['condition']
        tgt_latent = obj['target']
        isp_name = obj['device']
        isp_ids = self.le.transform([isp_name])
        
        return {"src": src_latent, "tgt": tgt_latent, "isp_id": torch.tensor(isp_ids, dtype = torch.long)}