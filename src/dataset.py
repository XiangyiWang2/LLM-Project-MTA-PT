import os
import torch
from torch.utils.data import Dataset

class LMDataset(Dataset):
    def __init__(self, path, tokenizer, seq_len=256, split="train", split_ratio=0.9):
        if not os.path.exists(path): raise FileNotFoundError(path)
        data = open(path, "r", encoding="utf-8", errors="ignore").read()
        ids = tokenizer.encode(data)
        n = max(1, int(len(ids)*split_ratio))
        buf = ids[:n] if split=="train" else (ids[n:] if n < len(ids) else ids[-max(seq_len*2,1):])
        self.tokens = torch.tensor(buf, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self): return max(0, len(self.tokens)-self.seq_len-1)
    def __getitem__(self, i):
        x = self.tokens[i:i+self.seq_len]
        y = self.tokens[i+1:i+self.seq_len+1]
        return x, y
