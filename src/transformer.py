import torch
import torch.nn as nn
from .attention import MultiHeadAttention

class FeedForward(nn.Module):
    def __init__(self, d_model, expansion=4, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, expansion*d_model),
            nn.GELU(),
            nn.Linear(expansion*d_model, d_model),
            nn.Dropout(dropout),
        )
    def forward(self, x): return self.net(x)

class GPTBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout_p=dropout)  # 用你的MHA
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout=dropout)

    def forward(self, x, attn_mask=None):
        h, _ = self.attn(self.ln1(x), attn_mask=attn_mask, causal=True)
        x = x + h
        x = x + self.ffn(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model=384, n_layers=6, n_heads=6, max_len=512, dropout=0.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([GPTBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f   = nn.LayerNorm(d_model)
        self.head   = nn.Linear(d_model, vocab_size, bias=False)
        first_attn = next(m for m in self.modules() if isinstance(m, MultiHeadAttention))
        print("Using attention impl:", first_attn.__class__.__name__)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x, attn_mask=None)
        x = self.ln_f(x)
        return self.head(x)
