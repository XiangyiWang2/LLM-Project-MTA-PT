import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout_p: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout_p)

    def forward(self, q, k, v, attn_mask=None):
        """
        q,k,v: (B,H,T,Dh)
        attn_mask: bool mask, True=keep / False=mask-out; shape (B,1,T,T) or (B,H,T,T) or (1,1,T,T)
        """
        d = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)  # (B,H,T,T)
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        attn = self.drop(attn)
        out  = torch.matmul(attn, v)   # (B,H,T,Dh)
        return out, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout_p: float = 0.0, bias: bool = True):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim  = embed_dim
        self.num_heads  = num_heads
        self.head_dim   = embed_dim // num_heads
        self.w_q = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.w_k = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.w_v = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.w_o = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.sdpa = ScaledDotProductAttention(dropout_p)
        self.forward_calls = 0  # 计数，确认你的实现被调用

    def _reshape_heads(self, x):
        # (B,T,D) -> (B,H,T,Dh)
        B, T, D = x.shape
        return x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        # (B,H,T,Dh) -> (B,T,D)
        B, H, T, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * Dh)

    @staticmethod
    def build_causal_mask(B, T, device, H=1):
        base = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
        return base.view(1, 1, T, T).expand(B, H, T, T)

    def forward(self, x, attn_mask=None, causal=False):
        self.forward_calls += 1
        B, T, _ = x.shape
        q = self._reshape_heads(self.w_q(x))
        k = self._reshape_heads(self.w_k(x))
        v = self._reshape_heads(self.w_v(x))
        if causal:
            c = self.build_causal_mask(B, T, x.device, self.num_heads)
            attn_mask = c if attn_mask is None else (attn_mask & c)
        out, attn = self.sdpa(q, k, v, attn_mask=attn_mask)
        out = self._merge_heads(out)
        return self.w_o(out), attn
