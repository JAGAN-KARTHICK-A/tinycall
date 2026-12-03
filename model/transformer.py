import torch
import torch.nn as nn
import torch.nn.functional as F

from self_attention import SelfAttention
from config import modelConfig

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_float = x.float()
        rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)

        output = x_float * rms
        output = output * self.weight.float()

        return output.to(dtype=x.dtype)

class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()

        self.gate_proj = nn.Linear(modelConfig.d_model, modelConfig.hidden_dim, bias=False)
        self.up_proj = nn.Linear(modelConfig.d_model, modelConfig.hidden_dim, bias=False)
        self.down_proj = nn.Linear(modelConfig.hidden_dim, modelConfig.d_model, bias=False)

        self.dropout = nn.Dropout(modelConfig.dropout)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)

        x = gate * up
        x = self.down_proj(x)

        return self.dropout(x)

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = RMSNorm(modelConfig.d_model)
        self.norm2 = RMSNorm(modelConfig.d_model)
        self.attn = SelfAttention()
        self.mlp = SwiGLU()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


