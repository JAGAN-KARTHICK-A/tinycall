import torch
import torch.nn as nn
import torch.nn.functional as F

from embedding import RoPE

from config import modelConfig

class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()

        assert modelConfig.d_model % modelConfig.q_heads == 0
        assert modelConfig.q_heads % modelConfig.kv_heads == 0
        
        self.w_q = nn.Linear(modelConfig.d_model, modelConfig.d_model)
        self.w_k = nn.Linear(modelConfig.d_model, modelConfig.kv_heads * modelConfig.head_dim)
        self.w_v = nn.Linear(modelConfig.d_model, modelConfig.kv_heads * modelConfig.head_dim)

        self.rope = RoPE()
        self.resid_dropout = nn.Dropout(modelConfig.dropout)

        self.w_o = nn.Linear(modelConfig.d_model, modelConfig.d_model)

    def forward(self, x):
        # x : (B, S, D)
        B, S, D = x.shape

        q = self.w_q(x).reshape(B, S, modelConfig.q_heads, modelConfig.head_dim).transpose(1, 2)
        k = self.w_k(x).reshape(B, S, modelConfig.kv_heads, modelConfig.head_dim).transpose(1, 2)
        v = self.w_v(x).reshape(B, S, modelConfig.kv_heads, modelConfig.head_dim).transpose(1, 2)

        q = self.rope(q)
        k = self.rope(k)

        _positions = torch.arange(S, device=x.device)
        _distance = _positions[:, None] - _positions[None, :]

        mask = ((_distance >= 0) & (_distance < modelConfig.window_size))

        scores = F.scaled_dot_product_attention(q, k, v, dropout_p=modelConfig.dropout if self.training else 0.0, attn_mask=mask, enable_gqa=True, is_causal=False)

        scores = scores.transpose(1, 2).reshape(B, S, D)

        out = self.w_o(scores)
        out = self.resid_dropout(out)

        return out

