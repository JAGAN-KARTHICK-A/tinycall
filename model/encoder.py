import torch
import torch.nn as nn
import torch.nn.functional as F

from model.attention import SelfAttention
from embedding import Embedding
from util import RMSNorm, SwiGLU

from config import modelConfig

class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = RMSNorm(modelConfig.d_model)
        self.norm2 = RMSNorm(modelConfig.d_model)
        self.attn = SelfAttention()
        self.mlp = SwiGLU()
    def forward(self, x):
        x = x + self.attn(self.norm1(x), mask=False)
        x = x + self.mlp(self.norm2(x))
        return x

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = Embedding()
        self.encoder_layers = nn.Sequential(*[EncoderBlock() for _ in range(modelConfig.n_layers)])
        self.norm = RMSNorm(modelConfig.d_model)
    def forward(self, x):
        # x : B, S
        x = self.embedding(x)
        x = self.encoder_layers(x)
        return self.norm(x)
