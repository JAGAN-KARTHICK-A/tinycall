import torch
import torch.nn as nn
import torch.nn.functional as F

from model.attention import SelfAttention, CrossAttention
from embedding import Embedding
from util import RMSNorm, SwiGLU

from config import modelConfig


class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = RMSNorm(modelConfig.d_model)
        self.norm2 = RMSNorm(modelConfig.d_model)
        self.norm3 = RMSNorm(modelConfig.d_model)
        self.self_attn = SelfAttention()
        self.cross_attn = CrossAttention()
        self.mlp = SwiGLU()

    def forward(self, x, encoder_output):
        x = x + self.self_attn(self.norm1(x))
        x = x + self.cross_attn(self.norm2(x), encoder_output)
        x = x + self.mlp(self.norm3(x))
        return x


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = Embedding()
        self.decoder_layers = nn.ModuleList([DecoderBlock() for _ in range(modelConfig.n_layers)])
        self.norm = RMSNorm(modelConfig.d_model)
        self.lm_head = nn.Linear(modelConfig.d_model, modelConfig.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.embedding.weight
    def forward(self, x, encoder_output):
        # x : B, S
        x = self.embedding(x)
        for layer in self.decoder_layers:
            x = layer(x, encoder_output)
        x = self.norm(x)
        return self.lm_head(x)
