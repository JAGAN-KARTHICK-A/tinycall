import torch
import torch.nn as nn

from model.decoder import Decoder
from model.encoder import Encoder

from config import modelConfig

class TinyCall(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, src, tgt):
        # x : (B, S)
        encoder_output = self.encoder(src)
        logits = self.decoder(tgt, encoder_output)
        
        return logits