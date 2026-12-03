import torch
import torch.nn as nn

from config import modelConfig

class Embedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(modelConfig.vocab_size, modelConfig.d_model)

    def forward(self, x):
        return self.embedding(x)

class RoPE(nn.Module):
    def __init__(self):
        super().__init__()

        assert modelConfig.head_dim%2 == 0

        inv_freq = 1.0 / (
            modelConfig.rope_base ** (
                torch.arange(0, modelConfig.head_dim, 2).float() / modelConfig.head_dim
            )
        )

        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False
        )

    def forward(self, x):
        B, H, S, D = x.shape

        positions = torch.arange(
            S,
            device=x.device,
            dtype=self.inv_freq.dtype
        )

        freqs = torch.outer(positions, self.inv_freq)

        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]

        x_pairs = x.float().reshape(
            B, H, S, D // 2, 2
        )

        x1 = x_pairs[..., 0]
        x2 = x_pairs[..., 1]

        rotated_1 = x1 * cos - x2 * sin
        rotated_2 = x1 * sin + x2 * cos

        out = torch.stack(
            [rotated_1, rotated_2],
            dim=-1
        ).flatten(-2)

        return out.to(dtype=x.dtype)
