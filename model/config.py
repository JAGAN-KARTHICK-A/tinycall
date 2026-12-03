from dataclasses import dataclass

@dataclass
class ModelConfig:
    d_model: int = 512
    n_layers: int = 8
    q_heads: int = 8
    kv_heads: int = 2
    hidden_dim: int = 1024
    vocab_size: int = 10000
    max_seq_len: int = 2048
    window_size: int = 1024
    rope_base: int = 10000
    dropout: float = 0.05

    @property
    def head_dim(self):
        return self.d_model // self.q_heads

modelConfig = ModelConfig()
