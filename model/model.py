import torch
import torch.nn as nn

from config import modelConfig

from transformer import Transformer, RMSNorm
from embedding import Embedding

class TinyCall(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = Embedding()
        self.layers = nn.Sequential(*[Transformer() for _ in range(modelConfig.n_layers)])
        self.norm = RMSNorm(modelConfig.d_model)

        self.lm_head = nn.Linear(modelConfig.d_model, modelConfig.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.embedding.weight

    def forward(self, x):
        # x : (B, S)
        x = self.embedding(x) # x : (B, S, D)
        x = self.layers(x)
        x = self.norm(x)
        x = self.lm_head(x)
        return x

    
    @torch.no_grad()
    def generate(
        self,
        input_ids,
        eos_token_id,
        temperature=0.8,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.0,
        max_new_tokens=None
    ):
        if temperature < 0:
            raise ValueError("Temperature cannot be negative.")

        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1].")

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive or None.")

        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive.")

        if max_new_tokens is not None and max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive or None.")

        # Support one or multiple EOS token IDs
        if isinstance(eos_token_id, int):
            eos_token_id = [eos_token_id]

        eos_token_id = torch.tensor(
            eos_token_id,
            device=input_ids.device
        )

        if eos_token_id.numel() == 0:
            raise ValueError("At least one EOS token ID is required.")

        was_training = self.training
        self.eval()

        generated = input_ids.clone()
        finished = torch.zeros(
            input_ids.size(0),
            dtype=torch.bool,
            device=input_ids.device
        )

        pad_token_id = eos_token_id[0].item()

        try:
            step = 0

            while max_new_tokens is None or step < max_new_tokens:

                # Keep input within context limit
                context = generated[:, -modelConfig.max_seq_len:]

                # Forward pass
                logits = self.forward(context)

                # Last position prediction
                logits = logits[:, -1, :].float()

                # Repetition penalty
                if repetition_penalty != 1.0:
                    for batch_idx in range(generated.size(0)):
                        previous_tokens = torch.unique(generated[batch_idx])

                        token_scores = logits[batch_idx, previous_tokens]

                        token_scores = torch.where(
                            token_scores < 0,
                            token_scores * repetition_penalty,
                            token_scores / repetition_penalty
                        )

                        logits[batch_idx, previous_tokens] = token_scores

                # Temperature
                if temperature > 0:
                    logits = logits / temperature

                # Greedy decoding
                if temperature == 0:
                    next_token = torch.argmax(
                        logits,
                        dim=-1,
                        keepdim=True
                    )

                else:
                    # Top-k filtering
                    if top_k is not None:
                        k = min(top_k, logits.size(-1))

                        threshold = torch.topk(
                            logits,
                            k,
                            dim=-1
                        ).values[:, -1, None]

                        logits = logits.masked_fill(
                            logits < threshold,
                            float("-inf")
                        )

                    # Top-p / nucleus filtering
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(
                            logits,
                            descending=True,
                            dim=-1
                        )

                        cumulative_probs = torch.softmax(
                            sorted_logits,
                            dim=-1
                        ).cumsum(dim=-1)

                        sorted_indices_to_remove = (
                            cumulative_probs > top_p
                        )

                        # Keep the first token crossing the threshold
                        sorted_indices_to_remove[..., 1:] = (
                            sorted_indices_to_remove[..., :-1].clone()
                        )

                        sorted_indices_to_remove[..., 0] = False

                        indices_to_remove = torch.zeros_like(
                            sorted_indices_to_remove
                        ).scatter(
                            dim=-1,
                            index=sorted_indices,
                            src=sorted_indices_to_remove
                        )

                        logits = logits.masked_fill(
                            indices_to_remove,
                            float("-inf")
                        )

                    # Sample from remaining distribution
                    probs = torch.softmax(logits, dim=-1)

                    next_token = torch.multinomial(
                        probs,
                        num_samples=1
                    )

                # Keep already-finished batch elements padded
                next_token = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_token, pad_token_id),
                    next_token
                )

                generated = torch.cat(
                    [generated, next_token],
                    dim=-1
                )

                # Check EOS
                is_eos = (
                    next_token.unsqueeze(-1) == eos_token_id
                ).any(dim=-1).squeeze(-1)

                finished |= is_eos

                step += 1

                if finished.all():
                    break

        finally:
            self.train(was_training)

        return generated

