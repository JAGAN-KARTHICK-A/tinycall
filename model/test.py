import torch
import torch.nn as nn

from model.model import TinyCall
from config import modelConfig


def main():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Configuration
    batch_size = 2
    src_len = 128
    tgt_len = 64
    vocab_size = modelConfig.vocab_size

    # Model
    model = TinyCall().to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Random input tokens
    src = torch.randint(
        0, vocab_size, (batch_size, src_len), device=device
    )

    tgt = torch.randint(
        0, vocab_size, (batch_size, tgt_len), device=device
    )

    labels = torch.randint(
        0, vocab_size, (batch_size, tgt_len), device=device
    )

    print("\nInput shapes:")
    print("Source:", src.shape)
    print("Target:", tgt.shape)

    # Forward pass
    model.train()

    logits = model(src, tgt)

    print("\nForward pass:")
    print("Logits:", logits.shape)

    assert logits.shape == (batch_size, tgt_len, vocab_size)

    # Loss
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1)
    )

    print(f"\nLoss: {loss.item():.4f}")

    # Backward pass
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    # Gradient check
    grad_count = sum(
        1 for p in model.parameters()
        if p.grad is not None
    )

    print(f"Parameters receiving gradients: {grad_count}")

    assert grad_count > 0

    # Optimizer step
    optimizer.step()

    print("\nOptimizer step: SUCCESS")

    # Weight tying check
    tied = (
        model.decoder.lm_head.weight.data_ptr()
        == model.decoder.embedding.embedding.weight.data_ptr()
    )

    print("Weight tying:", "SUCCESS" if tied else "FAILED")

    assert tied

    print("\nAll tests passed!")


if __name__ == "__main__":
    main()