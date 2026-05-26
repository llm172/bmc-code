from __future__ import annotations

import torch


@torch.no_grad()
def project_current_gradients(
    model: torch.nn.Module,
    projection_dim: int,
    seed: int = 42,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """Project current parameter gradients with a deterministic Gaussian sketch.

    The function avoids materializing a full parameter-by-projection matrix.
    It is suitable for LoRA or other adapter-only GRPO runs where gradients are
    already populated by `loss.backward()`.
    """

    if projection_dim <= 0:
        raise ValueError("projection_dim must be positive")
    device = next(model.parameters()).device
    out = torch.zeros(projection_dim, dtype=torch.float32, device=device)
    offset = 0
    scale = projection_dim**-0.5

    for param in model.parameters():
        if param.grad is None or not param.requires_grad:
            continue
        grad = param.grad.detach().float().flatten()
        for start in range(0, grad.numel(), chunk_size):
            chunk = grad[start : start + chunk_size]
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + offset + start)
            sketch = torch.randn(
                (chunk.numel(), projection_dim),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
            out += chunk @ sketch * scale
        offset += grad.numel()
    return out.cpu()


def zero_trainable_gradients(model: torch.nn.Module) -> None:
    for param in model.parameters():
        if param.requires_grad and param.grad is not None:
            param.grad = None
