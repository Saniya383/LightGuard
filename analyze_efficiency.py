from __future__ import annotations

import time
from pathlib import Path

import torch

from lightguard.data import TrafficImageDataset
from lightguard.model import build_lightguard


IMAGES_FOLDER = Path("data/training")
MODEL_PATH = Path("models/lightguard_binary.pth")


def count_parameters(model: torch.nn.Module) -> int:
    """Total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_flops(model: torch.nn.Module, input_shape=(1, 1, 28, 28)) -> float:
    flops = 0.0

    def conv_hook(module, inputs, output):
        nonlocal flops
        x = inputs[0]
        batch_size = x.shape[0]
        out_c, out_h, out_w = output.shape[1:]

        kernel_h, kernel_w = module.kernel_size
        in_c = module.in_channels
        groups = module.groups

        conv_flops = (
            2.0
            * (in_c / groups)
            * out_c
            * kernel_h
            * kernel_w
            * out_h
            * out_w
        )
        flops += conv_flops * batch_size

    def linear_hook(module, inputs, output):
        nonlocal flops
        in_features = module.in_features
        out_features = module.out_features
        flops += 2.0 * in_features * out_features

    hooks = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    model.eval()
    x = torch.randn(*input_shape)
    with torch.no_grad():
        _ = model(x)

    for h in hooks:
        h.remove()

    # Return FLOPs per sample (millions)
    return flops / input_shape[0] / 1e6


def measure_inference_speed(
    model: torch.nn.Module,
    batch_size: int = 128,
    num_warmup: int = 20,
    num_iters: int = 100,
) -> float:
    """
    Measure throughput (samples/second) on CPU.
    """
    device = torch.device("cpu")
    model.to(device)
    model.eval()

    x = torch.randn(batch_size, 1, 28, 28, device=device)

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(x)

        start = time.time()
        for _ in range(num_iters):
            _ = model(x)
        end = time.time()

    total_samples = batch_size * num_iters
    seconds = end - start
    return total_samples / seconds if seconds > 0 else 0.0


def main() -> None:
    device = torch.device("cpu")

    # Use dataset only to know num_classes (class ordering).
    dataset = TrafficImageDataset(IMAGES_FOLDER)
    num_classes = len(dataset.classes)

    model = build_lightguard(num_classes=num_classes)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])

    params = count_parameters(model)
    flops_m = estimate_flops(model, input_shape=(1, 1, 28, 28))
    throughput = measure_inference_speed(model)

    print("=== LightGuard Efficiency (CPU) ===")
    print(f"Parameters: {params / 1e3:.1f} K")
    print(f"FLOPs per sample: {flops_m:.2f} M")
    print(f"Inference speed: {throughput:.1f} samples/second")


if __name__ == "__main__":
    main()

