#!/usr/bin/env python3
"""ResNet18 training-step benchmark for Apple Silicon MPS.

Uses synthetic tensors and random model weights: no dataset or model download.
This is *not* an end-to-end data-loader/epoch benchmark.
"""

import argparse
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from torch import nn
from torchvision.models import resnet18


def sync(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


def to_mib(nbytes):
    return round(nbytes / 1024**2, 2)


def main():
    parser = argparse.ArgumentParser(description='ResNet18 224x224 training step benchmark')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    parser.add_argument('--output', type=Path, default=None, help='Optional JSON result path')
    args = parser.parse_args()
    if args.batch_size < 1 or args.image_size < 32 or args.warmup < 0 or args.steps < 1:
        parser.error('batch-size must be >=1, image-size >=32, warmup >=0, steps >=1')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise SystemExit('MPS is not available; run with --device cpu only if intended')
    device = torch.device(args.device)
    torch.manual_seed(42)

    model = resnet18(weights=None, num_classes=4).to(device)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)
    target = torch.randint(0, 4, (args.batch_size,), device=device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, target)
        loss.backward()
        optimizer.step()
        return loss

    print(f'Device: {device}, PyTorch: {torch.__version__}, platform: {platform.platform()}')
    print(f'Input: {(args.batch_size, 3, args.image_size, args.image_size)}, '
          f'warmup={args.warmup}, measured_steps={args.steps}')
    for _ in range(args.warmup):
        step()
        sync(device)

    durations = []
    for i in range(args.steps):
        sync(device)
        start = time.perf_counter()
        loss = step()
        sync(device)
        seconds = time.perf_counter() - start
        durations.append(seconds)
        print(f'  step {i+1}: {seconds:.3f}s, loss={loss.item():.4f}')

    result = {
        'torch': torch.__version__, 'device': str(device),
        'model': 'resnet18_random_init', 'image_size': args.image_size,
        'batch_size': args.batch_size, 'warmup_steps': args.warmup,
        'measured_steps': args.steps,
        'step_times_s': [round(v, 4) for v in durations],
        'mean_step_s': round(statistics.mean(durations), 4),
        'median_step_s': round(statistics.median(durations), 4),
        'images_per_second_mean': round(args.batch_size / statistics.mean(durations), 2),
    }
    if device.type == 'mps':
        result['mps_current_allocated_MiB'] = to_mib(torch.mps.current_allocated_memory())
        if hasattr(torch.mps, 'driver_allocated_memory'):
            result['mps_driver_allocated_MiB'] = to_mib(torch.mps.driver_allocated_memory())
    print('\n=== Summary ===')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
