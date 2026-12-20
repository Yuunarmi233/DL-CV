"""Read-only environment diagnostics + one small PyTorch training step.

Run within the Python environment selected in VS Code:
    python check_m4_pytorch.py

No downloads, installs, dataset modifications, or changes to installed packages.
"""
import importlib.metadata
import os
import platform
from pathlib import Path
import shutil
import sys
import tempfile
import time


def section(title):
    print(f"\n=== {title} ===", flush=True)


def version(distribution):
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"


section("System and interpreter")
print("OS:", platform.platform())
print("CPU architecture:", platform.machine())
print("Python:", sys.version.split()[0])
print("Interpreter:", sys.executable)
print("Virtual environment:", sys.prefix != sys.base_prefix)
free_gb = shutil.disk_usage(Path.cwd()).free / (1024 ** 3)
print(f"Free disk on current filesystem: {free_gb:.1f} GiB")

section("Packages")
for pkg in ("torch", "torchvision", "numpy", "pandas", "scikit-learn",
            "Pillow", "matplotlib", "tqdm", "opencv-python"):
    print(f"{pkg}: {version(pkg)}")

section("Backend and actual training step")
try:
    import torch
except Exception as exc:
    print("FAIL: Cannot import torch:", repr(exc))
    print("Install PyTorch in the intended environment before re-running.")
    sys.exit(0)

print("torch:", torch.__version__)
print("CUDA available (False is normal on Apple Silicon):", torch.cuda.is_available())
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Selected device:", device)

try:
    from torchvision import models
    from torch import nn
    torch.manual_seed(42)
    # Small enough for a smoke test, not a performance benchmark.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 4)
    model = model.to(device).train()
    x = torch.randn(2, 3, 64, 64, device=device)
    labels = torch.tensor([0, 1], dtype=torch.long, device=device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    start = time.perf_counter()
    optimizer.zero_grad()
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    gradient_ok = (model.conv1.weight.grad is not None and
                   torch.isfinite(model.conv1.weight.grad).all().item())
    optimizer.step()
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - start

    print("ResNet18 input:", tuple(x.shape))
    print("ResNet18 output:", tuple(logits.shape))
    print("Loss finite:", bool(torch.isfinite(loss).item()))
    print("Backward gradients finite:", bool(gradient_ok))
    print("Forward/backward/optimizer step: PASS")
    print(f"Smoke-test time (not an epoch benchmark): {elapsed:.2f}s")

    # Verify a plain state_dict checkpoint can be round-tripped.
    with tempfile.TemporaryDirectory() as directory:
        checkpoint_path = Path(directory) / "smoke_test.pth"
        torch.save({"net": model.state_dict(), "epoch": 0}, checkpoint_path)
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        print("Checkpoint save/load:",
              "PASS" if "net" in loaded else "FAIL")

    if device.type == "mps":
        allocated = torch.mps.current_allocated_memory() / (1024 ** 2)
        print(f"Current MPS allocated tensor memory: {allocated:.1f} MiB")
except Exception as exc:
    print("FAIL: Training smoke test:", type(exc).__name__, str(exc))
    print("Keep the exact error traceback when requesting troubleshooting.")
    import traceback
    traceback.print_exc()
