"""Reusable training loop for the bone marrow classification project.

Stage 03-03 only: train the model for one complete epoch.
Validation, test metrics, checkpointing, and scheduling are separate stages.
"""

import torch


def train_one_epoch(
    model,
    loader,
    loss_fn,
    optimizer,
    device: torch.device,
    log_interval: int = 100,
) -> dict:
    """Visit every training batch once and return sample-weighted mean loss.

    Returns:
        {'mean_loss': float, 'samples': int, 'batches': int}
    """
    model.train()

    total_loss = 0.0
    total_samples = 0
    total_batches = len(loader)
    processed_batches = 0

    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at batch {batch_index}: {loss.item()}")

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        batch_loss = loss.item()
        total_loss += batch_loss * batch_size
        total_samples += batch_size
        processed_batches += 1

        if log_interval > 0 and (
            batch_index == 1
            or batch_index % log_interval == 0
            or batch_index == total_batches
        ):
            mean_so_far = total_loss / total_samples
            print(
                f"Batch {batch_index:4d}/{total_batches} | "
                f"batch_loss={batch_loss:.6f} | "
                f"running_mean_loss={mean_so_far:.6f}"
            )

    if total_samples == 0:
        raise RuntimeError("The training DataLoader yielded no samples")

    return {
        "mean_loss": total_loss / total_samples,
        "samples": total_samples,
        "batches": processed_batches,
    }
