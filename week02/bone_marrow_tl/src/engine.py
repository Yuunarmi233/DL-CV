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


def validate_one_epoch(
    model,
    loader,
    loss_fn,
    device: torch.device,
    log_interval: int = 100,
) -> dict:
    """Evaluate an unchanged model on every validation sample.

    Returns mean cross-entropy loss, sample/batch counts, and class metrics.
    Does not run backward(), optimizer.step(), or save checkpoints.
    """
    from src.evaluator import classification_metrics

    model.eval()
    total_loss = 0.0
    total_samples = 0
    processed_batches = 0
    true_labels = []
    predicted_labels = []

    with torch.inference_mode():
        for batch_index, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = loss_fn(logits, labels)

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    f"Non-finite validation loss at batch {batch_index}: {loss.item()}"
                )

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            processed_batches += 1

            predictions = logits.argmax(dim=1)
            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(predictions.cpu().tolist())

            if log_interval > 0 and (
                batch_index == 1
                or batch_index % log_interval == 0
                or batch_index == len(loader)
            ):
                print(
                    f"Val batch {batch_index:3d}/{len(loader)} | "
                    f"running_mean_loss={total_loss / total_samples:.6f}",
                    flush=True,
                )

    if total_samples == 0:
        raise RuntimeError("The validation DataLoader yielded no samples")

    return {
        "mean_loss": total_loss / total_samples,
        "samples": total_samples,
        "batches": processed_batches,
        "metrics": classification_metrics(true_labels, predicted_labels),
    }