import math

import torch
from torch.cuda.amp import autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def build_optimizer(model, lr, epochs, steps_per_epoch):
    skip = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if name in skip or parameter.ndim <= 1 else decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": 0.05},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    optimizer = AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1.0e-8)
    total = epochs * steps_per_epoch
    warmup = max(1, 2 * steps_per_epoch)
    minimum = 1.0e-7 / lr

    def schedule(step):
        if step < warmup:
            return 0.01 + 0.99 * step / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return optimizer, LambdaLR(optimizer, schedule)


def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, amp):
    model.train()
    total_loss, total, updates = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=amp):
            loss = criterion(model(images), targets)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        scaler.scale(loss).backward()
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # Advance the schedule only when the optimizer updated the weights.
        if scaler.get_scale() >= previous_scale:
            scheduler.step()
            updates += 1
        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    return total_loss / total, updates
