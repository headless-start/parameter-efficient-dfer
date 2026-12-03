import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.cuda.amp import autocast

from experiment import CLASS_NAMES


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp):
    model.eval()
    truth, predicted = [], []
    total_loss, total = 0.0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images).float()
        with autocast(enabled=amp):
            loss = criterion(model(images) if amp else logits, targets)
        labels = targets.argmax(1) if targets.ndim == 2 else targets
        truth.extend(labels.cpu().tolist())
        predicted.extend(logits.argmax(1).cpu().tolist())
        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    labels = list(range(len(CLASS_NAMES)))
    return {
        "loss": total_loss / total,
        "accuracy": float(accuracy_score(truth, predicted)),
        "uar": float(recall_score(truth, predicted, labels=labels,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, predicted, labels=labels,
                                       average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
        "n": total,
    }


def pooled_metrics(results):
    size = len(CLASS_NAMES)
    matrix = sum((np.asarray(row["metrics"]["confusion_matrix"], dtype=float)
                  for row in results), start=np.zeros((size, size)))
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = np.divide(np.diag(matrix), support,
                       out=np.zeros(size), where=support > 0)
    precision = np.divide(np.diag(matrix), predicted,
                          out=np.zeros(size), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(size), where=precision + recall > 0)
    total = matrix.sum()
    return {
        "accuracy": float(np.trace(matrix) / total),
        "uar": float(recall.mean()),
        "weighted_f1": float((f1 * support).sum() / total),
        "confusion_matrix": matrix.astype(int).tolist(),
        "n": int(total),
    }
