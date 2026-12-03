import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from experiment import CLASS_NAMES


SCHEMA_VERSION = 1


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(temporary, "wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_json(path):
    return json.loads(Path(path).read_text())


def read_checkpoint(path, stage, recipe=None, fold=None, epoch=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if (checkpoint.get("recipe", {}).get("stage") != stage
            or checkpoint.get("class_names") != CLASS_NAMES):
        raise ValueError(f"{path} has the wrong stage or class order")
    if recipe is not None and checkpoint["recipe"] != recipe:
        raise ValueError(f"{path} belongs to a different training recipe")
    if fold is not None and checkpoint.get("fold") != fold:
        raise ValueError(f"{path} belongs to a different fold")
    if epoch is not None and checkpoint.get("epoch") != epoch:
        raise ValueError(f"{path} belongs to a different epoch")
    return checkpoint


def prepare_output(path, resume):
    path = Path(path)
    if resume:
        if not path.is_dir():
            raise FileNotFoundError(f"cannot resume missing output directory {path}")
    else:
        path.mkdir(parents=True, exist_ok=False)
    return path


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_training_state(path, model, optimizer, scheduler, scaler, epoch,
                        history, recipe, best=None, loader_generator=None, fold=None):
    atomic_checkpoint(path, {
        "schema_version": SCHEMA_VERSION,
        "epoch": epoch,
        "fold": fold,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "history": history,
        "best": best,
        "recipe": recipe,
        "rng": rng_state(),
        "loader_rng": (loader_generator.get_state()
                       if loader_generator is not None else None),
    })


def load_training_state(path, model, optimizer, scheduler, scaler, recipe,
                        loader_generator=None, fold=None):
    device = next(model.parameters()).device
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported checkpoint schema in {path}")
    if state.get("recipe") != recipe:
        raise ValueError(f"{path} was created by a different training recipe")
    if state.get("fold") != fold:
        raise ValueError(f"{path} belongs to a different fold")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"])
    if loader_generator is not None and state.get("loader_rng") is not None:
        loader_generator.set_state(state["loader_rng"].cpu())
    return state
