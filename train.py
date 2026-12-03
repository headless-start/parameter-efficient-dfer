import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Subset

from checkpoint import atomic_checkpoint, atomic_json, file_sha256
from checkpoint import load_training_state, prepare_output, read_json
from checkpoint import save_training_state
from checkpoint import read_checkpoint
from data import FERPlus, block_folds, build_transform, kmufed_datasets
from data import EpochSampler, SeededAugment, seed_worker, set_epoch, set_seed
from experiment import CLASS_NAMES, METHODS, RECIPE_VERSION, config_id, stage1_choice
from methods import build_model, configure, load_stage1, parameter_counts
from metrics import evaluate, pooled_metrics
from optim import build_optimizer, resolve_device, train_epoch


def make_loader(dataset, batch_size, workers, shuffle, seed, device):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=EpochSampler(dataset, seed) if shuffle else None,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
    )


def parse_folds(value):
    if value == "all":
        return list(range(10))
    folds = sorted({int(item) for item in value.split(",")})
    if not folds or any(fold < 0 or fold > 9 for fold in folds):
        raise ValueError("folds must be 'all' or comma-separated values from 0 to 9")
    return folds


def completed(output, name, recipe):
    path = output / name
    if not path.is_file() or not (output / "best.ckpt").is_file():
        return None
    result = read_json(path)
    if result.get("recipe") != recipe:
        raise ValueError(f"{path} belongs to a different training recipe")
    return result


def retained_epochs(history, tolerance=1.0e-4):
    # Keep all accuracy contenders; later UAR and loss ties still need their weights.
    maximum = max(row["val_accuracy"] for row in history)
    return {row["epoch"] for row in history
            if row["val_accuracy"] >= maximum - tolerance}


def ferplus_recipe(args, device):
    return {
        "version": RECIPE_VERSION,
        "stage": "ferplus",
        "data": str(Path(args.data).resolve()),
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "device": str(device),
        "amp": args.amp,
    }


def train_ferplus(args):
    device = resolve_device(args.device)
    amp = args.amp and device.type == "cuda"
    set_seed(args.seed)
    output = prepare_output(args.out, args.resume)
    recipe = ferplus_recipe(args, device)
    result = completed(output, "results.json", recipe) if args.resume else None
    if result is not None:
        print(f"complete: selected epoch {result['selected']['epoch']}")
        return

    retained = output / "retained"
    retained.mkdir(exist_ok=args.resume)
    # Data
    train_set = SeededAugment(FERPlus(args.data, "train", None), args.data,
                              build_transform(True), args.seed)
    val_set = FERPlus(args.data, "val", build_transform(False))
    train_loader = make_loader(train_set, args.batch_size, args.workers,
                               True, args.seed, device)
    val_loader = make_loader(val_set, args.batch_size, args.workers,
                             False, args.seed, device)
    # Model and optimizer
    model = build_model(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = build_optimizer(model, args.lr, args.epochs,
                                            len(train_loader))
    scaler = GradScaler(enabled=amp)
    state_path = output / "last.ckpt"
    history, first_epoch = [], 1

    # Load checkpoint.
    if args.resume:
        if not state_path.is_file():
            unexpected = [path for path in output.iterdir()
                          if path not in (retained, output / "last.ckpt.tmp")]
            unexpected += [path for path in retained.iterdir()
                           if path.name not in ("001.ckpt", "001.ckpt.tmp")]
            if unexpected:
                raise FileNotFoundError(f"no resumable checkpoint at {state_path}")
            for path in retained.iterdir():
                path.unlink()
            (output / "last.ckpt.tmp").unlink(missing_ok=True)
            print("no epoch had completed; restarting at epoch 1")
        else:
            state = load_training_state(
                state_path, model, optimizer, scheduler, scaler, recipe,
                train_loader.generator)
            history = state["history"]
            first_epoch = int(state["epoch"]) + 1
            missing = [epoch for epoch in retained_epochs(history)
                       if not (retained / f"{epoch:03d}.ckpt").is_file()]
            if missing:
                raise FileNotFoundError(f"missing retained checkpoints {missing}")
            print(f"resuming after epoch {first_epoch - 1} of {args.epochs}")

    # Training
    for epoch in range(first_epoch, args.epochs + 1):
        set_epoch(train_loader, epoch - 1)
        train_loss, updates = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device, amp)
        metrics = evaluate(model, val_loader, criterion, device, amp)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": metrics["loss"],
            "val_accuracy": metrics["accuracy"],
            "val_uar": metrics["uar"],
            "val_weighted_f1": metrics["weighted_f1"],
            "optimizer_updates": updates,
        }
        history.append(row)
        keep = retained_epochs(history)
        if epoch in keep:
            atomic_checkpoint(retained / f"{epoch:03d}.ckpt", {
                "model": model.state_dict(),
                "epoch": epoch,
                "class_names": CLASS_NAMES,
                "recipe": recipe,
            })
        save_training_state(
            state_path, model, optimizer, scheduler, scaler, epoch, history,
            recipe, best=stage1_choice(history),
            loader_generator=train_loader.generator)
        for checkpoint in retained.glob("*.ckpt"):
            if int(checkpoint.stem) not in keep:
                checkpoint.unlink()
        print(f"epoch {epoch:03d}  loss {train_loss:.4f}  "
              f"val {metrics['accuracy']:.4f}  uar {metrics['uar']:.4f}")

    if len(history) != args.epochs:
        raise RuntimeError(f"expected {args.epochs} epochs, found {len(history)}")
    selected = stage1_choice(history)
    source = retained / f"{selected['epoch']:03d}.ckpt"
    atomic_checkpoint(output / "best.ckpt",
                      torch.load(source, map_location="cpu", weights_only=False))
    atomic_json(output / "results.json", {
        "stage": "ferplus",
        "lr": args.lr,
        "selected": selected,
        "history": history,
        "parameters": parameter_counts(model),
        "recipe": recipe,
    })
    state_path.unlink(missing_ok=True)
    shutil.rmtree(retained)


def test_ferplus(args):
    device = resolve_device(args.device)
    amp = args.amp and device.type == "cuda"
    set_seed(args.seed)
    model = build_model(pretrained=False).to(device)
    checkpoint = read_checkpoint(args.checkpoint, "ferplus")
    model.load_state_dict(checkpoint["model"])
    dataset = FERPlus(args.data, "test", build_transform(False))
    loader = make_loader(dataset, args.batch_size, args.workers,
                         False, args.seed, device)
    result = evaluate(model, loader, nn.CrossEntropyLoss(), device, amp)
    result["checkpoint_sha256"] = file_sha256(args.checkpoint)
    atomic_json(args.out, result)


def kmufed_recipe(args, folds, checkpoint_hash, device):
    values = {"lr": args.lr}
    if args.method == "lora":
        values["rank"] = args.rank
    if args.method == "adaptformer":
        values["bottleneck"] = 768 // args.reduction_factor
    return {
        "version": RECIPE_VERSION,
        "stage": "kmufed",
        "data": str(Path(args.data).resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "method": args.method,
        "values": values,
        "folds": folds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "device": str(device),
        "amp": args.amp,
    }


def completed_fold(directory, recipe, fold):
    path = directory / "results.json"
    if not path.is_file() or not (directory / "best.ckpt").is_file():
        return None
    result = read_json(path)
    if result.get("recipe") != recipe or result.get("fold") != fold:
        raise ValueError(f"{path} belongs to a different fold or recipe")
    return result


def train_fold(args, output, fold, folds, train_set, test_set, device,
               checkpoint_hash):
    directory = output / f"fold_{fold:02d}"
    directory.mkdir(exist_ok=args.resume)
    recipe = kmufed_recipe(args, folds, checkpoint_hash, device)
    reused = completed_fold(directory, recipe, fold) if args.resume else None
    if reused is not None:
        print(f"fold {fold:02d} already complete")
        return reused

    seed = args.seed + fold
    set_seed(seed)
    # Data for this fold
    train_indices, test_indices = block_folds(train_set.targets)[fold]
    train_loader = make_loader(Subset(train_set, train_indices), args.batch_size,
                               args.workers, True, seed, device)
    test_loader = make_loader(Subset(test_set, test_indices), args.batch_size,
                              args.workers, False, seed, device)
    # Model and adaptation method
    model = load_stage1(args.checkpoint)
    model = configure(model, args.method, rank=args.rank,
                      reduction=args.reduction_factor).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = build_optimizer(model, args.lr, args.epochs,
                                            len(train_loader))
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")
    state_path = directory / "last.ckpt"
    history, best, first_epoch = [], None, 1

    if args.resume and state_path.is_file():
        state = load_training_state(
            state_path, model, optimizer, scheduler, scaler, recipe,
            train_loader.generator, fold=fold)
        history = state["history"]
        best = state["best"]
        first_epoch = int(state["epoch"]) + 1
        if best is not None and not (directory / "best.ckpt").is_file():
            raise FileNotFoundError(f"missing best checkpoint for fold {fold}")
        print(f"fold {fold:02d} resuming after epoch {first_epoch - 1}")
    elif args.resume:
        unexpected = [path for path in directory.iterdir()
                      if path.name not in ("best.ckpt", "best.ckpt.tmp", "last.ckpt.tmp")]
        if unexpected:
            raise RuntimeError(f"{directory} is incomplete and has no last.ckpt")
        if (directory / "best.ckpt").exists():
            print(f"fold {fold:02d} stopped before its first epoch was committed")

    for epoch in range(first_epoch, args.epochs + 1):
        set_epoch(train_loader, epoch - 1, fold)
        train_loss, updates = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            device, args.amp and device.type == "cuda")
        metrics = evaluate(model, test_loader, criterion, device,
                           args.amp and device.type == "cuda")
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "optimizer_updates": updates,
            **metrics,
        }
        history.append(row)
        if best is None or row["accuracy"] > best["accuracy"]:
            # An equal held-out accuracy keeps the earlier checkpoint.
            best = row
            atomic_checkpoint(directory / "best.ckpt", {
                "model": model.state_dict(),
                "epoch": epoch,
                "fold": fold,
                "method": args.method,
                "class_names": CLASS_NAMES,
                "recipe": recipe,
            })
        save_training_state(
            state_path, model, optimizer, scheduler, scaler, epoch, history,
            recipe, best=best, loader_generator=train_loader.generator, fold=fold)
        print(f"fold {fold:02d}  epoch {epoch:02d}  loss {train_loss:.4f}  "
              f"held-out {metrics['accuracy']:.4f}")

    if len(history) != args.epochs:
        raise RuntimeError(f"fold {fold}: expected {args.epochs} epochs")
    checkpoint = read_checkpoint(directory / "best.ckpt", "kmufed", recipe,
                                 fold=fold, epoch=best["epoch"])
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate(model, test_loader, criterion, device,
                       args.amp and device.type == "cuda")
    result = {
        "fold": fold,
        "best_epoch": checkpoint["epoch"],
        "metrics": metrics,
        "history": history,
        "recipe": recipe,
    }
    atomic_json(directory / "results.json", result)
    state_path.unlink(missing_ok=True)
    return result


def train_kmufed(args):
    device = resolve_device(args.device)
    folds = parse_folds(args.folds)
    checkpoint_hash = file_sha256(args.checkpoint)
    recipe = kmufed_recipe(args, folds, checkpoint_hash, device)
    output = prepare_output(args.out, args.resume)
    if args.resume and (output / "summary.json").is_file():
        summary = read_json(output / "summary.json")
        if summary.get("recipe") != recipe:
            raise ValueError("summary.json belongs to a different training recipe")
        missing = [fold for fold in folds
                   if completed_fold(output / f"fold_{fold:02d}", recipe, fold) is None]
        if missing:
            raise FileNotFoundError(f"summary.json exists but folds {missing} are missing")
        print(f"complete: mean accuracy {summary['mean_accuracy']:.4f}")
        return

    train_set, test_set = kmufed_datasets(args.data, args.seed)
    fold_results = [
        train_fold(args, output, fold, folds, train_set, test_set, device,
                   checkpoint_hash)
        for fold in folds
    ]
    accuracies = [row["metrics"]["accuracy"] for row in fold_results]
    values = recipe["values"]
    model = load_stage1(args.checkpoint)
    model = configure(model, args.method, rank=args.rank,
                      reduction=args.reduction_factor)
    summary = {
        "stage": "kmufed",
        "method": args.method,
        "config_id": config_id(args.method, values),
        "values": values,
        "folds": folds,
        "mean_accuracy": float(np.mean(accuracies)),
        "sample_std": float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else None,
        "pooled": pooled_metrics(fold_results),
        "parameters": parameter_counts(model),
        "results": fold_results,
        "recipe": recipe,
    }
    atomic_json(output / "summary.json", summary)


def parser():
    root = argparse.ArgumentParser(description="Train the two-stage DFER study")
    sub = root.add_subparsers(dest="stage", required=True)

    def common(command, epochs):
        command.add_argument("--data", required=True)
        command.add_argument("--out", required=True)
        command.add_argument("--lr", required=True, type=float)
        command.add_argument("--epochs", type=int, default=epochs)
        command.add_argument("--batch-size", type=int, default=32)
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--device", choices=("auto", "cuda", "cpu"),
                             default="auto")
        command.add_argument("--amp", action=argparse.BooleanOptionalAction,
                             default=True)
        command.add_argument("--resume", action="store_true")

    ferplus = sub.add_parser("ferplus", help="train one Stage-1 learning rate")
    common(ferplus, 120)
    ferplus.set_defaults(function=train_ferplus)

    ferplus_test = sub.add_parser("ferplus-test", help="test the selected checkpoint")
    ferplus_test.add_argument("--data", required=True)
    ferplus_test.add_argument("--checkpoint", required=True)
    ferplus_test.add_argument("--out", required=True)
    ferplus_test.add_argument("--batch-size", type=int, default=32)
    ferplus_test.add_argument("--workers", type=int, default=4)
    ferplus_test.add_argument("--seed", type=int, default=42)
    ferplus_test.add_argument("--device", choices=("auto", "cuda", "cpu"),
                              default="auto")
    ferplus_test.add_argument("--amp", action=argparse.BooleanOptionalAction,
                              default=True)
    ferplus_test.set_defaults(function=test_ferplus)

    kmufed = sub.add_parser("kmufed", help="train one Stage-2 candidate")
    common(kmufed, 60)
    kmufed.add_argument("--checkpoint", required=True)
    kmufed.add_argument("--method", required=True, choices=METHODS)
    kmufed.add_argument("--rank", type=int, default=4)
    kmufed.add_argument("--reduction-factor", type=int, default=12)
    kmufed.add_argument("--folds", default="all")
    kmufed.set_defaults(function=train_kmufed)
    return root


if __name__ == "__main__":
    arguments = parser().parse_args()
    arguments.function(arguments)
