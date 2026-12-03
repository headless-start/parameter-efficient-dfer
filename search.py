import argparse
import subprocess
import sys
from pathlib import Path

import torch

from checkpoint import atomic_checkpoint, atomic_json, file_sha256
from checkpoint import prepare_output, read_json
from experiment import METHODS, RECIPE_VERSION, SEARCH_SPACES, STAGE1_LRS
from experiment import candidate_values, capacity_values, config_id
from experiment import learning_rate_choice, reduction_factor
from experiment import stage1_choice, stage2_choice
from optim import resolve_device


TRAIN = Path(__file__).with_name("train.py")


def save_selection(path, record):
    if path.exists():
        if read_json(path) != record:
            raise ValueError("selection.json disagrees with the completed candidates")
    else:
        atomic_json(path, record)


def install_search(path, resume, recipe):
    output = prepare_output(path, resume)
    manifest = output / "search.json"
    if resume:
        if not manifest.is_file():
            raise FileNotFoundError(f"cannot identify the search in {output}")
        if read_json(manifest) != recipe:
            raise ValueError(f"{output} was created by a different search recipe")
    else:
        atomic_json(manifest, recipe)
    return output


def training_args(args):
    values = [
        "--data", str(Path(args.data).resolve()),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--workers", str(args.workers),
        "--seed", str(args.seed),
        "--device", args.device,
        "--amp" if args.amp else "--no-amp",
    ]
    return values


def run_command(command):
    print(" ".join(str(value) for value in command))
    subprocess.run(command, check=True)


def run_stage1_candidate(args, output, lr):
    directory = output / "candidates" / f"lr{lr:.1e}"
    command = [
        sys.executable, str(TRAIN), "ferplus",
        *training_args(args),
        "--lr", str(lr),
        "--out", str(directory),
    ]
    if directory.exists():
        command.append("--resume")
    run_command(command)
    return read_json(directory / "results.json")


def search_ferplus(args):
    args.device = str(resolve_device(args.device))
    recipe = {
        "version": RECIPE_VERSION,
        "stage": "ferplus_search",
        "data": str(Path(args.data).resolve()),
        "learning_rates": list(STAGE1_LRS),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "device": args.device,
        "amp": args.amp,
    }
    output = install_search(args.out, args.resume, recipe)
    (output / "candidates").mkdir(exist_ok=True)
    # Select the learning rate on the validation split.
    results = [run_stage1_candidate(args, output, lr) for lr in STAGE1_LRS]
    choices = [{**result["selected"], "lr": result["lr"]} for result in results]
    selected = stage1_choice(choices, tie_key="lr")
    source = output / "candidates" / f"lr{selected['lr']:.1e}" / "best.ckpt"
    atomic_checkpoint(output / "best.ckpt",
                      torch.load(source, map_location="cpu", weights_only=False))
    save_selection(output / "selection.json", {
        "stage": "ferplus_search",
        "candidates": choices,
        "selected": selected,
        "recipe": recipe,
    })
    print(f"selected lr={selected['lr']:.1e}, epoch={selected['epoch']}")


def stage2_recipe(args):
    space = SEARCH_SPACES[args.method]
    return {
        "version": RECIPE_VERSION,
        "stage": "kmufed_search",
        "data": str(Path(args.data).resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "method": args.method,
        "learning_rates": list(space["learning_rates"]),
        "reference": space["reference"],
        "capacities": (list(space["capacities"])
                       if space["capacities"] is not None else None),
        "folds": args.folds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "device": args.device,
        "amp": args.amp,
    }


def value_args(method, values):
    result = ["--lr", str(values["lr"])]
    if method == "lora":
        result += ["--rank", str(values["rank"])]
    if method == "adaptformer":
        result += ["--reduction-factor", str(reduction_factor(values["bottleneck"]))]
    return result


def run_stage2_candidate(args, output, values):
    identity = config_id(args.method, values)
    directory = output / "candidates" / identity
    command = [
        sys.executable, str(TRAIN), "kmufed",
        *training_args(args),
        "--checkpoint", str(Path(args.checkpoint).resolve()),
        "--method", args.method,
        "--folds", args.folds,
        *value_args(args.method, values),
        "--out", str(directory),
    ]
    if directory.exists():
        command.append("--resume")
    run_command(command)
    return read_json(directory / "summary.json")


def search_kmufed(args):
    args.device = str(resolve_device(args.device))
    recipe = stage2_recipe(args)
    output = install_search(args.out, args.resume, recipe)
    (output / "candidates").mkdir(exist_ok=True)
    # Learning-rate search at the reference capacity
    lr_values = candidate_values(args.method)
    lr_results = [run_stage2_candidate(args, output, values) for values in lr_values]
    selected_lr_result = learning_rate_choice(lr_results)
    selected_lr = selected_lr_result["values"]["lr"]
    # Capacity search at the selected learning rate
    extra_values = capacity_values(args.method, selected_lr)
    extra_results = [run_stage2_candidate(args, output, values)
                     for values in extra_values]
    capacity_results = [selected_lr_result, *extra_results]
    capacities = SEARCH_SPACES[args.method]["capacities"]
    if capacities is not None:
        axis = "rank" if args.method == "lora" else "bottleneck"
        by_capacity = {result["values"][axis]: result for result in capacity_results}
        capacity_results = [by_capacity[value] for value in capacities]
    selected = stage2_choice(capacity_results)
    all_results = [*lr_results, *extra_results]
    save_selection(output / "selection.json", {
        "stage": "kmufed_search",
        "method": args.method,
        "learning_rate_candidates": [
            {"config_id": result["config_id"],
             "values": result["values"],
             "mean_accuracy": result["mean_accuracy"],
             "parameters": result["parameters"]}
            for result in lr_results
        ],
        "selected_learning_rate": selected_lr,
        "tied_learning_rates": sorted(
            result["values"]["lr"] for result in lr_results
            if result["mean_accuracy"] == selected_lr_result["mean_accuracy"]),
        "capacity_candidates": [
            {"config_id": result["config_id"],
             "values": result["values"],
             "mean_accuracy": result["mean_accuracy"],
             "parameters": result["parameters"]}
            for result in capacity_results
        ],
        "selected": {
            "config_id": selected["config_id"],
            "values": selected["values"],
            "mean_accuracy": selected["mean_accuracy"],
            "sample_std": selected["sample_std"],
            "parameters": selected["parameters"],
        },
        "candidate_count": len(all_results),
        "tied_configurations": sorted(
            result["config_id"] for result in capacity_results
            if result["mean_accuracy"] == selected["mean_accuracy"]),
        "comparison_eligible": args.folds == "all" and args.epochs == 60,
        "recipe": recipe,
    })
    print(f"selected {selected['config_id']} at {selected['mean_accuracy']:.4f}")


def parser():
    root = argparse.ArgumentParser(description="Run the declared DFER searches")
    sub = root.add_subparsers(dest="stage", required=True)

    def common(command, epochs):
        command.add_argument("--data", required=True)
        command.add_argument("--out", required=True)
        command.add_argument("--epochs", type=int, default=epochs)
        command.add_argument("--batch-size", type=int, default=32)
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--device", choices=("auto", "cuda", "cpu"),
                             default="auto")
        command.add_argument("--amp", action=argparse.BooleanOptionalAction,
                             default=True)
        command.add_argument("--resume", action="store_true")

    ferplus = sub.add_parser("ferplus", help="run all Stage-1 learning rates")
    common(ferplus, 120)
    ferplus.set_defaults(function=search_ferplus)

    kmufed = sub.add_parser("kmufed", help="run one method's Stage-2 search")
    common(kmufed, 60)
    kmufed.add_argument("--checkpoint", required=True)
    kmufed.add_argument("--method", required=True, choices=METHODS)
    kmufed.add_argument("--folds", default="all")
    kmufed.set_defaults(function=search_kmufed)
    return root


if __name__ == "__main__":
    arguments = parser().parse_args()
    arguments.function(arguments)
