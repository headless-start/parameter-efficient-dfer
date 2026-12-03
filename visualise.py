import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PIL import Image

from checkpoint import atomic_json, file_sha256, read_checkpoint
from data import FERPlus, block_folds, build_transform, kmufed_datasets
from experiment import CLASS_NAMES, METHODS, reduction_factor
from methods import build_model, configure
from optim import resolve_device
from plot_results import LABELS, check_comparison, load_study, save, style
import matplotlib.pyplot as plt


FER_SAMPLES = (
    "fer0000178.png", "fer0017946.png", "fer0006580.png",
    "fer0000046.png", "fer0000158.png", "fer0000268.png",
)
METHOD_PANEL = ("full_ft", "adaptformer", "lora")


def select_images(root, dataset, samples_only=False):
    if dataset == "ferplus":
        split = FERPlus(root, "train" if samples_only else "test", None)
        groups = [[path for path, target in zip(split.paths, split.targets)
                   if int(target.argmax()) == label] for label in range(6)]
        selected = []
        for label, paths in enumerate(groups):
            name = FER_SAMPLES[label] if samples_only else None
            if name:
                matches = [path for path in paths if path.name == name]
                if len(matches) != 1:
                    raise ValueError(f"{name} is not retained as {CLASS_NAMES[label]}")
                selected.append(matches[0])
            else:
                ranked = sorted(paths, key=lambda path: (file_sha256(path), path.name))
                selected.append(ranked[0])
        return [selected]
    pattern = "01_*.jpg" if samples_only else "*.jpg"
    groups = [sorted(path for path in (root / name).glob(pattern)
                     if path.name.split("_", 1)[0].zfill(2) == "01")
              for name in CLASS_NAMES]
    if any(len(paths) < 3 for paths in groups):
        raise ValueError("driver 01 needs at least three frames in each class")
    if samples_only:
        indices = [np.linspace(0, len(paths) - 1, 3).round().astype(int)
                   for paths in groups]
        return [[paths[picks[row]] for paths, picks in zip(groups, indices)]
                for row in range(3)]
    return [[paths[len(paths) // 2] for paths in groups]]


def rgb_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255


def sample_grid(rows, out, dataset):
    figure, axes = plt.subplots(len(rows), 6, figsize=(7, 1.3 * len(rows)), squeeze=False)
    for row, paths in enumerate(rows):
        for col, path in enumerate(paths):
            axes[row, col].imshow(rgb_image(path))
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(CLASS_NAMES[col].capitalize())
    figure.tight_layout(pad=0.3)
    save(figure, out, f"{dataset}_samples")


def load_model(path, device, stage, recipe=None, fold=None, epoch=None):
    checkpoint = read_checkpoint(path, stage, recipe, fold, epoch)
    model = build_model(pretrained=False)
    recipe = checkpoint["recipe"]
    if recipe["stage"] == "kmufed":
        values = recipe["values"]
        model = configure(model, recipe["method"], rank=values.get("rank", 4),
                          reduction=reduction_factor(values.get("bottleneck", 64)))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def grad_rollout(model, x, discard_ratio=0.9):
    """Roll predicted-class attention gradients through every encoder block."""
    if not 0 <= discard_ratio < 1:
        raise ValueError("discard ratio must be in [0, 1)")
    attentions, gradients, hooks, fused_modes = {}, {}, [], []

    def capture(index):
        def hook(module, inputs, output):
            attentions[index] = output.detach()
            output.register_hook(lambda grad: gradients.__setitem__(index, grad.detach()))
        return hook

    try:
        for index, block in enumerate(model.blocks):
            fused_modes.append(block.attn.fused_attn)
            block.attn.fused_attn = False
            hooks.append(block.attn.attn_drop.register_forward_hook(capture(index)))
        model.zero_grad(set_to_none=True)
        # Frozen encoders still need an input gradient for the early blocks.
        logits = model(x.detach().requires_grad_(True))
        predicted = int(logits.argmax(1))
        confidence = float(logits.detach().softmax(1)[0, predicted])
        logits[0, predicted].backward()
    finally:
        for hook in hooks:
            hook.remove()
        for block, fused in zip(model.blocks, fused_modes):
            block.attn.fused_attn = fused

    if len(gradients) != len(model.blocks):
        raise RuntimeError("attention gradients are missing from an encoder block")
    eye = torch.eye(attentions[0].shape[-1], device=x.device)
    result = eye.clone()
    for index in range(len(model.blocks)):
        fused = (attentions[index] * gradients[index]).mean(1).clamp(min=0)[0]
        if not torch.isfinite(fused).all():
            raise ValueError(f"non-finite attention in block {index}")
        count = int(fused.numel() * discard_ratio)
        if count:
            fused = torch.where(fused < fused.flatten().kthvalue(count).values, 0, fused)
        attention = (fused + eye) / 2
        result = (attention / attention.sum(-1, keepdim=True)) @ result
    grid = model.patch_embed.grid_size
    patch = result[0, 1:].reshape(grid)
    if float(patch.max()) <= 0:
        raise ValueError("the rollout contains no attribution mass")
    patch = patch / patch.max()
    mask = F.interpolate(patch[None, None], size=x.shape[-2:], mode="bilinear",
                         align_corners=False)[0, 0].cpu().numpy()
    return predicted, confidence, mask


def overlay(rgb, mask):
    heat = plt.get_cmap("jet")(mask)[..., :3].astype(np.float32)
    image = heat + rgb
    return image / image.max()


def held_out_checkpoint(study, root, path):
    _, dataset = kmufed_datasets(root)
    index = [Path(name) for name, _ in dataset.samples].index(path)
    folds = [fold for fold, (_, test) in enumerate(block_folds(dataset.targets))
             if index in test]
    if len(folds) != 1:
        raise ValueError(f"{path.name} does not belong to exactly one held-out fold")
    fold = folds[0]
    identity = study["selected"]["config_id"]
    checkpoint = study["directory"] / "candidates" / identity / f"fold_{fold:02d}"
    return checkpoint / "best.ckpt", fold


def attention_panel(args, paths, device):
    methods = METHOD_PANEL if args.method_panel else [args.method]
    studies = ({method: load_study(args.runs, method) for method in methods}
               if args.dataset == "kmufed" else {})
    for study in studies.values():
        if Path(study["selected"]["recipe"]["data"]).resolve() != args.data.resolve():
            raise ValueError("attention data differs from the selected search's data")
    if args.method_panel:
        check_comparison(list(studies.values()))
        paths = [paths[CLASS_NAMES.index("disgust")]] * len(methods)
        figure, axes = plt.subplots(1, len(methods) + 1, figsize=(8, 2))
        axes[0].imshow(rgb_image(paths[0]))
        axes[0].set_title("Identical input")
        panels = axes[1:]
    else:
        figure, axes = plt.subplots(2, 6, figsize=(9, 3.4))
        for index, path in enumerate(paths):
            axes[0, index].imshow(rgb_image(path))
            axes[0, index].set_title(CLASS_NAMES[index].capitalize())
        panels = axes[1]
        methods = [args.method] * len(paths)

    records, masks, model, previous = [], [], None, None
    for axis, path, method in zip(panels, paths, methods):
        checkpoint, fold = ((args.checkpoint, None) if args.dataset == "ferplus"
                            else held_out_checkpoint(studies[method], args.data, path))
        if checkpoint != previous:
            del model
            record = studies[method]["selected"] if args.dataset == "kmufed" else None
            model = load_model(checkpoint, device, args.dataset,
                               recipe=record["recipe"] if record else None, fold=fold,
                               epoch=record["results"][fold]["best_epoch"] if record else None)
            previous = checkpoint
        with Image.open(path) as image:
            x = build_transform(False)(image.convert("RGB")).unsqueeze(0).to(device)
        predicted, confidence, mask = grad_rollout(model, x)
        axis.imshow(overlay(rgb_image(path), mask))
        axis.set_xlabel(f"Predicted: {CLASS_NAMES[predicted]}", fontsize=8)
        if args.method_panel:
            axis.set_title(LABELS[method])
        records.append({"image": path.relative_to(args.data).as_posix(),
                        "image_sha256": file_sha256(path), "method": method,
                        "fold": fold, "checkpoint_sha256": file_sha256(checkpoint),
                        "predicted": CLASS_NAMES[predicted], "confidence": confidence})
        masks.append(mask)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.subplots_adjust(left=0.02, right=0.94, top=0.86, bottom=0.17,
                           wspace=0.07, hspace=0.05)
    bar = figure.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="jet"),
                         ax=list(axes.flat), fraction=0.02, pad=0.02)
    bar.set_label("Normalized rollout", fontsize=8)
    stem = "attention_methods" if args.method_panel else f"attention_{args.dataset}"
    save(figure, args.out, stem)
    np.savez_compressed(args.out / f"{stem}_masks.npz", masks=np.stack(masks))
    atomic_json(args.out / f"{stem}.json", {
        "algorithm": "gradient-weighted attention rollout", "blocks": len(model.blocks),
        "discard_ratio": 0.9, "target": "predicted class", "examples": records,
    })


def main():
    parser = argparse.ArgumentParser(description="Draw dataset examples and attention panels")
    parser.add_argument("--dataset", choices=("ferplus", "kmufed"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--method", choices=METHODS, default="lora")
    parser.add_argument("--method-panel", action="store_true")
    parser.add_argument("--samples-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if args.method_panel and (args.dataset != "kmufed" or args.samples_only):
        parser.error("--method-panel requires KMU-FED attention")
    if args.dataset == "ferplus" and not args.samples_only and args.checkpoint is None:
        parser.error("FER+ attention requires --checkpoint")
    if args.dataset == "ferplus":
        args.method = "full_ft"
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    rows = select_images(args.data, args.dataset, args.samples_only)
    if args.samples_only:
        sample_grid(rows, args.out, args.dataset)
    else:
        attention_panel(args, rows[0], resolve_device(args.device))


if __name__ == "__main__":
    main()
