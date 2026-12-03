import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment import CLASS_NAMES, METHODS, SEARCH_SPACES, STAGE1_LRS, reduction_factor
from experiment import candidate_values, capacity_values, config_id
from experiment import comparison_recipe
from experiment import learning_rate_choice, stage1_choice, stage2_choice
from metrics import pooled_metrics


LABELS = {
    "full_ft": "Full fine-tuning",
    "linear_probe": "Linear probe",
    "adaptformer": "AdaptFormer",
    "lora": "LoRA",
}
COLORS = {
    "full_ft": "#4c78a8",
    "linear_probe": "#f58518",
    "adaptformer": "#54a24b",
    "lora": "#e45756",
}
MARKERS = dict(zip(METHODS, ("o", "s", "^", "D")))
LINES = dict(zip(METHODS, ("-", "--", "-.", ":")))
STABLE_PEAK = 0.01


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def candidate(directory, identity):
    """Recompute a candidate from its ten matching fold records."""
    root = directory / "candidates" / identity
    summary = read_json(root / "summary.json")
    if (summary.get("config_id") != identity
            or config_id(summary["method"], summary["values"]) != identity):
        raise ValueError(f"configuration mismatch in {identity}")
    if summary.get("folds") != list(range(10)):
        raise ValueError(f"{identity} must contain all ten folds")
    recipe = summary["recipe"]
    if (recipe["stage"] != "kmufed" or recipe["method"] != summary["method"]
            or recipe["values"] != summary["values"]
            or recipe["folds"] != summary["folds"] or recipe["epochs"] != 60):
        raise ValueError(f"{identity}: summary disagrees with its training recipe")
    results = [read_json(root / f"fold_{fold:02d}" / "results.json")
               for fold in summary["folds"]]
    for fold, result in enumerate(results):
        if (result["fold"] != fold
                or [row["epoch"] for row in result["history"]] != list(range(1, 61))):
            raise ValueError(f"{identity}: fold {fold} is incomplete")
        if result.get("recipe") != recipe:
            raise ValueError(f"{identity}: fold {fold} uses a different training recipe")
        history_accuracy = np.asarray([row["accuracy"] for row in result["history"]])
        if (not np.isfinite(history_accuracy).all()
                or ((history_accuracy < 0) | (history_accuracy > 1)).any()):
            raise ValueError(f"{identity}: invalid accuracy history in fold {fold}")
        best_index = int(history_accuracy.argmax())
        if result["best_epoch"] != result["history"][best_index]["epoch"]:
            raise ValueError(f"{identity}: retained epoch disagrees with fold {fold} history")
        counts = np.asarray(result["metrics"]["confusion_matrix"])
        if (counts.shape != (6, 6) or not np.isfinite(counts).all() or (counts < 0).any()
                or not np.equal(counts, counts.astype(int)).all()
                or not np.array_equal(counts.sum(axis=1), [19, 12, 20, 21, 18, 20])
                or counts.sum() != result["metrics"]["n"]):
            raise ValueError(f"{identity}: invalid counts in fold {fold}")
        result["metrics"].update(pooled_metrics([result]))
        if not np.isclose(result["metrics"]["accuracy"], history_accuracy[best_index],
                          rtol=0, atol=1e-12):
            raise ValueError(f"{identity}: retained counts disagree with fold {fold} history")
    accuracies = [row["metrics"]["accuracy"] for row in results]
    summary.update(results=results, pooled=pooled_metrics(results),
                   mean_accuracy=float(np.mean(accuracies)),
                   sample_std=float(np.std(accuracies, ddof=1)))
    return summary


def load_study(runs, method):
    directory = runs / f"{method}_search"
    selection = read_json(directory / "selection.json")
    if selection.get("stage") != "kmufed_search" or selection.get("method") != method:
        raise ValueError(f"{directory} is not the {method} search")
    lr_records = [candidate(directory, config_id(method, values))
                  for values in candidate_values(method)]
    lr_choice = learning_rate_choice(lr_records)
    chosen_lr = lr_choice["values"]["lr"]
    capacities = [lr_choice, *[candidate(directory, config_id(method, values))
                               for values in capacity_values(method, chosen_lr)]]
    expected = comparison_recipe(selection["recipe"])
    if any(comparison_recipe(row["recipe"]) != expected
           for row in [*lr_records, *capacities]):
        raise ValueError(f"{directory}: candidates use different training recipes")
    selected = stage2_choice(capacities)
    if (selection["selected_learning_rate"] != chosen_lr
            or selection["selected"]["config_id"] != selected["config_id"]):
        raise ValueError(f"{directory}: selection disagrees with the fold counts")
    if selected.get("method") != method:
        raise ValueError(f"selected summary in {directory} has the wrong method")
    if selected.get("folds") != list(range(10)):
        raise ValueError(f"{method} must contain all ten folds")
    if len(selected.get("results", [])) != 10:
        raise ValueError(f"{method} must contain ten fold results")
    return {"method": method, "directory": directory,
            "selection": selection, "selected": selected,
            "learning_rates": lr_records, "capacities": capacities}


def check_comparison(studies):
    recipes = [comparison_recipe(study["selected"]["recipe"]) for study in studies]
    if any(recipe != recipes[0] for recipe in recipes):
        raise ValueError("the searches use different training recipes")


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def save(figure, out, stem):
    figure.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(out / f"{stem}.png", bbox_inches="tight")
    plt.close(figure)


def fold_accuracy(studies, out):
    figure, axis = plt.subplots(figsize=(7.0, 4.1))
    folds = np.arange(1, 11)
    for study in studies:
        method = study["method"]
        results = sorted(study["selected"]["results"], key=lambda row: row["fold"])
        values = [100.0 * row["metrics"]["accuracy"] for row in results]
        axis.plot(folds, values, marker=MARKERS[method], linestyle=LINES[method],
                  linewidth=1.7, markersize=4,
                  label=LABELS[method], color=COLORS[method])
    axis.set(xlabel="Held-out fold", ylabel="Accuracy (%)", xticks=folds)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=2, frameon=False)
    figure.tight_layout()
    save(figure, out, "stage2_fold_accuracy")


def learning_rate(studies, out):
    figure, axis = plt.subplots(figsize=(7.0, 4.1))
    for study in studies:
        method = study["method"]
        records = []
        for summary in study["learning_rates"]:
            records.append((summary["values"]["lr"], summary["mean_accuracy"]))
        records.sort()
        axis.plot([row[0] for row in records], [100.0 * row[1] for row in records],
                  marker=MARKERS[method], linestyle=LINES[method],
                  linewidth=1.7, markersize=4, label=LABELS[method],
                  color=COLORS[method])
        selected_lr = study["selection"]["selected_learning_rate"]
        selected_y = next(value for lr, value in records if lr == selected_lr)
        axis.scatter(selected_lr, 100.0 * selected_y, s=70, marker="*",
                     color=COLORS[method], edgecolor="black", linewidth=0.5,
                     zorder=4)
    axis.set_xscale("log")
    axis.set(xlabel="Learning rate", ylabel="Mean held-out accuracy (%)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=2, frameon=False)
    figure.tight_layout()
    save(figure, out, "stage2_learning_rate_sensitivity")


def capacity(studies, out):
    selected = [study for study in studies
                if study["method"] in {"lora", "adaptformer"}]
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for axis, study in zip(axes, selected):
        method = study["method"]
        key = "rank" if method == "lora" else "bottleneck"
        records = []
        coordinate = int if method == "lora" else reduction_factor
        for summary in study["capacities"]:
            records.append((coordinate(summary["values"][key]), summary["mean_accuracy"]))
        records.sort()
        axis.plot([row[0] for row in records], [100.0 * row[1] for row in records],
                  marker="o", linewidth=1.7, color=COLORS[method])
        chosen = coordinate(study["selected"]["values"][key])
        selected_y = next(score for value, score in records if value == chosen)
        axis.scatter(chosen, 100.0 * selected_y, s=75, marker="*",
                     color=COLORS[method], edgecolor="black", linewidth=0.5,
                     zorder=4)
        reference = coordinate(SEARCH_SPACES[method]["reference"][key])
        reference_y = next(score for value, score in records if value == reference)
        axis.scatter(reference, 100.0 * reference_y, s=135, facecolors="none",
                     edgecolors=COLORS[method], linewidth=1, zorder=3)
        rate = study["selection"]["selected_learning_rate"]
        axis.set_title(f"{LABELS[method]} (lr {rate:.0e})")
        axis.set_xlabel("Rank" if method == "lora" else r"Reduction factor $\rho$")
        if method == "adaptformer":
            axis.set_xscale("log")
        axis.set_ylabel("Mean held-out accuracy (%)")
        axis.set_xticks([row[0] for row in records])
        axis.set_xticklabels([str(row[0]) for row in records])
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    save(figure, out, "stage2_capacity_sensitivity")


def metric_overview(studies, out):
    names = ["accuracy", "weighted_f1"]
    labels = ["Accuracy/WAR", "Weighted F1"]
    x = np.arange(len(studies))
    width = 0.23
    figure, axis = plt.subplots(figsize=(7.0, 4.1))
    for index, (name, label) in enumerate(zip(names, labels)):
        values = [100.0 * study["selected"]["pooled"][name] for study in studies]
        axis.bar(x + (index - (len(names) - 1) / 2) * width, values, width, label=label)
    axis.set_xticks(x, [LABELS[study["method"]] for study in studies], rotation=18,
                    ha="right")
    axis.set_ylabel("Pooled score (%)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=len(names), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout()
    save(figure, out, "stage2_metric_overview")


def class_recall(studies, out):
    x = np.arange(len(CLASS_NAMES))
    width = 0.15
    figure, axis = plt.subplots(figsize=(7.0, 4.2))
    for index, study in enumerate(studies):
        matrix = np.asarray(study["selected"]["pooled"]["confusion_matrix"],
                            dtype=float)
        support = matrix.sum(axis=1)
        recall = np.divide(np.diag(matrix), support, out=np.zeros_like(support),
                           where=support > 0)
        offset = (index - (len(studies) - 1) / 2) * width
        axis.bar(x + offset, 100.0 * recall, width, label=LABELS[study["method"]],
                 color=COLORS[study["method"]])
    axis.set_xticks(x, [name.capitalize() for name in CLASS_NAMES])
    axis.set_ylabel("Pooled recall (%)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout()
    save(figure, out, "stage2_per_class_recall")


def parameter_efficiency(studies, out):
    figure, axis = plt.subplots(figsize=(7.0, 4.2))
    for study in studies:
        method = study["method"]
        summary = study["selected"]
        x = summary["parameters"]["trainable"]
        y = 100.0 * summary["mean_accuracy"]
        axis.scatter(x, y, s=65, color=COLORS[method], label=LABELS[method],
                     marker=MARKERS[method], edgecolor="white", linewidth=0.7)
    axis.set_xscale("log")
    axis.set(xlabel="Trainable parameters (log scale)",
             ylabel="Ten-fold mean accuracy (%)")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    save(figure, out, "stage2_parameter_efficiency")


def confusion_matrices(studies, out):
    figure, axes = plt.subplots(2, 2, figsize=(7.0, 6.2))
    maximum = max(np.asarray(study["selected"]["pooled"]["confusion_matrix"])
                  .sum(axis=1).max() for study in studies)
    image = None
    rows = []
    for axis, study in zip(axes.flat, studies):
        method = study["method"]
        pooled = study["selected"]["pooled"]
        counts = np.asarray(pooled["confusion_matrix"], dtype=int)
        support = counts.sum(axis=1)
        rates = np.divide(counts, support[:, None], out=np.zeros_like(counts, dtype=float),
                          where=support[:, None] > 0)
        image = axis.imshow(counts, cmap="Blues", vmin=0, vmax=maximum)
        names = [name.capitalize() for name in CLASS_NAMES]
        axis.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
        axis.set_yticks(range(len(names)), names, fontsize=7)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Ground truth")
        axis.set_title(f"{LABELS[method]}  ({100.0 * pooled['accuracy']:.2f}%)")
        for true in range(len(names)):
            for predicted in range(len(names)):
                rate = rates[true, predicted]
                count = int(counts[true, predicted])
                color = "white" if count >= 0.55 * maximum else "#222222"
                axis.text(predicted, true, str(count), ha="center", va="center",
                          fontsize=6.8, color=color)
                rows.append((method, CLASS_NAMES[true], CLASS_NAMES[predicted],
                             int(counts[true, predicted]), float(rate)))
    figure.subplots_adjust(left=0.07, right=0.92, top=0.91, bottom=0.09,
                           wspace=0.42, hspace=0.48)
    if image is not None:
        bar = figure.colorbar(image, ax=list(axes.flat), fraction=0.025, pad=0.02)
        bar.set_label("Count")
    figure.suptitle("Pooled out-of-fold confusion matrices", fontsize=11)
    save(figure, out, "stage2_confusion_matrices")
    with open(out / "stage2_confusion_counts.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "true_class", "predicted_class", "count",
                         "row_normalized_share"])
        writer.writerows(rows)


def write_table(out, name, rows):
    with open(out / f"{name}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def result_tables(studies, out):
    baseline = next(study["selected"] for study in studies if study["method"] == "full_ft")
    comparison, candidates, folds, classes = [], [], [], []
    for study in studies:
        method, selected = study["method"], study["selected"]
        records = {row["config_id"]: row
                   for row in [*study["learning_rates"], *study["capacities"]]}
        lr_ids = {row["config_id"] for row in study["learning_rates"]}
        capacity_ids = ({row["config_id"] for row in study["capacities"]}
                        if SEARCH_SPACES[method]["capacities"] else set())
        for identity, record in records.items():
            values, params = record["values"], record["parameters"]
            row = {
                "method": method, "config_id": identity, "lr": values["lr"],
                "rank": values.get("rank", ""),
                "reduction_factor": (reduction_factor(values["bottleneck"])
                                     if "bottleneck" in values else ""),
                "accuracy_mean_pct": 100 * record["mean_accuracy"],
                "accuracy_fold_sd_pct": 100 * record["sample_std"],
                "weighted_f1_pooled_pct": 100 * record["pooled"]["weighted_f1"],
                "trainable_parameters": params["trainable"],
                "total_parameters": params["total"],
                "trained_pct": 100 * params["trainable"] / params["total"],
            }
            candidates.append({**row, "uar_pct": 100 * record["pooled"]["uar"],
                               "learning_rate_arm": identity in lr_ids,
                               "capacity_arm": identity in capacity_ids,
                               "selected": identity == selected["config_id"]})
            if identity == selected["config_id"]:
                comparison.append({
                    **row,
                    "parameter_reduction_vs_full_ft": (
                        baseline["parameters"]["trainable"] / params["trainable"]),
                    "accuracy_delta_vs_full_ft_pp": (
                        100 * (record["mean_accuracy"] - baseline["mean_accuracy"])),
                })
        for result in selected["results"]:
            metrics = result["metrics"]
            folds.append({"method": method, "fold": result["fold"] + 1,
                          "retained_epoch": result["best_epoch"],
                          "accuracy_pct": 100 * metrics["accuracy"],
                          "weighted_f1_pct": 100 * metrics["weighted_f1"],
                          "n": metrics["n"]})
        counts = np.asarray(selected["pooled"]["confusion_matrix"])
        for index, name in enumerate(CLASS_NAMES):
            support = int(counts[index].sum())
            classes.append({"method": method, "class": name, "support": support,
                            "correct": int(counts[index, index]),
                            "recall_pct": 100 * counts[index, index] / support})
    for name, rows in (("stage2_comparison", comparison), ("stage2_candidates", candidates),
                       ("stage2_per_fold", folds), ("stage2_per_class", classes)):
        write_table(out, name, rows)


def recorded_costs(studies, recorded):
    """Bind original timing records to the complete plotted candidate searches."""
    costs = []
    for study in studies:
        method = study["method"]
        records = {row["config_id"]: row
                   for row in [*study["learning_rates"], *study["capacities"]]}
        for identity, candidate in records.items():
            times, peaks = [], []
            for result in candidate["results"]:
                fold = result["fold"]
                source = read_json(recorded / f"search__{method}__src-ferplus__seed42"
                                   / "cells" / identity / f"fold_{fold:02d}" / "results.json")
                provenance = source["provenance"]
                if (source["config_id"] != identity or source["fold"] != fold
                        or source["values"] != candidate["values"]
                        or source["epochs_completed"] != 60
                        or source["best_epoch"] != result["best_epoch"]
                        or source["trainable_params"] != candidate["parameters"]["trainable"]
                        or source["total_params"] != candidate["parameters"]["total"]
                        or source["checkpoint_sha256"] != result.get("checkpoint_sha256")
                        or provenance["method"] != method
                        or provenance["model_seed"] != candidate["recipe"]["seed"]
                        or provenance["init_from_sha256"] != candidate["recipe"]["checkpoint_sha256"]
                        or source["test"]["confusion_matrix"] != result["metrics"]["confusion_matrix"]
                        or [(r["epoch"], r["test_war"]) for r in source["history"]]
                        != [(r["epoch"], r["accuracy"]) for r in result["history"]]):
                    raise ValueError(f"{identity}: original cost record disagrees with fold {fold}")
                seconds, peak = float(source["train_time_sec"]), float(source["peak_mem_gb"])
                if not np.isfinite([seconds, peak]).all() or seconds <= 0 or peak < 0:
                    raise ValueError(f"{identity}: invalid measured cost in fold {fold}")
                if all("train_loss" in r and "test_loss" in r for r in source["history"]):
                    losses = np.asarray([[r["train_loss"], r["test_loss"]]
                                         for r in source["history"]])
                    if not np.isfinite(losses).all() or (losses < 0).any():
                        raise ValueError(f"{identity}: invalid loss history in fold {fold}")
                    result["recorded_losses"] = losses
                times.append(seconds / source["epochs_completed"])
                # Match the thesis report's MiB precision before aggregation.
                peaks.append(round(peak * 1024, 1))
            stable = min(peaks) > 0 and max(peaks) / min(peaks) - 1 <= STABLE_PEAK
            costs.append({"method": method, "config_id": identity,
                          "selected": identity == study["selected"]["config_id"],
                          "trainable_parameters": candidate["parameters"]["trainable"],
                          "seconds_per_epoch": float(np.mean(times)),
                          "peak_memory_gib": float(np.mean(peaks)) / 1024,
                          "stable_peak": stable})
    for row in costs:
        row["memory_shown"] = all(r["stable_peak"] for r in costs
                                  if r["method"] == row["method"])
    return costs


def adaptation_storage(studies, out):
    figure, axis = plt.subplots(figsize=(7.0, 4.1))
    rows = []
    for study in studies:
        method, params = study["method"], study["selected"]["parameters"]
        models = np.arange(1, 51)
        gb = (params["total"] - params["trainable"] + models * params["trainable"]) * 4 / 1e9
        axis.plot(models, gb, label=LABELS[method], color=COLORS[method],
                  linestyle=LINES[method])
        rows.extend({"method": method, "models": int(k), "storage_gb_fp32": float(v)}
                    for k, v in zip(models, gb))
    axis.set(yscale="log", xlim=(1, 50), xlabel="Number of adapted models stored",
             ylabel="Stored parameters (GB, FP32)")
    axis.grid(which="major", alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    save(figure, out, "adaptation_storage")
    write_table(out, "adaptation_storage", rows)


def training_cost(costs, out):
    figure, axes = plt.subplots(1, 2, figsize=(8.0, 4.2))
    for method in METHODS:
        rows = sorted((r for r in costs if r["method"] == method),
                      key=lambda r: r["selected"])
        for index, row in enumerate(rows):
            options = dict(marker=MARKERS[method], s=65 if row["selected"] else 40,
                           facecolors=COLORS[method] if row["selected"] else "none",
                           edgecolors=COLORS[method])
            axes[0].scatter(row["trainable_parameters"], row["seconds_per_epoch"],
                            label=LABELS[method] if index == 0 else None, **options)
            if row["memory_shown"]:
                axes[1].scatter(row["trainable_parameters"], row["peak_memory_gib"], **options)
    axes[0].set(title="(a) Training time per epoch", ylabel="Seconds per epoch")
    axes[1].set(title="(b) Peak GPU memory", ylabel="GiB")
    for axis in axes:
        axis.set(xscale="log", xlabel="Trainable parameters", ylim=(0, None))
        axis.grid(which="major", alpha=0.25)
    axes[1].set_xlim(axes[0].get_xlim())
    omitted = [LABELS[m] for m in METHODS
               if any(r["method"] == m and not r["memory_shown"] for r in costs)]
    if omitted:
        axes[1].text(0.03, 0.04, "Not shown: " + ", ".join(omitted),
                     transform=axes[1].transAxes, fontsize=8)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                  ncol=4, frameon=False)
    figure.text(0.5, 0.02, "Filled markers: selected configuration; open markers: other candidate",
                ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.05, 1, 0.91))
    save(figure, out, "stage2_training_cost")
    write_table(out, "stage2_training_cost", costs)


def training_curves(studies, out, costs=None):
    losses_available = bool(costs) and all("recorded_losses" in r for s in studies
                                         for r in s["selected"]["results"])
    figure, axes = plt.subplots(2 if losses_available else 1, 2 if costs else 1,
                                figsize=(8.0 if costs else 5.5, 6.5 if losses_available else 4.0),
                                squeeze=False)
    axes = axes.ravel()
    rows = []
    for study in studies:
        method, selected = study["method"], study["selected"]
        epochs = np.arange(1, 61)
        accuracy = 100 * np.mean([[r["accuracy"] for r in f["history"]]
                                  for f in selected["results"]], axis=0)
        seconds = (next(r["seconds_per_epoch"] for r in costs
                        if r["method"] == method and r["selected"]) if costs else None)
        axes[0].plot(epochs, accuracy, label=LABELS[method], color=COLORS[method],
                     linestyle=LINES[method])
        if costs:
            axes[1].plot(epochs * seconds / 60, accuracy, color=COLORS[method],
                         linestyle=LINES[method])
        losses = (np.mean([r["recorded_losses"] for r in selected["results"]], axis=0)
                  if losses_available else None)
        if losses_available:
            for index in range(2):
                axes[2 + index].plot(epochs, losses[:, index], color=COLORS[method],
                                     linestyle=LINES[method])
        rows.extend({"method": method, "epoch": int(e), "accuracy_fold_mean_pct": float(a),
                     "estimated_training_minutes": e * seconds / 60 if costs else "",
                     "train_loss_fold_mean": float(losses[e - 1, 0]) if losses_available else "",
                     "held_out_loss_fold_mean": float(losses[e - 1, 1]) if losses_available else ""}
                    for e, a in zip(epochs, accuracy))
    axes[0].set(xlabel="Epoch", ylabel="Held-out accuracy, fold mean (%)", xlim=(0, 60))
    if costs:
        axes[1].set(xlabel="Estimated training time (min)", xlim=(0, None),
                     ylabel="Held-out accuracy, fold mean (%)")
    for axis in axes[:2 if costs else 1]:
        axis.set_ylim(60, 100)
    if losses_available:
        axes[2].set(xlabel="Epoch", ylabel="Training loss, fold mean", ylim=(0, None))
        axes[3].set(xlabel="Epoch", ylabel="Held-out loss, fold mean", ylim=(0, None))
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    save(figure, out, "stage2_training_curves")
    write_table(out, "stage2_training_curves", rows)


def stage1_selection(runs, out, recorded=None):
    path = runs / "ferplus_search" / "selection.json"
    if not path.is_file():
        return
    selection = read_json(path)
    if selection.get("stage") != "ferplus_search":
        raise ValueError(f"{path} is not a FER+ search")
    records, curves = [], []
    if recorded is not None:
        roots = list(recorded.glob("stage1_lr_study_*"))
        if len(roots) != 1:
            raise ValueError("expected one recorded Stage-1 study")
        original = read_json(roots[0] / "study.json")
    for lr in STAGE1_LRS:
        result = read_json(path.parent / "candidates" / f"lr{lr:.1e}" / "results.json")
        history = result["history"]
        if result["lr"] != lr or [row["epoch"] for row in history] != list(range(1, 121)):
            raise ValueError(f"incomplete Stage-1 candidate at lr {lr}")
        expected = {**selection["recipe"], "stage": "ferplus", "lr": lr}
        expected.pop("learning_rates")
        if result.get("recipe") != expected:
            raise ValueError(f"Stage-1 candidate at lr {lr} uses a different training recipe")
        values = np.asarray([[row["val_accuracy"], row["val_uar"], row["val_loss"]]
                             for row in history])
        if (not np.isfinite(values).all() or (values < 0).any()
                or (values[:, :2] > 1).any()):
            raise ValueError(f"invalid Stage-1 history at lr {lr}")
        records.append({**stage1_choice(history), "lr": lr})
        if recorded is not None:
            matched = [r for r in original["candidates"] if r["lr"] == lr]
            if len(matched) != 1:
                raise ValueError(f"missing or repeated original Stage-1 candidate at lr {lr}")
            source = read_json(roots[0] / "candidates" / matched[0]["config_id"] / "results.json")
            translated = [{"epoch": r["epoch"], "val_accuracy": r["val_war"],
                           "val_uar": r["val_uar"], "val_loss": r["val_loss"]}
                          for r in source["history"]]
            losses = np.asarray([r["train_loss"] for r in source["history"]])
            if (translated != history or source["best_epoch"] != records[-1]["epoch"]
                    or not np.isfinite(losses).all() or (losses < 0).any()):
                raise ValueError(f"original Stage-1 history disagrees at lr {lr}")
            curves.extend({"lr": lr, "epoch": r["epoch"], "train_loss": r["train_loss"],
                           "validation_loss": r["val_loss"],
                           "validation_accuracy_pct": 100 * r["val_war"],
                           "retained": r["epoch"] == source["best_epoch"]}
                          for r in source["history"])
    selected = stage1_choice(records, tie_key="lr")
    if selection["selected"] != selected:
        raise ValueError("Stage-1 selection disagrees with the validation histories")
    write_table(out, "stage1_selection", [
        {"lr": row["lr"], "retained_epoch": row["epoch"],
         "validation_accuracy_pct": 100 * row["val_accuracy"],
         "validation_uar_pct": 100 * row["val_uar"],
         "validation_loss": row["val_loss"], "selected": row["lr"] == selected["lr"]}
        for row in records])
    figure, axis = plt.subplots(figsize=(5.5, 3.6))
    axis.plot([row["lr"] for row in records],
              [100.0 * row["val_accuracy"] for row in records], marker="o")
    axis.scatter(selection["selected"]["lr"],
                 100.0 * selection["selected"]["val_accuracy"], s=75, marker="*",
                 color="#e45756", edgecolor="black", linewidth=0.5, zorder=4)
    axis.set_xscale("log")
    axis.set(xlabel="Learning rate", ylabel="Selected validation accuracy (%)")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    save(figure, out, "stage1_learning_rate_selection")
    if curves:
        figure, axes = plt.subplots(1, 3, figsize=(10.0, 3.7))
        for lr in STAGE1_LRS:
            rows = [r for r in curves if r["lr"] == lr]
            for axis, field in zip(axes, ("train_loss", "validation_loss", "validation_accuracy_pct")):
                line, = axis.plot([r["epoch"] for r in rows], [r[field] for r in rows], label=f"{lr:g}")
                kept = next(r for r in rows if r["retained"])
                axis.scatter(kept["epoch"], kept[field], color=line.get_color(), marker="o", s=20)
        for axis, label in zip(axes, ("Training loss", "Validation loss", "Validation accuracy (%)")):
            axis.set(xlabel="Epoch", ylabel=label, xlim=(1, 120))
            axis.grid(alpha=0.25)
        figure.legend(*axes[0].get_legend_handles_labels(), title="Learning rate (dots: retained epoch)",
                      loc="upper center", ncol=3, frameon=False)
        figure.tight_layout(rect=(0, 0, 1, 0.83))
        save(figure, out, "stage1_training_curves")
        write_table(out, "stage1_training_curves", curves)


def parser():
    root = argparse.ArgumentParser(
        description="Plot the saved FER+ and KMU-FED search results")
    root.add_argument("--runs", type=Path, required=True,
                      help="directory containing the completed search folders")
    root.add_argument("--out", type=Path, default=Path("figures"))
    root.add_argument("--recorded", type=Path,
                      help="original recorded/ folder for measured cost and elapsed-time plots")
    return root


def main():
    args = parser().parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    studies = [load_study(args.runs, method) for method in METHODS]
    check_comparison(studies)
    costs = recorded_costs(studies, args.recorded) if args.recorded else None
    stage1_selection(args.runs, args.out, args.recorded)
    fold_accuracy(studies, args.out)
    learning_rate(studies, args.out)
    capacity(studies, args.out)
    metric_overview(studies, args.out)
    class_recall(studies, args.out)
    parameter_efficiency(studies, args.out)
    confusion_matrices(studies, args.out)
    result_tables(studies, args.out)
    adaptation_storage(studies, args.out)
    training_curves(studies, args.out, costs)
    if costs:
        training_cost(costs, args.out)


if __name__ == "__main__":
    main()
