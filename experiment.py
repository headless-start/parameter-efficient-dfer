CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise"]
MODEL_NAME = "vit_base_patch16_224.augreg_in21k_ft_in1k"
METHODS = ("full_ft", "linear_probe", "adaptformer", "lora")
STAGE1_LRS = (1.0e-5, 3.0e-5, 1.0e-4)
EMBED_DIM = 768
RECIPE_VERSION = 2

SEARCH_SPACES = {
    "full_ft": {
        "learning_rates": (1.0e-5, 3.0e-5, 1.0e-4),
        "reference": {},
        "capacities": None,
    },
    "linear_probe": {
        "learning_rates": (3.0e-4, 1.0e-3, 3.0e-3),
        "reference": {},
        "capacities": None,
    },
    "lora": {
        "learning_rates": (1.0e-4, 3.0e-4, 1.0e-3),
        "reference": {"rank": 4},
        "capacities": (4, 8, 16, 32),
    },
    "adaptformer": {
        "learning_rates": (1.0e-4, 3.0e-4, 1.0e-3),
        "reference": {"bottleneck": 64},
        "capacities": (1, 16, 32, 64),
    },
}


def reduction_factor(bottleneck):
    if bottleneck <= 0 or EMBED_DIM % bottleneck:
        raise ValueError(f"bottleneck {bottleneck} does not divide {EMBED_DIM}")
    return EMBED_DIM // bottleneck


def config_id(method, values):
    parts = [method, f"lr{values['lr']:.1e}"]
    if method == "lora":
        parts.append(f"rank{int(values['rank']):04d}")
    if method == "adaptformer":
        parts.append(f"bottleneck{int(values['bottleneck']):04d}")
    return "__".join(parts)


def stage1_choice(history, tolerance=1.0e-4, tie_key="epoch"):
    """Filter the full candidate set before breaking validation ties."""
    candidates = [row for row in history
                  if row["val_accuracy"] >= max(r["val_accuracy"] for r in history)
                  - tolerance]
    candidates = [row for row in candidates
                  if row["val_uar"] >= max(r["val_uar"] for r in candidates)
                  - tolerance]
    candidates = [row for row in candidates
                  if row["val_loss"] <= min(r["val_loss"] for r in candidates)
                  + tolerance]
    return min(candidates, key=lambda row: row[tie_key])


def stage2_choice(records):
    maximum = max(record["mean_accuracy"] for record in records)
    tied = [record for record in records
            if record["mean_accuracy"] == maximum]
    return min(tied, key=lambda record: (
        record["parameters"]["trainable"], record["config_id"]))


def learning_rate_choice(records):
    maximum = max(record["mean_accuracy"] for record in records)
    tied = [record for record in records
            if record["mean_accuracy"] == maximum]
    return min(tied, key=lambda record: record["values"]["lr"])


def candidate_values(method):
    space = SEARCH_SPACES[method]
    reference = dict(space["reference"])
    lr_arm = [{"lr": lr, **reference} for lr in space["learning_rates"]]
    return lr_arm


def capacity_values(method, lr):
    capacities = SEARCH_SPACES[method]["capacities"]
    if capacities is None:
        return []
    axis = "rank" if method == "lora" else "bottleneck"
    reference = SEARCH_SPACES[method]["reference"][axis]
    return [{"lr": lr, axis: value} for value in capacities if value != reference]


def comparison_recipe(recipe):
    fields = ("version", "data", "checkpoint_sha256", "seed", "epochs",
              "batch_size", "workers", "device", "amp")
    return {field: recipe[field] for field in fields}
