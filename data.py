import csv
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.datasets import ImageFolder
from torchvision.transforms import InterpolationMode

from experiment import CLASS_NAMES
from prepare_kmufed import EXPECTED

VOTE_COLUMNS = [
    "neutral", "happiness", "surprise", "sadness", "anger",
    "disgust", "fear", "contempt", "unknown", "NF",
]
KEPT_COLUMNS = [4, 5, 6, 1, 3, 2]
FER_SPLITS = {
    "train": "FER2013Train",
    "val": "FER2013Valid",
    "test": "FER2013Test",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def build_transform(train, kmufed=False, size=224):
    ops = [T.Grayscale(num_output_channels=3),
           T.Resize((size, size), interpolation=InterpolationMode.BICUBIC)]
    if train:
        ops += [
            T.RandomHorizontalFlip(0.5),
            T.RandomAffine(
                degrees=30 if kmufed else 15,
                translate=(0.05, 0.05),
                scale=(0.75, 1.15) if kmufed else (0.90, 1.10),
                shear=5,
                interpolation=InterpolationMode.BICUBIC,
                fill=0,
            ),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.1),
        ]
    ops += [T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)]
    if train:
        ops.append(T.RandomErasing(p=0.1, scale=(0.02, 0.10),
                                   ratio=(0.5, 2.0), value=0.0))
    return T.Compose(ops)


def process_votes(values, mode):
    """Apply the FER+ vote filtering and majority or cross-entropy scheme."""
    votes = [float(v) for v in values]
    if len(votes) != 10 or any(not np.isfinite(v) or v < 0 for v in votes):
        raise ValueError("invalid FER+ vote vector")
    votes = [0.0 if v < 1.0 + sys.float_info.epsilon else v for v in votes]
    total = sum(votes)
    unknown = [0.0] * 10
    unknown[-2] = 1.0
    target = [0.0] * 10

    if mode == "majority":
        maximum = max(votes)
        if maximum > 0.5 * total:
            target[int(np.argmax(votes))] = maximum
        else:
            target = unknown
    elif mode == "crossentropy":
        covered, count, valid = 0.0, 0, True
        while covered < 0.75 * total and count < 3 and valid:
            maximum = max(votes)
            for i, value in enumerate(votes):
                if value != maximum:
                    continue
                target[i] = maximum
                votes[i] = 0.0
                covered += maximum
                count += 1
                if i >= 8:
                    valid = False
                    if sum(target) > maximum:
                        target[i] = 0.0
                        count -= 1
                    break
        if sum(target) <= 0.5 * total or count > 3:
            target = unknown
    else:
        raise ValueError("mode must be 'crossentropy' or 'majority'")

    scale = sum(target)
    return [value / scale for value in target]


def six_class_target(values, mode):
    """Drop neutral or contempt maxima before renormalising the six kept emotions."""
    target = process_votes(values, mode)
    if int(np.argmax(target)) >= 8:
        return None
    target = target[:8]
    target = [value / sum(target) for value in target]
    maximum = max(target)
    if any(i in (0, 7) for i, value in enumerate(target) if value == maximum):
        return None
    target = [target[i] for i in KEPT_COLUMNS]
    return [value / sum(target) for value in target]


def read_ferplus_split(root, split):
    directory = Path(root) / FER_SPLITS[split]
    rows = {}
    with open(directory / "label.csv", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) != 12:
                raise ValueError(f"invalid FER+ row in {directory / 'label.csv'}")
            # Reused names keep their final label and final position in the CSV.
            rows.pop(row[0], None)
            rows[row[0]] = row[2:]

    mode = "crossentropy" if split == "train" else "majority"
    paths, targets = [], []
    for name, votes in rows.items():
        if (Path(name).name != name or any(char in name for char in "\\/:")
                or Path(name).suffix.lower() != ".png"):
            raise ValueError(f"invalid FER+ image filename: {name}")
        target = six_class_target(votes, mode)
        if target is None:
            continue
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(path)
        targets.append(target)
    if not paths:
        raise ValueError(f"no retained FER+ images in {directory}")
    return paths, np.asarray(targets, dtype=np.float32)


class FERPlus(Dataset):
    def __init__(self, root, split, transform):
        self.paths, self.targets = read_ferplus_split(root, split)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        return image, torch.from_numpy(self.targets[index])


class EpochSampler(Sampler):
    def __init__(self, dataset, seed):
        self.dataset, self.seed, self.epoch = dataset, seed, 0

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed((self.seed * 1_000_003 + self.epoch) % (2**63 - 1))
        yield from torch.randperm(len(self), generator=generator).tolist()


class SeededAugment(Dataset):
    """Give each sample the same augmentation across methods and resumed runs."""
    def __init__(self, base, root, transform, seed):
        self.base, self.transform, self.seed = base, transform, seed
        self.epoch, self.fold = 0, 0
        paths = base.paths if hasattr(base, "paths") else [p for p, _ in base.samples]
        self.keys = [Path(path).relative_to(root).as_posix() for path in paths]
        self.targets = base.targets

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, target = self.base[index]
        key = f"{self.seed}|{self.fold}|{self.epoch}|{self.keys[index]}"
        digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
        seed = int.from_bytes(digest, "big") & ((1 << 63) - 1)
        python_state, numpy_state = random.getstate(), np.random.get_state()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            random.seed(seed ^ 0x9E3779B97F4A7C15)
            np.random.seed((seed ^ 0xD1B54A32D192ED03) & 0xFFFFFFFF)
            try:
                image = self.transform(image)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
        return image, target


def set_epoch(loader, epoch, fold=0):
    loader.sampler.epoch = epoch
    dataset = loader.dataset
    if hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    dataset.epoch, dataset.fold = epoch, fold


def kmufed_datasets(root, seed=42):
    base = ImageFolder(root)
    test = ImageFolder(root, transform=build_transform(False, kmufed=True))
    if base.classes != CLASS_NAMES:
        raise ValueError(f"expected classes {CLASS_NAMES}, found {base.classes}")
    counts = np.bincount(base.targets, minlength=len(CLASS_NAMES)).tolist()
    if counts != [EXPECTED[name] for name in CLASS_NAMES]:
        raise ValueError(f"unexpected KMU-FED class counts: {counts}")
    for path, _ in base.samples:
        with Image.open(path) as image:
            if image.size != (224, 224):
                raise ValueError(f"{path} is not a 224 x 224 crop; run preprocess_kmufed.py")
    train = SeededAugment(base, root, build_transform(True, kmufed=True), seed)
    return train, test


def block_folds(targets, n_splits=10):
    """Take contiguous class blocks, with the final fold read from each class end."""
    targets = np.asarray(targets)
    blocks = [np.flatnonzero(targets == label) for label in np.unique(targets)]
    folds = []
    for fold in range(1, n_splits + 1):
        test = []
        for block in blocks:
            size = len(block) // n_splits
            if fold < n_splits:
                test.extend(int(i) for i in block[(fold - 1) * size:fold * size])
            else:
                test.extend(int(block[-1 - i]) for i in range(size))
        held_out = set(test)
        train = [i for i in range(len(targets)) if i not in held_out]
        folds.append((train, test))
    return folds
