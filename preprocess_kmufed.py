import argparse
import hashlib
import math
import shutil
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps
from tqdm import tqdm


EXPECTED = {
    "angry": 196,
    "disgust": 120,
    "fear": 200,
    "happy": 210,
    "sad": 180,
    "surprise": 200,
}
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            value.update(block)
    return value.hexdigest()


def detector():
    from facenet_pytorch import MTCNN

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    return MTCNN(
        image_size=224,
        margin=0,
        min_face_size=100,
        thresholds=[0.4, 0.5, 0.5],
        factor=0.85,
        post_process=False,
        keep_all=False,
        selection_method=None,
        select_largest=False,
        device="cpu",
    ).eval()


def select_face(mtcnn, image, name):
    views = [ImageOps.autocontrast(image.convert("L")).convert("RGB"), image]
    for view in views:
        boxes, probabilities, _ = mtcnn.detect(view, landmarks=True)
        candidates = []
        if boxes is not None:
            for box, probability in zip(boxes, probabilities):
                values = [float(value) for value in box]
                probability = float(probability)
                if (all(math.isfinite(value) for value in values)
                        and math.isfinite(probability)
                        and probability >= 0.90
                        and values[2] - values[0] >= 200):
                    area = (values[2] - values[0]) * (values[3] - values[1])
                    candidates.append((probability, area, values))
        if candidates:
            return sorted(candidates, key=lambda item: (-item[0], -item[1], item[2]))[0][2]
    raise RuntimeError(f"no face found in {name}")


def crop_box(box, width, height, margin=0.08):
    """Clip the detection, add the margin, then slide the crop inside the frame."""
    x1, y1, x2, y2 = box
    x1, y1 = max(x1, 0.0), max(y1, 0.0)
    x2, y2 = min(x2, float(width)), min(y2, float(height))
    box_width, box_height = x2 - x1, y2 - y1
    crop_width = min(box_width * (1 + 2 * margin), float(width))
    crop_height = min(box_height * (1 + 2 * margin), float(height))
    left = min(max(x1 - box_width * margin, 0.0), width - crop_width)
    top = min(max(y1 - box_height * margin, 0.0), height - crop_height)
    return tuple(round(value) for value in
                 (left, top, left + crop_width, top + crop_height))


def preprocess(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    classes = {path.name for path in source.iterdir() if path.is_dir()}
    if classes != set(EXPECTED):
        raise ValueError(f"expected class directories {sorted(EXPECTED)}")
    files = []
    for label in EXPECTED:
        entries = list((source / label).iterdir())
        if any(not path.is_file() or path.suffix.lower() not in SUFFIXES
               for path in entries):
            raise ValueError(f"{source / label} contains a non-image entry")
        files.extend(entries)
    files.sort()
    if len(files) != 1106:
        raise ValueError(f"expected 1106 KMU-FED frames, found {len(files)}")

    groups = {}
    for path in files:
        groups.setdefault(digest(path), []).append(path)
    staging = output.with_name(output.name + ".tmp")
    if staging.exists():
        raise FileExistsError(staging)
    for name in EXPECTED:
        (staging / name).mkdir(parents=True)

    counts = Counter()
    try:
        mtcnn = detector()
        for paths in tqdm(groups.values(), desc="MTCNN"):
            canonical = paths[0]
            with Image.open(canonical) as raw:
                image = raw.convert("RGB")
            box = select_face(mtcnn, image, canonical.name)
            crop = image.crop(crop_box(box, image.width, image.height))
            crop = crop.resize((224, 224), Image.Resampling.BICUBIC)
            label = canonical.parent.name
            target = staging / label / canonical.name
            crop.save(target, format="JPEG", quality=95, subsampling=0, optimize=True)
            counts[label] += 1
            for alias in paths[1:]:
                alias_label = alias.parent.name
                alias_target = staging / alias_label / alias.name
                shutil.copyfile(target, alias_target)
                counts[alias_label] += 1

        if dict(counts) != EXPECTED:
            raise ValueError(f"unexpected class counts: {dict(counts)}")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop the prepared KMU-FED frames")
    parser.add_argument("--src", required=True, type=Path,
                        help="class tree made by prepare_kmufed.py")
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args()
    preprocess(arguments.src, arguments.out)
