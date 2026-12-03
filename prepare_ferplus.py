import argparse
import csv
import shutil
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np
from PIL import Image


SPLITS = {
    "Training": "FER2013Train",
    "PublicTest": "FER2013Valid",
    "PrivateTest": "FER2013Test",
}
EXPECTED = {"FER2013Train": 28561, "FER2013Valid": 3579, "FER2013Test": 3574}
VOTES = [
    "neutral", "happiness", "surprise", "sadness", "anger",
    "disgust", "fear", "contempt", "unknown", "NF",
]


def prepare(fer2013, ferplus, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    staging = output.with_name(output.name + ".tmp")
    if staging.exists():
        raise FileExistsError(staging)
    for directory in SPLITS.values():
        (staging / directory).mkdir(parents=True)

    labels = {directory: [] for directory in SPLITS.values()}
    counts = Counter()
    try:
        with open(fer2013, newline="") as image_file, open(ferplus, newline="") as vote_file:
            images = csv.reader(image_file)
            votes = csv.reader(vote_file)
            if next(images) != ["emotion", "pixels", "Usage"]:
                raise ValueError("unexpected fer2013.csv header")
            if next(votes) != ["Usage", "Image name", *VOTES]:
                raise ValueError("unexpected fer2013new.csv header")

            for index, pair in enumerate(zip_longest(images, votes)):
                image_row, vote_row = pair
                if image_row is None or vote_row is None:
                    raise ValueError("FER2013 and FER+ have different row counts")
                if len(image_row) != 3 or len(vote_row) != 12:
                    raise ValueError(f"invalid CSV row at index {index}")
                if image_row[2] != vote_row[0]:
                    raise ValueError(f"usage mismatch at row {index}")
                if not vote_row[1]:
                    continue
                name = vote_row[1]
                if (Path(name).name != name or any(char in name for char in "\\/:")
                        or Path(name).suffix.lower() != ".png"):
                    raise ValueError(f"invalid image filename at row {index}")
                directory = SPLITS[image_row[2]]
                pixels = np.asarray(image_row[1].split(), dtype=np.int64)
                if pixels.size != 48 * 48 or (pixels < 0).any() or (pixels > 255).any():
                    raise ValueError(f"invalid image at row {index}")
                Image.fromarray(pixels.astype(np.uint8).reshape(48, 48), mode="L").save(
                    staging / directory / vote_row[1])
                labels[directory].append([vote_row[1], "(48, 48)", *vote_row[2:]])
                counts[directory] += 1

        for directory, rows in labels.items():
            with open(staging / directory / "label.csv", "w", newline="") as handle:
                csv.writer(handle).writerows(rows)
            if counts[directory] != EXPECTED[directory]:
                raise ValueError(f"{directory}: found {counts[directory]}, "
                                 f"expected {EXPECTED[directory]}")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare FER+ from its two CSV files")
    parser.add_argument("--fer2013", required=True, type=Path)
    parser.add_argument("--ferplus", required=True, type=Path,
                        help="fer2013new.csv from the FER+ repository")
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args()
    prepare(arguments.fer2013, arguments.ferplus, arguments.out)
