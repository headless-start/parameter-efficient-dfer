import argparse
import hashlib
import shutil
import zipfile
from collections import Counter
from pathlib import Path


EMOTIONS = {
    "AN": "angry",
    "DI": "disgust",
    "FE": "fear",
    "HA": "happy",
    "SA": "sad",
    "SU": "surprise",
}
EXPECTED = {
    "angry": 196,
    "disgust": 120,
    "fear": 200,
    "happy": 210,
    "sad": 180,
    "surprise": 200,
}
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def emotion(name):
    parts = Path(name).stem.split("_")
    if len(parts) < 2 or parts[1].upper() not in EMOTIONS:
        raise ValueError(f"cannot read emotion from {name}")
    return EMOTIONS[parts[1].upper()]


def directory_records(path):
    records = sorted(item for item in path.iterdir() if item.is_file())
    if any(item.suffix.lower() not in SUFFIXES for item in records):
        raise ValueError("the source directory contains a non-image file")
    if any(item.is_dir() for item in path.iterdir()):
        raise ValueError("the KMU-FED delivery must be a flat directory")
    return [(item.name, item) for item in records]


def archive_records(archive):
    records = []
    for member in archive.infolist():
        parts = Path(member.filename.replace("\\", "/")).parts
        if (member.is_dir() or len(parts) != 1 or ".." in parts
                or any(char in member.filename for char in "\\/:")):
            raise ValueError("the KMU-FED ZIP must contain only flat image files")
        if Path(member.filename).suffix.lower() not in SUFFIXES:
            raise ValueError(f"non-image archive member {member.filename}")
        records.append((member.filename, member))
    names = [name for name, _ in records]
    if len(names) != len(set(names)):
        raise ValueError("the KMU-FED ZIP contains duplicate member names")
    return sorted(records)


def copy_delivery(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    staging = output.with_name(output.name + ".tmp")
    if staging.exists():
        raise FileExistsError(staging)
    for name in EXPECTED:
        (staging / name).mkdir(parents=True)

    archive = None
    try:
        if source.is_dir():
            records = directory_records(source)

            def read(record):
                return record.read_bytes()
        elif zipfile.is_zipfile(source):
            archive = zipfile.ZipFile(source)
            records = archive_records(archive)

            def read(record):
                return archive.read(record)
        else:
            raise ValueError(f"{source} is neither a directory nor a ZIP file")

        if len(records) != sum(EXPECTED.values()):
            raise ValueError(f"expected 1106 frames, found {len(records)}")
        counts, hashes = Counter(), set()
        for name, record in records:
            label = emotion(name)
            data = read(record)
            target = staging / label / name
            if target.exists():
                raise ValueError(f"duplicate output name {name}")
            target.write_bytes(data)
            counts[label] += 1
            hashes.add(hashlib.sha256(data).digest())
        if dict(counts) != EXPECTED:
            raise ValueError(f"unexpected class counts: {dict(counts)}")
        if len(hashes) != 1100:
            raise ValueError(f"expected 1100 unique frames, found {len(hashes)}")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        if archive is not None:
            archive.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Arrange the delivered KMU-FED archive")
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args()
    copy_delivery(arguments.src, arguments.out)
