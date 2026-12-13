import csv
import importlib.metadata
import json
from pathlib import Path
import sys


def split_manifest():
    result = {}
    seen = set()
    for split, count in (("train", 938), ("val", 62), ("test", 251)):
        path = Path("splits/BraTS21") / f"scans_{split}.csv"
        with path.open(newline="") as stream:
            ids = [row[0] for row in list(csv.reader(stream))[1:]]
        if len(ids) != count or len(set(ids)) != count or seen.intersection(ids):
            raise ValueError(f"Invalid split subjects: {path}")
        result[split] = dict(subjects=ids)
        seen.update(ids)
    return result


def verify_environment(path="slurm/environment-lock.json"):
    expected = json.loads(Path(path).read_text())
    actual = {name: importlib.metadata.version(name) for name in expected["packages"]}
    if actual != expected["packages"] or sys.version_info[:2] != (3, 11):
        raise RuntimeError(f"Bender environment differs from lock: {actual}")
    return dict(python=sys.version, packages=actual)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
