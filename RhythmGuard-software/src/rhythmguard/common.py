"""Paths, safe array loading and reproducibility records."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (1070, 1071, 1072)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_npz(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key].copy() for key in arrays.files}


def csv_write(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def new_output(command, requested=None):
    if requested:
        output = Path(requested).expanduser().resolve()
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"Output directory is not empty: {output}. Choose a new directory.")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = ROOT / "runs" / f"{stamp}_{command}_{uuid.uuid4().hex[:6]}"
    output.mkdir(parents=True, exist_ok=True)
    return output


def environment():
    versions = {}
    for name in ("numpy", "scipy", "scikit-learn", "matplotlib", "tensorflow", "tensorflow-cpu", "keras"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": sys.version, "platform": platform.platform(), "packages": versions}


def manifest(output, operation, inputs=None, details=None):
    payload = {
        "schema_version": 1, "operation": operation,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(), "inputs": inputs or {}, "details": details or {},
        "configuration_sha256": sha256(ROOT / "configs/baseline_5min.json"),
        "outputs_sha256": {
            f.relative_to(output).as_posix(): sha256(f)
            for f in sorted(output.rglob("*")) if f.is_file() and f.name != "run_manifest.json"
        },
    }
    write_json(output / "run_manifest.json", payload)
    return payload
