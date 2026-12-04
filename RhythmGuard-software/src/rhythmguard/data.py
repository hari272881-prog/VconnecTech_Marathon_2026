"""Portable preparation of the project's existing MIT-BIH CSV/JSON export.

Numerical conventions follow the supplied model6_prepare_steps4_5.py,
model6_prepare_steps6_7.py and model6_record_swap_5min.py.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.signal import resample_poly
from .common import ROOT, csv_write, read_json, sha256, write_json

BEAT_SYMBOLS = set("NLRejASJaEVFQ/f")
KEYS = ("morphology", "rr_features", "labels", "subtypes", "record_ids",
        "original_samples_360", "samples_128", "pre_post_seconds")


def segment(signal, center, previous=None, following=None):
    start, stop = max(0, center - 32), min(len(signal), center + 32)
    if previous is not None:
        start = max(start, (previous + center + 1) // 2)
    if following is not None:
        stop = min(stop, (center + following + 1) // 2)
    if not 0 <= start <= center < stop <= len(signal):
        raise ValueError("Invalid midpoint-clipped beat window.")
    return np.pad(signal[start:stop], (start - (center - 32), center + 32 - stop), mode="edge").astype(np.float32)


def normalize_segments(x):
    x = np.asarray(x, dtype=np.float64)
    low, high = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    span = high - low
    normalized = 2 * (x - low) / np.where(span > 1e-12, span, 1) - 1
    normalized[span[:, 0] <= 1e-12] = 0
    return normalized


def backward_difference(x):
    x = np.asarray(x, dtype=np.float64)
    return np.diff(x, axis=1, prepend=x[:, :1])


def rr_features(original_samples):
    t = np.asarray(original_samples, dtype=np.float64) / 360
    intervals = np.diff(t)
    if not np.all(intervals > 0):
        raise ValueError("Beat annotation positions must strictly increase.")
    n = len(t)
    features, pairs = np.full((n, 4), np.nan), np.full((n, 2), np.nan)
    valid = np.zeros(n, dtype=bool)
    prefix = np.r_[0.0, np.cumsum(intervals)]
    for i in range(1, n - 1):
        pre, post = intervals[i - 1], intervals[i]
        local = (prefix[i] - prefix[max(0, i - 80)]) / min(i, 80)
        global_mean = (prefix[i] - prefix[max(0, i - 400)]) / min(i, 400)
        features[i] = [pre / local, post / local, pre / global_mean, post / global_mean]
        pairs[i], valid[i] = [pre, post], True
    return features, valid, pairs


def partition(data):
    t = data["original_samples_360"] / 360
    start = np.minimum((data["samples_128"] - 32) / 128 - .1,
                       t - data["pre_post_seconds"][:, 0])
    stop = np.maximum((data["samples_128"] + 32) / 128 + .1,
                      t + data["pre_post_seconds"][:, 1])
    masks = {"selection_train": (start >= 0) & (stop < 240),
             "selection_validation": (start >= 240) & (stop < 300),
             "adaptation": (start >= 0) & (stop < 300), "test": start >= 300}
    if (masks["adaptation"] & masks["test"]).any() or (masks["selection_train"] & masks["selection_validation"]).any():
        raise ValueError("Chronological partitions overlap.")
    return {name: {key: value[mask] for key, value in data.items()} for name, mask in masks.items()}


def load_record(directory, record):
    directory = Path(directory)
    metadata = read_json(directory / f"{record}_ekg.json")
    if metadata["fs"] != 360 or "MLII" not in metadata["sig_name"]:
        raise ValueError(f"Record {record} must have 360 Hz data with an MLII channel.")
    with (directory / f"{record}_ekg.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "MLII" not in (reader.fieldnames or []):
            raise ValueError("ECG CSV requires an MLII column.")
        raw = np.fromiter((float(row["MLII"]) for row in reader), dtype=np.float64)
    if len(raw) != metadata["sig_len"] or not np.isfinite(raw).all():
        raise ValueError(f"Signal length/nonfinite values in record {record}.")
    sampled = resample_poly(raw, 16, 45, window=("kaiser", 5.0), padtype="line").astype(np.float32)
    with (directory / f"{record}_annotations_1.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"index", "annotation_symbol"}.issubset(reader.fieldnames or []):
            raise ValueError("Annotation CSV requires index and annotation_symbol columns.")
        rows = [(int(row["index"]), row["annotation_symbol"]) for row in reader
                if row["annotation_symbol"] in BEAT_SYMBOLS]
    if len(rows) < 3:
        raise ValueError("At least three retained beat annotations are required.")
    positions = np.asarray([i for i, _ in rows], dtype=np.int64)
    symbols = np.asarray([symbol for _, symbol in rows], dtype="U1")
    centers = (positions * 16 + 22) // 45
    if not np.all(np.diff(centers) > 0) or centers.min() < 0 or centers.max() >= len(sampled):
        raise ValueError("Mapped annotation positions are invalid or collide.")
    rr, valid, pairs = rr_features(positions)
    indices = np.flatnonzero(valid)
    windows = np.asarray([segment(sampled, int(centers[i]), int(centers[i - 1]), int(centers[i + 1]))
                          for i in indices])
    derivative = backward_difference(normalize_segments(windows)).astype(np.float32)
    return {"morphology": derivative[..., None], "rr_features": rr[indices].astype(np.float32)[..., None],
            "labels": (symbols[indices] != "N").astype(np.int8), "subtypes": symbols[indices],
            "record_ids": np.full(len(indices), record, dtype=np.int16),
            "original_samples_360": positions[indices], "samples_128": centers[indices],
            "pre_post_seconds": pairs[indices]}


def prepare(directory, output, records=None):
    config = read_json(ROOT / "configs/baseline_5min.json")
    all_records = config["DS1"] + config["DS2"]
    selected = all_records if records is None else records
    if not set(selected).issubset(all_records) or len(set(selected)) != len(selected):
        raise ValueError("Select unique records from the configured DS1/DS2 lists.")
    fingerprints = {x["file"]: x["sha256"] for x in read_json(ROOT / "configs/source_file_sha256.json")}
    provenance, counts, ds1, test_counts = {}, [], [], np.zeros(2, dtype=int)
    for record in selected:
        print(f"Preparing record {record}", flush=True)
        for name in [f"{record}_ekg.csv", f"{record}_ekg.json", f"{record}_annotations_1.csv"]:
            path = Path(directory) / name
            if not path.is_file():
                raise ValueError(f"Missing {path}. See docs/DATA.md for the required export format.")
            digest = sha256(path)
            provenance[name] = {"sha256": digest, "matches_original_export": digest == fingerprints.get(name)}
        data = load_record(directory, record)
        destination = output / "records" / f"record{record}"
        destination.mkdir(parents=True)
        np.savez_compressed(destination / "features.npz", **data)
        if record in config["DS1"]:
            ds1.append(data)
            counts.append({"record": record, "partition": "DS1", "N": int((data["labels"] == 0).sum()),
                           "non_N": int((data["labels"] == 1).sum()), "total": len(data["labels"])})
        else:
            for name, part in partition(data).items():
                np.savez_compressed(destination / f"{name}.npz", **part)
                count = np.bincount(part["labels"], minlength=2)
                counts.append({"record": record, "partition": name, "N": int(count[0]),
                               "non_N": int(count[1]), "total": int(count.sum())})
                if name == "test":
                    test_counts += count
    global_counts = None
    if ds1:
        full = {key: np.concatenate([data[key] for data in ds1]) for key in KEYS}
        np.savez_compressed(output / "DS1_full.npz", **full)
        global_counts = np.bincount(full["labels"], minlength=2).tolist()
    baseline_complete = records is None
    original_files = all(x["matches_original_export"] for x in provenance.values())
    if baseline_complete and (global_counts != [38067, 12910] or test_counts.tolist() != [30457, 11014]):
        raise ValueError("Prepared counts differ from the baseline. Outputs are retained for diagnosis; do not label as baseline.")
    result = {"configuration_id": config["configuration_id"], "records": selected,
              "full_cohort_prepared": baseline_complete, "all_source_files_match_original_export": original_files,
              "global_class_counts": global_counts, "test_class_counts": test_counts.tolist(),
              "source_files": provenance, "preprocessing": "64 derivative samples + 4 RR ratios; see docs/DATA.md"}
    write_json(output / "preparation_manifest.json", result)
    csv_write(output / "dataset_counts.csv", counts)
    return result
