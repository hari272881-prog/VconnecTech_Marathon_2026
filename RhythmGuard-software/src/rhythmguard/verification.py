"""Check the completed five-minute baseline; never trains or opens a network connection."""
import numpy as np
from .common import ROOT, SEEDS, load_npz, read_json, sha256
from .metrics import aggregate, score


def require(condition, message):
    if not condition:
        raise ValueError(message)


def baseline_parts(seed):
    plan = read_json(ROOT / "reference/source_plan.json")
    for record in plan["test_records"]["original"]:
        folder = ROOT / "reference/baseline" / f"seed{seed}/patients/record{record}"
        yield record, folder, load_npz(folder / "test_predictions.npz")


def verify():
    checksums = read_json(ROOT / "reference/artifact_manifest.json")
    for name, expected in checksums["sha256"].items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT.resolve()) and path.is_file(), f"Missing artifact: {name}")
        require(sha256(path) == expected, f"Checksum mismatch: {name}")
    plan_path = ROOT / "reference/source_plan.json"
    plan = read_json(plan_path)
    snapshot = read_json(ROOT / "reference/original_metrics_snapshot.json")
    seed_rows, cohort_reference = [], None
    for seed in SEEDS:
        run = ROOT / "reference/baseline" / f"seed{seed}"
        require(read_json(run / "completed.json")["personal_models"] == 22, "Incomplete original baseline.")
        require(sha256(run / "global_DS1.keras") == plan["source_model_hashes"]["original"][str(seed)],
                "Global checkpoint changed.")
        parts, identities = [], []
        for record, folder, data in baseline_parts(seed):
            frozen = read_json(folder / "frozen_selection.json")
            history = read_json(folder / "selection_history.json")
            require(frozen["record"] == record and frozen["seed"] == seed, "Model identity mismatch.")
            require(frozen["adaptation_seconds"] == 300 and not frozen["test_used_for_selection"],
                    "Unexpected local adaptation or selection protocol.")
            require(frozen["plan_sha256"] == sha256(plan_path), "Frozen source plan mismatch.")
            require(frozen["personalized_sha256"] == sha256(folder / "personalized.keras"),
                    "Personalized checkpoint changed.")
            require(len(history) == 50, "Expected the completed 50-epoch selection history.")
            best = int(np.argmax([h["validation"]["macro_f1_percent"] for h in history])) + 1
            require(frozen["selected"]["epoch"] == best, "Validation selection/earliest-tie rule changed.")
            require(read_json(folder / "results.json")["reload_verified"], "Missing historical reload evidence.")
            require(np.array_equal(data["labels"], (data["subtypes"] != "N").astype(np.int8)),
                    "Literal N/non-N labels changed.")
            require(np.all(data["record_ids"] == record), "Prediction file contains a different record.")
            require(np.all(data["original_samples_360"] > 300 * 360), "Found a target within adaptation time.")
            keys = list(zip(data["record_ids"].tolist(), data["original_samples_360"].tolist()))
            require(len(set(keys)) == len(keys), "Duplicate beat identity within a record.")
            identities.extend(keys)
            parts.append(data)
        require(len(set(identities)) == len(identities), "Duplicate pooled beat identity.")
        if cohort_reference is None:
            cohort_reference = identities
        require(identities == cohort_reference, "Seeds do not evaluate identical beat identities.")
        labels = np.concatenate([d["labels"] for d in parts])
        probs = np.concatenate([d["probabilities"] for d in parts])
        metrics = score(labels, probs)
        require(metrics["class_counts"] == [30457, 11014], "Unexpected test cohort counts.")
        expected = next(row for row in snapshot["per_seed"]
                        if row["seed"] == seed and row["cohort"] == "all_post5min")
        for name in ("accuracy_percent", "balanced_accuracy_percent", "macro_f1_percent", "N_F1", "non_N_F1"):
            require(abs(metrics[name] - expected[name]) < 1e-8, f"Metric mismatch: {seed}/{name}")
        seed_rows.append({"seed": seed, **metrics})
    return {
        "status": "PASS", "verification_kind": "saved_artifacts_and_stored_prediction_metrics",
        "native_inference_executed": False, "training_executed": False,
        "global_models": 3, "personalized_models": 66, "test_beats_per_seed": 41471,
        "checksum_files_checked": len(checksums["sha256"]),
        "per_seed": seed_rows, "aggregate": aggregate(seed_rows),
        "qualifications": read_json(ROOT / "configs/baseline_5min.json")["qualifications"],
    }
