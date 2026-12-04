"""Public commands. No command sends model data to a service."""
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np
from .common import ROOT, csv_write, load_npz, manifest, new_output, read_json, sha256, write_json


def parser():
    p = argparse.ArgumentParser(description="RhythmGuard software: verify, report, infer, prepare or train.")
    commands = p.add_subparsers(dest="command", required=True)
    for name in ["verify", "report"]:
        q = commands.add_parser(name)
        q.add_argument("--out", help="New or empty output directory; default is a unique runs/ directory.")
        if name == "report":
            q.add_argument("--no-predictions", action="store_true", help="Skip the three full per-beat CSV files.")
    q = commands.add_parser("demo", help="Inference on explicitly synthetic inputs; no accuracy evaluation.")
    q.add_argument("--backend", choices=["numpy", "tensorflow"], default="numpy")
    q.add_argument("--out")
    q = commands.add_parser("predict", help="Run a selected saved patient-specific model on prepared features.")
    q.add_argument("--input", required=True, type=Path)
    q.add_argument("--seed", type=int, choices=[1070, 1071, 1072], default=1070)
    q.add_argument("--record", type=int, required=True)
    q.add_argument("--model", type=Path, help="Optional custom .keras checkpoint; otherwise use the bundled patient model.")
    q.add_argument("--backend", choices=["numpy", "tensorflow"], default="numpy")
    q.add_argument("--out")
    q = commands.add_parser("prepare", help="Prepare the existing project's CSV/JSON ECG export.")
    q.add_argument("--data-dir", required=True, type=Path)
    q.add_argument("--records", nargs="+", type=int, help="Optional subset for input/inference checks; full train requires all records.")
    q.add_argument("--out")
    q = commands.add_parser("train", help="New training from a complete prepared dataset; does not overwrite reference artifacts.")
    q.add_argument("--prepared-dir", required=True, type=Path)
    q.add_argument("--seeds", nargs="+", type=int, choices=[1070, 1071, 1072], default=[1070, 1071, 1072])
    q.add_argument("--records", nargs="+", type=int, help="Adapt only these records for a development run; output is marked as a subset.")
    q.add_argument("--out")
    return p


def inference(args, output):
    from .model import predict, select_model
    from .metrics import score
    demo = args.command == "demo"
    input_path = ROOT / "examples/demo_input.npz" if demo else args.input.resolve()
    seed, record = (1070, 100) if demo else (args.seed, args.record)
    model = select_model(seed, record) if demo or args.model is None else args.model.resolve()
    data = load_npz(input_path)
    if not {"morphology", "rr_features"}.issubset(data):
        raise ValueError("NPZ requires morphology and rr_features arrays. See docs/DATA.md.")
    if "record_ids" not in data or not np.all(data["record_ids"] == record):
        raise ValueError("Input record_ids must match --record. Patient models are not interchangeable.")
    batch = len(data["morphology"])
    for key in ("record_ids", "original_samples_360", "labels", "subtypes"):
        if key in data and data[key].shape != (batch,):
            raise ValueError(f"Input {key} must have shape (B,) and match the feature rows.")
    if not demo and "labels" in data:
        from .metrics import validate_predictions
        validate_predictions(data["labels"], np.full((batch, 2), .5))
        if "subtypes" in data and not np.array_equal(data["labels"], (data["subtypes"] != "N").astype(np.int8)):
            raise ValueError("Input labels do not follow literal N/non-N mapping.")
    probabilities = predict(model, data["morphology"], data["rr_features"], backend=args.backend)
    predicted = probabilities.argmax(axis=1)
    fields = {"probabilities": probabilities, "predicted_labels": predicted,
              **{k: data[k] for k in ["record_ids", "original_samples_360", "labels", "subtypes"] if k in data}}
    np.savez_compressed(output / "predictions.npz", **fields)
    rows = []
    for i, value in enumerate(predicted):
        row = {"input_row": i, "record": record, "seed": seed,
               "predicted_label": int(value), "predicted_class": ["N", "non-N"][int(value)],
               "score_N": float(probabilities[i, 0]), "score_non_N": float(probabilities[i, 1])}
        if "original_samples_360" in data:
            row["original_sample_360"] = int(data["original_samples_360"][i])
        rows.append(row)
    csv_write(output / "predictions.csv", rows)
    result = {"evidence_kind": "synthetic_demo_inference" if demo else "new_model_inference",
              "backend": args.backend, "model_sha256": sha256(model), "record": record, "seed": seed,
              "examples": len(predicted), "training_executed": False,
              "warning": "Scores are not calibrated clinical probabilities."}
    if demo:
        expected = load_npz(ROOT / "examples/demo_expected.npz")["probabilities"]
        difference = float(np.max(np.abs(probabilities - expected)))
        result["golden_max_absolute_score_difference"] = difference
        result["golden_classes_match"] = bool(np.array_equal(predicted, expected.argmax(axis=1)))
        if difference > 3e-5 or not result["golden_classes_match"]:
            raise ValueError("Demo output differs from the packaged native TensorFlow reference.")
        result["accuracy_not_applicable"] = "Synthetic input has no clinical labels; this demo does not measure ECG accuracy."
    elif "labels" in data:
        result["metrics"] = score(data["labels"], probabilities)
    write_json(output / "inference.json", result)
    manifest(output, args.command, {"input_sha256": sha256(input_path), "model_sha256": sha256(model)}, result)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    output = None
    try:
        if getattr(args, "seeds", None) and len(set(args.seeds)) != len(args.seeds):
            raise ValueError("Seeds must not contain duplicates.")
        output = new_output(args.command, args.out)
        if args.command in ["verify", "report"]:
            from .verification import verify
            result = verify()
            write_json(output / "verification.json", result)
            if args.command == "report":
                from .reports import write_report
                write_report(output, result, include_predictions=not args.no_predictions)
            manifest(output, args.command, {"artifact_manifest_sha256": sha256(ROOT / "reference/artifact_manifest.json")},
                     {"evidence_kind": "saved_prediction_verification", "native_inference_executed": False,
                      "training_executed": False})
            print("PASS: 3 global and 66 personalized checkpoints checked; 41,471 test beats per seed.")
            for key in ["accuracy_percent", "balanced_accuracy_percent", "macro_f1_percent"]:
                row = result["aggregate"][key]
                print(f"{key}: {row['mean']:.4f} ± {row['sample_sd']:.4f}%")
        elif args.command in ["predict", "demo"]:
            result = inference(args, output)
            print(json.dumps(result, indent=2))
        elif args.command == "prepare":
            from .data import prepare
            result = prepare(args.data_dir, output, args.records)
            manifest(output, "prepare", details={"records": result["records"], "full_cohort_prepared": result["full_cohort_prepared"]})
        else:
            from .training import train
            result = train(args.prepared_dir, output, args.seeds, args.records)
            manifest(output, "train", {"preparation_manifest_sha256": sha256(args.prepared_dir / "preparation_manifest.json")},
                     {"evidence_kind": "new_training_run", "seeds": args.seeds, "records": args.records})
        print(f"Output: {output}")
        return 0
    except (ValueError, RuntimeError, FileNotFoundError, KeyError) as exc:
        if output is not None:
            write_json(output / "error.json", {"status": "FAILED", "error": str(exc), "command": args.command})
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
