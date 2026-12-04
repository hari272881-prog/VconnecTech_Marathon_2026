"""CSV/JSON evidence, readable HTML and presentation PNGs from saved predictions."""
import base64
import html
from pathlib import Path
import numpy as np
from .common import ROOT, SEEDS, csv_write, read_json, write_json
from .metrics import METRICS, score
from .verification import baseline_parts

DISPLAY = {"accuracy_percent": "Accuracy", "balanced_accuracy_percent": "Balanced accuracy",
           "macro_f1_percent": "Macro F1", "N_F1": "N F1", "non_N_F1": "Non-N F1",
           "non_N_precision": "Non-N precision", "non_N_recall": "Non-N recall",
           "weighted_f1_percent": "Weighted F1", "MCC": "MCC"}


def prediction_rows(data, seed, record, source="stored_reference_predictions"):
    p = data["probabilities"]
    pred = p.argmax(axis=1)
    for i in range(len(pred)):
        yield {"seed": seed, "record": record,
               "original_sample_360": int(data["original_samples_360"][i]),
               "time_seconds": float(data["original_samples_360"][i] / 360),
               "annotation": str(data["subtypes"][i]), "true_label": int(data["labels"][i]),
               "predicted_label": int(pred[i]), "score_N": float(p[i, 0]),
               "score_non_N": float(p[i, 1]), "correct": bool(pred[i] == data["labels"][i]),
               "prediction_source": source}


def write_report(output, verification, include_predictions=True):
    """Every matrix/count belongs to one seed; three seeds are not three datasets."""
    summary = [{"metric": key, "display_name": DISPLAY[key], **verification["aggregate"][key],
                "unit": "unitless" if key == "MCC" else "percent"} for key in METRICS]
    csv_write(output / "metrics_summary.csv", summary)
    csv_write(output / "metrics_per_seed.csv", [{"seed": r["seed"], **{k: r[k] for k in METRICS}}
                                                for r in verification["per_seed"]])
    per_record, annotation_by_seed = [], {}
    for seed in SEEDS:
        pooled = []
        rows = []
        for record, folder, data in baseline_parts(seed):
            m = score(data["labels"], data["probabilities"])
            per_record.append({"seed": seed, "record": record, "N_support": m["class_counts"][0],
                               "non_N_support": m["class_counts"][1],
                               **{k: m[k] for k in METRICS}})
            pooled.append(data)
            if include_predictions:
                rows.extend(prediction_rows(data, seed, record))
        if include_predictions:
            csv_write(output / f"predictions_seed{seed}.csv", rows)
        sub = np.concatenate([d["subtypes"] for d in pooled])
        y = np.concatenate([d["labels"] for d in pooled])
        pred = np.concatenate([d["probabilities"] for d in pooled]).argmax(axis=1)
        annotation_by_seed[seed] = {str(symbol): (int((sub == symbol).sum()),
            float(100 * (pred[sub == symbol] == y[sub == symbol]).mean())) for symbol in np.unique(sub)}
    annotation = []
    for symbol in sorted(set().union(*(set(x) for x in annotation_by_seed.values()))):
        entries = [annotation_by_seed[s][symbol] for s in SEEDS]
        if len(set(n for n, _ in entries)) != 1:
            raise ValueError("Subtype support differs between seeds.")
        values = [v for _, v in entries]
        annotation.append({"annotation": symbol, "test_support_per_seed": entries[0][0],
                           "correct_binary_label_recall_mean_percent": float(np.mean(values)),
                           "sample_sd_percent": float(np.std(values, ddof=1)),
                           "interpretation": "Predicted N" if symbol == "N" else "Predicted non-N; not subtype recognition"})
    csv_write(output / "metrics_per_record.csv", per_record)
    csv_write(output / "annotation_detection.csv", annotation)
    write_json(output / "summary.json", {**verification, "annotation_detection": annotation,
        "evidence_kind": "recomputed_from_packaged_saved_predictions",
        "new_inference_executed": False, "new_training_executed": False})
    matrices = [{"seed": r["seed"], "labels": ["N", "non-N"],
                 "true_rows_predicted_columns": r["confusion_matrix_true_rows_predicted_columns"]}
                for r in verification["per_seed"]]
    write_json(output / "confusion_matrices.json", matrices)
    make_plots(output, summary, matrices, annotation)
    md = ["# RhythmGuard five-minute software baseline", "",
          "Evidence: metrics recomputed from the packaged stored predictions. No new training or inference.", "",
          "41,471 unique test beats per seed, 22 records, three seeds. This is not an ensemble.", "",
          "| Metric | Mean ± sample SD |", "|---|---:|"]
    for r in summary:
        digits = 4 if r["metric"] == "MCC" else 2
        suffix = "" if r["metric"] == "MCC" else "%"
        md.append(f"| {r['display_name']} | {r['mean']:.{digits}f} ± {r['sample_sd']:.{digits}f}{suffix} |")
    md += ["", "## Qualifications", ""] + ["- " + q for q in verification["qualifications"]]
    md += ["- Annotation detection is binary-label recall, not separate subtype F1.",
           "- No hardware latency, power, resource use or clinical deployment results are supplied.", ""]
    (output / "summary.md").write_text("\n".join(md), encoding="utf-8")
    write_html(output, summary, verification, annotation)


def make_plots(output, summary, matrices, annotation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    selected = [r for r in summary if r["metric"] in ("accuracy_percent", "balanced_accuracy_percent", "macro_f1_percent")]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    bars = ax.bar([r["display_name"] for r in selected], [r["mean"] for r in selected],
                  yerr=[r["sample_sd"] for r in selected], color="#1976ad", capsize=6)
    ax.set(ylim=(0, 104), ylabel="Percent", title="Stored five-minute software results: mean ± sample SD, 3 seeds")
    for bar, row in zip(bars, selected):
        ax.text(bar.get_x()+bar.get_width()/2, row["mean"]+1.8, f"{row['mean']:.2f}%", ha="center")
    fig.savefig(output / "metrics_overview.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, row in zip(axes, matrices):
        cm = np.asarray(row["true_rows_predicted_columns"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=31000)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["N", "non-N"], yticklabels=["N", "non-N"],
               xlabel="Predicted", ylabel="True", title=f"Seed {row['seed']}")
        for (i, j), count in np.ndenumerate(cm):
            ax.text(j, i, f"{count:,}", ha="center", va="center", color="white" if count > 16000 else "black")
    fig.suptitle("41,471 test beats in each seed; counts are not pooled across seeds")
    fig.savefig(output / "confusion_matrices.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    x = np.arange(len(annotation))
    ax.bar(x, [r["correct_binary_label_recall_mean_percent"] for r in annotation],
           yerr=[r["sample_sd_percent"] for r in annotation], capsize=3,
           color=["#b23c34" if r["annotation"] in ["J", "j"] else "#1976ad" for r in annotation])
    ax.set(xticks=x, xticklabels=[f"{r['annotation']}\nn={r['test_support_per_seed']}" for r in annotation],
           ylim=(0, 118), ylabel="Correct binary-label recall (%)",
           title="Annotation-conditioned detection; not subtype identification")
    fig.savefig(output / "annotation_detection.png", dpi=170); plt.close(fig)


def write_html(output, summary, verification, annotation):
    esc = html.escape
    rows = "".join(f"<tr><td>{esc(r['display_name'])}</td><td>{r['mean']:.4f}</td>"
                   f"<td>{r['sample_sd']:.4f}</td><td>{esc(r['unit'])}</td></tr>" for r in summary)
    limitations = "".join(f"<li>{esc(q)}</li>" for q in verification["qualifications"])
    figures = "".join('<figure><img alt="'+esc(title)+'" src="data:image/png;base64,'+
                      base64.b64encode((output / name).read_bytes()).decode()+
                      '"><figcaption>'+esc(title)+'</figcaption></figure>'
                      for name, title in [("metrics_overview.png", "Mean and sample SD across three seeds"),
                      ("confusion_matrices.png", "Counts shown separately for each seed"),
                      ("annotation_detection.png", "Detection of the correct binary label by original annotation")])
    text = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RhythmGuard software results</title><style>
body{{font:16px/1.55 system-ui,sans-serif;color:#183047;max-width:1120px;margin:auto;padding:32px;background:#f8fafc}}
h1,h2{{color:#12385a}}.status{{padding:16px;border-left:5px solid #1976ad;background:#e7f2fa}}
table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:10px;border:1px solid #ccd9e3;text-align:left}}
th{{background:#17466b;color:white}}figure{{margin:30px 0;background:white;padding:15px}}img{{max-width:100%;height:auto}}
figcaption{{color:#4b5f70}}code{{background:#e9eef4;padding:2px 5px}}@media print{{body{{background:white;padding:0}}figure{{break-inside:avoid}}}}
</style><h1>RhythmGuard: five-minute software baseline</h1>
<p class="status"><strong>PASS: saved evidence verified.</strong> These metrics were recomputed from saved predictions.
This report does not represent a new training run, new model inference, or an FPGA measurement.</p>
<p>22 DS2 records; 41,471 retained test beats per seed (30,457 N, 11,014 non-N).
Seeds: 1070, 1071, 1072. Means and sample standard deviations describe seed variation, not confidence intervals.</p>
<h2>Aggregate metrics</h2><table><tr><th>Metric</th><th>Mean</th><th>Sample SD</th><th>Unit</th></tr>{rows}</table>
{figures}<h2>Interpretation and limitations</h2><ul>{limitations}
<li>The classifier has two outputs. Annotation-conditioned recall is not a subtype F1 score.</li>
<li>High aggregate metrics hide poor J/j detection. Tiny subtype supports do not establish reliability.</li>
<li>These are floating-point software results. No clinical or hardware deployment claim is made.</li></ul>
<h2>Files for reviewers</h2><p>Use <code>metrics_summary.csv</code> for tables,
<code>metrics_per_seed.csv</code> for seed variation, <code>metrics_per_record.csv</code> for record-level checks,
<code>annotation_detection.csv</code> for minority-type analysis, and <code>run_manifest.json</code> for provenance.</p>
<p>Per-beat CSVs, when requested, identify the record, original 360 Hz sample, true annotation and both output scores.
Scores are not calibrated clinical probabilities. Raw ECG waveforms are not distributed with this report.</p></html>'''
    (output / "report.html").write_text(text, encoding="utf-8")
