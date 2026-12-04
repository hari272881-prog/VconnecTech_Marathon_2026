"""Portable baseline training adapter; full real-data rerun is not bundled evidence.

The network, finite shuffled batches, optimizer resets and chronological local
selection follow the supplied model6_binary_global_sampling.py and
model6_record_swap_5min.py. This module never runs on import.
"""
from pathlib import Path
import math
import numpy as np
from .common import ROOT, csv_write, load_npz, read_json, sha256, write_json
from .metrics import aggregate, score
from .model import export_weights, tensorflow_runtime

ORDER = list("NLRejASJaEV")
SUPERCLASS = {**dict.fromkeys("NLRej", 0), **dict.fromkeys("ASJa", 1), **dict.fromkeys("EV", 2)}


def initial_weights(training, seed):
    signals = training["morphology"][:, :, 0].astype(np.float64)
    symbols = training["subtypes"]
    kernels = []
    for symbol in ORDER:
        mask = symbols == symbol
        if not mask.any():
            mask = np.isin(symbols, [s for s in ORDER if SUPERCLASS[s] == SUPERCLASS[symbol]])
        mean = signals[mask].mean(axis=0) if mask.any() else np.zeros(64)
        kernels.append(mean[16:48])
    weights = {"conv_kernel": np.asarray(kernels, dtype=np.float32).T[:, None, :],
               "conv_bias": np.zeros(11, np.float32), "bn_gamma": np.ones(11, np.float32),
               "bn_beta": np.zeros(11, np.float32), "bn_mean": np.zeros(11, np.float32),
               "bn_var": np.ones(11, np.float32)}
    rng = np.random.default_rng(seed)
    for name, fan_in, fan_out in [("rr1", 1, 32), ("rr2", 32, 16), ("rr3", 16, 8)]:
        limit = np.sqrt(6 / (fan_in + fan_out))
        weights[name + "_kernel"] = rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)
        weights[name + "_bias"] = np.zeros(fan_out, np.float32)
    rng = np.random.default_rng(seed + 1)
    weights["head_kernel"] = rng.uniform(-np.sqrt(6 / 45), np.sqrt(6 / 45), (43, 2)).astype(np.float32)
    weights["head_bias"] = np.zeros(2, np.float32)
    return weights


def build_model(tf, weights):
    layers, constant = tf.keras.layers, tf.keras.initializers.Constant
    x = layers.Input((64, 1), dtype="float32", name="morphology")
    z = layers.Conv1D(11, 32, padding="same", use_bias=True, name="conv1d",
                      kernel_initializer=constant(weights["conv_kernel"]),
                      bias_initializer=constant(weights["conv_bias"]))(x)
    z = layers.BatchNormalization(epsilon=.001, momentum=.99, name="batch_norm",
        gamma_initializer=constant(weights["bn_gamma"]), beta_initializer=constant(weights["bn_beta"]),
        moving_mean_initializer=constant(weights["bn_mean"]), moving_variance_initializer=constant(weights["bn_var"]))(z)
    z = layers.GlobalMaxPooling1D(name="global_max_pool")(layers.Activation("tanh", name="tanh")(z))
    r_input = layers.Input((4, 1), dtype="float32", name="rr_features")
    r = r_input
    for i, units in enumerate([32, 16, 8], 1):
        r = layers.Dense(units, activation="relu", name=f"rr_dense{i}",
                         kernel_initializer=constant(weights[f"rr{i}_kernel"]),
                         bias_initializer=constant(weights[f"rr{i}_bias"]))(r)
    r = layers.Flatten(name="rr_flatten")(r)
    combined = layers.Concatenate(name="concatenate")([z, r])
    out = layers.Dense(2, activation="softmax", name="N_vs_nonN",
                       kernel_initializer=constant(weights["head_kernel"]),
                       bias_initializer=constant(weights["head_bias"]))(combined)
    model = tf.keras.Model({"morphology": x, "rr_features": r_input}, out, name="Model6_binary")
    if model.count_params() != 1223:
        raise ValueError("Model parameter count changed.")
    return model


class Engine:
    def __init__(self, tf, model):
        self.tf, self.model = tf, model
        self.optimizer = tf.keras.optimizers.Adam(.001, beta_1=.9, beta_2=.999, epsilon=1e-7)
        self.optimizer.build(model.trainable_variables)

        @tf.function(input_signature=[tf.TensorSpec([None, 64, 1], tf.float32),
                      tf.TensorSpec([None, 4, 1], tf.float32), tf.TensorSpec([None, 2], tf.float32)])
        def step(x, r, labels):
            with tf.GradientTape() as tape:
                prediction = model({"morphology": x, "rr_features": r}, training=True)
                loss = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(labels, prediction))
            gradients = tape.gradient(loss, model.trainable_variables)
            self.optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            return loss

        self.step = step

    def reset(self, weights, learning_rate):
        self.model.set_weights(weights)
        for variable in self.optimizer.variables:
            variable.assign(self.tf.zeros_like(variable))
        self.optimizer.learning_rate.assign(learning_rate)

    def predict(self, data):
        return np.concatenate([self.model({key: data[key][j:j+512] for key in ["morphology", "rr_features"]},
                                          training=False).numpy() for j in range(0, len(data["labels"]), 512)])

    def epoch(self, data, rng):
        order = rng.permutation(len(data["labels"]))
        total = 0.0
        for j in range(0, len(order), 64):
            rows = order[j:j+64]
            loss = float(self.step(data["morphology"][rows], data["rr_features"][rows],
                                  np.eye(2, dtype=np.float32)[data["labels"][rows]]).numpy())
            if not np.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            total += len(rows) * loss
        return total / len(order)


def save_model(model, path):
    model.save(path)
    weights = export_weights(model)
    np.savez_compressed(path.with_suffix(".weights.npz"), **weights,
                        source_keras_sha256=np.asarray(sha256(path)))


def train(prepared, output, seeds, records=None):
    prepared = Path(prepared).resolve()
    config = read_json(ROOT / "configs/baseline_5min.json")
    info = read_json(prepared / "preparation_manifest.json")
    receipt = read_json(prepared / "run_manifest.json")
    if receipt.get("operation") != "prepare":
        raise ValueError("Expected a completed preparation run manifest.")
    for name, expected in receipt["outputs_sha256"].items():
        candidate = (prepared / name).resolve()
        if not candidate.is_relative_to(prepared) or not candidate.is_file() or sha256(candidate) != expected:
            raise ValueError(f"Prepared input changed or missing: {name}")
    if not info["full_cohort_prepared"] or info["global_class_counts"] != config["expected_DS1_counts"]:
        raise ValueError("Training requires a complete preparation with baseline DS1 class counts.")
    expected_sources = {x["file"]: x["sha256"] for x in read_json(ROOT / "configs/source_file_sha256.json")}
    source_valid = all(info["source_files"].get(f"{record}{suffix}", {}).get("sha256") ==
                       expected_sources.get(f"{record}{suffix}")
                       for record in config["DS1"] + config["DS2"]
                       for suffix in ("_ekg.csv", "_ekg.json", "_annotations_1.csv"))
    if not info["all_source_files_match_original_export"] or not source_valid:
        raise ValueError("For the baseline trainer, source files must match the preserved source fingerprints.")
    selected_records = config["DS2"] if records is None else records
    if not set(selected_records).issubset(config["DS2"]) or len(set(selected_records)) != len(selected_records):
        raise ValueError("Select unique DS2 records.")
    training = load_npz(prepared / "DS1_full.npz")
    if np.bincount(training["labels"], minlength=2).tolist() != config["expected_DS1_counts"]:
        raise ValueError("Prepared DS1 labels differ from the required counts.")
    write_json(output / "training_config.json", {**config, "executed_seeds": seeds,
               "executed_records": selected_records, "evidence_kind": "new_training_run",
               "full_baseline_cohort": records is None and seeds == config["seeds"]})
    per_seed = []
    for seed in seeds:
        tf = tensorflow_runtime(seed)
        model = build_model(tf, initial_weights(training, seed))
        engine = Engine(tf, model)
        engine.reset(model.get_weights(), .001)
        folder = output / f"seed{seed}"
        folder.mkdir()
        rng, buffer, losses, history = np.random.default_rng(seed), np.empty(0, np.int64), [], []
        for update in range(config["global_updates"]):
            while len(buffer) < 512:
                buffer = np.r_[buffer, rng.permutation(len(training["labels"]))]
            rows, buffer = buffer[:512], buffer[512:]
            loss = float(engine.step(training["morphology"][rows], training["rr_features"][rows],
                                     np.eye(2, dtype=np.float32)[training["labels"][rows]]).numpy())
            if not np.isfinite(loss):
                raise ValueError("Nonfinite global training loss.")
            losses.append(loss)
            if (update+1) % 100 == 0:
                history.append({"updates": update+1, "mean_last100_batch_loss": float(np.mean(losses[-100:]))})
                csv_write(folder / "global_history.csv", history)
                print(f"Seed {seed}: global updates {update+1}/1400", flush=True)
        save_model(model, folder / "global_DS1.keras")
        base, pooled_labels, pooled_probabilities, per_record = model.get_weights(), [], [], []
        for record in selected_records:
            src = prepared / "records" / f"record{record}"
            local_train = load_npz(src / "selection_train.npz")
            validation = load_npz(src / "selection_validation.npz")
            if not len(local_train["labels"]) or not len(validation["labels"]):
                raise ValueError(f"Empty local development partition: {record}")
            engine.reset(base, .0001)
            rng, rows = np.random.default_rng(seed), []
            best_epoch, best_f1 = 0, -1.0
            for epoch in range(50):
                loss = engine.epoch(local_train, rng)
                metrics = score(validation["labels"], engine.predict(validation))
                rows.append({"epoch": epoch+1, "training_loss": loss,
                             "validation_macro_f1_percent": metrics["macro_f1_percent"]})
                if metrics["macro_f1_percent"] > best_f1:
                    best_epoch, best_f1 = epoch+1, metrics["macro_f1_percent"]
            destination = folder / "patients" / f"record{record}"
            destination.mkdir(parents=True)
            csv_write(destination / "selection_history.csv", rows)
            # Freeze the duration before reading or predicting the later test partition.
            write_json(destination / "frozen_selection.json", {"seed": seed, "record": record,
                       "selected_epoch": best_epoch, "test_used_for_selection": False})
            engine.reset(base, .0001)
            adaptation, rng = load_npz(src / "adaptation.npz"), np.random.default_rng(seed)
            for _ in range(best_epoch):
                engine.epoch(adaptation, rng)
            save_model(model, destination / "personalized.keras")
            test = load_npz(src / "test.npz")
            probabilities = engine.predict(test)
            reloaded = tf.keras.models.load_model(destination / "personalized.keras", compile=False, safe_mode=True)
            check = reloaded({k: test[k][:64] for k in ["morphology", "rr_features"]}, training=False).numpy()
            if not np.allclose(check, probabilities[:64], atol=1e-7):
                raise ValueError("Native model reload changed outputs.")
            metrics = score(test["labels"], probabilities)
            write_json(destination / "metrics.json", metrics)
            np.savez_compressed(destination / "predictions.npz", probabilities=probabilities,
                **{k: test[k] for k in ["labels", "subtypes", "record_ids", "original_samples_360"]})
            pooled_labels.append(test["labels"]); pooled_probabilities.append(probabilities)
            per_record.append({"record": record, "selected_epoch": best_epoch,
                               "accuracy_percent": metrics["accuracy_percent"], "macro_f1_percent": metrics["macro_f1_percent"]})
            print(f"Seed {seed}: adapted record {record}; selected epoch {best_epoch}", flush=True)
        csv_write(folder / "metrics_per_record.csv", per_record)
        metrics = score(np.concatenate(pooled_labels), np.concatenate(pooled_probabilities))
        per_seed.append({"seed": seed, **metrics})
        write_json(folder / "metrics.json", metrics)
        tf.keras.backend.clear_session()
    summary = {"evidence_kind": "new_training_run", "per_seed": per_seed,
               "aggregate": aggregate(per_seed) if len(per_seed) > 1 else None,
               "not_guaranteed_bit_identical_to_historical_windows_run": True}
    write_json(output / "training_summary.json", summary)
    return summary
