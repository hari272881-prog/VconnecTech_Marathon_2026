"""Inference for the supplied binary checkpoints. TensorFlow is optional."""
from pathlib import Path
import os
import numpy as np
from .common import ROOT, load_npz, sha256


def validate_inputs(morphology, rr):
    x, r = np.asarray(morphology, dtype=np.float32), np.asarray(rr, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (64, 1) or r.shape != (len(x), 4, 1) or not len(x):
        raise ValueError("Inputs must have shapes morphology=(B,64,1), rr_features=(B,4,1), B>0.")
    if not np.isfinite(x).all() or not np.isfinite(r).all() or (r <= 0).any():
        raise ValueError("Inputs must be finite; normalized RR ratios must be positive.")
    return x, r


def numpy_forward(morphology, rr_features, weights):
    """Float64 accumulation reference adapted from supplied model6_architecture.py.

    This is floating-point software, not a quantized or hardware implementation.
    Binary output is determined by the supplied head weights (43 x 2).
    """
    x, r = validate_inputs(morphology, rr_features)
    x, r = x.astype(np.float64), r.astype(np.float64)
    padded = np.pad(x[:, :, 0], ((0, 0), (15, 16)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 32, axis=1)
    conv = np.einsum("btk,kf->btf", windows, weights["conv_kernel"][:, 0, :]) + weights["conv_bias"]
    norm = ((conv - weights["bn_mean"]) / np.sqrt(weights["bn_var"] + 0.001)
            * weights["bn_gamma"] + weights["bn_beta"])
    pooled = np.tanh(norm).max(axis=1)
    for i in range(1, 4):
        r = np.maximum(r @ weights[f"rr{i}_kernel"] + weights[f"rr{i}_bias"], 0)
    fused = np.concatenate([pooled, r.reshape(len(r), 32)], axis=1)
    logits = fused @ weights["head_kernel"] + weights["head_bias"]
    exponent = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exponent / exponent.sum(axis=1, keepdims=True)


def tensorflow_runtime(seed=1070):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install requirements-tensorflow.txt for native Keras inference or training.") from exc
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass  # Runtime may already be initialized by an earlier inference call.
    return tf


def select_model(seed, record):
    path = ROOT / "reference/baseline" / f"seed{seed}" / "patients" / f"record{record}" / "personalized.keras"
    if not path.is_file():
        raise ValueError(f"No saved model for seed {seed}, record {record}.")
    return path


def predict(model_path, morphology, rr_features, backend="numpy", batch_size=256):
    model_path = Path(model_path).resolve()
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    x, r = validate_inputs(morphology, rr_features)
    if backend == "numpy":
        weights_path = model_path.with_suffix(".weights.npz")
        if not weights_path.is_file():
            raise ValueError("Portable weights are missing. Use --backend tensorflow for this .keras file.")
        weights = load_npz(weights_path)
        if str(weights["source_keras_sha256"].item()) != sha256(model_path):
            raise ValueError("Portable weights do not match this source .keras checkpoint.")
        if weights["head_kernel"].shape != (43, 2):
            raise ValueError("Expected a binary head of shape (43,2).")
        return np.concatenate([numpy_forward(x[j:j+batch_size], r[j:j+batch_size], weights)
                               for j in range(0, len(x), batch_size)])
    if backend != "tensorflow":
        raise ValueError("Backend must be numpy or tensorflow.")
    tf = tensorflow_runtime()
    model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
    if model.count_params() != 1223:
        raise ValueError("Expected the 1,223-parameter binary model.")
    return np.concatenate([model({"morphology": x[j:j+batch_size], "rr_features": r[j:j+batch_size]},
                                training=False).numpy() for j in range(0, len(x), batch_size)])


def export_weights(model):
    kernel, bias = model.get_layer("conv1d").get_weights()
    gamma, beta, mean, variance = model.get_layer("batch_norm").get_weights()
    result = {"conv_kernel": kernel, "conv_bias": bias, "bn_gamma": gamma,
              "bn_beta": beta, "bn_mean": mean, "bn_var": variance}
    for i in range(1, 4):
        result[f"rr{i}_kernel"], result[f"rr{i}_bias"] = model.get_layer(f"rr_dense{i}").get_weights()
    result["head_kernel"], result["head_bias"] = model.layers[-1].get_weights()
    if sum(value.size for value in result.values()) != 1223:
        raise ValueError("Unexpected model state size.")
    return result
