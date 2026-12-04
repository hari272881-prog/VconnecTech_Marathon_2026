"""Export a compatible native Keras checkpoint after a synthetic numerical check."""
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rhythmguard.common import sha256
from rhythmguard.model import export_weights, numpy_forward, tensorflow_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    path = args.model.resolve()
    if path.suffix != ".keras":
        parser.error("Expected a .keras checkpoint.")
    destination = path.with_suffix(".weights.npz")
    if destination.exists():
        parser.error(f"Preserving existing file: {destination}")
    tf = tensorflow_runtime()
    model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
    weights = export_weights(model)
    if weights["head_kernel"].shape != (43, 2):
        parser.error("Expected the compatible binary 43-to-2 head.")
    rng = np.random.default_rng(20261204)
    x = rng.normal(0, .25, (8, 64, 1)).astype(np.float32)
    x[:, 0, :] = 0
    r = rng.uniform(.6, 1.6, (8, 4, 1)).astype(np.float32)
    native = model({"morphology":x, "rr_features":r}, training=False).numpy()
    portable = numpy_forward(x, r, weights)
    if not np.allclose(native, portable, atol=3e-5, rtol=3e-5) or not np.array_equal(native.argmax(1), portable.argmax(1)):
        parser.error("Synthetic native/NumPy agreement check failed.")
    np.savez_compressed(destination, **weights, source_keras_sha256=np.asarray(sha256(path)))
    print(f"Saved {destination}; 8 synthetic inputs checked; max score difference {np.max(np.abs(native-portable)):.3g}.")
    print("No real-data accuracy evaluation or training was performed.")


if __name__ == "__main__":
    main()
