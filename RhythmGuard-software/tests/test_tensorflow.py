from pathlib import Path
import os
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rhythmguard.common import load_npz, read_json
from rhythmguard.model import export_weights, numpy_forward, tensorflow_runtime
from rhythmguard.training import Engine, build_model, save_model


@unittest.skipUnless(os.environ.get("RHYTHMGUARD_TEST_TF") == "1", "Set RHYTHMGUARD_TEST_TF=1 for native checks")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tf = tensorflow_runtime()
        cls.data = load_npz(ROOT / "examples/demo_input.npz")

    def test_all_69_saved_models(self):
        tf = self.tf
        rows = read_json(ROOT / "reference/portable_export_checks.json")["checks"]
        self.assertEqual(len(rows), 69)
        for row in rows:
            with self.subTest(model=row["model"]):
                path = ROOT / row["model"]
                model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
                self.assertEqual(model.count_params(), 1223)
                self.assertEqual(sum(int(np.prod(v.shape)) for v in model.trainable_variables), 1201)
                actual = model({k:self.data[k] for k in ["morphology", "rr_features"]}, training=False).numpy()
                weights = load_npz(path.with_suffix(".weights.npz"))
                expected = numpy_forward(self.data["morphology"], self.data["rr_features"], weights)
                np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-5)
                np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
                tf.keras.backend.clear_session()

    def test_training_update_reset_and_serialization(self):
        tf = self.tf
        weights = load_npz(ROOT / "reference/baseline/seed1070/global_DS1.weights.npz")
        model, native = build_model(tf, weights), build_model(tf, weights)
        engine = Engine(tf, model)
        native.compile(optimizer=tf.keras.optimizers.Adam(.001, beta_1=.9, beta_2=.999, epsilon=1e-7),
                       loss="categorical_crossentropy", jit_compile=False)
        initial = model.get_weights()
        labels = np.eye(2, dtype=np.float32)[np.arange(8) % 2]
        inputs = {k:self.data[k] for k in ["morphology", "rr_features"]}
        loss = float(engine.step(inputs["morphology"], inputs["rr_features"], labels).numpy())
        native_loss = float(native.train_on_batch(inputs, labels))
        self.assertAlmostEqual(loss, native_loss, places=5)
        for a, b in zip(model.get_weights(), native.get_weights()):
            np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-6)
        self.assertEqual(int(engine.optimizer.iterations.numpy()), 1)
        self.assertTrue(any(not np.array_equal(a,b) for a,b in zip(initial,model.get_weights())))
        engine.reset(initial, .0001)
        for a, b in zip(initial, model.get_weights()):
            np.testing.assert_array_equal(a, b)
        for variable in engine.optimizer.variables:
            if variable is not engine.optimizer.learning_rate:
                np.testing.assert_array_equal(variable.numpy(), np.zeros(variable.shape))
        self.assertAlmostEqual(float(engine.optimizer.learning_rate.numpy()), .0001, places=9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.keras"
            save_model(model, path)
            reloaded = tf.keras.models.load_model(path, compile=False, safe_mode=True)
            np.testing.assert_allclose(model(inputs, training=False).numpy(),
                                       reloaded(inputs, training=False).numpy(), atol=1e-7)
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    unittest.main()
