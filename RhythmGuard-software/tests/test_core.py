from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rhythmguard import cli, verification
from rhythmguard.common import load_npz, new_output, read_json, sha256
from rhythmguard.data import backward_difference, load_record, normalize_segments, partition, rr_features, segment
from rhythmguard.metrics import aggregate, score
from rhythmguard.model import predict, select_model, validate_inputs


class PreprocessingTests(unittest.TestCase):
    def test_rr_past_means_and_window_limits(self):
        rr, valid, pairs = rr_features([0, 360, 1080, 1440, 2880])
        np.testing.assert_array_equal(valid, [False, True, True, True, False])
        np.testing.assert_allclose(rr[1], [1, 2, 1, 2])
        np.testing.assert_allclose(rr[2], [4/3, 2/3, 4/3, 2/3])
        altered, _, _ = rr_features([0, 360, 1080, 1440, 36000])
        np.testing.assert_array_equal(rr[1:3], altered[1:3])
        long = np.r_[0, np.cumsum(np.arange(1, 503))] * 360
        features, _, pairs = rr_features(long)
        np.testing.assert_allclose(features[450],
            [450/410.5, 451/410.5, 450/250.5, 451/250.5])

    def test_flat_windows_and_derivative(self):
        np.testing.assert_array_equal(normalize_segments([[2, 3, 4], [7, 7, 7]]),
                                      [[-1, 0, 1], [0, 0, 0]])
        np.testing.assert_array_equal(backward_difference([[1, 3, 2, 2]]), [[0, 2, -1, 0]])

    def test_midpoint_clip_and_edge_repeat(self):
        signal = np.arange(100, dtype=np.float32)
        window = segment(signal, 40, 20, 60)
        np.testing.assert_array_equal(window, np.r_[np.full(22, 30), np.arange(30, 50), np.full(22, 49)])
        edge = segment(signal, 2)
        np.testing.assert_array_equal(edge[:30], np.zeros(30))
        self.assertEqual(edge.shape, (64,))

    def test_partition_boundary_purge(self):
        seconds = np.asarray([1, 238, 239, 240, 241, 298, 299, 300, 301, 302])
        data = {"original_samples_360": seconds * 360, "samples_128": seconds * 128,
                "pre_post_seconds": np.ones((len(seconds), 2)), "row": np.arange(len(seconds))}
        parts = partition(data)
        self.assertEqual(parts["selection_train"]["row"].tolist(), [0, 1])
        self.assertEqual(parts["selection_validation"]["row"].tolist(), [4, 5])
        self.assertEqual(parts["test"]["row"].tolist(), [8, 9])
        self.assertTrue(set(parts["adaptation"]["row"]).isdisjoint(parts["test"]["row"]))

    def test_csv_json_record_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            signal = np.sin(np.arange(3600) / 17)
            (folder / "100_ekg.json").write_text(json.dumps({"fs":360,"sig_name":["MLII"],"sig_len":3600}))
            (folder / "100_ekg.csv").write_text("MLII\n" + "\n".join(map(str, signal)))
            (folder / "100_annotations_1.csv").write_text("index,annotation_symbol\n360,N\n720,L\n1080,V\n1440,N\n1800,+\n2160,N\n")
            data = load_record(folder, 100)
            self.assertEqual(data["morphology"].shape, (3, 64, 1))
            self.assertEqual(data["rr_features"].shape, (3, 4, 1))
            self.assertEqual(data["labels"].tolist(), [1, 1, 0])
            np.testing.assert_array_equal(data["morphology"][:, 0, 0], 0)
            self.assertEqual(data["samples_128"].tolist(), [256, 384, 512])


class EvidenceTests(unittest.TestCase):
    def test_saved_baseline(self):
        value = verification.verify()
        self.assertEqual(value["status"], "PASS")
        self.assertEqual(value["test_beats_per_seed"], 41471)
        self.assertAlmostEqual(value["aggregate"]["balanced_accuracy_percent"]["mean"], 94.9978, places=4)
        self.assertFalse(value["training_executed"])

    def test_checksum_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "reference").mkdir()
            target = root / "data.bin"
            target.write_bytes(b"original")
            (root / "reference/artifact_manifest.json").write_text(json.dumps({"sha256":{"data.bin":sha256(target)}}))
            target.write_bytes(b"changed")
            with patch.object(verification, "ROOT", root), self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verification.verify()

    def test_fixed_metrics_and_absent_class(self):
        p = np.asarray([[.8,.2],[.2,.8],[.1,.9],[.7,.3]])
        value = score([0, 0, 1, 1], p)
        self.assertEqual(value["confusion_matrix_true_rows_predicted_columns"], [[1,1],[1,1]])
        self.assertEqual(value["balanced_accuracy_percent"], 50)
        self.assertEqual(value["MCC"], 0)
        self.assertEqual(score([0], [[1,0]])["absent_true_classes"], ["non-N"])
        with self.assertRaises(ValueError):
            score([0], [[np.nan, 0]])
        with self.assertRaises(ValueError):
            aggregate([value])

    def test_golden_inference_and_batching(self):
        data = load_npz(ROOT / "examples/demo_input.npz")
        expected = load_npz(ROOT / "examples/demo_expected.npz")["probabilities"]
        model = select_model(1070, 100)
        actual = predict(model, data["morphology"], data["rr_features"], batch_size=3)
        np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-5)
        np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
        with self.assertRaises(ValueError):
            validate_inputs(data["morphology"], np.zeros((8,4,1)))

    def test_output_preservation_and_wrong_patient_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = new_output("test", root / "output")
            (output / "keep.txt").write_text("existing")
            with self.assertRaisesRegex(ValueError, "not empty"):
                new_output("test", output)
            data = load_npz(ROOT / "examples/demo_input.npz")
            path = root / "input.npz"
            np.savez_compressed(path, **data)
            with contextlib.redirect_stderr(io.StringIO()):
                status = cli.main(["predict", "--input", str(path), "--record", "103", "--out", str(root / "bad")])
            self.assertEqual(status, 2)
            self.assertIn("record_ids must match", read_json(root / "bad/error.json")["error"])
            self.assertFalse((root / "bad/predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
