import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_smp_unet


EXPECTED_CONFIG = {
    "_model_class": "Unet",
    "activation": None,
    "aux_params": None,
    "classes": 1,
    "decoder_attention_type": None,
    "decoder_channels": [256, 128, 64, 32, 16],
    "decoder_use_batchnorm": True,
    "encoder_depth": 5,
    "encoder_name": "tu-resnet18",
    "encoder_weights": "imagenet",
    "in_channels": 3,
}


class ConfigTest(unittest.TestCase):
    def test_validates_expected_config(self):
        export_smp_unet.validate_config(dict(EXPECTED_CONFIG))

    def test_rejects_wrong_encoder(self):
        config = dict(EXPECTED_CONFIG)
        config["encoder_name"] = "resnet18"

        with self.assertRaisesRegex(ValueError, "tu-resnet18"):
            export_smp_unet.validate_config(config)


class TensorSelectionTest(unittest.TestCase):
    def test_selects_only_float_weights(self):
        self.assertFalse(
            export_smp_unet.should_export_tensor(
                "encoder.model.bn1.num_batches_tracked"
            )
        )
        self.assertTrue(
            export_smp_unet.should_export_tensor("encoder.model.conv1.weight")
        )


class WeightWriterTest(unittest.TestCase):
    def test_writes_round_trip_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.rkweight"
            tensors = [
                ("b", np.array([5.0, 6.0], dtype=np.float32)),
                ("a", np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)),
            ]

            count = export_smp_unet.write_weight_file(path, tensors)

            self.assertEqual(count, 2)
            data = path.read_bytes()
            self.assertEqual(data[:4], b"RKIW")
            version, dtype, tensor_count = struct.unpack_from("<III", data, 4)
            self.assertEqual((version, dtype, tensor_count), (1, 0, 2))

            offset = 16
            parsed = []
            for _ in range(tensor_count):
                name_length = struct.unpack_from("<I", data, offset)[0]
                offset += 4
                name = data[offset : offset + name_length].decode("utf-8")
                offset += name_length
                rank = struct.unpack_from("<I", data, offset)[0]
                offset += 4
                dims = struct.unpack_from("<" + "q" * rank, data, offset)
                offset += 8 * rank
                numel = int(np.prod(dims))
                values = np.frombuffer(
                    data, dtype="<f4", count=numel, offset=offset
                ).copy()
                offset += 4 * numel
                parsed.append((name, dims, values))

            self.assertEqual([item[0] for item in parsed], ["a", "b"])
            self.assertEqual(parsed[0][1], (2, 2))
            np.testing.assert_array_equal(
                parsed[0][2], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            )
            self.assertEqual(parsed[1][1], (2,))
            np.testing.assert_array_equal(
                parsed[1][2], np.array([5.0, 6.0], dtype=np.float32)
            )
            self.assertEqual(offset, len(data))


class ReferenceExportTest(unittest.TestCase):
    def test_missing_torch_reference_export_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(
                json.dumps(EXPECTED_CONFIG), encoding="utf-8"
            )
            (model_dir / "input-tensor.pth").write_bytes(b"")
            (model_dir / "output-tensor.pth").write_bytes(b"")
            with mock.patch.object(
                export_smp_unet,
                "iter_model_tensors",
                return_value=[("w", np.zeros((1,), dtype=np.float32))],
            ), mock.patch.object(
                export_smp_unet,
                "load_torch_tensor",
                side_effect=RuntimeError("torch missing"),
            ):
                code = export_smp_unet.main(["--model-dir", str(model_dir)])

            self.assertEqual(code, 1)


class TorchTensorTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_loads_python_tensor_pickle(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tensor.pth"
            expected = np.arange(6, dtype=np.float32).reshape(2, 3)
            torch.save(torch.from_numpy(expected), path)

            actual = export_smp_unet.load_torch_tensor(path)

            self.assertEqual(actual.dtype, np.dtype("<f4"))
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
