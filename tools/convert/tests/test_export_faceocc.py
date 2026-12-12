import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_faceocc


VALID_CONFIG = {
    "architecture": "Unet",
    "encoder": "resnet18",
    "encoder_weights": "imagenet",
    "in_channels": 3,
    "classes": 1,
    "input_size": [256, 256],
    "normalization": {
        "type": "imagenet",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "output": "logits",
    "probability_threshold": 0.5,
}


def write_safetensors(path: Path, tensors: list[tuple[str, np.ndarray, str]]) -> None:
    header = {}
    payload = bytearray()
    for name, array, dtype in tensors:
        values = np.ascontiguousarray(array)
        start = len(payload)
        payload.extend(values.tobytes())
        header[name] = {
            "dtype": dtype,
            "shape": list(values.shape),
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class ConfigTest(unittest.TestCase):
    def test_validates_expected_config(self):
        export_faceocc.validate_config(dict(VALID_CONFIG))

    def test_rejects_wrong_encoder(self):
        config = dict(VALID_CONFIG)
        config["encoder"] = "tu-resnet18"

        with self.assertRaisesRegex(ValueError, "resnet18"):
            export_faceocc.validate_config(config)

    def test_rejects_wrong_normalization(self):
        config = dict(VALID_CONFIG)
        config["normalization"] = {
            "type": "imagenet",
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        }

        with self.assertRaisesRegex(ValueError, "mean"):
            export_faceocc.validate_config(config)


class TensorMappingTest(unittest.TestCase):
    def test_maps_encoder_names_to_timm_model_prefix(self):
        self.assertEqual(
            export_faceocc.map_tensor_name("encoder.conv1.weight"),
            "encoder.model.conv1.weight",
        )
        self.assertEqual(
            export_faceocc.map_tensor_name("decoder.blocks.0.conv1.0.weight"),
            "decoder.blocks.0.conv1.0.weight",
        )

    def test_reads_and_renames_safetensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            write_safetensors(
                model_dir / "model.safetensors",
                [
                    (
                        "encoder.conv1.weight",
                        np.array([[[[1.0]]]], dtype=np.float32),
                        "F32",
                    ),
                    (
                        "decoder.blocks.0.conv1.0.weight",
                        np.array([[[[2.0]]]], dtype=np.float32),
                        "F32",
                    ),
                    (
                        "encoder.bn1.num_batches_tracked",
                        np.array(0, dtype=np.int64),
                        "I64",
                    ),
                ],
            )

            tensors = list(export_faceocc.iter_model_tensors(model_dir))

            self.assertEqual(
                [name for name, _ in tensors],
                [
                    "decoder.blocks.0.conv1.0.weight",
                    "encoder.model.conv1.weight",
                ],
            )
            np.testing.assert_array_equal(
                tensors[0][1], np.array([[[[2.0]]]], dtype=np.float32)
            )
            np.testing.assert_array_equal(
                tensors[1][1], np.array([[[[1.0]]]], dtype=np.float32)
            )


if __name__ == "__main__":
    unittest.main()
