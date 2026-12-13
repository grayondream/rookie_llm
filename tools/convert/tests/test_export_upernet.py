import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_upernet


class TensorSelectionTest(unittest.TestCase):
    def test_filters_auxiliary_head_and_batch_counters(self):
        self.assertFalse(
            export_upernet.should_export_tensor(
                "auxiliary_head.classifier.weight"
            )
        )
        self.assertFalse(
            export_upernet.should_export_tensor(
                "decode_head.bottleneck.batch_norm.num_batches_tracked"
            )
        )
        self.assertTrue(
            export_upernet.should_export_tensor("decode_head.classifier.weight")
        )


class TensorTransformTest(unittest.TestCase):
    def state(self):
        return {
            "backbone.encoder.stages.0.layers.0.layer_scale_parameter": np.array(
                [2.0, 3.0], dtype=np.float32
            ),
            "backbone.encoder.stages.0.layers.0.pwconv1.weight": np.ones(
                (4, 2), dtype=np.float32
            ),
            "backbone.encoder.stages.0.layers.0.pwconv2.weight": np.ones(
                (2, 4), dtype=np.float32
            ),
            "backbone.encoder.stages.0.layers.0.pwconv2.bias": np.ones(
                (2,), dtype=np.float32
            ),
            "auxiliary_head.classifier.weight": np.ones(
                (150, 512, 1, 1), dtype=np.float32
            ),
            "decode_head.bottleneck.batch_norm.num_batches_tracked": np.array(
                0, dtype=np.int64
            ),
        }

    def test_reshapes_pointwise_linear_weights(self):
        tensors = dict(export_upernet.transform_tensors(self.state()))

        self.assertNotIn(
            "backbone.encoder.stages.0.layers.0.layer_scale_parameter", tensors
        )
        self.assertEqual(
            tensors["backbone.encoder.stages.0.layers.0.pwconv1.weight"].shape,
            (4, 2, 1, 1),
        )
        self.assertEqual(
            tensors["backbone.encoder.stages.0.layers.0.pwconv2.weight"].shape,
            (2, 4, 1, 1),
        )

    def test_folds_layer_scale_into_pwconv2(self):
        tensors = dict(export_upernet.transform_tensors(self.state()))

        np.testing.assert_array_equal(
            tensors["backbone.encoder.stages.0.layers.0.pwconv2.weight"][0],
            np.full((4, 1, 1), 2.0, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            tensors["backbone.encoder.stages.0.layers.0.pwconv2.weight"][1],
            np.full((4, 1, 1), 3.0, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            tensors["backbone.encoder.stages.0.layers.0.pwconv2.bias"],
            np.array([2.0, 3.0], dtype=np.float32),
        )

    def test_drops_auxiliary_head_and_batch_counter(self):
        names = {name for name, _ in export_upernet.transform_tensors(self.state())}

        self.assertNotIn("auxiliary_head.classifier.weight", names)
        self.assertNotIn(
            "decode_head.bottleneck.batch_norm.num_batches_tracked", names
        )

    def test_rejects_missing_layer_scale(self):
        state = self.state()
        del state["backbone.encoder.stages.0.layers.0.layer_scale_parameter"]

        with self.assertRaisesRegex(ValueError, "layer_scale_parameter"):
            list(export_upernet.transform_tensors(state))


class ValidationTest(unittest.TestCase):
    def test_rejects_missing_required_tensor(self):
        state = {
            "backbone.embeddings.patch_embeddings.weight": np.zeros(
                (128, 3, 4, 4), dtype=np.float32
            ),
            "backbone.encoder.stages.2.layers.26.pwconv1.weight": np.zeros(
                (2048, 512), dtype=np.float32
            ),
        }

        with self.assertRaisesRegex(ValueError, "decode_head.classifier.weight"):
            export_upernet.validate_state_dict(state)

    def test_accepts_representative_required_shapes(self):
        state = {
            "backbone.embeddings.patch_embeddings.weight": np.zeros(
                (128, 3, 4, 4), dtype=np.float32
            ),
            "backbone.encoder.stages.2.layers.26.pwconv1.weight": np.zeros(
                (2048, 512), dtype=np.float32
            ),
            "decode_head.classifier.weight": np.zeros(
                (150, 512, 1, 1), dtype=np.float32
            ),
            "decode_head.classifier.bias": np.zeros((150,), dtype=np.float32),
        }

        export_upernet.validate_state_dict(state)


if __name__ == "__main__":
    unittest.main()
