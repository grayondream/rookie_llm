import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_carvana_unet


def minimal_state() -> dict:
    return {
        "inc.double_conv.0.weight": torch.zeros(64, 3, 3, 3),
        "inc.double_conv.3.weight": torch.zeros(64, 64, 3, 3),
        "down1.maxpool_conv.1.double_conv.0.weight": torch.zeros(1),
        "down2.maxpool_conv.1.double_conv.0.weight": torch.zeros(1),
        "down3.maxpool_conv.1.double_conv.0.weight": torch.zeros(1),
        "down4.maxpool_conv.1.double_conv.0.weight": torch.zeros(1),
        "up1.up.weight": torch.zeros(1),
        "up1.conv.double_conv.0.weight": torch.zeros(1),
        "up2.up.weight": torch.zeros(1),
        "up2.conv.double_conv.0.weight": torch.zeros(1),
        "up3.up.weight": torch.zeros(1),
        "up3.conv.double_conv.0.weight": torch.zeros(1),
        "up4.up.weight": torch.zeros(1),
        "up4.conv.double_conv.0.weight": torch.zeros(1),
        "outc.conv.weight": torch.zeros(2, 64, 1, 1),
        "outc.conv.bias": torch.zeros(2),
    }


class StateDictValidationTest(unittest.TestCase):
    def test_accepts_expected_shapes(self):
        export_carvana_unet.validate_state_dict(minimal_state())

    def test_rejects_missing_tensor(self):
        state = minimal_state()
        del state["up3.up.weight"]

        with self.assertRaisesRegex(ValueError, "up3.up.weight"):
            export_carvana_unet.validate_state_dict(state)

    def test_rejects_wrong_input_shape(self):
        state = minimal_state()
        state["inc.double_conv.0.weight"] = torch.zeros(32, 3, 3, 3)

        with self.assertRaisesRegex(ValueError, "input convolution"):
            export_carvana_unet.validate_state_dict(state)


class TensorIterationTest(unittest.TestCase):
    def test_skips_num_batches_tracked_and_converts_to_float32(self):
        state = {
            "b": torch.tensor([1], dtype=torch.int64),
            "a": torch.tensor([2.0], dtype=torch.float64),
            "a.num_batches_tracked": torch.tensor(3, dtype=torch.int64),
        }

        tensors = list(export_carvana_unet.iter_state_dict_tensors(state))

        self.assertEqual([name for name, _ in tensors], ["a", "b"])
        self.assertEqual(tensors[0][1].dtype.name, "float32")
        self.assertEqual(tensors[1][1].dtype.name, "float32")


if __name__ == "__main__":
    unittest.main()
