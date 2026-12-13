from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from export_smp_unet import write_weight_file


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "res" / "models" / "upernet-convnext-base"
MAX_NAME_LENGTH = 4096


def should_export_tensor(name: str) -> bool:
    if name.startswith("auxiliary_head."):
        return False
    return not name.endswith("num_batches_tracked")


def _scale_for(state: dict, name: str) -> np.ndarray:
    prefix = name.rsplit(".", 2)[0]
    scale_name = prefix + ".layer_scale_parameter"
    if scale_name not in state:
        raise ValueError(f"missing {scale_name} for {name}")
    return np.asarray(state[scale_name], dtype="<f4")


def transform_tensors(state: dict) -> Iterator[tuple[str, np.ndarray]]:
    for name in sorted(state):
        if not should_export_tensor(name):
            continue
        array = np.asarray(state[name], dtype="<f4")
        if name.endswith(".layer_scale_parameter"):
            continue
        if name.endswith(".pwconv1.weight"):
            if array.ndim != 2:
                raise ValueError(f"{name} must be rank 2, got {array.shape}")
            yield name, np.ascontiguousarray(array[:, :, None, None], dtype="<f4")
            continue
        if name.endswith(".pwconv2.weight"):
            if array.ndim != 2:
                raise ValueError(f"{name} must be rank 2, got {array.shape}")
            scale = _scale_for(state, name)
            if scale.shape != (array.shape[0],):
                raise ValueError(f"{name} scale shape {scale.shape} is invalid")
            folded = array[:, :, None, None] * scale[:, None, None, None]
            yield name, np.ascontiguousarray(folded, dtype="<f4")
            continue
        if name.endswith(".pwconv2.bias"):
            scale = _scale_for(state, name)
            if scale.shape != array.shape:
                raise ValueError(f"{name} scale shape {scale.shape} is invalid")
            yield name, np.ascontiguousarray(array * scale, dtype="<f4")
            continue
        yield name, np.ascontiguousarray(array, dtype="<f4")


def validate_state_dict(state: dict) -> None:
    required = {
        "backbone.embeddings.patch_embeddings.weight": (128, 3, 4, 4),
        "backbone.encoder.stages.2.layers.26.pwconv1.weight": (2048, 512),
        "decode_head.classifier.weight": (150, 512, 1, 1),
        "decode_head.classifier.bias": (150,),
    }
    for name, shape in required.items():
        if name not in state:
            raise ValueError(f"checkpoint is missing tensor {name}")
        actual = tuple(int(dim) for dim in np.asarray(state[name]).shape)
        if actual != shape:
            raise ValueError(f"{name} has shape {actual}; expected {shape}")


def load_state_dict(model_dir: Path) -> dict:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "safetensors is not installed; run "
            "`python3 -m pip install -r tools/convert/requirements.txt`"
        ) from exc

    model_path = model_dir / "model.safetensors"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} does not exist")
    with safe_open(str(model_path), framework="numpy") as handle:
        return {name: handle.get_tensor(name) for name in handle.keys()}


def export_reference(model_dir: Path, image_size: int = 64) -> None:
    try:
        import torch
        from transformers import UperNetForSemanticSegmentation
    except ImportError as exc:
        raise RuntimeError(
            "torch/transformers are required for reference export; install "
            "tools/convert/requirements-reference.txt"
        ) from exc

    model = UperNetForSemanticSegmentation.from_pretrained(str(model_dir)).eval()
    generator = torch.Generator().manual_seed(0)
    image = torch.rand(1, 3, image_size, image_size, generator=generator)
    with torch.no_grad():
        output = model(pixel_values=image, output_hidden_states=True)
        features = model.backbone(pixel_values=image, output_hidden_states=True).feature_maps

    write_weight_file(model_dir / "reference_input.rkiw", [("input", image.numpy())])
    write_weight_file(model_dir / "reference_output.rkiw", [("output", output.logits.numpy())])
    write_weight_file(
        model_dir / "reference_features.rkiw",
        [(f"stage{index + 1}", feature.numpy()) for index, feature in enumerate(features)],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert openmmlab/upernet-convnext-base safetensors into RKIW v1."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="directory containing model.safetensors",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output .rkweight path; defaults to <model-dir>/model.rkweight",
    )
    parser.add_argument(
        "--export-reference",
        action="store_true",
        help="write 64x64 input/output/feature reference tensors",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_dir = Path(args.model_dir)
    output = Path(args.output) if args.output is not None else model_dir / "model.rkweight"

    try:
        state = load_state_dict(model_dir)
        validate_state_dict(state)
        tensors = list(transform_tensors(state))
        count = write_weight_file(output, tensors)
        if args.export_reference:
            export_reference(model_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {output} ({count} tensors, {output.stat().st_size} bytes)")
    if args.export_reference:
        print(f"Wrote {model_dir / 'reference_input.rkiw'}")
        print(f"Wrote {model_dir / 'reference_output.rkiw'}")
        print(f"Wrote {model_dir / 'reference_features.rkiw'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
