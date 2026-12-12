from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from export_smp_unet import should_export_tensor, write_weight_file


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "res" / "models" / "faceocc"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def validate_config(config: dict) -> None:
    expected = {
        "architecture": "Unet",
        "encoder": "resnet18",
        "encoder_weights": "imagenet",
        "in_channels": 3,
        "classes": 1,
        "input_size": [256, 256],
        "output": "logits",
        "probability_threshold": 0.5,
    }
    for key, expected_value in expected.items():
        actual = config.get(key)
        if actual != expected_value:
            raise ValueError(
                f"unsupported config {key}={actual!r}; expected {expected_value!r}"
            )
    normalization = config.get("normalization")
    if not isinstance(normalization, dict):
        raise ValueError("config.normalization must be an object")
    if normalization.get("type") != "imagenet":
        raise ValueError("unsupported normalization type")
    if normalization.get("mean") != IMAGENET_MEAN:
        raise ValueError("unsupported normalization mean")
    if normalization.get("std") != IMAGENET_STD:
        raise ValueError("unsupported normalization std")


def map_tensor_name(name: str) -> str:
    if name.startswith("encoder."):
        return "encoder.model." + name[len("encoder.") :]
    return name


def iter_model_tensors(model_dir: Path) -> Iterator[tuple[str, np.ndarray]]:
    model_path = model_dir / "model.safetensors"
    raw = model_path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{model_path}: truncated safetensors header")
    header_length = struct.unpack_from("<Q", raw, 0)[0]
    header_end = 8 + header_length
    if header_end > len(raw):
        raise ValueError(f"{model_path}: truncated safetensors header")
    header = json.loads(raw[8:header_end].decode("utf-8"))
    data = raw[header_end:]

    tensors: list[tuple[str, np.ndarray]] = []
    for name in sorted(header):
        if name == "__metadata__" or not should_export_tensor(name):
            continue
        info = header[name]
        if not isinstance(info, dict) or info.get("dtype") != "F32":
            raise ValueError(f"tensor {name!r} has unsupported dtype")
        shape = tuple(int(dim) for dim in info.get("shape", ()))
        if not shape or any(dim <= 0 for dim in shape):
            raise ValueError(f"tensor {name!r} has an invalid shape")
        start, end = (int(value) for value in info["data_offsets"])
        numel = math.prod(shape)
        if end - start != numel * 4:
            raise ValueError(f"tensor {name!r} has inconsistent data offsets")
        array = np.frombuffer(data, dtype="<f4", count=numel, offset=start)
        tensors.append((map_tensor_name(name), array.reshape(shape)))

    names = [name for name, _ in tensors]
    if len(names) != len(set(names)):
        raise ValueError("tensor name mapping produced duplicates")
    return iter(tensors)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a FaceOcc safetensors file into RKIW version 1."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="directory containing config.json and model.safetensors",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output .rkweight path; defaults to <model-dir>/model.rkweight",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="config.json path; defaults to <model-dir>/config.json",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_dir = Path(args.model_dir)
    config_path = Path(args.config) if args.config is not None else model_dir / "config.json"
    output = Path(args.output) if args.output is not None else model_dir / "model.rkweight"

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        validate_config(config)
        tensors = list(iter_model_tensors(model_dir))
        count = write_weight_file(output, tensors)
        size = output.stat().st_size
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {output} ({count} tensors, {size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
