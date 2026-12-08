from __future__ import annotations

import argparse
import json
import struct
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "res" / "models" / "unet-tu-resnet18"
EXPECTED_DECODER_CHANNELS = [256, 128, 64, 32, 16]
MAX_NAME_LENGTH = 4096


def validate_config(config: dict) -> None:
    expected = {
        "_model_class": "Unet",
        "encoder_name": "tu-resnet18",
        "encoder_depth": 5,
        "decoder_channels": EXPECTED_DECODER_CHANNELS,
        "decoder_use_batchnorm": True,
        "decoder_attention_type": None,
        "in_channels": 3,
        "classes": 1,
        "activation": None,
        "aux_params": None,
    }
    for key, expected_value in expected.items():
        actual = config.get(key)
        if actual != expected_value:
            raise ValueError(
                f"unsupported config {key}={actual!r}; expected {expected_value!r}"
            )


def should_export_tensor(name: str) -> bool:
    return not name.endswith("num_batches_tracked")


def write_weight_file(
    output: Path, tensors: Sequence[tuple[str, np.ndarray]]
) -> int:
    ordered = sorted(tensors, key=lambda item: item[0])
    if len(ordered) > 0xFFFFFFFF:
        raise ValueError("too many tensors for RKIW version 1")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        handle.write(b"RKIW")
        handle.write(struct.pack("<III", 1, 0, len(ordered)))
        for name, array in ordered:
            name_bytes = name.encode("utf-8")
            if not name_bytes or len(name_bytes) > MAX_NAME_LENGTH:
                raise ValueError(f"invalid tensor name length for {name!r}")
            values = np.ascontiguousarray(array, dtype="<f4")
            if values.ndim < 1 or values.ndim > 4:
                raise ValueError(f"tensor {name!r} has unsupported rank {values.ndim}")
            dims = tuple(int(dim) for dim in values.shape)
            if any(dim <= 0 for dim in dims):
                raise ValueError(f"tensor {name!r} has a non-positive dimension")

            handle.write(struct.pack("<I", len(name_bytes)))
            handle.write(name_bytes)
            handle.write(struct.pack("<I", len(dims)))
            handle.write(struct.pack("<" + "q" * len(dims), *dims))
            handle.write(values.tobytes(order="C"))
    return len(ordered)


def iter_model_tensors(model_dir: Path) -> Iterator[tuple[str, np.ndarray]]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "safetensors is not installed; run "
            "`python3 -m pip install -r tools/convert/requirements.txt`"
        ) from exc

    model_path = model_dir / "model.safetensors"
    with safe_open(str(model_path), framework="numpy") as handle:
        for name in sorted(handle.keys()):
            if not should_export_tensor(name):
                continue
            array = handle.get_tensor(name)
            if array.dtype != np.float32:
                raise ValueError(
                    f"tensor {name!r} has dtype {array.dtype}; expected float32"
                )
            yield name, np.ascontiguousarray(array, dtype="<f4")


def load_torch_tensor(path: Path) -> np.ndarray:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "torch is not installed; install PyTorch to export input/output tensors"
        ) from exc

    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.is_tensor(tensor):
        raise ValueError(f"{path} does not contain a tensor")
    array = tensor.detach().cpu().to(torch.float32).numpy()
    return np.ascontiguousarray(array, dtype="<f4")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert an SMP UNet safetensors file into RKIW version 1."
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
    parser.add_argument(
        "--skip-io",
        action="store_true",
        help="do not export input-tensor.pth/output-tensor.pth to RKIW",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_dir = Path(args.model_dir)
    config_path = Path(args.config) if args.config is not None else model_dir / "config.json"
    output = Path(args.output) if args.output is not None else model_dir / "model.rkweight"

    io_outputs = []
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        validate_config(config)
        tensors = list(iter_model_tensors(model_dir))
        count = write_weight_file(output, tensors)
        size = output.stat().st_size

        if not args.skip_io:
            for source_name, dest_name, tensor_name in (
                ("input-tensor.pth", "input.rkiw", "input"),
                ("output-tensor.pth", "output.rkiw", "output"),
            ):
                source = model_dir / source_name
                if not source.exists():
                    continue
                try:
                    array = load_torch_tensor(source)
                except RuntimeError as exc:
                    print(f"warning: {exc}", file=sys.stderr)
                    break
                destination = model_dir / dest_name
                write_weight_file(destination, [(tensor_name, array)])
                io_outputs.append(destination)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {output} ({count} tensors, {size} bytes)")
    for path in io_outputs:
        print(f"Wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
