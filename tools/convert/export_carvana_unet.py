from __future__ import annotations

import argparse
import sys
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from export_smp_unet import should_export_tensor, write_weight_file


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "res" / "models" / "carvana"
DEFAULT_CHECKPOINT = DEFAULT_MODEL_DIR / "unet_carvana_scale1.0_epoch2.pth"
DEFAULT_URL = (
    "https://github.com/milesial/Pytorch-UNet/releases/download/v3.0/"
    "unet_carvana_scale1.0_epoch2.pth"
)


def download_checkpoint(destination: Path, url: str = DEFAULT_URL) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {destination}", file=sys.stderr)
    urllib.request.urlretrieve(url, destination)


def load_state_dict(checkpoint: Path) -> dict:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "torch is not installed; install tools/convert/requirements-reference.txt"
        ) from exc

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{checkpoint} does not contain a state dict")
    return state


def iter_state_dict_tensors(state: dict) -> Iterator[tuple[str, np.ndarray]]:
    for name in sorted(state):
        if not should_export_tensor(name):
            continue
        value = state[name]
        if not hasattr(value, "detach"):
            raise ValueError(f"tensor {name!r} is not a torch tensor")
        array = value.detach().cpu().float().numpy()
        if array.ndim < 1 or array.ndim > 4:
            raise ValueError(f"tensor {name!r} has unsupported rank {array.ndim}")
        if any(dim <= 0 for dim in array.shape):
            raise ValueError(f"tensor {name!r} has a non-positive dimension")
        yield name, np.ascontiguousarray(array, dtype="<f4")


def validate_state_dict(state: dict) -> None:
    required = {
        "inc.double_conv.0.weight",
        "inc.double_conv.3.weight",
        "down1.maxpool_conv.1.double_conv.0.weight",
        "down2.maxpool_conv.1.double_conv.0.weight",
        "down3.maxpool_conv.1.double_conv.0.weight",
        "down4.maxpool_conv.1.double_conv.0.weight",
        "up1.up.weight",
        "up1.conv.double_conv.0.weight",
        "up2.up.weight",
        "up2.conv.double_conv.0.weight",
        "up3.up.weight",
        "up3.conv.double_conv.0.weight",
        "up4.up.weight",
        "up4.conv.double_conv.0.weight",
        "outc.conv.weight",
        "outc.conv.bias",
    }
    missing = sorted(required - set(state))
    if missing:
        raise ValueError("checkpoint is missing tensors: " + ", ".join(missing))

    inc_shape = tuple(int(dim) for dim in state["inc.double_conv.0.weight"].shape)
    if inc_shape != (64, 3, 3, 3):
        raise ValueError(f"unexpected input convolution shape {inc_shape}")
    out_shape = tuple(int(dim) for dim in state["outc.conv.weight"].shape)
    if out_shape != (2, 64, 1, 1):
        raise ValueError(f"unexpected output convolution shape {out_shape}")


def export_reference(state: dict, model_dir: Path) -> None:
    from pytorch_unet import UNet

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "torch is not installed; install tools/convert/requirements-reference.txt"
        ) from exc

    model = UNet(n_channels=3, n_classes=2)
    model.load_state_dict(state)
    model.eval()

    generator = torch.Generator().manual_seed(0)
    image = torch.rand(1, 3, 64, 96, generator=generator)
    with torch.no_grad():
        output = model(image)

    write_weight_file(
        model_dir / "reference_input.rkiw",
        [("input", image.numpy())],
    )
    write_weight_file(
        model_dir / "reference_output.rkiw",
        [("output", output.numpy())],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert the Carvana Pytorch-UNet checkpoint into RKIW version 1."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Carvana .pth checkpoint path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output .rkweight path; defaults to <model-dir>/model.rkweight",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="download the checkpoint if it does not exist",
    )
    parser.add_argument(
        "--export-reference",
        action="store_true",
        help="write reference_input.rkiw and reference_output.rkiw",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    checkpoint = Path(args.checkpoint)
    model_dir = checkpoint.parent
    output = Path(args.output) if args.output is not None else model_dir / "model.rkweight"

    try:
        if not checkpoint.exists():
            if args.download:
                download_checkpoint(checkpoint)
            else:
                raise FileNotFoundError(
                    f"{checkpoint} does not exist; pass --download or download {DEFAULT_URL}"
                )
        state = load_state_dict(checkpoint)
        validate_state_dict(state)
        tensors = list(iter_state_dict_tensors(state))
        count = write_weight_file(output, tensors)
        size = output.stat().st_size
        if args.export_reference:
            export_reference(state, model_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {output} ({count} tensors, {size} bytes)")
    if args.export_reference:
        print(f"Wrote {model_dir / 'reference_input.rkiw'}")
        print(f"Wrote {model_dir / 'reference_output.rkiw'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
