from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "res" / "model.json"
Downloader = Callable[..., str]


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    revision: str
    local_dir: Path
    allow_patterns: tuple[str, ...] = ()
    ignore_patterns: tuple[str, ...] = ()


def _require_string(entry: dict[str, Any], key: str, index: int) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"models[{index}].{key} must be a non-empty string")
    return value.strip()


def _optional_strings(
    entry: dict[str, Any], key: str, index: int
) -> tuple[str, ...]:
    value = entry.get(key, [])
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(
            f"models[{index}].{key} must be a list of non-empty strings"
        )
    return tuple(item.strip() for item in value)


def load_manifest(manifest_path: Path) -> list[ModelSpec]:
    manifest_path = manifest_path.resolve()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{manifest_path}: invalid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(f"{manifest_path}: top-level value must be a list")

    specs: list[ModelSpec] = []
    for index, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ValueError(f"models[{index}] must be an object")

        repo_id = _require_string(entry, "repo_id", index)
        revision = entry.get("revision", "main")
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError(f"models[{index}].revision must be a non-empty string")

        local_dir = Path(_require_string(entry, "local_dir", index))
        if not local_dir.is_absolute():
            local_dir = manifest_path.parent / local_dir
        specs.append(
            ModelSpec(
                repo_id=repo_id,
                revision=revision.strip(),
                local_dir=local_dir.resolve(),
                allow_patterns=_optional_strings(entry, "allow_patterns", index),
                ignore_patterns=_optional_strings(entry, "ignore_patterns", index),
            )
        )

    if not specs:
        raise ValueError(f"{manifest_path}: model list is empty")
    return specs


def download_models(
    specs: Sequence[ModelSpec], downloader: Downloader, token: str | None = None
) -> list[Path]:
    downloaded: list[Path] = []
    for spec in specs:
        spec.local_dir.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "local_dir": str(spec.local_dir),
        }
        if spec.allow_patterns:
            kwargs["allow_patterns"] = list(spec.allow_patterns)
        if spec.ignore_patterns:
            kwargs["ignore_patterns"] = list(spec.ignore_patterns)
        if token:
            kwargs["token"] = token
        downloaded.append(Path(downloader(**kwargs)))
    return downloaded


def _snapshot_download(**kwargs: Any) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed; run "
            "`python3 -m pip install -r scripts/python/requirements.txt`"
        ) from exc
    return snapshot_download(**kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download the models listed in res/model.json with the official "
            "Hugging Face Hub client."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="model manifest path (default: res/model.json)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate the manifest and print resolved targets without downloading",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face token; the HF_TOKEN environment variable is used by default",
    )
    return parser


def main(
    argv: Sequence[str] | None = None, *, downloader: Downloader = _snapshot_download
) -> int:
    args = build_parser().parse_args(argv)
    try:
        specs = load_manifest(args.manifest)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.check_only:
        for spec in specs:
            print(f"{spec.repo_id}@{spec.revision} -> {spec.local_dir}")
        return 0

    try:
        paths = download_models(specs, downloader, token=args.token)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
