import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import download_models


class LoadManifestTest(unittest.TestCase):
    def test_resolves_local_dir_relative_to_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "res" / "model.json"
            manifest.parent.mkdir()
            manifest.write_text(
                json.dumps(
                    [
                        {
                            "repo_id": "smp-test-models/unet-tu-resnet18",
                            "revision": "8bce85a933fbaf9104835d1075407d316e1b60e0",
                            "local_dir": "models/unet-tu-resnet18",
                            "allow_patterns": ["config.json", "*.safetensors"],
                            "ignore_patterns": [".gitattributes"],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            specs = download_models.load_manifest(manifest)

            self.assertEqual(len(specs), 1)
            spec = specs[0]
            self.assertEqual(spec.repo_id, "smp-test-models/unet-tu-resnet18")
            self.assertEqual(
                spec.revision, "8bce85a933fbaf9104835d1075407d316e1b60e0"
            )
            self.assertEqual(
                spec.local_dir, (root / "res" / "models" / "unet-tu-resnet18").resolve()
            )
            self.assertEqual(spec.allow_patterns, ("config.json", "*.safetensors"))
            self.assertEqual(spec.ignore_patterns, (".gitattributes",))

    def test_invalid_json_error_includes_manifest_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "model.json"
            manifest.write_text("{not json", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"model\.json: invalid JSON"):
                download_models.load_manifest(manifest)


class DownloadModelsTest(unittest.TestCase):
    def test_forwards_snapshot_download_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = download_models.ModelSpec(
                repo_id="owner/model",
                revision="abc123",
                local_dir=Path(tmp) / "models" / "model",
                allow_patterns=("config.json", "*.safetensors"),
                ignore_patterns=(".gitattributes",),
            )
            calls = []

            def fake_downloader(**kwargs):
                calls.append(kwargs)
                return str(spec.local_dir)

            paths = download_models.download_models(
                [spec], fake_downloader, token="hf_test"
            )

            self.assertTrue(spec.local_dir.is_dir())
            self.assertEqual(paths, [spec.local_dir])
            self.assertEqual(
                calls,
                [
                    {
                        "repo_id": "owner/model",
                        "revision": "abc123",
                        "local_dir": str(spec.local_dir),
                        "allow_patterns": ["config.json", "*.safetensors"],
                        "ignore_patterns": [".gitattributes"],
                        "token": "hf_test",
                    }
                ],
            )


class MainTest(unittest.TestCase):
    def test_check_only_validates_manifest_without_downloading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "res" / "model.json"
            manifest.parent.mkdir()
            manifest.write_text(
                json.dumps(
                    [
                        {
                            "repo_id": "owner/model",
                            "revision": "abc123",
                            "local_dir": "models/model",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            output = io.StringIO()

            with redirect_stdout(output):
                code = download_models.main(
                    ["--check-only", "--manifest", str(manifest)]
                )

            self.assertEqual(code, 0)
            self.assertIn("owner/model@abc123", output.getvalue())
            self.assertFalse((root / "res" / "models").exists())

    def test_invalid_manifest_returns_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "model.json"
            manifest.write_text("{not json", encoding="utf-8")
            error = io.StringIO()

            with redirect_stderr(error):
                code = download_models.main(["--manifest", str(manifest)])

            self.assertEqual(code, 2)
            self.assertIn("error:", error.getvalue())

    def test_download_failure_returns_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "res" / "model.json"
            manifest.parent.mkdir()
            manifest.write_text(
                json.dumps(
                    [
                        {
                            "repo_id": "owner/model",
                            "revision": "abc123",
                            "local_dir": "models/model",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            error = io.StringIO()

            def failing_downloader(**kwargs):
                raise RuntimeError("network down")

            with redirect_stderr(error):
                code = download_models.main(
                    ["--manifest", str(manifest)], downloader=failing_downloader
                )

            self.assertEqual(code, 1)
            self.assertIn("network down", error.getvalue())


if __name__ == "__main__":
    unittest.main()
