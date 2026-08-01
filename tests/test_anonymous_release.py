from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_anonymous_release import REQUIRED_FILES, audit_archive, build_archive


class AnonymousReleaseTest(unittest.TestCase):
    def write_required_fixture(self, source: Path) -> None:
        for relative in REQUIRED_FILES:
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture\n", encoding="utf-8")

    def test_archive_excludes_workstation_artifacts_and_is_auditable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source"
            source.mkdir()
            self.write_required_fixture(source)
            (source / "ios" / ".build").mkdir(parents=True)
            (source / "ios" / ".build" / "metadata.txt").write_text("excluded\n", encoding="utf-8")
            (source / "artifacts").mkdir()
            (source / "artifacts" / "run.jsonl").write_text("excluded\n", encoding="utf-8")
            (source / "data" / "calibration").mkdir(parents=True)
            (source / "data" / "calibration" / "blind_annotations.csv").write_text(
                "excluded\n", encoding="utf-8"
            )
            (source / "src" / "__pycache__").mkdir(parents=True)
            (source / "src" / "__pycache__" / "fixture.pyc").write_bytes(b"excluded")
            archive = Path(temp_dir) / "release.zip"

            entry_count = build_archive(source, archive)
            self.assertGreater(entry_count, 0)
            self.assertEqual(audit_archive(archive), entry_count)
            with zipfile.ZipFile(archive) as handle:
                names = handle.namelist()
            self.assertTrue(all("/.build/" not in name for name in names))
            self.assertTrue(all("/artifacts/" not in name for name in names))
            self.assertTrue(all("/data/calibration/" not in name for name in names))
            self.assertTrue(all("__pycache__" not in name for name in names))

    def test_builder_rejects_a_host_specific_path_in_payload(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source"
            source.mkdir()
            self.write_required_fixture(source)
            (source / "notes.txt").write_text("/" + "Users" + "/researcher/private", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "host-specific absolute path"):
                build_archive(source, Path(temp_dir) / "release.zip")


if __name__ == "__main__":
    unittest.main()
