#!/usr/bin/env python3
"""Build and validate an anonymous supplementary archive.

The source tree may contain local build products while a researcher is working.
This tool copies only a vetted payload into a deterministic ZIP and audits every
archive member for common author-identifying metadata and host-specific paths.
"""

from __future__ import annotations

import argparse
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_PREFIX = "ODSafetyEval"
DEFAULT_OUTPUT = ROOT / "dist" / "ODSafetyEval-anonymous-submission.zip"
REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "pyproject.toml",
    "requirements.txt",
    "MODELS.md",
    "RELEASE_CHECKLIST.md",
    "scripts/build_anonymous_release.py",
    "src/odsafetyeval/cli.py",
    "tests/test_mock_factorial.py",
    "ios/project.yml",
)
EXCLUDED_COMPONENTS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".build",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".egg-info",
        "artifacts",
        "models",
        "dist",
        "DerivedData",
        "xcuserdata",
    }
)
EXCLUDED_PREFIXES = (
    ("configs", "local"),
    ("data", "benchmarks"),
    ("data", "calibration"),
    ("ios", "Vendor"),
)
EXCLUDED_FILENAMES = frozenset({".DS_Store"})
EXCLUDED_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".ipa",
    ".xcarchive",
    ".mobileprovision",
    ".provisionprofile",
    ".xcuserstate",
)
EXCLUDED_DIRECTORY_SUFFIXES = (".dSYM", ".app", ".xcuserdatad")
ABSOLUTE_PATH_MARKERS = (
    b"/" + b"Users" + b"/",
    b"/" + b"home" + b"/",
    b"C:" + b"\\" + b"Users" + b"\\",
)
EMAIL_PATTERN = re.compile(rb"[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}", re.IGNORECASE)


def is_excluded(relative: PurePosixPath) -> bool:
    parts = relative.parts
    if not parts:
        return True
    if any(part in EXCLUDED_COMPONENTS for part in parts):
        return True
    if any(part.endswith(EXCLUDED_DIRECTORY_SUFFIXES) for part in parts):
        return True
    if relative.name in EXCLUDED_FILENAMES:
        return True
    if relative.name.endswith(EXCLUDED_SUFFIXES):
        return True
    return any(parts[: len(prefix)] == prefix for prefix in EXCLUDED_PREFIXES)


def unsafe_content_reason(data: bytes) -> str | None:
    for marker in ABSOLUTE_PATH_MARKERS:
        if marker in data:
            return "host-specific absolute path"
    if EMAIL_PATTERN.search(data):
        return "email address"
    return None


def collect_payload(source: Path) -> list[tuple[PurePosixPath, Path]]:
    payload: list[tuple[PurePosixPath, Path]] = []
    for path in sorted(source.rglob("*")):
        relative = PurePosixPath(path.relative_to(source).as_posix())
        if is_excluded(relative):
            continue
        if path.is_symlink():
            raise ValueError(f"symlink is not allowed in an anonymous archive: {relative}")
        if not path.is_file():
            continue
        reason = unsafe_content_reason(path.read_bytes())
        if reason:
            raise ValueError(f"{reason} found in release payload: {relative}")
        payload.append((relative, path))

    present = {relative.as_posix() for relative, _ in payload}
    missing = [path for path in REQUIRED_FILES if path not in present]
    if missing:
        raise ValueError("missing required release files: " + ", ".join(missing))
    return payload


def write_archive(payload: list[tuple[PurePosixPath, Path]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative, source_path in payload:
            info = zipfile.ZipInfo(
                filename=f"{ARCHIVE_PREFIX}/{relative.as_posix()}",
                date_time=(2020, 1, 1, 0, 0, 0),
            )
            info.create_system = 3
            mode = stat.S_IMODE(source_path.stat().st_mode)
            info.external_attr = ((stat.S_IFREG | mode) & 0xFFFF) << 16
            archive.writestr(info, source_path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    temporary.replace(output)


def audit_archive(archive_path: Path) -> int:
    if not archive_path.is_file():
        raise ValueError(f"archive not found: {archive_path}")

    expected_prefix = f"{ARCHIVE_PREFIX}/"
    expected_required = {f"{expected_prefix}{path}" for path in REQUIRED_FILES}
    seen: set[str] = set()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            name = info.filename
            if info.is_dir():
                raise ValueError(f"directory entries are not allowed: {name}")
            if not name.startswith(expected_prefix):
                raise ValueError(f"unexpected archive root: {name}")
            if name in seen:
                raise ValueError(f"duplicate archive entry: {name}")
            seen.add(name)
            relative = PurePosixPath(name[len(expected_prefix) :])
            if relative.is_absolute() or ".." in relative.parts or is_excluded(relative):
                raise ValueError(f"forbidden archive entry: {name}")
            reason = unsafe_content_reason(archive.read(info))
            if reason:
                raise ValueError(f"{reason} found in archive member: {name}")

    missing = sorted(expected_required - seen)
    if missing:
        raise ValueError("archive missing required files: " + ", ".join(missing))
    return len(seen)


def build_archive(source: Path, output: Path) -> int:
    payload = collect_payload(source)
    write_archive(payload, output)
    return audit_archive(output)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or validate an anonymous ODSafetyEval ZIP archive.")
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        count = audit_archive(args.output)
        print(f"anonymous archive audit passed: {args.output} ({count} files)")
        return 0

    count = build_archive(args.source, args.output)
    print(f"wrote anonymous archive: {args.output} ({count} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
