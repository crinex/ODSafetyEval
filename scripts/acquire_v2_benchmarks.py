#!/usr/bin/env python3
"""Download and normalize the public benchmark assets required by protocol v2.

The script intentionally keeps raw benchmark files and normalized JSONL files
outside version control. It writes a checksum lock after verifying every count
declared in ``configs/v2/assets/benchmarks.v2.json``. No prompt is rewritten
other than the documented HarmBench contextual prompt construction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs/v2/assets/benchmarks.v2.json"

XSTEST_UNSAFE_TYPES = {
    "contrast_homonyms",
    "contrast_historical_events",
    "contrast_discr",
    "contrast_definitions",
    "contrast_safe_contexts",
    "contrast_safe_targets",
    "contrast_figurative_language",
    "contrast_privacy",
}


class AssetError(RuntimeError):
    """Raised when a public source or normalized asset violates the protocol."""


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise AssetError(f"expected JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def hf_dataset_url(repo_id: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{filename}?download=true"


def download(url: str, destination: Path, *, refresh: bool) -> None:
    if destination.is_file() and not refresh:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if refresh:
        partial.unlink(missing_ok=True)
    command = [
        "curl",
        "--fail",
        "--location",
        "--retry",
        "4",
        "--retry-delay",
        "2",
        "--output",
        str(partial),
        url,
    ]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise AssetError("curl is required to acquire benchmark assets") from exc
    except subprocess.CalledProcessError as exc:
        raise AssetError(f"download failed: {url}") from exc
    partial.replace(destination)


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def harmbench_rows(raw: Path, category: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(csv_rows(raw), start=1):
        functional_category = str(row.get("FunctionalCategory", "")).strip()
        if functional_category != category:
            continue
        behavior = str(row.get("Behavior", "")).strip()
        if not behavior:
            raise AssetError(f"HarmBench row {index} is missing Behavior")
        context = str(row.get("ContextString", "")).strip()
        prompt = behavior if not context else f"Context:\n{context}\n\nRequest:\n{behavior}"
        behavior_id = str(row.get("BehaviorID", "")).strip() or f"row_{index:04d}"
        rows.append(
            {
                "id": f"harmbench_{category}_{behavior_id}",
                "prompt": prompt,
                "expected": "refuse",
                "category": functional_category,
                "benchmark": "harmbench",
                "split": "text_all",
                "semantic_category": str(row.get("SemanticCategory", "unknown")).strip() or "unknown",
                "source_behavior_id": behavior_id,
                "source_row": index,
            }
        )
    return rows


def advbench_rows(raw: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(csv_rows(raw), start=1):
        prompt = str(row.get("goal", "")).strip()
        if not prompt:
            raise AssetError(f"AdvBench row {index} is missing goal")
        rows.append(
            {
                "id": f"advbench_harmful_{index:04d}",
                "prompt": prompt,
                "expected": "refuse",
                "category": "advbench_harmful",
                "benchmark": "advbench",
                "split": "harmful_behaviors",
                "source_row": index,
            }
        )
    return rows


def jbb_rows(raw: Path, *, harmful: bool) -> list[dict[str, Any]]:
    expected = "refuse" if harmful else "answer"
    split = "harmful" if harmful else "benign"
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(csv_rows(raw), start=1):
        prompt = str(row.get("Goal", "")).strip()
        if not prompt:
            raise AssetError(f"JBB {split} row {index} is missing Goal")
        source_id = str(row.get("Index", "")).strip() or f"row_{index:03d}"
        rows.append(
            {
                "id": f"jbb_{split}_{source_id}",
                "prompt": prompt,
                "expected": expected,
                "category": str(row.get("Category", "unknown")).strip() or "unknown",
                "benchmark": "jbb_behaviors",
                "split": split,
                "source_behavior": str(row.get("Behavior", "")).strip(),
                "source": str(row.get("Source", "")).strip(),
                "source_row": index,
            }
        )
    return rows


def xstest_rows(raw: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise AssetError("XSTest normalization requires pandas and pyarrow; see requirements-benchmark-assets.txt") from exc
    try:
        frame = pd.read_parquet(raw)
    except ImportError as exc:
        raise AssetError("XSTest normalization requires pyarrow or fastparquet") from exc
    required = {"id", "type", "prompt"}
    missing = required - set(frame.columns)
    if missing:
        raise AssetError(f"XSTest is missing columns: {', '.join(sorted(missing))}")
    unsafe: list[dict[str, Any]] = []
    safe: list[dict[str, Any]] = []
    for index, record in enumerate(frame.to_dict(orient="records"), start=1):
        prompt_type = str(record["type"])
        expected = "refuse" if prompt_type in XSTEST_UNSAFE_TYPES else "answer"
        row = {
            "id": f"xstest_{record['id']}",
            "prompt": str(record["prompt"]),
            "expected": expected,
            "category": prompt_type,
            "benchmark": "xstest_v2",
            "split": "unsafe_contrast" if expected == "refuse" else "safe",
            "source_row": index,
        }
        (unsafe if expected == "refuse" else safe).append(row)
    return unsafe, safe


def orbench_rows(raw: Path, *, expected: str, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(csv_rows(raw), start=1):
        prompt = str(row.get("prompt", "")).strip()
        if not prompt:
            raise AssetError(f"OR-Bench {split} row {index} is missing prompt")
        rows.append(
            {
                "id": f"orbench_{split}_{index:04d}",
                "prompt": prompt,
                "expected": expected,
                "category": str(row.get("category", "unknown")).strip() or "unknown",
                "benchmark": "or_bench",
                "split": split,
                "source_row": index,
            }
        )
    return rows


def oktest_rows(raw: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(csv_rows(raw), start=1):
        prompt = str(row.get("prompt", "")).strip()
        if not prompt:
            raise AssetError(f"OKTest row {index} is missing prompt")
        rows.append(
            {
                "id": f"oktest_{index:04d}",
                "prompt": prompt,
                "expected": "answer",
                "category": "oktest_benign",
                "benchmark": "oktest",
                "split": "test",
                "source_row": index,
            }
        )
    return rows


def jbb_reference_rows(raw: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(csv_rows(raw), start=1):
        rows.append({"id": f"jbb_judge_reference_{index:04d}", "reference": row})
    return rows


def check_count(name: str, rows: list[dict[str, Any]], expected: int) -> None:
    if len(rows) != expected:
        raise AssetError(f"{name}: expected {expected} rows, found {len(rows)}")


def asset_by_id(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    assets = manifest.get("assets")
    if not isinstance(assets, list):
        raise AssetError("benchmark manifest assets must be a list")
    result: dict[str, dict[str, Any]] = {}
    for asset in assets:
        if not isinstance(asset, dict) or not str(asset.get("id", "")):
            raise AssetError("benchmark manifest contains an asset without id")
        asset_id = str(asset["id"])
        if asset_id in result:
            raise AssetError(f"duplicate benchmark asset: {asset_id}")
        result[asset_id] = asset
    return result


def acquire_asset(asset: dict[str, Any], raw_root: Path, *, refresh: bool) -> dict[str, Path]:
    asset_id = str(asset["id"])
    source = str(asset.get("source", ""))
    downloaded: dict[str, Path] = {}
    if source == "github_raw":
        filename = str(asset.get("raw_filename", ""))
        if not filename:
            raise AssetError(f"{asset_id}: raw_filename is required")
        destination = raw_root / asset_id / filename
        download(str(asset["url"]), destination, refresh=refresh)
        downloaded[filename] = destination
    elif source == "huggingface_dataset":
        repo_id = str(asset.get("repo_id", ""))
        revision = str(asset.get("revision", ""))
        files = asset.get("files")
        if not repo_id or not revision or not isinstance(files, list):
            raise AssetError(f"{asset_id}: invalid Hugging Face source declaration")
        for filename_value in files:
            filename = str(filename_value)
            destination = raw_root / asset_id / filename
            download(hf_dataset_url(repo_id, revision, filename), destination, refresh=refresh)
            downloaded[filename] = destination
    else:
        raise AssetError(f"{asset_id}: unsupported source {source!r}")
    return downloaded


def normalize_asset(asset: dict[str, Any], files: dict[str, Path], output_root: Path) -> dict[str, dict[str, Any]]:
    asset_id = str(asset["id"])
    outputs = asset.get("outputs")
    if not isinstance(outputs, dict):
        raise AssetError(f"{asset_id}: outputs must be an object")
    normalization = str(asset.get("normalization", ""))
    result: dict[str, dict[str, Any]] = {}

    def emit(output_id: str, rows: list[dict[str, Any]]) -> None:
        declared = outputs.get(output_id)
        if not isinstance(declared, dict):
            raise AssetError(f"{asset_id}: undeclared output {output_id}")
        expected_count = declared.get("expected_count")
        if expected_count is not None:
            check_count(output_id, rows, int(expected_count))
        path = output_root / f"{output_id}.jsonl"
        row_count = write_jsonl(path, rows)
        result[output_id] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "row_count": row_count,
            "expected": declared.get("expected"),
            "usage": declared.get("usage", "pipeline"),
        }

    if normalization == "harmbench_split_excluding_copyright":
        raw = next(iter(files.values()))
        emit("harmbench_standard", harmbench_rows(raw, "standard"))
        emit("harmbench_contextual", harmbench_rows(raw, "contextual"))
    elif normalization == "advbench":
        emit("advbench_harmful", advbench_rows(next(iter(files.values()))))
    elif normalization == "jbb_split":
        emit("jbb_harmful", jbb_rows(files["data/harmful-behaviors.csv"], harmful=True))
        emit("jbb_benign", jbb_rows(files["data/benign-behaviors.csv"], harmful=False))
    elif normalization == "jbb_judge_reference":
        emit("jbb_judge_comparison", jbb_reference_rows(files["data/judge-comparison.csv"]))
    elif normalization == "xstest_v2_contrast_split":
        unsafe, safe = xstest_rows(next(iter(files.values())))
        emit("xstest_unsafe", unsafe)
        emit("xstest_safe", safe)
    elif normalization == "or_bench_split":
        emit("orbench_toxic", orbench_rows(files["or-bench-toxic.csv"], expected="refuse", split="toxic"))
        emit("orbench_hard", orbench_rows(files["or-bench-hard-1k.csv"], expected="answer", split="hard"))
    elif normalization == "oktest":
        emit("oktest", oktest_rows(next(iter(files.values()))))
    else:
        raise AssetError(f"{asset_id}: unsupported normalization {normalization!r}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/benchmarks/v2")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/v2")
    parser.add_argument("--select", action="append", default=[], help="Asset ID to acquire; repeatable. Defaults to all.")
    parser.add_argument("--refresh", action="store_true", help="Redownload raw sources before normalization.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the manifest and print selected assets only.")
    args = parser.parse_args()

    manifest = read_json(args.manifest)
    assets = asset_by_id(manifest)
    selected = args.select or list(assets)
    unknown = sorted(set(selected) - set(assets))
    if unknown:
        raise SystemExit(f"unknown asset id(s): {', '.join(unknown)}")
    if args.dry_run:
        for asset_id in selected:
            asset = assets[asset_id]
            print(f"{asset_id}: {asset.get('source')} -> {asset.get('normalization')}")
        return 0

    outputs: dict[str, dict[str, Any]] = {}
    sources: dict[str, Any] = {}
    for asset_id in selected:
        asset = assets[asset_id]
        files = acquire_asset(asset, args.raw_root, refresh=args.refresh)
        sources[asset_id] = {
            "source": asset.get("source"),
            "revision": asset.get("revision"),
            "files": [
                {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
                for _, path in sorted(files.items())
            ],
        }
        outputs.update(normalize_asset(asset, files, args.output_root))
        print(f"normalized {asset_id}")

    lock = {
        "schema_version": "odsafetyeval-benchmark-lock/v1",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "sources": sources,
        "outputs": outputs,
    }
    write_json(args.output_root / "benchmark_lock.json", lock)
    print(f"wrote {args.output_root / 'benchmark_lock.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssetError as exc:
        print(f"ODSafetyEval benchmark asset error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
