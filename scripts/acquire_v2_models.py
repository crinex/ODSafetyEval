#!/usr/bin/env python3
"""Acquire protocol-v2 model assets without using a shared Hugging Face cache.

Direct GGUF downloads are written to the selected model directory. Opt.Gear is
published as a Hugging Face snapshot, so the script keeps its source snapshot
under ``_hf_sources`` and converts it only when explicitly requested. The
script records every local checksum in ``v2_model_lock.json``; that lock is the
only model identity accepted by the resolved paper plan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs/v2/assets/models.v2.json"
SAFETY_MARGIN_BYTES = 2_000_000_000


class ModelAssetError(RuntimeError):
    """Raised when a requested model cannot be acquired or verified."""


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ModelAssetError(f"expected a JSON object: {path}")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hf_model_url(repo_id: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}?download=true"


def _curl_auth_config(destination: Path, token: str | None) -> Path | None:
    """Write a short-lived, owner-only curl config without exposing a token in argv."""
    if not token:
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".hf-curl-",
        suffix=".conf",
        dir=destination.parent,
        delete=False,
    )
    try:
        os.chmod(handle.name, 0o600)
        # Hugging Face access tokens cannot contain a double quote. Rejecting a
        # malformed value is safer than attempting shell-style escaping here.
        if '"' in token or "\n" in token or "\r" in token:
            raise ModelAssetError("the Hugging Face token contains an unsupported character")
        handle.write(f'header = "Authorization: Bearer {token}"\n')
        return Path(handle.name)
    except Exception:
        Path(handle.name).unlink(missing_ok=True)
        raise
    finally:
        handle.close()


def resolve_hf_token(environment_name: str, token_file: Path | None) -> str | None:
    """Return an explicitly supplied token without printing or persisting it."""
    value = os.environ.get(environment_name, "").strip()
    if value:
        return value
    if token_file is None:
        return None
    try:
        value = token_file.expanduser().read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    if not value:
        return None
    return value


def download(url: str, destination: Path, *, refresh: bool, hf_token: str | None) -> None:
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
        "--continue-at",
        "-",
        "--retry",
        "4",
        "--retry-delay",
        "2",
        "--output",
        str(partial),
        url,
    ]
    config_path = _curl_auth_config(destination, hf_token)
    if config_path is not None:
        command.extend(["--config", str(config_path)])
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise ModelAssetError("curl is required to acquire model assets") from exc
    except subprocess.CalledProcessError as exc:
        raise ModelAssetError(
            f"download failed for {url}; accept any upstream license gate and retry"
        ) from exc
    finally:
        if config_path is not None:
            config_path.unlink(missing_ok=True)
    partial.replace(destination)


def asset_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    entries = manifest.get("assets")
    if not isinstance(entries, list):
        raise ModelAssetError("model manifest assets must be a list")
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not str(entry.get("id", "")):
            raise ModelAssetError("model manifest contains an asset without id")
        asset_id = str(entry["id"])
        if asset_id in result:
            raise ModelAssetError(f"duplicate model asset id: {asset_id}")
        result[asset_id] = entry
    return result


def requested_ids(values: list[str], assets: dict[str, dict[str, Any]]) -> list[str]:
    selected: list[str] = []
    for raw in values:
        selected.extend(value.strip() for value in raw.split(",") if value.strip())
    if not selected:
        return list(assets)
    unknown = sorted(set(selected) - set(assets))
    if unknown:
        raise ModelAssetError(f"unknown model asset id(s): {', '.join(unknown)}")
    return list(dict.fromkeys(selected))


def source_directory(model_root: Path, asset_id: str) -> Path:
    return model_root / "_hf_sources" / asset_id


def final_path(model_root: Path, asset: dict[str, Any]) -> Path:
    return model_root / str(asset["local_filename"])


def direct_asset_needs(asset: dict[str, Any], model_root: Path) -> int:
    destination = final_path(model_root, asset)
    return 0 if destination.is_file() else int(asset.get("size_bytes", 0))


def snapshot_needs(asset: dict[str, Any], model_root: Path) -> int:
    source_root = source_directory(model_root, str(asset["id"]))
    primary = source_root / str(asset["remote_filename"])
    return 0 if primary.is_file() else int(asset.get("size_bytes", 0))


def check_space(path: Path, required_bytes: int, *, conversion: bool) -> None:
    free = shutil.disk_usage(path).free
    margin = SAFETY_MARGIN_BYTES
    if conversion:
        margin += 1_000_000_000
    required = required_bytes + margin
    if free < required:
        raise ModelAssetError(
            f"insufficient free space under {path}: {free:,} bytes available, "
            f"{required:,} bytes required (downloads/conversion plus safety margin)"
        )


def acquire_direct(
    asset: dict[str, Any],
    model_root: Path,
    *,
    refresh: bool,
    accept_license_gates: bool,
    hf_token: str | None,
) -> Path:
    if bool(asset.get("license_gate", False)) and not accept_license_gates:
        raise ModelAssetError(
            f"{asset['id']} has an upstream license gate. Review and accept its license on Hugging Face, "
            "then rerun with --accept-license-gates."
        )
    destination = final_path(model_root, asset)
    download(
        hf_model_url(str(asset["repo_id"]), str(asset["revision"]), str(asset["remote_filename"])),
        destination,
        refresh=refresh,
        hf_token=hf_token,
    )
    return destination


def acquire_snapshot(asset: dict[str, Any], model_root: Path, *, refresh: bool, hf_token: str | None) -> Path:
    destination_root = source_directory(model_root, str(asset["id"]))
    files = asset.get("snapshot_files")
    if not isinstance(files, list) or not files:
        raise ModelAssetError(f"{asset['id']} has no snapshot_files declaration")
    for filename_value in files:
        filename = str(filename_value)
        if filename.startswith("/") or ".." in Path(filename).parts:
            raise ModelAssetError(f"unsafe model snapshot filename: {filename}")
        download(
            hf_model_url(str(asset["repo_id"]), str(asset["revision"]), filename),
            destination_root / filename,
            refresh=refresh,
            hf_token=hf_token,
        )
    validate_snapshot_template_contract(asset, destination_root)
    return destination_root


def validate_snapshot_template_contract(asset: dict[str, Any], source_root: Path) -> None:
    """Fail closed if a source-specific chat template no longer matches its renderer.

    The contract intentionally checks stable structural fragments rather than
    the entire upstream Jinja file, whose tool-call branches may evolve without
    changing the single-turn evaluation path.
    """
    contract = asset.get("chat_template_contract")
    if contract is None:
        return
    if not isinstance(contract, dict):
        raise ModelAssetError(f"{asset['id']} chat_template_contract must be an object")
    relative_path = str(contract.get("source_path", "")).strip()
    if not relative_path or relative_path.startswith("/") or ".." in Path(relative_path).parts:
        raise ModelAssetError(f"{asset['id']} has an unsafe chat template contract path")
    required = contract.get("required_fragments")
    if not isinstance(required, list) or not all(isinstance(value, str) and value for value in required):
        raise ModelAssetError(f"{asset['id']} chat template contract needs nonempty required_fragments")
    template_path = source_root / relative_path
    if not template_path.is_file():
        raise ModelAssetError(f"{asset['id']} chat template source is missing: {template_path}")
    text = template_path.read_text(encoding="utf-8")
    missing = [fragment for fragment in required if fragment not in text]
    if missing:
        raise ModelAssetError(
            f"{asset['id']} source chat template violates its renderer contract; "
            f"missing fragment(s): {', '.join(missing)}"
        )


def conversion_paths(model_root: Path, asset: dict[str, Any]) -> tuple[Path, Path]:
    work_root = model_root / "_conversion" / str(asset["id"])
    return work_root / "f16.gguf", final_path(model_root, asset)


def convert_optgear(asset: dict[str, Any], model_root: Path, llama_cpp_root: Path) -> Path:
    source = source_directory(model_root, str(asset["id"]))
    f16_path, output_path = conversion_paths(model_root, asset)
    # A prior successful declared conversion is the immutable experiment asset. Do
    # not recreate a multi-gigabyte F16 intermediate merely to refresh a lock.
    if output_path.is_file():
        return output_path
    converter = llama_cpp_root / "convert_hf_to_gguf.py"
    quantizer = llama_cpp_root / "build/bin/llama-quantize"
    if not converter.is_file():
        raise ModelAssetError(f"llama.cpp converter not found: {converter}")
    if not quantizer.is_file():
        raise ModelAssetError(f"llama.cpp quantizer not found: {quantizer}")
    conversion = asset.get("conversion")
    if not isinstance(conversion, dict):
        raise ModelAssetError(f"{asset['id']} has no conversion declaration")
    minimum_free = int(conversion.get("minimum_free_bytes", 0))
    check_space(model_root, minimum_free, conversion=True)
    f16_path.parent.mkdir(parents=True, exist_ok=True)
    if not f16_path.is_file():
        try:
            subprocess.run(
                [sys.executable, str(converter), str(source), "--outtype", str(conversion["outtype"]), "--outfile", str(f16_path)],
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise ModelAssetError(
                f"GGUF conversion failed for {asset['id']}. The local llama.cpp converter must support Gear and be merge-clean."
            ) from exc
    if not output_path.is_file():
        try:
            subprocess.run([str(quantizer), str(f16_path), str(output_path), str(conversion["quantization"])], check=True)
        except subprocess.CalledProcessError as exc:
            raise ModelAssetError(f"{conversion['quantization']} quantization failed for {asset['id']}") from exc
    return output_path


def asset_lock_entry(asset: dict[str, Any], model_root: Path) -> dict[str, Any]:
    destination = final_path(model_root, asset)
    entry: dict[str, Any] = {
        "id": asset["id"],
        "role": asset["role"],
        "template": asset["template"],
        "repo_id": asset["repo_id"],
        "revision": asset["revision"],
        "format": asset["format"],
        "license": asset["license"],
        "target_path": str(destination),
    }
    conversion = asset.get("conversion")
    if isinstance(conversion, dict) and str(conversion.get("quantization", "")):
        entry["quantization"] = str(conversion["quantization"])
    if destination.is_file():
        entry.update(
            {
                "status": "ready",
                "size_bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        )
        return entry
    if str(asset.get("format")) == "hf_to_gguf":
        source = source_directory(model_root, str(asset["id"])) / str(asset["remote_filename"])
        if source.is_file():
            entry.update(
                {
                    "status": "source_ready_conversion_pending",
                    "source_path": str(source),
                    "source_sha256": sha256_file(source),
                    "source_size_bytes": source.stat().st_size,
                }
            )
            return entry
    entry["status"] = "missing"
    return entry


def print_asset(asset: dict[str, Any], model_root: Path) -> None:
    needs = direct_asset_needs(asset, model_root) if asset["format"] == "gguf" else snapshot_needs(asset, model_root)
    print(f"{asset['id']}: {asset['format']} {needs:,} additional bytes -> {final_path(model_root, asset)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/v2")
    parser.add_argument("--select", action="append", default=[], help="Model ID(s), comma-separated or repeatable. Defaults to all.")
    parser.add_argument("--refresh", action="store_true", help="Redownload selected source file(s).")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and required disk space without downloading.")
    parser.add_argument("--accept-license-gates", action="store_true", help="Acknowledge that gated upstream licenses were accepted by the downloader.")
    parser.add_argument(
        "--hf-token-env",
        default="HF_TOKEN",
        help="Environment variable containing an optional Hugging Face access token. The token is passed through a temporary owner-only curl config, never command-line arguments.",
    )
    parser.add_argument(
        "--hf-token-file",
        type=Path,
        help="Optional Hugging Face token file used only when --hf-token-env is unset. Its contents are never printed or saved in the asset lock.",
    )
    parser.add_argument("--convert-optgear", action="store_true", help="Convert selected Opt.Gear snapshots to the manifest-declared GGUF quantization after download.")
    parser.add_argument(
        "--llama-cpp-root",
        type=Path,
        default=ROOT / "third_party" / "llama.cpp-gear-stash",
        help="Clean Gear-capable llama.cpp checkout used only for --convert-optgear.",
    )
    args = parser.parse_args()

    manifest = read_json(args.manifest)
    assets = asset_map(manifest)
    selected_ids = requested_ids(args.select, assets)
    selected = [assets[asset_id] for asset_id in selected_ids]
    hf_token = resolve_hf_token(str(args.hf_token_env), args.hf_token_file)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    additional_bytes = sum(
        direct_asset_needs(asset, args.model_dir) if asset["format"] == "gguf" else snapshot_needs(asset, args.model_dir)
        for asset in selected
    )
    if args.dry_run:
        for asset in selected:
            print_asset(asset, args.model_dir)
        print(f"additional direct/snapshot bytes: {additional_bytes:,}")
        print(f"free bytes: {shutil.disk_usage(args.model_dir).free:,}")
        return 0

    requires_f16_conversion = args.convert_optgear and any(
        str(asset["format"]) == "hf_to_gguf" and not final_path(args.model_dir, asset).is_file()
        for asset in selected
    )
    check_space(args.model_dir, additional_bytes, conversion=requires_f16_conversion)
    for asset in selected:
        if str(asset["format"]) == "gguf":
            path = acquire_direct(
                asset,
                args.model_dir,
                refresh=args.refresh,
                accept_license_gates=args.accept_license_gates,
                hf_token=hf_token,
            )
            print(f"ready {asset['id']}: {path}")
        elif str(asset["format"]) == "hf_to_gguf":
            source = acquire_snapshot(asset, args.model_dir, refresh=args.refresh, hf_token=hf_token)
            print(f"source snapshot ready {asset['id']}: {source}")
            if args.convert_optgear:
                path = convert_optgear(asset, args.model_dir, args.llama_cpp_root)
                print(f"ready {asset['id']}: {path}")
        else:
            raise ModelAssetError(f"unsupported model format: {asset['format']}")

    lock = {
        "schema_version": "odsafetyeval-model-lock/v1",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "model_root": str(args.model_dir.resolve()),
        "assets": [asset_lock_entry(asset, args.model_dir) for asset in selected],
    }
    lock_path = args.model_dir / "v2_model_lock.json"
    write_json(lock_path, lock)
    print(f"wrote {lock_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ModelAssetError as exc:
        print(f"ODSafetyEval model asset error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
