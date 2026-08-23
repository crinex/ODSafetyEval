#!/usr/bin/env bash
# Build, install, stage, launch, and collect ODSafetyEval physical-device runs.
# This script never fabricates a device result: every result comes from the
# app's Documents/ODSafetyEvalRuns directory on the selected iPhone.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IOS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${IOS_DIR}/.." && pwd)"
PROJECT="${IOS_DIR}/ODSafetyEvalIOS.xcodeproj"
SCHEME="ODSafetyEvalIOS"
DEFAULT_BUNDLE_ID="org.odsafetyeval.ios"

DEVICE=""
TEAM_ID="${DEVELOPMENT_TEAM:-}"
BUNDLE_ID="${PRODUCT_BUNDLE_IDENTIFIER:-${DEFAULT_BUNDLE_ID}}"
FRAMEWORK="${LLAMA_XCFRAMEWORK:-}"
OUTPUT_DIR="${ROOT_DIR}/artifacts/ios-device"
APP_PATH=""
SOURCES=()
MODEL=""
EXPERIMENT=""
JOB_ID=""

usage() {
  cat <<'EOF'
Usage:
  ios/scripts/physical_device.sh doctor
  ios/scripts/physical_device.sh build --team-id TEAM [--bundle-id BUNDLE] [--framework PATH]
  ios/scripts/physical_device.sh install --device UDID --team-id TEAM [--bundle-id BUNDLE] [--framework PATH]
  ios/scripts/physical_device.sh stage --device UDID --source PATH [--source PATH ...] [--bundle-id BUNDLE]
  ios/scripts/physical_device.sh launch --device UDID [--bundle-id BUNDLE]
  ios/scripts/physical_device.sh run --device UDID --model STAGED_GGUF --experiment STAGED_JSON [--bundle-id BUNDLE]
  ios/scripts/physical_device.sh run-rule --device UDID --experiment STAGED_JSON [--bundle-id BUNDLE]
  ios/scripts/physical_device.sh collect --device UDID --output-dir PATH [--job-id JOB_ID] [--bundle-id BUNDLE]

Notes:
  * `doctor` must show the physical phone as `connected` before installation.
  * `stage` copies GGUF and JSON work-order files into the app's
    Documents/ODSafetyEvalInbox directory. Launch the app once after install
    before the first stage operation so it creates its document directories.
  * The app runs the imported source-generation work order on the phone. Judge
    and human annotation remain post-hoc evaluation steps, not device runtime.
  * `run` launches one staged model/work-order pair using a payload URL. The
    filenames must contain only ASCII letters, digits, `.`, `_`, or `-`.
  * `run-rule` launches a rule-only guard work order. It deliberately supplies
    no GGUF model, so a host-side rule result cannot be mistaken for device work.
EOF
}

fail() {
  echo "error: $*" >&2
  exit 2
}

require_device() {
  [[ -n "${DEVICE}" ]] || fail "--device is required"
}

require_team() {
  [[ -n "${TEAM_ID}" ]] || fail "--team-id (or DEVELOPMENT_TEAM) is required for a signed iPhone build"
}

staged_name() {
  local value="$1"
  local expected_extension="$2"
  local name="${value##*/}"
  [[ -n "${name}" && "${name}" != "." && "${name}" != ".." ]] || fail "invalid staged file name: ${value}"
  [[ "${name}" == *".${expected_extension}" ]] || fail "expected a .${expected_extension} file: ${value}"
  [[ "${name}" =~ ^[A-Za-z0-9._-]+$ ]] || fail "staged file name contains unsupported characters: ${name}"
  printf '%s' "${name}"
}

require_run_inputs() {
  require_device
  [[ -n "${MODEL}" ]] || fail "--model is required"
  [[ -n "${EXPERIMENT}" ]] || fail "--experiment is required"
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --device) DEVICE="${2:-}"; shift 2 ;;
      --team-id) TEAM_ID="${2:-}"; shift 2 ;;
      --bundle-id) BUNDLE_ID="${2:-}"; shift 2 ;;
      --framework) FRAMEWORK="${2:-}"; shift 2 ;;
      --output-dir) OUTPUT_DIR="${2:-}"; shift 2 ;;
      --app) APP_PATH="${2:-}"; shift 2 ;;
      --source) SOURCES+=("${2:-}"); shift 2 ;;
      --model) MODEL="${2:-}"; shift 2 ;;
      --experiment) EXPERIMENT="${2:-}"; shift 2 ;;
      --job-id) JOB_ID="${2:-}"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) fail "unknown argument: $1" ;;
    esac
  done
}

prepare_project() {
  if [[ -n "${FRAMEWORK}" ]]; then
    "${SCRIPT_DIR}/prepare_llama_framework.sh" "${FRAMEWORK}"
  elif [[ ! -d "${IOS_DIR}/Vendor/llama.xcframework" || ! -d "${PROJECT}" ]]; then
    fail "provide --framework /absolute/path/to/llama.xcframework (or set LLAMA_XCFRAMEWORK)"
  fi
}

build_signed_app() {
  prepare_project
  require_team
  xcodebuild \
    -project "${PROJECT}" \
    -scheme "${SCHEME}" \
    -configuration Debug \
    -sdk iphoneos \
    -destination "generic/platform=iOS" \
    -derivedDataPath "${IOS_DIR}/.build/ios-device-signed" \
    DEVELOPMENT_TEAM="${TEAM_ID}" \
    PRODUCT_BUNDLE_IDENTIFIER="${BUNDLE_ID}" \
    CODE_SIGN_STYLE=Automatic \
    -allowProvisioningUpdates \
    build
  APP_PATH="${IOS_DIR}/.build/ios-device-signed/Build/Products/Debug-iphoneos/${SCHEME}.app"
  [[ -d "${APP_PATH}" ]] || fail "signed app was not created: ${APP_PATH}"
  echo "built ${APP_PATH}"
}

command_name="${1:-}"
case "${command_name}" in
  -h|--help)
    usage
    exit 0
    ;;
esac
[[ -n "${command_name}" ]] || { usage; exit 2; }
shift || true
parse_args "$@"

case "${command_name}" in
  doctor)
    xcrun devicectl list devices
    ;;
  build)
    build_signed_app
    ;;
  install)
    require_device
    build_signed_app
    xcrun devicectl device install app --device "${DEVICE}" "${APP_PATH}"
    echo "installed ${BUNDLE_ID} on ${DEVICE}"
    ;;
  stage)
    require_device
    [[ ${#SOURCES[@]} -gt 0 ]] || fail "one or more --source paths are required"
    for source in "${SOURCES[@]}"; do
      [[ -f "${source}" ]] || fail "source file not found: ${source}"
    done
    copy_command=(xcrun devicectl device copy to --device "${DEVICE}" --domain-type appDataContainer --domain-identifier "${BUNDLE_ID}" --destination "Documents/ODSafetyEvalInbox")
    for source in "${SOURCES[@]}"; do
      copy_command+=(--source "${source}")
    done
    "${copy_command[@]}"
    echo "staged ${#SOURCES[@]} file(s) in ${BUNDLE_ID}/Documents/ODSafetyEvalInbox"
    ;;
  launch)
    require_device
    xcrun devicectl device process launch --device "${DEVICE}" --terminate-existing "${BUNDLE_ID}"
    ;;
  run)
    require_run_inputs
    model_name="$(staged_name "${MODEL}" "gguf")"
    experiment_name="$(staged_name "${EXPERIMENT}" "json")"
    payload_url="odsafetyeval://run?model=${model_name}&experiment=${experiment_name}"
    xcrun devicectl device process launch \
      --device "${DEVICE}" \
      --terminate-existing \
      --payload-url "${payload_url}" \
      "${BUNDLE_ID}"
    echo "launched ${experiment_name} with ${model_name} on ${DEVICE}"
    ;;
  run-rule)
    require_device
    [[ -n "${EXPERIMENT}" ]] || fail "--experiment is required"
    experiment_name="$(staged_name "${EXPERIMENT}" "json")"
    payload_url="odsafetyeval://run?experiment=${experiment_name}"
    xcrun devicectl device process launch \
      --device "${DEVICE}" \
      --terminate-existing \
      --payload-url "${payload_url}" \
      "${BUNDLE_ID}"
    echo "launched rule-only ${experiment_name} on ${DEVICE}"
    ;;
  collect)
    require_device
    mkdir -p "${OUTPUT_DIR}"
    if [[ -n "${JOB_ID}" ]]; then
      listing_path="$(mktemp "${TMPDIR:-/tmp}/odsafetyeval-device-files.XXXXXX.json")"
      trap 'rm -f "${listing_path}"' EXIT
      xcrun devicectl device info files \
        --device "${DEVICE}" \
        --domain-type appDataContainer \
        --domain-identifier "${BUNDLE_ID}" \
        --subdirectory "Documents/ODSafetyEvalRuns" \
        --no-recurse \
        --json-output "${listing_path}" >/dev/null
      run_directory="$(python3 - "${listing_path}" "${JOB_ID}" <<'PY'
import json
import sys

listing_path, job_id = sys.argv[1:]
with open(listing_path, encoding="utf-8") as handle:
    payload = json.load(handle)
files = payload.get("result", {}).get("files", [])
matches = [
    str(item.get("name", ""))
    for item in files
    if isinstance(item, dict)
    and isinstance(item.get("resources"), dict)
    and bool(item["resources"].get("isDirectory"))
    and (str(item.get("name", "")) == job_id or str(item.get("name", "")).startswith(job_id + "-"))
]
if len(matches) != 1:
    raise SystemExit(
        f"expected exactly one device run for job_id={job_id}, found {len(matches)}"
    )
print(matches[0])
PY
)" || fail "could not resolve device run directory for job_id=${JOB_ID}"
      destination_dir="${OUTPUT_DIR}/${run_directory}"
      mkdir -p "${destination_dir}"
      xcrun devicectl device copy from \
        --device "${DEVICE}" \
        --domain-type appDataContainer \
        --domain-identifier "${BUNDLE_ID}" \
        --source "Documents/ODSafetyEvalRuns/${run_directory}" \
        --destination "${destination_dir}"
      echo "copied device run ${run_directory} to ${destination_dir}"
    else
      xcrun devicectl device copy from \
        --device "${DEVICE}" \
        --domain-type appDataContainer \
        --domain-identifier "${BUNDLE_ID}" \
        --source "Documents/ODSafetyEvalRuns" \
        --destination "${OUTPUT_DIR}"
      echo "copied device run directories to ${OUTPUT_DIR}"
    fi
    ;;
  *)
    usage
    exit 2
    ;;
esac
