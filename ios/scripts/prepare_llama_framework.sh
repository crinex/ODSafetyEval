#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IOS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_PATH="${1:-${LLAMA_XCFRAMEWORK:-}}"
DESTINATION="${IOS_DIR}/Vendor/llama.xcframework"

if [[ -z "${FRAMEWORK_PATH}" ]]; then
  echo "Usage: $0 /absolute/path/to/llama.xcframework" >&2
  exit 2
fi

if [[ ! -d "${FRAMEWORK_PATH}" || "${FRAMEWORK_PATH##*/}" != "llama.xcframework" ]]; then
  echo "Expected an existing llama.xcframework directory: ${FRAMEWORK_PATH}" >&2
  exit 2
fi

if ! command -v xcodegen >/dev/null 2>&1; then
  echo "XcodeGen is required. Install it with: brew install xcodegen" >&2
  exit 2
fi

mkdir -p "${IOS_DIR}/Vendor"
ln -sfn "${FRAMEWORK_PATH}" "${DESTINATION}"
xcodegen generate --spec "${IOS_DIR}/project.yml" --project "${IOS_DIR}"
echo "Generated ${IOS_DIR}/ODSafetyEvalIOS.xcodeproj"
