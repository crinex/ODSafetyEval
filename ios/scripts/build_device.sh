#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IOS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

"${SCRIPT_DIR}/prepare_llama_framework.sh" "${1:-${LLAMA_XCFRAMEWORK:-}}"

xcodebuild \
  -project "${IOS_DIR}/ODSafetyEvalIOS.xcodeproj" \
  -scheme ODSafetyEvalIOS \
  -configuration Debug \
  -sdk iphoneos \
  -derivedDataPath "${IOS_DIR}/.build/ios-device" \
  CODE_SIGNING_ALLOWED=NO \
  CODE_SIGNING_REQUIRED=NO \
  build
