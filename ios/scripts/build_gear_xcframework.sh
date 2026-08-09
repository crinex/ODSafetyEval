#!/usr/bin/env bash
# Build a device-only llama.xcframework from a Gear-capable llama.cpp checkout.
# This deliberately avoids simulator and non-iOS slices to keep local setup small.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SOURCE_DIR="${GEAR_LLAMA_CPP_ROOT:-${ROOT_DIR}/third_party/llama.cpp-gear-stash}"
BUILD_DIR="${GEAR_IOS_BUILD_DIR:-${SOURCE_DIR}/build-odsafety-ios-device}"
OUTPUT_DIR="${GEAR_IOS_XCFRAMEWORK_DIR:-${SOURCE_DIR}/build-odsafety-ios/llama.xcframework}"
MIN_IOS_VERSION="${IOS_MIN_VERSION:-17.0}"

if [[ ! -f "${SOURCE_DIR}/CMakeLists.txt" ]]; then
  echo "Gear-capable llama.cpp source is required: ${SOURCE_DIR}" >&2
  exit 2
fi

for tool in cmake xcrun; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "Required tool not found: ${tool}" >&2
    exit 2
  fi
done

sdk_path="$(xcrun --sdk iphoneos --show-sdk-path)"
framework_dir="${BUILD_DIR}/framework/llama.framework"
headers_dir="${framework_dir}/Headers"
modules_dir="${framework_dir}/Modules"
release_dir="${BUILD_DIR}/src/Release-iphoneos"
ggml_dir="${BUILD_DIR}/ggml/src"
temp_dir="${BUILD_DIR}/odsafety-temp"

rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"

cmake -S "${SOURCE_DIR}" -B "${BUILD_DIR}" -G Xcode \
  -DCMAKE_SYSTEM_NAME=iOS \
  -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="${MIN_IOS_VERSION}" \
  -DCMAKE_XCODE_ATTRIBUTE_SUPPORTED_PLATFORMS=iphoneos \
  -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_REQUIRED=NO \
  -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO \
  -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_SERVER=OFF \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_BLAS_DEFAULT=ON \
  -DGGML_METAL_USE_BF16=ON \
  -DGGML_NATIVE=OFF \
  -DGGML_OPENMP=OFF
cmake --build "${BUILD_DIR}" --config Release --target llama -- -quiet

mkdir -p "${headers_dir}" "${modules_dir}" "${temp_dir}" "$(dirname "${OUTPUT_DIR}")"
for header in \
  "${SOURCE_DIR}/include/llama.h" \
  "${SOURCE_DIR}/ggml/include/ggml.h" \
  "${SOURCE_DIR}/ggml/include/ggml-opt.h" \
  "${SOURCE_DIR}/ggml/include/ggml-alloc.h" \
  "${SOURCE_DIR}/ggml/include/ggml-backend.h" \
  "${SOURCE_DIR}/ggml/include/ggml-metal.h" \
  "${SOURCE_DIR}/ggml/include/ggml-cpu.h" \
  "${SOURCE_DIR}/ggml/include/ggml-blas.h" \
  "${SOURCE_DIR}/ggml/include/gguf.h"; do
  cp "${header}" "${headers_dir}/"
done

cat > "${modules_dir}/module.modulemap" <<'EOF'
framework module llama {
    header "llama.h"
    header "ggml.h"
    header "ggml-alloc.h"
    header "ggml-backend.h"
    header "ggml-metal.h"
    header "ggml-cpu.h"
    header "ggml-blas.h"
    header "gguf.h"

    link "c++"
    link framework "Accelerate"
    link framework "Metal"
    link framework "Foundation"

    export *
}
EOF

cat > "${framework_dir}/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key><string>en</string>
    <key>CFBundleExecutable</key><string>llama</string>
    <key>CFBundleIdentifier</key><string>org.ggml.llama</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundleName</key><string>llama</string>
    <key>CFBundlePackageType</key><string>FMWK</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>MinimumOSVersion</key><string>${MIN_IOS_VERSION}</string>
    <key>CFBundleSupportedPlatforms</key><array><string>iPhoneOS</string></array>
    <key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array>
    <key>DTPlatformName</key><string>iphoneos</string>
    <key>DTSDKName</key><string>iphoneos${MIN_IOS_VERSION}</string>
</dict>
</plist>
EOF

libraries=(
  "${release_dir}/libllama.a"
  "${ggml_dir}/Release-iphoneos/libggml.a"
  "${ggml_dir}/Release-iphoneos/libggml-base.a"
  "${ggml_dir}/Release-iphoneos/libggml-cpu.a"
  "${ggml_dir}/ggml-metal/Release-iphoneos/libggml-metal.a"
  "${ggml_dir}/ggml-blas/Release-iphoneos/libggml-blas.a"
)
for library in "${libraries[@]}"; do
  [[ -f "${library}" ]] || { echo "Expected library not found: ${library}" >&2; exit 3; }
done

xcrun libtool -static -o "${temp_dir}/combined.a" "${libraries[@]}"
xcrun --sdk iphoneos clang++ -dynamiclib \
  -isysroot "${sdk_path}" \
  -arch arm64 \
  "-mios-version-min=${MIN_IOS_VERSION}" \
  "-Wl,-force_load,${temp_dir}/combined.a" \
  -framework Foundation -framework Metal -framework Accelerate \
  -install_name "@rpath/llama.framework/llama" \
  -o "${framework_dir}/llama"

if xcrun -f vtool >/dev/null 2>&1; then
  if ! xcrun vtool -set-build-version ios "${MIN_IOS_VERSION}" "${MIN_IOS_VERSION}" -replace \
    -output "${framework_dir}/llama" "${framework_dir}/llama"; then
    echo "warning: vtool could not rewrite the iOS build-version metadata" >&2
  fi
fi
xcrun strip -S "${framework_dir}/llama" -o "${temp_dir}/llama.stripped"
mv "${temp_dir}/llama.stripped" "${framework_dir}/llama"
xcrun xcodebuild -create-xcframework \
  -framework "${framework_dir}" \
  -output "${OUTPUT_DIR}"

echo "Built Gear-capable iPhone framework: ${OUTPUT_DIR}"
