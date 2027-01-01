#!/usr/bin/env bash
# build_all.sh — Multi-profile local build, C ABI verification, and binary size audit for lpgz.
#
# Builds:
#   1. default  (zstd-symbols, gpu-auto: Metal on macOS, CUDA/ROCm dynamic probe on Linux)
#   2. cpu-only (zstd-symbols, cpu-only: strict zero-GPU-runtime build)
#
# Verifies:
#   - Compiles and runs tests/c_abi_test.c against liblpgz for both profiles
#   - Prints exact byte/KB sizes for CLI, cdylib, and staticlib
#   - Asserts compact binary size parity (< 1 MB) for CLI and cdylib

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

MAX_BIN_BYTES="${MAX_BIN_BYTES:-1048576}" # 1 MiB
CC="${CC:-cc}"

OS_NAME="$(uname -s)"
case "${OS_NAME}" in
    Darwin)
        CDYLIB_NAME="liblpgz.dylib"
        STATICLIB_NAME="liblpgz.a"
        CLI_NAME="lpgz"
        ;;
    Linux)
        CDYLIB_NAME="liblpgz.so"
        STATICLIB_NAME="liblpgz.a"
        CLI_NAME="lpgz"
        ;;
    *)
        echo "Unsupported OS for build_all.sh: ${OS_NAME} (use CI workflow for Windows)" >&2
        exit 1
        ;;
esac

file_size() {
    local path="$1"
    if [[ ! -f "${path}" ]]; then
        echo "0"
        return
    fi
    if [[ "${OS_NAME}" == "Darwin" ]]; then
        stat -f%z "${path}"
    else
        stat -c%s "${path}"
    fi
}

format_kb() {
    local bytes="$1"
    awk -v b="${bytes}" 'BEGIN { printf "%.1f KB", b / 1024.0 }'
}

TMP_BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_BUILD_DIR}"' EXIT

run_c_abi_test() {
    local label="$1"
    local lib_dir="$2"
    local test_bin="${TMP_BUILD_DIR}/c_abi_test_${label}"

    echo ""
    echo "==> [${label}] Compiling and running tests/c_abi_test.c against ${lib_dir}/${CDYLIB_NAME}"
    "${CC}" -std=c99 -O2 -Wall -Wextra -Werror \
        -I"${ROOT_DIR}/include" \
        "${ROOT_DIR}/tests/c_abi_test.c" \
        -L"${lib_dir}" -llpgz \
        -Wl,-rpath,"${lib_dir}" \
        -o "${test_bin}"

    "${test_bin}"
}

DEFAULT_TARGET_DIR="${ROOT_DIR}/target"
CPU_TARGET_DIR="${ROOT_DIR}/target-cpu-only"

echo "========================================================================"
echo " lpgz multi-profile build & size audit (${OS_NAME} / $(uname -m))"
echo "========================================================================"

echo ""
echo "==> [default] Building release (features: zstd-symbols,gpu-auto)"
cargo build --release --target-dir "${DEFAULT_TARGET_DIR}"

echo ""
echo "==> [cpu-only] Building release (features: zstd-symbols,cpu-only)"
cargo build --release --target-dir "${CPU_TARGET_DIR}" \
    --no-default-features --features zstd-symbols,cpu-only

run_c_abi_test "default"  "${DEFAULT_TARGET_DIR}/release"
run_c_abi_test "cpu-only" "${CPU_TARGET_DIR}/release"

echo ""
echo "========================================================================"
echo " Binary Size Audit (limit for CLI & cdylib: ${MAX_BIN_BYTES} bytes / 1024.0 KB)"
echo "========================================================================"
printf "%-12s %-18s %12s %12s  %s\n" "PROFILE" "ARTIFACT" "BYTES" "SIZE" "STATUS"
printf "%-12s %-18s %12s %12s  %s\n" "-------" "--------" "-----" "----" "------"

SIZE_FAILURES=0

audit_profile() {
    local profile="$1"
    local rel_dir="$2"

    for artifact in "${CLI_NAME}" "${CDYLIB_NAME}" "${STATICLIB_NAME}"; do
        local path="${rel_dir}/${artifact}"
        if [[ ! -f "${path}" ]]; then
            printf "%-12s %-18s %12s %12s  %s\n" "${profile}" "${artifact}" "-" "-" "MISSING"
            SIZE_FAILURES=$((SIZE_FAILURES + 1))
            continue
        fi

        local sz
        sz="$(file_size "${path}")"
        local kb
        kb="$(format_kb "${sz}")"
        local status="INFO"

        if [[ "${artifact}" != "${STATICLIB_NAME}" ]]; then
            if (( sz < MAX_BIN_BYTES )); then
                status="PASS (<1MB)"
            else
                status="FAIL (>=1MB)"
                SIZE_FAILURES=$((SIZE_FAILURES + 1))
            fi
        fi

        printf "%-12s %-18s %12d %12s  %s\n" "${profile}" "${artifact}" "${sz}" "${kb}" "${status}"
    done
}

audit_profile "default"  "${DEFAULT_TARGET_DIR}/release"
audit_profile "cpu-only" "${CPU_TARGET_DIR}/release"

echo "========================================================================"

if (( SIZE_FAILURES > 0 )); then
    echo "ERROR: ${SIZE_FAILURES} artifact(s) missing or exceeded the ${MAX_BIN_BYTES}-byte compact size budget." >&2
    exit 1
fi

echo "SUCCESS: All builds, C ABI tests, and compact size checks passed."
