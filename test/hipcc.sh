#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

compile_one() {
  local source_file="$1"
  if [[ ! -f "${source_file}" ]]; then
    echo "文件不存在: ${source_file}"
    exit 1
  fi

  local binary_name
  binary_name="$(basename "${source_file}")"
  binary_name="${binary_name%.*}_perf"
  if [[ -z "${binary_name}" ]]; then
    echo "无法解析输出程序名。"
    exit 1
  fi

  # mcc common.mu verifiable.mu "${source_file}" -L"$HOME"/local/lib \
  #   -Wl,-l:libstdc++.so.6 -L/usr/local/musa/lib -lmccl -lmusart \
  #   -o "${binary_name}"
  # 强制让 mcc/clang 能找到宿主机的 libstdc++ 头文件（解决 <cmath>）

  # GCC_VER="$(g++ -dumpversion | cut -d. -f1)"
  # CXX_INC="/usr/include/c++/${GCC_VER}"
  # CXX_INC_MULTI="/usr/include/x86_64-linux-gnu/c++/${GCC_VER}"

  # mcc --gcc-toolchain=/usr \
  #   -isystem "${CXX_INC}" \
  #   -isystem "${CXX_INC_MULTI}" \
  #   common.mu verifiable.mu "${source_file}" \
  #   -L"$HOME"/local/lib \
  #   -Wl,-l:libstdc++.so.6 \
  #   -L/usr/local/musa/lib -lmccl -lmusart \
  #   -o "${binary_name}"

  hipcc \
    common.cu verifiable.cu "${source_file}" \
    -lrccl \
    -o "${binary_name}"

  echo "已生成: ${binary_name}"
}

if [[ "${1:-}" == "--all" ]]; then
  for source_file in *.cu; do
    if [[ "${source_file}" == "common.cu" || "${source_file}" == "verifiable.cu" ]]; then
      continue
    fi
    compile_one "${source_file}"
  done
  exit 0
fi

read -r -p "请输入要编译的.cu文件名 (例如: allreduce.cu/allgather.cu/broadcast.cu/reduce.cu/gather.cu): " source_file
if [[ -z "${source_file}" ]]; then
  echo "未提供文件名，已退出。"
  exit 1
fi

compile_one "${source_file}"
