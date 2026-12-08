#!/usr/bin/env bash
# 本机训练某个负责人名下的全部类别（Linux / macOS）
# 用法: bash run_all.sh <Sm|Yzh|Xj|Cc> [GPU编号] [其他 train.py 参数...]
# 例  : bash run_all.sh Sm 0 --copy --imgsz 1024
set -e
OWNER=${1:?用法: bash run_all.sh <Sm|Yzh|Xj|Cc> [GPU编号] [其他参数]}
DEVICE=${2:-0}
shift 2 || true

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

echo ">>> 负责人: ${OWNER}   设备: ${DEVICE}   附加参数: $*"
python train.py list  "$@"
python train.py train --owner "${OWNER}" --device "${DEVICE}" "$@"
python train.py report "$@"
python train.py collect "$@"
echo ">>> 完成。请把 models/ 目录里的权重回传给负责人统一合并。"
