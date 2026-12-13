#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" "$@"
cd "$PACKAGE_DIR"
CUDA_VISIBLE_DEVICES="$PAPER_GPU" "$PAPER_PYTHON" train_mogsurv.py "${COMMON_ARGS[@]}"
