#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" "$@"
CHECKPOINT="${3:?pass a checkpoint path as argument 3}"
OUTPUT_CSV="${4:?pass an output CSV path as argument 4}"
CHECKPOINT="$(realpath "$CHECKPOINT")"
OUTPUT_CSV="$(realpath -m "$OUTPUT_CSV")"
cd "$PACKAGE_DIR"
CUDA_VISIBLE_DEVICES="$PAPER_GPU" "$PAPER_PYTHON" predict_mogsurv.py "${COMMON_ARGS[@]}" \
  --checkpoint "$CHECKPOINT" --output_csv "$OUTPUT_CSV"
