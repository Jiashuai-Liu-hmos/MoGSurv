#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STUDY="${1:?use blca, br, hnsc, or stad}"
FOLD="${2:?use fold 0 through 4}"
case "$STUDY" in blca|br|hnsc|stad) ;; *) echo "Unknown study: $STUDY" >&2; exit 2;; esac
case "$FOLD" in 0|1|2|3|4) ;; *) echo "Fold must be 0 through 4" >&2; exit 2;; esac

PAPER_DATA_ROOT="${PAPER_DATA_ROOT:?set PAPER_DATA_ROOT to the processed omics directory}"
PAPER_WSI_ROOT="${PAPER_WSI_ROOT:?set PAPER_WSI_ROOT to the WSI feature directory}"
PAPER_PYTHON="${PAPER_PYTHON:-python}"
PAPER_GPU="${PAPER_GPU:-0}"
UPPER_STUDY="${STUDY^^}"

COMMON_ARGS=(
  --study "tcga_$STUDY" --task survival
  --exp_code MoGSurv
  --split_dir splits --which_splits 5foldcv
  --type_of_path combine --modality mogsurv
  --data_root_dir "$PAPER_WSI_ROOT/TCGA-$UPPER_STUDY/clam_gen_1024/conch_v1_5"
  --label_file "datasets_csv/metadata/tcga_$STUDY.csv"
  --rna_dir "$PAPER_DATA_ROOT/raw_rna_data/combine/$STUDY"
  --cnv_dir "$PAPER_DATA_ROOT/raw_cnv_data/combine/$STUDY"
  --snv_dir "$PAPER_DATA_ROOT/raw_snv_data/combine/$STUDY"
  --methy_dir "$PAPER_DATA_ROOT/raw_methy_data/$STUDY"
  --mirna_dir "$PAPER_DATA_ROOT/raw_mirna_data/$STUDY"
  --results_dir "mogsurv_$STUDY"
  --batch_size 1 --lr 0.0005 --opt radam --reg 0.001
  --alpha_surv 0.5 --weighted_sample --max_epochs 50 --encoding_dim 768
  --label_col survival_months_dss
  --k_start "$FOLD" --k_end "$((FOLD+1))"
  --bag_loss nll_surv --n_classes 4 --num_patches 4096
  --wsi_projection_dim 256 --encoding_layer_1_dim 8
  --encoding_layer_2_dim 16 --encoder_dropout 0.25
)

for needed in \
  "$PAPER_DATA_ROOT/raw_rna_data/combine/$STUDY/rna_clean.csv" \
  "$PAPER_DATA_ROOT/raw_cnv_data/combine/$STUDY/cnv_clean.csv" \
  "$PAPER_DATA_ROOT/raw_snv_data/combine/$STUDY/snv_clean.csv" \
  "$PAPER_DATA_ROOT/raw_methy_data/$STUDY/methy_clean.csv" \
  "$PAPER_DATA_ROOT/raw_mirna_data/$STUDY/mirna_clean.csv" \
  "$PAPER_WSI_ROOT/TCGA-$UPPER_STUDY/clam_gen_1024/conch_v1_5"; do
  if [[ ! -e "$needed" ]]; then
    echo "Missing input: $needed" >&2
    exit 2
  fi
done
