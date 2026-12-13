# MoGSurv

[![MoGSurv overview](images/overview.png)](images/overview.pdf)

## Contents

- `models/model_MoGSurv.py`: MoGSurv model; `train_mogsurv.py` and `predict_mogsurv.py`: training and validation inference.
- `scripts/`: run scripts and split utilities; `splits/tcga_*/splits_0.csv` through `splits_4.csv`: patient-level training and validation lists for BLCA, BRCA (`br`), HNSC, and STAD. No independent test split is provided.
- `datasets_csv/`: cohort metadata, clinical labels, pathway compositions, and signature tables; `requirements.txt`: tested dependencies.

## Data availability

All source cohorts are public. TCGA data are available from the [GDC portal](https://portal.gdc.cancer.gov/) ([BLCA](https://portal.gdc.cancer.gov/projects/TCGA-BLCA), [BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA), [HNSC](https://portal.gdc.cancer.gov/projects/TCGA-HNSC), [STAD](https://portal.gdc.cancer.gov/projects/TCGA-STAD)); TCGA molecular data are also available from the [UCSC Xena TCGA hub](https://xenabrowser.net/datapages/?hub=https://tcga.xenahubs.net). Set the paths below to locally prepared omics tables and CONCH v1.5 WSI patch features. The expected input filenames are listed in `scripts/common.sh`.

## Run

Tested with Python 3.8.19, PyTorch 2.4.1+cu124, and CUDA 12.4. From this directory:

```bash
conda create -n mogsurv python=3.8.19 pip
conda activate mogsurv
pip install torch==2.4.1+cu124 torchvision==0.19.1+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

export PAPER_DATA_ROOT=/path/to/processed_omics
export PAPER_WSI_ROOT=/path/to/TCGA_Embed

bash scripts/train_mogsurv.sh blca 0
bash scripts/predict_mogsurv.sh blca 0 /absolute/path/to/s_0_best_checkpoint.pt /absolute/path/to/predictions.csv
```

Use `blca`, `br`, `hnsc`, or `stad` and a fold from `0` to `4`. Training outputs are written under `results/mogsurv_<study>/`; prediction exports the selected fold's validation results as CSV.
