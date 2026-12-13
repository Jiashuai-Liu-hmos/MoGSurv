"""Run a MoGSurv checkpoint on one fold's validation patients.

The training portion of the same split is loaded to fit the RNA scaler.
Predictions use the WSI head (h[1]) used by the validation summary.
"""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from datasets.dataset_survival import SurvivalDatasetFactory
from utils.core_utils import _calculate_risk, _init_model, _unpack_data
from utils.general_utils import _collate_mogsurv, _prepare_for_experiment
from utils.process_args import _process_args


def main():
    args = _process_args()
    if not args.checkpoint or not args.output_csv:
        raise SystemExit("--checkpoint and --output_csv are required")
    if args.k_end != args.k_start + 1:
        raise SystemExit("Specify exactly one fold with --k_start N --k_end N+1")
    args = _prepare_for_experiment(args)
    args.dataset_factory = SurvivalDatasetFactory(
        study=args.study,
        label_file=args.label_file,
        rna_dir=args.rna_dir,
        cnv_dir=args.cnv_dir,
        snv_dir=args.snv_dir,
        methy_dir=args.methy_dir,
        mirna_dir=args.mirna_dir,
        seed=args.seed,
        print_info=False,
        n_bins=args.n_classes,
        label_col=args.label_col,
        eps=1e-6,
        num_patches=args.num_patches,
        modality=args.modality,
        type_of_pathway=args.type_of_path,
    )
    _, val_split = args.dataset_factory.return_splits(
        args,
        csv_path=f"{args.split_dir}/splits_{args.k_start}.csv",
        fold=args.k_start,
    )
    model = _init_model(args)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    # A single process avoids worker stalls on
    # network-mounted feature files during standalone inference.
    loader = DataLoader(val_split, batch_size=1, collate_fn=_collate_mogsurv,
                        num_workers=0, shuffle=False)
    rows = []
    with torch.no_grad():
        for index, data in enumerate(loader):
            wsi, _, _, _, _, omics, _, modal_mask, coords = _unpack_data(
                args.modality, args.device, data
            )
            inputs = {"x_path": wsi, "coords": coords.to(args.device),
                      "modal_mask": modal_mask, "return_attn": False}
            for key, groups in omics.items():
                for group_index, group in enumerate(groups, 1):
                    inputs[f"x_{key}{group_index}"] = group.float().to(args.device)
            logits = model(**inputs)[1]
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            risk, survival = _calculate_risk(logits)
            slide_id = str(val_split.metadata['slide_id'].iloc[index])
            row = {"fold": args.k_start, "case_id": slide_id[:12],
                   "slide_id": slide_id, "risk": float(risk[0])}
            row.update({f"survival_bin_{i + 1}": float(value)
                        for i, value in enumerate(survival[0])})
            rows.append(row)
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved {len(rows)} validation predictions to {output}")


if __name__ == "__main__":
    main()
