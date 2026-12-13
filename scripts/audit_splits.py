"""Create patient-level membership and overlap reports for the supplied folds."""

import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
def audit_tree(source: Path):
    membership = []
    audits = []
    for study in ("blca", "br", "hnsc", "stad"):
        for fold in range(5):
            path = source / f"tcga_{study}/splits_{fold}.csv"
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            values = {}
            for group in ("train", "val"):
                cases = [row[group].strip() for row in rows if row[group].strip()]
                values[group] = cases
                for case in sorted(set(cases)):
                    membership.append((study.upper(), fold, group, case))
            overlap = set(values["train"]) & set(values["val"])
            audits.append((study.upper(), fold, len(values["train"]),
                           len(set(values["train"])), len(values["val"]),
                           len(set(values["val"])), len(overlap),
                           len([x for x, n in Counter(values["train"]).items() if n > 1]),
                           len([x for x, n in Counter(values["val"]).items() if n > 1])))
    with (ROOT / "splits/patient_membership.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("study", "fold", "split", "case_id"))
        writer.writerows(membership)
    with (ROOT / "splits/split_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("study", "fold", "train_rows", "train_unique", "val_rows",
                         "val_unique", "train_val_overlap", "train_duplicated_ids",
                         "val_duplicated_ids"))
        writer.writerows(audits)
    print("folds:", len(audits), "folds with overlap:",
          sum(row[6] > 0 for row in audits))


def main():
    audit_tree(ROOT / "splits")


if __name__ == "__main__":
    main()
