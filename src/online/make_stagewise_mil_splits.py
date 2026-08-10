#!/usr/bin/env python3
"""
Generate stage-wise MIL split files (40/60/80/100%) from the fixed 5-fold split.

Protocol:
- Keep each fold's test_patients unchanged.
- Within each fold's train_patients, build cumulative stratified subsets by class.
- Save one split JSON per fraction for ABMIL / CLAM / TransMIL retraining.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import pandas as pd


LABEL_CSV = "data/fiveclass.csv"
INPUT_SPLITS_FILE = "data/fold_splits.json"
DEFAULT_OUTPUT_DIR = "results/mil_stage_splits"
RANDOM_SEED = 42

COARSE_CLASS_MAP = {
    "normal": "Normal",
    "Normal": "Normal",
    "ky_TCMR": "Borderline TCMR",
    "Borderline TCMR": "Borderline TCMR",
    "hdx_TCMR": "Active TCMR",
    "Active TCMR": "Active TCMR",
    "hdxmh_BMR": "ABMR",
    "hdx_BMR": "ABMR",
    "C4d_hdx_BMR": "ABMR",
    "ABMR": "ABMR",
    " TCMR_BMR": "Mixed Rejections",
    " TCMR_cBMR": "Mixed Rejections",
    "TCMR_BMR": "Mixed Rejections",
    "TCMR_cBMR": "Mixed Rejections",
    "Mixed Rejections": "Mixed Rejections",
}

CLASS_NAMES = ["Normal", "Borderline TCMR", "Active TCMR", "ABMR", "Mixed Rejections"]


def load_patient_labels(label_csv: str):
    df = pd.read_csv(label_csv)
    df["id"] = df["id"].astype(str)
    df["class"] = df["class"].astype(str).str.strip()
    df["class_mapped"] = df["class"].map(COARSE_CLASS_MAP)

    unmapped = df[df["class_mapped"].isna()]["class"].unique()
    for cls in unmapped:
        cls_s = str(cls)
        if "TCMR" in cls_s and "BMR" in cls_s:
            mapped = "Mixed Rejections"
        elif "TCMR" in cls_s:
            if "ky" in cls_s or "border" in cls_s.lower():
                mapped = "Borderline TCMR"
            else:
                mapped = "Active TCMR"
        elif "BMR" in cls_s:
            mapped = "ABMR"
        else:
            mapped = "Normal"
        df.loc[df["class"] == cls, "class_mapped"] = mapped

    return dict(zip(df["id"], df["class_mapped"]))


def build_stage_train_patients(train_patients, patient_classes, fractions, seed):
    rng = __import__("numpy").random.RandomState(seed)
    per_class = defaultdict(list)
    for pid in train_patients:
        if pid in patient_classes:
            per_class[patient_classes[pid]].append(pid)

    ordered_per_class = {}
    for cls in CLASS_NAMES:
        cls_ids = list(per_class.get(cls, []))
        rng.shuffle(cls_ids)
        ordered_per_class[cls] = cls_ids

    stage_patients = {}
    for frac in fractions:
        current = []
        for cls in CLASS_NAMES:
            cls_ids = ordered_per_class[cls]
            if len(cls_ids) == 0:
                continue
            if math.isclose(frac, 1.0):
                n_take = len(cls_ids)
            else:
                n_take = max(1, int(round(len(cls_ids) * frac)))
                n_take = min(n_take, len(cls_ids))
            current.extend(cls_ids[:n_take])
        stage_patients[frac] = sorted(current)
    return stage_patients


def format_fraction_tag(frac: float):
    return f"frac{int(round(frac * 100)):03d}"


def parse_args():
    parser = argparse.ArgumentParser(description="Generate stage-wise MIL split files")
    parser.add_argument("--label-csv", type=str, default=LABEL_CSV)
    parser.add_argument("--input-splits-file", type=str, default=INPUT_SPLITS_FILE)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fractions", type=str, default="0.4,0.6,0.8,1.0")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    fractions = sorted({float(x.strip()) for x in args.fractions.split(",") if x.strip()})

    patient_classes = load_patient_labels(args.label_csv)
    with open(args.input_splits_file, "r", encoding="utf-8") as f:
        fold_splits = json.load(f)

    manifest_rows = []
    per_fraction_records = {frac: [] for frac in fractions}

    for fold_rec in fold_splits:
        fold = int(fold_rec["fold"])
        train_patients = [str(pid) for pid in fold_rec["train_patients"]]
        test_patients = [str(pid) for pid in fold_rec["test_patients"]]

        stage_patients = build_stage_train_patients(
            train_patients=train_patients,
            patient_classes=patient_classes,
            fractions=fractions,
            seed=args.seed + fold,
        )

        for frac in fractions:
            selected_train = stage_patients[frac]
            class_counts = {
                cls: sum(patient_classes.get(pid) == cls for pid in selected_train)
                for cls in CLASS_NAMES
            }

            per_fraction_records[frac].append(
                {
                    "fold": fold,
                    "train_patients": selected_train,
                    "test_patients": test_patients,
                    "n_train": len(selected_train),
                    "n_test": len(test_patients),
                }
            )
            manifest_rows.append(
                {
                    "stage_fraction": frac,
                    "fold": fold,
                    "n_train": len(selected_train),
                    "n_test": len(test_patients),
                    **class_counts,
                }
            )

    for frac in fractions:
        tag = format_fraction_tag(frac)
        out_path = os.path.join(args.output_dir, f"fold_splits_{tag}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(per_fraction_records[frac], f, ensure_ascii=False, indent=2)
        print(f"saved: {out_path}")

    manifest_df = pd.DataFrame(manifest_rows).sort_values(["stage_fraction", "fold"])
    manifest_csv = os.path.join(args.output_dir, "stage_split_manifest.csv")
    manifest_df.to_csv(manifest_csv, index=False)
    print(f"saved: {manifest_csv}")


if __name__ == "__main__":
    main()
