#!/usr/bin/env python3
"""Labelled case-library growth analysis.

For each prespecified patient fold and each library fraction, a cumulative,
class-stratified subset is sampled from that fold's *training* patients. Both
the retrieval library and the downstream classifier use only that subset; the
held-out patients are evaluated once and never enter the library.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.retrieval_cv import fold_features
from level.patient_level_retrieval import CLASS_NAMES, STRUCTURE_NAMES, load_patient_labels, load_patches


def sample_library(train_patient_ids, patient_classes, fraction, seed):
    """Select a reproducible cumulative per-class subset from one train fold."""
    rng = np.random.RandomState(seed)
    by_class = defaultdict(list)
    for patient_id in train_patient_ids:
        if patient_id in patient_classes:
            by_class[patient_classes[patient_id]].append(patient_id)
    selected = []
    for class_name in CLASS_NAMES:
        candidates = sorted(by_class[class_name])
        rng.shuffle(candidates)
        if candidates:
            selected.extend(candidates[: max(1, int(round(len(candidates) * fraction)))])
    return sorted(selected)


def parse_args():
    parser = argparse.ArgumentParser(description="Labelled case-library growth analysis")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--label-csv", required=True)
    parser.add_argument("--fold-splits-json", required=True)
    parser.add_argument("--output-dir", default="results/library_growth")
    parser.add_argument("--fractions", default="0.4,0.6,0.8,1.0")
    parser.add_argument("--splits", nargs="+", default=[f"split_0{i}" for i in range(1, 9)])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--k-sample", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-gpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    fractions = sorted({float(value) for value in args.fractions.split(",")})
    if not fractions or min(fractions) <= 0 or max(fractions) > 1:
        raise ValueError("fractions must be in (0, 1].")
    os.makedirs(args.output_dir, exist_ok=True)
    patient_classes = load_patient_labels(args.label_csv)
    data = load_patches(args.data_dir, args.splits)
    with open(args.fold_splits_json, encoding="utf-8") as handle:
        folds = json.load(handle)
    encoder = LabelEncoder().fit(CLASS_NAMES)
    rows, manifest = [], []

    for fraction in fractions:
        for fold in folds:
            fold_number = int(fold["fold"])
            library_ids = sample_library(fold["train_patients"], patient_classes, fraction, args.seed + fold_number)
            x_train, y_train, train_ids, x_test, y_test, test_ids, _ = fold_features(
                data, patient_classes, train_patient_ids=library_ids, test_patient_ids=fold["test_patients"],
                class_names=CLASS_NAMES, structure_names=STRUCTURE_NAMES, top_k=args.top_k,
                k_sample=args.k_sample, seed=args.seed, use_gpu=args.use_gpu,
            )
            y_train_enc, y_test_enc = encoder.transform(y_train), encoder.transform(y_test)
            imputer = SimpleImputer(strategy="constant", fill_value=0.0)
            scaler = StandardScaler()
            x_train = scaler.fit_transform(imputer.fit_transform(x_train))
            x_test = scaler.transform(imputer.transform(x_test))
            model = LogisticRegression(random_state=args.seed, max_iter=1000, class_weight="balanced", solver="lbfgs")
            model.fit(x_train, y_train_enc)
            probabilities = np.zeros((len(x_test), len(CLASS_NAMES)), dtype=float)
            probabilities[:, model.classes_] = model.predict_proba(x_test)
            prediction = probabilities.argmax(axis=1)
            try:
                auc = roc_auc_score(y_test_enc, probabilities, multi_class="ovr", average="macro", labels=range(len(CLASS_NAMES)))
            except ValueError:
                auc = float("nan")
            rows.append({"stage_fraction": fraction, "fold": fold_number, "auc": auc,
                         "acc": accuracy_score(y_test_enc, prediction),
                         "f1": f1_score(y_test_enc, prediction, average="macro", zero_division=0),
                         "n_library_train_patients": len(train_ids), "n_test": len(test_ids)})
            manifest.append({"stage_fraction": fraction, "fold": fold_number,
                             "library_train_patients": train_ids, "test_patients": test_ids})

    results = pd.DataFrame(rows)
    summary = results.groupby("stage_fraction", as_index=False).agg(
        auc_mean=("auc", "mean"), auc_std=("auc", "std"),
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        n_library_train_patients=("n_library_train_patients", "mean"),
    )
    results.to_csv(os.path.join(args.output_dir, "library_growth_fold_results.csv"), index=False)
    summary.to_csv(os.path.join(args.output_dir, "library_growth_summary.csv"), index=False)
    with open(os.path.join(args.output_dir, "library_growth_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    with open(os.path.join(args.output_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump({**vars(args), "evaluation": "fixed-fold retrieval library"}, handle, indent=2)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
