#!/usr/bin/env python3
"""Five-class patient-level retrieval evaluation.

Each fold is fixed before features are generated.  The retrieval library and
all labels available to a test query are restricted to the training patients
of that fold.  Training queries also exclude their own patches.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.retrieval_cv import fold_features

CLASS_NAMES = ["Normal", "Borderline TCMR", "Active TCMR", "ABMR", "Mixed Rejections"]
STRUCTURE_NAMES = {1: "Arteriole", 2: "Glomerulus", 3: "PTC", 4: "Renal_Tubule"}
COARSE_CLASS_MAP = {
    "normal": "Normal", "Normal": "Normal", "ky_TCMR": "Borderline TCMR",
    "Borderline TCMR": "Borderline TCMR", "hdx_TCMR": "Active TCMR",
    "Active TCMR": "Active TCMR", "hdxmh_BMR": "ABMR", "hdx_BMR": "ABMR",
    "C4d_hdx_BMR": "ABMR", "ABMR": "ABMR", " TCMR_BMR": "Mixed Rejections",
    " TCMR_cBMR": "Mixed Rejections", "TCMR_BMR": "Mixed Rejections",
    "TCMR_cBMR": "Mixed Rejections", "Mixed Rejections": "Mixed Rejections",
}


def load_patient_labels(path: str):
    frame = pd.read_csv(path)
    if not {"id", "class"}.issubset(frame.columns):
        raise ValueError("label CSV must contain `id` and `class` columns.")
    frame["id"] = frame["id"].astype(str)
    frame["class"] = frame["class"].astype(str).str.strip()
    frame["mapped"] = frame["class"].map(COARSE_CLASS_MAP)
    unknown = frame.loc[frame["mapped"].isna(), "class"].unique()
    if len(unknown):
        raise ValueError(f"Unmapped diagnostic labels: {unknown.tolist()}")
    return dict(zip(frame["id"], frame["mapped"]))


def load_patches(data_dir: str, splits: list[str]):
    features, structures, patient_ids = [], [], []
    patient_to_indices = defaultdict(list)
    for split in splits:
        files = sorted(glob(os.path.join(data_dir, split, "*.npz")))
        print(f"Loading {split}: {len(files)} files")
        for path in tqdm(files, desc=split):
            record = np.load(path, allow_pickle=False)
            required = {"feat", "structure_pred", "patient_id"}
            if not required.issubset(record.files):
                raise ValueError(f"{path} lacks required keys {sorted(required)}")
            index = len(features)
            patient_id = str(record["patient_id"])
            features.append(record["feat"].astype(np.float32))
            structures.append(int(record["structure_pred"]))
            patient_ids.append(patient_id)
            patient_to_indices[patient_id].append(index)
    if not features:
        raise FileNotFoundError("No patch .npz files were loaded.")
    feats = np.asarray(features, dtype=np.float32)
    return {
        "feats_norm": feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8),
        "structure_pred": np.asarray(structures, dtype=np.int32),
        "patient_ids": np.asarray(patient_ids),
        "patient_to_indices": dict(patient_to_indices),
    }


def make_splits(patient_ids, labels, n_folds, seed, split_file):
    if split_file:
        with open(split_file, encoding="utf-8") as handle:
            return json.load(handle)
    encoded = LabelEncoder().fit_transform(labels)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    patient_ids = np.asarray(patient_ids)
    return [
        {"fold": fold, "train_patients": patient_ids[train].tolist(), "test_patients": patient_ids[test].tolist()}
        for fold, (train, test) in enumerate(splitter.split(patient_ids, encoded), start=1)
    ]


def evaluate(data, patient_classes, split_records, args):
    encoder = LabelEncoder().fit(CLASS_NAMES)
    fold_rows, prediction_rows = [], []
    for record in split_records:
        x_train, y_train, train_ids, x_test, y_test, test_ids, feature_names = fold_features(
            data, patient_classes, train_patient_ids=record["train_patients"],
            test_patient_ids=record["test_patients"], class_names=CLASS_NAMES,
            structure_names=STRUCTURE_NAMES, top_k=args.top_k, k_sample=args.k_sample,
            seed=args.seed, use_gpu=args.use_gpu,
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
        predictions = probabilities.argmax(axis=1)
        try:
            auc = roc_auc_score(y_test_enc, probabilities, multi_class="ovr", average="macro", labels=range(len(CLASS_NAMES)))
        except ValueError:
            auc = float("nan")
        fold_rows.append({"fold": int(record["fold"]), "auc": auc, "acc": accuracy_score(y_test_enc, predictions), "f1": f1_score(y_test_enc, predictions, average="macro", zero_division=0), "n_train": len(train_ids), "n_test": len(test_ids)})
        for patient_id, true, prediction, proba in zip(test_ids, y_test, encoder.inverse_transform(predictions), probabilities):
            row = {"fold": int(record["fold"]), "patient_id": patient_id, "true_class": true, "pred_class": prediction}
            row.update({f"proba_{name}": value for name, value in zip(CLASS_NAMES, proba)})
            prediction_rows.append(row)
    return pd.DataFrame(fold_rows), pd.DataFrame(prediction_rows), feature_names


def parse_args():
    parser = argparse.ArgumentParser(description="Leakage-safe five-class patient-level retrieval CV")
    parser.add_argument("--data-dir", required=True, help="Directory containing split_01 ... split_08 patch .npz files")
    parser.add_argument("--label-csv", required=True, help="Private CSV with `id` and `class` columns")
    parser.add_argument("--output-dir", default="results/patient_level_retrieval")
    parser.add_argument("--fold-splits-json", help="Optional prespecified patient-level split file")
    parser.add_argument("--splits", nargs="+", default=[f"split_0{i}" for i in range(1, 9)])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--k-sample", type=int, default=200)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-gpu", action="store_true", help="Use faiss-gpu if installed; CPU is the default")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    patient_classes = load_patient_labels(args.label_csv)
    data = load_patches(args.data_dir, args.splits)
    patient_ids = sorted(pid for pid in data["patient_to_indices"] if pid in patient_classes)
    split_records = make_splits(patient_ids, [patient_classes[pid] for pid in patient_ids], args.n_folds, args.seed, args.fold_splits_json)
    with open(os.path.join(args.output_dir, "fold_splits.json"), "w", encoding="utf-8") as handle:
        json.dump(split_records, handle, indent=2, ensure_ascii=False)
    fold_results, predictions, feature_names = evaluate(data, patient_classes, split_records, args)
    fold_results.to_csv(os.path.join(args.output_dir, "fold_results.csv"), index=False)
    predictions.to_csv(os.path.join(args.output_dir, "patient_oof_predictions.csv"), index=False)
    with open(os.path.join(args.output_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump({**vars(args), "feature_names": feature_names, "evaluation": "patient-level cross-validation"}, handle, indent=2)
    print(fold_results.to_string(index=False))
    print(classification_report(predictions["true_class"], predictions["pred_class"], labels=CLASS_NAMES, zero_division=0))
    print(f"Saved cross-validation outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
