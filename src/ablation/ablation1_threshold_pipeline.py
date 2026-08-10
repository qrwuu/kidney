#!/usr/bin/env python3
"""
消融实验 1：去掉 patch 结构映射阶段的相似度阈值过滤

本脚本将两个原始阶段整合为同一条可复现实验链：
1. Step 1 结构预测：Teacher 检索 + Top-K 加权投票
2. Step 2 WSI 五分类：读取固定 fold_splits.json，在相同 split 下评估

默认行为：
- 与原始流程保持一致：Top-K=20，相似度阈值=0.6，类别权重不变
- 仅在传入 --disable-threshold-filtering 时执行 ablation 1
- 读取固定 fold_splits.json，保证 baseline / ablation 使用相同划分

说明：
- WSI 特征在每一折内生成：参考库只包含该折训练患者
- 训练患者查询时还会排除其自身 patch；测试患者不会进入参考库
"""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings
import sys
from pathlib import Path
from collections import defaultdict
from glob import glob

try:
    import faiss
except ImportError:
    faiss = None
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.retrieval_cv import fold_features

warnings.filterwarnings("ignore")


# ================================
# 默认配置
# ================================
# Input locations are deliberately required CLI arguments.  Do not place local
# participant-data paths in this public source file.
DEFAULT_TEACHER_DIR = None
DEFAULT_QUERY_BASE_DIR = None
DEFAULT_PREDICTION_DIR = "results/ablation1_structure_predictions"
DEFAULT_LABEL_CSV = None
DEFAULT_FOLD_SPLITS_JSON = None
DEFAULT_OUTPUT_DIR = "results/ablation1_threshold"

TOP_K = 20
EMBEDDING_DIM = 1536
K_SAMPLE = 200
RANDOM_SEED = 42

STRUCTURE_NAMES = {
    1: "arteriole",
    2: "glomerulus",
    3: "ptc",
    4: "renal_tubule",
}

STRUCTURE_NAMES_WSI = {
    1: "Arteriole",
    2: "Glomerulus",
    3: "PTC",
    4: "Renal_Tubule",
}

CLASS_WEIGHTS = {
    1: 2.0,
    2: 0.8,
    3: 7.5,
    4: 0.4,
}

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
PATIENT_DEDUP = True
AGGREGATE_FN = None


# ================================
# Step 1: 结构预测辅助函数
# ================================
def parse_teacher_filename(filename: str):
    basename = os.path.basename(filename)
    name = basename.replace(".npz", "")
    match = re.match(r"^(.+?)_(\d)_(\d+\.\d+)$", name)
    if not match:
        raise ValueError(f"无法解析 teacher 文件名: {filename}")
    return match.group(1), int(match.group(2)), float(match.group(3))


def parse_query_filename(filename: str):
    basename = os.path.basename(filename)
    name = basename.replace(".npz", "")

    match = re.match(r"^(.+?)_x(\d+)_y(\d+)_(.+)$", name)
    if match:
        return match.group(1), (int(match.group(2)), int(match.group(3))), match.group(4)

    match = re.match(r"^(.+?)_x(\d+)_y(\d+)$", name)
    if match:
        return match.group(1), (int(match.group(2)), int(match.group(3))), None

    raise ValueError(f"无法解析 query 文件名: {filename}")


def load_teacher_embeddings(teacher_dir: str):
    print("\n" + "=" * 60)
    print("Step 1.1: 加载 Teacher Embeddings")
    print("=" * 60)

    teacher_files = glob(os.path.join(teacher_dir, "*.npz"))
    print(f"Teacher 文件数: {len(teacher_files)}")

    embeddings, labels, probs = [], [], []
    for path in tqdm(teacher_files, desc="加载 Teacher"):
        try:
            _, structure_label, prob = parse_teacher_filename(path)
            if structure_label not in [1, 2, 3, 4]:
                continue
            feat = np.load(path)["arr_0"].astype(np.float32)
            embeddings.append(feat)
            labels.append(structure_label)
            probs.append(prob)
        except Exception as exc:
            print(f"警告: 跳过 {path}: {exc}")

    embeddings = np.array(embeddings, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    probs = np.array(probs, dtype=np.float32)

    print(f"有效 teacher embeddings: {len(embeddings)}")
    for label in [1, 2, 3, 4]:
        print(f"  {STRUCTURE_NAMES[label]}: {np.sum(labels == label)}")

    return embeddings, labels, probs


def build_ip_index(embeddings: np.ndarray, use_gpu: bool = True):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings_normalized = (embeddings / (norms + 1e-8)).astype(np.float32)
    index = faiss.IndexFlatIP(EMBEDDING_DIM)

    if use_gpu:
        try:
            if hasattr(faiss, "StandardGpuResources"):
                res = faiss.StandardGpuResources()
                index = faiss.index_cpu_to_gpu(res, 0, index)
                print("FAISS 使用 GPU")
            else:
                print("faiss-gpu 不可用，回退 CPU")
        except Exception as exc:
            print(f"GPU 不可用，回退 CPU: {exc}")

    index.add(embeddings_normalized)
    return index


def weighted_majority_vote(similarities, neighbor_labels, neighbor_probs):
    scores = np.zeros(4, dtype=np.float32)
    for i in range(len(similarities)):
        w_sim = max(float(similarities[i]), 0.0)
        w_prob = float(neighbor_probs[i])
        label = int(neighbor_labels[i])
        if 1 <= label <= 4:
            scores[label - 1] += w_sim * w_prob * CLASS_WEIGHTS[label]

    total_score = float(scores.sum())
    if total_score > 0:
        structure_prob = scores / total_score
        structure_pred = int(np.argmax(scores) + 1)
    else:
        structure_pred = int(neighbor_labels[0])
        structure_prob = np.zeros(4, dtype=np.float32)
        structure_prob[structure_pred - 1] = 1.0
    return structure_pred, structure_prob


def process_query_split(
    split_name: str,
    query_base_dir: str,
    output_dir: str,
    index,
    teacher_labels: np.ndarray,
    teacher_probs: np.ndarray,
    similarity_threshold: float,
    disable_threshold_filtering: bool,
):
    split_dir = os.path.join(query_base_dir, split_name)
    output_subdir = os.path.join(output_dir, split_name)
    os.makedirs(output_subdir, exist_ok=True)

    query_files = glob(os.path.join(split_dir, "*.npz"))
    print(f"\n处理 {split_name}: {len(query_files)} 个 query patch")

    total_count, kept_count, discarded_count = 0, 0, 0
    class_counts = {1: 0, 2: 0, 3: 0, 4: 0}

    for query_file in tqdm(query_files, desc=split_name):
        total_count += 1
        try:
            patient_id, patch_coord, augment = parse_query_filename(query_file)
            feat = np.load(query_file)["arr_0"].astype(np.float32)
            feat_norm = (feat / (np.linalg.norm(feat) + 1e-8)).reshape(1, -1).astype(np.float32)

            similarities, indices = index.search(feat_norm, TOP_K)
            similarities = similarities[0]
            indices = indices[0]

            if disable_threshold_filtering:
                valid_similarities = similarities
                valid_indices = indices
            else:
                mask = similarities >= similarity_threshold
                valid_similarities = similarities[mask]
                valid_indices = indices[mask]
                if len(valid_similarities) == 0:
                    discarded_count += 1
                    continue

            valid_labels = teacher_labels[valid_indices]
            valid_probs = teacher_probs[valid_indices]
            structure_pred, structure_prob = weighted_majority_vote(
                valid_similarities, valid_labels, valid_probs
            )

            kept_count += 1
            class_counts[structure_pred] += 1

            if augment:
                output_filename = f"{patient_id}_x{patch_coord[0]}_y{patch_coord[1]}_{augment}.npz"
            else:
                output_filename = f"{patient_id}_x{patch_coord[0]}_y{patch_coord[1]}.npz"
            output_path = os.path.join(output_subdir, output_filename)

            np.savez(
                output_path,
                feat=feat,
                structure_pred=structure_pred,
                structure_prob=structure_prob,
                patient_id=patient_id,
                patch_coordinate=np.array(patch_coord),
                augment=augment if augment else "",
                num_valid_neighbors=len(valid_similarities),
                max_similarity=float(similarities[0]),
            )
        except Exception as exc:
            print(f"警告: 处理失败 {query_file}: {exc}")
            discarded_count += 1

    print(
        f"{split_name} 完成: total={total_count}, kept={kept_count}, "
        f"discarded={discarded_count}"
    )
    return {
        "split": split_name,
        "total": total_count,
        "kept": kept_count,
        "discarded": discarded_count,
        "class_counts": class_counts,
    }


def run_structure_prediction(args):
    print("\n" + "=" * 60)
    print("运行 Step 1: 结构预测")
    print("=" * 60)
    print(f"Teacher 目录: {args.teacher_dir}")
    print(f"Query 目录: {args.query_base_dir}")
    print(f"预测输出目录: {args.prediction_dir}")
    print(f"Top-K: {TOP_K}")
    if args.disable_threshold_filtering:
        print("相似度阈值过滤: 已关闭（Ablation 1）")
    else:
        print(f"相似度阈值: {args.similarity_threshold}")

    os.makedirs(args.prediction_dir, exist_ok=True)
    teacher_embeddings, teacher_labels, teacher_probs = load_teacher_embeddings(args.teacher_dir)
    index = build_ip_index(teacher_embeddings, use_gpu=not args.no_gpu)

    split_stats = []
    total_stats = {
        "total": 0,
        "kept": 0,
        "discarded": 0,
        "class_counts": {1: 0, 2: 0, 3: 0, 4: 0},
    }

    for split_name in args.splits:
        stats = process_query_split(
            split_name=split_name,
            query_base_dir=args.query_base_dir,
            output_dir=args.prediction_dir,
            index=index,
            teacher_labels=teacher_labels,
            teacher_probs=teacher_probs,
            similarity_threshold=args.similarity_threshold,
            disable_threshold_filtering=args.disable_threshold_filtering,
        )
        split_stats.append(stats)
        total_stats["total"] += stats["total"]
        total_stats["kept"] += stats["kept"]
        total_stats["discarded"] += stats["discarded"]
        for label, count in stats["class_counts"].items():
            total_stats["class_counts"][label] += count

    stats_path = os.path.join(args.output_dir, "step1_structure_prediction_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "disable_threshold_filtering": args.disable_threshold_filtering,
                "similarity_threshold": args.similarity_threshold,
                "top_k": TOP_K,
                "prediction_dir": args.prediction_dir,
                "splits": split_stats,
                "total": total_stats,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Step 1 统计已保存: {stats_path}")


# ================================
# Step 2: WSI 五分类辅助函数
# ================================
def load_patient_labels(label_csv: str):
    df = pd.read_csv(label_csv)
    df["id"] = df["id"].astype(str)
    df["class"] = df["class"].astype(str).str.strip()
    df["class_mapped"] = df["class"].map(COARSE_CLASS_MAP)

    unmapped = df[df["class_mapped"].isna()]["class"].unique()
    if len(unmapped) > 0:
        print(f"警告: 以下类别未直接映射，将按关键词自动推断: {unmapped}")
        for cls in unmapped:
            if "TCMR" in cls and "BMR" in cls:
                df.loc[df["class"] == cls, "class_mapped"] = "Mixed Rejections"
            elif "TCMR" in cls:
                if "ky" in cls or "border" in cls.lower():
                    df.loc[df["class"] == cls, "class_mapped"] = "Borderline TCMR"
                else:
                    df.loc[df["class"] == cls, "class_mapped"] = "Active TCMR"
            elif "BMR" in cls:
                df.loc[df["class"] == cls, "class_mapped"] = "ABMR"
            else:
                df.loc[df["class"] == cls, "class_mapped"] = "Normal"

    patient_classes = dict(zip(df["id"], df["class_mapped"]))
    print("\n病人标签分布:")
    counts = pd.Series(list(patient_classes.values())).value_counts()
    for cls in CLASS_NAMES:
        print(f"  {cls}: {counts.get(cls, 0)}")
    return patient_classes


def load_predicted_patches(prediction_dir: str, splits):
    print("\n" + "=" * 60)
    print("Step 2.1: 加载结构预测后的 patch 数据")
    print("=" * 60)

    all_feats, all_structure_pred, all_patient_ids = [], [], []
    patient_to_indices = defaultdict(list)
    idx = 0

    for split_name in splits:
        split_dir = os.path.join(prediction_dir, split_name)
        if not os.path.exists(split_dir):
            print(f"警告: 目录不存在，跳过 {split_dir}")
            continue
        npz_files = glob(os.path.join(split_dir, "*.npz"))
        print(f"加载 {split_name}: {len(npz_files)} 个文件")
        for npz_file in tqdm(npz_files, desc=f"load_{split_name}"):
            try:
                d = np.load(npz_file, allow_pickle=True)
                all_feats.append(d["feat"].astype(np.float32))
                all_structure_pred.append(int(d["structure_pred"]))
                patient_id = str(d["patient_id"])
                all_patient_ids.append(patient_id)
                patient_to_indices[patient_id].append(idx)
                idx += 1
            except Exception as exc:
                print(f"警告: 跳过 {npz_file}: {exc}")

    all_feats = np.array(all_feats, dtype=np.float32)
    all_structure_pred = np.array(all_structure_pred, dtype=np.int32)
    all_patient_ids = np.array(all_patient_ids)

    norms = np.linalg.norm(all_feats, axis=1, keepdims=True)
    all_feats_norm = all_feats / (norms + 1e-8)

    print(f"patch 总数: {len(all_feats)}")
    print(f"病人数: {len(patient_to_indices)}")
    for s in [1, 2, 3, 4]:
        print(f"  {STRUCTURE_NAMES_WSI[s]}: {np.sum(all_structure_pred == s)}")

    return {
        "feats": all_feats,
        "feats_norm": all_feats_norm.astype(np.float32),
        "structure_pred": all_structure_pred,
        "patient_ids": all_patient_ids,
        "patient_to_indices": dict(patient_to_indices),
    }


def stratified_sample_indices(patient_indices, structure_pred, k_sample=K_SAMPLE):
    rng = np.random.RandomState(RANDOM_SEED)
    structure_indices = defaultdict(list)
    for idx in patient_indices:
        structure_indices[int(structure_pred[idx])].append(idx)

    query_indices = []
    for s in [1, 2, 3, 4]:
        s_idx = structure_indices[s]
        if len(s_idx) == 0:
            continue
        if len(s_idx) <= k_sample:
            query_indices.extend(s_idx)
        else:
            query_indices.extend(rng.choice(s_idx, k_sample, replace=False).tolist())
    return query_indices


# Fixed-fold feature construction is provided by src/common/retrieval_cv.py.


def load_fixed_folds(fold_splits_json: str):
    with open(fold_splits_json, "r", encoding="utf-8") as f:
        fold_splits = json.load(f)
    print(f"\n固定划分文件: {fold_splits_json}")
    print(f"折数: {len(fold_splits)}")
    return fold_splits


def evaluate_fixed_folds(data, patient_classes, le, fold_splits, output_dir, use_gpu: bool):
    """Evaluate fixed patient folds with a fixed-fold retrieval library."""
    n_classes = len(le.classes_)
    fold_results, used_split_records = [], []
    y_true_all, y_pred_all, y_proba_all, pid_test_all, feature_rows = [], [], [], [], []
    feature_names = None
    print("\n" + "=" * 60)
    print("Step 2.3: fixed folds with fixed-fold retrieval library")
    print("=" * 60)
    for fold_info in fold_splits:
        fold_no = int(fold_info["fold"])
        x_train, y_train, train_ids, x_test, y_test, test_ids, feature_names = fold_features(
            data, patient_classes,
            train_patient_ids=fold_info["train_patients"], test_patient_ids=fold_info["test_patients"],
            class_names=CLASS_NAMES, structure_names=STRUCTURE_NAMES_WSI, top_k=TOP_K,
            k_sample=K_SAMPLE, seed=RANDOM_SEED, use_gpu=use_gpu,
            patient_dedup=PATIENT_DEDUP, aggregate_fn=AGGREGATE_FN,
        )
        y_train_encoded = le.transform(y_train)
        y_test_encoded = le.transform(y_test)
        imputer = SimpleImputer(strategy="constant", fill_value=0.0)
        scaler = StandardScaler()
        x_train_sc = scaler.fit_transform(imputer.fit_transform(x_train))
        x_test_sc = scaler.transform(imputer.transform(x_test))
        model = LogisticRegression(random_state=RANDOM_SEED, max_iter=1000, class_weight="balanced", multi_class="multinomial", solver="lbfgs")
        model.fit(x_train_sc, y_train_encoded)
        y_proba = np.zeros((len(x_test_sc), n_classes), dtype=np.float32)
        y_proba[:, model.classes_] = model.predict_proba(x_test_sc)
        y_pred = y_proba.argmax(axis=1)
        try:
            auc = roc_auc_score(y_test_encoded, y_proba, multi_class="ovr", average="macro", labels=list(range(n_classes)))
        except ValueError:
            auc = float("nan")
        acc = accuracy_score(y_test_encoded, y_pred)
        f1 = f1_score(y_test_encoded, y_pred, average="macro", zero_division=0)
        fold_results.append({"fold": fold_no, "auc": auc, "acc": acc, "f1": f1, "n_train": len(train_ids), "n_test": len(test_ids)})
        used_split_records.append({"fold": fold_no, "train_patients": train_ids, "test_patients": test_ids, "n_train": len(train_ids), "n_test": len(test_ids)})
        y_true_all.extend(y_test_encoded.tolist())
        y_pred_all.extend(y_pred.tolist())
        y_proba_all.extend(y_proba.tolist())
        pid_test_all.extend(test_ids)
        feature_rows.extend(x_test.tolist())
        print(f"Fold {fold_no}: AUC={auc:.4f}  Acc={acc:.4f}  Macro-F1={f1:.4f} (train={len(train_ids)}, test={len(test_ids)})")
    with open(os.path.join(output_dir, "fold_splits_used.json"), "w", encoding="utf-8") as handle:
        json.dump(used_split_records, handle, indent=2, ensure_ascii=False)
    return (fold_results, np.asarray(y_true_all, dtype=int), np.asarray(y_pred_all, dtype=int),
            np.asarray(y_proba_all, dtype=np.float32), pid_test_all,
            np.asarray(feature_rows, dtype=np.float32), feature_names)

def print_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    print("\n混淆矩阵（行=真实，列=预测）:")
    print("              " + "  ".join(f"{name[:6]:>7}" for name in class_names))
    for i, row in enumerate(cm):
        print(
            f"  {class_names[i][:12]:<12}  " +
            "  ".join(f"{v:>7d}" for v in row)
        )
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))


def save_final_results(
    output_dir: str,
    fold_results,
    X,
    y_str,
    pid_list,
    feature_names,
    y_true_all,
    y_pred_all,
    y_proba_all,
    pid_test_all,
    le,
):
    fold_df = pd.DataFrame(fold_results)
    fold_df.loc[len(fold_df)] = {
        "fold": "Mean",
        "auc": np.nanmean([r["auc"] for r in fold_results]),
        "acc": np.mean([r["acc"] for r in fold_results]),
        "f1": np.mean([r["f1"] for r in fold_results]),
    }
    fold_df.loc[len(fold_df)] = {
        "fold": "Std",
        "auc": np.nanstd([r["auc"] for r in fold_results]),
        "acc": np.std([r["acc"] for r in fold_results]),
        "f1": np.std([r["f1"] for r in fold_results]),
    }
    fold_df.to_csv(os.path.join(output_dir, "fold_results.csv"), index=False)

    patient_feature_df = pd.DataFrame(X, columns=feature_names)
    patient_feature_df.insert(0, "patient_id", pid_list)
    patient_feature_df.insert(1, "true_class", y_str)
    patient_feature_df.to_csv(
        os.path.join(output_dir, "patient_features_all.csv"),
        index=False,
    )

    test_pred_df = pd.DataFrame({
        "patient_id": pid_test_all,
        "true_class": le.inverse_transform(y_true_all),
        "pred_class": le.inverse_transform(y_pred_all),
    })
    for i, cls in enumerate(le.classes_):
        test_pred_df[f"proba_{cls}"] = y_proba_all[:, i]
    test_pred_df.to_csv(
        os.path.join(output_dir, "patient_test_predictions.csv"),
        index=False,
    )


# ================================
# 主流程
# ================================
def build_argparser():
    parser = argparse.ArgumentParser(description="消融实验1：阈值过滤开/关的一体化 pipeline")
    parser.add_argument("--teacher-dir", type=str, required=True, default=DEFAULT_TEACHER_DIR)
    parser.add_argument("--query-base-dir", type=str, required=True, default=DEFAULT_QUERY_BASE_DIR)
    parser.add_argument("--prediction-dir", type=str, default=DEFAULT_PREDICTION_DIR)
    parser.add_argument("--label-csv", type=str, required=True, default=DEFAULT_LABEL_CSV)
    parser.add_argument("--fold-splits-json", type=str, required=True, default=DEFAULT_FOLD_SPLITS_JSON)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--similarity-threshold", type=float, default=0.6)
    parser.add_argument("--disable-threshold-filtering", action="store_true")
    parser.add_argument("--skip-step1", action="store_true", help="跳过结构预测，直接复用 prediction-dir")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["split_01", "split_02", "split_03", "split_04",
                 "split_05", "split_06", "split_07", "split_08"],
    )
    return parser


def main():
    args = build_argparser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print("=" * 60)
    print("Ablation 1: threshold-filtering pipeline")
    print("=" * 60)
    if not args.skip_step1:
        run_structure_prediction(args)
    patient_classes = load_patient_labels(args.label_csv)
    data = load_predicted_patches(args.prediction_dir, args.splits)
    if len(data["feats"]) == 0:
        raise RuntimeError("No predicted patch features were loaded.")
    le = LabelEncoder().fit(CLASS_NAMES)
    fold_splits = load_fixed_folds(args.fold_splits_json)
    fold_results, y_true_all, y_pred_all, y_proba_all, pid_test_all, X, feature_names = evaluate_fixed_folds(
        data=data, patient_classes=patient_classes, le=le, fold_splits=fold_splits,
        output_dir=args.output_dir, use_gpu=not args.no_gpu,
    )
    print_confusion_matrix(y_true_all, y_pred_all, list(le.classes_))
    save_final_results(args.output_dir, fold_results, X, le.inverse_transform(y_true_all), pid_test_all,
                       feature_names, y_true_all, y_pred_all, y_proba_all, pid_test_all, le)
    with open(os.path.join(args.output_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump({**vars(args), "top_k": TOP_K, "k_sample": K_SAMPLE,
                   "patient_dedup": PATIENT_DEDUP,
                   "evaluation": "patient-level cross-validation"}, handle, indent=2, ensure_ascii=False)
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
