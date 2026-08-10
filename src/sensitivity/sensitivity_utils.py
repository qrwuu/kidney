#!/usr/bin/env python3
"""
五分类鲁棒性实验公共工具：

- 复用 ablation_5fenlei/ablation1_threshold_pipeline.py 的核心流程
- 支持批量跑不同 Top-K / similarity threshold
- 每个设置分别保存 prediction/output，避免互相污染
- 统一生成 summary CSV、paper table 与汇总图
"""

from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import asdict, dataclass
from glob import glob
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder


BASE_SCRIPT = Path(__file__).resolve().parents[1] / "ablation" / "ablation1_threshold_pipeline.py"
DEFAULT_SPLITS = [
    "split_01",
    "split_02",
    "split_03",
    "split_04",
    "split_05",
    "split_06",
    "split_07",
    "split_08",
]

LINE_COLORS = {
    "auc": "#204a87",
    "acc": "#2f855a",
    "f1": "#c05621",
}

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.dpi"] = 600
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"


@dataclass
class ExperimentConfig:
    experiment_name: str
    setting_label: str
    top_k: int
    similarity_threshold: float
    prediction_dir: str
    output_dir: str


def load_base_module():
    spec = importlib.util.spec_from_file_location("ablation1_threshold_pipeline", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载基础脚本: {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def count_prediction_files(prediction_dir: str, splits: list[str]):
    per_split = {}
    total = 0
    for split_name in splits:
        split_dir = os.path.join(prediction_dir, split_name)
        count = len(glob(os.path.join(split_dir, "*.npz"))) if os.path.isdir(split_dir) else 0
        per_split[split_name] = count
        total += count
    return total, per_split


def clear_prediction_split_files(prediction_dir: str, splits: list[str]):
    ensure_dir(prediction_dir)
    removed = 0
    for split_name in splits:
        split_dir = os.path.join(prediction_dir, split_name)
        if not os.path.isdir(split_dir):
            continue
        for npz_path in glob(os.path.join(split_dir, "*.npz")):
            os.remove(npz_path)
            removed += 1
    return removed


def build_args(
    *,
    module,
    teacher_dir: str,
    query_base_dir: str,
    prediction_dir: str,
    label_csv: str,
    fold_splits_json: str,
    output_dir: str,
    similarity_threshold: float,
    skip_step1: bool,
    no_gpu: bool,
    splits: list[str],
):
    return SimpleNamespace(
        teacher_dir=teacher_dir,
        query_base_dir=query_base_dir,
        prediction_dir=prediction_dir,
        label_csv=label_csv,
        fold_splits_json=fold_splits_json,
        output_dir=output_dir,
        similarity_threshold=similarity_threshold,
        disable_threshold_filtering=False,
        skip_step1=skip_step1,
        no_gpu=no_gpu,
        splits=splits,
    )


def save_overall_artifacts(output_dir: str, y_true_all, y_pred_all, y_proba_all, le):
    report_df = pd.DataFrame(
        classification_report(
            y_true_all,
            y_pred_all,
            target_names=le.classes_,
            output_dict=True,
            zero_division=0,
        )
    ).T
    report_df.to_csv(os.path.join(output_dir, "classification_report.csv"))

    cm = confusion_matrix(y_true_all, y_pred_all, labels=list(range(len(le.classes_))))
    cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
    cm_df.to_csv(os.path.join(output_dir, "confusion_matrix.csv"))

    try:
        overall_auc = roc_auc_score(
            y_true_all,
            y_proba_all,
            multi_class="ovr",
            average="macro",
            labels=list(range(len(le.classes_))),
        )
    except Exception:
        overall_auc = float("nan")

    overall_metrics = {
        "overall_auc_ovr": float(overall_auc),
        "overall_accuracy": float(accuracy_score(y_true_all, y_pred_all)),
        "overall_macro_f1": float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)),
        "n_test_predictions": int(len(y_true_all)),
    }
    with open(os.path.join(output_dir, "overall_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(overall_metrics, f, indent=2, ensure_ascii=False)
    return overall_metrics


def run_single_experiment(
    *,
    config: ExperimentConfig,
    teacher_dir: str,
    query_base_dir: str,
    label_csv: str,
    fold_splits_json: str,
    splits: list[str],
    skip_step1: bool,
    no_gpu: bool,
):
    module = load_base_module()
    original_top_k = int(module.TOP_K)

    try:
        module.TOP_K = int(config.top_k)
        ensure_dir(config.output_dir)

        args = build_args(
            module=module,
            teacher_dir=teacher_dir,
            query_base_dir=query_base_dir,
            prediction_dir=config.prediction_dir,
            label_csv=label_csv,
            fold_splits_json=fold_splits_json,
            output_dir=config.output_dir,
            similarity_threshold=float(config.similarity_threshold),
            skip_step1=skip_step1,
            no_gpu=no_gpu,
            splits=splits,
        )

        print("\n" + "=" * 72)
        print(f"{config.experiment_name}: {config.setting_label}")
        print("=" * 72)
        print(f"Top-K: {config.top_k}")
        print(f"Similarity threshold: {config.similarity_threshold:.2f}")
        print(f"Prediction dir: {config.prediction_dir}")
        print(f"Output dir: {config.output_dir}")

        if skip_step1:
            total_files, per_split = count_prediction_files(config.prediction_dir, splits)
            if total_files == 0:
                raise FileNotFoundError(
                    f"skip-step1 模式下 prediction_dir 中没有任何 patch 预测文件: {config.prediction_dir}"
                )
            print("跳过 Step 1，复用已有结构预测结果:")
            for split_name in splits:
                print(f"  {split_name}: {per_split.get(split_name, 0)}")
        else:
            removed = clear_prediction_split_files(config.prediction_dir, splits)
            if removed > 0:
                print(f"已清理旧的 step1 预测文件: {removed}")
            module.run_structure_prediction(args)

        patient_classes = module.load_patient_labels(label_csv)
        data = module.load_predicted_patches(config.prediction_dir, splits)
        if len(data["feats"]) == 0:
            raise RuntimeError(
                "未加载到任何 patch 特征，请检查 prediction_dir 是否为空，或 step1 是否正确生成输出。"
            )

        le = LabelEncoder()
        le.fit(module.CLASS_NAMES)
        fold_splits = module.load_fixed_folds(fold_splits_json)
        fold_results, y_true_all, y_pred_all, y_proba_all, pid_test_all, X, feature_names = module.evaluate_fixed_folds(
            data=data,
            patient_classes=patient_classes,
            le=le,
            fold_splits=fold_splits,
            output_dir=config.output_dir,
            use_gpu=not no_gpu,
        )
        if X.size == 0 or len(pid_test_all) == 0:
            raise RuntimeError("病人级特征为空，无法继续评估。")
        y_str = le.inverse_transform(y_true_all)
        pid_list = pid_test_all

        print("\n" + "=" * 60)
        print("整体结果（固定 5 折拼接）")
        print("=" * 60)
        module.print_confusion_matrix(y_true_all, y_pred_all, list(le.classes_))

        overall_metrics = save_overall_artifacts(
            output_dir=config.output_dir,
            y_true_all=y_true_all,
            y_pred_all=y_pred_all,
            y_proba_all=y_proba_all,
            le=le,
        )
        print(f"整体 Macro AUC (OvR): {overall_metrics['overall_auc_ovr']:.4f}")

        module.save_final_results(
            output_dir=config.output_dir,
            fold_results=fold_results,
            X=X,
            y_str=y_str,
            pid_list=pid_list,
            feature_names=feature_names,
            y_true_all=y_true_all,
            y_pred_all=y_pred_all,
            y_proba_all=y_proba_all,
            pid_test_all=pid_test_all,
            le=le,
        )

        run_config = {
            **asdict(config),
            "teacher_dir": teacher_dir,
            "query_base_dir": query_base_dir,
            "label_csv": label_csv,
            "fold_splits_json": fold_splits_json,
            "splits": splits,
            "skip_step1": skip_step1,
            "no_gpu": no_gpu,
            "k_sample": int(module.K_SAMPLE),
            "class_weights": module.CLASS_WEIGHTS,
        }
        with open(os.path.join(config.output_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2, ensure_ascii=False)

        aucs = np.array([row["auc"] for row in fold_results], dtype=np.float32)
        accs = np.array([row["acc"] for row in fold_results], dtype=np.float32)
        f1s = np.array([row["f1"] for row in fold_results], dtype=np.float32)

        summary_row = {
            "experiment_name": config.experiment_name,
            "setting_label": config.setting_label,
            "top_k": int(config.top_k),
            "similarity_threshold": float(config.similarity_threshold),
            "n_patients": int(len(pid_list)),
            "auc_mean": float(np.nanmean(aucs)),
            "auc_std": float(np.nanstd(aucs)),
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
            "overall_auc_ovr": float(overall_metrics["overall_auc_ovr"]),
            "overall_accuracy": float(overall_metrics["overall_accuracy"]),
            "overall_macro_f1": float(overall_metrics["overall_macro_f1"]),
            "prediction_dir": config.prediction_dir,
            "output_dir": config.output_dir,
        }

        fold_rows = []
        for row in fold_results:
            fold_rows.append(
                {
                    "experiment_name": config.experiment_name,
                    "setting_label": config.setting_label,
                    "top_k": int(config.top_k),
                    "similarity_threshold": float(config.similarity_threshold),
                    "fold": row["fold"],
                    "auc": float(row["auc"]),
                    "acc": float(row["acc"]),
                    "f1": float(row["f1"]),
                }
            )

        return summary_row, fold_rows
    finally:
        module.TOP_K = original_top_k


def save_summary_tables(summary_df: pd.DataFrame, fold_df: pd.DataFrame, output_dir: str, prefix: str):
    ensure_dir(output_dir)
    summary_path = os.path.join(output_dir, f"{prefix}_summary.csv")
    fold_path = os.path.join(output_dir, f"{prefix}_fold_results.csv")
    paper_path = os.path.join(output_dir, f"{prefix}_paper_table.csv")

    summary_df.to_csv(summary_path, index=False)
    fold_df.to_csv(fold_path, index=False)

    paper_df = summary_df.copy()
    paper_df["AUC (5-fold mean±std)"] = paper_df.apply(
        lambda row: f"{row['auc_mean']:.4f} ± {row['auc_std']:.4f}",
        axis=1,
    )
    paper_df["Acc (5-fold mean±std)"] = paper_df.apply(
        lambda row: f"{row['acc_mean']:.4f} ± {row['acc_std']:.4f}",
        axis=1,
    )
    paper_df["Macro-F1 (5-fold mean±std)"] = paper_df.apply(
        lambda row: f"{row['f1_mean']:.4f} ± {row['f1_std']:.4f}",
        axis=1,
    )
    paper_df = paper_df[
        [
            "setting_label",
            "top_k",
            "similarity_threshold",
            "AUC (5-fold mean±std)",
            "Acc (5-fold mean±std)",
            "Macro-F1 (5-fold mean±std)",
            "overall_auc_ovr",
            "overall_accuracy",
            "overall_macro_f1",
        ]
    ]
    paper_df.to_csv(paper_path, index=False)


def _highlight_mask(x_values: np.ndarray, baseline_x: float | int | None):
    if baseline_x is None:
        return np.zeros(len(x_values), dtype=bool)
    return np.isclose(x_values.astype(float), float(baseline_x))


def plot_sensitivity_overview(
    summary_df: pd.DataFrame,
    *,
    x_col: str,
    x_label: str,
    title: str,
    output_prefix: str,
    baseline_x: float | int | None,
):
    plot_df = summary_df.sort_values(x_col).reset_index(drop=True)
    x = plot_df[x_col].to_numpy(dtype=float)
    highlight_mask = _highlight_mask(x, baseline_x)

    metric_specs = [
        ("auc_mean", "auc_std", "Macro AUC (OvR)", LINE_COLORS["auc"]),
        ("acc_mean", "acc_std", "Accuracy", LINE_COLORS["acc"]),
        ("f1_mean", "f1_std", "Macro F1", LINE_COLORS["f1"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, (mean_col, std_col, ylabel, color) in zip(axes, metric_specs):
        y = plot_df[mean_col].to_numpy(dtype=float)
        yerr = plot_df[std_col].to_numpy(dtype=float)

        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="-o",
            color=color,
            linewidth=2.2,
            markersize=6.5,
            capsize=4,
            markeredgecolor="black",
            markeredgewidth=0.9,
            zorder=2,
        )
        if baseline_x is not None:
            ax.axvline(float(baseline_x), color="#7a7a7a", linestyle="--", linewidth=1.2, zorder=1)
        if np.any(highlight_mask):
            ax.scatter(
                x[highlight_mask],
                y[highlight_mask],
                s=86,
                color="#f6ad55",
                edgecolor="black",
                linewidth=1.0,
                zorder=3,
            )

        y_span = max(float(np.nanmax(y) - np.nanmin(y)), 0.03)
        for xv, yv in zip(x, y):
            ax.text(xv, yv + y_span * 0.08, f"{yv:.3f}", ha="center", va="bottom", fontsize=9)

        ax.set_xlabel(x_label, fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.tick_params(axis="both", labelsize=10)
        ax.set_xlim(min(x) - 0.05 * max(1.0, max(x) - min(x)), max(x) + 0.05 * max(1.0, max(x) - min(x)))

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_prefix + ".png", bbox_inches="tight")
    fig.savefig(output_prefix + ".pdf", bbox_inches="tight")
    plt.close(fig)


def plot_auc_only(
    summary_df: pd.DataFrame,
    *,
    x_col: str,
    x_label: str,
    title: str,
    output_prefix: str,
    baseline_x: float | int | None,
):
    plot_df = summary_df.sort_values(x_col).reset_index(drop=True)
    x = plot_df[x_col].to_numpy(dtype=float)
    y = plot_df["auc_mean"].to_numpy(dtype=float)
    yerr = plot_df["auc_std"].to_numpy(dtype=float)
    highlight_mask = _highlight_mask(x, baseline_x)

    fig, ax = plt.subplots(figsize=(7.2, 5.1))
    ax.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="-o",
        color=LINE_COLORS["auc"],
        linewidth=2.4,
        markersize=7.2,
        capsize=4,
        markeredgecolor="black",
        markeredgewidth=1.0,
        zorder=2,
    )
    if baseline_x is not None:
        ax.axvline(float(baseline_x), color="#7a7a7a", linestyle="--", linewidth=1.2, zorder=1)
    if np.any(highlight_mask):
        ax.scatter(
            x[highlight_mask],
            y[highlight_mask],
            s=92,
            color="#f6ad55",
            edgecolor="black",
            linewidth=1.0,
            zorder=3,
        )

    y_span = max(float(np.nanmax(y) - np.nanmin(y)), 0.03)
    for xv, yv in zip(x, y):
        ax.text(xv, yv + y_span * 0.10, f"{yv:.3f}", ha="center", va="bottom", fontsize=10)

    ax.set_xlabel(x_label, fontsize=12, fontweight="bold")
    ax.set_ylabel("Macro AUC (OvR)", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.tick_params(axis="both", labelsize=10)
    ax.set_xlim(min(x) - 0.05 * max(1.0, max(x) - min(x)), max(x) + 0.05 * max(1.0, max(x) - min(x)))

    plt.tight_layout()
    fig.savefig(output_prefix + ".png", bbox_inches="tight")
    fig.savefig(output_prefix + ".pdf", bbox_inches="tight")
    plt.close(fig)
