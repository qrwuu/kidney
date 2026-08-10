#!/usr/bin/env python3
"""
Threshold sensitivity（五分类）

默认比较：
- threshold = 0.5 / 0.6 / 0.7

说明：
- Top-K 默认固定为 20
- 每个 threshold 单独保存 prediction/output
- 最终自动汇总 CSV、paper table 和图
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from sensitivity_utils import (
    DEFAULT_SPLITS,
    ExperimentConfig,
    ensure_dir,
    plot_auc_only,
    plot_sensitivity_overview,
    run_single_experiment,
    save_summary_tables,
)


DEFAULT_OUTPUT_ROOT = Path("results") / "sensitivity" / ("threshold" if "threshold" in Path(__file__).name else "topk")
DEFAULT_PREDICTION_ROOT = Path("results") / "sensitivity_predictions"

DEFAULT_TEACHER_DIR = None
DEFAULT_QUERY_BASE_DIR = None
DEFAULT_LABEL_CSV = None
DEFAULT_FOLD_SPLITS_JSON = None

def threshold_slug(threshold: float):
    return f"thr_{int(round(float(threshold) * 100)):03d}"


def build_argparser():
    parser = argparse.ArgumentParser(description="五分类 Threshold sensitivity 实验")
    parser.add_argument("--teacher-dir", type=str, required=True, default=DEFAULT_TEACHER_DIR)
    parser.add_argument("--query-base-dir", type=str, required=True, default=DEFAULT_QUERY_BASE_DIR)
    parser.add_argument("--label-csv", type=str, required=True, default=DEFAULT_LABEL_CSV)
    parser.add_argument("--fold-splits-json", type=str, required=True, default=DEFAULT_FOLD_SPLITS_JSON)
    parser.add_argument("--prediction-root-dir", type=str, default=str(DEFAULT_PREDICTION_ROOT))
    parser.add_argument("--output-root-dir", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--threshold-values", type=float, nargs="+", default=[0.5, 0.6, 0.7])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--skip-step1", action="store_true", help="跳过 step1，复用已有 prediction-root-dir 下的结果")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--splits", type=str, nargs="+", default=DEFAULT_SPLITS)
    return parser


def main():
    args = build_argparser().parse_args()
    ensure_dir(args.output_root_dir)
    ensure_dir(args.prediction_root_dir)

    summary_rows = []
    fold_rows = []

    print("=" * 72)
    print("Threshold sensitivity（五分类）")
    print("=" * 72)
    print(f"Threshold 列表: {args.threshold_values}")
    print(f"Top-K: {args.top_k}")
    print(f"Prediction root: {args.prediction_root_dir}")
    print(f"Output root: {args.output_root_dir}")

    for threshold in args.threshold_values:
        slug = threshold_slug(threshold)
        config = ExperimentConfig(
            experiment_name="Threshold sensitivity",
            setting_label=f"Threshold={float(threshold):.2f}",
            top_k=int(args.top_k),
            similarity_threshold=float(threshold),
            prediction_dir=os.path.join(args.prediction_root_dir, f"{slug}_pred"),
            output_dir=os.path.join(args.output_root_dir, f"{slug}_output"),
        )

        summary_row, fold_result_rows = run_single_experiment(
            config=config,
            teacher_dir=args.teacher_dir,
            query_base_dir=args.query_base_dir,
            label_csv=args.label_csv,
            fold_splits_json=args.fold_splits_json,
            splits=list(args.splits),
            skip_step1=args.skip_step1,
            no_gpu=args.no_gpu,
        )
        summary_rows.append(summary_row)
        fold_rows.extend(fold_result_rows)

    summary_df = pd.DataFrame(summary_rows).sort_values("similarity_threshold").reset_index(drop=True)
    fold_df = pd.DataFrame(fold_rows).sort_values(["similarity_threshold", "fold"]).reset_index(drop=True)

    save_summary_tables(
        summary_df=summary_df,
        fold_df=fold_df,
        output_dir=args.output_root_dir,
        prefix="threshold_sensitivity",
    )

    plot_sensitivity_overview(
        summary_df=summary_df,
        x_col="similarity_threshold",
        x_label="Similarity Threshold",
        title="Threshold Sensitivity (5-Class)",
        output_prefix=os.path.join(args.output_root_dir, "figure_threshold_sensitivity_overview"),
        baseline_x=0.6,
    )
    plot_auc_only(
        summary_df=summary_df,
        x_col="similarity_threshold",
        x_label="Similarity Threshold",
        title="Threshold Sensitivity: Macro AUC",
        output_prefix=os.path.join(args.output_root_dir, "figure_threshold_sensitivity_auc"),
        baseline_x=0.6,
    )

    with open(os.path.join(args.output_root_dir, "threshold_sensitivity_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "threshold_values": args.threshold_values,
                "top_k": args.top_k,
                "teacher_dir": args.teacher_dir,
                "query_base_dir": args.query_base_dir,
                "label_csv": args.label_csv,
                "fold_splits_json": args.fold_splits_json,
                "prediction_root_dir": args.prediction_root_dir,
                "output_root_dir": args.output_root_dir,
                "skip_step1": args.skip_step1,
                "no_gpu": args.no_gpu,
                "splits": args.splits,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n汇总文件已保存:")
    print(f"  - {os.path.join(args.output_root_dir, 'threshold_sensitivity_summary.csv')}")
    print(f"  - {os.path.join(args.output_root_dir, 'threshold_sensitivity_fold_results.csv')}")
    print(f"  - {os.path.join(args.output_root_dir, 'threshold_sensitivity_paper_table.csv')}")
    print(f"  - {os.path.join(args.output_root_dir, 'figure_threshold_sensitivity_overview.png')}")
    print(f"  - {os.path.join(args.output_root_dir, 'figure_threshold_sensitivity_auc.png')}")


if __name__ == "__main__":
    main()
