#!/usr/bin/env python3
"""
Top-K sensitivity（五分类）

默认比较：
- K = 5 / 10 / 20 / 30

说明：
- 相似度阈值默认固定为 0.6
- 每个 K 单独保存 prediction/output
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

def build_argparser():
    parser = argparse.ArgumentParser(description="五分类 Top-K sensitivity 实验")
    parser.add_argument("--teacher-dir", type=str, required=True, default=DEFAULT_TEACHER_DIR)
    parser.add_argument("--query-base-dir", type=str, required=True, default=DEFAULT_QUERY_BASE_DIR)
    parser.add_argument("--label-csv", type=str, required=True, default=DEFAULT_LABEL_CSV)
    parser.add_argument("--fold-splits-json", type=str, required=True, default=DEFAULT_FOLD_SPLITS_JSON)
    parser.add_argument("--prediction-root-dir", type=str, default=str(DEFAULT_PREDICTION_ROOT))
    parser.add_argument("--output-root-dir", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--topk-values", type=int, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--similarity-threshold", type=float, default=0.6)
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
    print("Top-K sensitivity（五分类）")
    print("=" * 72)
    print(f"Top-K 列表: {args.topk_values}")
    print(f"Similarity threshold: {args.similarity_threshold:.2f}")
    print(f"Prediction root: {args.prediction_root_dir}")
    print(f"Output root: {args.output_root_dir}")

    for top_k in args.topk_values:
        setting_slug = f"topk_{int(top_k):02d}"
        config = ExperimentConfig(
            experiment_name="Top-K sensitivity",
            setting_label=f"Top-K={int(top_k)}",
            top_k=int(top_k),
            similarity_threshold=float(args.similarity_threshold),
            prediction_dir=os.path.join(args.prediction_root_dir, f"{setting_slug}_pred"),
            output_dir=os.path.join(args.output_root_dir, f"{setting_slug}_output"),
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

    summary_df = pd.DataFrame(summary_rows).sort_values("top_k").reset_index(drop=True)
    fold_df = pd.DataFrame(fold_rows).sort_values(["top_k", "fold"]).reset_index(drop=True)

    save_summary_tables(
        summary_df=summary_df,
        fold_df=fold_df,
        output_dir=args.output_root_dir,
        prefix="topk_sensitivity",
    )

    plot_sensitivity_overview(
        summary_df=summary_df,
        x_col="top_k",
        x_label="Top-K",
        title="Top-K Sensitivity (5-Class)",
        output_prefix=os.path.join(args.output_root_dir, "figure_topk_sensitivity_overview"),
        baseline_x=20,
    )
    plot_auc_only(
        summary_df=summary_df,
        x_col="top_k",
        x_label="Top-K",
        title="Top-K Sensitivity: Macro AUC",
        output_prefix=os.path.join(args.output_root_dir, "figure_topk_sensitivity_auc"),
        baseline_x=20,
    )

    with open(os.path.join(args.output_root_dir, "topk_sensitivity_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "topk_values": args.topk_values,
                "similarity_threshold": args.similarity_threshold,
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
    print(f"  - {os.path.join(args.output_root_dir, 'topk_sensitivity_summary.csv')}")
    print(f"  - {os.path.join(args.output_root_dir, 'topk_sensitivity_fold_results.csv')}")
    print(f"  - {os.path.join(args.output_root_dir, 'topk_sensitivity_paper_table.csv')}")
    print(f"  - {os.path.join(args.output_root_dir, 'figure_topk_sensitivity_overview.png')}")
    print(f"  - {os.path.join(args.output_root_dir, 'figure_topk_sensitivity_auc.png')}")


if __name__ == "__main__":
    main()
