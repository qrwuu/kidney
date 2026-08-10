#!/usr/bin/env python3
"""
消融实验 4：结构级 pooling 策略比较

复用 ablation1_threshold_pipeline.py 的完整流程，仅替换
WSI 级结构聚合策略。支持的 pooling 模式：

- mean
- std
- max
- min
- mean_max
- mean_std
- mean_std_max
- mean_std_max_min

默认模式：
- mean_std（与当前主方法一致）

推荐用于论文中的对比：
- mean
- std
- max
- mean_max
- mean_std
"""

from __future__ import annotations

import argparse
import builtins
import importlib.util
from pathlib import Path

import numpy as np


BASE_SCRIPT = Path(__file__).with_name("ablation1_threshold_pipeline.py")

POOLING_MODES = {
    "mean": ("mean",),
    "std": ("std",),
    "max": ("max",),
    "min": ("min",),
    "mean_max": ("mean", "max"),
    "mean_std": ("mean", "std"),
    "mean_std_max": ("mean", "std", "max"),
    "mean_std_max_min": ("mean", "std", "max", "min"),
}


def load_base_module():
    spec = importlib.util.spec_from_file_location("ablation1_threshold_pipeline", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载基础脚本: {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_base_main_with_relabel(module, title_text: str, mode_text: str):
    original_print = builtins.print

    def patched_print(*args, **kwargs):
        if len(args) == 1 and isinstance(args[0], str):
            text = args[0]
            if text == "消融实验 1：去掉 patch 阶段相似度阈值过滤":
                args = (title_text,)
            elif text in {
                "当前模式: Baseline (with similarity threshold filtering)",
                "当前模式: Ablation 1 (w/o similarity threshold filtering)",
            }:
                args = (mode_text,)
        return original_print(*args, **kwargs)

    builtins.print = patched_print
    try:
        module.main()
    finally:
        builtins.print = original_print


def compute_stat(vals, stat_name: str):
    arr = np.asarray(vals, dtype=np.float32)
    if arr.size == 0:
        return np.nan
    if stat_name == "mean":
        return float(np.mean(arr))
    if stat_name == "std":
        return float(np.std(arr))
    if stat_name == "max":
        return float(np.max(arr))
    if stat_name == "min":
        return float(np.min(arr))
    raise ValueError(f"不支持的统计量: {stat_name}")


def build_aggregate_fn(module, pooling_mode: str):
    stat_names = POOLING_MODES[pooling_mode]

    def aggregate_to_wsi_features(results):
        structure_ratios = {
            s: {c: [] for c in module.CLASS_NAMES}
            for s in [1, 2, 3, 4]
        }
        for r in results:
            for c in module.CLASS_NAMES:
                structure_ratios[r["structure_pred"]][c].append(r["class_ratios"][c])

        features, feature_names = [], []
        for s in [1, 2, 3, 4]:
            s_name = module.STRUCTURE_NAMES_WSI[s]
            for c in module.CLASS_NAMES:
                vals = structure_ratios[s][c]
                for stat_name in stat_names:
                    features.append(compute_stat(vals, stat_name))
                    feature_names.append(f"{s_name}_{c}_{stat_name}")

        return np.array(features, dtype=np.float32), feature_names

    return aggregate_to_wsi_features


def main():
    # 先只解析 pooling mode，便于动态设置默认输出目录。
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--pooling-mode",
        choices=sorted(POOLING_MODES.keys()),
        default="mean_std",
    )
    pre_args, _ = pre_parser.parse_known_args()

    module = load_base_module()
    module.AGGREGATE_FN = build_aggregate_fn(module, pre_args.pooling_mode)
    module.DEFAULT_OUTPUT_DIR = (
        f"results/ablation4_pooling_{pre_args.pooling_mode}"
    )

    original_build_argparser = module.build_argparser

    def build_argparser():
        parser = original_build_argparser()
        parser.description = "消融实验4：结构级 pooling 策略比较"
        parser.add_argument(
            "--pooling-mode",
            choices=sorted(POOLING_MODES.keys()),
            default="mean_std",
            help="结构级聚合统计方式",
        )
        parser.set_defaults(output_dir=module.DEFAULT_OUTPUT_DIR)
        return parser

    module.build_argparser = build_argparser
    run_base_main_with_relabel(
        module,
        title_text="消融实验 4：结构级 pooling 策略比较",
        mode_text=f"当前模式: Ablation 4 (pooling={pre_args.pooling_mode})",
    )


if __name__ == "__main__":
    main()
