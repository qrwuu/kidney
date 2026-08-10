#!/usr/bin/env python3
"""
消融实验 3：去掉 patient-level dedup voting

实现方式：
- 复用 ablation1_threshold_pipeline.py 的整条流程
- 保留 patch 结构预测、相似度阈值过滤、Top-K、固定 fold 评估逻辑
- 仅在 WSI 40 维特征构造阶段，将 disease retrieval 从
    Patient-Voting（同一病人只保留一个邻居）
  改为
    Patch-Voting（Top-K 所有 patch 直接投票）

对应论文中的：
    w/o patient-level dedup voting
"""

from __future__ import annotations

import builtins
import importlib.util
from pathlib import Path

import numpy as np


BASE_SCRIPT = Path(__file__).with_name("ablation1_threshold_pipeline.py")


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


def main():
    module = load_base_module()

    # The common fold-safe evaluator reads this flag while preserving all other settings.
    module.PATIENT_DEDUP = False

    # 给 ablation3 单独的默认输出目录，避免覆盖其他实验。
    module.DEFAULT_OUTPUT_DIR = (
        "results/ablation3_no_patient_dedup"
    )

    original_build_argparser = module.build_argparser

    def build_argparser():
        parser = original_build_argparser()
        parser.description = "消融实验3：去掉 patient-level dedup voting"
        parser.set_defaults(
            output_dir=module.DEFAULT_OUTPUT_DIR,
        )
        return parser

    module.build_argparser = build_argparser
    run_base_main_with_relabel(
        module,
        title_text="消融实验 3：去掉 patient-level dedup voting",
        mode_text="当前模式: Ablation 3 (w/o patient-level dedup voting)",
    )


if __name__ == "__main__":
    main()
