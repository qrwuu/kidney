#!/usr/bin/env python3
"""
消融实验 2：去掉结构映射阶段的类别先验权重

实现方式：
- 复用 ablation1_threshold_pipeline.py 的整条流程
- 保留相似度阈值过滤、Top-K、WSI 聚合与固定 fold 评估逻辑
- 仅将结构投票中的类别权重统一设为 1.0

等价于：
    w/o class-prior weighting
即结构映射时仅使用 similarity × expert confidence 进行投票。
"""

from __future__ import annotations

import builtins
import importlib.util
from pathlib import Path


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

    # 仅去掉类别先验权重，其余流程全部复用 baseline / ablation1 脚本。
    module.CLASS_WEIGHTS = {
        1: 1.0,
        2: 1.0,
        3: 1.0,
        4: 1.0,
    }

    # 给 ablation2 单独的默认输出目录，避免覆盖其他实验。
    module.DEFAULT_PREDICTION_DIR = "results/ablation2_structure_predictions"
    module.DEFAULT_OUTPUT_DIR = (
        "results/ablation2_no_prior"
    )

    original_build_argparser = module.build_argparser

    def build_argparser():
        parser = original_build_argparser()
        parser.description = "消融实验2：去掉结构映射阶段的类别先验权重"
        parser.set_defaults(
            prediction_dir=module.DEFAULT_PREDICTION_DIR,
            output_dir=module.DEFAULT_OUTPUT_DIR,
        )
        return parser

    module.build_argparser = build_argparser
    run_base_main_with_relabel(
        module,
        title_text="消融实验 2：去掉结构映射阶段的类别先验权重",
        mode_text="当前模式: Ablation 2 (w/o class-prior weighting)",
    )


if __name__ == "__main__":
    main()
