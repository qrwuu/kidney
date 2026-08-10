#!/usr/bin/env python3
"""
消融实验 5：去掉 teacher-confidence weighting

实现方式：
- 复用 ablation1_threshold_pipeline.py 的整条流程
- 保留相似度阈值过滤、Top-K、class-prior weighting、WSI 聚合与固定 fold 评估逻辑
- 仅在结构投票阶段去掉 teacher confidence 权重

等价于：
    w/o teacher-confidence weighting
即结构映射时仅使用 similarity × class-prior weighting 进行投票。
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

    def weighted_majority_vote_no_teacher_confidence(
        similarities,
        neighbor_labels,
        neighbor_probs,
    ):
        scores = np.zeros(4, dtype=np.float32)
        for i in range(len(similarities)):
            w_sim = max(float(similarities[i]), 0.0)
            label = int(neighbor_labels[i])
            if 1 <= label <= 4:
                scores[label - 1] += w_sim * module.CLASS_WEIGHTS[label]

        total_score = float(scores.sum())
        if total_score > 0:
            structure_prob = scores / total_score
            structure_pred = int(np.argmax(scores) + 1)
        else:
            structure_pred = int(neighbor_labels[0])
            structure_prob = np.zeros(4, dtype=np.float32)
            structure_prob[structure_pred - 1] = 1.0
        return structure_pred, structure_prob

    module.weighted_majority_vote = weighted_majority_vote_no_teacher_confidence
    module.DEFAULT_PREDICTION_DIR = (
        "results/ablation5_structure_predictions"
    )
    module.DEFAULT_OUTPUT_DIR = (
        "results/ablation5_no_teacher_confidence"
    )

    original_build_argparser = module.build_argparser

    def build_argparser():
        parser = original_build_argparser()
        parser.description = "消融实验7：去掉 teacher-confidence weighting"
        parser.set_defaults(
            prediction_dir=module.DEFAULT_PREDICTION_DIR,
            output_dir=module.DEFAULT_OUTPUT_DIR,
        )
        return parser

    module.build_argparser = build_argparser
    run_base_main_with_relabel(
        module,
        title_text="消融实验 5：去掉 teacher-confidence weighting",
        mode_text="当前模式: Ablation 5 (w/o teacher-confidence weighting)",
    )


if __name__ == "__main__":
    main()
