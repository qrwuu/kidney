#!/usr/bin/env python3
"""
MLP 跨域对比实验：与检索方法使用完全相同的 20%/80% 划分。

思路：
  1. 从 split_records.json 读取检索实验中每次抽取的 20% 文件列表
  2. 重复 10 次实验，每次：
     a) 根据文件列表将 A 数据分为 80% 训练集和 20% 测试集
     b) 用 80% A 训练 MLP（自动类别权重 + 余弦退火 + Balanced Acc 选最优 epoch）
     c) 用训好的 MLP 在 20% A 上推理 → 同域指标
     d) 找到 20% 在 B 染色中的对应文件（同名），用 MLP 推理 → 跨域指标
  3. 汇总 10 次结果，输出 Mean/Std，生成 fig1 柱状图 + fig6 混淆矩阵
"""
import os
import re
import json
import numpy as np
from glob import glob
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

# ================================
# 配置参数
# ================================
A_DIR = "data/patch_features_a"
B_DIR = "data/patch_features_b"
SPLIT_FILE = "data/cross_domain_split_records.json"
OUTPUT_DIR = "results/cross_domain_mlp/"

INPUT_DIM = 1536
NUM_CLASSES = 4
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STRUCTURE_NAMES = {1: "Arteriole", 2: "Glomerulus", 3: "PTC", 4: "Renal_Tubule"}
CLASS_NAMES = list(STRUCTURE_NAMES.values())

# ================================
# 数据加载
# ================================

def parse_filename(filename):
    basename = os.path.basename(filename)
    name = basename.replace('.npz', '')
    match = re.match(r'^(.+?)_(\d)_(\d+\.\d+)$', name)
    if match:
        return match.group(1), int(match.group(2)), float(match.group(3))
    raise ValueError(f"无法解析: {filename}")


def load_all_data(directory, desc="加载数据"):
    """加载目录下所有 .npz，返回 {filename: (embedding_norm, label_0based)} 的字典"""
    print(f"正在从 {directory} {desc}...")
    files = glob(os.path.join(directory, "*.npz"))
    data_dict = {}
    for f in tqdm(files, desc=desc):
        try:
            _, label, _ = parse_filename(f)
            if label not in [1, 2, 3, 4]:
                continue
            arr = np.load(f)['arr_0'].astype(np.float32)
            norm = np.linalg.norm(arr)
            arr_norm = arr / (norm + 1e-8)
            data_dict[os.path.basename(f)] = (arr_norm, label - 1)
        except:
            continue
    print(f"  {desc}完成: 共 {len(data_dict)} 个样本")
    return data_dict


def split_data(data_dict, query_filenames):
    """根据文件名列表划分训练集和测试集"""
    query_set = set(query_filenames)
    train_emb, train_lab = [], []
    test_emb, test_lab = [], []

    for fn, (emb, lab) in data_dict.items():
        if fn in query_set:
            test_emb.append(emb)
            test_lab.append(lab)
        else:
            train_emb.append(emb)
            train_lab.append(lab)

    return (np.array(train_emb, dtype=np.float32), np.array(train_lab, dtype=np.int64),
            np.array(test_emb, dtype=np.float32), np.array(test_lab, dtype=np.int64))


def get_b_test_data(b_data_dict, query_filenames):
    """根据文件名列表从 B 数据中提取对应测试集"""
    emb_list, lab_list = [], []
    missing = 0
    for fn in query_filenames:
        if fn in b_data_dict:
            emb, lab = b_data_dict[fn]
            emb_list.append(emb)
            lab_list.append(lab)
        else:
            missing += 1
    if missing > 0:
        print(f"  ⚠ {missing} 个样本在 B 染色中无对应文件")
    return np.array(emb_list, dtype=np.float32), np.array(lab_list, dtype=np.int64), missing


# ================================
# MLP 模型（与原始 UNI_MLP_train.py 一致）
# ================================

class UNI_MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(UNI_MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# ================================
# 训练 + 评估
# ================================

def train_mlp(X_train, y_train, seed=42):
    """训练 MLP，返回 Balanced Acc 最佳 epoch 的模型"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    train_dataset = TensorDataset(
        torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    class_counts = np.bincount(y_train, minlength=NUM_CLASSES)
    class_weights = len(y_train) / (NUM_CLASSES * (class_counts + 1e-8))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    model = UNI_MLP(INPUT_DIM, NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_ba = 0.0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            all_preds = []
            for inputs, labels in train_loader:
                inputs = inputs.to(DEVICE)
                _, preds = torch.max(model(inputs), 1)
                all_preds.extend(preds.cpu().numpy())
            ba = balanced_accuracy_score(y_train, all_preds)

        if ba > best_ba:
            best_ba = ba
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_ba


def predict_mlp(model, X_test):
    """用训好的 MLP 做预测，返回标签（1-4）"""
    model.eval()
    test_tensor = torch.tensor(X_test).to(DEVICE)
    with torch.no_grad():
        outputs = model(test_tensor)
        _, preds = torch.max(outputs, 1)
    return preds.cpu().numpy() + 1  # 0-3 → 1-4


def compute_metrics(true_labels_0based, pred_labels_1based):
    """计算宏观指标，输入 true_labels 为 0-based，pred 为 1-based"""
    true_labels = true_labels_0based + 1
    pred_labels = pred_labels_1based
    n_total = len(true_labels)

    cm = confusion_matrix(true_labels, pred_labels, labels=[1, 2, 3, 4])
    per_recall = {}
    per_precision = {}
    for i, name in enumerate(CLASS_NAMES):
        row_sum = cm[i, :].sum()
        col_sum = cm[:, i].sum()
        per_recall[name] = float(cm[i, i] / row_sum) if row_sum > 0 else 0.0
        per_precision[name] = float(cm[i, i] / col_sum) if col_sum > 0 else 0.0

    return {
        'balanced_acc': float(balanced_accuracy_score(true_labels, pred_labels)),
        'macro_precision': float(precision_score(true_labels, pred_labels, labels=[1,2,3,4], average='macro', zero_division=0)),
        'macro_recall': float(recall_score(true_labels, pred_labels, labels=[1,2,3,4], average='macro', zero_division=0)),
        'macro_f1': float(f1_score(true_labels, pred_labels, labels=[1,2,3,4], average='macro', zero_division=0)),
        'overall_acc': float(accuracy_score(true_labels, pred_labels)),
        'min_recall': float(min(per_recall.values())),
        'per_class_recall': per_recall,
        'per_class_precision': per_precision,
        'valid_count': n_total,
        'total_count': n_total,
        'valid_rate': 1.0,
    }


# ================================
# 可视化
# ================================

def plot_macro_metrics_comparison(all_results, output_dir):
    metric_keys = ['balanced_acc', 'macro_precision', 'macro_recall', 'macro_f1', 'min_recall']
    metric_labels = ['Balanced\nAcc', 'Macro\nPrecision', 'Macro\nRecall', 'Macro\nF1', 'Min\nRecall']

    same_means = [np.mean([r['same_domain'][k] for r in all_results]) for k in metric_keys]
    cross_means = [np.mean([r['cross_domain'][k] for r in all_results]) for k in metric_keys]

    x = np.arange(len(metric_keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, same_means, width,
                   label='Same Domain (A→A)', color='#4C72B0', alpha=0.85)
    bars2 = ax.bar(x + width/2, cross_means, width,
                   label='Cross Domain (B→A)', color='#DD8452', alpha=0.85)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f'{h:.3f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('MLP: Same Domain vs Cross Domain Macro Metrics (10-fold Mean)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig1_macro_metrics_comparison.png'), dpi=150)
    plt.close()


def plot_confusion_matrices(all_cm_data, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, domain, title in zip(axes, ['same', 'cross'],
                                  ['Same Domain (A→A)', 'Cross Domain (B→A)']):
        cm_sum = all_cm_data[domain]
        row_sums = cm_sum.sum(axis=1)[:, np.newaxis]
        cm_norm = np.divide(cm_sum.astype('float'), row_sums,
                            out=np.zeros_like(cm_sum, dtype=float), where=row_sums != 0)

        sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues', ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    annot_kws={'size': 12})
        for i in range(4):
            for j in range(4):
                ax.text(j + 0.5, i + 0.75, f'({cm_sum[i,j]})',
                        ha='center', va='center', color='gray', fontsize=9)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel('Predicted', fontsize=11)
        ax.set_ylabel('True', fontsize=11)

    plt.suptitle('MLP: Aggregated Confusion Matrices (10 experiments combined)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig6_confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ================================
# 主实验流程
# ================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print(f"MLP 跨域对比实验 (设备: {DEVICE})")
    print("=" * 60)

    with open(SPLIT_FILE, 'r') as f:
        split_records = json.load(f)
    print(f"从 {SPLIT_FILE} 读取 {len(split_records)} 次划分记录")

    print("\n加载 A 染色全部数据...")
    a_data = load_all_data(A_DIR, "A染色数据")
    print("加载 B 染色全部数据...")
    b_data = load_all_data(B_DIR, "B染色数据")

    all_results = []
    cm_accum = {'same': np.zeros((4, 4), dtype=np.int64),
                'cross': np.zeros((4, 4), dtype=np.int64)}

    for record in split_records:
        exp_id = record['experiment_id']
        seed = record['seed']
        # 兼容新版 key(test_filenames) 与旧版 key(query_filenames)
        query_filenames = record.get('test_filenames', record.get('query_filenames', []))

        print(f"\n{'=' * 60}")
        print(f"实验 {exp_id}/{len(split_records)}")
        print(f"{'=' * 60}")

        # Step 1: 按文件名划分 80% 训练 / 20% 测试
        X_train, y_train, X_test_a, y_test_a = split_data(a_data, query_filenames)
        print(f"  训练集: {len(y_train)} | A 测试集: {len(y_test_a)}")

        # Step 2: 训练 MLP
        print(f"  [Step 2] 训练 MLP ({EPOCHS} epochs)...")
        model, train_ba = train_mlp(X_train, y_train, seed=seed)
        print(f"    训练集最佳 BA={train_ba:.4f}")

        # Step 3: 同域测试 A→A
        pred_same = predict_mlp(model, X_test_a)
        metrics_same = compute_metrics(y_test_a, pred_same)

        cm_accum['same'] += confusion_matrix(
            y_test_a + 1, pred_same, labels=[1, 2, 3, 4])

        # Step 4: 跨域测试 B→A
        X_test_b, y_test_b, n_missing = get_b_test_data(b_data, query_filenames)
        pred_cross = predict_mlp(model, X_test_b)
        metrics_cross = compute_metrics(y_test_b, pred_cross)

        cm_accum['cross'] += confusion_matrix(
            y_test_b + 1, pred_cross, labels=[1, 2, 3, 4])

        print(f"\n  --- 实验 {exp_id} 结果 ---")
        print(f"  [同域 A→A]  BA={metrics_same['balanced_acc']:.4f}  "
              f"MacroP={metrics_same['macro_precision']:.4f}  "
              f"MacroR={metrics_same['macro_recall']:.4f}  "
              f"MacroF1={metrics_same['macro_f1']:.4f}  "
              f"MinR={metrics_same['min_recall']:.4f}")
        print(f"  [跨域 B→A]  BA={metrics_cross['balanced_acc']:.4f}  "
              f"MacroP={metrics_cross['macro_precision']:.4f}  "
              f"MacroR={metrics_cross['macro_recall']:.4f}  "
              f"MacroF1={metrics_cross['macro_f1']:.4f}  "
              f"MinR={metrics_cross['min_recall']:.4f}")

        all_results.append({
            'experiment_id': exp_id,
            'same_domain': metrics_same,
            'cross_domain': metrics_cross,
            'n_query': len(query_filenames),
            'n_missing_b': n_missing,
            'train_ba': train_ba,
        })

    # ================================
    # 汇总表格
    # ================================
    print(f"\n{'=' * 60}")
    print(f"10 次实验汇总（宏观指标）")
    print(f"{'=' * 60}")

    summary_rows = []
    for r in all_results:
        row = {
            'Exp': r['experiment_id'],
            'Same_BA': r['same_domain']['balanced_acc'],
            'Same_MacroP': r['same_domain']['macro_precision'],
            'Same_MacroR': r['same_domain']['macro_recall'],
            'Same_MacroF1': r['same_domain']['macro_f1'],
            'Same_MinR': r['same_domain']['min_recall'],
            'Cross_BA': r['cross_domain']['balanced_acc'],
            'Cross_MacroP': r['cross_domain']['macro_precision'],
            'Cross_MacroR': r['cross_domain']['macro_recall'],
            'Cross_MacroF1': r['cross_domain']['macro_f1'],
            'Cross_MinR': r['cross_domain']['min_recall'],
        }
        for name in CLASS_NAMES:
            row[f'Same_R_{name}'] = r['same_domain']['per_class_recall'][name]
            row[f'Cross_R_{name}'] = r['cross_domain']['per_class_recall'][name]
            row[f'Same_P_{name}'] = r['same_domain']['per_class_precision'][name]
            row[f'Cross_P_{name}'] = r['cross_domain']['per_class_precision'][name]
        summary_rows.append(row)

    df = pd.DataFrame(summary_rows)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    mean_vals = df[numeric_cols].mean().to_dict()
    std_vals = df[numeric_cols].std().to_dict()
    mean_vals['Exp'] = 'Mean'
    std_vals['Exp'] = 'Std'

    df_full = pd.concat([df, pd.DataFrame([mean_vals, std_vals])], ignore_index=True)

    core_cols = ['Exp', 'Same_BA', 'Same_MacroP', 'Same_MacroR', 'Same_MacroF1', 'Same_MinR',
                 'Cross_BA', 'Cross_MacroP', 'Cross_MacroR', 'Cross_MacroF1', 'Cross_MinR']
    print(df_full[core_cols].to_string(index=False, float_format='%.4f'))

    df_full.to_csv(os.path.join(OUTPUT_DIR, 'cross_domain_mlp_summary.csv'), index=False)

    with open(os.path.join(OUTPUT_DIR, 'detailed_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # ================================
    # 可视化
    # ================================
    print("\n生成可视化图表...")
    plot_macro_metrics_comparison(all_results, OUTPUT_DIR)
    plot_confusion_matrices(cm_accum, OUTPUT_DIR)

    print(f"\n所有结果已保存至: {OUTPUT_DIR}")
    print(f"  - cross_domain_mlp_summary.csv     : 完整宏观指标汇总")
    print(f"  - detailed_results.json            : 详细指标")
    print(f"  - fig1_macro_metrics_comparison.png : 宏观指标对比柱状图")
    print(f"  - fig6_confusion_matrices.png      : 累积混淆矩阵")


if __name__ == "__main__":
    main()
