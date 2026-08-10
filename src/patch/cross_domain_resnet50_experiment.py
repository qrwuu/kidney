#!/usr/bin/env python3
"""
ResNet50 跨域对比实验：与检索方法使用完全相同的 20%/80% 划分。

方法：原始图像 + 预训练 ResNet50 微调
数据：
  - A 染色图像: data/patch_images_a/{1,2,3,4}/  (PNG 224×224)
  - B 染色图像: data/patch_images_b/{1,2,3,4}/  (同名 PNG)
  - 划分记录: split_records.json（.npz 文件名，转换为 .png 使用）
"""
import os
import re
import json
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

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
A_IMG_DIR = "data/patch_images_a"
B_IMG_DIR = "data/patch_images_b"
SPLIT_FILE = "data/cross_domain_split_records.json"
OUTPUT_DIR = "results/cross_domain_resnet50/"

NUM_CLASSES = 4
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STRUCTURE_NAMES = {1: "Arteriole", 2: "Glomerulus", 3: "PTC", 4: "Renal_Tubule"}
CLASS_NAMES = list(STRUCTURE_NAMES.values())

# 数据增强（与原始 train_resnet50.py 一致）
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ================================
# 自定义 Dataset
# ================================

class PatchDataset(Dataset):
    """根据 (image_path, label) 列表加载图像"""
    def __init__(self, samples, transform=None):
        """
        samples: list of (image_path, label_0based)
        """
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


# ================================
# 文件名映射与数据划分
# ================================

def npz_to_png_path(npz_filename, img_dir):
    """将 .npz 文件名映射为图像完整路径: A_norm/{label}/{stem}.png"""
    stem = npz_filename.replace('.npz', '')
    match = re.search(r'_(\d)_', stem)
    if not match:
        return None
    label = match.group(1)
    png_path = os.path.join(img_dir, label, stem + '.png')
    return png_path if os.path.exists(png_path) else None


def build_all_samples(img_dir):
    """
    扫描图像目录，返回 {png_filename: (full_path, label_0based)}。
    支持两种结构：
      - 子目录：img_dir/{1,2,3,4}/*.png  （A_norm 结构）
      - 平铺：   img_dir/*.png，文件名含 _{label}_ （Macenko_1743_patch 结构）
    """
    samples = {}

    # 尝试子目录结构
    for label_str in ['1', '2', '3', '4']:
        class_dir = os.path.join(img_dir, label_str)
        if not os.path.isdir(class_dir):
            continue
        label_0based = int(label_str) - 1
        for fn in os.listdir(class_dir):
            if fn.endswith('.png'):
                samples[fn] = (os.path.join(class_dir, fn), label_0based)

    # 若子目录结构未找到任何文件，尝试平铺结构（从文件名解析 label）
    if not samples:
        for fn in os.listdir(img_dir):
            if not fn.endswith('.png'):
                continue
            m = re.search(r'_(\d)_', fn)
            if not m:
                continue
            label_val = int(m.group(1))
            if label_val not in [1, 2, 3, 4]:
                continue
            samples[fn] = (os.path.join(img_dir, fn), label_val - 1)

    return samples


def split_samples(all_samples, query_filenames):
    """根据 .npz 文件名列表划分训练集和测试集"""
    query_png_set = set(fn.replace('.npz', '.png') for fn in query_filenames)
    train_list, test_list = [], []

    for png_fn, (path, label) in all_samples.items():
        if png_fn in query_png_set:
            test_list.append((path, label))
        else:
            train_list.append((path, label))

    return train_list, test_list


def get_b_test_samples(b_all_samples, query_filenames):
    """获取 B 染色中对应的测试集"""
    test_list = []
    missing = 0
    for npz_fn in query_filenames:
        png_fn = npz_fn.replace('.npz', '.png')
        if png_fn in b_all_samples:
            test_list.append(b_all_samples[png_fn])
        else:
            missing += 1
    if missing > 0:
        print(f"  ⚠ {missing} 个样本在 B 图像中无对应文件")
    return test_list, missing


# ================================
# 训练与评估
# ================================

def train_resnet50(train_samples, seed=42):
    """训练 ResNet50，以训练集 BA 选最佳 epoch"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    train_dataset = PatchDataset(train_samples, transform=train_transforms)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=4, pin_memory=True)

    labels = [s[1] for s in train_samples]
    class_counts = np.bincount(labels, minlength=NUM_CLASSES)
    class_weights = len(labels) / (NUM_CLASSES * (class_counts + 1e-8))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_ba = 0.0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        for inputs, labels_batch in train_loader:
            inputs, labels_batch = inputs.to(DEVICE), labels_batch.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels_batch)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels_batch in train_loader:
                inputs = inputs.to(DEVICE)
                _, preds = torch.max(model(inputs), 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels_batch.numpy())
        ba = balanced_accuracy_score(all_labels, all_preds)

        if ba > best_ba:
            best_ba = ba
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    Epoch [{epoch+1:3d}/{EPOCHS}] Train BA={ba:.4f} (Best={best_ba:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    return model, best_ba


def predict_resnet50(model, test_samples):
    """推理，返回 0-based 预测标签"""
    test_dataset = PatchDataset(test_samples, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=4, pin_memory=True)

    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for inputs, labels_batch in test_loader:
            inputs = inputs.to(DEVICE)
            _, preds = torch.max(model(inputs), 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels_batch.numpy())

    return np.array(all_labels), np.array(all_preds)


# ================================
# 指标计算
# ================================

def compute_metrics(true_labels_0based, pred_labels_0based):
    true_labels = true_labels_0based + 1
    pred_labels = pred_labels_0based + 1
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
    ax.set_title('ResNet50: Same Domain vs Cross Domain Macro Metrics (10-fold Mean)', fontsize=14)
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

    plt.suptitle('ResNet50: Aggregated Confusion Matrices (10 experiments combined)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig6_confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ================================
# 主实验流程
# ================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print(f"ResNet50 跨域对比实验 (设备: {DEVICE})")
    print("=" * 60)

    with open(SPLIT_FILE, 'r') as f:
        split_records = json.load(f)
    print(f"从 {SPLIT_FILE} 读取 {len(split_records)} 次划分记录")

    print("\n扫描 A 染色图像目录...")
    a_samples = build_all_samples(A_IMG_DIR)
    print(f"  A 图像总量: {len(a_samples)}")

    print("扫描 B 染色图像目录...")
    b_samples = build_all_samples(B_IMG_DIR)
    print(f"  B 图像总量: {len(b_samples)}")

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

        # Step 1: 划分
        train_list, test_a_list = split_samples(a_samples, query_filenames)
        test_b_list, n_missing = get_b_test_samples(b_samples, query_filenames)
        print(f"  训练集: {len(train_list)} | A 测试集: {len(test_a_list)} | B 测试集: {len(test_b_list)}")

        # Step 2: 训练 ResNet50
        print(f"  [Step 2] 训练 ResNet50 ({EPOCHS} epochs)...")
        model, train_ba = train_resnet50(train_list, seed=seed)
        print(f"    训练集最佳 BA={train_ba:.4f}")

        # Step 3: 同域测试
        y_true_a, y_pred_a = predict_resnet50(model, test_a_list)
        metrics_same = compute_metrics(y_true_a, y_pred_a)

        cm_accum['same'] += confusion_matrix(y_true_a, y_pred_a, labels=[0, 1, 2, 3])

        # Step 4: 跨域测试
        y_true_b, y_pred_b = predict_resnet50(model, test_b_list)
        metrics_cross = compute_metrics(y_true_b, y_pred_b)

        cm_accum['cross'] += confusion_matrix(y_true_b, y_pred_b, labels=[0, 1, 2, 3])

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
            'train_ba': train_ba,
            'same_domain': metrics_same,
            'cross_domain': metrics_cross,
            'n_train': len(train_list),
            'n_test_a': len(test_a_list),
            'n_test_b': len(test_b_list),
            'n_missing_b': n_missing,
        })

        del model
        torch.cuda.empty_cache()

    # ================================
    # 汇总
    # ================================
    print(f"\n{'=' * 60}")
    print(f"10 次实验汇总（宏观指标）")
    print(f"{'=' * 60}")

    summary_rows = []
    for r in all_results:
        row = {
            'Exp': r['experiment_id'],
            'Train_BA': r['train_ba'],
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

    core_cols = ['Exp', 'Train_BA',
                 'Same_BA', 'Same_MacroP', 'Same_MacroR', 'Same_MacroF1', 'Same_MinR',
                 'Cross_BA', 'Cross_MacroP', 'Cross_MacroR', 'Cross_MacroF1', 'Cross_MinR']
    print(df_full[core_cols].to_string(index=False, float_format='%.4f'))

    df_full.to_csv(os.path.join(OUTPUT_DIR, 'cross_domain_resnet50_summary.csv'), index=False)

    with open(os.path.join(OUTPUT_DIR, 'detailed_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # ================================
    # 可视化
    # ================================
    print("\n生成可视化图表...")
    plot_macro_metrics_comparison(all_results, OUTPUT_DIR)
    plot_confusion_matrices(cm_accum, OUTPUT_DIR)

    print(f"\n所有结果已保存至: {OUTPUT_DIR}")
    print(f"  - cross_domain_resnet50_summary.csv  : 完整宏观指标汇总")
    print(f"  - detailed_results.json              : 详细指标")
    print(f"  - fig1_macro_metrics_comparison.png   : 宏观指标对比柱状图")
    print(f"  - fig6_confusion_matrices.png        : 累积混淆矩阵")


if __name__ == "__main__":
    main()
