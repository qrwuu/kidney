#!/usr/bin/env python3
"""
CLAM 跨域评估（A→B，5折）

用各折已训练好的 A 染色模型直接推理对应折的 B 染色 test patch，无需重新训练。

模型目录：results/clam/clam_mb_fold{n}.pth
test 病人：fold_splits.json 各折的 test_patients
test patch：data/cross_stain_uni_features（B染色）
"""

import os
import json
import numpy as np
import pandas as pd
from glob import glob
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
# 配置
# ============================================================
MODEL_DIR     = "results/clam"
TEST_FEAT_DIR = "data/cross_stain_uni_features"
LABEL_CSV     = "data/fiveclass.csv"
SPLITS_FILE   = "data/fold_splits.json"
OUTPUT_DIR    = "results/clam_cross_domain"

INPUT_DIM    = 1536
HIDDEN_DIM   = 512
ATTN_DIM     = 256
NUM_CLASSES  = 5
K_SAMPLE     = 8
DROPOUT      = 0.25
BATCH_SIZE   = 32

COARSE_CLASS_MAP = {
    'normal':            'Normal',
    'Normal':            'Normal',
    'ky_TCMR':           'Borderline TCMR',
    'Borderline TCMR':   'Borderline TCMR',
    'hdx_TCMR':          'Active TCMR',
    'Active TCMR':       'Active TCMR',
    'hdxmh_BMR':         'ABMR',
    'hdx_BMR':           'ABMR',
    'C4d_hdx_BMR':       'ABMR',
    'ABMR':              'ABMR',
    ' TCMR_BMR':         'Mixed Rejections',
    ' TCMR_cBMR':        'Mixed Rejections',
    'TCMR_BMR':          'Mixed Rejections',
    'TCMR_cBMR':         'Mixed Rejections',
    'Mixed Rejections':  'Mixed Rejections',
}

CLASS_NAMES  = ['Normal', 'Borderline TCMR', 'Active TCMR', 'ABMR', 'Mixed Rejections']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}


# ============================================================
# 标签
# ============================================================
def load_labels() -> dict:
    df = pd.read_csv(LABEL_CSV)
    df['id']    = df['id'].astype(str)
    df['class'] = df['class'].str.strip()
    df['class_mapped'] = df['class'].map(COARSE_CLASS_MAP)

    unmapped = df[df['class_mapped'].isna()]['class'].unique()
    for cls in unmapped:
        cls_s = str(cls)
        if 'TCMR' in cls_s and 'BMR' in cls_s:
            mapped = 'Mixed Rejections'
        elif 'TCMR' in cls_s:
            if 'ky' in cls_s or 'border' in cls_s.lower():
                mapped = 'Borderline TCMR'
            else:
                mapped = 'Active TCMR'
        elif 'BMR' in cls_s:
            mapped = 'ABMR'
        else:
            mapped = 'Normal'
        df.loc[df['class'] == cls, 'class_mapped'] = mapped

    return {
        row['id']: CLASS_TO_IDX[row['class_mapped']]
        for _, row in df.iterrows()
        if row['class_mapped'] in CLASS_TO_IDX
    }


# ============================================================
# WSI → patch 文件路径映射
# ============================================================
def build_wsi_to_patches(feat_dir: str) -> dict:
    print(f"扫描 patch 文件：{feat_dir}")
    wsi_to_patches = defaultdict(list)
    for sd in sorted(glob(os.path.join(feat_dir, "split_*"))):
        for fp in glob(os.path.join(sd, "*.npz")):
            patient_id = os.path.basename(fp).split('_')[0]
            wsi_to_patches[patient_id].append(fp)
    total = sum(len(v) for v in wsi_to_patches.values())
    print(f"  共 {len(wsi_to_patches)} 个 WSI，总 patch 数：{total}")
    return dict(wsi_to_patches)


# ============================================================
# Dataset
# ============================================================
class WSIDataset(Dataset):
    def __init__(self, wsi_ids, wsi_to_patches, patient_labels):
        self.samples = []
        skipped = 0
        for wsi_id in wsi_ids:
            if wsi_id not in wsi_to_patches or wsi_id not in patient_labels:
                skipped += 1
                continue
            patch_files = sorted(wsi_to_patches[wsi_id])   # 保持空间顺序
            self.samples.append((wsi_id, patch_files, patient_labels[wsi_id]))
        if skipped:
            print(f"  [警告] {skipped} 个 WSI 因缺少 patch 或标签被跳过")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wsi_id, patch_files, label = self.samples[idx]
        feats = [np.load(fp, allow_pickle=True)['arr_0'].astype(np.float32)
                 for fp in patch_files]
        return torch.from_numpy(np.stack(feats, axis=0)), torch.tensor(label, dtype=torch.long)


def mil_collate_fn(batch):
    return [item[0] for item in batch], torch.stack([item[1] for item in batch])


# ============================================================
# CLAM-MB 模型（结构与训练时完全一致）
# ============================================================
class AttnNetGated(nn.Module):
    def __init__(self, input_dim: int, attn_dim: int, dropout: float = 0.25):
        super().__init__()
        self.V    = nn.Linear(input_dim, attn_dim)
        self.U    = nn.Linear(input_dim, attn_dim)
        self.w    = nn.Linear(attn_dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor):
        return self.w(self.drop(torch.tanh(self.V(h))) *
                      self.drop(torch.sigmoid(self.U(h))))   # [N, 1]


class CLAM_MB(nn.Module):
    """CLAM Multi-Branch：每类独立 attention 分支（与训练代码结构完全一致）。"""
    def __init__(self, input_dim=1536, hidden_dim=512, attn_dim=256,
                 num_classes=5, k_sample=8, dropout=0.25):
        super().__init__()
        self.k_sample    = k_sample
        self.num_classes = num_classes

        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        self.attention_nets = nn.ModuleList([
            AttnNetGated(hidden_dim, attn_dim, dropout) for _ in range(num_classes)])

        self.classifiers = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(num_classes)])

        self.instance_classifiers = nn.ModuleList([
            nn.Linear(hidden_dim, 2) for _ in range(num_classes)])

    def forward_single(self, H: torch.Tensor, return_attn: bool = False):
        h = self.feature_extractor(H)
        logits_per_class, attn_per_class = [], []
        for c in range(self.num_classes):
            raw_A_c = self.attention_nets[c](h)
            A_c     = torch.softmax(raw_A_c, dim=0).squeeze(1)
            M_c     = torch.sum(A_c.unsqueeze(1) * h, dim=0)
            logits_per_class.append(self.classifiers[c](M_c).squeeze(0))
            if return_attn:
                attn_per_class.append(A_c.detach())
        logits = torch.stack(logits_per_class, dim=0)
        # 可解释性：各类 attention 均值作为综合热力图
        attn_mean = torch.stack(attn_per_class, dim=0).mean(dim=0) if return_attn else None
        return logits, attn_mean

    def forward(self, features_list: list, labels=None, return_attn: bool = False):
        all_logits, all_attn = [], []
        for H in features_list:
            logit, attn = self.forward_single(H, return_attn=return_attn)
            all_logits.append(logit)
            if attn is not None:
                all_attn.append(attn)
        logits    = torch.stack(all_logits, dim=0)
        # 统一返回三元组，与训练代码接口一致（inst_loss=None）
        attn_list = all_attn if return_attn else None
        return logits, None, attn_list


# ============================================================
# 推理
# ============================================================
@torch.no_grad()
def evaluate(model, loader, device, return_attn=False):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    attn_dict = {}

    for features_list, labels in loader:
        features_list = [f.to(device) for f in features_list]
        # CLAM_MB.forward 返回三元组 (logits, None, attn_list)
        logits, _, attn_list = model(features_list, return_attn=return_attn)
        all_probs.append(F.softmax(logits, dim=1).cpu().numpy())
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())

        if return_attn and attn_list is not None:
            for attn in attn_list:
                attn_dict[len(attn_dict)] = attn.cpu().numpy()

    result = (np.concatenate(all_probs), np.concatenate(all_preds),
              np.concatenate(all_labels))
    return (*result, attn_dict) if return_attn else result


# ============================================================
# Main：5折跨域评估
# ============================================================
def save_confusion_matrix(cm, fold, output_dir):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(CLASS_NAMES, fontsize=10)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    ax.set_title(f'CLAM-MB Fold{fold} A→Macenko (Cross-Domain)', fontsize=12)
    thresh = cm.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=12,
                    color='white' if cm[i, j] > thresh else 'black')
    plt.tight_layout()
    path = os.path.join(output_dir, f'confusion_matrix_BA_fold{fold}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  混淆矩阵已保存：{path}")


def save_attention(attn_dict, wsi_ids, fold, output_dir):
    attn_dir = os.path.join(output_dir, f'attention_BA_fold{fold}')
    os.makedirs(attn_dir, exist_ok=True)
    n_show = min(20, len(wsi_ids))
    for idx in range(n_show):
        if idx not in attn_dict:
            continue
        attn   = attn_dict[idx]
        wsi_id = wsi_ids[idx]
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.bar(range(len(attn)), np.sort(attn)[::-1], color='coral', width=1.0)
        ax.set_xlabel('Patch rank (by attention)')
        ax.set_ylabel('Attention weight')
        ax.set_title(f'CLAM Attention (B patch) – WSI {wsi_id}')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(attn_dir, f'{wsi_id}_attn.png'),
                    dpi=100, bbox_inches='tight')
        plt.close(fig)
    print(f"  Attention 可视化已保存：{attn_dir}/ （{n_show} 个 WSI）")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"{'='*60}")
    print("CLAM-MB 跨域推理（A模型 → Macenko 染色 test，5折）")
    print(f"  模型目录    : {MODEL_DIR}")
    print(f"  test patch  : {TEST_FEAT_DIR}")
    print(f"  设备        : {device}")
    print(f"{'='*60}")

    # 标签与 Macenko 染色 patch 只需加载一次
    patient_labels = load_labels()
    print(f"已加载 {len(patient_labels)} 个病人标签")

    print(f"\n扫描 Macenko 染色 patch 文件...")
    wsi_patches_b = build_wsi_to_patches(TEST_FEAT_DIR)

    with open(SPLITS_FILE, 'r') as f:
        fold_splits = json.load(f)

    all_fold_metrics = []

    for fold_rec in fold_splits:
        fold      = fold_rec['fold']
        test_pids = fold_rec['test_patients']

        model_path = os.path.join(MODEL_DIR, f'clam_mb_fold{fold}.pth')

        print(f"\n{'='*60}")
        print(f"Fold {fold} / {len(fold_splits)}")
        print(f"  模型      : {model_path}")
        print(f"  test 病人 : {len(test_pids)}")
        print(f"{'='*60}")

        if not os.path.exists(model_path):
            print(f"  [跳过] 模型文件不存在：{model_path}")
            continue

        # Dataset & DataLoader（仅用该折的 test 病人）
        test_ds = WSIDataset(test_pids, wsi_patches_b, patient_labels)
        print(f"实际可用 test WSI：{len(test_ds)}")

        dist = {c: 0 for c in CLASS_NAMES}
        for _, _, label in test_ds.samples:
            dist[CLASS_NAMES[label]] += 1
        print("  test 标签分布：" + "  ".join(f"{k}={v}" for k, v in dist.items()))

        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                                 collate_fn=mil_collate_fn, num_workers=4,
                                 pin_memory=(device.type == 'cuda'))

        # 加载该折的 A 训练模型
        model = CLAM_MB(INPUT_DIM, HIDDEN_DIM, ATTN_DIM,
                        NUM_CLASSES, K_SAMPLE, DROPOUT).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"已加载模型：{model_path}")

        # 推理（含 attention 导出）
        print("推理中...")
        probs, preds, labels, attn_dict = evaluate(
            model, test_loader, device, return_attn=True)

        # 指标
        acc = accuracy_score(labels, preds)
        ba  = balanced_accuracy_score(labels, preds)
        f1  = f1_score(labels, preds, average='macro', zero_division=0)
        try:
            auc = roc_auc_score(
                label_binarize(labels, classes=list(range(NUM_CLASSES))),
                probs, multi_class='ovr', average='macro')
        except Exception:
            auc = float('nan')
        cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))

        print(f"\n{'─'*60}")
        print(f"Fold {fold} 评估结果（A模型 → Macenko 染色 test）")
        print(f"{'─'*60}")
        print(f"  Accuracy          : {acc:.4f}")
        print(f"  Balanced Accuracy : {ba:.4f}")
        print(f"  Macro F1-Score    : {f1:.4f}")
        print(f"  Macro AUC (OvR)   : {auc:.4f}")
        print(f"\n  分类报告:")
        print(classification_report(labels, preds, target_names=CLASS_NAMES,
                                    zero_division=0, digits=4))
        print(f"  混淆矩阵（行=真实，列=预测）:")
        header_cm = "             " + "  ".join(f"{n[:8]:>8}" for n in CLASS_NAMES)
        print(header_cm)
        for i, row in enumerate(cm):
            print(f"  {CLASS_NAMES[i][:10]:<10}   " +
                  "  ".join(f"{v:>8d}" for v in row))

        # 每折保存
        save_confusion_matrix(cm, fold, OUTPUT_DIR)

        wsi_ids = [s[0] for s in test_ds.samples]
        save_attention(attn_dict, wsi_ids, fold, OUTPUT_DIR)

        pred_df = pd.DataFrame({
            'patient_id': wsi_ids,
            'true_label': [CLASS_NAMES[l] for l in labels],
            'pred_label': [CLASS_NAMES[p] for p in preds],
        })
        for i, cls in enumerate(CLASS_NAMES):
            pred_df[f'proba_{cls}'] = probs[:, i]
        pred_df.to_csv(
            os.path.join(OUTPUT_DIR, f'predictions_BA_fold{fold}.csv'), index=False)

        all_fold_metrics.append({'fold': fold, 'acc': acc, 'ba': ba, 'f1': f1, 'auc': auc})

        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # ── 汇总：均值 ± 标准差
    if not all_fold_metrics:
        print("\n[警告] 没有成功评估任何折，请检查模型文件是否存在。")
        return

    metrics_df = pd.DataFrame(all_fold_metrics)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, 'fold_metrics_BA.csv'), index=False)

    print(f"\n{'='*60}")
    print("5折跨域评估汇总结果（A模型 → B染色 test）")
    print(f"{'='*60}")
    print(f"  {'Fold':>5}  {'Acc':>6} {'BA':>6} {'F1':>6} {'AUC':>6}")
    print(f"  {'─'*35}")
    for row in all_fold_metrics:
        print(f"  {row['fold']:5d}  {row['acc']:6.4f} {row['ba']:6.4f} "
              f"{row['f1']:6.4f} {row['auc']:6.4f}")
    print(f"  {'─'*35}")

    print(f"\n  Accuracy          : "
          f"{np.mean([r['acc'] for r in all_fold_metrics]):.4f} ± "
          f"{np.std([r['acc']  for r in all_fold_metrics]):.4f}")
    print(f"  Balanced Accuracy : "
          f"{np.mean([r['ba']  for r in all_fold_metrics]):.4f} ± "
          f"{np.std([r['ba']   for r in all_fold_metrics]):.4f}")
    print(f"  Macro F1-Score    : "
          f"{np.mean([r['f1']  for r in all_fold_metrics]):.4f} ± "
          f"{np.std([r['f1']   for r in all_fold_metrics]):.4f}")
    print(f"  Macro AUC (OvR)   : "
          f"{np.mean([r['auc'] for r in all_fold_metrics]):.4f} ± "
          f"{np.std([r['auc']  for r in all_fold_metrics]):.4f}")

    print(f"\n  汇总 CSV 已保存：{os.path.join(OUTPUT_DIR, 'fold_metrics_BA.csv')}")
    print(f"  结果目录：{OUTPUT_DIR}")
    print(f"{'='*60}")
    print("完成！")


if __name__ == "__main__":
    main()
