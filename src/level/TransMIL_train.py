#!/usr/bin/env python3
"""
TransMIL (Transformer-based Multiple Instance Learning)
WSI 级别五分类 – 5折交叉验证（取均值±标准差）

数据：data/uni_features（UNI 1536维特征）
折划分：data/fold_splits.json（全部5折）
模型：TransMIL – CLS token + 2-layer Transformer Encoder
"""

import os
import json
import math
import time
import numpy as np
import pandas as pd
from glob import glob
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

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
FEAT_DIR      = "data/uni_features"
LABEL_CSV     = "data/fiveclass.csv"
SPLITS_FILE   = "data/fold_splits.json"
OUTPUT_DIR    = "results/transmil"

INPUT_DIM     = 1536
HIDDEN_DIM    = 512
NUM_HEADS     = 8
NUM_LAYERS    = 2
NUM_CLASSES   = 5
BATCH_SIZE    = 8
EPOCHS        = 100
LR            = 1e-4
RANDOM_SEED   = 42
DROPOUT       = 0.1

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
# Step 1：加载病人标签
# ============================================================
def load_labels() -> dict:
    """返回 {patient_id: int_label}"""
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

    patient_labels = {
        row['id']: CLASS_TO_IDX[row['class_mapped']]
        for _, row in df.iterrows()
        if row['class_mapped'] in CLASS_TO_IDX
    }

    print(f"已加载 {len(patient_labels)} 个病人标签")
    for cls in CLASS_NAMES:
        cnt = sum(1 for v in patient_labels.values() if v == CLASS_TO_IDX[cls])
        print(f"  {cls}: {cnt}")
    return patient_labels


# ============================================================
# Step 2：构建 WSI → patch 文件路径列表
# ============================================================
def build_wsi_to_patches(feat_dir: str) -> dict:
    """
    扫描 split_* 子目录，按 patient_id 聚合 .npz 文件路径。
    文件名格式：{patient_id}_x{x}_y{y}.npz
    """
    print(f"\n扫描 patch 文件：{feat_dir}")
    wsi_to_patches: dict = defaultdict(list)

    split_dirs = sorted(glob(os.path.join(feat_dir, "split_*")))
    if not split_dirs:
        raise FileNotFoundError(f"未找到 split_* 子目录：{feat_dir}")

    for sd in split_dirs:
        for fp in glob(os.path.join(sd, "*.npz")):
            patient_id = os.path.basename(fp).split('_')[0]
            wsi_to_patches[patient_id].append(fp)

    total_patches = sum(len(v) for v in wsi_to_patches.values())
    print(f"共 {len(wsi_to_patches)} 个 WSI，总 patch 数：{total_patches}")
    return dict(wsi_to_patches)


# ============================================================
# Dataset & collate
# ============================================================
class WSIDataset(Dataset):
    """
    每个样本 = 一个 WSI（bag）。
    __getitem__ 返回 (features, label)：
      features: Tensor[N, 1536]（按文件名原顺序，保留空间顺序）
      label:    Tensor scalar
    """
    def __init__(self, wsi_ids: list, wsi_to_patches: dict, patient_labels: dict):
        self.samples = []
        skipped = 0
        for wsi_id in wsi_ids:
            if wsi_id not in wsi_to_patches or wsi_id not in patient_labels:
                skipped += 1
                continue
            # 保持文件名排序，近似保留空间顺序
            patch_files = sorted(wsi_to_patches[wsi_id])
            self.samples.append((wsi_id, patch_files, patient_labels[wsi_id]))
        if skipped:
            print(f"  [警告] {skipped} 个 WSI 因缺少 patch 或标签被跳过")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wsi_id, patch_files, label = self.samples[idx]
        feats = []
        for fp in patch_files:
            d = np.load(fp, allow_pickle=True)
            feats.append(d['arr_0'].astype(np.float32))   # shape (1536,)
        features = np.stack(feats, axis=0)                # [N, 1536]
        return torch.from_numpy(features), torch.tensor(label, dtype=torch.long)


def mil_collate_fn(batch):
    """
    变长 bag collate：返回 (features_list, labels)
      features_list: list of Tensor[N_i, 1536]
      labels:        Tensor[B]
    """
    features_list = [item[0] for item in batch]
    labels        = torch.stack([item[1] for item in batch])
    return features_list, labels


# ============================================================
# 位置编码（正弦余弦，支持任意长度）
# ============================================================
class SinusoidalPositionalEncoding(nn.Module):
    """
    标准正弦余弦位置编码，动态按序列长度生成，无需预设 max_len。
    """
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [1, seq_len, d_model]  （单个 WSI，batch dim=1）
        """
        seq_len = x.size(1)
        device  = x.device
        d_model = self.d_model

        position = torch.arange(seq_len, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float, device=device)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(seq_len, d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])

        x = x + pe.unsqueeze(0)   # broadcast: [1, seq_len, d_model]
        return self.dropout(x)


# ============================================================
# TransMIL 模型
# ============================================================
class TransMIL(nn.Module):
    """
    Transformer-based MIL for WSI classification.

    架构：
      patch features [N, 1536]
        → Linear projection [N, 512]
        → Prepend learnable CLS token → [N+1, 512]
        → Sinusoidal positional encoding
        → 2-layer Transformer Encoder
        → CLS token output [512]
        → Linear classifier [5]

    每个 WSI 独立处理（不跨 WSI 拼接），CLS token 仅在单个 WSI 内部 attention。
    """
    def __init__(
        self,
        input_dim:    int = 1536,
        hidden_dim:   int = 512,
        num_heads:    int = 8,
        num_layers:   int = 2,
        num_classes:  int = 5,
        dropout:      float = 0.1,
    ):
        super().__init__()

        # ── 输入投影
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # ── 可学习 CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # ── 位置编码（正弦余弦，动态生成，无 max_len 限制）
        self.pos_enc = SinusoidalPositionalEncoding(hidden_dim, dropout=dropout)

        # ── Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,            # Pre-LN，训练更稳定
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim),
        )

        # ── 分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_single(self, H: torch.Tensor) -> torch.Tensor:
        """
        处理单个 WSI。
        H: [N, input_dim]
        返回: logits [num_classes]
        """
        # 投影
        x = self.projection(H)          # [N, hidden_dim]
        x = x.unsqueeze(0)              # [1, N, hidden_dim]

        # 拼接 CLS token
        cls = self.cls_token.expand(1, -1, -1)   # [1, 1, hidden_dim]
        x   = torch.cat([cls, x], dim=1)         # [1, N+1, hidden_dim]

        # 位置编码（加在 CLS token 上之后）
        x = self.pos_enc(x)             # [1, N+1, hidden_dim]

        # Transformer Encoder（batch_first=True，无 padding mask，单 WSI 全注意力）
        x = self.transformer(x)         # [1, N+1, hidden_dim]

        # 取 CLS token 作为 WSI 表示
        cls_out = x[0, 0, :]            # [hidden_dim]
        return self.classifier(cls_out) # [num_classes]

    def forward(self, features_list: list) -> torch.Tensor:
        """
        features_list: list of Tensor[N_i, input_dim]，每个元素为一个 WSI
        返回: logits Tensor[B, num_classes]
        注意：每个 WSI 独立处理，CLS token 不跨 WSI 作用。
        """
        logits = torch.stack(
            [self.forward_single(H) for H in features_list], dim=0
        )
        return logits


# ============================================================
# 训练 / 评估
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device, epoch, total_epochs):
    model.train()
    total_loss    = 0.0
    total_samples = 0
    n_batches     = len(loader)
    t0            = time.time()

    for batch_idx, (features_list, labels) in enumerate(loader, 1):
        features_list = [f.to(device) for f in features_list]
        labels        = labels.to(device)

        optimizer.zero_grad()
        logits = model(features_list)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss    += loss.item() * len(labels)
        total_samples += len(labels)

        elapsed = time.time() - t0
        print(f"\r  [Epoch {epoch:3d}/{total_epochs}] "
              f"Batch {batch_idx:3d}/{n_batches} | "
              f"Loss={loss.item():.4f} | "
              f"AvgLoss={total_loss/total_samples:.4f} | "
              f"已用时 {elapsed:.1f}s",
              end='', flush=True)

    print()
    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, loader, device):
    """返回 (probs, preds, true_labels) 均为 numpy array"""
    model.eval()
    all_probs, all_preds, all_labels = [], [], []

    for features_list, labels in loader:
        features_list = [f.to(device) for f in features_list]
        logits = model(features_list)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = logits.argmax(dim=1).cpu().numpy()

        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    return (
        np.concatenate(all_probs,  axis=0),
        np.concatenate(all_preds,  axis=0),
        np.concatenate(all_labels, axis=0),
    )


def compute_metrics(labels, preds, probs):
    """计算 Acc / BA / F1 / AUC (OvR) / CM"""
    acc = accuracy_score(labels, preds)
    ba  = balanced_accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average='macro', zero_division=0)

    try:
        y_bin = label_binarize(labels, classes=list(range(NUM_CLASSES)))
        auc   = roc_auc_score(y_bin, probs, multi_class='ovr', average='macro')
    except Exception:
        auc = float('nan')

    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    return acc, ba, f1, auc, cm


def save_confusion_matrix(cm: np.ndarray, fold: int, output_dir: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(CLASS_NAMES, fontsize=10)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    ax.set_title(f'TransMIL Confusion Matrix – Fold {fold}', fontsize=12)

    thresh = cm.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]),
                    ha='center', va='center', fontsize=12,
                    color='white' if cm[i, j] > thresh else 'black')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f'confusion_matrix_fold{fold}.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  混淆矩阵已保存：{save_path}")


def _save_training_curves(history: dict, output_dir: str, fold: int):
    epochs = history['epoch']
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    fig.suptitle(f'TransMIL Train Curves – Fold {fold}  (Test evaluated once at end)',
                 fontsize=13)

    plots = [
        (axes[0], 'train_loss', 'Train Loss',         'Loss'),
        (axes[1], 'train_acc',  'Train Accuracy',     'Accuracy'),
        (axes[2], 'train_ba',   'Train Balanced Acc', 'BA'),
        (axes[3], 'train_f1',   'Train Macro F1',     'F1'),
        (axes[4], 'train_auc',  'Train Macro AUC',    'AUC'),
    ]

    for ax, key, title, ylabel in plots:
        vals = history[key]
        ax.plot(epochs, vals, color='darkorange', linewidth=1.5)
        ax.scatter(epochs[-1], vals[-1], color='darkorange', zorder=5, s=50)
        ax.annotate(f"{vals[-1]:.3f}", (epochs[-1], vals[-1]),
                    textcoords='offset points', xytext=(-20, 6), fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    curve_path = os.path.join(output_dir, f'training_curves_fold{fold}.png')
    fig.savefig(curve_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  训练曲线已保存：{curve_path}")


# ============================================================
# Main：5折交叉验证
# ============================================================
def _seed_everything(seed: int):
    """固定所有随机源，确保结果可复现。"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def _worker_init_fn(worker_id: int):
    """让每个 DataLoader 子进程使用确定性种子。"""
    np.random.seed(RANDOM_SEED + worker_id)
    import random
    random.seed(RANDOM_SEED + worker_id)


def main():
    _seed_everything(RANDOM_SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"{'='*60}")
    print("TransMIL WSI 五分类 – 5折交叉验证")
    print(f"{'='*60}")
    print(f"  设备          : {device}")
    if device.type == 'cuda':
        print(f"  GPU           : {torch.cuda.get_device_name(0)}")
        print(f"  显存总量      : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"  输出目录      : {OUTPUT_DIR}")
    print(f"  Epochs        : {EPOCHS}")
    print(f"  Batch Size    : {BATCH_SIZE}")
    print(f"  LR            : {LR}")
    print(f"  input_dim     : {INPUT_DIM}")
    print(f"  hidden_dim    : {HIDDEN_DIM}")
    print(f"  num_heads     : {NUM_HEADS}")
    print(f"  num_layers    : {NUM_LAYERS}")
    print(f"  num_classes   : {NUM_CLASSES}")
    print(f"  dropout       : {DROPOUT}")

    run_start = time.time()

    # ── Step 1: 加载标签
    print(f"\n{'='*60}")
    print("Step 1: 加载病人标签")
    print(f"{'='*60}")
    patient_labels = load_labels()

    # ── Step 2: 构建 WSI → patches 映射
    print(f"\n{'='*60}")
    print("Step 2: 构建 WSI → patch 文件映射")
    print(f"{'='*60}")
    t_scan = time.time()
    wsi_to_patches = build_wsi_to_patches(FEAT_DIR)
    print(f"扫描耗时：{time.time()-t_scan:.1f}s")

    patch_counts = sorted([len(v) for v in wsi_to_patches.values()])
    print(f"每WSI patch数：min={patch_counts[0]}  "
          f"median={int(np.median(patch_counts))}  "
          f"max={patch_counts[-1]}  "
          f"mean={np.mean(patch_counts):.0f}")

    # ── 读取全部5折划分
    with open(SPLITS_FILE, 'r') as f:
        fold_splits = json.load(f)

    all_fold_metrics = []   # 汇总各折指标

    for fold_rec in fold_splits:
        fold       = fold_rec['fold']
        train_pids = fold_rec['train_patients']
        test_pids  = fold_rec['test_patients']
        fold_total_start = time.time()

        print(f"\n{'='*60}")
        print(f"Step 3: 训练（Fold {fold} / {len(fold_splits)}）")
        print(f"{'='*60}")

        train_ids = [p for p in train_pids if p in wsi_to_patches and p in patient_labels]
        test_ids  = [p for p in test_pids  if p in wsi_to_patches and p in patient_labels]

        print(f"Fold {fold}  |  train={len(train_ids)}  test={len(test_ids)}")
        if len(train_pids) - len(train_ids):
            print(f"  [警告] train 中缺失 {len(train_pids)-len(train_ids)} 个 WSI")
        if len(test_pids) - len(test_ids):
            print(f"  [警告] test  中缺失 {len(test_pids)-len(test_ids)}  个 WSI")

        for split_name, ids in [("train", train_ids), ("test", test_ids)]:
            dist = {c: 0 for c in CLASS_NAMES}
            for pid in ids:
                dist[CLASS_NAMES[patient_labels[pid]]] += 1
            patch_n = sum(len(wsi_to_patches[p]) for p in ids)
            print(f"  {split_name} 分布: " +
                  "  ".join(f"{k}={v}" for k, v in dist.items()) +
                  f"  (总patch数={patch_n})")

        # Dataset & DataLoader
        train_ds = WSIDataset(train_ids, wsi_to_patches, patient_labels)
        test_ds  = WSIDataset(test_ids,  wsi_to_patches, patient_labels)

        print(f"\n  实际入队样本：train={len(train_ds)}  test={len(test_ds)}")

        g = torch.Generator()
        g.manual_seed(RANDOM_SEED + fold)   # 每折用不同 generator seed，但仍可复现

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=mil_collate_fn,
            num_workers=4,
            pin_memory=(device.type == 'cuda'),
            worker_init_fn=_worker_init_fn,
            generator=g,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=mil_collate_fn,
            num_workers=4,
            pin_memory=(device.type == 'cuda'),
            worker_init_fn=_worker_init_fn,
        )
        print(f"  train batches={len(train_loader)}  test batches={len(test_loader)}")

        # 每折重新初始化模型，确保各折独立
        model = TransMIL(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            num_heads=NUM_HEADS,
            num_layers=NUM_LAYERS,
            num_classes=NUM_CLASSES,
            dropout=DROPOUT,
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()

        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n  TransMIL 可训练参数量：{total_params:,}")

        history = {
            'epoch':      [],
            'train_loss': [],
            'train_acc':  [],
            'train_ba':   [],
            'train_f1':   [],
            'train_auc':  [],
        }

        print(f"\n  开始训练，共 {EPOCHS} epochs ...")
        print(f"  注意：test 集仅在训练结束后评估一次，训练期间只监控 train 指标")
        print(f"  {'─'*65}")
        header = (f"  {'Epoch':>5}  {'TrainLoss':>9}  "
                  f"{'Tr_Acc':>6} {'Tr_BA':>6} {'Tr_F1':>6} {'Tr_AUC':>7}  {'Time':>6}")
        print(header)
        print(f"  {'─'*65}")

        epoch_start = time.time()

        for epoch in range(1, EPOCHS + 1):
            t_ep = time.time()

            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch, EPOCHS)

            tr_probs, tr_preds, tr_labels = evaluate(model, train_loader, device)
            tr_acc, tr_ba, tr_f1, tr_auc, _ = compute_metrics(tr_labels, tr_preds, tr_probs)

            ep_time = time.time() - t_ep

            history['epoch'].append(epoch)
            history['train_loss'].append(train_loss)
            history['train_acc'].append(tr_acc)
            history['train_ba'].append(tr_ba)
            history['train_f1'].append(tr_f1)
            history['train_auc'].append(tr_auc)

            print(f"  {epoch:5d}  {train_loss:9.4f}  "
                  f"{tr_acc:6.4f} {tr_ba:6.4f} {tr_f1:6.4f} {tr_auc:7.4f}  "
                  f"{ep_time:5.1f}s")

        fold_train_time = time.time() - epoch_start
        print(f"  {'─'*65}")
        print(f"\n  训练完成，总耗时：{fold_train_time/60:.1f} min  "
              f"(平均 {fold_train_time/EPOCHS:.1f}s/epoch)")

        # ── 训练结束后评估 test 集
        print(f"\n  正在评估 test 集（最终 epoch={EPOCHS} 模型）...")
        test_eval_start = time.time()
        te_probs, te_preds, te_labels = evaluate(model, test_loader, device)
        test_eval_time = time.time() - test_eval_start
        acc, ba, f1, auc, cm = compute_metrics(te_labels, te_preds, te_probs)
        fold_total_time = time.time() - fold_total_start

        print(f"\n{'─'*60}")
        print(f"Fold {fold} 结果（epoch={EPOCHS} 模型 → test 集）")
        print(f"{'─'*60}")
        print(f"  Accuracy          : {acc:.4f}")
        print(f"  Balanced Accuracy : {ba:.4f}")
        print(f"  Macro F1-Score    : {f1:.4f}")
        print(f"  Macro AUC (OvR)   : {auc:.4f}")
        print(f"  Train Time        : {fold_train_time:.1f}s")
        print(f"  Test Eval Time    : {test_eval_time:.1f}s")
        print(f"  Fold Total Time   : {fold_total_time:.1f}s")
        print(f"\n  各类别详细报告:")
        print(classification_report(
            te_labels, te_preds,
            target_names=CLASS_NAMES, zero_division=0, digits=4))
        print(f"  混淆矩阵（行=真实，列=预测）:")
        header_cm = "           " + "  ".join(f"{n[:8]:>8}" for n in CLASS_NAMES)
        print(header_cm)
        for i, row in enumerate(cm):
            print(f"  {CLASS_NAMES[i][:10]:<10} " +
                  "  ".join(f"{v:>8d}" for v in row))

        # ── 每折保存
        save_confusion_matrix(cm, fold, OUTPUT_DIR)

        model_path = os.path.join(OUTPUT_DIR, f'transmil_fold{fold}.pth')
        torch.save(model.state_dict(), model_path)
        print(f"\n  模型已保存：{model_path}")

        _save_training_curves(history, OUTPUT_DIR, fold)

        hist_df = pd.DataFrame(history)
        hist_df.to_csv(
            os.path.join(OUTPUT_DIR, f'training_history_fold{fold}.csv'), index=False)

        wsi_ids   = [s[0] for s in test_ds.samples]
        result_df = pd.DataFrame({
            'patient_id': wsi_ids,
            'true_label': [CLASS_NAMES[l] for l in te_labels],
            'pred_label': [CLASS_NAMES[p] for p in te_preds],
        })
        for i, cls in enumerate(CLASS_NAMES):
            result_df[f'proba_{cls}'] = te_probs[:, i]
        result_df.to_csv(
            os.path.join(OUTPUT_DIR, f'test_predictions_fold{fold}.csv'), index=False)

        all_fold_metrics.append({
            'fold': fold,
            'acc': acc,
            'ba': ba,
            'f1': f1,
            'auc': auc,
            'train_time_sec': fold_train_time,
            'avg_epoch_time_sec': fold_train_time / EPOCHS,
            'test_eval_time_sec': test_eval_time,
            'fold_total_time_sec': fold_total_time,
        })

        # 释放显存，为下一折做准备
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # ── 汇总：均值 ± 标准差
    metrics_df = pd.DataFrame(all_fold_metrics)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, 'fold_metrics.csv'), index=False)

    print(f"\n{'='*60}")
    print("5折交叉验证汇总结果")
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
    print(f"  Train Time (sec)  : "
          f"{np.mean([r['train_time_sec'] for r in all_fold_metrics]):.1f} ± "
          f"{np.std([r['train_time_sec']  for r in all_fold_metrics]):.1f}")
    print(f"  Eval Time (sec)   : "
          f"{np.mean([r['test_eval_time_sec'] for r in all_fold_metrics]):.1f} ± "
          f"{np.std([r['test_eval_time_sec']  for r in all_fold_metrics]):.1f}")
    print(f"  Fold Total (sec)  : "
          f"{np.mean([r['fold_total_time_sec'] for r in all_fold_metrics]):.1f} ± "
          f"{np.std([r['fold_total_time_sec']  for r in all_fold_metrics]):.1f}")

    print(f"\n  汇总 CSV 已保存：{os.path.join(OUTPUT_DIR, 'fold_metrics.csv')}")
    print(f"\n  总运行时间：{(time.time()-run_start)/60:.1f} min")
    print(f"{'='*60}")
    print("完成！")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
