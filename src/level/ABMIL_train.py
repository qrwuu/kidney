#!/usr/bin/env python3
"""
ABMIL (Attention-based Multiple Instance Learning)
WSI 级别五分类 – 5折交叉验证（取均值±标准差）

数据：data/uni_features（UNI 1536维特征）
折划分：data/fold_splits.json（全部5折）
模型：Gated Attention MIL（Ilse et al., 2018）
"""

import os
import json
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
OUTPUT_DIR    = "results/abmil"

INPUT_DIM     = 1536
ATTENTION_DIM = 256
NUM_CLASSES   = 5
BATCH_SIZE    = 8
EPOCHS        = 100
LR            = 1e-4
RANDOM_SEED   = 42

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
# Step 1: 加载病人标签（5分类）
# ============================================================
def load_labels() -> dict:
    """返回 {patient_id: int_label}"""
    df = pd.read_csv(LABEL_CSV)
    df['id']    = df['id'].astype(str)
    df['class'] = df['class'].str.strip()
    df['class_mapped'] = df['class'].map(COARSE_CLASS_MAP)

    # 自动推断未命中的类别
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
# Step 2: 构建 WSI → patch 文件路径列表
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
        npz_files = glob(os.path.join(sd, "*.npz"))
        for fp in npz_files:
            fname     = os.path.basename(fp)          # 2023508_x7392_y37184.npz
            patient_id = fname.split('_')[0]           # 2023508
            wsi_to_patches[patient_id].append(fp)

    total_patches = sum(len(v) for v in wsi_to_patches.values())
    print(f"共 {len(wsi_to_patches)} 个 WSI，总 patch 数：{total_patches}")
    return dict(wsi_to_patches)


# ============================================================
# Dataset
# ============================================================
class WSIDataset(Dataset):
    """
    每个样本 = 一个 WSI（bag）。
    __getitem__ 返回 (features, label)：
      features: Tensor[N, 1536]
      label:    Tensor scalar (int)
    """

    def __init__(self, wsi_ids: list, wsi_to_patches: dict, patient_labels: dict):
        self.samples = []
        skipped = 0
        for wsi_id in wsi_ids:
            if wsi_id not in wsi_to_patches:
                skipped += 1
                continue
            if wsi_id not in patient_labels:
                skipped += 1
                continue
            self.samples.append((
                wsi_id,
                wsi_to_patches[wsi_id],
                patient_labels[wsi_id],
            ))
        if skipped:
            print(f"  [警告] {skipped} 个 WSI 因缺少 patch 或标签被跳过")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wsi_id, patch_files, label = self.samples[idx]
        feats = []
        for fp in patch_files:
            d    = np.load(fp, allow_pickle=True)
            feat = d['arr_0'].astype(np.float32)   # shape (1536,)
            feats.append(feat)
        features = np.stack(feats, axis=0)          # [N, 1536]
        return torch.from_numpy(features), torch.tensor(label, dtype=torch.long)


def mil_collate_fn(batch):
    """
    变长 bag collate：
      返回 (features_list, labels)
      features_list: list of Tensor[N_i, 1536]，各 WSI 独立
      labels:        Tensor[B]
    """
    features_list = [item[0] for item in batch]
    labels        = torch.stack([item[1] for item in batch])
    return features_list, labels


# ============================================================
# ABMIL 模型
# ============================================================
class GatedAttentionPool(nn.Module):
    """
    Gated Attention（Ilse et al., 2018）：
      A = softmax( w^T ( tanh(V h) ⊙ sigmoid(U h) ) )  ← 在单个 WSI 内部 softmax
      M = Σ A_i * h_i
    """

    def __init__(self, input_dim: int = 1536, attention_dim: int = 256):
        super().__init__()
        self.V = nn.Linear(input_dim, attention_dim, bias=False)
        self.U = nn.Linear(input_dim, attention_dim, bias=False)
        self.w = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, H: torch.Tensor):
        """
        H: [N, input_dim]  ← 单个 WSI 的所有 patch 特征
        返回：
          A: [N, 1]   attention 权重（单 WSI 内 softmax）
          M: [input_dim]  bag embedding
        """
        tanh_VH  = torch.tanh(self.V(H))    # [N, attention_dim]
        sig_UH   = torch.sigmoid(self.U(H)) # [N, attention_dim]
        raw      = self.w(tanh_VH * sig_UH) # [N, 1]
        A        = torch.softmax(raw, dim=0) # softmax within WSI，不跨 WSI
        M        = torch.sum(A * H, dim=0)   # [input_dim]
        return A, M


class ABMIL(nn.Module):
    def __init__(self, input_dim: int = 1536, attention_dim: int = 256, num_classes: int = 5):
        super().__init__()
        self.attention  = GatedAttentionPool(input_dim, attention_dim)
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, features_list: list):
        """
        features_list: list of Tensor[N_i, input_dim]，每个元素为一个 WSI
        返回: logits Tensor[B, num_classes]
        """
        bag_embeddings = []
        for H in features_list:
            # H: [N_i, input_dim]，attention softmax 仅在此 WSI 内部进行
            _, M = self.attention(H)   # M: [input_dim]
            bag_embeddings.append(M)
        Z      = torch.stack(bag_embeddings, dim=0)  # [B, input_dim]
        logits = self.classifier(Z)                   # [B, num_classes]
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

        # 每批次打印进度
        elapsed = time.time() - t0
        print(f"\r  [Epoch {epoch:3d}/{total_epochs}] "
              f"Batch {batch_idx:3d}/{n_batches} | "
              f"Loss={loss.item():.4f} | "
              f"AvgLoss={total_loss/total_samples:.4f} | "
              f"已用时 {elapsed:.1f}s",
              end='', flush=True)

    print()  # 换行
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
    """计算 Acc / BA / F1 / AUC（OvR）/ CM"""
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
    ax.set_title(f'ABMIL Confusion Matrix – Fold {fold}', fontsize=12)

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


# ============================================================
# Main：5折交叉验证
# ============================================================
def main():
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"{'='*60}")
    print("ABMIL WSI 五分类 – 5折交叉验证")
    print(f"{'='*60}")
    print(f"  设备        : {device}")
    if device.type == 'cuda':
        print(f"  GPU         : {torch.cuda.get_device_name(0)}")
        print(f"  显存总量    : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"  输出目录    : {OUTPUT_DIR}")
    print(f"  Epochs      : {EPOCHS}")
    print(f"  Batch Size  : {BATCH_SIZE}")
    print(f"  LR          : {LR}")
    print(f"  input_dim   : {INPUT_DIM}")
    print(f"  attention_dim: {ATTENTION_DIM}")
    print(f"  num_classes : {NUM_CLASSES}")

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

    # 汇总各折指标，最后统计均值±标准差
    all_fold_metrics = []   # list of dict

    for fold_rec in fold_splits:
        fold       = fold_rec['fold']
        train_pids = fold_rec['train_patients']
        test_pids  = fold_rec['test_patients']
        fold_total_start = time.time()

        print(f"\n{'='*60}")
        print(f"Step 3: 训练（Fold {fold} / {len(fold_splits)}）")
        print(f"{'='*60}")

        # 过滤：只保留有 patch 且有标签的 WSI
        train_ids = [p for p in train_pids if p in wsi_to_patches and p in patient_labels]
        test_ids  = [p for p in test_pids  if p in wsi_to_patches and p in patient_labels]

        print(f"Fold {fold}  |  train={len(train_ids)}  test={len(test_ids)}")
        if len(train_pids) - len(train_ids):
            print(f"  [警告] train 中缺失 {len(train_pids)-len(train_ids)} 个 WSI")
        if len(test_pids) - len(test_ids):
            print(f"  [警告] test  中缺失 {len(test_pids)-len(test_ids)}  个 WSI")

        # 标签分布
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

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=mil_collate_fn,
            num_workers=4,
            pin_memory=(device.type == 'cuda'),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=mil_collate_fn,
            num_workers=4,
            pin_memory=(device.type == 'cuda'),
        )
        print(f"  train batches={len(train_loader)}  test batches={len(test_loader)}")

        # 每折重新初始化模型，确保各折独立
        model     = ABMIL(INPUT_DIM, ATTENTION_DIM, NUM_CLASSES).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()

        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n  模型可训练参数量：{total_params:,}")

        # ── 历史记录（仅记录 train，test 只在最后跑一次）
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
        print(f"  {'─'*60}")
        header = (f"  {'Epoch':>5}  {'TrainLoss':>9}  "
                  f"{'Tr_Acc':>6} {'Tr_BA':>6} {'Tr_F1':>6} {'Tr_AUC':>6}  {'Time':>6}")
        print(header)
        print(f"  {'─'*60}")

        epoch_start = time.time()

        for epoch in range(1, EPOCHS + 1):
            t_ep = time.time()

            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch, EPOCHS)

            # 每 epoch 只评估 train（用于监控训练状态，不涉及 test）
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
                  f"{tr_acc:6.4f} {tr_ba:6.4f} {tr_f1:6.4f} {tr_auc:6.4f}  "
                  f"{ep_time:5.1f}s")

        fold_train_time = time.time() - epoch_start
        print(f"  {'─'*60}")
        print(f"\n  训练完成，总耗时：{fold_train_time/60:.1f} min  "
              f"(平均 {fold_train_time/EPOCHS:.1f}s/epoch)")

        # ── 训练结束后，用最终模型评估 test 集一次
        print(f"\n  正在评估 test 集（使用最终 epoch={EPOCHS} 的模型）...")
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

        model_path = os.path.join(OUTPUT_DIR, f'abmil_fold{fold}_epoch{EPOCHS}.pth')
        torch.save(model.state_dict(), model_path)
        print(f"\n  模型已保存：{model_path}")

        _save_training_curves(history, OUTPUT_DIR, fold)

        hist_df = pd.DataFrame(history)
        hist_df.to_csv(
            os.path.join(OUTPUT_DIR, f'training_history_fold{fold}.csv'), index=False)

        # 保存 test 预测概率
        test_wsi_ids = [s[0] for s in test_ds.samples]
        result_df = pd.DataFrame({
            'patient_id': test_wsi_ids,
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
    for metric in ['acc', 'ba', 'f1', 'auc']:
        vals = [r[metric] for r in all_fold_metrics]
        print(f"  {'Mean':>5}  " + " " * (7 * ['acc','ba','f1','auc'].index(metric)) +
              f"{np.mean(vals):.4f}±{np.std(vals):.4f}")

    # 更易读的格式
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


def _save_training_curves(history: dict, output_dir: str, fold: int):
    """绘制 train Loss / Acc / BA / F1 / AUC 曲线并保存（仅 train，test 不在此处）"""
    epochs = history['epoch']
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    fig.suptitle(f'ABMIL Train Curves – Fold {fold}  (Test evaluated once at end)',
                 fontsize=13)

    plots = [
        (axes[0], 'train_loss', 'Train Loss',        'Loss'),
        (axes[1], 'train_acc',  'Train Accuracy',    'Accuracy'),
        (axes[2], 'train_ba',   'Train Balanced Acc','BA'),
        (axes[3], 'train_f1',   'Train Macro F1',    'F1'),
        (axes[4], 'train_auc',  'Train Macro AUC',   'AUC'),
    ]

    for ax, key, title, ylabel in plots:
        vals = history[key]
        ax.plot(epochs, vals, color='steelblue', linewidth=1.5)
        # 标注最终值
        ax.scatter(epochs[-1], vals[-1], color='steelblue', zorder=5, s=50)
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


if __name__ == "__main__":
    main()
