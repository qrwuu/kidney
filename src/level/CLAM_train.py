#!/usr/bin/env python3
"""
CLAM (Clustering-constrained Attention MIL)
WSI 级别五分类 – 5折交叉验证（取均值±标准差）

数据：data/uni_features（UNI 1536维特征）
折划分：data/fold_splits.json（全部5折）
模型：CLAM-MB（Multi-Branch）
  patch [1536] → Linear [512] → Gated Attention（每类独立）→ Bag embedding → 5类分类
  实例级约束损失（Instance Clustering Loss）：选 top-K / bottom-K patch 做二分类监督

参考：Lu et al., "Data Efficient and Weakly Supervised Computational Pathology
      on Whole Slide Images", Nature Biomedical Engineering, 2021
"""

import os
import json
import time
import random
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
OUTPUT_DIR    = "results/clam"

INPUT_DIM     = 1536
HIDDEN_DIM    = 512
ATTN_DIM      = 256       # attention 中间维度
NUM_CLASSES   = 5
BATCH_SIZE    = 8
EPOCHS        = 100
LR            = 1e-4
DROPOUT       = 0.25
K_SAMPLE      = 8         # 实例级约束：每类选取 top-K / bottom-K patch 数
INST_LOSS_W   = 0.3       # 实例损失权重：total_loss = bag_loss + INST_LOSS_W * inst_loss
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
# 随机种子固定（确保结果可复现）
# ============================================================
def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def _worker_init_fn(worker_id: int):
    np.random.seed(RANDOM_SEED + worker_id)
    random.seed(RANDOM_SEED + worker_id)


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

    total = sum(len(v) for v in wsi_to_patches.values())
    print(f"共 {len(wsi_to_patches)} 个 WSI，总 patch 数：{total}")
    return dict(wsi_to_patches)


# ============================================================
# Dataset & collate
# ============================================================
class WSIDataset(Dataset):
    """
    每个样本 = 一个 WSI（bag）。
    __getitem__ 返回 (features, label)：
      features: Tensor[N, 1536]（按文件名排序，保留空间顺序）
      label:    Tensor scalar
    """
    def __init__(self, wsi_ids: list, wsi_to_patches: dict, patient_labels: dict):
        self.samples = []
        skipped = 0
        for wsi_id in wsi_ids:
            if wsi_id not in wsi_to_patches or wsi_id not in patient_labels:
                skipped += 1
                continue
            patch_files = sorted(wsi_to_patches[wsi_id])   # 保持空间顺序，不打乱
            self.samples.append((wsi_id, patch_files, patient_labels[wsi_id]))
        if skipped:
            print(f"  [警告] {skipped} 个 WSI 因缺少 patch 或标签被跳过")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wsi_id, patch_files, label = self.samples[idx]
        feats = [np.load(fp, allow_pickle=True)['arr_0'].astype(np.float32)
                 for fp in patch_files]
        features = np.stack(feats, axis=0)   # [N, 1536]
        return torch.from_numpy(features), torch.tensor(label, dtype=torch.long)


def mil_collate_fn(batch):
    """
    变长 bag collate：
      features_list: list of Tensor[N_i, 1536]（各 WSI 独立，不跨 WSI 拼接）
      labels:        Tensor[B]
    """
    features_list = [item[0] for item in batch]
    labels        = torch.stack([item[1] for item in batch])
    return features_list, labels


# ============================================================
# CLAM 模型
# ============================================================
class AttnNetGated(nn.Module):
    """
    Gated Attention Network（Ilse et al., 2018）：
      a = softmax( w^T ( tanh(V h) ⊙ sigmoid(U h) ) )
    attention 在单个 WSI 内部 softmax，不跨 WSI。
    """
    def __init__(self, input_dim: int, attn_dim: int, dropout: float = 0.25):
        super().__init__()
        self.V = nn.Linear(input_dim, attn_dim)
        self.U = nn.Linear(input_dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor):
        """
        h: [N, input_dim]
        返回: A [N, 1]（未经 softmax，由调用方决定是否 softmax）
        """
        return self.w(self.drop(torch.tanh(self.V(h))) *
                      self.drop(torch.sigmoid(self.U(h))))   # [N, 1]


class CLAM_SB(nn.Module):
    """
    CLAM Single Branch (CLAM-SB)。

    架构：
      patch [1536] → Linear+ReLU+Dropout [512]
               → Gated Attention → softmax(A) [N]
               → Bag embedding M = Σ A_i h_i  [512]
               → Linear → 5类 logits

    实例级约束（Instance Clustering Loss）：
      训练时，对每个 WSI 的 predicted class 选 top-K patch 作为正样本，
      bottom-K patch 作为负样本，用独立的二分类器计算实例损失。
      论文中等价于 cluster 约束，促使 attention 集中于有判别性的区域。
    """
    def __init__(
        self,
        input_dim:   int   = 1536,
        hidden_dim:  int   = 512,
        attn_dim:    int   = 256,
        num_classes: int   = 5,
        k_sample:    int   = 8,
        dropout:     float = 0.25,
    ):
        super().__init__()
        self.k_sample    = k_sample
        self.num_classes = num_classes

        # Instance embedding
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Gated attention（单分支，共享）
        self.attention_net = AttnNetGated(hidden_dim, attn_dim, dropout)

        # Bag-level 分类器
        self.bag_classifier = nn.Linear(hidden_dim, num_classes)

        # 实例级二分类器（每类一个，用于 instance loss）
        self.instance_classifiers = nn.ModuleList([
            nn.Linear(hidden_dim, 2) for _ in range(num_classes)
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_single(
        self,
        H:     torch.Tensor,
        label: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """
        处理单个 WSI。
        H:     [N, input_dim]
        label: scalar tensor（训练时传入，用于计算 instance loss；推理时为 None）
        return_attn: 是否返回 attention 权重（用于可解释性分析）

        返回：
          logits:      [num_classes]
          inst_loss:   scalar（训练时）或 None（推理时）
          attn_scores: [N]（return_attn=True 时）
        """
        # Instance embedding
        h = self.feature_extractor(H)   # [N, hidden_dim]

        # Attention（在单个 WSI 内 softmax）
        raw_A = self.attention_net(h)   # [N, 1]
        A     = torch.softmax(raw_A, dim=0).squeeze(1)   # [N]

        # Bag embedding
        M = torch.sum(A.unsqueeze(1) * h, dim=0)   # [hidden_dim]

        # Bag-level logits
        logits = self.bag_classifier(M)   # [num_classes]

        # Instance loss（仅训练阶段）
        inst_loss = None
        if label is not None:
            inst_loss = self._instance_loss(h, A, label)

        if return_attn:
            return logits, inst_loss, A.detach()
        return logits, inst_loss, None

    def _instance_loss(
        self, h: torch.Tensor, A: torch.Tensor, label: torch.Tensor
    ) -> torch.Tensor:
        """
        实例级约束损失（Instance Clustering Loss）：
          对 WSI 的真实类别 c = label：
            positive instances  = top-K patch（attention 最高，最有判别性）
            negative instances  = bottom-K patch（attention 最低，背景/噪声）
          用类别 c 的实例分类器计算 BCE/CE 损失。

          对其余类别 c' ≠ label：
            随机选取 K 个 patch 作为负样本，计算损失（约束跨类别分离）。

        注意：若 patch 数过少导致 k==0，直接返回 0 避免空 tensor 产生 NaN。
        """
        device    = h.device
        n_patches = h.size(0)
        # 保证 k >= 1，否则空 tensor 的 cross_entropy 会返回 NaN
        k = min(self.k_sample, n_patches // 2)
        if k < 1:
            return torch.tensor(0.0, device=device, requires_grad=False)

        total_loss = torch.tensor(0.0, device=device)
        n_terms    = 0

        for c in range(self.num_classes):
            inst_clf = self.instance_classifiers[c]

            if label.item() == c:
                # ── 正类：top-K 为正例，bottom-K 为负例
                topk_idx    = torch.topk(A, k, largest=True).indices
                bottomk_idx = torch.topk(A, k, largest=False).indices

                pos_logits = inst_clf(h[topk_idx])
                neg_logits = inst_clf(h[bottomk_idx])

                pos_labels = torch.ones(k,  dtype=torch.long, device=device)
                neg_labels = torch.zeros(k, dtype=torch.long, device=device)

                total_loss = total_loss + F.cross_entropy(pos_logits, pos_labels)
                total_loss = total_loss + F.cross_entropy(neg_logits, neg_labels)
                n_terms   += 2

            else:
                # ── 非正类：随机选 K 个 patch，全视为负例
                perm       = torch.randperm(n_patches, device=device)[:k]
                neg_logits = inst_clf(h[perm])
                neg_labels = torch.zeros(k, dtype=torch.long, device=device)
                total_loss = total_loss + F.cross_entropy(neg_logits, neg_labels)
                n_terms   += 1

        return total_loss / max(n_terms, 1)

    def forward(
        self,
        features_list:   list,
        labels:          torch.Tensor | None = None,
        return_attn:     bool = False,
    ):
        """
        features_list: list of Tensor[N_i, input_dim]（每元素一个 WSI，不跨 WSI 拼接）
        labels:        Tensor[B]（训练时传入）
        return_attn:   是否返回每个 WSI 的 attention 权重列表

        返回：
          logits:         [B, num_classes]
          mean_inst_loss: scalar（训练时）或 None
          attn_list:      list of [N_i]（return_attn=True 时）
        """
        all_logits   = []
        all_inst     = []
        all_attn     = []

        for i, H in enumerate(features_list):
            lbl = labels[i] if labels is not None else None
            logit, inst_loss, attn = self.forward_single(
                H, label=lbl, return_attn=return_attn)
            all_logits.append(logit)
            if inst_loss is not None:
                all_inst.append(inst_loss)
            if attn is not None:
                all_attn.append(attn)

        logits         = torch.stack(all_logits, dim=0)   # [B, num_classes]
        mean_inst_loss = torch.stack(all_inst).mean() if all_inst else None
        attn_list      = all_attn if return_attn else None

        return logits, mean_inst_loss, attn_list


# ============================================================
# CLAM-MB（Multi-Branch）：每类独立 Attention 分支
# ============================================================
class CLAM_MB(nn.Module):
    """
    CLAM Multi-Branch (CLAM-MB)。

    与 CLAM-SB 的唯一区别：
      SB 只有一套共享 attention，所有类别使用同一个 Bag embedding。
      MB 为每个类别 c 独立学习一套 attention_net_c，
         生成各自的 Bag embedding M_c，再用各自的 classifier_c(M_c) 输出 logit_c。

    优势：对于病理上差异大的多类别任务（TCMR vs ABMR vs Mixed），
         MB 能让每个类别的 attention 专注于该类的鉴别性形态区域，
         而不是被迫在同一 attention map 上兼顾所有类别。
    """
    def __init__(
        self,
        input_dim:   int   = 1536,
        hidden_dim:  int   = 512,
        attn_dim:    int   = 256,
        num_classes: int   = 4,
        k_sample:    int   = 8,
        dropout:     float = 0.25,
    ):
        super().__init__()
        self.k_sample    = k_sample
        self.num_classes = num_classes

        # 共享的 instance embedding（特征提取）
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # 每类独立的 Gated Attention
        self.attention_nets = nn.ModuleList([
            AttnNetGated(hidden_dim, attn_dim, dropout)
            for _ in range(num_classes)
        ])

        # 每类独立的分类器（输出该类的 logit 标量）
        self.classifiers = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(num_classes)
        ])

        # 实例级二分类器（每类一个，用于 instance loss）
        self.instance_classifiers = nn.ModuleList([
            nn.Linear(hidden_dim, 2) for _ in range(num_classes)
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_single(
        self,
        H:           torch.Tensor,
        label:       torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """
        处理单个 WSI。
        H: [N, input_dim]
        返回: logits [num_classes], inst_loss, attn_list (list of [N] per class)
        """
        h = self.feature_extractor(H)   # [N, hidden_dim]

        logits_per_class = []
        attn_per_class   = []
        inst_loss_total  = torch.tensor(0.0, device=h.device)
        n_inst_terms     = 0

        for c in range(self.num_classes):
            # 类别 c 独立的 attention
            raw_A_c = self.attention_nets[c](h)                        # [N, 1]
            A_c     = torch.softmax(raw_A_c, dim=0).squeeze(1)         # [N]

            # 类别 c 的 bag embedding
            M_c = torch.sum(A_c.unsqueeze(1) * h, dim=0)               # [hidden_dim]

            # 类别 c 的 logit（标量）
            logits_per_class.append(self.classifiers[c](M_c).squeeze(0))

            if return_attn:
                attn_per_class.append(A_c.detach())

            # Instance loss：用类别 c 的 attention A_c 选正负实例
            if label is not None:
                il = self._instance_loss_for_class(h, A_c, label, c)
                inst_loss_total = inst_loss_total + il
                n_inst_terms   += 1

        logits    = torch.stack(logits_per_class, dim=0)   # [num_classes]
        inst_loss = inst_loss_total / max(n_inst_terms, 1) if label is not None else None
        attn_out  = attn_per_class if return_attn else None

        return logits, inst_loss, attn_out

    def _instance_loss_for_class(
        self, h: torch.Tensor, A_c: torch.Tensor,
        label: torch.Tensor, c: int
    ) -> torch.Tensor:
        """
        用类别 c 的 attention A_c 选取正/负实例，计算该类的实例损失。
        若 patch 数不足，返回 0。
        """
        device    = h.device
        n_patches = h.size(0)
        k         = min(self.k_sample, n_patches // 2)
        if k < 1:
            return torch.tensor(0.0, device=device)

        inst_clf = self.instance_classifiers[c]

        if label.item() == c:
            topk_idx    = torch.topk(A_c, k, largest=True).indices
            bottomk_idx = torch.topk(A_c, k, largest=False).indices
            loss = (
                F.cross_entropy(inst_clf(h[topk_idx]),
                                torch.ones(k, dtype=torch.long, device=device))
                + F.cross_entropy(inst_clf(h[bottomk_idx]),
                                  torch.zeros(k, dtype=torch.long, device=device))
            ) / 2.0
        else:
            perm = torch.randperm(n_patches, device=device)[:k]
            loss = F.cross_entropy(inst_clf(h[perm]),
                                   torch.zeros(k, dtype=torch.long, device=device))
        return loss

    def forward(
        self,
        features_list: list,
        labels:        torch.Tensor | None = None,
        return_attn:   bool = False,
    ):
        all_logits, all_inst, all_attn = [], [], []

        for i, H in enumerate(features_list):
            lbl = labels[i] if labels is not None else None
            logit, inst_loss, attn = self.forward_single(
                H, label=lbl, return_attn=return_attn)
            all_logits.append(logit)
            if inst_loss is not None:
                all_inst.append(inst_loss)
            if attn is not None:
                # 取每类 attention 的均值作为综合可解释性输出
                all_attn.append(torch.stack(attn, dim=0).mean(dim=0).detach())

        logits         = torch.stack(all_logits, dim=0)
        mean_inst_loss = torch.stack(all_inst).mean() if all_inst else None
        attn_list      = all_attn if return_attn else None
        return logits, mean_inst_loss, attn_list


# ============================================================
# 训练 / 评估
# ============================================================
def train_one_epoch(model, loader, optimizer, device, epoch, total_epochs):
    """
    训练一个 epoch，同时在 forward pass 中收集 logits / labels，
    epoch 结束后直接计算训练指标，避免再次遍历 train_loader。
    返回：(avg_loss, tr_probs, tr_preds, tr_labels)
    """
    model.train()
    total_loss    = 0.0
    total_samples = 0
    n_batches     = len(loader)
    t0            = time.time()

    # 直接在训练过程中收集，无需第二遍遍历
    all_probs:  list[np.ndarray] = []
    all_preds:  list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for batch_idx, (features_list, labels) in enumerate(loader, 1):
        features_list = [f.to(device) for f in features_list]
        labels        = labels.to(device)

        optimizer.zero_grad()

        logits, inst_loss, _ = model(features_list, labels=labels)

        bag_loss = F.cross_entropy(logits, labels)
        loss     = bag_loss + INST_LOSS_W * inst_loss if inst_loss is not None else bag_loss

        # NaN 检测：跳过异常 batch，不让 NaN 污染模型权重
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n  [警告] Epoch {epoch} Batch {batch_idx}: loss={loss.item():.4f}，跳过本批次")
            optimizer.zero_grad()
            continue

        loss.backward()
        # 梯度裁剪，防止梯度爆炸引发 NaN
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss    += loss.item() * len(labels)
        total_samples += len(labels)

        # 收集本批次预测（detach，不参与计算图）
        with torch.no_grad():
            all_probs.append(F.softmax(logits.detach(), dim=1).cpu().numpy())
            all_preds.append(logits.detach().argmax(dim=1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        elapsed = time.time() - t0
        print(f"\r  [Epoch {epoch:3d}/{total_epochs}] "
              f"Batch {batch_idx:3d}/{n_batches} | "
              f"Loss={loss.item():.4f} "
              f"(bag={bag_loss.item():.4f}"
              f"{f' inst={inst_loss.item():.4f}' if inst_loss is not None else ''}) | "
              f"Avg={total_loss/total_samples if total_samples > 0 else 0.0:.4f} | "
              f"{elapsed:.1f}s",
              end='', flush=True)

    print()
    avg_loss = total_loss / total_samples if total_samples > 0 else float('nan')
    tr_probs  = np.concatenate(all_probs,  axis=0) if all_probs  else np.empty((0, NUM_CLASSES))
    tr_preds  = np.concatenate(all_preds,  axis=0) if all_preds  else np.empty(0, dtype=int)
    tr_labels = np.concatenate(all_labels, axis=0) if all_labels else np.empty(0, dtype=int)
    return avg_loss, tr_probs, tr_preds, tr_labels


@torch.no_grad()
def evaluate(model, loader, device, return_attn=False):
    """
    返回 (probs, preds, true_labels[, attn_dict])
    attn_dict: {wsi_id: attn_weights} (return_attn=True 时)
    """
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    attn_dict = {}

    for features_list, labels in loader:
        features_list = [f.to(device) for f in features_list]

        logits, _, attn_list = model(
            features_list, labels=None, return_attn=return_attn)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()

        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels.numpy())

        if return_attn and attn_list is not None:
            for i, attn in enumerate(attn_list):
                attn_dict[len(attn_dict)] = attn.cpu().numpy()

    result = (
        np.concatenate(all_probs,  axis=0),
        np.concatenate(all_preds,  axis=0),
        np.concatenate(all_labels, axis=0),
    )
    return (*result, attn_dict) if return_attn else result


def compute_metrics(labels, preds, probs):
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


# ============================================================
# 可视化
# ============================================================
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
    ax.set_title(f'CLAM-SB Confusion Matrix – Fold {fold}', fontsize=12)
    thresh = cm.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=12,
                    color='white' if cm[i, j] > thresh else 'black')
    plt.tight_layout()
    path = os.path.join(output_dir, f'confusion_matrix_fold{fold}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  混淆矩阵已保存：{path}")


def save_training_curves(history: dict, output_dir: str, fold: int):
    epochs = history['epoch']
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    fig.suptitle(f'CLAM-SB Train Curves – Fold {fold}  (Test evaluated once at end)',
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
        ax.plot(epochs, vals, color='seagreen', linewidth=1.5)
        ax.scatter(epochs[-1], vals[-1], color='seagreen', zorder=5, s=50)
        ax.annotate(f"{vals[-1]:.3f}", (epochs[-1], vals[-1]),
                    textcoords='offset points', xytext=(-20, 6), fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, f'training_curves_fold{fold}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  训练曲线已保存：{path}")


def save_attention_heatmap(attn_dict: dict, wsi_ids: list, output_dir: str, fold: int):
    """
    保存 top-20 WSI 的 attention 分布直方图（patch 级可解释性）。
    attn_dict: {index: np.array [N]}
    """
    attn_dir = os.path.join(output_dir, f'attention_fold{fold}')
    os.makedirs(attn_dir, exist_ok=True)

    # 只可视化前 20 个 test WSI
    n_show = min(20, len(wsi_ids))
    for idx in range(n_show):
        if idx not in attn_dict:
            continue
        attn  = attn_dict[idx]
        wsi_id = wsi_ids[idx]

        fig, ax = plt.subplots(figsize=(8, 3))
        ax.bar(range(len(attn)), np.sort(attn)[::-1], color='steelblue', width=1.0)
        ax.set_xlabel('Patch rank (by attention)')
        ax.set_ylabel('Attention weight')
        ax.set_title(f'CLAM Attention – WSI {wsi_id}')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(attn_dir, f'{wsi_id}_attn.png'),
                    dpi=100, bbox_inches='tight')
        plt.close(fig)

    print(f"  Attention 可视化已保存：{attn_dir}/ （{n_show} 个 WSI）")


# ============================================================
# Main：5折交叉验证
# ============================================================
def main():
    _seed_everything(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"{'='*60}")
    print("CLAM-MB WSI 五分类 – 5折交叉验证")
    print(f"{'='*60}")
    print(f"  设备          : {device}")
    if device.type == 'cuda':
        print(f"  GPU           : {torch.cuda.get_device_name(0)}")
        print(f"  显存总量      : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"  输出目录      : {OUTPUT_DIR}")
    print(f"  Epochs        : {EPOCHS}")
    print(f"  Batch Size    : {BATCH_SIZE}")
    print(f"  LR            : {LR}")
    print(f"  hidden_dim    : {HIDDEN_DIM}  attn_dim={ATTN_DIM}")
    print(f"  K_sample      : {K_SAMPLE}  inst_loss_w={INST_LOSS_W}")
    print(f"  num_classes   : {NUM_CLASSES}")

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
            dist    = {c: 0 for c in CLASS_NAMES}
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
        g.manual_seed(RANDOM_SEED + fold)   # 每折不同 seed，但仍可复现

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
        model = CLAM_MB(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            attn_dim=ATTN_DIM,
            num_classes=NUM_CLASSES,
            k_sample=K_SAMPLE,
            dropout=DROPOUT,
        ).to(device)

        optimizer    = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n  CLAM-MB 可训练参数量：{total_params:,}")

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
        print(f"  训练指标直接从当前 epoch forward pass 收集，不再二次遍历 train loader")
        print(f"  {'─'*65}")
        header = (f"  {'Epoch':>5}  {'Loss':>8}  "
                  f"{'Tr_Acc':>6} {'Tr_BA':>6} {'Tr_F1':>6} {'Tr_AUC':>7}  {'Time':>5}")
        print(header)
        print(f"  {'─'*65}")

        epoch_start = time.time()

        for epoch in range(1, EPOCHS + 1):
            t_ep = time.time()

            train_loss, tr_probs, tr_preds, tr_labels = train_one_epoch(
                model, train_loader, optimizer, device, epoch, EPOCHS)
            tr_acc, tr_ba, tr_f1, tr_auc, _ = compute_metrics(tr_labels, tr_preds, tr_probs)

            ep_time = time.time() - t_ep

            history['epoch'].append(epoch)
            history['train_loss'].append(train_loss)
            history['train_acc'].append(tr_acc)
            history['train_ba'].append(tr_ba)
            history['train_f1'].append(tr_f1)
            history['train_auc'].append(tr_auc)

            print(f"  {epoch:5d}  {train_loss:8.4f}  "
                  f"{tr_acc:6.4f} {tr_ba:6.4f} {tr_f1:6.4f} {tr_auc:7.4f}  "
                  f"{ep_time:4.1f}s")

        fold_train_time = time.time() - epoch_start
        print(f"  {'─'*65}")
        print(f"\n  训练完成，总耗时：{fold_train_time/60:.1f} min  "
              f"(平均 {fold_train_time/EPOCHS:.1f}s/epoch)")

        # ── 训练结束后评估 test 集（同时获取 attention 权重）
        print(f"\n  正在评估 test 集（最终 epoch={EPOCHS} 模型，含 attention 导出）...")
        test_eval_start = time.time()
        te_probs, te_preds, te_labels, attn_dict = evaluate(
            model, test_loader, device, return_attn=True)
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
            te_labels, te_preds, target_names=CLASS_NAMES,
            zero_division=0, digits=4))
        print(f"  混淆矩阵（行=真实，列=预测）:")
        header_cm = "           " + "  ".join(f"{n[:8]:>8}" for n in CLASS_NAMES)
        print(header_cm)
        for i, row in enumerate(cm):
            print(f"  {CLASS_NAMES[i][:10]:<10} " +
                  "  ".join(f"{v:>8d}" for v in row))

        # ── 每折保存
        save_confusion_matrix(cm, fold, OUTPUT_DIR)
        save_training_curves(history, OUTPUT_DIR, fold)

        test_wsi_ids = [s[0] for s in test_ds.samples]
        save_attention_heatmap(attn_dict, test_wsi_ids, OUTPUT_DIR, fold)

        model_path = os.path.join(OUTPUT_DIR, f'clam_mb_fold{fold}.pth')
        torch.save(model.state_dict(), model_path)
        print(f"  模型已保存：{model_path}")

        hist_df = pd.DataFrame(history)
        hist_df.to_csv(
            os.path.join(OUTPUT_DIR, f'training_history_fold{fold}.csv'), index=False)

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
