#!/usr/bin/env python3
"""
Step 1: 结构预测 - 基于检索与加权 majority vote（带阈值过滤 + 类别权重版本）

对待预测 patch 进行结构预测：
1. 加载 teacher embedding 库
2. 对每个待预测 patch 做 Top-20 最近邻检索 (cosine similarity)
3. 阈值过滤：只保留相似度 >= threshold 的邻居
4. 加权 majority vote（相似度 × 置信度 × 类别权重）
5. 如果没有邻居超过阈值，丢弃该 patch

结构类别:
    1 = Arteriole（小动脉）
    2 = glomerulus（肾小球）
    3 = ptc（肾小管周围毛细血管）
    4 = renal tubule（肾小管）

类别权重（来自网格搜索最优结果）:
    Arteriole: 2.5
    Glomerulus: 1.0
    PTC: 8.0
    Renal_Tubule: 0.5
"""

import os
import re
import numpy as np
from glob import glob
from tqdm import tqdm
try:
    import faiss
except ImportError:
    faiss = None
import argparse


# ================================
# 配置参数
# ================================
TEACHER_DIR = "data/teacher_features"
QUERY_BASE_DIR = "data/query_features"
OUTPUT_DIR_BASE = "results/structure_predictions"  # 基础目录名，阈值会动态添加

TOP_K = 20  # Top-K 最近邻
EMBEDDING_DIM = 1536

# 结构标签映射
STRUCTURE_NAMES = {
    1: "arteriole",
    2: "glomerulus", 
    3: "ptc",
    4: "renal_tubule"
}

# 类别权重（来自网格搜索最优结果）
CLASS_WEIGHTS = {
    1: 2.0,   # Arteriole - 数量少，提高权重
    2: 0.8,   # Glomerulus - 基准权重
    3: 7.5,   # PTC - 召回率最低，大幅提高权重
    4: 0.4    # Renal_Tubule - 数量最多，降低权重
}


def parse_teacher_filename(filename):
    """
    解析 teacher 文件名，提取 patientID, structureLabel, prob
    格式: {patientID}_{structureLabel}_{prob}.npz
    """
    basename = os.path.basename(filename)
    name = basename.replace('.npz', '')
    
    # 使用正则匹配: patientID_label_prob
    match = re.match(r'^(.+?)_(\d)_(\d+\.\d+)$', name)
    if match:
        patient_id = match.group(1)
        structure_label = int(match.group(2))
        prob = float(match.group(3))
        return patient_id, structure_label, prob
    else:
        raise ValueError(f"无法解析文件名: {filename}")


def parse_query_filename(filename):
    """
    解析 query 文件名，提取 patientID 和坐标
    格式: {patientID}_x{col}_y{row}.npz
    或: {patientID}_x{col}_y{row}_{augment}.npz (数据增强版本)
    augment 可以是: rot90, rot180, rot270, flip_h, flip_v 等
    """
    basename = os.path.basename(filename)
    name = basename.replace('.npz', '')
    
    # 尝试匹配带增强后缀的格式: patientID_x{col}_y{row}_{augment}
    match = re.match(r'^(.+?)_x(\d+)_y(\d+)_(.+)$', name)
    if match:
        patient_id = match.group(1)
        x = int(match.group(2))
        y = int(match.group(3))
        augment = match.group(4)
        return patient_id, (x, y), augment
    
    # 尝试匹配原始格式: patientID_x{col}_y{row}
    match = re.match(r'^(.+?)_x(\d+)_y(\d+)$', name)
    if match:
        patient_id = match.group(1)
        x = int(match.group(2))
        y = int(match.group(3))
        return patient_id, (x, y), None
    
    raise ValueError(f"无法解析文件名: {filename}")


def load_teacher_embeddings():
    """
    加载所有 teacher embeddings 及其元信息
    
    Returns:
        embeddings: numpy array of shape (N, 1536)
        labels: numpy array of structure labels (1-4)
        probs: numpy array of confidence probabilities
    """
    print("正在加载 Teacher Embeddings...")
    
    teacher_files = glob(os.path.join(TEACHER_DIR, "*.npz"))
    print(f"找到 {len(teacher_files)} 个 teacher 文件")
    
    embeddings = []
    labels = []
    probs = []
    
    for f in tqdm(teacher_files, desc="加载 Teacher"):
        try:
            _, structure_label, prob = parse_teacher_filename(f)
            
            # 只使用 label 1-4，忽略 background (label=0)
            if structure_label not in [1, 2, 3, 4]:
                continue
                
            data = np.load(f)
            feat = data['arr_0'].astype(np.float32)
            
            embeddings.append(feat)
            labels.append(structure_label)
            probs.append(prob)
            
        except Exception as e:
            print(f"警告: 加载文件失败 {f}: {e}")
            continue
    
    embeddings = np.array(embeddings, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    probs = np.array(probs, dtype=np.float32)
    
    print(f"成功加载 {len(embeddings)} 个 teacher embeddings")
    print(f"各结构数量统计:")
    for l in [1, 2, 3, 4]:
        count = np.sum(labels == l)
        print(f"  {STRUCTURE_NAMES[l]} (label={l}): {count}")
    
    return embeddings, labels, probs


def build_faiss_index(embeddings, use_gpu=True):
    """
    构建 FAISS 索引用于快速检索
    使用 Inner Product (cosine similarity on normalized vectors)
    """
    print("正在构建 FAISS 索引...")
    
    # 归一化 embeddings 以使用 cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings_normalized = embeddings / (norms + 1e-8)
    embeddings_normalized = embeddings_normalized.astype(np.float32)
    
    # 使用 Inner Product 索引 (等价于归一化后的 cosine similarity)
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    
    # 尝试使用 GPU
    if use_gpu:
        try:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            print("使用 GPU 加速 FAISS")
        except Exception as e:
            print(f"GPU 不可用，使用 CPU: {e}")
    
    index.add(embeddings_normalized)
    print(f"索引构建完成，包含 {index.ntotal} 个向量")
    
    return index, embeddings_normalized


def weighted_majority_vote(similarities, neighbor_labels, neighbor_probs, class_weights):
    """
    加权 majority vote（带类别权重）
    
    Args:
        similarities: 有效邻居的相似度 (cosine similarity)
        neighbor_labels: 有效邻居的结构标签
        neighbor_probs: 有效邻居的置信概率
        class_weights: 类别权重字典 {1: w1, 2: w2, 3: w3, 4: w4}
    
    Returns:
        structure_pred: 预测的结构类别 (1-4)
        structure_prob: 长度为4的概率向量 [P(1), P(2), P(3), P(4)]
    """
    # 计算每个类别的加权分数
    scores = np.zeros(4, dtype=np.float32)  # 对应 label 1, 2, 3, 4
    
    for i in range(len(similarities)):
        w_sim = max(similarities[i], 0)  # 相似度权重，确保非负
        w_prob = neighbor_probs[i]  # teacher 结构置信度权重
        w = w_sim * w_prob  # 基础权重
        
        label = neighbor_labels[i]
        if 1 <= label <= 4:
            scores[label - 1] += w * class_weights[label]  # 乘以类别权重
    
    total_score = scores.sum()
    
    if total_score > 0:
        # 正常情况：计算概率分布
        structure_prob = scores / total_score
        structure_pred = np.argmax(scores) + 1  # 转换为 1-4
    else:
        # 异常情况：退化为第一个邻居的 structureLabel
        structure_pred = int(neighbor_labels[0])
        structure_prob = np.zeros(4, dtype=np.float32)
        if 1 <= structure_pred <= 4:
            structure_prob[structure_pred - 1] = 1.0
    
    return structure_pred, structure_prob


def process_split(split_name, index, teacher_labels, teacher_probs, 
                  output_dir, similarity_threshold=0.6, batch_size=1000):
    """
    处理单个 split 目录（带阈值过滤）
    
    Args:
        split_name: split 目录名
        index: FAISS 索引
        teacher_labels: teacher 标签数组
        teacher_probs: teacher 置信度数组
        output_dir: 输出目录
        similarity_threshold: 相似度阈值，低于此值的邻居不参与投票
        batch_size: 批处理大小
    
    Returns:
        stats: 统计信息字典
    """
    split_dir = os.path.join(QUERY_BASE_DIR, split_name)
    output_subdir = os.path.join(output_dir, split_name)
    
    if not os.path.exists(split_dir):
        print(f"警告: 目录不存在 {split_dir}")
        return {'total': 0, 'kept': 0, 'discarded': 0}
    
    os.makedirs(output_subdir, exist_ok=True)
    
    # 获取所有 query 文件
    query_files = glob(os.path.join(split_dir, "*.npz"))
    print(f"\n处理 {split_name}: {len(query_files)} 个文件")
    
    if len(query_files) == 0:
        return {'total': 0, 'kept': 0, 'discarded': 0}
    
    # 统计信息
    total_count = 0
    kept_count = 0
    discarded_count = 0
    
    # 各类别统计
    class_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    
    # 分批处理
    for i in tqdm(range(0, len(query_files), batch_size), desc=split_name):
        batch_files = query_files[i:i + batch_size]
        
        for query_file in batch_files:
            total_count += 1
            
            try:
                # 解析文件名
                patient_id, patch_coord, augment = parse_query_filename(query_file)
                
                # 加载 query embedding
                data = np.load(query_file)
                feat = data['arr_0'].astype(np.float32)
                
                # 归一化
                feat_norm = feat / (np.linalg.norm(feat) + 1e-8)
                feat_norm = feat_norm.reshape(1, -1)
                
                # Top-K 检索
                similarities, indices = index.search(feat_norm, TOP_K)
                similarities = similarities[0]
                indices = indices[0]
                
                # ============================================
                # 阈值过滤：只保留相似度 >= threshold 的邻居
                # ============================================
                mask = similarities >= similarity_threshold
                valid_similarities = similarities[mask]
                valid_indices = indices[mask]
                
                # 如果没有邻居超过阈值，丢弃这个 patch
                if len(valid_similarities) == 0:
                    discarded_count += 1
                    continue
                
                # 获取有效邻居的标签和概率
                valid_labels = teacher_labels[valid_indices]
                valid_probs = teacher_probs[valid_indices]
                
                # 加权 majority vote（只用有效邻居，带类别权重）
                structure_pred, structure_prob = weighted_majority_vote(
                    valid_similarities, valid_labels, valid_probs, CLASS_WEIGHTS
                )
                
                # 更新统计
                kept_count += 1
                class_counts[structure_pred] += 1
                
                # 保存结果（保留原始文件名格式）
                if augment:
                    output_filename = f"{patient_id}_x{patch_coord[0]}_y{patch_coord[1]}_{augment}.npz"
                else:
                    output_filename = f"{patient_id}_x{patch_coord[0]}_y{patch_coord[1]}.npz"
                output_path = os.path.join(output_subdir, output_filename)
                
                np.savez(
                    output_path,
                    feat=feat,
                    structure_pred=structure_pred,
                    structure_prob=structure_prob,
                    patient_id=patient_id,
                    patch_coordinate=np.array(patch_coord),
                    augment=augment if augment else "",  # 保存增强类型
                    num_valid_neighbors=len(valid_similarities),  # 新增：有效邻居数量
                    max_similarity=float(valid_similarities[0])   # 新增：最高相似度
                )
                
            except Exception as e:
                print(f"警告: 处理文件失败 {query_file}: {e}")
                discarded_count += 1
                continue
    
    # 打印统计信息
    print(f"\n{split_name} 统计:")
    print(f"  总数: {total_count}")
    print(f"  保留: {kept_count} ({100*kept_count/max(total_count,1):.1f}%)")
    print(f"  丢弃: {discarded_count} ({100*discarded_count/max(total_count,1):.1f}%)")
    print(f"  各类别分布:")
    for label, count in class_counts.items():
        print(f"    {STRUCTURE_NAMES[label]}: {count}")
    
    return {
        'total': total_count,
        'kept': kept_count,
        'discarded': discarded_count,
        'class_counts': class_counts
    }


def main():
    parser = argparse.ArgumentParser(description='结构预测 - 基于检索与加权 majority vote（带阈值过滤）')
    parser.add_argument('--use-gpu', action='store_true', default=True,
                        help='使用 GPU 加速 FAISS (默认开启)')
    parser.add_argument('--no-gpu', dest='use_gpu', action='store_false',
                        help='禁用 GPU')
    parser.add_argument('--batch-size', type=int, default=1000,
                        help='批处理大小 (默认 1000)')
    parser.add_argument('--similarity-threshold', type=float, default=0.6,
                        help='相似度阈值，低于此值的邻居不参与投票，如果没有邻居超过阈值则丢弃 (默认 0.6)')
    parser.add_argument('--splits', type=str, nargs='+', 
                        default=['split_01', 'split_02', 'split_03', 'split_04',
                                'split_05', 'split_06', 'split_07', 'split_08'],
                        help='要处理的 split 目录列表')
    args = parser.parse_args()
    
    # 根据阈值动态生成输出目录名
    threshold_str = f"{args.similarity_threshold:.2f}".replace('.', '_')
    OUTPUT_DIR = f"{OUTPUT_DIR_BASE}_{threshold_str}/"
    
    print("=" * 60)
    print("结构预测 Pipeline - Step 1 (带阈值过滤 + 类别权重版本)")
    print("基于 Embedding 检索与加权 Majority Vote")
    print("=" * 60)
    print(f"\nTeacher 数据目录: {TEACHER_DIR}")
    print(f"Query 数据目录: {QUERY_BASE_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"Top-K: {TOP_K}")
    print(f"相似度阈值: {args.similarity_threshold}")
    print(f"类别权重: Art={CLASS_WEIGHTS[1]}, Glo={CLASS_WEIGHTS[2]}, PTC={CLASS_WEIGHTS[3]}, Tub={CLASS_WEIGHTS[4]}")
    print(f"使用 GPU: {args.use_gpu}")
    print()
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Step 1: 加载 Teacher Embeddings
    teacher_embeddings, teacher_labels, teacher_probs = load_teacher_embeddings()
    
    # Step 2: 构建 FAISS 索引
    index, _ = build_faiss_index(teacher_embeddings, use_gpu=args.use_gpu)
    
    # Step 3: 处理每个 split
    total_stats = {
        'total': 0,
        'kept': 0,
        'discarded': 0,
        'class_counts': {1: 0, 2: 0, 3: 0, 4: 0}
    }
    
    for split_name in args.splits:
        stats = process_split(
            split_name, 
            index, 
            teacher_labels, 
            teacher_probs,
            output_dir=OUTPUT_DIR,
            similarity_threshold=args.similarity_threshold,
            batch_size=args.batch_size
        )
        
        # 累加统计
        total_stats['total'] += stats['total']
        total_stats['kept'] += stats['kept']
        total_stats['discarded'] += stats['discarded']
        if 'class_counts' in stats:
            for label, count in stats['class_counts'].items():
                total_stats['class_counts'][label] += count
    
    # 打印总体统计
    print("\n" + "=" * 60)
    print("总体统计")
    print("=" * 60)
    print(f"总处理数量: {total_stats['total']}")
    print(f"保留数量: {total_stats['kept']} ({100*total_stats['kept']/max(total_stats['total'],1):.1f}%)")
    print(f"丢弃数量: {total_stats['discarded']} ({100*total_stats['discarded']/max(total_stats['total'],1):.1f}%)")
    print(f"\n各类别分布:")
    for label, count in total_stats['class_counts'].items():
        pct = 100 * count / max(total_stats['kept'], 1)
        print(f"  {STRUCTURE_NAMES[label]}: {count} ({pct:.1f}%)")
    
    print("\n" + "=" * 60)
    print("结构预测完成!")
    print(f"结果保存在: {OUTPUT_DIR}")
    print("=" * 60)
    
    # 保存统计信息到文件
    stats_file = os.path.join(OUTPUT_DIR, "processing_stats.txt")
    with open(stats_file, 'w') as f:
        f.write(f"相似度阈值: {args.similarity_threshold}\n")
        f.write(f"Top-K: {TOP_K}\n")
        f.write(f"类别权重: Art={CLASS_WEIGHTS[1]}, Glo={CLASS_WEIGHTS[2]}, PTC={CLASS_WEIGHTS[3]}, Tub={CLASS_WEIGHTS[4]}\n")
        f.write(f"总处理数量: {total_stats['total']}\n")
        f.write(f"保留数量: {total_stats['kept']} ({100*total_stats['kept']/max(total_stats['total'],1):.1f}%)\n")
        f.write(f"丢弃数量: {total_stats['discarded']} ({100*total_stats['discarded']/max(total_stats['total'],1):.1f}%)\n")
        f.write(f"\n各类别分布:\n")
        for label, count in total_stats['class_counts'].items():
            pct = 100 * count / max(total_stats['kept'], 1)
            f.write(f"  {STRUCTURE_NAMES[label]}: {count} ({pct:.1f}%)\n")
    print(f"统计信息已保存到: {stats_file}")


if __name__ == "__main__":
    main()

