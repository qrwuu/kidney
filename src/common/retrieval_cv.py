"""Patient-level retrieval features and cross-validation.

The reference library is built from training patients only.  For a training
query, that patient's own patches are additionally excluded from its library.
This module deliberately contains no data paths or study-specific labels.
"""

from __future__ import annotations

from collections import defaultdict

try:
    import faiss
except ImportError:  # small, transparent CPU fallback for smoke tests
    faiss = None
import numpy as np

_GPU_RESOURCES = []


class _NumpyIPIndex:
    """Minimal inner-product index used only when faiss is unavailable."""
    def add(self, features):
        self.features = np.asarray(features, dtype=np.float32)

    def search(self, queries, k):
        scores = np.asarray(queries, dtype=np.float32) @ self.features.T
        order = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, order, axis=1), order


def stratified_sample_indices(patient_indices, structure_pred, *, k_sample, seed):
    """Sample up to ``k_sample`` patches from each predicted structure."""
    rng = np.random.RandomState(seed)
    by_structure = defaultdict(list)
    for index in patient_indices:
        by_structure[int(structure_pred[index])].append(index)
    sampled = []
    for structure in (1, 2, 3, 4):
        candidates = by_structure[structure]
        if len(candidates) <= k_sample:
            sampled.extend(candidates)
        else:
            sampled.extend(rng.choice(candidates, k_sample, replace=False).tolist())
    return sampled


def _reference_indices(data, reference_patient_ids, exclude_patient_id=None):
    reference_patient_ids = set(map(str, reference_patient_ids))
    patient_ids = data["patient_ids"]
    mask = np.fromiter(
        (
            str(patient_id) in reference_patient_ids
            and str(patient_id) != str(exclude_patient_id)
            for patient_id in patient_ids
        ),
        dtype=bool,
        count=len(patient_ids),
    )
    indices = np.flatnonzero(mask)
    if not len(indices):
        raise ValueError("The fold-specific reference library is empty.")
    return indices


def _build_index(features, *, use_gpu=False):
    if faiss is None:
        if use_gpu:
            raise RuntimeError("GPU retrieval requires faiss-gpu. Install the documented dependency.")
        index = _NumpyIPIndex()
    else:
        index = faiss.IndexFlatIP(features.shape[1])
        if use_gpu and hasattr(faiss, "StandardGpuResources"):
            resources = faiss.StandardGpuResources()
            _GPU_RESOURCES.append(resources)
            index = faiss.index_cpu_to_gpu(resources, 0, index)
    index.add(features.astype(np.float32))
    return index


def _class_ratio_results(
    query_indices,
    data,
    patient_classes,
    reference_patient_ids,
    *,
    class_names,
    top_k,
    use_gpu=False,
    patient_dedup=True,
):
    """Return patch-level class ratios from a reference set fixed for a fold."""
    ref_indices = _reference_indices(data, reference_patient_ids)
    index = _build_index(data["feats_norm"][ref_indices], use_gpu=use_gpu)
    k = min(int(top_k), len(ref_indices))
    if k < 1:
        raise ValueError("top_k must be positive and the reference library non-empty.")

    _, neighbors = index.search(data["feats_norm"][query_indices].astype(np.float32), k)
    original_indices = ref_indices[neighbors]
    neighbor_patient_ids = data["patient_ids"][original_indices]
    query_structures = data["structure_pred"][query_indices]

    results = []
    for structure, patient_ids in zip(query_structures, neighbor_patient_ids):
        classes = [patient_classes.get(str(pid)) for pid in patient_ids]
        valid = [(str(pid), cls) for pid, cls in zip(patient_ids, classes) if cls in class_names]
        if patient_dedup:
            seen = {}
            for patient_id, cls in valid:
                seen.setdefault(patient_id, cls)
            class_values = list(seen.values())
        else:
            class_values = [cls for _, cls in valid]
        counts = {cls: class_values.count(cls) for cls in class_names}
        total = sum(counts.values())
        ratios = {cls: counts[cls] / total if total else 0.0 for cls in class_names}
        results.append({"structure_pred": int(structure), "class_ratios": ratios})
    return results


def aggregate_mean_std(results, *, class_names, structure_names):
    """Aggregate patch ratios into 4 x n_class x (mean, std) features."""
    values = {s: {cls: [] for cls in class_names} for s in (1, 2, 3, 4)}
    for result in results:
        for cls in class_names:
            values[result["structure_pred"]][cls].append(result["class_ratios"][cls])
    features, names = [], []
    for structure in (1, 2, 3, 4):
        for cls in class_names:
            series = values[structure][cls]
            features.extend([np.mean(series), np.std(series)] if series else [np.nan, np.nan])
            names.extend([
                f"{structure_names[structure]}_{cls}_mean",
                f"{structure_names[structure]}_{cls}_std",
            ])
    return np.asarray(features, dtype=np.float32), names


def fold_features(
    data,
    patient_classes,
    *,
    train_patient_ids,
    test_patient_ids,
    class_names,
    structure_names,
    top_k,
    k_sample,
    seed,
    use_gpu=False,
    patient_dedup=True,
    aggregate_fn=None,
):
    """Build features without exposing any test-patient label or patch to training.

    Training queries use a leave-one-patient-out library within the training
    fold. Test queries use the complete (but training-only) fold library.
    """
    patient_to_indices = data["patient_to_indices"]
    train_patient_ids = [str(pid) for pid in train_patient_ids if str(pid) in patient_to_indices]
    test_patient_ids = [str(pid) for pid in test_patient_ids if str(pid) in patient_to_indices]
    train_set = set(train_patient_ids)

    def feature_for(patient_id, reference_ids):
        query_indices = stratified_sample_indices(
            patient_to_indices[patient_id], data["structure_pred"], k_sample=k_sample, seed=seed
        )
        if not query_indices:
            return None
        # Remove the training patient's own patches; a test patient is not in
        # reference_ids, so this is a no-op for test queries.
        references = [pid for pid in reference_ids if pid != patient_id]
        results = _class_ratio_results(
            query_indices, data, patient_classes, references,
            class_names=class_names, top_k=top_k, use_gpu=use_gpu,
            patient_dedup=patient_dedup,
        )
        if aggregate_fn is not None:
            return aggregate_fn(results)
        return aggregate_mean_std(results, class_names=class_names, structure_names=structure_names)

    feature_names = None
    x_train, y_train, train_ids = [], [], []
    for patient_id in train_patient_ids:
        result = feature_for(patient_id, train_set)
        if result is None:
            continue
        features, feature_names = result
        x_train.append(features)
        y_train.append(patient_classes[patient_id])
        train_ids.append(patient_id)

    x_test, y_test, test_ids = [], [], []
    for patient_id in test_patient_ids:
        result = feature_for(patient_id, train_set)
        if result is None:
            continue
        features, feature_names = result
        x_test.append(features)
        y_test.append(patient_classes[patient_id])
        test_ids.append(patient_id)

    if not x_train or not x_test:
        raise ValueError("A fold has no usable train or test patient features.")
    return (
        np.asarray(x_train, dtype=np.float32), np.asarray(y_train), train_ids,
        np.asarray(x_test, dtype=np.float32), np.asarray(y_test), test_ids,
        feature_names,
    )
