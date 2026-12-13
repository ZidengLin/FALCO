"""Metric implementations used by the shared evaluation stack.

Design rules
------------
* Every metric that is reported as a rate also reports its numerator and
  denominator. A missing prediction never enters a denominator.
* A cosine similarity is never called an accuracy.
* Threshold-dependent metrics (EER, TAR@FAR) are computed from labelled
  genuine/impostor score lists and the threshold is returned alongside them.

Only ``numpy`` is required. ``scikit-learn`` is used by the classifier module,
not here.
"""

from __future__ import annotations

import math

import numpy as np

Z_95 = 1.959963984540054


# --------------------------------------------------------------------------- #
# Counting
# --------------------------------------------------------------------------- #
def ratio(numerator: int, denominator: int) -> dict:
    """Return a rate with its raw counts (``None`` when the denominator is 0)."""
    numerator = int(numerator)
    denominator = int(denominator)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": (numerator / denominator) if denominator else None,
    }


def wilson_interval(numerator: int, denominator: int, z: float = Z_95) -> dict:
    """Wilson score interval; behaves sanely for small counts and 0/1 rates."""
    n = int(denominator)
    k = int(numerator)
    if n == 0:
        return {"low": None, "high": None}
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return {"low": max(0.0, centre - margin), "high": min(1.0, centre + margin)}


def rate_with_ci(numerator: int, denominator: int) -> dict:
    out = ratio(numerator, denominator)
    out.update(wilson_interval(numerator, denominator))
    return out


def accuracy_from_correct(correct: int, total: int) -> dict:
    return rate_with_ci(correct, total)


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def confusion_matrix(y_true, y_pred, labels) -> np.ndarray:
    """Rows are ground truth, columns are predictions, ordered by ``labels``."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        matrix[index[truth], index[pred]] += 1
    return matrix


def per_class_recall(y_true, y_pred, labels) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels)
    out = {}
    for i, label in enumerate(labels):
        support = int(matrix[i].sum())
        correct = int(matrix[i, i])
        out[str(label)] = {"support": support, "correct": correct, "recall": (correct / support) if support else None}
    return out


def macro_f1(y_true, y_pred, labels) -> dict:
    """Macro-averaged F1 with a per-class breakdown."""
    matrix = confusion_matrix(y_true, y_pred, labels)
    per_class = {}
    f1_scores = []
    for i, label in enumerate(labels):
        tp = float(matrix[i, i])
        fp = float(matrix[:, i].sum() - tp)
        fn = float(matrix[i, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        support = int(matrix[i, :].sum())
        per_class[str(label)] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if support:
            f1_scores.append(f1)
    return {
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else None,
        "per_class": per_class,
        "n_classes_with_support": len(f1_scores),
    }


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    """Top-1 confidence ECE (probability calibration of the predicted class)."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be [n, n_classes]")
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = (prediction == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for low, high in zip(edges[:-1], edges[1:]):
        if high == 1.0:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        count = int(mask.sum())
        if not count:
            continue
        acc = float(correct[mask].mean())
        mean_conf = float(confidence[mask].mean())
        ece += count / len(confidence) * abs(acc - mean_conf)
        bins.append({"low": float(low), "high": float(high), "count": count, "accuracy": acc, "confidence": mean_conf})
    return {"ece": float(ece), "n_bins": n_bins, "bins": bins}


# --------------------------------------------------------------------------- #
# Verification (open-set) scores
# --------------------------------------------------------------------------- #
def roc_auc(positive_scores, negative_scores) -> float | None:
    """AUC that a genuine pair scores above an impostor pair (Mann-Whitney)."""
    pos = np.asarray(positive_scores, dtype=np.float64)
    neg = np.asarray(negative_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return None
    # Average ranks handle ties correctly.
    combined = np.concatenate([pos, neg])
    order = combined.argsort(kind="mergesort")
    ranks = np.empty(len(combined), dtype=np.float64)
    ranks[order] = np.arange(1, len(combined) + 1, dtype=np.float64)
    # Correct ranks for ties.
    sorted_vals = combined[order]
    start = 0
    while start < len(sorted_vals):
        end = start + 1
        while end < len(sorted_vals) and sorted_vals[end] == sorted_vals[start]:
            end += 1
        if end - start > 1:
            avg = (start + 1 + end) / 2.0
            ranks[order[start:end]] = avg
        start = end
    rank_sum = ranks[: pos.size].sum()
    return float((rank_sum - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def _far_frr(genuine: np.ndarray, impostor: np.ndarray, thresholds: np.ndarray):
    """Vectorised FAR/FRR at many thresholds (score >= t accepts a pair).

    ``searchsorted`` keeps this O(T log n) instead of O(T * n); with a few
    hundred test images the naive version would evaluate tens of thousands of
    thresholds against tens of thousands of pairs.
    """
    genuine_sorted = np.sort(genuine)
    impostor_sorted = np.sort(impostor)
    far = (impostor.size - np.searchsorted(impostor_sorted, thresholds, side="left")) / impostor.size
    frr = np.searchsorted(genuine_sorted, thresholds, side="left") / genuine.size
    return far, frr


def equal_error_rate(genuine_scores, impostor_scores) -> dict:
    """EER and its threshold (score >= threshold accepts a pair)."""
    genuine = np.asarray(genuine_scores, dtype=np.float64)
    impostor = np.asarray(impostor_scores, dtype=np.float64)
    if genuine.size == 0 or impostor.size == 0:
        return {"eer": None, "threshold": None, "far": None, "frr": None}
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    far, frr = _far_frr(genuine, impostor, thresholds)
    gap = np.abs(far - frr)
    index = int(gap.argmin())
    return {
        "eer": float((far[index] + frr[index]) / 2.0),
        "threshold": float(thresholds[index]),
        "far": float(far[index]),
        "frr": float(frr[index]),
    }


def tar_at_far(genuine_scores, impostor_scores, far_target: float) -> dict:
    """True accept rate at (or below) a target false accept rate."""
    genuine = np.asarray(genuine_scores, dtype=np.float64)
    impostor = np.asarray(impostor_scores, dtype=np.float64)
    if genuine.size == 0 or impostor.size == 0:
        return {"tar": None, "threshold": None, "far": None}
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    far, frr = _far_frr(genuine, impostor, thresholds)
    eligible = np.where(far <= far_target)[0]
    if eligible.size == 0:
        # Fall back to the strictest available operating point.
        index = int(far.argmin())
        return {"tar": float(1 - frr[index]), "threshold": float(thresholds[index]), "far": float(far[index])}
    index = int(eligible[np.argmin(frr[eligible])])
    return {"tar": float(1 - frr[index]), "threshold": float(thresholds[index]), "far": float(far[index])}


def pair_scores(embeddings: np.ndarray, labels) -> tuple[np.ndarray, np.ndarray]:
    """Split all unordered pairs into genuine (same label) and impostor scores."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels)
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be [n, d]")
    unit = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12, None)
    similarity = unit @ unit.T
    upper = np.triu_indices(len(labels), k=1)
    same = labels[upper[0]] == labels[upper[1]]
    genuine = similarity[upper][same]
    impostor = similarity[upper][~same]
    return genuine, impostor


def cosine(a, b) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return None
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return None
    return float(a @ b / denominator)


# --------------------------------------------------------------------------- #
# Paired significance
# --------------------------------------------------------------------------- #
def mcnemar_exact(original_correct, anonymous_correct) -> dict:
    """Exact McNemar test for paired identity predictions (binomial sign test).

    ``b`` = original correct / anonymous wrong, ``c`` = original wrong /
    anonymous correct. Only discordant pairs carry information.
    """
    b = 0
    c = 0
    for before, after in zip(original_correct, anonymous_correct):
        if before and not after:
            b += 1
        elif after and not before:
            c += 1
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p_value": 1.0, "note": "no discordant pairs"}
    # Two-sided exact binomial p-value, p=0.5.
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n)
    p = min(1.0, 2 * tail)
    return {"b": b, "c": c, "p_value": float(p), "note": "exact two-sided binomial test"}


def numeric_summary(values) -> dict:
    """Mean / median / std / min / max for a list that may contain ``None``."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "mean": float(np.mean(clean)),
        "median": float(np.median(clean)),
        "std": float(np.std(clean)),
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
    }
