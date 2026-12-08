"""Dependency-light binary metrics used during training and validation."""

from __future__ import annotations

import numpy as np


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-values))


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = int(np.sum(labels == 1))
    negative = int(np.sum(labels == 0))
    if positive == 0 or negative == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    begin = 0
    while begin < len(scores):
        end = begin + 1
        while end < len(scores) and scores[order[end]] == scores[order[begin]]:
            end += 1
        ranks[order[begin:end]] = 0.5 * (begin + 1 + end)
        begin = end
    return float((ranks[labels == 1].sum() - positive * (positive + 1) / 2) / (positive * negative))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = int(labels.sum())
    if positive == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    ordered = labels[order]
    precision = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    return float(np.sum(precision * ordered) / positive)


def threshold_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    predicted = np.asarray(probabilities) >= float(threshold)
    truth = labels == 1
    tp = int(np.sum(predicted & truth))
    tn = int(np.sum(~predicted & ~truth))
    fp = int(np.sum(predicted & ~truth))
    fn = int(np.sum(~predicted & truth))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "threshold": float(threshold),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision,
        "recall": recall,
        "specificity": tn / max(1, tn + fp),
        "accuracy": (tp + tn) / max(1, len(labels)),
        "f1": 2.0 * precision * recall / max(1e-12, precision + recall),
    }


def best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    candidates = np.unique(np.concatenate((
        np.asarray([0.0, 0.5, 1.0]),
        np.asarray(probabilities, dtype=np.float64),
    )))
    best = None
    for threshold in candidates:
        current = threshold_metrics(labels, probabilities, float(threshold))
        key = (current["f1"], current["specificity"], -abs(float(threshold) - 0.5))
        if best is None or key > best[0]:
            best = (key, current)
    return best[1]


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float | None = None) -> dict:
    result = {
        "count": int(len(labels)),
        "positive_count": int(np.sum(np.asarray(labels) == 1)),
        "negative_count": int(np.sum(np.asarray(labels) == 0)),
        "roc_auc": roc_auc(labels, probabilities),
        "average_precision": average_precision(labels, probabilities),
    }
    result.update(
        best_f1_threshold(labels, probabilities)
        if threshold is None else threshold_metrics(labels, probabilities, threshold)
    )
    return result
