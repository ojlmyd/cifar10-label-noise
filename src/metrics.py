"""Accuracy 与 Macro-F1。Macro-F1 对 10 个类别一视同仁，没有样本的类别记为 0。"""

from __future__ import annotations

import torch


def accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    if len(targets) == 0:
        return 0.0
    return float((predictions == targets).sum().item() / len(targets))


def macro_f1(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int = 10) -> float:
    scores = []
    for class_id in range(num_classes):
        true_positive = int(((predictions == class_id) & (targets == class_id)).sum().item())
        false_positive = int(((predictions == class_id) & (targets != class_id)).sum().item())
        false_negative = int(((predictions != class_id) & (targets == class_id)).sum().item())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        scores.append(
            2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return float(sum(scores) / num_classes)
