"""四种冻结损失。训练时只更换这里的损失，其余配方保持相同。"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F

from src.config import load_config

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class LossError(RuntimeError):
    """损失函数偏离了实验大纲第 6 节。"""


def build_loss(method: str, config: dict[str, Any] | None = None) -> LossFn:
    cfg = config or load_config()
    losses = cfg["losses"]
    num_classes = int(cfg["dataset"]["num_classes"])
    if method == "ce":
        return cross_entropy
    if method == "label_smoothing":
        epsilon = float(losses["label_smoothing_epsilon"])
        return lambda logits, target: label_smoothing_loss(logits, target, epsilon, num_classes)
    if method == "gce":
        q = float(losses["gce_q"])
        return lambda logits, target: generalized_cross_entropy(logits, target, q)
    if method == "sce":
        alpha = float(losses["sce_alpha"])
        beta = float(losses["sce_beta"])
        clip = float(losses["sce_rce_clip"])
        return lambda logits, target: symmetric_cross_entropy(logits, target, alpha, beta, clip, num_classes)
    raise LossError(f"未知损失 {method}。")


def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, target)


def label_smoothing_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
    num_classes: int,
) -> torch.Tensor:
    """目标为 (1-ε) 的 one-hot 加上 ε/类别数。"""
    log_probs = F.log_softmax(logits, dim=1)
    smooth = torch.full_like(log_probs, epsilon / num_classes)
    true_value = 1.0 - epsilon + epsilon / num_classes
    smooth.scatter_(1, target.view(-1, 1), true_value)
    return -(smooth * log_probs).sum(dim=1).mean()


def generalized_cross_entropy(logits: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
    """单项为 (1 - p_y^q) / q。p_y 是真实类别对应的 softmax 概率。"""
    probabilities = torch.softmax(logits, dim=1)
    chosen = probabilities.gather(1, target.view(-1, 1)).squeeze(1).clamp_min(1e-7)
    return ((1.0 - chosen.pow(q)) / q).mean()


def symmetric_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    beta: float,
    clip: float,
    num_classes: int,
) -> torch.Tensor:
    """α·CE + β·RCE。RCE 使用截断后的 one-hot，避免对 0 取对数。"""
    del num_classes
    ce = F.cross_entropy(logits, target, reduction="none")
    probabilities = torch.softmax(logits, dim=1)
    clipped_target = torch.full_like(probabilities, clip)
    clipped_target.scatter_(1, target.view(-1, 1), 1.0)
    reverse_ce = -(probabilities * clipped_target.log()).sum(dim=1)
    return (alpha * ce + beta * reverse_ce).mean()
