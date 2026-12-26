"""用固定输入核对四种损失，不读取数据，也不训练。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.losses import (
    build_loss,
    cross_entropy,
    generalized_cross_entropy,
    label_smoothing_loss,
    symmetric_cross_entropy,
)
from src.metrics import macro_f1


def main() -> None:
    cfg = load_config()
    losses = cfg["losses"]
    logits = torch.tensor(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    target = torch.tensor([0, 1], dtype=torch.int64)
    expected = {
        "ce": _numpy_ce(logits.numpy(), target.numpy()),
        "label_smoothing": _numpy_smooth(logits.numpy(), target.numpy(), float(losses["label_smoothing_epsilon"])),
        "gce": _numpy_gce(logits.numpy(), target.numpy(), float(losses["gce_q"])),
        "sce": _numpy_sce(
            logits.numpy(),
            target.numpy(),
            float(losses["sce_alpha"]),
            float(losses["sce_beta"]),
            float(losses["sce_rce_clip"]),
        ),
    }
    actual = {method: float(build_loss(method, cfg)(logits, target)) for method in expected}
    for method, value in expected.items():
        if abs(actual[method] - value) > 1e-8:
            raise SystemExit(f"{method} 期望 {value:.8f}，实际 {actual[method]:.8f}。")
        print(f"{method}: {actual[method]:.8f}")

    plain = float(cross_entropy(logits, target))
    smooth_zero = float(label_smoothing_loss(logits, target, 0.0, 10))
    sce_ce = float(symmetric_cross_entropy(logits, target, 1.0, 0.0, 1e-4, 10))
    if abs(plain - smooth_zero) > 1e-8 or abs(plain - sce_ce) > 1e-8:
        raise SystemExit("ε=0 的标签平滑，以及 β=0 的 SCE，都应退回标准交叉熵。")
    if abs(float(generalized_cross_entropy(logits, target, 0.7)) - expected["gce"]) > 1e-8:
        raise SystemExit("GCE 数值核对失败。")

    predictions = torch.tensor([0, 0, 1, 1])
    labels = torch.tensor([0, 1, 1, 1])
    ours = macro_f1(predictions, labels, 10)
    reference = float(f1_score(labels.numpy(), predictions.numpy(), average="macro", labels=list(range(10)), zero_division=0))
    if abs(ours - reference) > 1e-8:
        raise SystemExit(f"Macro-F1 期望 {reference:.8f}，实际 {ours:.8f}。")
    print(f"macro_f1: {ours:.8f}")
    print("gpu_required_for_this_step: false")


def _numpy_ce(logits: np.ndarray, target: np.ndarray) -> float:
    probs = _softmax(logits)
    chosen = probs[np.arange(len(target)), target]
    return float(np.mean(-np.log(chosen)))


def _numpy_smooth(logits: np.ndarray, target: np.ndarray, epsilon: float) -> float:
    log_probs = np.log(_softmax(logits))
    smooth = np.full_like(log_probs, epsilon / 10.0)
    smooth[np.arange(len(target)), target] = 1.0 - epsilon + epsilon / 10.0
    return float(np.mean(-np.sum(smooth * log_probs, axis=1)))


def _numpy_gce(logits: np.ndarray, target: np.ndarray, q: float) -> float:
    chosen = np.maximum(_softmax(logits)[np.arange(len(target)), target], 1e-7)
    return float(np.mean((1.0 - np.power(chosen, q)) / q))


def _numpy_sce(logits: np.ndarray, target: np.ndarray, alpha: float, beta: float, clip: float) -> float:
    probs = _softmax(logits)
    ce = -np.log(probs[np.arange(len(target)), target])
    clipped = np.full_like(probs, clip)
    clipped[np.arange(len(target)), target] = 1.0
    reverse = -np.sum(probs * np.log(clipped), axis=1)
    return float(np.mean(alpha * ce + beta * reverse))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    main()
