"""读取并核对冻结配置。

本模块只做文件和数值检查，不加载数据，也不使用 GPU。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "experiment.yaml"

LOCKED_METHODS = ("ce", "label_smoothing", "gce", "sce")
LOCKED_RATES = (0.0, 0.2, 0.4)
LOCKED_SEEDS = (0, 1, 2)
LOCKED_CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
LOCKED_ASYMMETRIC = {9: 1, 2: 0, 4: 7, 3: 5, 5: 3}
ALLOWED_BATCH_LR = {(128, 0.1), (64, 0.05)}
ALLOWED_EPOCHS = {60, 80}


class ConfigError(ValueError):
    """配置偏离了实验大纲里已经锁定的设定。"""


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG
    with config_path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ConfigError("配置文件顶层必须是映射。")
    validate_config(loaded)
    return loaded


def validate_config(cfg: dict[str, Any]) -> None:
    device = _section(cfg, "device")["requested"]
    if device not in {"cpu", "cuda"}:
        raise ConfigError("device.requested 只能是 cpu 或 cuda。")

    dataset = _section(cfg, "dataset")
    _equals(dataset, "name", "cifar10")
    _equals(dataset, "num_classes", 10)
    _equals(dataset, "image_size", 32)
    _equals(dataset, "split_seed", 2026)
    _equals(dataset, "train_size", 45000)
    _equals(dataset, "val_size", 5000)
    _equals(dataset, "official_test_size", 10000)
    if tuple(dataset["class_names"]) != LOCKED_CLASS_NAMES:
        raise ConfigError("CIFAR-10 类别顺序已被改动。")
    normalize = dataset["normalize"]
    _close_list(normalize["mean"], [0.4914, 0.4822, 0.4465], "dataset.normalize.mean")
    _close_list(normalize["std"], [0.2470, 0.2435, 0.2616], "dataset.normalize.std")

    noise = _section(cfg, "noise")
    _equals(noise, "noise_seed", 2026)
    _equals(noise, "main_type", "symmetric")
    _close_list(noise["main_rates"], list(LOCKED_RATES), "noise.main_rates")
    _equals(noise, "max_rate_error", 0.005)
    _equals(noise, "followup_type", "asymmetric")
    _close_list(noise["followup_rates"], [0.2, 0.4], "noise.followup_rates")
    asymmetric = {int(key): int(value) for key, value in noise["asymmetric_map"].items()}
    if asymmetric != LOCKED_ASYMMETRIC:
        raise ConfigError("非对称噪声转移表已被改动。")

    losses = _section(cfg, "losses")
    if tuple(losses["methods"]) != LOCKED_METHODS:
        raise ConfigError("方法列表必须是 ce、label_smoothing、gce、sce。")
    _close(losses["label_smoothing_epsilon"], 0.1, "losses.label_smoothing_epsilon")
    _close(losses["gce_q"], 0.7, "losses.gce_q")
    _close(losses["sce_alpha"], 0.1, "losses.sce_alpha")
    _close(losses["sce_beta"], 1.0, "losses.sce_beta")
    _close(losses["sce_rce_clip"], 0.0001, "losses.sce_rce_clip")

    model = _section(cfg, "model")
    _equals(model, "name", "small_cnn")
    if list(model["channels"]) != [64, 64, 128, 128, 256, 256]:
        raise ConfigError("网络通道数已被改动。容量检查之前不要改结构。")
    _equals(model, "fc_dim", 256)
    _equals(model, "dropout", 0.0)

    train = _section(cfg, "train")
    _equals(train, "optimizer", "sgd")
    _close(train["momentum"], 0.9, "train.momentum")
    _close(train["weight_decay"], 0.0001, "train.weight_decay")
    _equals(train, "scheduler", "cosine")
    if tuple(train["seeds"]) != LOCKED_SEEDS:
        raise ConfigError("初始化种子必须是 0、1、2。")
    batch_lr = (int(train["batch_size"]), float(train["lr"]))
    if not any(batch_lr[0] == pair[0] and abs(batch_lr[1] - pair[1]) < 1e-12 for pair in ALLOWED_BATCH_LR):
        raise ConfigError("批大小和学习率只允许 (128, 0.1) 或 (64, 0.05)。")
    if int(train["epochs"]) not in ALLOWED_EPOCHS:
        raise ConfigError("训练轮数只允许 60，或容量检查触发后的 80。")
    augmentation = train["augmentation"]
    _equals(augmentation, "random_crop", 32)
    _equals(augmentation, "random_crop_padding", 4)
    _equals(augmentation, "horizontal_flip", True)

    checkpoint = _section(cfg, "checkpoint")
    _equals(checkpoint, "primary", "best_val_accuracy")
    if list(checkpoint["tie_break"]) != ["lower_val_loss", "earlier_epoch"]:
        raise ConfigError("检查点并列规则已被改动。")
    _equals(checkpoint, "secondary", "last_epoch")
    if list(checkpoint["test_metrics"]) != ["accuracy", "macro_f1"]:
        raise ConfigError("测试指标必须是 accuracy 和 macro_f1。")

    capacity = _section(cfg, "capacity_check")
    _equals(capacity, "method", "ce")
    _equals(capacity, "noise_type", "symmetric")
    _close(capacity["noise_rate"], 0.4, "capacity_check.noise_rate")
    _equals(capacity, "seed", 0)
    _equals(capacity, "extend_epochs_to", 80)
    _equals(capacity, "last_n_epochs", 10)
    _close(
        capacity["extend_if_noisy_train_acc_rises_more_than"],
        0.02,
        "capacity_check.extend_if_noisy_train_acc_rises_more_than",
    )

    for key in ("splits_dir", "noise_dir", "results_dir", "data_root"):
        raw = cfg["paths"][key] if key != "data_root" else dataset["data_root"]
        path = Path(raw)
        if path.is_absolute():
            raise ConfigError(f"{key} 必须是相对路径，这样整个项目可以拷到另一台电脑。")


def _section(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    value = cfg.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"缺少配置节 {name}。")
    return value


def _equals(section: dict[str, Any], key: str, expected: Any) -> None:
    if section.get(key) != expected:
        raise ConfigError(f"{key} 必须是 {expected}，当前是 {section.get(key)!r}。")


def _close(value: Any, expected: float, name: str) -> None:
    if abs(float(value) - expected) > 1e-12:
        raise ConfigError(f"{name} 必须是 {expected}，当前是 {value!r}。")


def _close_list(value: Any, expected: list[float], name: str) -> None:
    numbers = [float(item) for item in value]
    if len(numbers) != len(expected) or any(abs(left - right) > 1e-12 for left, right in zip(numbers, expected)):
        raise ConfigError(f"{name} 必须是 {expected}，当前是 {value!r}。")
