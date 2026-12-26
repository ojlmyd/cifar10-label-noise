"""按固定划分读取 CIFAR-10。

每个样本返回四项：图像、噪声标签、真实标签、该划分自己的官方索引。
噪声标签只存在于训练集。验证集和测试集的两种标签相同。
本模块不训练。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import ROOT, load_config
from src.data_split import load_split, official_dataset
from src.noise import noise_filename

SPLITS = ("train", "val", "test")


class DatasetError(RuntimeError):
    """数据加载结果不满足实验大纲第 4 节和第 5 节。"""


class CifarSplit(Dataset):
    """一个划分。索引命名空间由 split 决定，不能和另一个划分的索引混用。"""

    def __init__(
        self,
        split: str,
        images: np.ndarray,
        clean_labels: np.ndarray,
        noisy_labels: np.ndarray,
        indices: np.ndarray,
        transform: transforms.Compose,
    ) -> None:
        if split not in SPLITS:
            raise DatasetError(f"未知划分 {split}。")
        self.split = split
        self.images = images
        self.clean_labels = np.asarray(clean_labels, dtype=np.int64)
        self.noisy_labels = np.asarray(noisy_labels, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform
        if not (len(self.images) == len(self.clean_labels) == len(self.noisy_labels) == len(self.indices)):
            raise DatasetError(f"{split} 的图像、标签和索引长度不一致。")

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int, int, int]:
        image = self.transform(Image.fromarray(self.images[position]))
        return (
            image,
            int(self.noisy_labels[position]),
            int(self.clean_labels[position]),
            int(self.indices[position]),
        )


def build_transform(split: str, config: dict[str, Any] | None = None) -> transforms.Compose:
    """训练集使用大纲第 7 节的增强。验证集和测试集只做归一化。"""
    cfg = config or load_config()
    normalize = cfg["dataset"]["normalize"]
    shared = [
        transforms.ToTensor(),
        transforms.Normalize(normalize["mean"], normalize["std"]),
    ]
    if split != "train":
        return transforms.Compose(shared)
    augmentation = cfg["train"]["augmentation"]
    train_steps = [
        transforms.RandomCrop(int(augmentation["random_crop"]), padding=int(augmentation["random_crop_padding"])),
    ]
    if augmentation["horizontal_flip"]:
        train_steps.append(transforms.RandomHorizontalFlip())
    return transforms.Compose([*train_steps, *shared])


def build_splits(
    noise_type: str,
    noise_rate: float,
    config: dict[str, Any] | None = None,
    include_test: bool = True,
) -> dict[str, CifarSplit]:
    """读取同一噪声条件下的划分。试跑和容量检查不读取测试集。"""
    cfg = config or load_config()
    stored = _stored_arrays(cfg, include_test=include_test)
    noisy = _load_noise(cfg, noise_type, noise_rate, len(stored["train_idx"]))
    splits = {
        "train": CifarSplit(
            "train",
            stored["train_images"],
            stored["train_clean"],
            noisy,
            stored["train_idx"],
            build_transform("train", cfg),
        ),
        "val": CifarSplit(
            "val",
            stored["val_images"],
            stored["val_clean"],
            stored["val_clean"].copy(),
            stored["val_idx"],
            build_transform("val", cfg),
        ),
    }
    if include_test:
        splits["test"] = CifarSplit(
            "test",
            stored["test_images"],
            stored["test_clean"],
            stored["test_clean"].copy(),
            stored["test_idx"],
            build_transform("test", cfg),
        )
    _assert_splits(splits, stored, cfg)
    return splits


def inspect_loader(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """检查三个划分的样本量、错误率和索引隔离，并取出一个批次确认张量形状。"""
    cfg = config or load_config()
    stored = _stored_arrays(cfg)
    _assert_index_isolation(stored, cfg)
    conditions = []
    for noise_type, rate in _planned_conditions(cfg):
        splits = build_splits(noise_type, float(rate), cfg)
        train = splits["train"]
        empirical = float(np.mean(train.noisy_labels != train.clean_labels))
        if abs(empirical - float(rate)) > float(cfg["noise"]["max_rate_error"]) and noise_type == "symmetric":
            raise DatasetError(f"{noise_type} {rate:.0%} 的经验错误率是 {empirical:.4f}。")
        if noise_type == "asymmetric" and empirical <= 0:
            raise DatasetError("非对称噪声文件没有改动任何训练标签。")
        conditions.append(
            {
                "type": noise_type,
                "rate": float(rate),
                "train_empirical_error_rate": empirical,
                "val_label_mismatch": int(np.sum(splits["val"].noisy_labels != splits["val"].clean_labels)),
                "test_label_mismatch": int(np.sum(splits["test"].noisy_labels != splits["test"].clean_labels)),
            }
        )

    probe = build_splits("symmetric", 0.2, cfg)["train"]
    image, noisy, clean, index = probe[0]
    if tuple(image.shape) != (3, 32, 32):
        raise DatasetError(f"单张图像形状应为 3×32×32，实际 {tuple(image.shape)}。")
    if noisy != int(probe.noisy_labels[0]) or clean != int(probe.clean_labels[0]) or index != int(probe.indices[0]):
        raise DatasetError("样本返回值与保存的标签或索引不一致。")
    batch = next(iter(DataLoader(probe, batch_size=int(cfg["train"]["batch_size"]), shuffle=False, num_workers=0)))
    if tuple(batch[0].shape) != (int(cfg["train"]["batch_size"]), 3, 32, 32):
        raise DatasetError(f"批次图像形状不正确：{tuple(batch[0].shape)}。")

    numeric_overlap = int(np.intersect1d(stored["train_idx"], stored["test_idx"]).size)
    return {
        "train_size": int(len(stored["train_idx"])),
        "val_size": int(len(stored["val_idx"])),
        "test_size": int(len(stored["test_idx"])),
        "train_val_intersection": int(np.intersect1d(stored["train_idx"], stored["val_idx"]).size),
        "test_idx_unchanged": bool(np.array_equal(stored["test_idx"], np.arange(cfg["dataset"]["official_test_size"]))),
        "numeric_overlap_across_namespaces": numeric_overlap,
        "conditions": conditions,
        "sample_index": index,
        "sample_noisy": noisy,
        "sample_clean": clean,
        "batch_shape": tuple(batch[0].shape),
    }


def report_loader(summary: dict[str, Any]) -> None:
    print("gpu_required_for_this_step: false")
    print(f"train_size: {summary['train_size']}")
    print(f"val_size: {summary['val_size']}")
    print(f"test_size: {summary['test_size']}")
    print(f"train_val_intersection: {summary['train_val_intersection']}")
    print(f"test_idx_unchanged: {summary['test_idx_unchanged']}")
    print(f"numeric_overlap_across_namespaces: {summary['numeric_overlap_across_namespaces']}")
    print("index_note: train/val indices point into the official train set; test indices point into the official test set")
    for item in summary["conditions"]:
        print(
            f"{item['type']} rate={item['rate']:.2f} "
            f"train_empirical_error_rate={item['train_empirical_error_rate']:.6f} "
            f"val_label_mismatch={item['val_label_mismatch']} "
            f"test_label_mismatch={item['test_label_mismatch']}"
        )
    print(
        f"sample0 index={summary['sample_index']} "
        f"noisy={summary['sample_noisy']} clean={summary['sample_clean']}"
    )
    print(f"batch_shape: {summary['batch_shape']}")


def main() -> None:
    try:
        report_loader(inspect_loader())
    except DatasetError as exc:
        print(f"数据加载检查失败: {exc}")
        sys.exit(1)


def _stored_arrays(cfg: dict[str, Any], include_test: bool = True) -> dict[str, np.ndarray]:
    data_root = ROOT / cfg["dataset"]["data_root"]
    splits_dir = ROOT / cfg["paths"]["splits_dir"]
    train_set = official_dataset(data_root, True)
    train_idx, val_idx, test_idx = load_split(splits_dir)
    train_targets = np.asarray(train_set.targets, dtype=np.int64)
    stored = {
        "train_images": train_set.data[train_idx],
        "train_clean": train_targets[train_idx],
        "train_idx": train_idx,
        "val_images": train_set.data[val_idx],
        "val_clean": train_targets[val_idx],
        "val_idx": val_idx,
        "test_idx": test_idx,
    }
    if include_test:
        test_set = official_dataset(data_root, False)
        test_targets = np.asarray(test_set.targets, dtype=np.int64)
        stored["test_images"] = test_set.data[test_idx]
        stored["test_clean"] = test_targets[test_idx]
    return stored


def _load_noise(cfg: dict[str, Any], noise_type: str, noise_rate: float, expected_len: int) -> np.ndarray:
    path = ROOT / cfg["paths"]["noise_dir"] / noise_filename(noise_type, noise_rate)
    if not path.is_file():
        raise DatasetError(f"缺少噪声文件 {path.name}。先运行 scripts/make_noise.py。")
    labels = np.load(path)
    if labels.shape != (expected_len,) or labels.dtype != np.int64:
        raise DatasetError(f"{path.name} 必须是长度 {expected_len} 的 int64。")
    return labels


def _planned_conditions(cfg: dict[str, Any]) -> list[tuple[str, float]]:
    noise = cfg["noise"]
    planned = [("symmetric", float(rate)) for rate in noise["main_rates"]]
    planned += [("asymmetric", float(rate)) for rate in noise["followup_rates"]]
    return planned


def _assert_index_isolation(stored: dict[str, np.ndarray], cfg: dict[str, Any]) -> None:
    dataset = cfg["dataset"]
    train_idx = stored["train_idx"]
    val_idx = stored["val_idx"]
    test_idx = stored["test_idx"]
    if len(train_idx) != int(dataset["train_size"]) or len(val_idx) != int(dataset["val_size"]):
        raise DatasetError("训练或验证样本量与配置不一致。")
    if len(test_idx) != int(dataset["official_test_size"]):
        raise DatasetError("测试样本量与配置不一致。")
    if np.intersect1d(train_idx, val_idx).size:
        raise DatasetError("训练集和验证集索引有交集。")
    union = np.union1d(train_idx, val_idx)
    official_train = np.arange(int(dataset["train_size"]) + int(dataset["val_size"]), dtype=np.int64)
    if not np.array_equal(union, official_train):
        raise DatasetError("训练集和验证集没有恰好覆盖官方训练集。")
    official_test = np.arange(int(dataset["official_test_size"]), dtype=np.int64)
    if not np.array_equal(test_idx, official_test):
        raise DatasetError("官方测试集索引被改动。")


def _assert_splits(splits: dict[str, CifarSplit], stored: dict[str, np.ndarray], cfg: dict[str, Any]) -> None:
    _assert_index_isolation(stored, cfg)
    for name in ("val", "test"):
        split = splits.get(name)
        if split is None:
            continue
        if not np.array_equal(split.noisy_labels, split.clean_labels):
            raise DatasetError(f"{name} 的噪声标签必须与真实标签相同。")
    for split in splits.values():
        for labels in (split.clean_labels, split.noisy_labels):
            if labels.min() < 0 or labels.max() > 9:
                raise DatasetError(f"{split.split} 出现了 0 到 9 以外的标签。")


if __name__ == "__main__":
    main()
