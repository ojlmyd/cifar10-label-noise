"""下载 CIFAR-10，并生成固定的训练 / 验证划分。

索引分成两个命名空间：train_idx 和 val_idx 指向官方训练集，
official_test_idx 指向官方测试集。本模块不注入噪声，也不训练。

日常从项目根目录运行 scripts/make_split.py。若直接运行本文件，
开头会把项目根目录补进模块搜索路径，否则 import src 会失败。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# 直接运行 src/data_split.py 时，Python 只把 src/ 放进 sys.path。
# 此时 import src.config 会去找 src/src/config.py。先把项目根目录加回去。
if __name__ == "__main__" and __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision.datasets import CIFAR10

from src.config import ROOT, load_config

# torchvision 用这份 MD5 确认压缩包就是官方 CIFAR-10。多伦多原站在当前网络上很慢，
# 因此优先用内容相同的镜像；校验失败时 torchvision 会拒绝这份文件。
CIFAR10_MIRROR = "https://github.com/Digital-Media/cv_data/releases/download/cifar-10/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"


class SplitError(RuntimeError):
    """划分结果不满足实验大纲第 4 节。"""


def official_dataset(data_root: Path, train: bool) -> CIFAR10:
    CIFAR10.url = CIFAR10_MIRROR
    CIFAR10.tgz_md5 = CIFAR10_MD5
    return CIFAR10(root=str(data_root), train=train, download=True)


def official_datasets(data_root: Path) -> tuple[CIFAR10, CIFAR10]:
    return official_dataset(data_root, True), official_dataset(data_root, False)


def build_indices(targets: np.ndarray, val_size: int, split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=split_seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))
    return np.sort(train_idx.astype(np.int64)), np.sort(val_idx.astype(np.int64))


def save_split(splits_dir: Path, train_idx: np.ndarray, val_idx: np.ndarray, meta: dict[str, Any]) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.save(splits_dir / "train_idx.npy", train_idx)
    np.save(splits_dir / "val_idx.npy", val_idx)
    np.save(splits_dir / "official_test_idx.npy", np.arange(meta["official_test_size"], dtype=np.int64))
    (splits_dir / "split_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_split(splits_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.load(splits_dir / "train_idx.npy"),
        np.load(splits_dir / "val_idx.npy"),
        np.load(splits_dir / "official_test_idx.npy"),
    )


def split_exists(splits_dir: Path) -> bool:
    return all((splits_dir / name).is_file() for name in ("train_idx.npy", "val_idx.npy", "official_test_idx.npy"))


def assert_split(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    train_targets: np.ndarray,
    test_targets: np.ndarray,
    train_images: np.ndarray,
    test_images: np.ndarray,
    expected_train: int,
    expected_val: int,
    expected_test: int,
) -> dict[str, Any]:
    if len(train_targets) != expected_train + expected_val:
        raise SplitError(f"官方训练集应有 {expected_train + expected_val} 张，实际 {len(train_targets)}。")
    if len(test_targets) != expected_test:
        raise SplitError(f"官方测试集应有 {expected_test} 张，实际 {len(test_targets)}。")
    if train_images.shape[1:] != (32, 32, 3) or test_images.shape[1:] != (32, 32, 3):
        raise SplitError("图像尺寸不是 32×32×3。")

    _assert_index_set(train_idx, expected_train, len(train_targets), "训练集")
    _assert_index_set(val_idx, expected_val, len(train_targets), "验证集")
    if not np.array_equal(test_idx, np.arange(expected_test, dtype=np.int64)):
        raise SplitError("官方测试集索引被改动。测试集必须原样封存。")
    if np.intersect1d(train_idx, val_idx).size:
        raise SplitError("训练集和验证集有重叠索引。")
    union = np.union1d(train_idx, val_idx)
    if not np.array_equal(union, np.arange(len(train_targets), dtype=np.int64)):
        raise SplitError("训练集和验证集的并集不是官方训练集的全部索引。")

    train_counts = _class_counts(train_targets[train_idx])
    val_counts = _class_counts(train_targets[val_idx])
    test_counts = _class_counts(test_targets)
    if train_counts != [expected_train // 10] * 10:
        raise SplitError(f"训练集不是每类 {expected_train // 10} 张：{train_counts}。")
    if val_counts != [expected_val // 10] * 10:
        raise SplitError(f"验证集不是每类 {expected_val // 10} 张：{val_counts}。")
    if test_counts != [expected_test // 10] * 10:
        raise SplitError(f"官方测试集不是每类 {expected_test // 10} 张：{test_counts}。")

    identical = _identical_image_count(train_images, test_images)
    if identical:
        raise SplitError(f"官方训练集和测试集有 {identical} 张完全相同的图像。")

    return {
        "train_per_class": train_counts,
        "val_per_class": val_counts,
        "official_test_per_class": test_counts,
        "identical_train_test_images": identical,
    }


def make_or_check_split(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_config()
    dataset = cfg["dataset"]
    data_root = ROOT / dataset["data_root"]
    splits_dir = ROOT / cfg["paths"]["splits_dir"]
    train_set, test_set = official_datasets(data_root)
    if tuple(train_set.classes) != tuple(dataset["class_names"]):
        raise SplitError(f"类别顺序与配置不一致：{train_set.classes}。")

    train_targets = np.asarray(train_set.targets)
    test_targets = np.asarray(test_set.targets)
    created = False
    if not split_exists(splits_dir):
        train_idx, val_idx = build_indices(train_targets, int(dataset["val_size"]), int(dataset["split_seed"]))
        meta = {
            "split_seed": int(dataset["split_seed"]),
            "train_size": int(dataset["train_size"]),
            "val_size": int(dataset["val_size"]),
            "official_test_size": int(dataset["official_test_size"]),
            "index_namespace": {
                "train_idx": "CIFAR-10 官方训练集",
                "val_idx": "CIFAR-10 官方训练集",
                "official_test_idx": "CIFAR-10 官方测试集",
            },
        }
        save_split(splits_dir, train_idx, val_idx, meta)
        created = True

    train_idx, val_idx, test_idx = load_split(splits_dir)
    summary = assert_split(
        train_idx,
        val_idx,
        test_idx,
        train_targets,
        test_targets,
        train_set.data,
        test_set.data,
        int(dataset["train_size"]),
        int(dataset["val_size"]),
        int(dataset["official_test_size"]),
    )
    summary["created"] = created
    summary["splits_dir"] = str(splits_dir)
    return summary


def _assert_index_set(indices: np.ndarray, expected_len: int, upper: int, name: str) -> None:
    if indices.dtype != np.int64 or indices.ndim != 1 or len(indices) != expected_len:
        raise SplitError(f"{name}索引应为长度 {expected_len} 的一维 int64。")
    if len(np.unique(indices)) != expected_len or indices.min() < 0 or indices.max() >= upper:
        raise SplitError(f"{name}索引有重复或越界。")


def _class_counts(targets: np.ndarray) -> list[int]:
    return [int(np.sum(targets == class_id)) for class_id in range(10)]


def _identical_image_count(train_images: np.ndarray, test_images: np.ndarray) -> int:
    return len(_digests(train_images) & _digests(test_images))


def _digests(images: np.ndarray) -> set[bytes]:
    found = set()
    for image in images:
        found.add(hashlib.sha1(np.ascontiguousarray(image).tobytes()).digest())
    return found


def report_split(summary: dict[str, Any]) -> None:
    print("gpu_required_for_this_step: false")
    print(f"created: {summary['created']}")
    print("train_per_class:", summary["train_per_class"])
    print("val_per_class:", summary["val_per_class"])
    print("official_test_per_class:", summary["official_test_per_class"])
    print(f"identical_train_test_images: {summary['identical_train_test_images']}")
    print(f"splits_dir: {summary['splits_dir']}")


def main() -> None:
    try:
        summary = make_or_check_split()
    except SplitError as exc:
        print(f"划分检查失败: {exc}")
        sys.exit(1)
    report_split(summary)


if __name__ == "__main__":
    main()
