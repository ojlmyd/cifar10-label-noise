"""生成并检查固定的训练集噪声标签。

对称噪声用于 36 次主实验。非对称噪声只是预先生成的第二问材料，
本模块不训练，也不改验证集和测试集。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from src.config import ROOT, load_config
from src.data_split import load_split, official_datasets

# 每个真实类别内部，新标签在其余 9 类上的比例与 1/9 的允许差距。
UNIFORM_SHARE_TOLERANCE = 0.05
TYPE_CODE = {"symmetric": 1, "asymmetric": 2}


class NoiseError(RuntimeError):
    """噪声标签不满足实验大纲第 5 节。"""


def noise_filename(noise_type: str, rate: float) -> str:
    return f"{noise_type}_{rate:.2f}.npy"


def condition_rng(noise_seed: int, noise_type: str, rate: float) -> np.random.Generator:
    """每种条件一条独立随机流，生成顺序不影响结果。"""
    rate_code = int(round(rate * 1000))
    sequence = np.random.SeedSequence([int(noise_seed), TYPE_CODE[noise_type], rate_code])
    return np.random.default_rng(sequence)


def apply_symmetric(clean: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """无放回抽取固定张数，再在其余 9 类中均匀换标。"""
    clean = np.asarray(clean, dtype=np.int64)
    noisy = clean.copy()
    chosen = _choose(len(clean), rate, rng)
    offset = rng.integers(0, 9, size=len(chosen))
    source = clean[chosen]
    noisy[chosen] = offset + (offset >= source)
    return noisy


def apply_asymmetric(
    clean: np.ndarray,
    rate: float,
    mapping: dict[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """只在转移表的源类别内部抽取，并改成表中指定的那一类。"""
    clean = np.asarray(clean, dtype=np.int64)
    noisy = clean.copy()
    for source in sorted(mapping):
        positions = np.flatnonzero(clean == source)
        chosen = positions[_choose(len(positions), rate, rng)]
        noisy[chosen] = mapping[source]
    return noisy


def training_clean_labels(config: dict[str, Any] | None = None) -> tuple[np.ndarray, str]:
    """返回与 train_idx 顺序对齐的真实标签，以及 train_idx 的摘要。"""
    cfg = config or load_config()
    data_root = ROOT / cfg["dataset"]["data_root"]
    splits_dir = ROOT / cfg["paths"]["splits_dir"]
    train_set, _ = official_datasets(data_root)
    train_idx, _, _ = load_split(splits_dir)
    targets = np.asarray(train_set.targets, dtype=np.int64)
    if len(train_idx) != int(cfg["dataset"]["train_size"]):
        raise NoiseError("训练索引长度与配置不一致。")
    digest = hashlib.sha1(np.ascontiguousarray(train_idx).tobytes()).hexdigest()
    return targets[train_idx], digest


def make_or_check_noise(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_config()
    noise_cfg = cfg["noise"]
    noise_dir = ROOT / cfg["paths"]["noise_dir"]
    noise_dir.mkdir(parents=True, exist_ok=True)
    clean, train_idx_sha1 = training_clean_labels(cfg)
    _assert_balanced(clean, int(cfg["dataset"]["train_size"]) // 10)

    mapping = {int(key): int(value) for key, value in noise_cfg["asymmetric_map"].items()}
    planned = [("symmetric", float(rate)) for rate in noise_cfg["main_rates"]]
    planned += [("asymmetric", float(rate)) for rate in noise_cfg["followup_rates"]]

    conditions = []
    created_any = False
    for noise_type, rate in planned:
        rng = condition_rng(int(noise_cfg["noise_seed"]), noise_type, rate)
        if noise_type == "symmetric":
            labels = apply_symmetric(clean, rate, rng)
            stats = check_symmetric(clean, labels, rate, float(noise_cfg["max_rate_error"]))
        else:
            labels = apply_asymmetric(clean, rate, mapping, rng)
            stats = check_asymmetric(clean, labels, rate, mapping, float(noise_cfg["max_rate_error"]))
        path = noise_dir / noise_filename(noise_type, rate)
        created = _save_or_match(path, labels)
        created_any = created_any or created
        conditions.append(
            {
                "type": noise_type,
                "rate": rate,
                "file": path.name,
                "created": created,
                **stats,
            }
        )

    meta = {
        "noise_seed": int(noise_cfg["noise_seed"]),
        "aligned_with": "train_idx.npy 的顺序",
        "train_idx_sha1": train_idx_sha1,
        "n": int(len(clean)),
        "sampling": "每个条件下无放回抽取 round(比例 × 样本数) 张后换标",
        "conditions": conditions,
    }
    _check_saved_meta(noise_dir / "noise_meta.json", train_idx_sha1)
    (noise_dir / "noise_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"created": created_any, "noise_dir": str(noise_dir), "conditions": conditions}


def check_symmetric(clean: np.ndarray, noisy: np.ndarray, rate: float, tolerance: float) -> dict[str, Any]:
    _assert_label_array(noisy, len(clean))
    empirical = _error_rate(clean, noisy)
    if abs(empirical - rate) > tolerance:
        raise NoiseError(f"对称噪声 {rate:.0%} 的经验错误率是 {empirical:.4%}，超出允许范围。")
    if rate == 0.0:
        if not np.array_equal(clean, noisy):
            raise NoiseError("0% 对称噪声必须与真实标签完全相同。")
        return {"n_flipped": 0, "empirical_error_rate": empirical, "max_share_gap": 0.0}

    max_gap = 0.0
    for class_id in range(10):
        flipped = noisy[(clean == class_id) & (clean != noisy)]
        if len(flipped) == 0:
            raise NoiseError(f"类别 {class_id} 在对称噪声 {rate:.0%} 下没有被改标的样本。")
        counts = np.bincount(flipped, minlength=10).astype(np.float64)
        if counts[class_id] != 0:
            raise NoiseError(f"类别 {class_id} 被改成了自己。")
        shares = np.delete(counts, class_id) / len(flipped)
        max_gap = max(max_gap, float(np.max(np.abs(shares - (1.0 / 9.0)))))
    if max_gap > UNIFORM_SHARE_TOLERANCE:
        raise NoiseError(f"对称噪声 {rate:.0%} 的新标签不够均匀，最大差距为 {max_gap:.3%}。")
    return {
        "n_flipped": int(np.sum(clean != noisy)),
        "empirical_error_rate": empirical,
        "max_share_gap": max_gap,
    }


def check_asymmetric(
    clean: np.ndarray,
    noisy: np.ndarray,
    rate: float,
    mapping: dict[int, int],
    tolerance: float,
) -> dict[str, Any]:
    _assert_label_array(noisy, len(clean))
    sources = set(mapping)
    untouched = ~np.isin(clean, list(sources))
    if not np.array_equal(clean[untouched], noisy[untouched]):
        raise NoiseError("非对称噪声改动了转移表以外的类别。")

    source_rates = []
    for source, destination in sorted(mapping.items()):
        members = clean == source
        changed = members & (noisy != clean)
        kept = members & (noisy == clean)
        if not np.all(noisy[changed] == destination):
            raise NoiseError(f"类别 {source} 被改到了 {destination} 以外的类别。")
        if not np.all(noisy[kept] == source):
            raise NoiseError(f"类别 {source} 的未翻转样本没有保持原标签。")
        observed = float(np.mean(noisy[members] != clean[members]))
        if abs(observed - rate) > tolerance:
            raise NoiseError(f"类别 {source} 的翻转率是 {observed:.4%}，目标是 {rate:.0%}。")
        source_rates.append(observed)

    return {
        "n_flipped": int(np.sum(clean != noisy)),
        "empirical_error_rate": _error_rate(clean, noisy),
        "source_empirical_rates": source_rates,
        "max_share_gap": 0.0,
    }


def report_noise(summary: dict[str, Any]) -> None:
    print("gpu_required_for_this_step: false")
    print(f"created: {summary['created']}")
    print(f"noise_dir: {summary['noise_dir']}")
    for item in summary["conditions"]:
        print(
            f"{item['type']} rate={item['rate']:.2f} "
            f"n_flipped={item['n_flipped']} "
            f"empirical_error_rate={item['empirical_error_rate']:.6f} "
            f"max_share_gap={item['max_share_gap']:.6f} "
            f"created={item['created']} "
            f"file={item['file']}"
        )


def main() -> None:
    try:
        summary = make_or_check_noise()
    except NoiseError as exc:
        print(f"噪声检查失败: {exc}")
        sys.exit(1)
    report_noise(summary)


def _choose(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    n_flip = int(round(rate * n))
    if n_flip < 0 or n_flip > n:
        raise NoiseError(f"翻转张数 {n_flip} 超出 0 到 {n}。")
    if n_flip == 0:
        return np.empty(0, dtype=np.int64)
    return np.sort(rng.choice(n, size=n_flip, replace=False).astype(np.int64))


def _save_or_match(path: Path, labels: np.ndarray) -> bool:
    if not path.is_file():
        np.save(path, labels)
        return True
    saved = np.load(path)
    if not np.array_equal(saved, labels):
        raise NoiseError(
            f"{path.name} 与当前种子的生成结果不一致。旧文件保持不动。"
            "确认要重做时，先删除 data/noise 中的 npy 和 noise_meta.json。"
        )
    return False


def _check_saved_meta(path: Path, train_idx_sha1: str) -> None:
    if not path.is_file():
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("train_idx_sha1") != train_idx_sha1:
        raise NoiseError("噪声文件对齐的训练索引已经变化。不要把旧噪声用到新划分上。")


def _assert_balanced(clean: np.ndarray, per_class: int) -> None:
    counts = [int(np.sum(clean == class_id)) for class_id in range(10)]
    if counts != [per_class] * 10:
        raise NoiseError(f"训练集真实标签不是每类 {per_class} 张：{counts}。")


def _assert_label_array(labels: np.ndarray, expected_len: int) -> None:
    if labels.dtype != np.int64 or labels.shape != (expected_len,):
        raise NoiseError("噪声标签必须是长度等于训练集的一维 int64。")
    if labels.min() < 0 or labels.max() > 9:
        raise NoiseError("噪声标签出现了 0 到 9 以外的类别。")


def _error_rate(clean: np.ndarray, noisy: np.ndarray) -> float:
    return float(np.mean(clean != noisy))


if __name__ == "__main__":
    main()
