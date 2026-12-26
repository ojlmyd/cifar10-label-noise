"""用 36 个最佳检查点在测试集上统计误分类。不训练，不改配置。

停在随机猜测的种子单独标出，不并进类别召回的均值。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ROOT as PROJECT_ROOT
from src.outputs import add_run_options, output_config, figures_dir
from src.plot_fonts import use_cjk_font
from src.plot_examples import save_sample_panel
from src.datasets import build_splits
from src.engine import resolve_device
from src.metrics import accuracy
from src.models import build_model

METHODS = ("ce", "label_smoothing", "gce", "sce")
METHOD_LABELS = {
    "ce": "交叉熵",
    "label_smoothing": "标签平滑",
    "gce": "广义交叉熵",
    "sce": "对称交叉熵",
}
CLASS_LABELS = {
    "airplane": "飞机",
    "automobile": "汽车",
    "bird": "鸟",
    "cat": "猫",
    "deer": "鹿",
    "dog": "狗",
    "frog": "蛙",
    "horse": "马",
    "ship": "船",
    "truck": "卡车",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser, device=True)
    args = parser.parse_args()
    cfg = output_config(args)
    names = [str(name) for name in cfg["dataset"]["class_names"]]
    results = PROJECT_ROOT / cfg["paths"]["results_dir"] / "main"
    out_dir = PROJECT_ROOT / cfg["paths"]["results_dir"] / "failure"
    figures = figures_dir(cfg)
    if len(list(results.glob("*_symmetric_*/best.pt"))) < 36:
        raise SystemExit("重算误分类需要 36 个 best.pt。可直接查看 figures/ 和 results/failure/。")
    out_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(exist_ok=True)
    use_cjk_font()

    test = build_splits("symmetric", 0.0, cfg, include_test=True)["test"]
    targets = torch.tensor(test.clean_labels, dtype=torch.long)
    device = resolve_device(cfg)
    records = []
    for rate in cfg["noise"]["main_rates"]:
        for method in METHODS:
            for seed in cfg["train"]["seeds"]:
                records.append(_evaluate_cell(results, method, float(rate), int(seed), test, targets, names, device, cfg))

    _write_csv(out_dir / "per_class_recall.csv", _recall_rows(records, names))
    _write_csv(out_dir / "top_confusions.csv", _confusion_rows(records, names))
    _plot_recall(records, names, figures / "per_class_recall.png")
    example = _plot_examples(records, test, names, figures / "failure_examples.png")
    collapsed = [item for item in records if item["collapsed"]]
    print(f"cells: {len(records)}")
    print(f"collapsed: {len(collapsed)}")
    for item in collapsed:
        print(
            f"collapsed {item['method']} {item['noise_rate']:.2f} seed {item['seed']} "
            f"acc={item['accuracy']:.4f} majority={names[item['majority_class']]}"
        )
    print(
        f"example {example['method']} {example['noise_rate']:.2f} seed {example['seed']} "
        f"{names[example['true_class']]}->{names[example['pred_class']]} n={example['count']}"
    )
    print(f"failure_dir: {out_dir}")


def _evaluate_cell(results, method, rate, seed, test, targets, names, device, cfg) -> dict:
    run_dir = results / f"{method}_symmetric_{rate:.2f}_seed{seed}"
    stored = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))["best"]
    predicted = _predict(run_dir / "best.pt", test, device, cfg)
    score = accuracy(predicted, targets)
    if abs(score - float(stored["accuracy"])) > 1e-3:
        raise SystemExit(f"测试准确率与已保存结果不一致: {run_dir.name} {score} {stored['accuracy']}")
    matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    for true_label, pred_label in zip(targets.tolist(), predicted.tolist()):
        matrix[true_label, pred_label] += 1
    recalls = matrix.diagonal() / matrix.sum(axis=1)
    counts = np.bincount(predicted.numpy(), minlength=len(names))
    return {
        "method": method,
        "noise_rate": rate,
        "seed": seed,
        "accuracy": score,
        "collapsed": score < 0.2,
        "majority_class": int(counts.argmax()),
        "recall": recalls,
        "matrix": matrix,
        "predicted": predicted,
    }


def _predict(path: Path, split, device, cfg) -> torch.Tensor:
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    loader = DataLoader(split, batch_size=int(cfg["train"]["batch_size"]), shuffle=False, num_workers=0)
    predictions = []
    with torch.no_grad():
        for images, _noisy, _clean, _index in loader:
            logits = model(images.to(device))
            predictions.append(logits.argmax(dim=1).cpu())
    return torch.cat(predictions)


def _recall_rows(records: list[dict], names: list[str]) -> list[dict]:
    rows = []
    for item in records:
        for class_id, name in enumerate(names):
            rows.append(
                {
                    "method": item["method"],
                    "noise_rate": item["noise_rate"],
                    "seed": item["seed"],
                    "class_name": name,
                    "recall": float(item["recall"][class_id]),
                    "accuracy": item["accuracy"],
                    "collapsed": int(item["collapsed"]),
                }
            )
    return rows


def _confusion_rows(records: list[dict], names: list[str]) -> list[dict]:
    rows = []
    for item in records:
        if item["collapsed"]:
            continue
        pairs = []
        for true_id in range(len(names)):
            for pred_id in range(len(names)):
                if true_id == pred_id:
                    continue
                pairs.append((int(item["matrix"][true_id, pred_id]), true_id, pred_id))
        pairs.sort(reverse=True)
        for count, true_id, pred_id in pairs[:5]:
            rows.append(
                {
                    "method": item["method"],
                    "noise_rate": item["noise_rate"],
                    "seed": item["seed"],
                    "true_class": names[true_id],
                    "predicted_class": names[pred_id],
                    "count": count,
                }
            )
    return rows


def _plot_recall(records: list[dict], names: list[str], path: Path) -> None:
    rates = (0.0, 0.2, 0.4)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    labels = [CLASS_LABELS[name] for name in names]
    for ax, rate in zip(axes, rates):
        grid = []
        dropped = []
        for method in METHODS:
            chosen = [
                item
                for item in records
                if item["method"] == method and item["noise_rate"] == rate and not item["collapsed"]
            ]
            grid.append(np.mean([item["recall"] for item in chosen], axis=0))
            if len(chosen) < 3:
                dropped.append(f"{METHOD_LABELS[method]} {len(chosen)} 个种子")
        image = ax.imshow(np.vstack(grid), vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels([METHOD_LABELS[method] for method in METHODS] if ax is axes[0] else [])
        title = f"{int(rate * 100)}% 对称噪声"
        if dropped:
            title = title + "\n" + "，".join(dropped)
        ax.set_title(title)
    fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02, label="类别召回率")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_examples(records: list[dict], test, names: list[str], path: Path) -> dict:
    ce = _find(records, "ce", 0.4, 0)
    gce = _find(records, "gce", 0.4, 0)
    true_id, pred_id, count = _top_pair(ce, len(names))
    positions = [
        position
        for position, (true_label, pred_label) in enumerate(zip(test.clean_labels, ce["predicted"].tolist()))
        if true_label == true_id and pred_label == pred_id
    ][:8]
    save_sample_panel(
        [test.images[i] for i in positions],
        [CLASS_LABELS[names[int(gce["predicted"][i])]] for i in positions],
        path.parent / "report",
    )
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 5.6))
    for ax, position in zip(axes.ravel(), positions):
        ax.imshow(test.images[position])
        gce_pred = int(gce["predicted"][position])
        ax.set_title(f"广义交叉熵：{CLASS_LABELS[names[gce_pred]]}", fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"40% 交叉熵种子 0 把{CLASS_LABELS[names[true_id]]}判成{CLASS_LABELS[names[pred_id]]}",
        y=0.998,
    )
    fig.subplots_adjust(hspace=0.37, wspace=0.08, top=0.88, bottom=0.02, left=0.01, right=0.99)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {
        "method": "ce",
        "noise_rate": 0.4,
        "seed": 0,
        "true_class": true_id,
        "pred_class": pred_id,
        "count": count,
    }


def _top_pair(record: dict, num_classes: int) -> tuple[int, int, int]:
    best = (0, 0, 0)
    for true_id in range(num_classes):
        for pred_id in range(num_classes):
            if true_id == pred_id:
                continue
            count = int(record["matrix"][true_id, pred_id])
            if count > best[0]:
                best = (count, true_id, pred_id)
    return best[1], best[2], best[0]


def _find(records: list[dict], method: str, rate: float, seed: int) -> dict:
    for item in records:
        if item["method"] == method and item["noise_rate"] == rate and item["seed"] == seed:
            return item
    raise SystemExit(f"缺少组合 {method} {rate} {seed}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
