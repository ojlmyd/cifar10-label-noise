"""汇总非对称 24 次，复用主实验 12 次干净对照。可选重算类别召回率。"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ROOT as PROJECT_ROOT
from src.outputs import add_run_options, output_config

METHODS = ("ce", "label_smoothing", "gce", "sce")
INVOLVED = (0, 1, 2, 3, 4, 5, 7, 9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser, device=True)
    parser.add_argument("--recall", action="store_true", help="使用权重重新计算各类别召回率")
    args = parser.parse_args()
    cfg = output_config(args)
    names = [str(name) for name in cfg["dataset"]["class_names"]]
    epochs = int(cfg["train"]["epochs"])
    followup = PROJECT_ROOT / cfg["paths"]["results_dir"] / "followup"
    main = PROJECT_ROOT / cfg["paths"]["results_dir"] / "main"
    rows = []
    for rate in cfg["noise"]["followup_rates"]:
        for method in METHODS:
            for seed in cfg["train"]["seeds"]:
                rows.append(_load_metrics(followup, method, float(rate), int(seed), epochs, "asymmetric"))
    for method in METHODS:
        for seed in cfg["train"]["seeds"]:
            rows.append(_load_metrics(main, method, 0.0, int(seed), epochs, "symmetric"))
    summary = []
    for rate in [0.0, *map(float, cfg["noise"]["followup_rates"])]:
        noise_type = "symmetric" if rate == 0.0 else "asymmetric"
        for method in METHODS:
            summary.append(_summarize(rows, method, noise_type, rate))
    _write_csv(followup / "summary_by_seed.csv", rows)
    _write_csv(followup / "summary_mean_std.csv", summary)

    if args.recall:
        _recall(cfg, followup, names)
    print("asymmetric_runs: 24, shared_clean_runs: 12")
    for item in summary:
        print(item["method"], item["noise_type"], item["noise_rate"], item["best_accuracy_mean"])


def _recall(cfg, followup, names):
    import numpy as np
    import torch
    from src.datasets import build_splits
    from src.engine import resolve_device
    from src.metrics import accuracy

    if len(list(followup.glob("*_asymmetric_*/best.pt"))) < 24:
        raise SystemExit("类别召回率需要 24 个 best.pt。仅汇总请省略 --recall。")
    test = build_splits("asymmetric", 0.2, cfg, include_test=True)["test"]
    targets = torch.tensor(test.clean_labels, dtype=torch.long)
    device = resolve_device(cfg)
    recall_rows = []
    for rate in cfg["noise"]["followup_rates"]:
        for method in METHODS:
            for seed in cfg["train"]["seeds"]:
                run_dir = followup / f"{method}_asymmetric_{float(rate):.2f}_seed{int(seed)}"
                predicted = _predict(run_dir / "best.pt", test, device, cfg)
                score = accuracy(predicted, targets)
                stored = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))["best"]["accuracy"]
                if abs(score - float(stored)) > 1e-3:
                    raise SystemExit(f"测试准确率不一致: {run_dir.name}")
                matrix = np.zeros((10, 10), dtype=np.int64)
                for true_label, pred_label in zip(targets.tolist(), predicted.tolist()):
                    matrix[true_label, pred_label] += 1
                support = matrix.sum(axis=1)
                recall = matrix.diagonal() / support
                for class_id in INVOLVED:
                    recall_rows.append(
                        {
                            "method": method,
                            "noise_rate": float(rate),
                            "seed": int(seed),
                            "class_name": names[class_id],
                            "recall": float(recall[class_id]),
                            "accuracy": score,
                            "collapsed": int(score < 0.2),
                        }
                    )
    _write_csv(followup / "involved_class_recall.csv", recall_rows)


def _load_metrics(root: Path, method: str, rate: float, seed: int, epochs: int, noise_type: str) -> dict:
    run_dir = root / f"{method}_{noise_type}_{rate:.2f}_seed{seed}"
    history = run_dir / "history.csv"
    with history.open(encoding="utf-8", newline="") as handle:
        history_rows = sum(1 for _ in csv.DictReader(handle))
    if history_rows != epochs:
        raise SystemExit(f"组合不完整: {run_dir.name}")
    payload = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    row = {
        "method": method,
        "noise_type": noise_type,
        "noise_rate": rate,
        "seed": seed,
        "epochs": epochs,
    }
    for checkpoint in ("best", "last"):
        block = payload[checkpoint]
        row[f"{checkpoint}_accuracy"] = float(block["accuracy"])
        row[f"{checkpoint}_macro_f1"] = float(block["macro_f1"])
    return row


def _summarize(rows: list[dict], method: str, noise_type: str, rate: float) -> dict:
    group = [
        row
        for row in rows
        if row["method"] == method and row["noise_type"] == noise_type and row["noise_rate"] == rate
    ]
    if len(group) != 3:
        raise SystemExit(f"种子数不是 3: {method} {noise_type} {rate}")
    item = {"method": method, "noise_type": noise_type, "noise_rate": rate, "n_seeds": 3, "std": "sample"}
    for checkpoint in ("best", "last"):
        for metric in ("accuracy", "macro_f1"):
            values = [row[f"{checkpoint}_{metric}"] for row in group]
            item[f"{checkpoint}_{metric}_mean"] = statistics.fmean(values)
            item[f"{checkpoint}_{metric}_std"] = statistics.stdev(values)
    return item


def _predict(path: Path, split, device, cfg) -> torch.Tensor:
    import torch
    from torch.utils.data import DataLoader
    from src.models import build_model

    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    loader = DataLoader(split, batch_size=int(cfg["train"]["batch_size"]), shuffle=False, num_workers=0)
    predictions = []
    with torch.no_grad():
        for images, _noisy, _clean, _index in loader:
            predictions.append(model(images.to(device)).argmax(dim=1).cpu())
    return torch.cat(predictions)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
